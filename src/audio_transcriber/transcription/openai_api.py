"""Распознавание речи через внешний OpenAI Audio Transcriptions API (#151).

Поддерживает Whisper API (``whisper-1``) и ``gpt-4o-transcribe`` и любые
OpenAI-совместимые эндпоинты (``OPENAI_API_BASE_URL``). Файлы больше 25 МБ
автоматически режутся на временные WAV-куски (16 кГц моно), таймкоды
сдвигаются, результаты склеиваются — так работают и длинные записи.

Данные уходят на внешний сервер: включается только явным выбором пользователя.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from audio_transcriber.config.defaults import (
    DEFAULT_EXTERNAL_API_MAX_RETRIES,
    DEFAULT_EXTERNAL_API_POLL_INTERVAL,
    DEFAULT_EXTERNAL_API_TIMEOUT,
    DEFAULT_OPENAI_API_BASE_URL,
    DEFAULT_OPENAI_API_MODEL,
)
from audio_transcriber.domain.models import TranscriptionSegment, WordTimestamp
from audio_transcriber.external_api import (
    clean_base_url,
    encode_multipart,
    guess_media_type,
    http_request,
    parse_json_object,
    segments_from_words,
)
from audio_transcriber.progress import ProgressCallback, ProgressEvent
from audio_transcriber.utils.audio import SAMPLE_RATE, load_waveform, write_wav
from audio_transcriber.utils.exceptions import ExternalApiError, TranscriptionError

logger = logging.getLogger(__name__)

#: Версия реализации адаптера (участвует в ключе кэша ASR).
ASR_IMPL_VERSION = 1

#: Жёсткий лимит OpenAI на размер аудиофайла — 25 МБ.
DEFAULT_MAX_UPLOAD_BYTES = 25 * 1024 * 1024
#: Длина куска при чанкинге: 10 минут WAV 16 кГц моно = ~19.2 МБ (< 25 МБ).
DEFAULT_CHUNK_SECONDS = 600.0


class OpenAIApiRecognizer:
    """Реализует :class:`~audio_transcriber.transcription.base.SpeechRecognizer`."""

    def __init__(
        self,
        api_key: str | None,
        *,
        model: str = DEFAULT_OPENAI_API_MODEL,
        base_url: str = DEFAULT_OPENAI_API_BASE_URL,
        timeout: float = DEFAULT_EXTERNAL_API_TIMEOUT,
        max_retries: int = DEFAULT_EXTERNAL_API_MAX_RETRIES,
        retry_backoff: float = 0.5,
        poll_interval: float = DEFAULT_EXTERNAL_API_POLL_INTERVAL,
        max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
        chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
        word_timestamps: bool = True,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        clean_key = (api_key or "").strip()
        if not clean_key:
            raise TranscriptionError(
                "Для бэкенда openai-api нужен API-ключ (OPENAI_API_KEY)."
            )
        self._api_key = clean_key
        self._model = model.strip() or DEFAULT_OPENAI_API_MODEL
        self._base_url = clean_base_url(base_url) or DEFAULT_OPENAI_API_BASE_URL
        self._timeout = timeout
        self._max_retries = max_retries
        self._retry_backoff = retry_backoff
        self._poll_interval = poll_interval
        self._max_upload_bytes = max_upload_bytes
        self._chunk_seconds = chunk_seconds
        self._word_timestamps = word_timestamps
        self._on_progress = on_progress

    @property
    def model(self) -> str:
        return self._model

    def _emit(self, fraction: float | None = None, detail: str = "") -> None:
        if self._on_progress is not None:
            self._on_progress(
                ProgressEvent("asr", "Распознавание речи", fraction=fraction, detail=detail)
            )

    def _request(
        self,
        audio_bytes: bytes,
        filename: str,
        *,
        language: str | None,
    ) -> dict[str, object]:
        fields: list[tuple[str, str]] = [
            ("model", self._model),
            ("response_format", "verbose_json"),
        ]
        if language:
            fields.append(("language", language))
        if self._word_timestamps:
            fields.append(("timestamp_granularities[]", "word"))
            fields.append(("timestamp_granularities[]", "segment"))
        body, content_type = encode_multipart(
            fields,
            [("file", filename, audio_bytes, guess_media_type(filename))],
        )
        response = http_request(
            "POST",
            f"{self._base_url}/audio/transcriptions",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": content_type,
            },
            data=body,
            timeout=self._timeout,
            max_retries=self._max_retries,
            retry_backoff=self._retry_backoff,
        )
        return parse_json_object(response, context="OpenAI Audio Transcriptions")

    def _parse(
        self, payload: dict[str, object], *, offset: float, requested_language: str | None
    ) -> tuple[list[TranscriptionSegment], str, float]:
        raw_segments = payload.get("segments")
        raw_words = payload.get("words")
        top_words: list[WordTimestamp] = []
        if self._word_timestamps and isinstance(raw_words, list):
            for item in raw_words:
                if not isinstance(item, dict):
                    continue
                text = str(item.get("word") or item.get("text") or "").strip()
                if not text:
                    continue
                try:
                    start = float(item.get("start", 0.0)) + offset
                    end = float(item.get("end", start)) + offset
                except (TypeError, ValueError):
                    continue
                top_words.append(
                    WordTimestamp(
                        text=text,
                        start=start,
                        end=end,
                        probability=(
                            float(item["probability"])
                            if isinstance(item.get("probability"), (int, float))
                            else None
                        ),
                    )
                )

        segments: list[TranscriptionSegment] = []
        if isinstance(raw_segments, list) and raw_segments:
            for item in raw_segments:
                if not isinstance(item, dict):
                    continue
                text = str(item.get("text") or "").strip()
                try:
                    start = float(item.get("start", 0.0)) + offset
                    end = float(item.get("end", start)) + offset
                except (TypeError, ValueError):
                    continue
                if not text:
                    continue
                if self._word_timestamps:
                    # OpenAI может вернуть слова внутри сегмента или отдельным
                    # списком верхнего уровня — поддерживаем оба варианта.
                    segment_words: list[WordTimestamp] = []
                    for word in item.get("words") or []:
                        if not isinstance(word, dict):
                            continue
                        word_text = str(word.get("word") or word.get("text") or "").strip()
                        if not word_text:
                            continue
                        try:
                            w_start = float(word.get("start", start)) + offset
                            w_end = float(word.get("end", w_start)) + offset
                        except (TypeError, ValueError):
                            continue
                        segment_words.append(
                            WordTimestamp(text=word_text, start=w_start, end=w_end)
                        )
                    if not segment_words and top_words:
                        segment_words = [
                            word
                            for word in top_words
                            if start <= (word.start + word.end) / 2.0 <= end
                        ]
                else:
                    segment_words = []
                segments.append(
                    TranscriptionSegment(
                        start=start,
                        end=end,
                        text=text,
                        avg_logprob=(
                            float(item["avg_logprob"])
                            if isinstance(item.get("avg_logprob"), (int, float))
                            else None
                        ),
                        no_speech_prob=(
                            float(item["no_speech_prob"])
                            if isinstance(item.get("no_speech_prob"), (int, float))
                            else None
                        ),
                        words=segment_words,
                    )
                )
        elif top_words:
            segments = segments_from_words(top_words)
        else:
            text = str(payload.get("text") or "").strip()
            if text:
                duration = payload.get("duration")
                end = offset + (float(duration) if isinstance(duration, (int, float)) else 0.0)
                segments = [TranscriptionSegment(start=offset, end=end, text=text)]

        language = str(payload.get("language") or requested_language or "").strip()
        payload_duration = payload.get("duration")
        duration = (
            float(payload_duration)
            if isinstance(payload_duration, (int, float)) and payload_duration > 0
            else (max((segment.end for segment in segments), default=offset + 0.0))
        )
        return segments, language, duration

    def transcribe(
        self, audio_path: Path, *, language: str | None = None
    ) -> tuple[list[TranscriptionSegment], str, float]:
        path = Path(audio_path)
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise TranscriptionError(f"Файл недоступен для отправки в API: {exc}") from exc

        if size <= self._max_upload_bytes:
            self._emit(0.0)
            try:
                payload = self._request(path.read_bytes(), path.name, language=language)
                segments, detected_language, duration = self._parse(
                    payload, offset=0.0, requested_language=language
                )
            except ExternalApiError as exc:
                raise TranscriptionError(f"OpenAI API: {exc}") from exc
            self._emit(1.0)
            return segments, detected_language, duration

        # Файл больше лимита — режем на временные WAV-куски.
        try:
            waveform = load_waveform(path)
        except Exception as exc:
            raise TranscriptionError(
                f"OpenAI API: не удалось подготовить файл для нарезки: {exc}"
            ) from exc
        total_samples = len(waveform)
        chunk_samples = max(1, int(self._chunk_seconds * SAMPLE_RATE))
        chunk_total = max(1, (total_samples + chunk_samples - 1) // chunk_samples)
        all_segments: list[TranscriptionSegment] = []
        detected = language or ""
        total_duration = total_samples / SAMPLE_RATE
        for index in range(chunk_total):
            start_sample = index * chunk_samples
            chunk = waveform[start_sample : start_sample + chunk_samples]
            offset = start_sample / SAMPLE_RATE
            self._emit(index / chunk_total, f"кусок {index + 1}/{chunk_total}")
            with tempfile.TemporaryDirectory(prefix="openai-api-") as tmp:
                chunk_path = Path(tmp) / f"chunk-{index:04d}.wav"
                write_wav(chunk_path, chunk)
                try:
                    payload = self._request(
                        chunk_path.read_bytes(), chunk_path.name, language=language
                    )
                    segments, chunk_language, _ = self._parse(
                        payload, offset=offset, requested_language=language
                    )
                except ExternalApiError as exc:
                    raise TranscriptionError(f"OpenAI API: {exc}") from exc
            all_segments.extend(segments)
            if not detected and chunk_language:
                detected = chunk_language
        self._emit(1.0)
        return all_segments, detected or (language or ""), total_duration
