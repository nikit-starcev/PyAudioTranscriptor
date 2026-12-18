"""Распознавание речи через внешний API Deepgram (#151).

Используется ``POST /v1/listen`` с ``utterances=true``: ответ содержит
готовые реплики и пословные таймстемпы. Аудиофайл отправляется телом запроса
(без multipart). Данные уходят на внешний сервер.
"""

from __future__ import annotations

import math
from pathlib import Path
from urllib.parse import urlencode

from audio_transcriber.config.defaults import (
    DEFAULT_DEEPGRAM_API_BASE_URL,
    DEFAULT_DEEPGRAM_API_MODEL,
    DEFAULT_EXTERNAL_API_MAX_RETRIES,
    DEFAULT_EXTERNAL_API_POLL_INTERVAL,
    DEFAULT_EXTERNAL_API_TIMEOUT,
)
from audio_transcriber.domain.models import TranscriptionSegment, WordTimestamp
from audio_transcriber.external_api import (
    clean_base_url,
    guess_media_type,
    http_request,
    parse_json_object,
    segments_from_words,
)
from audio_transcriber.progress import ProgressCallback, ProgressEvent
from audio_transcriber.utils.exceptions import ExternalApiError, TranscriptionError

#: Версия реализации адаптера (участвует в ключе кэша ASR).
ASR_IMPL_VERSION = 1


def _logprob(confidence: object) -> float | None:
    if isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
        return math.log(max(float(confidence), 1e-6))
    return None


def _parse_words(raw_words: object) -> list[WordTimestamp]:
    words: list[WordTimestamp] = []
    if not isinstance(raw_words, list):
        return words
    for item in raw_words:
        if not isinstance(item, dict):
            continue
        text = str(item.get("punctuated_word") or item.get("word") or "").strip()
        if not text:
            continue
        try:
            start = float(item.get("start", 0.0))
            end = float(item.get("end", start))
        except (TypeError, ValueError):
            continue
        confidence = item.get("confidence")
        words.append(
            WordTimestamp(
                text=text,
                start=start,
                end=end,
                probability=(
                    float(confidence)
                    if isinstance(confidence, (int, float))
                    and not isinstance(confidence, bool)
                    else None
                ),
            )
        )
    return words


class DeepgramRecognizer:
    """Реализует :class:`~audio_transcriber.transcription.base.SpeechRecognizer`."""

    def __init__(
        self,
        api_key: str | None,
        *,
        model: str = DEFAULT_DEEPGRAM_API_MODEL,
        base_url: str = DEFAULT_DEEPGRAM_API_BASE_URL,
        timeout: float = DEFAULT_EXTERNAL_API_TIMEOUT,
        max_retries: int = DEFAULT_EXTERNAL_API_MAX_RETRIES,
        retry_backoff: float = 0.5,
        poll_interval: float = DEFAULT_EXTERNAL_API_POLL_INTERVAL,
        word_timestamps: bool = True,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        clean_key = (api_key or "").strip()
        if not clean_key:
            raise TranscriptionError("Для бэкенда deepgram нужен API-ключ (DEEPGRAM_API_KEY).")
        self._api_key = clean_key
        self._model = model.strip() or DEFAULT_DEEPGRAM_API_MODEL
        self._base_url = clean_base_url(base_url) or DEFAULT_DEEPGRAM_API_BASE_URL
        self._timeout = timeout
        self._max_retries = max_retries
        self._retry_backoff = retry_backoff
        self._poll_interval = poll_interval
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

    def _listen(self, audio_path: Path, *, language: str | None) -> dict[str, object]:
        params: dict[str, str] = {
            "model": self._model,
            "smart_format": "true",
            "punctuate": "true",
            "utterances": "true",
        }
        if language:
            params["language"] = language
        url = f"{self._base_url}/listen?{urlencode(params)}"
        response = http_request(
            "POST",
            url,
            headers={
                "Authorization": f"Token {self._api_key}",
                "Content-Type": guess_media_type(audio_path),
            },
            data=audio_path.read_bytes(),
            timeout=self._timeout,
            max_retries=self._max_retries,
            retry_backoff=self._retry_backoff,
        )
        return parse_json_object(response, context="Deepgram")

    def transcribe(
        self, audio_path: Path, *, language: str | None = None
    ) -> tuple[list[TranscriptionSegment], str, float]:
        path = Path(audio_path)
        self._emit(0.1)
        try:
            payload = self._listen(path, language=language)
        except (ExternalApiError, OSError) as exc:
            raise TranscriptionError(f"Deepgram API: {exc}") from exc

        results = payload.get("results") if isinstance(payload.get("results"), dict) else {}
        channels = results.get("channels") if isinstance(results, dict) else None
        alternative: dict[str, object] = {}
        detected_language = language or ""
        if isinstance(channels, list) and channels and isinstance(channels[0], dict):
            if channels[0].get("detected_language"):
                detected_language = str(channels[0]["detected_language"])
            alternatives = channels[0].get("alternatives")
            if isinstance(alternatives, list) and alternatives and isinstance(alternatives[0], dict):
                alternative = alternatives[0]

        top_words = _parse_words(alternative.get("words")) if self._word_timestamps else []
        utterances = results.get("utterances") if isinstance(results, dict) else None
        segments: list[TranscriptionSegment] = []
        if isinstance(utterances, list) and utterances:
            for item in utterances:
                if not isinstance(item, dict):
                    continue
                text = str(item.get("transcript") or "").strip()
                if not text:
                    continue
                try:
                    start = float(item.get("start", 0.0))
                    end = float(item.get("end", start))
                except (TypeError, ValueError):
                    continue
                words = _parse_words(item.get("words")) if self._word_timestamps else []
                if self._word_timestamps and not words and top_words:
                    words = [w for w in top_words if start <= (w.start + w.end) / 2.0 <= end]
                segments.append(
                    TranscriptionSegment(
                        start=start,
                        end=end,
                        text=text,
                        avg_logprob=_logprob(item.get("confidence")),
                        no_speech_prob=None,
                        words=words,
                    )
                )
        elif top_words:
            segments = segments_from_words(top_words)
        else:
            text = str(alternative.get("transcript") or "").strip()
            if text:
                segments = [TranscriptionSegment(start=0.0, end=0.0, text=text)]

        metadata_raw = payload.get("metadata")
        metadata: dict[str, object] = metadata_raw if isinstance(metadata_raw, dict) else {}
        duration = metadata.get("duration")
        if not isinstance(duration, (int, float)) or duration <= 0:
            duration = max((segment.end for segment in segments), default=0.0)
        self._emit(1.0)
        return segments, detected_language, float(duration)
