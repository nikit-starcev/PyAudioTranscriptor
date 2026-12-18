"""Распознавание речи через внешний API AssemblyAI (#151).

Асинхронный протокол: ``POST /v2/upload`` → ``POST /v2/transcript`` → опрос
``GET /v2/transcript/{id}`` до ``completed``. Таймкоды AssemblyAI приходят в
миллисекундах — переводятся в секунды. Данные уходят на внешний сервер.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from pathlib import Path

from audio_transcriber.config.defaults import (
    DEFAULT_ASSEMBLYAI_API_BASE_URL,
    DEFAULT_EXTERNAL_API_MAX_RETRIES,
    DEFAULT_EXTERNAL_API_POLL_INTERVAL,
    DEFAULT_EXTERNAL_API_TIMEOUT,
)
from audio_transcriber.domain.models import TranscriptionSegment, WordTimestamp
from audio_transcriber.external_api import (
    clean_base_url,
    http_request,
    parse_json_object,
    segments_from_words,
)
from audio_transcriber.progress import ProgressCallback, ProgressEvent
from audio_transcriber.utils.exceptions import ExternalApiError, TranscriptionError

#: Версия реализации адаптера (участвует в ключе кэша ASR).
ASR_IMPL_VERSION = 1

_DONE_STATUSES = {"completed", "error"}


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
        text = str(item.get("text") or item.get("word") or "").strip()
        if not text:
            continue
        try:
            start = float(item.get("start", 0.0)) / 1000.0
            end = float(item.get("end", start * 1000.0)) / 1000.0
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


def create_assemblyai_transcript(
    audio_path: Path,
    *,
    api_key: str,
    base_url: str = DEFAULT_ASSEMBLYAI_API_BASE_URL,
    language: str | None = None,
    extra_config: Mapping[str, object] | None = None,
    timeout: float = DEFAULT_EXTERNAL_API_TIMEOUT,
    max_retries: int = DEFAULT_EXTERNAL_API_MAX_RETRIES,
    retry_backoff: float = 0.5,
    poll_interval: float = DEFAULT_EXTERNAL_API_POLL_INTERVAL,
    on_progress: ProgressCallback | None = None,
) -> dict[str, object]:
    """Загружает файл, создаёт транскрипт и ждёт завершения (общий для ASR/диаризации)."""
    base = clean_base_url(base_url) or DEFAULT_ASSEMBLYAI_API_BASE_URL
    headers = {"authorization": api_key, "Content-Type": "application/json"}
    emit = on_progress or (lambda _event: None)

    emit(ProgressEvent("asr", "Загрузка аудио во внешний API", fraction=0.05))
    upload_response = http_request(
        "POST",
        f"{base}/upload",
        headers={"authorization": api_key, "Content-Type": "application/octet-stream"},
        data=Path(audio_path).read_bytes(),
        timeout=timeout,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
    )
    upload_payload = parse_json_object(upload_response, context="AssemblyAI upload")
    upload_url = upload_payload.get("upload_url")
    if not isinstance(upload_url, str) or not upload_url:
        raise ExternalApiError("AssemblyAI upload: в ответе нет upload_url")

    request_payload: dict[str, object] = {
        "audio_url": upload_url,
        "punctuate": True,
        "format_text": True,
    }
    if language:
        request_payload["language_code"] = language
    else:
        request_payload["language_detection"] = True
    if extra_config:
        request_payload.update(extra_config)
    create_response = http_request(
        "POST",
        f"{base}/transcript",
        headers=headers,
        data=json.dumps(request_payload, ensure_ascii=False).encode("utf-8"),
        timeout=timeout,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
    )
    created = parse_json_object(create_response, context="AssemblyAI transcript")
    transcript_id = created.get("id")
    if not isinstance(transcript_id, str) or not transcript_id:
        raise ExternalApiError("AssemblyAI transcript: в ответе нет id")

    deadline = time.monotonic() + max(timeout, 1.0)
    last_status = "queued"
    while True:
        poll_response = http_request(
            "GET",
            f"{base}/transcript/{transcript_id}",
            headers=headers,
            timeout=timeout,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )
        payload = parse_json_object(poll_response, context="AssemblyAI transcript status")
        status = str(payload.get("status") or "").casefold()
        if status != last_status:
            last_status = status
            emit(
                ProgressEvent(
                    "asr",
                    "Ожидание внешнего API",
                    fraction=0.2 if status in {"queued", "processing"} else None,
                    detail=f"AssemblyAI: {status or 'unknown'}",
                )
            )
        if status == "completed":
            return payload
        if status == "error" or status in _DONE_STATUSES:
            raise ExternalApiError(
                f"AssemblyAI завершился ошибкой: {payload.get('error') or status}"
            )
        if time.monotonic() >= deadline:
            raise ExternalApiError(f"AssemblyAI: таймаут ожидания транскрипта {transcript_id}")
        time.sleep(max(0.0, poll_interval))


class AssemblyAIRecognizer:
    """Реализует :class:`~audio_transcriber.transcription.base.SpeechRecognizer`."""

    def __init__(
        self,
        api_key: str | None,
        *,
        base_url: str = DEFAULT_ASSEMBLYAI_API_BASE_URL,
        timeout: float = DEFAULT_EXTERNAL_API_TIMEOUT,
        max_retries: int = DEFAULT_EXTERNAL_API_MAX_RETRIES,
        retry_backoff: float = 0.5,
        poll_interval: float = DEFAULT_EXTERNAL_API_POLL_INTERVAL,
        word_timestamps: bool = True,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        clean_key = (api_key or "").strip()
        if not clean_key:
            raise TranscriptionError(
                "Для бэкенда assemblyai нужен API-ключ (ASSEMBLYAI_API_KEY)."
            )
        self._api_key = clean_key
        self._base_url = clean_base_url(base_url) or DEFAULT_ASSEMBLYAI_API_BASE_URL
        self._timeout = timeout
        self._max_retries = max_retries
        self._retry_backoff = retry_backoff
        self._poll_interval = poll_interval
        self._word_timestamps = word_timestamps
        self._on_progress = on_progress

    @property
    def model(self) -> str:
        return "assemblyai"

    def transcribe(
        self, audio_path: Path, *, language: str | None = None
    ) -> tuple[list[TranscriptionSegment], str, float]:
        try:
            payload = create_assemblyai_transcript(
                Path(audio_path),
                api_key=self._api_key,
                base_url=self._base_url,
                language=language,
                timeout=self._timeout,
                max_retries=self._max_retries,
                retry_backoff=self._retry_backoff,
                poll_interval=self._poll_interval,
                on_progress=self._on_progress,
            )
        except (ExternalApiError, OSError) as exc:
            raise TranscriptionError(f"AssemblyAI API: {exc}") from exc

        top_words = _parse_words(payload.get("words")) if self._word_timestamps else []
        utterances = payload.get("utterances")
        segments: list[TranscriptionSegment] = []
        if isinstance(utterances, list) and utterances:
            for item in utterances:
                if not isinstance(item, dict):
                    continue
                text = str(item.get("text") or "").strip()
                if not text:
                    continue
                try:
                    start = float(item.get("start", 0.0)) / 1000.0
                    end = float(item.get("end", start * 1000.0)) / 1000.0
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
            text = str(payload.get("text") or "").strip()
            if text:
                duration = payload.get("audio_duration")
                segments = [
                    TranscriptionSegment(
                        start=0.0,
                        end=float(duration) if isinstance(duration, (int, float)) else 0.0,
                        text=text,
                    )
                ]

        detected = str(payload.get("language_code") or language or "").strip()
        duration = payload.get("audio_duration")
        if not isinstance(duration, (int, float)) or duration <= 0:
            duration = max((segment.end for segment in segments), default=0.0)
        if self._on_progress is not None:
            self._on_progress(
                ProgressEvent("asr", "Распознавание речи", fraction=1.0)
            )
        return segments, detected, float(duration)
