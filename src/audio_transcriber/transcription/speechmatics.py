"""Распознавание речи через внешний Speechmatics Batch API v2 (#151).

Протокол: ``POST /v2/jobs`` (multipart: ``config`` + ``data_file``) → опрос
``GET /v2/jobs/{id}`` до ``done`` → ``GET /v2/jobs/{id}/transcript?format=json-v2``.
Один и тот же job-протокол используется адаптером диаризации с
``diarization: "speaker"``. Данные уходят на внешний сервер.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlencode

from audio_transcriber.config.defaults import (
    DEFAULT_EXTERNAL_API_MAX_RETRIES,
    DEFAULT_EXTERNAL_API_POLL_INTERVAL,
    DEFAULT_EXTERNAL_API_TIMEOUT,
    DEFAULT_SPEECHMATICS_API_BASE_URL,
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
from audio_transcriber.utils.exceptions import ExternalApiError, TranscriptionError

#: Версия реализации адаптера (участвует в ключе кэша ASR).
ASR_IMPL_VERSION = 1


def _job_error(payload: Mapping[str, object]) -> str:
    job = payload.get("job") if isinstance(payload.get("job"), dict) else payload
    errors = job.get("errors") if isinstance(job, dict) else None
    if isinstance(errors, list) and errors:
        return "; ".join(str(item) for item in errors[:3])
    if isinstance(job, dict):
        return str(job.get("status") or job.get("reason") or "ошибка задания")
    return "ошибка задания"


def run_speechmatics_job(
    audio_path: Path,
    *,
    api_key: str,
    base_url: str = DEFAULT_SPEECHMATICS_API_BASE_URL,
    language: str | None = None,
    diarization: bool = False,
    extra_config: Mapping[str, object] | None = None,
    timeout: float = DEFAULT_EXTERNAL_API_TIMEOUT,
    max_retries: int = DEFAULT_EXTERNAL_API_MAX_RETRIES,
    retry_backoff: float = 0.5,
    poll_interval: float = DEFAULT_EXTERNAL_API_POLL_INTERVAL,
    on_progress: ProgressCallback | None = None,
) -> dict[str, object]:
    """Отправляет файл в Speechmatics Batch и возвращает json-v2 транскрипт."""
    base = clean_base_url(base_url) or DEFAULT_SPEECHMATICS_API_BASE_URL
    emit = on_progress or (lambda _event: None)
    transcription_config: dict[str, object] = {
        "language": language or "auto",
        "operating_point": "enhanced",
    }
    if diarization:
        transcription_config["diarization"] = "speaker"
    config: dict[str, object] = {
        "type": "transcription",
        "transcription_config": transcription_config,
    }
    if extra_config:
        config.update(extra_config)
    path = Path(audio_path)
    body, content_type = encode_multipart(
        [("config", json.dumps(config, ensure_ascii=False))],
        [("data_file", path.name, path.read_bytes(), guess_media_type(path))],
    )
    emit(ProgressEvent("asr", "Отправка аудио во внешний API", fraction=0.05))
    submit_response = http_request(
        "POST",
        f"{base}/jobs",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": content_type},
        data=body,
        timeout=timeout,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
    )
    submitted = parse_json_object(submit_response, context="Speechmatics jobs")
    job = submitted.get("job")
    job_id = job.get("id") if isinstance(job, dict) else submitted.get("id")
    if not isinstance(job_id, str) or not job_id:
        raise ExternalApiError("Speechmatics: в ответе нет id задания")

    headers = {"Authorization": f"Bearer {api_key}"}
    deadline = time.monotonic() + max(timeout, 1.0)
    last_status = ""
    while True:
        status_response = http_request(
            "GET",
            f"{base}/jobs/{job_id}",
            headers=headers,
            timeout=timeout,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )
        status_payload = parse_json_object(status_response, context="Speechmatics job status")
        job_info = status_payload.get("job")
        status_raw = job_info.get("status") if isinstance(job_info, dict) else status_payload.get("status")
        status = str(status_raw or "").casefold()
        if status != last_status:
            last_status = status
            emit(
                ProgressEvent(
                    "asr",
                    "Ожидание внешнего API",
                    fraction=0.2 if status in {"running", "queued"} else None,
                    detail=f"Speechmatics: {status or 'unknown'}",
                )
            )
        if status == "done":
            break
        if status in {"rejected", "failed", "expired", "deleted"}:
            raise ExternalApiError(f"Speechmatics задание отклонено: {_job_error(status_payload)}")
        if time.monotonic() >= deadline:
            raise ExternalApiError(f"Speechmatics: таймаут ожидания задания {job_id}")
        time.sleep(max(0.0, poll_interval))

    transcript_url = f"{base}/jobs/{job_id}/transcript?{urlencode({'format': 'json-v2'})}"
    transcript_response = http_request(
        "GET",
        transcript_url,
        headers=headers,
        timeout=timeout,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
    )
    return parse_json_object(transcript_response, context="Speechmatics transcript")


def extract_speechmatics_words(
    payload: Mapping[str, object],
) -> list[tuple[WordTimestamp, str | None]]:
    """Извлекает слова и метку говорящего из json-v2 (punctuation клеится к слову)."""
    results = payload.get("results")
    entries: list[tuple[WordTimestamp, str | None]] = []
    if not isinstance(results, list):
        return entries
    for item in results:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("type") or "word").casefold()
        alternatives = item.get("alternatives")
        if not isinstance(alternatives, list) or not alternatives:
            continue
        alternative = alternatives[0]
        if not isinstance(alternative, dict):
            continue
        content = str(alternative.get("content") or "")
        if kind == "punctuation":
            if entries and content:
                word, speaker = entries[-1]
                entries[-1] = (
                    WordTimestamp(
                        text=word.text + content,
                        start=word.start,
                        end=word.end,
                        probability=word.probability,
                    ),
                    speaker,
                )
            continue
        if kind != "word" or not content.strip():
            continue
        try:
            start = float(item.get("start_time", 0.0))
            end = float(item.get("end_time", start))
        except (TypeError, ValueError):
            continue
        confidence = alternative.get("confidence")
        speaker = alternative.get("speaker")
        entries.append(
            (
                WordTimestamp(
                    text=content.strip(),
                    start=start,
                    end=end,
                    probability=(
                        float(confidence)
                        if isinstance(confidence, (int, float))
                        and not isinstance(confidence, bool)
                        else None
                    ),
                ),
                str(speaker) if speaker is not None else None,
            )
        )
    return entries


class SpeechmaticsRecognizer:
    """Реализует :class:`~audio_transcriber.transcription.base.SpeechRecognizer`."""

    def __init__(
        self,
        api_key: str | None,
        *,
        base_url: str = DEFAULT_SPEECHMATICS_API_BASE_URL,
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
                "Для бэкенда speechmatics нужен API-ключ (SPEECHMATICS_API_KEY)."
            )
        self._api_key = clean_key
        self._base_url = clean_base_url(base_url) or DEFAULT_SPEECHMATICS_API_BASE_URL
        self._timeout = timeout
        self._max_retries = max_retries
        self._retry_backoff = retry_backoff
        self._poll_interval = poll_interval
        self._word_timestamps = word_timestamps
        self._on_progress = on_progress

    @property
    def model(self) -> str:
        return "speechmatics"

    def transcribe(
        self, audio_path: Path, *, language: str | None = None
    ) -> tuple[list[TranscriptionSegment], str, float]:
        try:
            payload = run_speechmatics_job(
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
            raise TranscriptionError(f"Speechmatics API: {exc}") from exc

        word_entries = extract_speechmatics_words(payload)
        words = [word for word, _speaker in word_entries]
        segments = segments_from_words(words) if words else []
        if not self._word_timestamps:
            from dataclasses import replace

            segments = [replace(segment, words=[]) for segment in segments]
        metadata_raw = payload.get("metadata")
        metadata: dict[str, object] = metadata_raw if isinstance(metadata_raw, dict) else {}
        duration = metadata.get("duration")
        if not isinstance(duration, (int, float)) or duration <= 0:
            duration = max((segment.end for segment in segments), default=0.0)
        detected = str(metadata.get("language") or language or "").strip()
        if self._on_progress is not None:
            self._on_progress(ProgressEvent("asr", "Распознавание речи", fraction=1.0))
        return segments, detected, float(duration)
