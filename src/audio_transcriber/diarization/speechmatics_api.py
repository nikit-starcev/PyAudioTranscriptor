"""Диаризация через внешний Speechmatics Batch API v2 (#151).

Задание отправляется с ``transcription_config.diarization = "speaker"``; из
json-v2 берутся слова с меткой ``speaker`` и превращаются в интервалы
``SpeakerSegment``. Данные уходят на внешний сервер.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from audio_transcriber.config.defaults import (
    DEFAULT_EXTERNAL_API_MAX_RETRIES,
    DEFAULT_EXTERNAL_API_POLL_INTERVAL,
    DEFAULT_EXTERNAL_API_TIMEOUT,
    DEFAULT_SPEECHMATICS_API_BASE_URL,
)
from audio_transcriber.domain.models import SpeakerOverlap, SpeakerSegment
from audio_transcriber.external_api import (
    clean_base_url,
    merge_speaker_segments,
    normalize_speaker_id,
)
from audio_transcriber.progress import ProgressCallback, ProgressEvent
from audio_transcriber.transcription.speechmatics import (
    extract_speechmatics_words,
    run_speechmatics_job,
)
from audio_transcriber.utils.exceptions import DiarizationError, ExternalApiError


class SpeechmaticsApiDiarizer:
    """Реализует :class:`~audio_transcriber.diarization.base.SpeakerDiarizer`."""

    def __init__(
        self,
        api_key: str | None,
        *,
        base_url: str = DEFAULT_SPEECHMATICS_API_BASE_URL,
        language: str | None = None,
        timeout: float = DEFAULT_EXTERNAL_API_TIMEOUT,
        max_retries: int = DEFAULT_EXTERNAL_API_MAX_RETRIES,
        retry_backoff: float = 0.5,
        poll_interval: float = DEFAULT_EXTERNAL_API_POLL_INTERVAL,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        clean_key = (api_key or "").strip()
        if not clean_key:
            raise DiarizationError(
                "Для движка диаризации speechmatics нужен SPEECHMATICS_API_KEY."
            )
        self._api_key = clean_key
        self._base_url = clean_base_url(base_url) or DEFAULT_SPEECHMATICS_API_BASE_URL
        self._language = language
        self._timeout = timeout
        self._max_retries = max_retries
        self._retry_backoff = retry_backoff
        self._poll_interval = poll_interval
        self._on_progress = on_progress
        self._overlaps: list[SpeakerOverlap] = []

    def diarize(
        self,
        audio_path: Path,
        *,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        waveform: np.ndarray | None = None,
    ) -> list[SpeakerSegment]:
        del num_speakers, min_speakers, max_speakers, waveform
        if self._on_progress is not None:
            self._on_progress(
                ProgressEvent(
                    "diarization", "Определение говорящих", fraction=None, detail="Speechmatics"
                )
            )
        try:
            payload = run_speechmatics_job(
                Path(audio_path),
                api_key=self._api_key,
                base_url=self._base_url,
                language=self._language,
                diarization=True,
                timeout=self._timeout,
                max_retries=self._max_retries,
                retry_backoff=self._retry_backoff,
                poll_interval=self._poll_interval,
            )
        except (ExternalApiError, OSError) as exc:
            raise DiarizationError(f"Speechmatics API: {exc}") from exc

        intervals: list[tuple[float, float, str]] = []
        for word, speaker in extract_speechmatics_words(payload):
            if speaker is None or word.end <= word.start:
                continue
            intervals.append((word.start, word.end, normalize_speaker_id(speaker)))
        if self._on_progress is not None:
            self._on_progress(
                ProgressEvent("diarization", "Определение говорящих", fraction=1.0)
            )
        return merge_speaker_segments(intervals)

    def overlap_regions(self) -> list[SpeakerOverlap]:
        return list(self._overlaps)

    def close(self) -> None:
        self._overlaps = []
