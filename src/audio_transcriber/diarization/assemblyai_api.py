"""Диаризация через внешний API AssemblyAI (#151).

Создаёт транскрипт с ``speaker_labels: true``, ждёт завершения и превращает
``utterances`` (спикеры ``A``/``B``, время в мс) в интервалы ``SpeakerSegment``.
Данные уходят на внешний сервер.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from audio_transcriber.config.defaults import (
    DEFAULT_ASSEMBLYAI_API_BASE_URL,
    DEFAULT_EXTERNAL_API_MAX_RETRIES,
    DEFAULT_EXTERNAL_API_POLL_INTERVAL,
    DEFAULT_EXTERNAL_API_TIMEOUT,
)
from audio_transcriber.domain.models import SpeakerOverlap, SpeakerSegment
from audio_transcriber.external_api import (
    clean_base_url,
    merge_speaker_segments,
    normalize_speaker_id,
)
from audio_transcriber.progress import ProgressCallback, ProgressEvent
from audio_transcriber.transcription.assemblyai import create_assemblyai_transcript
from audio_transcriber.utils.exceptions import DiarizationError, ExternalApiError


class AssemblyAIApiDiarizer:
    """Реализует :class:`~audio_transcriber.diarization.base.SpeakerDiarizer`."""

    def __init__(
        self,
        api_key: str | None,
        *,
        base_url: str = DEFAULT_ASSEMBLYAI_API_BASE_URL,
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
                "Для движка диаризации assemblyai нужен ASSEMBLYAI_API_KEY."
            )
        self._api_key = clean_key
        self._base_url = clean_base_url(base_url) or DEFAULT_ASSEMBLYAI_API_BASE_URL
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
        del waveform, min_speakers, max_speakers
        extra: dict[str, object] = {"speaker_labels": True}
        if num_speakers is not None:
            extra["speakers_expected"] = num_speakers
        if self._on_progress is not None:
            self._on_progress(
                ProgressEvent(
                    "diarization", "Определение говорящих", fraction=None, detail="AssemblyAI"
                )
            )
        try:
            payload = create_assemblyai_transcript(
                Path(audio_path),
                api_key=self._api_key,
                base_url=self._base_url,
                language=self._language,
                extra_config=extra,
                timeout=self._timeout,
                max_retries=self._max_retries,
                retry_backoff=self._retry_backoff,
                poll_interval=self._poll_interval,
            )
        except (ExternalApiError, OSError) as exc:
            raise DiarizationError(f"AssemblyAI API: {exc}") from exc

        intervals: list[tuple[float, float, str]] = []
        utterances = payload.get("utterances")
        if isinstance(utterances, list):
            for item in utterances:
                if not isinstance(item, dict) or item.get("speaker") is None:
                    continue
                try:
                    start = float(item.get("start", 0.0)) / 1000.0
                    end = float(item.get("end", start * 1000.0)) / 1000.0
                except (TypeError, ValueError):
                    continue
                if end > start:
                    intervals.append((start, end, normalize_speaker_id(item["speaker"])))
        if self._on_progress is not None:
            self._on_progress(
                ProgressEvent("diarization", "Определение говорящих", fraction=1.0)
            )
        return merge_speaker_segments(intervals)

    def overlap_regions(self) -> list[SpeakerOverlap]:
        return list(self._overlaps)

    def close(self) -> None:
        self._overlaps = []
