"""Диаризация через внешний API Deepgram (#151).

``POST /v1/listen?diarize=true&utterances=true`` — Deepgram возвращает
реплики/слова с меткой говорящего (числовой индекс), они нормализуются в
``SPEAKER_NN`` и склеиваются в интервалы. Данные уходят на внешний сервер.
"""

from __future__ import annotations

import logging
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from audio_transcriber.config.defaults import (
    DEFAULT_DEEPGRAM_API_BASE_URL,
    DEFAULT_DEEPGRAM_API_MODEL,
    DEFAULT_EXTERNAL_API_MAX_RETRIES,
    DEFAULT_EXTERNAL_API_POLL_INTERVAL,
    DEFAULT_EXTERNAL_API_TIMEOUT,
)
from audio_transcriber.domain.models import SpeakerOverlap, SpeakerSegment
from audio_transcriber.external_api import (
    clean_base_url,
    guess_media_type,
    http_request,
    merge_speaker_segments,
    normalize_speaker_id,
    parse_json_object,
)
from audio_transcriber.progress import ProgressCallback, ProgressEvent
from audio_transcriber.utils.exceptions import DiarizationError, ExternalApiError

logger = logging.getLogger(__name__)


class DeepgramApiDiarizer:
    """Реализует :class:`~audio_transcriber.diarization.base.SpeakerDiarizer`."""

    def __init__(
        self,
        api_key: str | None,
        *,
        model: str = DEFAULT_DEEPGRAM_API_MODEL,
        base_url: str = DEFAULT_DEEPGRAM_API_BASE_URL,
        language: str | None = None,
        timeout: float = DEFAULT_EXTERNAL_API_TIMEOUT,
        max_retries: int = DEFAULT_EXTERNAL_API_MAX_RETRIES,
        retry_backoff: float = 0.5,
        poll_interval: float = DEFAULT_EXTERNAL_API_POLL_INTERVAL,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        clean_key = (api_key or "").strip()
        if not clean_key:
            raise DiarizationError("Для движка диаризации deepgram нужен DEEPGRAM_API_KEY.")
        self._api_key = clean_key
        self._model = model.strip() or DEFAULT_DEEPGRAM_API_MODEL
        self._base_url = clean_base_url(base_url) or DEFAULT_DEEPGRAM_API_BASE_URL
        self._language = language
        self._timeout = timeout
        self._max_retries = max_retries
        self._retry_backoff = retry_backoff
        self._poll_interval = poll_interval
        self._on_progress = on_progress
        self._overlaps: list[SpeakerOverlap] = []

    def _emit(self, detail: str = "") -> None:
        if self._on_progress is not None:
            self._on_progress(
                ProgressEvent("diarization", "Определение говорящих", fraction=None, detail=detail)
            )

    def diarize(
        self,
        audio_path: Path,
        *,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        waveform: np.ndarray | None = None,
    ) -> list[SpeakerSegment]:
        del num_speakers, min_speakers, max_speakers, waveform  # API принимает файл сам
        params: dict[str, str] = {
            "model": self._model,
            "diarize": "true",
            "utterances": "true",
        }
        if self._language:
            params["language"] = self._language
        url = f"{self._base_url}/listen?{urlencode(params)}"
        self._emit("Deepgram")
        try:
            path = Path(audio_path)
            response = http_request(
                "POST",
                url,
                headers={
                    "Authorization": f"Token {self._api_key}",
                    "Content-Type": guess_media_type(path),
                },
                data=path.read_bytes(),
                timeout=self._timeout,
                max_retries=self._max_retries,
                retry_backoff=self._retry_backoff,
            )
            payload = parse_json_object(response, context="Deepgram")
        except (ExternalApiError, OSError) as exc:
            raise DiarizationError(f"Deepgram API: {exc}") from exc

        results = payload.get("results") if isinstance(payload.get("results"), dict) else {}
        intervals: list[tuple[float, float, str]] = []
        utterances = results.get("utterances") if isinstance(results, dict) else None
        if isinstance(utterances, list):
            for item in utterances:
                if not isinstance(item, dict):
                    continue
                speaker = item.get("speaker")
                if speaker is None:
                    continue
                try:
                    start = float(item.get("start", 0.0))
                    end = float(item.get("end", start))
                except (TypeError, ValueError):
                    continue
                if end > start:
                    intervals.append((start, end, normalize_speaker_id(speaker)))
        if not intervals:
            channels = results.get("channels") if isinstance(results, dict) else None
            if isinstance(channels, list) and channels and isinstance(channels[0], dict):
                alternatives = channels[0].get("alternatives")
                if isinstance(alternatives, list) and alternatives and isinstance(alternatives[0], dict):
                    words = alternatives[0].get("words")
                    if isinstance(words, list):
                        for word in words:
                            if not isinstance(word, dict) or word.get("speaker") is None:
                                continue
                            try:
                                start = float(word.get("start", 0.0))
                                end = float(word.get("end", start))
                            except (TypeError, ValueError):
                                continue
                            if end > start:
                                intervals.append(
                                    (start, end, normalize_speaker_id(word["speaker"]))
                                )
        segments = merge_speaker_segments(intervals)
        if self._on_progress is not None:
            self._on_progress(
                ProgressEvent("diarization", "Определение говорящих", fraction=1.0)
            )
        return segments

    def overlap_regions(self) -> list[SpeakerOverlap]:
        return list(self._overlaps)

    def close(self) -> None:
        self._overlaps = []
