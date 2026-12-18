"""Общие помощники для внешних облачных API ASR/диаризации (#151).

Только стандартная библиотека (``urllib``) — новых зависимостей нет. Здесь
живут HTTP-запросы с таймаутом/ретраями, сборка multipart/form-data (без
сторонних библиотек), нормализация меток говорящих и сборка сегментов из слов.
Секреты (API-ключи) никогда не попадают в сообщения об ошибках и логи.
"""

from __future__ import annotations

import json
import logging
import math
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from audio_transcriber.domain.models import TranscriptionSegment, WordTimestamp
from audio_transcriber.utils.exceptions import ExternalApiError

logger = logging.getLogger(__name__)

#: HTTP-коды, при которых имеет смысл повторить запрос.
RETRYABLE_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

#: Пользовательский User-Agent (некоторые API его требуют).
USER_AGENT = "audio-transcriber"

_MEDIA_TYPES: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
    ".wma": "audio/x-ms-wma",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
}


@dataclass(frozen=True, slots=True)
class ApiResponse:
    """Ответ внешнего API: статус, тело и заголовки."""

    status: int
    body: bytes
    headers: Mapping[str, str]

    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self) -> object:
        try:
            return json.loads(self.body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ExternalApiError(f"Ответ API не является JSON: {self.text()[:200]}") from exc


def guess_media_type(path: Path | str) -> str:
    """MIME-тип аудио/видео по расширению (октеты, если неизвестно)."""
    return _MEDIA_TYPES.get(Path(path).suffix.casefold(), "application/octet-stream")


def clean_base_url(base_url: str) -> str:
    """Нормализует базовый URL: без хвостового ``/``."""
    return (base_url or "").strip().rstrip("/")


def http_request(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    data: bytes | None = None,
    timeout: float = 600.0,
    max_retries: int = 2,
    retry_backoff: float = 0.5,
    accept_statuses: Sequence[int] = (),
) -> ApiResponse:
    """HTTP-запрос с таймаутом и ретраями временных сбоев.

    :raises ExternalApiError: сетевой сбой или недопустимый HTTP-статус.
    """
    merged_headers = {"User-Agent": USER_AGENT}
    if headers:
        merged_headers.update(headers)
    attempts = max(0, int(max_retries)) + 1
    last_error: Exception | None = None
    for attempt in range(attempts):
        request = urllib.request.Request(url, data=data, headers=merged_headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = int(getattr(response, "status", None) or response.getcode())
                body = response.read()
                headers = {str(k).lower(): str(v) for k, v in response.headers.items()}
            if status >= 400 and status not in accept_statuses:
                error = ExternalApiError(
                    f"HTTP {status} от {urlsplit(url).netloc}: "
                    f"{body.decode('utf-8', errors='replace')[:300]}"
                )
                if status in RETRYABLE_STATUSES and attempt < attempts - 1:
                    last_error = error
                    time.sleep(retry_backoff * (2**attempt))
                    continue
                raise error
            return ApiResponse(status=status, body=body, headers=headers)
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            try:
                body = exc.read()
            except Exception:  # noqa: BLE001 — тело ошибки может быть недоступно
                body = b""
            error = ExternalApiError(
                f"HTTP {status} от {urlsplit(url).netloc}: "
                f"{body.decode('utf-8', errors='replace')[:300]}"
            )
            if status in accept_statuses:
                return ApiResponse(
                    status=status,
                    body=body,
                    headers={str(k).lower(): str(v) for k, v in (exc.headers or {}).items()},
                )
            if status in RETRYABLE_STATUSES and attempt < attempts - 1:
                last_error = error
                time.sleep(retry_backoff * (2**attempt))
                continue
            raise error from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt < attempts - 1:
                time.sleep(retry_backoff * (2**attempt))
                continue
            raise ExternalApiError(
                f"Сетевая ошибка при обращении к {urlsplit(url).netloc}: {exc}"
            ) from exc
    raise ExternalApiError(f"Не удалось выполнить запрос к {urlsplit(url).netloc}: {last_error}")


def encode_multipart(
    fields: Sequence[tuple[str, str]] | Mapping[str, str],
    files: Sequence[tuple[str, str, bytes, str] | tuple[str, str, bytes]],
) -> tuple[bytes, str]:
    """Собирает тело ``multipart/form-data`` и заголовок Content-Type.

    ``fields`` — пары имя/значение (повторяющиеся имена допустимы, например
    ``timestamp_granularities[]``). ``files`` — кортежи
    ``(поле, имя_файла, содержимое[, content_type])``.
    """
    boundary = f"----audio-transcriber-{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    field_items = fields.items() if isinstance(fields, Mapping) else fields
    for name, value in field_items:
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        chunks.append(str(value).encode("utf-8"))
        chunks.append(b"\r\n")
    for entry in files:
        if len(entry) == 3:
            field_name, filename, content = entry
            content_type = guess_media_type(filename)
        else:
            field_name, filename, content, content_type = entry
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{field_name}"; '
            f'filename="{filename}"\r\n'.encode()
        )
        chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode())
        chunks.append(content)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def parse_json_object(response: ApiResponse, *, context: str = "API") -> dict[str, object]:
    """Разбирает JSON-объект ответа; иначе — понятная ошибка."""
    payload = response.json()
    if not isinstance(payload, dict):
        raise ExternalApiError(f"{context}: ожидался JSON-объект")
    return payload


def normalize_speaker_id(label: object) -> str:
    """Приводит метку говорящего провайдера к ``SPEAKER_NN``.

    Поддерживает целые индексы (Deepgram), буквы (AssemblyAI ``A``/``B``) и
    метки вида ``S1``/``speaker_2``. Непонятная метка сохраняется с префиксом.
    """
    if label is None:
        return "SPEAKER_00"
    text = str(label).strip()
    if not text:
        return "SPEAKER_00"
    if text.isdigit():
        return f"SPEAKER_{int(text):02d}"
    if len(text) == 1 and text.isalpha():
        return f"SPEAKER_{ord(text.upper()) - ord('A'):02d}"
    digits = "".join(ch for ch in text if ch.isdigit())
    if digits:
        return f"SPEAKER_{int(digits):02d}"
    return f"SPEAKER_{text.upper()}"


def segments_from_words(
    words: Sequence[WordTimestamp],
    *,
    max_gap: float = 1.5,
    max_duration: float = 30.0,
) -> list[TranscriptionSegment]:
    """Группирует пословные метки в укрупнённые сегменты ASR."""
    ordered = sorted((word for word in words if word.text.strip()), key=lambda w: (w.start, w.end))
    if not ordered:
        return []
    groups: list[list[WordTimestamp]] = [[ordered[0]]]
    for word in ordered[1:]:
        current = groups[-1]
        if word.start - current[-1].end > max_gap or word.end - current[0].start > max_duration:
            groups.append([word])
        else:
            current.append(word)
    segments: list[TranscriptionSegment] = []
    for group in groups:
        text = " ".join(word.text.strip() for word in group)
        probs = [word.probability for word in group if word.probability is not None]
        avg_logprob = (
            sum(math.log(max(probability, 1e-6)) for probability in probs) / len(probs)
            if probs
            else None
        )
        segments.append(
            TranscriptionSegment(
                start=float(group[0].start),
                end=float(max(group[-1].end, group[0].start)),
                text=text,
                avg_logprob=avg_logprob,
                no_speech_prob=None,
                words=list(group),
            )
        )
    return segments


def merge_speaker_segments(
    intervals: Sequence[tuple[float, float, str]],
    *,
    max_gap: float = 0.5,
) -> list:
    """Объединяет соседние интервалы одного говорящего (для диаризации API).

    Возвращает список :class:`~audio_transcriber.domain.models.SpeakerSegment`.
    Нулевые/отрицательные интервалы отбрасываются.
    """
    from audio_transcriber.domain.models import SpeakerSegment

    ordered = sorted(
        (float(start), float(end), speaker) for start, end, speaker in intervals if end > start
    )
    merged: list[SpeakerSegment] = []
    for start, end, speaker in ordered:
        if merged and merged[-1].speaker_id == speaker and start - merged[-1].end <= max_gap:
            previous = merged[-1]
            merged[-1] = SpeakerSegment(
                start=previous.start, end=max(previous.end, end), speaker_id=speaker
            )
        else:
            merged.append(SpeakerSegment(start=start, end=end, speaker_id=speaker))
    return merged
