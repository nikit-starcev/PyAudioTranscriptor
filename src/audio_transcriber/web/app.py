"""FastAPI-приложение локального веб-интерфейса.

Сервер поднимается только на ``127.0.0.1`` (см. ``audio-transcriber web``) и
отдаёт:

* REST API под ``/api`` — файлы, очередь задач, прогресс (SSE), результат,
  образцы голоса и исходное аудио с поддержкой Range;
* собранное SPA из ``web/static`` (или страницу-заглушку, если фронт не собран).

CORS не нужен: фронт и API раздаёт один и тот же origin.
"""

from __future__ import annotations

import asyncio
import errno
import hmac
import logging
import mimetypes
import os
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
import webbrowser
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from secrets import token_urlsafe
from typing import Annotated
from urllib.parse import quote, urlparse

import numpy as np
from fastapi import (
    APIRouter,
    Body,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.exception_handlers import (
    http_exception_handler,
    request_validation_exception_handler,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from audio_transcriber import __version__
from audio_transcriber import hardware as hardware_module
from audio_transcriber.cache.store import StageCache
from audio_transcriber.config.defaults import DEFAULT_ENROLLMENT_MIN_SIMILARITY
from audio_transcriber.config.settings import AppConfig
from audio_transcriber.correction.editorial import (
    Suggestion,
    apply_suggestions,
    build_suggestions,
)
from audio_transcriber.correction.morph_corrector import MorphTextCorrector
from audio_transcriber.diarization import nemo_speech_assets
from audio_transcriber.diarization.dedup import (
    DEFAULT_EMBEDDING_THRESHOLD,
    DEFAULT_NEAR_THRESHOLD,
    find_duplicate_groups,
    find_similar_samples,
)
from audio_transcriber.diarization.embeddings import (
    SpeakerEmbedder,
    embedder_available,
    resolve_embedding_model,
)
from audio_transcriber.diarization.reference import (
    ReferencePrepareOptions,
    ReferenceQuality,
    prepare_reference,
)
from audio_transcriber.diarization.samples import (
    Interval,
    normalize_sample,
    select_sample_variants,
    slice_waveform,
)
from audio_transcriber.diarization.track import (
    apply_track,
    fingerprint_intervals,
    mute_intervals,
)
from audio_transcriber.diarization.voices import (
    base_sample_name,
    collect_voice_library,
    delete_voice_sample,
    delete_voice_samples,
    merge_voice_people,
    save_reference_sample,
    save_speaker_sample,
    unique_sample_path,
)
from audio_transcriber.domain.enums import AsrBackend, ExportFormat
from audio_transcriber.domain.models import Speaker, TranscriptEntry, TranscriptionResult
from audio_transcriber.export.factory import create_exporter
from audio_transcriber.llm.client import create_llm_client, probe_openai_server
from audio_transcriber.llm.semantic import (
    load_stored_edits,
    semantic_suggestions_path,
    suggestions_from_stored_edits,
)
from audio_transcriber.protocol import ProtocolArtifacts, generate_protocol
from audio_transcriber.storage.glossary_builder import build_active_glossary
from audio_transcriber.storage.prompts_db import PromptsDB
from audio_transcriber.utils.audio import load_waveform, write_m4a, write_wav
from audio_transcriber.utils.env import binary_available
from audio_transcriber.utils.net import DEFAULT_WEB_PORT
from audio_transcriber.utils.playback import amplitude_envelope, read_duration
from audio_transcriber.utils.subprocess_registry import terminate_all_processes
from audio_transcriber.utils.text import sanitize_filename
from audio_transcriber.video.frames import VideoFileError, has_video_stream
from audio_transcriber.video.ocr import OcrUnavailableError
from audio_transcriber.video.slides import (
    SlidesExtractor,
    build_slides_payload,
    extract_slides,
    read_slides_metadata,
    slides_directory,
)
from audio_transcriber.web import assets as assets_registry
from audio_transcriber.web import deps as deps_registry
from audio_transcriber.web.actions import (
    ACTION_CORRECTION,
    ACTION_ENROLLMENT,
    ACTION_GLOSSARY,
    ACTION_PROTOCOL,
    ACTION_SLIDES,
    ActionEventBus,
    ActionProgress,
    sanitize_action_id,
)
from audio_transcriber.web.archive_api import register_archive_routes
from audio_transcriber.web.asr_device import describe_asr_device
from audio_transcriber.web.assets import (
    KIND_BINARY,
    KIND_PIP,
    AssetBatchInstaller,
    AssetSpec,
    BinaryInstaller,
    FetchFn,
    asset_payload,
    find_asset,
    managed_binary_dir,
    resolve_artifact,
)
from audio_transcriber.web.chat_api import LlmFactory, register_chat_routes
from audio_transcriber.web.config import (
    build_job_config,
    env_defaults,
    public_config,
    reference_prepare_options,
)
from audio_transcriber.web.deps import (
    DependencyInstaller,
    InstallerUnavailable,
    InstallRunner,
)
from audio_transcriber.web.doctor_api import (
    DoctorReportCache,
    build_doctor_env,
    check_hf_access,
)
from audio_transcriber.web.estimates import (
    STAGES,
    StageEstimator,
    default_weights,
    planned_stages,
    probe_duration,
)
from audio_transcriber.web.events import DEFAULT_HISTORY_LIMIT, JobEventBus
from audio_transcriber.web.glossary_api import register_glossary_routes
from audio_transcriber.web.gpu_devices import detect_gpu_devices
from audio_transcriber.web.models import (
    KIND_WHISPER,
    MODEL_CATALOG,
    DownloadBus,
    Downloader,
    HfDownloader,
    ModelDownloadManager,
    ModelEntry,
    delete_model_files,
    find_model,
    free_space,
    local_status,
    model_payload,
    resolve_target,
)
from audio_transcriber.web.nemo_speech import NemoSpeechModelDownloader, PullRunner
from audio_transcriber.web.paths import STATIC_DIR, WebPaths
from audio_transcriber.web.processed import clear_processed, is_processed
from audio_transcriber.web.prompts_api import register_prompts_routes
from audio_transcriber.web.results import (
    apply_transcript_edits,
    load_result_file,
    result_summary,
    write_result_json,
)
from audio_transcriber.web.runner import ConfigBuilder, JobRunner, PipelineFn
from audio_transcriber.web.secrets import (
    PROVIDER_KEY_FIELDS,
    SecretsError,
    SecretsStore,
    effective_api_key,
    effective_hf_token,
    effective_llm_api_key,
    effective_provider_api_key,
    mask_hf_token,
    mask_secret,
)
from audio_transcriber.web.settings import (
    HARDWARE_PRESETS,
    SettingsError,
    SettingsStore,
    apply_hardware_preset,
    settings_from_mapping,
    validate_llm_base_url,
    validate_settings,
)
from audio_transcriber.web.setup import build_setup_steps
from audio_transcriber.web.speakers import (
    apply_entry_extra_speaker,
    apply_entry_speaker_assign,
    apply_names,
    apply_speaker_changes,
    apply_split_entry,
    apply_window_reassign,
    build_speaker_segments,
    find_speaker,
    find_speaker_by_name,
    make_speaker,
    result_from_payload,
)
from audio_transcriber.web.sse import (
    SSE_HEADERS,
    parse_last_event_id,
    sse_response,
    stream_bus,
)
from audio_transcriber.web.sse import (
    sse_frame as _sse,
)
from audio_transcriber.web.storage.jobs_db import (
    STATUS_CANCELLED,
    STATUS_DONE,
    STATUS_ERROR,
    STATUS_QUEUED,
    STATUS_RUNNING,
    Job,
    JobsDB,
)
from audio_transcriber.web.voices import (
    VoiceSample,
    find_voice_sample,
    find_voice_sample_file,
    list_voice_groups,
    list_voice_samples,
)

#: Функция формирования протокола (совместима с ``generate_protocol``).
ProtocolFn = Callable[..., ProtocolArtifacts]
#: Провайдер каталога библиотеки голосов (читает актуальные настройки).
VoicesResolver = Callable[[], Path]

logger = logging.getLogger(__name__)

#: Небезопасные HTTP-методы, для которых проверяется ``Origin``/``Sec-Fetch-Site``
#: (CSRF, issue #87).
_CSRF_UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _is_cross_origin(request: Request) -> bool:
    """Похож ли запрос на межсайтовый (CSRF-защита, issue #87).

    Мягкая политика: заголовки учитываются, только если браузер их прислал
    (CLI/тесты без заголовков не затрагиваются). Блокируются ``Sec-Fetch-Site:
    cross-site`` и ``Origin`` с чужим host. Same-origin SPA проходит.
    """
    site = request.headers.get("sec-fetch-site", "").strip().casefold()
    if site == "cross-site":
        return True
    origin = request.headers.get("origin", "").strip()
    if not origin:
        return False
    try:
        parsed = urlparse(origin)
    except ValueError:
        return True
    host = request.headers.get("host", "").strip()
    if not host:
        return False
    return parsed.netloc.casefold() != host.casefold()

#: Аудио-расширения, показываемые в списке файлов.
MEDIA_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".flac",
    ".ogg",
    ".oga",
    ".m4a",
    ".aac",
    ".opus",
    ".wma",
    ".aiff",
    ".aif",
    ".amr",
    ".mp2",
    ".mpga",
    ".wv",
    ".mp4",
    ".m4v",
    ".mkv",
    ".avi",
    ".mov",
    ".webm",
    ".mpg",
    ".mpeg",
    ".wmv",
    ".ts",
    ".3gp",
}

#: MIME-типы прямой выгрузки стенограммы по форматам экспорта.
_EXPORT_MEDIA_TYPES: dict[str, str] = {
    "txt": "text/plain; charset=utf-8",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "json": "application/json",
    "srt": "application/x-subrip",
    "vtt": "text/vtt",
    "md": "text/markdown; charset=utf-8",
    "pdf": "application/pdf",
}

#: Идентификатор модели, отдаваемый OpenAI-совместимым ``GET /v1/models``.
OPENAI_MODEL_ID = "whisper-1"

#: Поддерживаемые значения ``response_format`` (OpenAI-совместимый API, #48).
OPENAI_RESPONSE_FORMATS = frozenset({"json", "text", "srt", "vtt", "verbose_json"})

#: Таймаут синхронного ожидания задачи (секунды): длинная запись обрабатывается
#: долго, поэтому ограничение щедрое; переопределяется через ``OPENAI_TIMEOUT``.
DEFAULT_OPENAI_TIMEOUT = 3600.0

#: Интервал поллинга статуса задачи в синхронном режиме (секунды).
OPENAI_POLL_INTERVAL = 0.1

#: Префикс сгенерированного ключа OpenAI-совместимого API (#110).
API_KEY_PREFIX = "sk-"

#: Минимальная длина пользовательского ключа OpenAI-совместимого API (#110).
API_KEY_MIN_LENGTH = 16


def _generate_api_key() -> str:
    """Случайный ключ OpenAI-совместимого API с префиксом ``sk-`` (#110)."""
    return f"{API_KEY_PREFIX}{token_urlsafe(32)}"


_PLACEHOLDER_HTML = """<!doctype html>
<html lang="ru">
<head><meta charset="utf-8"><title>AudioTranscriber — веб-интерфейс</title></head>
<body style="font-family: system-ui, sans-serif; max-width: 44rem; margin: 4rem auto; line-height: 1.5">
  <h1>Фронтенд не собран</h1>
  <p>Сервер запущен, API доступен по адресу <code>/api/health</code>.</p>
  <p>Чтобы собрать веб-интерфейс, выполните в каталоге проекта:</p>
  <pre style="background:#f4f4f4;padding:1rem;border-radius:6px">cd webui
npm install
npm run build</pre>
  <p>Готовые файлы попадут в <code>src/audio_transcriber/web/static/</code>.</p>
</body>
</html>
"""


class CreateJobRequest(BaseModel):
    """Тело ``POST /api/jobs``.

    ``num_speakers`` — необязательное ожидаемое число говорящих; ``None``
    (по умолчанию) — автоопределение диаризатором. ``min_speakers``/
    ``max_speakers`` задают диапазон (``None`` — без ограничения); при
    заданном ``num_speakers`` диапазон игнорируется.
    """

    path: str
    num_speakers: int | None = Field(default=None, ge=1)
    min_speakers: int | None = Field(default=None, ge=1)
    max_speakers: int | None = Field(default=None, ge=1)


class UpdateJobRequest(BaseModel):
    """Тело ``PATCH /api/jobs/{id}``: правка числа говорящих до/после запуска."""

    num_speakers: int | None = Field(default=None, ge=1)
    min_speakers: int | None = Field(default=None, ge=1)
    max_speakers: int | None = Field(default=None, ge=1)


class MergeSpec(BaseModel):
    """Одно объединение говорящих: ``source`` сливается в ``target``."""

    source: str
    target: str


class SpeakerEditsRequest(BaseModel):
    """Тело ``PATCH /api/jobs/{id}/speakers``."""

    renames: dict[str, str] = Field(default_factory=dict)
    merges: list[MergeSpec] = Field(default_factory=list)


class ToLibraryRequest(BaseModel):
    """Тело ``POST /api/jobs/{id}/speakers/{sid}/to-library``.

    ``start``/``end`` — необязательное окно исходного аудио: если заданы, в
    библиотеку сохраняется именно выбранный вариант говорящего (#25), а не
    готовый образец задачи.
    """

    name: str
    start: float | None = None
    end: float | None = None


class VoiceDedupRequest(BaseModel):
    """Тело ``POST /api/voices/dedup`` — параметры аудита дубликатов (#39).

    ``near_threshold``/``embedding_threshold`` — пороги косинусной близости
    (аудио-отпечаток и speaker-эмбеддинг). Аудио-отпечаток связывает только
    образцы одного имени, разные имена — лишь по эмбеддингам (issue #116).
    ``embeddings`` включает слой эмбеддингов, если движок доступен; без него
    кросс-именные группы не предлагаются.
    """

    near_threshold: float = Field(default=DEFAULT_NEAR_THRESHOLD, ge=0.0, le=1.0)
    embedding_threshold: float = Field(default=DEFAULT_EMBEDDING_THRESHOLD, ge=0.0, le=1.0)
    embeddings: bool = True


class VoiceMergeRequest(BaseModel):
    """Тело ``POST /api/voices/dedup/merge`` — объединить людей под одним именем.

    Все образцы ``source`` переносятся в группу ``target`` (один человек под
    разными именами → одно имя).
    """

    source: str
    target: str


class ReassignRequest(BaseModel):
    """Тело ``POST /api/jobs/{id}/speakers/{sid}/reassign`` (#40/#41).

    Окно ``[start, end)`` — выбранный вариант прослушивания (#25). Указывается
    ровно одно из двух: ``target_speaker_id`` — перенести на существующего
    говорящего (#40), ``new_name`` — создать нового и назначить ему окно (#41).
    ``split=True`` не замещает основного говорящего целиком, а добавляет
    целевого сов-говорящим репликам, частично выходящим за окно.
    """

    start: float = Field(ge=0)
    end: float = Field(gt=0)
    target_speaker_id: str | None = None
    new_name: str | None = None
    split: bool = False


class ApplyNamesRequest(BaseModel):
    """Тело ``POST /api/jobs/{id}/apply-names``."""

    min_similarity: float | None = None
    references: dict[str, str] = Field(default_factory=dict)


class TranscriptEdit(BaseModel):
    """Одна правка текста реплики: ``index`` — позиция в списке реплик."""

    index: int = Field(ge=0)
    text: str


class TranscriptEditsRequest(BaseModel):
    """Тело ``PATCH /api/jobs/{id}/transcript``.

    ``edits`` — правки текста, ``resets`` — индексы реплик, возвращаемых к
    исходному тексту. Таймкоды и говорящий не меняются.
    """

    edits: list[TranscriptEdit] = Field(default_factory=list)
    resets: list[int] = Field(default_factory=list)


class AssignSpeakerRequest(BaseModel):
    """Тело ``POST /api/jobs/{id}/transcript/assign-speaker`` (#59).

    ``indexes`` — позиции реплик в текущем результате, которым принудительно
    назначается говорящий. Цель ровно одна: существующий ``target_speaker_id``
    или ``new_name`` (новый, либо существующий с таким именем). ``co_speaker``
    добавляет цель участником наложения, не заменяя основного говорящего.
    """

    indexes: list[int] = Field(default_factory=list)
    target_speaker_id: str | None = None
    new_name: str | None = None
    co_speaker: bool = False


class SplitPart(BaseModel):
    """Говорящий одной части разрезаемой реплики (#78).

    Указывается ровно одно: существующий ``speaker_id`` или ``new_name`` (новый
    либо существующий с таким именем).
    """

    speaker_id: str | None = None
    new_name: str | None = None


class SplitEntryRequest(BaseModel):
    """Тело ``POST /api/jobs/{id}/transcript/split`` (#78).

    ``index`` — позиция реплики, ``boundary`` — момент разреза в секундах
    аудио (строго внутри реплики). ``first``/``second`` задают говорящих
    частей до и после границы.
    """

    index: int = Field(ge=0)
    boundary: float
    first: SplitPart
    second: SplitPart


class ExtraSpeakerRequest(BaseModel):
    """Тело ``POST /api/jobs/{id}/transcript/extra-speaker`` (#78).

    ``indexes`` — реплики, которым добавляется (или у которых убирается при
    ``remove=True``) второй говорящий. Цель ровно одна: ``target_speaker_id``
    или ``new_name``.
    """

    indexes: list[int] = Field(default_factory=list)
    target_speaker_id: str | None = None
    new_name: str | None = None
    remove: bool = False


class ApplyGlossaryRequest(BaseModel):
    """Тело ``POST /api/jobs/{id}/apply-glossary`` (#32).

    ``respect_edited=True`` (по умолчанию) не трогает реплики с ручными
    правками (#26): их считают и возвращают в ``skipped_edited``. При
    ``False`` матчер применяется и к тексту ручных правок.
    """

    respect_edited: bool = True


class CorrectTextRequest(BaseModel):
    """Тело ``POST /api/jobs/{id}/correct-text`` (#51).

    ``dry_run=True`` возвращает только список предложений, ничего не сохраняя.
    ``selection`` — id выбранных предложений; ``None`` — применить все.
    ``fix_common``/``check_spelling`` включают соответствующие виды проверки.
    ``check_semantic`` добавляет сохранённые предложения семантической правки
    LLM (#75), если они есть у задачи (по умолчанию выключено).
    ``respect_edited=True`` (по умолчанию) не трогает реплики с ручными правками.
    """

    dry_run: bool = False
    selection: list[str] | None = None
    fix_common: bool = True
    check_spelling: bool = True
    check_semantic: bool = False
    respect_edited: bool = True


class SettingsUpdate(BaseModel):
    """Тело ``PUT /api/settings``: частичное обновление (``None`` — не менять).

    ``hf_token`` и ``llm_api_key`` — отдельные секреты: они сохраняются не в
    ``settings.json``, а в ``web-data/secrets.json`` с правами ``0600``.
    Пустая строка удаляет секрет.
    """

    #: Идентификатор готового профиля настроек (issue #144), например ``weak``
    #: («Слабое железо»). Накладывается на текущие настройки перед остальными
    #: полями; ``None`` — профиль не применяется.
    preset: str | None = None
    glossary_enabled: bool | None = None
    glossary_db: str | None = None
    voices_dir: str | None = None
    export_formats: list[str] | None = None
    llm_enabled: bool | None = None
    llm_summary: bool | None = None
    #: Семантическая правка LLM (#75, suggest-only). Поле обязано присутствовать
    #: и здесь, и в ``WebSettings`` — иначе pydantic молча отбросит его при PUT.
    llm_correct_semantic: bool | None = None
    llm_semantic_min_confidence: float | None = None
    denoise: bool | None = None
    deep_filter_binary: str | None = None
    mark_overlap: bool | None = None
    #: Сводить кластеры с одинаковым уверенным именем в одного говорящего (#88).
    #: Поле обязано присутствовать и здесь, и в ``WebSettings`` — иначе pydantic
    #: молча отбросит его при ``PUT /api/settings``.
    merge_same_name_speakers: bool | None = None
    sentence_merge_max_gap: float | None = None
    normalize_text: bool | None = None
    clean_artifacts: bool | None = None
    enable_correction: bool | None = None
    protocol_auto: bool | None = None
    #: Извлечение слайдов из видео (#121) — опциональный пост-шаг по кнопке.
    slides_enabled: bool | None = None
    #: Пословные таймстемпы (#45).
    word_timestamps: bool | None = None
    #: Системные уведомления о завершении/ошибке/отмене веб-задачи (#35).
    notifications: bool | None = None
    hf_token: str | None = None
    asr_backend: str | None = None
    device: str | None = None
    whisper_cpp_model: str | None = None
    whisper_cpp_binary: str | None = None
    whisper_cpp_device: int | None = None
    llm_model: str | None = None
    llm_binary: str | None = None
    llm_provider: str | None = None
    llm_base_url: str | None = None
    llm_model_name: str | None = None
    llm_api_key: str | None = None
    pyannote_local_model: str | None = None
    diarization_engine: str | None = None
    nemo_speech_binary: str | None = None
    nemo_speech_lib_path: str | None = None
    nemo_speech_model: str | None = None
    nemo_speech_device: str | None = None
    diarization_estimate_enabled: bool | None = None
    diarization_estimate_seconds: float | None = None
    diarization_estimate_threshold: float | None = None
    diarization_estimate_model: str | None = None
    diarization_route_max_speakers: int | None = None
    diarization_sherpa_threshold: float | None = None
    diarization_sherpa_linkage: str | None = None
    diarization_hybrid_enabled: bool | None = None
    diarization_hybrid_window_seconds: float | None = None
    diarization_hybrid_overlap_seconds: float | None = None
    diarization_hybrid_min_speaker_seconds: float | None = None
    diarization_hybrid_linkage: str | None = None
    diarization_hybrid_threshold: float | None = None
    gigaam_model: str | None = None
    gigaam_model_path: str | None = None
    gigaam_quantization: str | None = None
    gigaam_vad: bool | None = None
    #: Режим изоляции тяжёлых движков (#143): ``off``/``subprocess``.
    engine_isolation: str | None = None
    #: Ключи внешних облачных API ASR/диаризации (#151) — секреты
    #: (``web-data/secrets.json``), не ``settings.json``. Пустая строка удаляет.
    openai_api_key: str | None = None
    deepgram_api_key: str | None = None
    assemblyai_api_key: str | None = None
    speechmatics_api_key: str | None = None
    openai_api_base_url: str | None = None
    openai_api_model: str | None = None
    deepgram_api_base_url: str | None = None
    deepgram_api_model: str | None = None
    assemblyai_api_base_url: str | None = None
    speechmatics_api_base_url: str | None = None
    external_api_timeout: float | None = None
    external_api_max_retries: int | None = None
    external_api_poll_interval: float | None = None


class CacheClearRequest(BaseModel):
    """Тело ``POST /api/cache/clear`` (#100): ручная очистка постадийного кэша.

    ``force=True`` разрешает очистку, даже когда идёт активный прогон (по
    умолчанию такие запросы отклоняются, чтобы не сбивать работающую задачу).
    """

    force: bool = False


class ProtocolRequest(BaseModel):
    """Тело ``POST /api/jobs/{id}/protocol`` (#97).

    ``prompt_id`` — необязательный шаблон промпта резюме для этого прогона;
    ``None`` — использовать активный шаблон из настроек/БД.
    """

    prompt_id: int | None = None


class AssetBatchRequest(BaseModel):
    """Тело массовых операций с внешними ресурсами (#115).

    ``keys`` — обработать только выбранные ресурсы (по умолчанию все);
    ``kind`` — фильтр вида (``binary`` — «Скачать все», ``pip`` —
    «Установить все»), ``None`` — без фильтра.
    """

    keys: list[str] | None = None
    kind: str | None = None


class HfCheckRequest(BaseModel):
    """Тело ``POST /api/doctor/hf-check``: необязательный токен для проверки.

    Если токен не передан, проверяется сохранённый (или из ``config.env``).
    """

    token: str | None = None


class LlmCheckRequest(BaseModel):
    """Тело ``POST /api/llm/check``: необязательные параметры внешней LLM.

    Если поля не переданы, берутся из сохранённых настроек (``base_url``/
    ``llm_model_name``) и секретов (API-ключ). Проверка делает лёгкий запрос
    ``GET /models`` и не сохраняет ничего.
    """

    base_url: str | None = None
    model_name: str | None = None
    api_key: str | None = None


class ApiKeyUpdate(BaseModel):
    """Тело ``POST /api/api-key`` (#110): свой ключ либо генерация нового.

    Если ``key`` не передан (``None``) — сервер генерирует случайный ключ с
    префиксом ``sk-``. Переданный ключ проверяется на минимальную длину
    (``API_KEY_MIN_LENGTH``); пустая строка отклоняется — для очистки есть
    ``DELETE /api/api-key``.
    """

    key: str | None = None


def create_app(
    *,
    paths: WebPaths | None = None,
    pipeline_fn: PipelineFn | None = None,
    config_builder: ConfigBuilder | None = None,
    protocol_fn: ProtocolFn | None = None,
    slides_fn: SlidesExtractor | None = None,
    llm_factory: LlmFactory | None = None,
    voices_dir: Path | None = None,
    downloader: Downloader | None = None,
    dep_install_runner: InstallRunner | None = None,
    asset_downloader: FetchFn | None = None,
    nemo_pull_runner: PullRunner | None = None,
    nemo_poll_interval: float | None = 0.5,
    heartbeat: float = 15.0,
    event_history_limit: int | None = DEFAULT_HISTORY_LIMIT,
    openai_api_key: str | None = None,
    openai_timeout: float | None = None,
    openai_poll_interval: float | None = None,
) -> FastAPI:
    """Собирает приложение FastAPI с изолированным окружением данных.

    ``pipeline_fn``, ``config_builder``, ``protocol_fn``, ``slides_fn`` и
    ``downloader`` подменяются в тестах, чтобы не требовать GPU/моделей, сети и
    реального ``config.env``. ``voices_dir`` позволяет подменить каталог библиотеки
    голосов (в тестах) вместо ``VOICES_DIR``; в остальных случаях он берётся
    из сохранённых настроек. ``dep_install_runner`` — заглушка запуска
    установщика пакетов (#66): в тестах реальные ``uv``/``pip`` не вызываются.
    ``nemo_pull_runner`` — аналогичная заглушка ``nemo-speech pull``; при
    ``nemo_poll_interval=None`` отключается и поток-наблюдатель за размером
    файла модели (детерминированные тесты). ``openai_api_key`` переопределяет
    ключ доступа OpenAI-совместимого API (#48) для тестов; ``openai_timeout``/
    ``openai_poll_interval`` — таймаут и шаг поллинга синхронных запросов.
    """
    resolved_paths = paths or WebPaths.default()
    resolved_paths.ensure()
    settings_store = SettingsStore(resolved_paths.settings_json)
    secrets_store = SecretsStore(resolved_paths.secrets_json)
    store = JobsDB(resolved_paths.jobs_db)
    store.initialize()
    bus = JobEventBus(heartbeat=heartbeat, history_limit=event_history_limit)
    download_bus = DownloadBus(heartbeat=heartbeat)
    # Отдельная шина прогресса длительных действий (#58): apply-names,
    # apply-glossary, correct-text, protocol. Живёт независимо от SSE задачи,
    # потому что действия выполняются уже после её завершения.
    action_bus = ActionEventBus(heartbeat=heartbeat)
    # Оценки прогресса/ETA/здоровья по истории завершённых задач (#15/#24).
    estimator = StageEstimator(store)
    # Кратковременный кэш отчёта доктора: ``/api/setup`` и ``/api/doctor``
    # частые, но выполняют тяжёлые проверки; TTL гасит всплески запросов.
    doctor_cache = DoctorReportCache()
    # Шина и менеджер автоустановки опциональных пакетов (#66): одна установка
    # за раз, прогресс — отдельным SSE-каналом ``/api/deps/events``.
    deps_bus = DownloadBus(heartbeat=heartbeat)
    dependency_installer = DependencyInstaller(
        bus=deps_bus,
        runner=dep_install_runner,
        on_success=doctor_cache.invalidate,
    )
    # Автоустановка внешних бинарников (#98): скачивание по allowlist, проверка
    # sha256, распаковка в ``web-data/bin`` и автопрописывание путей. Прогресс —
    # в ту же шину, что и pip-пакеты (``/api/assets/events`` / ``/api/deps/events``).
    binary_installer = BinaryInstaller(
        bus=deps_bus,
        bin_root=resolved_paths.bin_dir,
        settings_store=settings_store,
        fetch=asset_downloader,
        on_success=doctor_cache.invalidate,
    )
    # Скачивание модели Sortformer для nemo-speech (кнопка в «Диаризации»):
    # отдельная шина, один фоновый поток, SSE ``/api/diarization/nemo-speech/model/events``.
    nemo_bus = DownloadBus(heartbeat=heartbeat)
    nemo_downloader = NemoSpeechModelDownloader(
        bus=nemo_bus,
        runner=nemo_pull_runner,
        on_success=doctor_cache.invalidate,
        poll_interval=nemo_poll_interval,
    )

    def _install_batch_item(key: str) -> bool:
        """Ставит один ресурс для массовой операции (#115), ожидая завершения."""
        asset = find_asset(key)
        if asset is None:
            return False
        if asset.kind == KIND_PIP:
            spec = deps_registry.find_dependency(key)
            if spec is None or not deps_registry.installer_available():
                return False
            try:
                if not dependency_installer.start(spec.key, spec.spec):
                    return False
            except InstallerUnavailable:
                return False
            dependency_installer.wait()
            return dependency_installer.state(spec.key).status == deps_registry.DEP_DONE
        prefer_vulkan = settings_store.load().asr_backend == AsrBackend.WHISPER_CPP.value
        artifact = resolve_artifact(asset, prefer_vulkan=prefer_vulkan)
        if artifact is None:
            return False
        if not binary_installer.start(asset, artifact):
            return False
        binary_installer.wait()
        return binary_installer.state(asset.key).status == assets_registry.STATUS_DONE

    asset_batch = AssetBatchInstaller(_install_batch_item)

    def resolve_model_target(entry: ModelEntry) -> Path:
        return resolve_target(
            entry,
            models_root=resolved_paths.models_dir,
            settings=settings_store.load(),
        )

    downloads = ModelDownloadManager(
        models_root=resolved_paths.models_dir,
        downloader=downloader or HfDownloader(),
        resolve_target=resolve_model_target,
        bus=download_bus,
    )

    def resolve_voices() -> Path:
        if voices_dir is not None:
            return Path(voices_dir)
        return settings_store.load().resolved_voices_dir()

    def active_summary_prompt_body() -> str | None:
        """Тело активного шаблона промпта резюме (#97) или ``None``.

        Ошибки доступа к БД шаблонов не должны ронять сборку конфигурации —
        просто используется встроенный промпт.
        """
        try:
            with PromptsDB(resolved_paths.prompts_db) as prompts_db:
                prompt = prompts_db.active_prompt()
        except (sqlite3.Error, OSError) as exc:
            logger.warning("Не удалось прочитать активный шаблон резюме: %s", exc)
            return None
        return prompt.body if prompt is not None else None

    def default_config_builder(job_id: str, source_path: Path) -> AppConfig:
        overrides = settings_store.load().env_overrides()
        token = effective_hf_token(secrets_store, env_defaults())
        if token:
            overrides["HF_TOKEN"] = token
        api_key = effective_llm_api_key(secrets_store, env_defaults())
        if api_key:
            overrides["LLM_API_KEY"] = api_key
        for _field, env_name in PROVIDER_KEY_FIELDS.items():
            provider_key = effective_provider_api_key(secrets_store, env_name, env_defaults())
            if provider_key:
                overrides[env_name] = provider_key
        # Активный пользовательский шаблон промпта резюме (#97) применяется к
        # задаче при постановке; кнопка «Сформировать протокол» может переопределить.
        prompt_body = active_summary_prompt_body()
        if prompt_body:
            overrides["LLM_SUMMARY_PROMPT"] = prompt_body
        return build_job_config(
            source_path,
            output_dir=resolved_paths.results_dir / job_id,
            data_dir=resolved_paths.data_dir,
            overrides=overrides,
        )

    effective_builder = config_builder or default_config_builder
    runner = JobRunner(
        store,
        bus,
        resolved_paths,
        effective_builder,
        pipeline_fn=pipeline_fn,
        estimator=estimator,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # Подвешенные задачи прошлого процесса (running/queued вне активного
        # набора воркера) помечаем как error ещё до приёма запросов.
        runner.reconcile_orphans()
        runner.start()
        try:
            yield
        finally:
            runner.stop()
            # Гасим зарегистрированные внешние процессы (установщики пакетов,
            # nemo-speech pull и т.п.) при остановке сервера (#87): иначе
            # зависший subprocess переживёт приложение.
            terminate_all_processes()

    app = FastAPI(
        title="AudioTranscriber Web",
        version=__version__,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def csrf_guard(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Отклоняет межсайтовые state-changing запросы (CSRF, issue #87).

        Мягкая проверка ``Origin``/``Sec-Fetch-Site``: same-origin SPA и
        запросы без заголовков (CLI, тесты) проходят.
        """
        if request.method in _CSRF_UNSAFE_METHODS and _is_cross_origin(request):
            return JSONResponse(
                {"detail": "Межсайтовый запрос отклонён (CSRF)"},
                status_code=403,
            )
        return await call_next(request)

    app.state.paths = resolved_paths
    app.state.store = store
    app.state.bus = bus
    app.state.action_bus = action_bus
    app.state.runner = runner
    app.state.estimator = estimator
    app.state.settings_store = settings_store
    app.state.secrets_store = secrets_store
    app.state.voices_dir = resolve_voices()
    app.state.downloads = downloads
    app.state.download_bus = download_bus
    app.state.models_dir = resolved_paths.models_dir
    app.state.doctor_cache = doctor_cache
    app.state.dependency_installer = dependency_installer
    app.state.deps_bus = deps_bus
    app.state.binary_installer = binary_installer
    app.state.nemo_downloader = nemo_downloader
    app.state.nemo_bus = nemo_bus
    app.state.asset_batch = asset_batch
    router = APIRouter(prefix="/api")
    register_api(
        router,
        store=store,
        bus=bus,
        runner=runner,
        estimator=estimator,
        paths=resolved_paths,
        settings_store=settings_store,
        secrets_store=secrets_store,
        resolve_voices=resolve_voices,
        config_builder=effective_builder,
        protocol_fn=protocol_fn or generate_protocol,
        slides_fn=slides_fn or extract_slides,
        llm_factory=llm_factory or create_llm_client,
        downloads=downloads,
        download_bus=download_bus,
        models_root=resolved_paths.models_dir,
        action_bus=action_bus,
        doctor_cache=doctor_cache,
        dependency_installer=dependency_installer,
        deps_bus=deps_bus,
        binary_installer=binary_installer,
        nemo_downloader=nemo_downloader,
        nemo_bus=nemo_bus,
        asset_batch=asset_batch,
    )
    app.include_router(router)

    # OpenAI-совместимый API (#48) монтируется в корне и ДО SPA-фолбэка, иначе
    # catch-all `/{full_path:path}` перехватил бы `/v1/...`.
    register_openai_api(
        app,
        store=store,
        runner=runner,
        paths=resolved_paths,
        secrets_store=secrets_store,
        api_key=openai_api_key,
        timeout=openai_timeout,
        poll_interval=openai_poll_interval,
    )

    @app.get("/", response_class=HTMLResponse)
    def index() -> Response:
        return _index_response()

    @app.get("/{full_path:path}")
    def spa_fallback(full_path: str) -> Response:
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Не найдено")
        if full_path == "v1" or full_path.startswith("v1/"):
            raise HTTPException(status_code=404, detail="Не найдено")
        if full_path:
            candidate = _resolve_static_file(full_path)
            if candidate is not None:
                return FileResponse(candidate)
        return _index_response()

    return app


def _openai_timeout() -> float:
    """Таймаут синхронного ожидания задачи из ``config.env`` (``OPENAI_TIMEOUT``)."""
    raw = env_defaults().get("OPENAI_TIMEOUT", "").strip()
    if raw:
        try:
            value = float(raw)
        except ValueError:
            return DEFAULT_OPENAI_TIMEOUT
        if value > 0:
            return value
    return DEFAULT_OPENAI_TIMEOUT


def _openai_error_type(status_code: int) -> str:
    """Тип ошибки в теле OpenAI-совместимого ответа по HTTP-коду."""
    if status_code == 401:
        return "authentication_error"
    if status_code == 404:
        return "not_found_error"
    if status_code >= 500:
        return "server_error"
    return "invalid_request_error"


def _openai_text(result: TranscriptionResult) -> str:
    """Склеенный текст стенограммы (как у OpenAI — через пробел)."""
    return " ".join(entry.text.strip() for entry in result.entries if entry.text.strip())


def _openai_segment(
    entry: TranscriptEntry,
    index: int,
    *,
    include_words: bool,
    temperature: float | None,
) -> dict[str, object]:
    """Один сегмент ``verbose_json`` с доступными полями реплики."""
    segment: dict[str, object] = {
        "id": index,
        "seek": 0,
        "start": entry.start,
        "end": entry.end,
        "text": entry.text,
        "temperature": temperature if temperature is not None else 0.0,
        "avg_logprob": entry.avg_logprob,
    }
    if entry.speaker is not None or entry.extra_speakers:
        segment["speaker"] = entry.speaker_label
    if include_words:
        segment["words"] = [
            {"word": word.text, "start": word.start, "end": word.end}
            for word in entry.words
        ]
    return segment


def _export_transcript_text(
    export_format: ExportFormat, result: TranscriptionResult
) -> str:
    """Текстовая выгрузка стенограммы существующим экспортёром (во временный файл)."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="audio-transcriber-openai-"))
    try:
        target = tmp_dir / f"transcript.{export_format.value}"
        create_exporter(export_format).export(result, target)
        return target.read_text(encoding="utf-8")
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Не удалось экспортировать стенограмму: {exc}"
        ) from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _openai_response(
    response_format: str,
    result: TranscriptionResult,
    *,
    model: str,
    include_words: bool,
    temperature: float | None,
) -> Response:
    """Ответ транскрибации в запрошенном OpenAI-совместимом формате."""
    text = _openai_text(result)
    if response_format == "text":
        return PlainTextResponse(text)
    if response_format in {"srt", "vtt"}:
        export_format = ExportFormat(response_format)
        content = _export_transcript_text(export_format, result)
        media_type = "application/x-subrip" if response_format == "srt" else "text/vtt"
        return Response(content=content, media_type=media_type)
    if response_format == "verbose_json":
        return JSONResponse(
            {
                "task": "transcribe",
                "language": result.language,
                "duration": result.duration,
                "text": text,
                "model": model,
                "segments": [
                    _openai_segment(
                        entry,
                        index,
                        include_words=include_words,
                        temperature=temperature,
                    )
                    for index, entry in enumerate(result.entries)
                ],
            }
        )
    return JSONResponse({"text": text})


async def _await_openai_job(
    store: JobsDB,
    job_id: str,
    *,
    timeout: float,
    poll_interval: float,
) -> Job:
    """Ждёт терминального статуса задачи (поллинг с таймаутом, #48).

    Синхронный режим: воркер выполняет задачу в отдельном потоке, а запрос
    ждёт ``done``/``error``/``cancelled``. По истечении таймаута — ``504``.
    """
    deadline = time.monotonic() + max(timeout, 0.0)
    step = max(poll_interval, 0.01)
    while True:
        job = store.get(job_id)
        if job is None:
            raise HTTPException(status_code=500, detail="Задача обработки не найдена.")
        if job.is_terminal:
            return job
        if time.monotonic() >= deadline:
            raise HTTPException(
                status_code=504, detail="Превышено время ожидания обработки."
            )
        await asyncio.sleep(step)


def register_openai_api(
    app: FastAPI,
    *,
    store: JobsDB,
    runner: JobRunner,
    paths: WebPaths,
    secrets_store: SecretsStore,
    api_key: str | None,
    timeout: float | None,
    poll_interval: float | None,
) -> None:
    """Монтирует OpenAI-совместимый API (#48) в корне приложения.

    Реализованы ``POST /v1/audio/transcriptions`` и ``GET /v1/models``.
    Аутентификация строгая: ``Authorization: Bearer <API_KEY>``. Если ключ не
    задан (ни в ``config.env``/окружении, ни в ``web-data/secrets.json``), а
    также при несовпадении — ``401`` (строгий режим выбран намеренно: иначе
    открытый наружу эндпоинт запускал бы обработку кому угодно). Режим
    синхронный: запрос создаёт задачу, запускает её и ждёт завершения, поэтому
    для длинных записей ответ приходит долго (таймаут ``OPENAI_TIMEOUT``).

    Ключ перечитывается на каждом запросе (#110): сгенерированный в веб-UI ключ
    начинает действовать сразу, без перезапуска сервера. Явный ``api_key``
    (используется тестами) фиксирует ключ и отключает перечитывание.
    """
    wait_timeout = timeout if timeout is not None else _openai_timeout()
    step = poll_interval if poll_interval is not None else OPENAI_POLL_INTERVAL

    def require_api_key(request: Request) -> None:
        """Проверяет ``Authorization: Bearer``; иначе — ``401``."""
        if api_key is not None:
            current = api_key.strip() or None
        else:
            current = effective_api_key(secrets_store, env_defaults())
            current = current.strip() if isinstance(current, str) and current.strip() else None
        if not current:
            raise HTTPException(
                status_code=401,
                detail=(
                    "API-ключ не задан. Сгенерируйте его в веб-интерфейсе "
                    "(Настройки → API-ключ) или укажите API_KEY в config.env."
                ),
                headers={"WWW-Authenticate": "Bearer"},
            )
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.casefold() != "bearer" or not token:
            raise _invalid_bearer()
        if not hmac.compare_digest(token.encode("utf-8"), current.encode("utf-8")):
            raise _invalid_bearer()

    @app.exception_handler(HTTPException)
    async def _openai_http_error(request: Request, exc: HTTPException) -> Response:
        if not request.url.path.startswith("/v1/"):
            return await http_exception_handler(request, exc)
        return JSONResponse(
            {
                "error": {
                    "message": str(exc.detail),
                    "type": _openai_error_type(exc.status_code),
                    "code": None,
                }
            },
            status_code=exc.status_code,
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _openai_validation_error(
        request: Request, exc: RequestValidationError
    ) -> Response:
        if not request.url.path.startswith("/v1/"):
            return await request_validation_exception_handler(request, exc)
        return JSONResponse(
            {
                "error": {
                    "message": "Некорректный запрос.",
                    "type": "invalid_request_error",
                    "code": None,
                }
            },
            status_code=400,
        )

    router = APIRouter(dependencies=[Depends(require_api_key)])

    @router.get("/models")
    def list_openai_models() -> dict[str, object]:
        return {
            "object": "list",
            "data": [
                {
                    "id": OPENAI_MODEL_ID,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "local",
                }
            ],
        }

    @router.post("/audio/transcriptions")
    async def create_transcription(
        file: Annotated[UploadFile | None, File()] = None,
        model: Annotated[str, Form()] = OPENAI_MODEL_ID,
        language: Annotated[str | None, Form()] = None,
        prompt: Annotated[str | None, Form()] = None,
        response_format: Annotated[str, Form()] = "json",
        temperature: Annotated[float | None, Form()] = None,
        timestamp_granularities: Annotated[
            list[str] | None, Form(alias="timestamp_granularities[]")
        ] = None,
    ) -> Response:
        """Создаёт задачу, синхронно ждёт результат и отдаёт его в нужном формате."""
        if file is None or not (file.filename or "").strip():
            raise HTTPException(status_code=400, detail="Не передан файл (поле 'file').")
        fmt = (response_format or "json").strip().casefold()
        if fmt not in OPENAI_RESPONSE_FORMATS:
            raise HTTPException(
                status_code=400,
                detail=f"Неподдерживаемый response_format: {response_format!r}.",
            )
        granularities = {
            item.strip().casefold()
            for item in (timestamp_granularities or [])
            if isinstance(item, str) and item.strip()
        }
        upload = await _save_upload(file, paths.input_dir)
        source = Path(str(upload["path"]))
        job = store.create(
            uuid.uuid4().hex,
            source,
            language=(language.strip() or None) if isinstance(language, str) else None,
            initial_prompt=(prompt.strip() or None) if isinstance(prompt, str) else None,
        )
        if not runner.submit(job.id, source):
            raise HTTPException(
                status_code=500, detail="Не удалось поставить задачу в очередь."
            )
        final = await _await_openai_job(
            store, job.id, timeout=wait_timeout, poll_interval=step
        )
        if final.status == STATUS_ERROR:
            raise HTTPException(
                status_code=500, detail=final.error or "Обработка завершилась ошибкой."
            )
        if final.status == STATUS_CANCELLED:
            raise HTTPException(status_code=500, detail="Обработка отменена.")
        if final.status != STATUS_DONE:
            raise HTTPException(status_code=504, detail="Превышено время ожидания обработки.")
        payload = load_result_file(_result_path(paths, final))
        if payload is None:
            raise HTTPException(status_code=500, detail="Результат обработки не найден.")
        result = result_from_payload(payload, source_path=Path(final.source_path))
        return _openai_response(
            fmt,
            result,
            model=model,
            include_words="word" in granularities,
            temperature=temperature,
        )

    app.include_router(router, prefix="/v1")


def _invalid_bearer() -> HTTPException:
    """``401`` для отсутствующего/неверного заголовка авторизации."""
    return HTTPException(
        status_code=401,
        detail="Доступ запрещён: неверный или отсутствующий API-ключ.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def register_api(
    router: APIRouter,
    *,
    store: JobsDB,
    bus: JobEventBus,
    runner: JobRunner,
    estimator: StageEstimator,
    paths: WebPaths,
    settings_store: SettingsStore,
    secrets_store: SecretsStore,
    resolve_voices: VoicesResolver,
    config_builder: ConfigBuilder,
    protocol_fn: ProtocolFn,
    slides_fn: SlidesExtractor,
    llm_factory: LlmFactory,
    downloads: ModelDownloadManager,
    download_bus: DownloadBus,
    models_root: Path,
    action_bus: ActionEventBus,
    doctor_cache: DoctorReportCache,
    dependency_installer: DependencyInstaller,
    deps_bus: DownloadBus,
    binary_installer: BinaryInstaller,
    nemo_downloader: NemoSpeechModelDownloader,
    nemo_bus: DownloadBus,
    asset_batch: AssetBatchInstaller,
) -> None:
    """Регистрирует все маршруты API v1 на переданном роутере."""

    def _glossary_db_path() -> Path:
        return settings_store.load().resolved_glossary_db()

    def _prompts_db_path() -> Path:
        return paths.prompts_db

    def _prompt_body(prompt_id: int) -> str | None:
        """Тело шаблона промпта по id (для протокола по кнопке, #97)."""
        try:
            with PromptsDB(_prompts_db_path()) as prompts_db:
                prompt = prompts_db.get_prompt(prompt_id)
        except (sqlite3.Error, OSError) as exc:
            raise HTTPException(
                status_code=500, detail=f"Не удалось открыть БД шаблонов: {exc}"
            ) from exc
        return prompt.body if prompt is not None else None

    def _action_progress(
        action_id: str | None, kind: str
    ) -> ActionProgress | None:
        """Создаёт публикатор этапов действия из заголовка ``X-Action-Id``.

        ``None``, если заголовок не передан или идентификатор некорректен —
        тогда эндпоинт работает как раньше, без публикации прогресса.
        """
        clean = sanitize_action_id(action_id)
        if clean is None:
            return None
        return ActionProgress(bus=action_bus, action_id=clean, kind=kind)

    def _effective_token() -> str | None:
        return effective_hf_token(secrets_store, env_defaults())

    def _effective_llm_key() -> str | None:
        return effective_llm_api_key(secrets_store, env_defaults())

    def _provider_keys() -> dict[str, str | None]:
        return {
            field: effective_provider_api_key(secrets_store, env_name, env_defaults())
            for field, env_name in PROVIDER_KEY_FIELDS.items()
        }

    def _attach_provider_key_status(payload: dict[str, object]) -> None:
        for field, key in _provider_keys().items():
            payload[f"{field}_set"] = key is not None
            payload[f"{field}_masked"] = mask_secret(key)

    #: Последний JSON результата до переноса окна (#40/#41) — для одношаговой
    #: отмены. Хранится в памяти процесса (локальный однопользовательский
    #: сервер) и сбрасывается любой другой правкой говорящих.
    speaker_undo: dict[str, dict[str, object]] = {}

    def clear_speaker_undo(job_id: str) -> None:
        speaker_undo.pop(job_id, None)

    def failed_stage_of(job: Job) -> str | None:
        """Стадия, на которой произошёл сбой (``None`` вне статуса ``error``).

        ``stage`` при ошибке не сбрасывается и указывает, где именно упал
        прогон. Служебные значения (``queued``/``done``/``error``) стадией не
        считаются — UI по этому полю помечает нужную стадию значком ошибки.
        """
        if job.status == STATUS_ERROR and job.stage in STAGES:
            return job.stage
        return None

    def job_payload(job: Job) -> dict[str, object]:
        """Представление задачи с признаком «обрабатывается этим воркером».

        ``active=False`` у ``running``-задачи означает, что её никто не ведёт
        (осиротевшая): клиенту не стоит показывать «живой» прогресс и можно
        предлагать удаление/перезапуск. Сюда же добавляются оценки прогресса
        (``progress_percent``), ETA (``eta_seconds``/``eta_by_stage``) и
        «здоровье» задачи (``health``) — см. #15/#24.
        """
        payload = job.as_dict()
        active = runner.is_active(job.id)
        payload["active"] = active
        payload["failed_stage"] = failed_stage_of(job)
        payload.update(estimator.snapshot(job, active=active))
        return payload

    def plan_for(job_id: str, source: Path) -> list[str]:
        """План стадий по текущей конфигурации задачи (пусто при ошибке сборки).

        Служит для задач, которые ещё не запускались: воркер зафиксирует
        фактический план при старте прогона. Ошибку сборки конфигурации гасим —
        она не должна мешать созданию/постановке задачи; UI тогда покажет
        запасной полный список.
        """
        try:
            return planned_stages(config_builder(job_id, source))
        except Exception:
            logger.warning(
                "Не удалось собрать план стадий задачи %s", job_id, exc_info=True
            )
            return []

    def file_estimate_fn() -> Callable[[float | None], dict[str, object] | None]:
        """Оценщик времени файла по текущей конфигурации задач (#107).

        Собирает план стадий и дефолтные веса один раз на запрос списка; сами
        оценки по файлам считаются дёшево (длительность × веса). Конфиг строится
        напрямую из текущих настроек без требования существования входного файла
        (``require_input=False``), поэтому веса учитывают устройство. Ошибку
        сборки гасим — оценки тогда строятся по полному набору стадий без
        привязки к устройству, список файлов из-за этого падать не должен.
        """
        try:
            config = build_job_config(
                paths.input_dir / "estimate",
                output_dir=paths.results_dir / "estimate",
                data_dir=paths.data_dir,
                overrides=settings_store.load().env_overrides(),
                require_input=False,
            )
            stages = planned_stages(config)
            defaults = default_weights(config)
        except Exception:
            logger.warning(
                "Не удалось собрать конфигурацию для оценки файлов", exc_info=True
            )
            stages = list(STAGES)
            defaults = default_weights(None)

        def estimate(duration: float | None) -> dict[str, object] | None:
            return estimator.estimate(duration, stages, defaults=defaults)

        return estimate

    register_glossary_routes(router, db_path=_glossary_db_path)
    register_prompts_routes(router, db_path=_prompts_db_path)

    def _chat_db_path() -> Path:
        return paths.chat_db

    def _chat_transcript(job_id: str) -> TranscriptionResult:
        job = _require_job(store, job_id)
        payload = _require_result(paths, job)
        return result_from_payload(payload, source_path=Path(job.source_path))

    def _chat_config(job_id: str) -> AppConfig:
        job = _require_job(store, job_id)
        return config_builder(job_id, Path(job.source_path))

    register_chat_routes(
        router,
        db_path=_chat_db_path,
        resolve_transcript=_chat_transcript,
        config_for=_chat_config,
        llm_factory=llm_factory,
    )

    def _archive_result_info(job: Job) -> tuple[Path, int] | None:
        """Путь и время изменения JSON-результата задачи (``None`` — нет файла)."""
        path = _result_path(paths, job)
        try:
            return path, path.stat().st_mtime_ns
        except OSError:
            return None

    def _archive_done_jobs() -> list[Job]:
        """Задачи с готовым результатом — кандидаты на индексацию в архив."""
        return [job for job in store.list() if job.status == STATUS_DONE]

    register_archive_routes(
        router,
        db_path=lambda: paths.archive_db,
        iter_jobs=_archive_done_jobs,
        result_info=_archive_result_info,
        load_result=load_result_file,
        get_job=store.get,
    )

    @router.get("/health")
    def health(request: Request) -> dict[str, object]:
        host = getattr(request.app.state, "server_host", None)
        port = getattr(request.app.state, "server_port", None)
        return {"status": "ok", "version": __version__, "host": host, "port": port}

    @router.get("/config")
    def get_config() -> dict[str, object]:
        return public_config(input_dir=paths.input_dir, output_dir=paths.results_dir).as_dict()

    @router.get("/gpu-devices")
    def gpu_devices() -> dict[str, object]:
        """Списки GPU для человекочитаемого выбора в настройках.

        ``whisper_cpp`` — устройства Vulkan в порядке нумерации ``-dev N``;
        ``nemo_speech`` — устройства из ``nemo-speech doctor`` (``vulkan:N``);
        в каждом блоке есть ``recommended`` (дискретная карта, если найдена).
        """
        env = dict(env_defaults())
        overrides = settings_store.load().env_overrides()
        env.update({key: value for key, value in overrides.items() if value})
        return detect_gpu_devices(env)

    @router.get("/asr/device")
    def asr_device() -> dict[str, object]:
        """Устройство распознавания речи для индикатора в UI (#72).

        Для whisper.cpp определяется по Vulkan-бэкенду и перечисленным GPU;
        для GigaAM/faster-whisper — по настройке ``DEVICE``. Ответ содержит
        готовую подпись (``label``) и пометку, что денойз и диаризация всегда
        выполняются на CPU.
        """
        env = dict(env_defaults())
        overrides = settings_store.load().env_overrides()
        env.update({key: value for key, value in overrides.items() if value})
        return describe_asr_device(env).as_dict()

    @router.get("/hardware")
    def get_hardware() -> dict[str, object]:
        """Определённое железо и рекомендованные настройки (#146).

        Возвращает конфигурацию (CPU/RAM/GPU/диск) и рекомендацию с обоснованием
        «нашли / предлагаем / потому что». Ничего не применяет: предложенный набор
        полей (``recommendation.apply``) пользователь подтверждает в UI, и он
        попадает в ``PUT /api/settings`` вместе с ``preset``.
        """
        settings = settings_store.load()
        profile = hardware_module.detect_hardware(disk_path=paths.models_dir)
        available_models = frozenset(
            entry.id
            for entry in MODEL_CATALOG
            if entry.kind == KIND_WHISPER
            and local_status(
                entry, resolve_target(entry, models_root=models_root, settings=settings)
            ).present
        )
        available_binaries = frozenset(
            key
            for key, binary in (
                ("whisper-cli", settings.whisper_cpp_binary),
                ("llama-server", settings.llm_binary),
                ("deep-filter", settings.deep_filter_binary),
                ("nemo-speech", settings.nemo_speech_binary),
            )
            if binary_available(binary)
        )
        recommendation = hardware_module.recommend_hardware(
            profile,
            available_models=available_models,
            available_binaries=available_binaries,
        )
        return {
            "hardware": profile.as_dict(),
            "recommendation": recommendation.as_dict(),
            "available_models": sorted(available_models),
        }

    @router.get("/settings")
    def get_settings() -> dict[str, object]:
        settings = settings_store.load()
        payload = settings.as_dict()
        payload["input_dir"] = str(paths.input_dir)
        payload["output_dir"] = str(paths.results_dir)
        payload["glossary_db_path"] = str(settings.resolved_glossary_db())
        payload["voices_dir_resolved"] = str(resolve_voices())
        payload["hardware_presets"] = _hardware_presets_payload()
        token = _effective_token()
        payload["hf_token_set"] = token is not None
        payload["hf_token_masked"] = mask_hf_token(token)
        api_key = _effective_llm_key()
        payload["llm_api_key_set"] = api_key is not None
        payload["llm_api_key_masked"] = mask_secret(api_key)
        _attach_provider_key_status(payload)
        return payload

    @router.put("/settings")
    def put_settings(payload: SettingsUpdate) -> dict[str, object]:
        current = settings_store.load()
        updates = payload.model_dump(exclude_none=True)
        preset = updates.pop("preset", None)
        token_requested = "hf_token" in updates
        raw_token = updates.pop("hf_token", None)
        api_key_requested = "llm_api_key" in updates
        raw_api_key = updates.pop("llm_api_key", None)
        provider_keys_requested = {
            field: updates.pop(field) for field in PROVIDER_KEY_FIELDS if field in updates
        }
        try:
            base = (
                apply_hardware_preset(
                    current, preset, whisper_model=_preset_whisper_model(models_root, preset)
                )
                if preset is not None
                else current
            )
            merged = settings_from_mapping(updates, base=base)
            validate_settings(merged)
            saved = settings_store.save(merged)
            if token_requested:
                secrets_store.set_hf_token(raw_token)
            if api_key_requested:
                secrets_store.set_llm_api_key(raw_api_key)
            for field, raw_value in provider_keys_requested.items():
                secrets_store.set_provider_api_key(field, raw_value)
        except (SettingsError, SecretsError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        # Настройки/секреты могли повлиять на результат проверок — сбрасываем кэш.
        doctor_cache.invalidate()
        result = saved.as_dict()
        result["input_dir"] = str(paths.input_dir)
        result["output_dir"] = str(paths.results_dir)
        result["glossary_db_path"] = str(saved.resolved_glossary_db())
        result["voices_dir_resolved"] = str(resolve_voices())
        result["hardware_presets"] = _hardware_presets_payload()
        token = _effective_token()
        result["hf_token_set"] = token is not None
        result["hf_token_masked"] = mask_hf_token(token)
        api_key = _effective_llm_key()
        result["llm_api_key_set"] = api_key is not None
        result["llm_api_key_masked"] = mask_secret(api_key)
        _attach_provider_key_status(result)
        return result

    def _api_key_status() -> dict[str, object]:
        """Статус ключа OpenAI-совместимого API (#110).

        ``source`` — откуда взят действующий ключ: ``secrets`` (переопределяет
        ``config.env``) или ``env`` (``API_KEY`` из ``config.env``/окружения).
        ``key`` отдаётся открыто: сервер локальный и ``/api`` рассчитан на
        одного пользователя; ответ помечается ``Cache-Control: no-store``.
        """
        env_value = (env_defaults().get("API_KEY") or "").strip() or None
        stored = secrets_store.get_api_key()
        effective = stored or env_value
        if stored:
            source = "secrets"
        elif env_value:
            source = "env"
        else:
            source = None
        return {
            "set": effective is not None,
            "source": source,
            "secret_set": stored is not None,
            "key": effective,
            "masked": mask_secret(effective),
        }

    def _api_key_response() -> JSONResponse:
        return JSONResponse(_api_key_status(), headers={"Cache-Control": "no-store"})

    @router.get("/api-key")
    def get_api_key() -> Response:
        """Статус и действующий ключ OpenAI-совместимого API (#110)."""
        return _api_key_response()

    @router.post("/api-key")
    def create_api_key(payload: ApiKeyUpdate | None = None) -> Response:
        """Генерирует случайный ключ или сохраняет переданный (#110)."""
        requested = payload.key if payload is not None else None
        if requested is not None:
            candidate = requested.strip()
            if not candidate:
                raise HTTPException(
                    status_code=400,
                    detail="Пустой ключ. Для очистки используйте DELETE /api/api-key.",
                )
            if len(candidate) < API_KEY_MIN_LENGTH:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Слишком короткий ключ: минимум {API_KEY_MIN_LENGTH} символов."
                    ),
                )
            key = candidate
        else:
            key = _generate_api_key()
        try:
            secrets_store.set_api_key(key)
        except SecretsError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        doctor_cache.invalidate()
        return _api_key_response()

    @router.delete("/api-key")
    def delete_api_key() -> Response:
        """Очищает сохранённый ключ OpenAI-совместимого API (#110)."""
        try:
            secrets_store.set_api_key(None)
        except SecretsError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        doctor_cache.invalidate()
        return _api_key_response()

    @router.get("/doctor")
    def get_doctor() -> dict[str, object]:
        """Отчёт о готовности (те же проверки, что у CLI ``doctor``)."""
        config_path, env = build_doctor_env(settings_store, secrets_store, paths)
        return doctor_cache.get(config_path, env)

    @router.post("/doctor/recheck")
    def recheck_doctor() -> dict[str, object]:
        """Повторная диагностика готовности («Проверить снова»)."""
        config_path, env = build_doctor_env(settings_store, secrets_store, paths)
        return doctor_cache.refresh(config_path, env)

    @router.post("/doctor/hf-check")
    def hf_check(payload: HfCheckRequest | None = None) -> dict[str, object]:
        """Мягкая проверка HF-токена: ``ok`` / ``no_access`` / ``no_token``.

        Если в теле передан токен, проверяется именно он (для проверки до
        сохранения); иначе — сохранённый секрет или значение из ``config.env``.
        """
        requested = payload.token if payload is not None else None
        token = requested.strip() if isinstance(requested, str) and requested.strip() else None
        if token is None:
            token = _effective_token()
        return check_hf_access(token).as_dict()

    @router.post("/llm/check")
    def llm_check(payload: LlmCheckRequest | None = None) -> dict[str, object]:
        """Мягкая проверка доступности внешней OpenAI-совместимой LLM.

        Делает ``GET /models`` по переданному ``base_url`` (или сохранённому в
        настройках). Ничего не сохраняет и не роняет сервер: результат —
        ``{"status": "ok"|"error"|"no_url", "message": ..., "models": [...]}``.
        """
        settings = settings_store.load()
        requested_url = payload.base_url if payload is not None else None
        base_url = (
            requested_url.strip()
            if isinstance(requested_url, str) and requested_url.strip()
            else settings.llm_base_url
        )
        if not base_url:
            return {
                "status": "no_url",
                "message": "Не задан базовый URL внешней LLM",
                "models": [],
            }
        # SSRF-защита (issue #87): base_url из тела не доверяем на слово —
        # допускаем только http(s) с хостом и без link-local/метаданных.
        try:
            validate_llm_base_url(base_url)
        except SettingsError as exc:
            return {"status": "error", "message": str(exc), "models": []}
        requested_key = payload.api_key if payload is not None else None
        api_key = (
            requested_key.strip()
            if isinstance(requested_key, str) and requested_key.strip()
            else _effective_llm_key()
        )
        ok, message, models = probe_openai_server(base_url, api_key=api_key)
        return {
            "status": "ok" if ok else "error",
            "message": message,
            "models": models,
        }

    @router.get("/diarization/nemo-speech/detect")
    def detect_nemo_speech() -> dict[str, object]:
        """Ищет бинарник nemo-speech и каталог ``lib/`` рядом с ним.

        Помимо путей возвращает версию и GPU-устройства найденного бинарника
        (проба ``--version``/``doctor``). Пустой список кандидатов — мягкая
        деградация: пользователю нужно указать путь вручную.
        """
        settings = settings_store.load()
        candidates = nemo_speech_assets.detect_candidates(settings.nemo_speech_binary)
        return {
            "candidates": [candidate.as_dict() for candidate in candidates],
            "current": {
                "binary": settings.nemo_speech_binary,
                "lib_path": settings.nemo_speech_lib_path,
                "model": settings.nemo_speech_model,
            },
            "recommended": candidates[0].binary if candidates else None,
            "found": bool(candidates),
        }

    @router.get("/diarization/nemo-speech/model")
    def nemo_speech_model_status() -> dict[str, object]:
        """Локальный статус модели Sortformer: наличие, путь, размер, загрузка."""
        settings = settings_store.load()
        payload = nemo_speech_assets.model_status(settings.nemo_speech_model).as_dict()
        payload["download"] = nemo_downloader.state().as_dict()
        payload["binary"] = {
            "configured": settings.nemo_speech_binary,
            "available": binary_available(settings.nemo_speech_binary),
        }
        return payload

    @router.post("/diarization/nemo-speech/model/download", status_code=202)
    def download_nemo_speech_model() -> dict[str, object]:
        """Запускает ``nemo-speech pull`` в фоне (прогресс — SSE ``.../model/events``)."""
        settings = settings_store.load()
        if not binary_available(settings.nemo_speech_binary):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Сначала укажите или найдите бинарник nemo-speech "
                    "(поле «Бинарник nemo-speech»)."
                ),
            )
        if nemo_downloader.is_running():
            raise HTTPException(status_code=409, detail="Загрузка модели уже выполняется")
        started = nemo_downloader.start(
            binary=settings.nemo_speech_binary,
            model=settings.nemo_speech_model,
            lib_path=settings.nemo_speech_lib_path or None,
        )
        if not started:
            raise HTTPException(status_code=409, detail="Загрузка модели уже выполняется")
        return {"status": "downloading", "model": settings.nemo_speech_model}

    @router.get("/diarization/nemo-speech/model/events")
    async def nemo_speech_model_events(
        last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    ) -> StreamingResponse:
        """SSE-поток загрузки модели Sortformer (история + живой поток)."""
        after = parse_last_event_id(last_event_id)
        return sse_response(stream_bus(nemo_bus, after))

    @router.get("/setup")
    def get_setup() -> dict[str, object]:
        """План мастера первого запуска: шаги, варианты железа, нужные модели."""
        settings = settings_store.load()
        config_path, env = build_doctor_env(settings_store, secrets_store, paths)
        report = doctor_cache.get(config_path, env)
        models = [
            model_payload(
                entry,
                models_root=models_root,
                settings=settings,
                state=downloads.state(entry.id),
            )
            for entry in MODEL_CATALOG
        ]
        return build_setup_steps(
            settings=settings,
            report=report,
            models=models,
            hf_token_set=_effective_token() is not None,
        )

    @router.get("/deps")
    def list_deps() -> dict[str, object]:
        """Опциональные пакеты: доступность, устанавливаемость и статус операции."""
        available = deps_registry.installer_available()
        items: list[dict[str, object]] = []
        for spec in deps_registry.DEPENDENCIES:
            state = dependency_installer.state(spec.key)
            payload: dict[str, object] = dict(spec.as_dict())
            payload.update(
                {
                    "installed": deps_registry.module_available(spec.module),
                    "installable": available,
                    "status": state.status,
                    "message": state.message,
                    "error": state.error,
                }
            )
            items.append(payload)
        return {"deps": items, "installer": deps_registry.installer_name()}

    @router.post("/deps/{key}/install", status_code=202)
    def install_dependency(key: str) -> dict[str, object]:
        """Ставит пакет из allowlist (прогресс — ``/api/deps/events``, одна за раз)."""
        spec = deps_registry.find_dependency(key)
        if spec is None:
            raise HTTPException(status_code=404, detail="Неизвестная зависимость")
        if not deps_registry.installer_available():
            raise HTTPException(
                status_code=400,
                detail=(
                    "Не найден установщик (uv/pip). Установите uv "
                    "(https://docs.astral.sh/uv/) или модуль pip."
                ),
            )
        if dependency_installer.is_running():
            raise HTTPException(status_code=409, detail="Установка уже выполняется")
        try:
            started = dependency_installer.start(spec.key, spec.spec)
        except InstallerUnavailable as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not started:
            raise HTTPException(status_code=409, detail="Установка уже выполняется")
        return {"key": spec.key, "status": "running"}

    @router.get("/deps/events")
    async def deps_events(
        last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    ) -> StreamingResponse:
        """SSE-поток прогресса установки: история (с учётом ``Last-Event-ID``), затем эфир."""
        after = parse_last_event_id(last_event_id)
        return sse_response(stream_bus(deps_bus, after))

    def _prefer_vulkan() -> bool:
        """Vulkan-вариант бинарников выбирается на ветке AMD/Vulkan (whisper-cpp)."""
        return settings_store.load().asr_backend == AsrBackend.WHISPER_CPP.value

    def _asset_payloads() -> list[dict[str, object]]:
        settings = settings_store.load()
        prefer_vulkan = _prefer_vulkan()
        items: list[dict[str, object]] = []
        for asset in assets_registry.ASSETS:
            if asset.kind == KIND_BINARY:
                state = binary_installer.state(asset.key)
                items.append(
                    asset_payload(
                        asset,
                        bin_root=paths.bin_dir,
                        settings=settings,
                        status=state.status,
                        message=state.message,
                        error=state.error,
                        bytes_done=state.bytes_done,
                        total=state.total,
                        fraction=state.fraction if state.status != "idle" else None,
                        prefer_vulkan=prefer_vulkan,
                    )
                )
                continue
            dep_state = dependency_installer.state(asset.key)
            items.append(
                asset_payload(
                    asset,
                    bin_root=paths.bin_dir,
                    settings=settings,
                    status=dep_state.status,
                    message=dep_state.message,
                    error=dep_state.error,
                )
            )
        return items
    @router.get("/assets")
    def list_assets() -> dict[str, object]:
        """Единый реестр внешних ресурсов (#98): пакеты и бинарники."""
        return {
            "assets": _asset_payloads(),
            "installer": deps_registry.installer_name(),
            "bin_dir": str(paths.bin_dir),
        }

    @router.post("/assets/{key}/install", status_code=202)
    def install_asset(key: str) -> dict[str, object]:
        """Ставит внешний ресурс из allowlist (прогресс — ``/api/assets/events``)."""
        asset = find_asset(key)
        if asset is None:
            raise HTTPException(status_code=404, detail="Неизвестный внешний ресурс")
        running = (
            dependency_installer.is_running()
            or binary_installer.is_running()
            or asset_batch.is_running()
        )
        if asset.kind == KIND_PIP:
            spec = deps_registry.find_dependency(asset.key)
            if spec is None:
                raise HTTPException(status_code=404, detail="Неизвестная зависимость")
            if not deps_registry.installer_available():
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Не найден установщик (uv/pip). Установите uv "
                        "(https://docs.astral.sh/uv/) или модуль pip."
                    ),
                )
            if running:
                raise HTTPException(status_code=409, detail="Установка уже выполняется")
            try:
                started = dependency_installer.start(spec.key, spec.spec)
            except InstallerUnavailable as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if not started:
                raise HTTPException(status_code=409, detail="Установка уже выполняется")
            return {"key": asset.key, "kind": KIND_PIP, "status": "running"}

        artifact = resolve_artifact(asset, prefer_vulkan=_prefer_vulkan())
        if artifact is None:
            raise HTTPException(
                status_code=400,
                detail=asset.manual_hint or "Для вашей ОС/архитектуры нет готового артефакта.",
            )
        if running:
            raise HTTPException(status_code=409, detail="Установка уже выполняется")
        if not binary_installer.start(asset, artifact):
            raise HTTPException(status_code=409, detail="Установка уже выполняется")
        return {
            "key": asset.key,
            "kind": KIND_BINARY,
            "status": "running",
            "artifact": artifact.as_dict(),
        }

    @router.post("/assets/install-all")
    def install_all_assets(payload: AssetBatchRequest | None = None) -> dict[str, object]:
        """Ставит все отсутствующие внешние ресурсы из allowlist (#115).

        Фильтры необязательны: ``kind`` ограничивает вид ресурса
        (``binary`` — «Скачать все», ``pip`` — «Установить все»), ``keys`` —
        конкретные ресурсы. Установка идёт последовательно в фоне (по одному,
        как и одиночные установки); прогресс — по SSE ``/api/assets/events``.
        """
        if (
            dependency_installer.is_running()
            or binary_installer.is_running()
            or asset_batch.is_running()
        ):
            raise HTTPException(status_code=409, detail="Установка уже выполняется")
        requested = set(payload.keys) if payload and payload.keys else None
        kind = payload.kind if payload else None
        if kind not in (None, KIND_BINARY, KIND_PIP):
            raise HTTPException(status_code=400, detail="Неизвестный вид внешнего ресурса")
        settings = settings_store.load()
        prefer_vulkan = _prefer_vulkan()
        started: list[str] = []
        skipped: list[dict[str, str]] = []
        installable_pip = deps_registry.installer_available()
        for asset in assets_registry.ASSETS:
            if requested is not None and asset.key not in requested:
                continue
            if kind is not None and asset.kind != kind:
                continue
            info = asset_payload(
                asset,
                bin_root=paths.bin_dir,
                settings=settings,
                prefer_vulkan=prefer_vulkan,
            )
            if info["installed"]:
                skipped.append({"key": asset.key, "reason": "уже установлено"})
                continue
            if asset.kind == KIND_BINARY and not info["downloadable"]:
                skipped.append({"key": asset.key, "reason": "нет готового артефакта"})
                continue
            if asset.kind == KIND_PIP and not installable_pip:
                skipped.append({"key": asset.key, "reason": "не найден установщик (uv/pip)"})
                continue
            started.append(asset.key)
        if requested is not None:
            known = {asset.key for asset in assets_registry.ASSETS}
            for unknown in sorted(requested - known):
                skipped.append({"key": unknown, "reason": "неизвестный ресурс"})
        if started and not asset_batch.start(started):
            raise HTTPException(status_code=409, detail="Установка уже выполняется")
        return {"started": started, "skipped": skipped, "running": bool(started)}

    @router.get("/assets/events")
    async def assets_events(
        last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    ) -> StreamingResponse:
        """SSE-поток установки внешних ресурсов (общая шина с ``/api/deps``)."""
        after = parse_last_event_id(last_event_id)
        return sse_response(stream_bus(deps_bus, after))

    def _remove_binary_asset(asset: AssetSpec) -> tuple[int, str, str]:
        """Удаляет установленный бинарник; возвращает ``(код, причина, путь)``.

        Удаляются только файлы внутри ``bin_dir`` (каталог ``<key>`` или
        каталог найденного бинарника). Путь разрешается с разворачиванием
        симлинков; выход наружу отклоняется (issue #86). Внешний бинарник
        (из ``PATH`` или пользовательского пути) не удаляется — ``400`` с
        пояснением, чтобы случайно не снести системный файл.
        """
        if binary_installer.active_key() == asset.key:
            return 409, "Идёт установка ресурса — дождитесь завершения", ""
        candidate = paths.bin_dir / asset.key
        if candidate.is_symlink():
            return 400, "Недопустимый путь ресурса", ""
        settings = settings_store.load()
        directory = managed_binary_dir(asset, bin_root=paths.bin_dir, settings=settings)
        if directory is not None:
            try:
                shutil.rmtree(directory)
            except OSError as exc:
                logger.warning("Не удалось удалить ресурс %s: %s", asset.key, exc)
                return 409, "Не удалось удалить ресурс — возможно, он используется", ""
            binary_installer.clear(asset, directory)
            logger.info("Ресурс %s удалён из %s", asset.key, directory)
            return 200, "", str(directory)
        installed = assets_registry.asset_binary_path(
            asset, bin_root=paths.bin_dir, settings=settings
        )
        if installed is None:
            return 404, "Ресурс не установлен", ""
        return (
            400,
            "Ресурс установлен вне служебного каталога — удалите файл вручную",
            str(installed),
        )

    @router.delete("/assets/{key}")
    def delete_asset(key: str) -> dict[str, object]:
        """Удаляет установленный бинарный ресурс из служебного каталога (#106/#115).

        Работает для всех установленных бинарников: удаляется каталог
        ``bin_dir/<key>`` либо каталог найденного бинарника внутри ``bin_dir``.
        Коды: ``404`` — ресурс неизвестен или не установлен, ``400`` — не
        бинарник или внешний путь вне ``bin_dir``, ``409`` — идёт установка
        (в т.ч. массовая) или каталог занят.
        """
        asset = find_asset(key)
        if asset is None:
            raise HTTPException(status_code=404, detail="Неизвестный внешний ресурс")
        if asset.kind != KIND_BINARY:
            raise HTTPException(
                status_code=400,
                detail="Удаление поддерживается только для бинарных ресурсов",
            )
        if asset_batch.is_running():
            raise HTTPException(
                status_code=409, detail="Идёт массовая установка — дождитесь завершения"
            )
        code, reason, path = _remove_binary_asset(asset)
        if code != 200:
            raise HTTPException(status_code=code, detail=reason)
        return {"deleted": asset.key, "path": path}

    @router.post("/assets/delete-all")
    def delete_all_assets(payload: AssetBatchRequest | None = None) -> dict[str, object]:
        """Удаляет все установленные (или выбранные ``keys``) бинарники (#115).

        Безопасность: удаляются только файлы внутри служебного каталога;
        внешние бинарники (``PATH``/пользовательский путь) пропускаются с
        причиной. Инструкции-компоненты без артефактов (tesseract, nemo-speech)
        приложением не устанавливаются — в массовое удаление не попадают.
        Ошибки по отдельным ресурсам не прерывают остальные.
        """
        if asset_batch.is_running():
            raise HTTPException(
                status_code=409, detail="Идёт массовая установка — дождитесь завершения"
            )
        requested = set(payload.keys) if payload and payload.keys else None
        settings = settings_store.load()
        targets: list[AssetSpec] = []
        failed: list[dict[str, str]] = []
        for asset in assets_registry.ASSETS:
            if requested is not None and asset.key not in requested:
                continue
            if asset.kind != KIND_BINARY:
                if requested is not None:
                    failed.append(
                        {"key": asset.key, "reason": "удаление только для бинарных ресурсов"}
                    )
                continue
            if requested is None:
                if not asset.artifacts:
                    # Инструкция без артефактов: приложение не ставит — не удаляет.
                    continue
                info = asset_payload(
                    asset,
                    bin_root=paths.bin_dir,
                    settings=settings,
                    prefer_vulkan=_prefer_vulkan(),
                )
                if not info["installed"]:
                    continue
            targets.append(asset)
        if requested is not None:
            known = {asset.key for asset in assets_registry.ASSETS}
            for unknown in sorted(requested - known):
                failed.append({"key": unknown, "reason": "неизвестный ресурс"})
        deleted: list[str] = []
        for asset in targets:
            code, reason, _path = _remove_binary_asset(asset)
            if code == 200:
                deleted.append(asset.key)
            else:
                failed.append({"key": asset.key, "reason": reason})
        return {"deleted": deleted, "failed": failed, "requested": len(targets)}

    def _cache_stats() -> tuple[int, int]:
        """Число файлов и суммарный размер общего постадийного кэша.

        Каталог кэша плоский: по одному ``<stage>-<key>.json`` (и, для денойза,
        ``.wav``) на запись. Ошибки доступа не роняют эндпоинт — считаем, что
        файлов нет.
        """
        directory = paths.cache_dir
        files = 0
        total = 0
        try:
            entries = list(directory.glob("*"))
        except OSError:
            return 0, 0
        for entry in entries:
            try:
                if entry.is_file():
                    files += 1
                    total += entry.stat().st_size
            except OSError:
                continue
        return files, total

    @router.get("/cache")
    def get_cache() -> dict[str, object]:
        """Состояние общего постадийного кэша конвейера (#100)."""
        files, total = _cache_stats()
        return {
            "directory": str(paths.cache_dir),
            "files": files,
            "bytes": total,
            "active_jobs": sorted(runner.active_job_ids()),
        }

    @router.post("/cache/clear")
    def clear_cache(payload: CacheClearRequest | None = None) -> dict[str, object]:
        """Очищает общий постадийный кэш конвейера (#100).

        По умолчанию не трогает кэш, пока воркер ведёт хотя бы одну задачу:
        очистка во время прогона заставит активную задачу пересчитывать стадии
        заново. ``force=true`` снимает это ограничение. Возвращает число
        удалённых файлов (``StageCache.clear``).
        """
        force = bool(payload.force) if payload is not None else False
        active = sorted(runner.active_job_ids())
        if active and not force:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Идёт обработка задач ({len(active)}). Очистка кэша сбросит "
                    "промежуточные результаты активного прогона — дождитесь "
                    "завершения или подтвердите принудительную очистку."
                ),
            )
        removed = StageCache(paths.cache_dir).clear()
        logger.info("Кэш очищен через веб-интерфейс: удалено %d файл(ов)", removed)
        return {
            "removed": removed,
            "directory": str(paths.cache_dir),
            "active_jobs": active,
            "forced": force,
        }

    @router.get("/models")
    def list_models() -> dict[str, object]:
        """Каталог моделей с локальным статусом, прогрессом и свободным местом."""
        settings = settings_store.load()
        entries = [
            model_payload(
                entry,
                models_root=models_root,
                settings=settings,
                state=downloads.state(entry.id),
            )
            for entry in MODEL_CATALOG
        ]
        return {
            "models": entries,
            "disk": {"free": free_space(models_root), "models_dir": str(models_root)},
        }

    @router.get("/models/events")
    async def models_events(
        last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    ) -> StreamingResponse:
        """SSE-поток прогресса скачивания (сначала история, затем живой поток).

        При переподключении браузер присылает ``Last-Event-ID`` последнего
        полученного события — отдаём из истории только более новые, чтобы не
        дублировать уже обработанное. Первое подключение (заголовка нет)
        получает всю историю и видит актуальное состояние загрузок.
        """
        after = parse_last_event_id(last_event_id)
        return sse_response(stream_bus(download_bus, after))

    @router.post("/models/{model_id}/download", status_code=202)
    def start_model_download(model_id: str) -> dict[str, object]:
        """Запускает фоновое скачивание модели (прогресс — ``/api/models/events``)."""
        entry = find_model(model_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Модель не найдена")
        if downloads.is_running(model_id):
            raise HTTPException(status_code=409, detail="Модель уже скачивается")
        token = _effective_token()
        if entry.gated and not token:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Для этой модели нужен токен Hugging Face — получите его и "
                    "сохраните в настройках."
                ),
            )
        target = resolve_target(
            entry, models_root=models_root, settings=settings_store.load()
        )
        remaining = max(entry.approx_size - local_status(entry, target).size, 0)
        available = free_space(models_root)
        if available and remaining and available < remaining:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Недостаточно места на диске: нужно ещё ~{_format_size(remaining)}, "
                    f"свободно ~{_format_size(available)}."
                ),
            )
        if not downloads.start(entry, token=token):
            raise HTTPException(status_code=409, detail="Модель уже скачивается")
        return {"id": model_id, "status": "downloading", "fraction": 0.0}

    @router.post("/models/{model_id}/cancel")
    def cancel_model_download(model_id: str) -> dict[str, object]:
        """Просит прервать активное скачивание модели."""
        if find_model(model_id) is None:
            raise HTTPException(status_code=404, detail="Модель не найдена")
        if not downloads.cancel(model_id):
            raise HTTPException(status_code=409, detail="Модель не скачивается")
        return {"id": model_id, "status": "cancelled"}

    @router.delete("/models/{model_id}")
    def remove_model(model_id: str) -> dict[str, object]:
        """Удаляет локальные файлы модели (нельзя во время скачивания)."""
        entry = find_model(model_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Модель не найдена")
        if downloads.is_running(model_id):
            raise HTTPException(
                status_code=409, detail="Нельзя удалить модель во время скачивания"
            )
        target = resolve_target(
            entry, models_root=models_root, settings=settings_store.load()
        )
        removed = delete_model_files(entry, target)
        return {"deleted": model_id, "removed": removed}

    @router.get("/files")
    def list_files(include_processed: bool = False) -> list[dict[str, object]]:
        """Список загруженных файлов.

        По умолчанию обработанные файлы (issue #16) скрыты; ``include_processed=
        true`` показывает и их — с полем ``processed``, чтобы UI мог выделить
        группу «Обработанные» и предложить возврат. Каждый файл получает поле
        ``estimate`` — примерную оценку времени обработки до запуска (#107).
        """
        return _list_files(
            paths.input_dir,
            include_processed=include_processed,
            estimate_fn=file_estimate_fn(),
        )

    @router.post("/files/upload", status_code=201)
    async def upload_file(file: Annotated[UploadFile, File()]) -> dict[str, object]:
        return await _save_upload(file, paths.input_dir)

    @router.delete("/files/{name}")
    def delete_file(name: str) -> dict[str, object]:
        """Удаляет загруженный файл внутри каталога загрузок."""
        target = _resolve_upload_file(paths, name)
        for job in store.list():
            if job.status == STATUS_RUNNING and _same_file(
                Path(job.source_path), target
            ):
                raise HTTPException(
                    status_code=409,
                    detail="Файл используется выполняющейся задачей",
                )
        try:
            target.unlink()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Файл не найден") from exc
        except OSError as exc:
            raise HTTPException(
                status_code=500, detail=f"Не удалось удалить файл: {exc}"
            ) from exc
        # Удаляем и sidecar-маркер, иначе он останется «висеть» для нового файла
        # с тем же именем (issue #16).
        clear_processed(target)
        return {"deleted": target.name}

    @router.post("/files/{name}/restore")
    def restore_file(name: str) -> dict[str, object]:
        """Снимает метку «обработан» — возвращает файл в основной список (#16).

        Идемпотентно: повторный вызов для невыделенного файла тоже успешен.
        """
        target = _resolve_upload_file(paths, name)
        clear_processed(target)
        return {"restored": target.name, "processed": False}

    @router.get("/jobs")
    def list_jobs(include_deleted: bool = False) -> list[dict[str, object]]:
        """Список задач; ``include_deleted=true`` — вместе с мягко удалёнными (#30)."""
        return [
            job_payload(job) for job in store.list(include_deleted=include_deleted)
        ]

    @router.post("/jobs", status_code=201)
    def create_job(payload: CreateJobRequest) -> dict[str, object]:
        source = _resolve_input_path(paths, payload.path)
        _validate_speaker_range(payload.min_speakers, payload.max_speakers)
        job = store.create(
            uuid.uuid4().hex,
            source,
            num_speakers=payload.num_speakers,
            min_speakers=payload.min_speakers,
            max_speakers=payload.max_speakers,
        )
        plan = plan_for(job.id, source)
        if plan:
            job = store.update(job.id, planned_stages=plan) or job
        return job_payload(job)

    @router.patch("/jobs/{job_id}")
    def update_job(job_id: str, payload: UpdateJobRequest) -> dict[str, object]:
        """Меняет число говорящих задачи (``null`` — авто) до/после запуска."""
        job = _require_job(store, job_id)
        if job.status == STATUS_RUNNING and runner.is_active(job_id):
            raise HTTPException(status_code=409, detail="Задача уже выполняется")
        speech_fields = {"num_speakers", "min_speakers", "max_speakers"}
        provided = payload.model_fields_set & speech_fields
        if not provided:
            raise HTTPException(status_code=400, detail="Нет полей для обновления")
        # Диапазон проверяем по итоговым (слитым со строкой) значениям.
        effective_min = (
            payload.min_speakers if "min_speakers" in provided else job.min_speakers
        )
        effective_max = (
            payload.max_speakers if "max_speakers" in provided else job.max_speakers
        )
        _validate_speaker_range(effective_min, effective_max)
        updates = {field_name: getattr(payload, field_name) for field_name in provided}
        updated = store.update(job_id, **updates)
        return job_payload(updated) if updated is not None else job_payload(job)

    @router.get("/jobs/{job_id}")
    def job_details(job_id: str) -> dict[str, object]:
        job = _require_job(store, job_id)
        payload = job_payload(job)
        payload["summary"] = None
        result = load_result_file(_result_path(paths, job))
        if result is not None:
            payload["summary"] = result_summary(result)
        return payload

    @router.post("/jobs/{job_id}/run")
    def run_job(job_id: str) -> dict[str, object]:
        job = _require_job(store, job_id)
        if job.deleted:
            raise HTTPException(
                status_code=409, detail="Задача удалена — сначала восстановите её"
            )
        if job.status == STATUS_RUNNING and runner.is_active(job_id):
            raise HTTPException(status_code=409, detail="Задача уже выполняется")
        source = Path(job.source_path)
        if not source.is_file():
            raise HTTPException(status_code=400, detail="Исходный файл не найден")
        store.update(
            job_id,
            status=STATUS_QUEUED,
            stage=STATUS_QUEUED,
            fraction=0.0,
            error=None,
            started_at=None,
            finished_at=None,
            stage_started_at=None,
            stage_times=[],
            # Актуальный план по текущим настройкам: воркер подтвердит его при
            # старте прогона (настройки могли измениться с прошлого запуска).
            planned_stages=plan_for(job_id, source),
        )
        if not runner.submit(job_id, source):
            raise HTTPException(status_code=409, detail="Задача уже в очереди")
        updated = store.get(job_id)
        return job_payload(updated) if updated is not None else job_payload(job)

    @router.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, object]:
        """Останавливает активную задачу.

        Возвращает ``cancelled`` сразу (флаг отмены выставлен, дочерние
        процессы погашены); терминальный статус ``cancelled`` воркер проставит
        по завершении потока задачи. Для неактивной/уже завершённой задачи —
        409, чтобы клиент не считал отменённой то, что не выполняется.
        """
        _require_job(store, job_id)
        if not runner.is_active(job_id) or not runner.cancel(job_id):
            raise HTTPException(status_code=409, detail="Задача не выполняется")
        return {"id": job_id, "status": STATUS_CANCELLED}

    @router.delete("/jobs/{job_id}")
    def delete_job(job_id: str, purge: bool = False) -> dict[str, object]:
        """Мягко удаляет задачу; ``?purge=true`` — окончательно с артефактами (#30).

        Мягкое удаление только помечает задачу (``deleted_at``), скрывая её из
        обычного списка и сохраняя результат/образцы — запись можно вернуть
        через ``POST /jobs/{id}/restore``. Окончательное удаление (``purge``)
        стирает запись и её артефакты безвозвратно. Активную задачу (воркер её
        ведёт) удалять нельзя — сначала остановить (409).
        """
        job = _require_job(store, job_id)
        # 409 — для реально активного прогона (в очереди или в работе). Осиротевшую
        # ``running``-задачу (воркер её не ведёт) удалять можно.
        if runner.is_active(job_id):
            raise HTTPException(status_code=409, detail="Нельзя удалить выполняющуюся задачу")
        if purge:
            _remove_job_artifacts(paths, job)
            store.purge(job_id)
            bus.clear(job_id)
            return {"purged": job_id}
        updated = store.soft_delete(job_id)
        return job_payload(updated) if updated is not None else job_payload(job)

    @router.post("/jobs/{job_id}/restore")
    def restore_job(job_id: str) -> dict[str, object]:
        """Возвращает мягко удалённую задачу в обычный список (#30). Идемпотентно."""
        job = _require_job(store, job_id)
        updated = store.restore(job_id)
        return job_payload(updated) if updated is not None else job_payload(job)

    @router.get("/jobs/{job_id}/result")
    def job_result(job_id: str) -> Response:
        job = _require_job(store, job_id)
        result = load_result_file(_result_path(paths, job))
        if result is None:
            raise HTTPException(status_code=404, detail="Результат ещё не готов")
        return JSONResponse(result)

    @router.patch("/jobs/{job_id}/transcript")
    def edit_transcript(job_id: str, payload: TranscriptEditsRequest) -> Response:
        """Правит текст реплик вручную и перезаписывает JSON результата (#26).

        Меняется только ``text``; таймкоды и говорящий остаются прежними. У
        изменённых реплик выставляется пометка ``edited``; ``resets``
        возвращают реплику к сохранённому исходному тексту. Правки сохраняются
        в файл результата и потому попадают в экспорт и протокол.
        """
        job = _require_job(store, job_id)
        result = _require_result(paths, job)
        entries = result.get("entries")
        if not isinstance(entries, list):
            raise HTTPException(status_code=400, detail="В результате нет реплик")
        count = len(entries)
        edits: dict[int, str] = {}
        for edit in payload.edits:
            if edit.index >= count:
                raise HTTPException(
                    status_code=400, detail=f"Реплика #{edit.index} не найдена"
                )
            edits[edit.index] = edit.text
        resets: list[int] = []
        for index in payload.resets:
            if index < 0 or index >= count:
                raise HTTPException(
                    status_code=400, detail=f"Реплика #{index} не найдена"
                )
            resets.append(index)
        if not edits and not resets:
            raise HTTPException(status_code=400, detail="Не указано ни одной правки")
        try:
            updated = apply_transcript_edits(result, edits=edits, resets=resets)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _write_result(paths, job, updated)
        return JSONResponse(updated)

    @router.post("/jobs/{job_id}/transcript/assign-speaker")
    def assign_entry_speaker(job_id: str, payload: AssignSpeakerRequest) -> Response:
        """Принудительно назначает говорящего выбранным репликам (#59).

        Индексы — позиции реплик в текущем результате. Цель ровно одна:
        существующий ``target_speaker_id`` или ``new_name`` (новый либо
        существующий с таким именем). ``co_speaker=True`` добавляет цель
        участником наложения, не заменяя основного говорящего. Ручные правки
        текста (#26), таймкоды и вычисленные флаги реплик сохраняются;
        доступна одношаговая отмена через ``POST /jobs/{id}/speakers/undo``.
        """
        job = _require_job(store, job_id)
        raw = _require_result(paths, job)
        entries = raw.get("entries")
        if not isinstance(entries, list):
            raise HTTPException(status_code=400, detail="В результате нет реплик")
        count = len(entries)
        indexes: list[int] = []
        for index in payload.indexes:
            if index < 0 or index >= count:
                raise HTTPException(
                    status_code=400, detail=f"Реплика #{index} не найдена"
                )
            if index not in indexes:
                indexes.append(index)
        if not indexes:
            raise HTTPException(status_code=400, detail="Не выбрано ни одной реплики")
        target_id = (payload.target_speaker_id or "").strip()
        new_name = (payload.new_name or "").strip()
        if bool(target_id) == bool(new_name):
            raise HTTPException(
                status_code=400,
                detail="Укажите ровно одно: говорящего или имя нового",
            )
        source = Path(job.source_path)
        result = result_from_payload(raw, source_path=source)
        created: dict[str, str] | None = None
        if target_id:
            target = find_speaker(result, target_id)
            if target is None:
                raise HTTPException(status_code=404, detail="Говорящий не найден")
        else:
            existing = find_speaker_by_name(result, new_name)
            if existing is not None:
                target = existing
            else:
                target = make_speaker(result, new_name)
                created = {"id": target.id, "display_name": target.display_name}
        try:
            new_result, changes = apply_entry_speaker_assign(
                raw, indexes=indexes, target=target, co_speaker=payload.co_speaker
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not changes:
            raise HTTPException(
                status_code=400,
                detail="Выбранные реплики уже принадлежат этому говорящему",
            )
        _write_result(paths, job, new_result)
        speaker_undo[job_id] = raw
        return JSONResponse(
            {
                "result": new_result,
                "changes": [change.as_dict() for change in changes],
                "target_speaker_id": target.id,
                "created_speaker": created,
                "indexes": indexes,
            }
        )

    @router.post("/jobs/{job_id}/transcript/split")
    def split_entry_route(job_id: str, payload: SplitEntryRequest) -> Response:
        """Разрезает реплику по времени на двух говорящих (#78).

        ``index`` — позиция реплики, ``boundary`` — момент разреза (секунды
        аудио, строго внутри реплики). Текст делится по пословным таймкодам,
        иначе — пропорционально времени; ручные правки текста (#26) не теряются.
        Цели частей задаются ровно одним из ``speaker_id``/``new_name``; новые
        говорящие создаются и попадают в список говорящих. Результат
        сохраняется, доступна одношаговая отмена (``POST .../speakers/undo``).
        """
        job = _require_job(store, job_id)
        raw = _require_result(paths, job)
        entries = raw.get("entries")
        if not isinstance(entries, list):
            raise HTTPException(status_code=400, detail="В результате нет реплик")
        if payload.index >= len(entries):
            raise HTTPException(
                status_code=400, detail=f"Реплика #{payload.index} не найдена"
            )
        source = Path(job.source_path)
        result = result_from_payload(raw, source_path=source)
        first, first_created = _resolve_split_part(result, payload.first)
        if first_created is not None:
            result = replace(result, speakers=[*result.speakers, first])
        second, second_created = _resolve_split_part(result, payload.second)
        try:
            new_payload, _parts = apply_split_entry(
                raw,
                source_path=source,
                index=payload.index,
                boundary=payload.boundary,
                first_speaker=first,
                second_speaker=second,
                samples=_result_samples(raw),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _write_result(paths, job, new_payload)
        speaker_undo[job_id] = raw
        created = [item for item in (first_created, second_created) if item is not None]
        return JSONResponse(
            {
                "result": new_payload,
                "index": payload.index,
                "boundary": payload.boundary,
                "first_speaker_id": first.id,
                "second_speaker_id": second.id,
                "created_speakers": created,
            }
        )

    @router.post("/jobs/{job_id}/transcript/extra-speaker")
    def extra_speaker_route(job_id: str, payload: ExtraSpeakerRequest) -> Response:
        """Добавляет или убирает второго говорящего у реплик (#78).

        ``indexes`` — позиции реплик. При ``remove=False`` цель становится
        участником наложения (``extra_speakers``), метка реплики принимает вид
        «Имя1 + Имя2», основной говорящий не меняется. При ``remove=True`` цель
        убирается из участников наложения. Цель ровно одна: существующий
        ``target_speaker_id`` или ``new_name``. Ручные правки текста (#26)
        сохраняются, доступна одношаговая отмена.
        """
        job = _require_job(store, job_id)
        raw = _require_result(paths, job)
        entries = raw.get("entries")
        if not isinstance(entries, list):
            raise HTTPException(status_code=400, detail="В результате нет реплик")
        indexes: list[int] = []
        for index in payload.indexes:
            if index < 0 or index >= len(entries):
                raise HTTPException(
                    status_code=400, detail=f"Реплика #{index} не найдена"
                )
            if index not in indexes:
                indexes.append(index)
        if not indexes:
            raise HTTPException(status_code=400, detail="Не выбрано ни одной реплики")
        target_id = (payload.target_speaker_id or "").strip()
        new_name = (payload.new_name or "").strip()
        if bool(target_id) == bool(new_name):
            raise HTTPException(
                status_code=400,
                detail="Укажите ровно одно: говорящего или имя нового",
            )
        source = Path(job.source_path)
        result = result_from_payload(raw, source_path=source)
        created: dict[str, str] | None = None
        if target_id:
            target = find_speaker(result, target_id)
            if target is None:
                raise HTTPException(status_code=404, detail="Говорящий не найден")
        else:
            existing = find_speaker_by_name(result, new_name)
            if existing is not None:
                target = existing
            elif payload.remove:
                raise HTTPException(status_code=404, detail="Говорящий не найден")
            else:
                target = make_speaker(result, new_name)
                created = {"id": target.id, "display_name": target.display_name}
        try:
            new_payload, changes = apply_entry_extra_speaker(
                raw,
                source_path=source,
                indexes=indexes,
                target=target,
                remove=payload.remove,
                samples=_result_samples(raw),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not changes:
            detail = (
                "У выбранных реплик нет этого второго говорящего"
                if payload.remove
                else "Выбранные реплики уже содержат этого говорящего"
            )
            raise HTTPException(status_code=400, detail=detail)
        _write_result(paths, job, new_payload)
        speaker_undo[job_id] = raw
        return JSONResponse(
            {
                "result": new_payload,
                "changes": [change.as_dict() for change in changes],
                "target_speaker_id": target.id,
                "created_speaker": created,
                "indexes": indexes,
                "removed": payload.remove,
            }
        )

    @router.post("/jobs/{job_id}/apply-glossary")
    def apply_glossary(
        job_id: str,
        payload: ApplyGlossaryRequest | None = None,
        action_id: Annotated[str | None, Header(alias="X-Action-Id")] = None,
    ) -> Response:
        """Применяет матчер глоссария к текущему результату без распознавания (#32).

        Источник терминов — актуальная ``GlossaryDB`` (включённые источники) с
        совместимостью с текстовыми глоссариями (см.
        :func:`~audio_transcriber.storage.glossary_builder.build_active_glossary`).
        Матчер детерминированный, LLM не требуется. Результат перезаписывается,
        повторный запуск идемпотентен. Реплики с ручными правками (#26) по
        умолчанию не трогаются — они считаются в ``skipped_edited``.
        """
        progress = _action_progress(action_id, ACTION_GLOSSARY)
        job = _require_job(store, job_id)
        result = _require_result(paths, job)
        entries = result.get("entries")
        if not isinstance(entries, list):
            raise HTTPException(status_code=400, detail="В результате нет реплик")
        respect_edited = payload.respect_edited if payload is not None else True
        source = Path(job.source_path)
        if progress is not None:
            progress.emit("prepare", "Подготовка глоссария", 0.2)
        try:
            config = config_builder(job_id, source)
            glossary = build_active_glossary(config)
        except Exception as exc:  # noqa: BLE001 — БД/пути могут быть недоступны
            if progress is not None:
                progress.fail(f"Глоссарий недоступен: {exc}")
            return _glossary_apply_error(result, f"Глоссарий недоступен: {exc}")
        if glossary is None or len(glossary) == 0:
            if progress is not None:
                progress.fail("Глоссарий пуст: нет включённых терминов")
            return _glossary_apply_error(
                result, "Глоссарий пуст: нет включённых терминов"
            )

        updated_entries: list[object] = []
        details: list[dict[str, object]] = []
        skipped_edited = 0
        replacements_total = 0
        total = len(entries)
        step = max(1, total // 50)
        if progress is not None:
            progress.emit("process", f"Обработка реплик: 0/{total}", 0.25)
        for index, raw in enumerate(entries):
            if not isinstance(raw, Mapping):
                updated_entries.append(raw)
                continue
            item = dict(raw)
            if respect_edited and item.get("edited"):
                skipped_edited += 1
                updated_entries.append(item)
                continue
            text = item.get("text")
            if not isinstance(text, str) or not text.strip():
                updated_entries.append(item)
                continue
            new_text, replacements = glossary.correct_text(text)
            if replacements and new_text != text:
                item["text"] = new_text
                replacements_total += len(replacements)
                details.append(
                    {
                        "index": index,
                        "before": text,
                        "after": new_text,
                        "replacements": [
                            {"before": before, "after": after}
                            for before, after in replacements
                        ],
                    }
                )
            updated_entries.append(item)
            if progress is not None and ((index + 1) % step == 0 or index + 1 == total):
                progress.emit(
                    "process",
                    f"Обработка реплик: {index + 1}/{total}",
                    0.25 + 0.7 * (index + 1) / total,
                )
        updated: dict[str, object] = dict(result)
        if replacements_total:
            updated["entries"] = updated_entries
            _write_result(paths, job, updated)
        if progress is not None:
            progress.done(f"Готово: применено замен — {replacements_total}")
        return JSONResponse(
            {
                "result": updated,
                "replacements": replacements_total,
                "details": details,
                "skipped_edited": skipped_edited,
                "terms": len(glossary),
                "error": None,
            }
        )

    @router.post("/jobs/{job_id}/correct-text")
    def correct_text(
        job_id: str,
        payload: CorrectTextRequest | None = None,
        action_id: Annotated[str | None, Header(alias="X-Action-Id")] = None,
    ) -> Response:
        """Редакторская проверка/исправление текущего текста (#51).

        Правила частых ошибок (пунктуация/пробелы/тире) и консервативная
        орфография по морфологии. При ``dry_run`` возвращает список предложений
        с «принять/отклонить»; при применении накладывает выбранные (``selection``
        или все) и сохраняет результат. Реплики с ручными правками (#26) по
        умолчанию не трогаются.
        """
        job = _require_job(store, job_id)
        result = _require_result(paths, job)
        entries = result.get("entries")
        if not isinstance(entries, list):
            raise HTTPException(status_code=400, detail="В результате нет реплик")
        request = payload or CorrectTextRequest()
        if (
            not request.fix_common
            and not request.check_spelling
            and not request.check_semantic
        ):
            raise HTTPException(
                status_code=400, detail="Не выбран ни один вид проверки"
            )
        progress = _action_progress(action_id, ACTION_CORRECTION)

        corrector = MorphTextCorrector() if request.check_spelling else None
        groups: dict[int, list[Suggestion]] = {}
        skipped_edited = 0
        total = len(entries)
        step = max(1, total // 50)
        if progress is not None:
            progress.emit("analyze", f"Поиск правок: 0/{total}", 0.05)
        for index, raw in enumerate(entries):
            if not isinstance(raw, Mapping):
                continue
            if request.respect_edited and raw.get("edited"):
                skipped_edited += 1
                continue
            text = raw.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            items = build_suggestions(
                text,
                entry_index=index,
                fix_common=request.fix_common,
                check_spelling=request.check_spelling,
                corrector=corrector,
            )
            if items:
                groups[index] = items
            if progress is not None and ((index + 1) % step == 0 or index + 1 == total):
                progress.emit(
                    "analyze",
                    f"Поиск правок: {index + 1}/{total}",
                    0.05 + 0.85 * (index + 1) / total,
                )

        if request.check_semantic:
            # Предложения семантической правки LLM (#75) сохранены на прогоне
            # рядом с результатом. Позиции LLM не используем — заново
            # локализуем ``before`` в текущем тексте; ничего не применяем сами.
            for suggestion in _stored_semantic_suggestions(
                config_builder, job_id, job, entries, respect_edited=request.respect_edited
            ):
                groups.setdefault(suggestion.index, []).append(suggestion)

        suggestions = [item for group in groups.values() for item in group]

        if request.dry_run:
            if progress is not None:
                progress.done(f"Готово: найдено правок — {len(suggestions)}")
            return JSONResponse(
                {
                    "result": dict(result),
                    "suggestions": [item.as_dict() for item in suggestions],
                    "applied": [],
                    "applied_count": 0,
                    "skipped_edited": skipped_edited,
                    "error": None,
                }
            )

        selected = (
            set(request.selection)
            if request.selection is not None
            else {item.id for item in suggestions}
        )
        if progress is not None:
            progress.emit("apply", f"Применение правок: 0/{len(groups)}", 0.9)
        updated_entries: list[object] = list(entries)
        applied_items: list[dict[str, object]] = []
        group_total = len(groups)
        for position, (index, group) in enumerate(groups.items(), start=1):
            chosen = [item for item in group if item.id in selected]
            if not chosen:
                continue
            raw = entries[index]
            if not isinstance(raw, Mapping):
                continue
            text = raw.get("text")
            if not isinstance(text, str):
                continue
            new_text, applied = apply_suggestions(text, chosen)
            if not applied:
                continue
            item = dict(raw)
            item["text"] = new_text
            updated_entries[index] = item
            applied_items.extend(item.as_dict() for item in applied)
            if progress is not None and (position % step == 0 or position == group_total):
                progress.emit(
                    "apply",
                    f"Применение правок: {position}/{group_total}",
                    0.9 + 0.1 * position / max(1, group_total),
                )
        updated: dict[str, object] = dict(result)
        if applied_items:
            updated["entries"] = updated_entries
            _write_result(paths, job, updated)
        # После применения возвращаем пустой список: оставшиеся (отклонённые)
        # предложения лучше пересобрать заново — смещения текста изменились.
        if progress is not None:
            progress.done(f"Готово: применено правок — {len(applied_items)}")
        return JSONResponse(
            {
                "result": updated,
                "suggestions": [],
                "applied": applied_items,
                "applied_count": len(applied_items),
                "skipped_edited": skipped_edited,
                "error": None,
            }
        )

    @router.post("/jobs/{job_id}/protocol")
    def job_protocol(
        job_id: str,
        action_id: Annotated[str | None, Header(alias="X-Action-Id")] = None,
        request_body: Annotated[ProtocolRequest | None, Body()] = None,
    ) -> dict[str, object]:
        """Формирует протокол по текущему результату (резюме + экспорт).

        Синхронный вызов: FastAPI выполняет его в рабочем потоке, поэтому
        остальные запросы не блокируются. LLM-резюме считается по актуальной
        стенограмме — уже с применёнными именами говорящих. Если клиент передал
        ``X-Action-Id``, этапы (подготовка → LLM → экспорт) публикуются в шину
        действий для индикатора прогресса (#58). Необязательное тело
        ``{"prompt_id": N}`` выбирает шаблон промпта резюме для этого прогона
        (#97); без него берётся активный шаблон.
        """
        progress = _action_progress(action_id, ACTION_PROTOCOL)
        job = _require_job(store, job_id)
        if job.status != STATUS_DONE:
            raise HTTPException(status_code=409, detail="Результат ещё не готов")
        source = Path(job.source_path)
        if not source.is_file():
            raise HTTPException(status_code=400, detail="Исходный файл не найден")
        payload = _require_result(paths, job)
        try:
            if progress is not None:
                progress.emit("prepare", "Подготовка стенограммы", 0.1)
            config = config_builder(job_id, source)
            if request_body is not None and request_body.prompt_id is not None:
                body = _prompt_body(request_body.prompt_id)
                if body is None:
                    raise HTTPException(status_code=404, detail="Шаблон промпта не найден")
                config.llm_summary_prompt = body
            result = result_from_payload(payload, source_path=source)
            artifacts = protocol_fn(
                config, result, on_progress=progress.as_callback() if progress else None
            )
        except HTTPException as exc:
            if progress is not None:
                progress.fail(f"Протокол не сформирован: {exc.detail}")
            raise
        except Exception as exc:
            if progress is not None:
                progress.fail(f"Не удалось сформировать протокол: {exc}")
            raise HTTPException(
                status_code=500, detail=f"Не удалось сформировать протокол: {exc}"
            ) from exc
        updated = _store_protocol(paths, job, payload, artifacts)
        if progress is not None:
            progress.done("Протокол сформирован")
        return {
            "paths": [str(path) for path in artifacts.paths],
            "summary": artifacts.summary,
            "protocol": updated,
        }

    def _require_slides_enabled() -> None:
        """404, если извлечение слайдов выключено флагом ``SLIDES_ENABLED``."""
        if not settings_store.load().slides_enabled:
            raise HTTPException(
                status_code=404,
                detail="Извлечение слайдов отключено (SLIDES_ENABLED)",
            )

    def _slides_directory(job: Job) -> Path:
        """Sidecar-каталог слайдов задачи: ``<results>/<job_id>/<stem>.slides``."""
        source = Path(job.source_path)
        return slides_directory(paths.results_dir / job.id, source)

    @router.post("/jobs/{job_id}/slides")
    def job_slides(
        job_id: str,
        action_id: Annotated[str | None, Header(alias="X-Action-Id")] = None,
    ) -> dict[str, object]:
        """Извлекает слайды из видео задачи (синхронно, по кнопке, #121).

        Ошибки: ``404`` — нет задачи/результата/видеодорожки либо фича
        выключена; ``503`` — не найден OCR-движок (RapidOCR/Tesseract).
        Результат: ``{"slides": [...], "total": N}``; кадры отдаются отдельным
        эндпоинтом ``GET .../slides/{index}/image``. ``X-Action-Id`` публикует
        этапы в шину действий (индикатор прогресса).
        """
        _require_slides_enabled()
        job = _require_job(store, job_id)
        _require_result(paths, job)
        source = Path(job.source_path)
        if not source.is_file():
            raise HTTPException(status_code=404, detail="Исходный файл не найден")
        if not has_video_stream(source):
            raise HTTPException(status_code=404, detail="В исходном файле нет видеодорожки")
        progress = _action_progress(action_id, ACTION_SLIDES)
        config = config_builder(job_id, source)
        try:
            artifacts = slides_fn(
                config, on_progress=progress.as_callback() if progress is not None else None
            )
        except OcrUnavailableError as exc:
            if progress is not None:
                progress.fail(str(exc))
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except VideoFileError as exc:
            if progress is not None:
                progress.fail(str(exc))
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            if progress is not None:
                progress.fail(f"Не удалось извлечь слайды: {exc}")
            raise HTTPException(
                status_code=500, detail=f"Не удалось извлечь слайды: {exc}"
            ) from exc
        metadata = read_slides_metadata(artifacts.directory)
        if metadata is None:
            metadata = {"slides": [slide.as_dict() for slide in artifacts.slides]}
        if progress is not None:
            progress.done("Слайды извлечены")
        return build_slides_payload(metadata, job_id=job_id)

    @router.get("/jobs/{job_id}/slides")
    def job_slides_get(job_id: str) -> dict[str, object]:
        """Отдаёт ранее извлечённые слайды задачи (``404``, если их нет)."""
        _require_slides_enabled()
        job = _require_job(store, job_id)
        _require_result(paths, job)
        metadata = read_slides_metadata(_slides_directory(job))
        if metadata is None:
            raise HTTPException(status_code=404, detail="Слайды ещё не извлечены")
        return build_slides_payload(metadata, job_id=job_id)

    @router.get("/jobs/{job_id}/slides/{index}/image")
    def job_slide_image(job_id: str, index: int) -> Response:
        """Отдаёт PNG ключевого кадра слайда (``image/png``)."""
        _require_slides_enabled()
        job = _require_job(store, job_id)
        _require_result(paths, job)
        directory = _slides_directory(job)
        metadata = read_slides_metadata(directory)
        if metadata is None:
            raise HTTPException(status_code=404, detail="Слайды ещё не извлечены")
        image_name = _slide_image_name(metadata, index)
        if image_name is None:
            raise HTTPException(status_code=404, detail="Слайд не найден")
        image_path = _resolve_within(directory, directory / image_name)
        if image_path is None or not image_path.is_file():
            raise HTTPException(status_code=404, detail="Кадр слайда не найден")
        return FileResponse(image_path, media_type="image/png", filename=image_path.name)

    @router.get("/jobs/{job_id}/summary")
    def job_summary(job_id: str) -> dict[str, object]:
        job = _require_job(store, job_id)
        payload = _require_result(paths, job)
        summary = payload.get("summary")
        return {"summary": summary if isinstance(summary, str) else None}

    @router.get("/jobs/{job_id}/protocol/download")
    def protocol_download(job_id: str, fmt: str = "txt") -> Response:
        job = _require_job(store, job_id)
        value = fmt.strip().casefold()
        if value not in {"txt", "docx"}:
            raise HTTPException(status_code=400, detail="fmt должен быть txt или docx")
        target = _protocol_file(paths, job, value)
        if target is None:
            raise HTTPException(status_code=404, detail="Протокол ещё не сформирован")
        media_type = (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            if value == "docx"
            else "text/plain"
        )
        return FileResponse(target, media_type=media_type, filename=target.name)

    @router.get("/jobs/{job_id}/export")
    def job_export(job_id: str, fmt: str = "txt", highlight: bool = False) -> Response:
        """Прямая выгрузка стенограммы в выбранном формате (без протокола).

        Переиспользует текущий JSON результата (уже с применёнными именами
        говорящих) и существующие экспортёры ``export/*``. Резюме **не**
        вычисляется: отдаётся именно стенограмма, а не протокол. Файл
        собирается во временном каталоге — результаты задачи не перезаписываются.
        ``highlight`` включает пословную подсветку в субтитрах (srt/vtt), если
        у реплик есть пословные таймстемпы (#45).
        """
        job = _require_job(store, job_id)
        value = fmt.strip().casefold()
        try:
            export_format = ExportFormat(value)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail="fmt должен быть txt, docx, json, srt, vtt, md или pdf",
            ) from exc
        payload = _require_result(paths, job)
        source = Path(job.source_path)
        result = result_from_payload(payload, source_path=source)
        # Это выгрузка стенограммы, а не протокол: резюме не добавляем.
        result.summary = None
        tmp_dir = Path(tempfile.mkdtemp(prefix="audio-transcriber-export-"))
        target = tmp_dir / f"{source.stem}.{value}"
        try:
            create_exporter(export_format, highlight_words=highlight).export(result, target)
        except Exception as exc:  # сбой экспорта не должен ронять сервер
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise HTTPException(
                status_code=500, detail=f"Не удалось экспортировать стенограмму: {exc}"
            ) from exc
        return FileResponse(
            target,
            media_type=_EXPORT_MEDIA_TYPES[value],
            filename=target.name,
            background=BackgroundTask(shutil.rmtree, tmp_dir, ignore_errors=True),
        )

    @router.get("/jobs/{job_id}/samples/{speaker_id}")
    def job_sample(job_id: str, speaker_id: str) -> Response:
        job = _require_job(store, job_id)
        result = load_result_file(_result_path(paths, job))
        if result is None:
            raise HTTPException(status_code=404, detail="Результат ещё не готов")
        samples = result.get("samples")
        relative = samples.get(speaker_id) if isinstance(samples, dict) else None
        if not isinstance(relative, str) or not relative:
            raise HTTPException(status_code=404, detail="Образец не найден")
        sample_path = (paths.data_dir / relative).resolve()
        if not sample_path.is_relative_to(paths.data_dir.resolve()) or not sample_path.is_file():
            raise HTTPException(status_code=404, detail="Образец не найден")
        return FileResponse(sample_path, media_type="audio/wav", filename=sample_path.name)

    @router.get("/jobs/{job_id}/samples")
    def job_samples(job_id: str) -> list[dict[str, object]]:
        """Метаданные образцов голоса говорящих задачи (длительность, размер)."""
        job = _require_job(store, job_id)
        result = load_result_file(_result_path(paths, job))
        if result is None:
            raise HTTPException(status_code=404, detail="Результат ещё не готов")
        items: list[dict[str, object]] = []
        for speaker_id, relative in _result_samples(result).items():
            sample_path = _sample_path(paths, relative)
            if sample_path is None or not sample_path.is_file():
                items.append({"speaker_id": speaker_id, "duration": 0.0, "size": 0})
                continue
            items.append(
                {
                    "speaker_id": speaker_id,
                    "duration": round(read_duration(sample_path), 2),
                    "size": sample_path.stat().st_size,
                }
            )
        return items

    @router.patch("/jobs/{job_id}/speakers")
    def edit_speakers(job_id: str, payload: SpeakerEditsRequest) -> Response:
        """Переименовать/объединить говорящих и перезаписать JSON результата."""
        job = _require_job(store, job_id)
        result = _require_result(paths, job)
        renames = {
            speaker_id: name.strip()
            for speaker_id, name in payload.renames.items()
            if speaker_id and name.strip()
        }
        merges = [
            (merge.source, merge.target)
            for merge in payload.merges
            if merge.source and merge.target and merge.source != merge.target
        ]
        try:
            new_result = apply_speaker_changes(
                result,
                source_path=Path(job.source_path),
                renames=renames,
                merges=merges,
                samples=_result_samples(result),
                data_dir=paths.data_dir,
            )
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Не удалось применить правки: {exc}") from exc
        _write_result(paths, job, new_result)
        clear_speaker_undo(job_id)
        return JSONResponse(new_result)

    @router.post("/jobs/{job_id}/apply-names")
    def apply_names_route(
        job_id: str,
        payload: ApplyNamesRequest | None = None,
        action_id: Annotated[str | None, Header(alias="X-Action-Id")] = None,
    ) -> Response:
        """Сопоставить говорящих с именами по образцам (библиотека + явные).

        Длительная операция (загрузка модели эмбеддингов + инференс). Если
        клиент передал ``X-Action-Id``, этапы enrollment публикуются в шину
        действий (#58); иначе поведение прежнее.
        """
        progress = _action_progress(action_id, ACTION_ENROLLMENT)
        job = _require_job(store, job_id)
        result = _require_result(paths, job)
        threshold = (
            payload.min_similarity
            if payload is not None and payload.min_similarity is not None
            else DEFAULT_ENROLLMENT_MIN_SIMILARITY
        )
        source = Path(job.source_path)
        explicit = _explicit_references(
            payload.references if payload is not None else {},
            roots=_reference_roots(paths, resolve_voices()),
        )
        library = collect_voice_library(resolve_voices())
        references_total = len(explicit) + len(library)
        segments = build_speaker_segments(result)
        if not source.is_file():
            if progress is not None:
                progress.fail("Исходное аудио не найдено")
            return _apply_names_error(result, threshold, "Исходное аудио не найдено")
        if references_total == 0:
            if progress is not None:
                progress.fail("Нет образцов голоса: библиотека пуста и явные не заданы")
            return _apply_names_error(
                result, threshold, "Нет образцов голоса: библиотека пуста и явные не заданы"
            )
        if not segments:
            if progress is not None:
                progress.fail("Нет сегментов говорящих для сопоставления")
            return _apply_names_error(
                result, threshold, "Нет сегментов говорящих для сопоставления"
            )
        try:
            updated, outcome = apply_names(
                result,
                source_path=source,
                explicit_references=explicit,
                library_references=library,
                samples=_result_samples(result),
                data_dir=paths.data_dir,
                min_similarity=threshold,
                local_model_path=_local_model_path(),
                on_progress=progress.as_callback() if progress is not None else None,
            )
        except Exception as exc:  # noqa: BLE001 — модель/аудио недоступны: мягкая деградация
            if progress is not None:
                progress.fail(f"Сопоставление недоступно: {exc}")
            return _apply_names_error(result, threshold, f"Сопоставление недоступно: {exc}")
        if outcome.mapping:
            _write_result(paths, job, updated)
            clear_speaker_undo(job_id)
        best = {
            speaker_id: {"name": name, "score": round(float(score), 3)}
            for speaker_id, (name, score) in outcome.best_candidates.items()
        }
        if progress is not None:
            progress.done(
                f"Готово: сопоставлено имён — {len(outcome.mapping)} из {len(segments)}"
            )
        return JSONResponse(
            {
                "result": updated,
                "matched": dict(outcome.mapping),
                "best_candidates": best,
                "threshold": threshold,
                "error": None,
            }
        )

    @router.get("/jobs/{job_id}/speakers/{speaker_id}/variants")
    def speaker_variants(job_id: str, speaker_id: str, count: int = 5) -> dict[str, object]:
        """Варианты прослушивания говорящего — неперекрывающиеся окна аудио.

        Окна ``[start, end)`` исходного аудио, отсортированные по убыванию
        «полезности» (энергия речи; без аудио — длительность чистых реплик).
        Звук отдаётся существующим ``GET /jobs/{id}/audio`` с Range, поэтому
        фронтенд проигрывает окно, выставляя ``currentTime = start``.
        """
        job = _require_job(store, job_id)
        payload = _require_result(paths, job)
        source = Path(job.source_path)
        result = result_from_payload(payload, source_path=source)
        if speaker_id not in {speaker.id for speaker in result.speakers}:
            raise HTTPException(status_code=404, detail="Говорящий не найден")
        limit = max(1, min(count, 20))
        waveform = None
        if source.is_file():
            try:
                waveform = load_waveform(source)
            except Exception as exc:  # noqa: BLE001 — без аудио деградируем к репликам
                logger.warning(
                    "Варианты говорящего: не удалось прочитать аудио %s: %s", source, exc
                )
        variants = select_sample_variants(
            result.entries, speaker_id, waveform=waveform, count=limit
        )
        return {"speaker_id": speaker_id, "variants": [variant.as_dict() for variant in variants]}

    @router.post("/jobs/{job_id}/speakers/{speaker_id}/to-library", status_code=201)
    def speaker_to_library(
        job_id: str, speaker_id: str, payload: ToLibraryRequest
    ) -> dict[str, object]:
        """Сохраняет образец говорящего в библиотеку голосов под именем.

        Без окна копируется готовый образец задачи; при заданных ``start``/``end``
        в библиотеку вырезается выбранный вариант прослушивания (#25).
        """
        job = _require_job(store, job_id)
        result = _require_result(paths, job)
        name = payload.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="Не указано имя образца")
        directory = resolve_voices()
        options = reference_prepare_options()
        if payload.start is not None or payload.end is not None:
            window = _variant_window(payload.start, payload.end)
            source = Path(job.source_path)
            if not source.is_file():
                raise HTTPException(status_code=404, detail="Исходное аудио не найдено")
            try:
                target, quality = _save_window_to_library(
                    source, window, directory, name, options=options
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=500, detail=f"Не удалось сохранить образец: {exc}"
                ) from exc
            payload_out = VoiceSample(
                name=base_sample_name(target.stem), path=target
            ).as_dict(quality)
            return _with_similar(payload_out, target, directory)

        relative = _result_samples(result).get(speaker_id)
        sample_path = _sample_path(paths, relative) if relative else None
        if sample_path is None or not sample_path.is_file():
            raise HTTPException(status_code=404, detail="Образец говорящего не найден")
        try:
            target, quality = save_reference_sample(
                sample_path, directory, name, options=options
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Не удалось сохранить образец: {exc}"
            ) from exc
        payload_out = VoiceSample(name=base_sample_name(target.stem), path=target).as_dict(quality)
        return _with_similar(payload_out, target, directory)

    @router.post("/jobs/{job_id}/speakers/{speaker_id}/reassign")
    def reassign_speaker(
        job_id: str, speaker_id: str, payload: ReassignRequest
    ) -> Response:
        """Переназначает реплики окна другому (или новому) говорящему (#40/#41).

        Окно — выбранный вариант прослушивания говорящего ``speaker_id``. Цели
        ровно одна: существующий ``target_speaker_id`` (#40) либо ``new_name``
        (#41, создаётся говорящий). Результат сохраняется в JSON задачи, ручные
        правки текста (#26) и вычисленные флаги реплик переносятся, возвращается
        список изменений и одношаговая отмена.
        """
        job = _require_job(store, job_id)
        raw = _require_result(paths, job)
        start, end = _variant_window(payload.start, payload.end)
        target_id = (payload.target_speaker_id or "").strip()
        new_name = (payload.new_name or "").strip()
        if bool(target_id) == bool(new_name):
            raise HTTPException(
                status_code=400,
                detail="Укажите ровно одно: целевого говорящего или имя нового",
            )
        source = Path(job.source_path)
        result = result_from_payload(raw, source_path=source)
        if find_speaker(result, speaker_id) is None:
            raise HTTPException(status_code=404, detail="Говорящий не найден")

        created: dict[str, str] | None = None
        if target_id:
            target = find_speaker(result, target_id)
            if target is None:
                raise HTTPException(status_code=404, detail="Целевой говорящий не найден")
        else:
            existing = find_speaker_by_name(result, new_name)
            if existing is not None:
                target = existing
            else:
                target = make_speaker(result, new_name)
                created = {"id": target.id, "display_name": target.display_name}

        try:
            new_result, changes = apply_window_reassign(
                raw,
                source_path=source,
                start=start,
                end=end,
                target=target,
                split=payload.split,
                samples=_result_samples(raw),
            )
        except OSError as exc:
            raise HTTPException(
                status_code=500, detail=f"Не удалось переназначить реплики: {exc}"
            ) from exc
        if not changes:
            raise HTTPException(
                status_code=400, detail="В выбранном окне нет реплик для переназначения"
            )
        _write_result(paths, job, new_result)
        speaker_undo[job_id] = raw
        return JSONResponse(
            {
                "result": new_result,
                "changes": [change.as_dict() for change in changes],
                "target_speaker_id": target.id,
                "created_speaker": created,
                "speaker_id": speaker_id,
            }
        )

    @router.post("/jobs/{job_id}/speakers/undo")
    def undo_speaker_reassign(job_id: str) -> Response:
        """Отменяет последний перенос окна (#40/#41), восстанавливая JSON задачи."""
        job = _require_job(store, job_id)
        previous = speaker_undo.pop(job_id, None)
        if previous is None:
            raise HTTPException(status_code=404, detail="Нечего отменять")
        _write_result(paths, job, previous)
        return JSONResponse(previous)

    @router.get("/jobs/{job_id}/audio")
    def job_audio(job_id: str, request: Request) -> Response:
        job = _require_job(store, job_id)
        source = Path(job.source_path)
        if not source.is_file():
            raise HTTPException(status_code=404, detail="Исходное аудио не найдено")
        media_type = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
        return _range_response(source, request.headers.get("range"), media_type=media_type)

    @router.get("/jobs/{job_id}/speakers/{speaker_id}/track")
    def speaker_track(
        job_id: str,
        speaker_id: str,
        request: Request,
        fmt: str = "wav",
        overlap: str = "keep",
    ) -> Response:
        """Дорожка выбранного говорящего (#108): чужая речь заглушается.

        Возвращает аудио исходной записи той же длительности, где интервалы
        реплик других говорящих ослаблены до тишины (:func:`apply_track`).
        ``fmt`` — ``wav`` (по умолчанию) или ``m4a`` (AAC, компактнее);
        ``overlap`` — ``keep`` (реплики-наложения с участием выбранного
        сохраняются) или ``mute`` (глушатся, остаются только чистые реплики).
        Зоны без реплик не трогаются. Результат кэшируется по интервалам и
        исходному файлу и отдаётся с поддержкой HTTP Range.

        Разделения источников здесь нет: это mute-дорожка, а не TSE по
        enrollment-эмбеддингу (следующий шаг).
        """
        job = _require_job(store, job_id)
        payload = _require_result(paths, job)
        if fmt not in _SPEAKER_TRACK_FORMATS:
            raise HTTPException(status_code=400, detail="fmt должен быть wav или m4a")
        if overlap not in _SPEAKER_TRACK_OVERLAP:
            raise HTTPException(status_code=400, detail="overlap должен быть keep или mute")
        source = Path(job.source_path)
        if not source.is_file():
            raise HTTPException(status_code=404, detail="Исходное аудио не найдено")
        result = result_from_payload(payload, source_path=source)
        speaker = find_speaker(result, speaker_id)
        if speaker is None:
            raise HTTPException(status_code=404, detail="Говорящий не найден")
        include_overlap = overlap == "keep"
        intervals = mute_intervals(
            result.entries, speaker_id, include_overlap=include_overlap
        )
        target = _speaker_track_path(
            paths, job, speaker_id, fmt, include_overlap, intervals, source
        )
        if not target.is_file():
            try:
                _build_speaker_track(source, target, intervals, fmt)
            except Exception as exc:
                raise HTTPException(
                    status_code=500, detail=f"Не удалось собрать дорожку: {exc}"
                ) from exc
        filename = f"{source.stem} — {sanitize_filename(speaker.display_name)}.{fmt}"
        return _range_response(
            target,
            request.headers.get("range"),
            media_type=_SPEAKER_TRACK_MEDIA_TYPES[fmt],
            filename=filename,
        )

    @router.get("/jobs/{job_id}/events")
    async def job_events(
        job_id: str,
        last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    ) -> StreamingResponse:
        job = _require_job(store, job_id)
        after: int | None = None
        if last_event_id:
            try:
                after = int(last_event_id)
            except ValueError:
                after = None
        if job.is_terminal:
            event: dict[str, object] = {
                "stage": job.stage or job.status,
                "fraction": job.fraction,
                "message": _terminal_message(job),
                "status": job.status,
                "duration": job.duration,
                "stage_times": [timing.as_dict() for timing in job.stage_times],
                "planned_stages": list(job.planned_stages),
                "failed_stage": failed_stage_of(job),
            }
            event.update(estimator.snapshot(job, active=False))

            async def immediate() -> AsyncIterator[str]:
                yield _sse(event)

            return StreamingResponse(
                immediate(), media_type="text/event-stream", headers=dict(SSE_HEADERS)
            )

        async def stream() -> AsyncIterator[str]:
            # 1) Атомарно подписываемся и снимаем историю под локом шины
            #    (issue #85): подписка регистрируется ДО чтения снимка, поэтому
            #    события между историей и подпиской не теряются. ``after``
            #    (``Last-Event-ID``) отсекает уже полученную клиентом историю.
            stream_state = bus.open(job_id, after=after)
            # 2) Свежий снимок состояния берём ПОСЛЕ подписки (перечитываем из
            #    БД): иначе старый ``job`` откатил бы ``fraction``/``stage``.
            fresh = store.get(job_id) or job
            # 3) История — раньше свежего снимка: старые ``stage_elapsed≈0``
            #    не откатывают таймеры, финальным остаётся актуальное состояние.
            for history_event in stream_state.history:
                yield _sse(history_event)
            if stream_state.terminal:
                # Задача завершилась в окне до подписки: конечное событие уже
                # пришло в истории, живой поток закрыт.
                return
            active = runner.is_active(job_id)
            initial: dict[str, object] = {
                "stage": fresh.stage or STATUS_QUEUED,
                "fraction": fresh.fraction,
                "message": "Подключено",
                "status": fresh.status,
                "active": active,
                "elapsed": fresh.total_seconds if active else None,
                "stage_elapsed": fresh.stage_elapsed if active else None,
                "duration": fresh.duration,
                "stage_times": [timing.as_dict() for timing in fresh.stage_times],
                "planned_stages": list(fresh.planned_stages),
                "failed_stage": failed_stage_of(fresh),
            }
            initial.update(estimator.snapshot(fresh, active=active))
            yield _sse(initial)
            # 4) Живой поток. Подписка уже оформлена атомарно, историю не
            #    реплеим — иначе после снимка снова пришли бы устаревшие события.
            async for live_event in stream_state.events():
                yield ": ping\n\n" if live_event is None else _sse(live_event)

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers=dict(SSE_HEADERS)
        )

    @router.get("/actions/{action_id}/events")
    async def action_events(action_id: str) -> StreamingResponse:
        """SSE-поток этапов длительного действия (#58).

        Клиент генерирует ``action_id``, открывает этот поток и передаёт тот же
        идентификатор заголовком ``X-Action-Id`` в запрос действия. Сервер
        публикует этапы (``action``/``stage``/``message``/``fraction``/``elapsed``)
        и закрывает поток конечным событием (``status`` ``done``/``error``).
        Запоздавший подписчик получает накопленную историю действия.
        """
        clean = sanitize_action_id(action_id)
        if clean is None:
            raise HTTPException(status_code=400, detail="Некорректный идентификатор действия")

        async def stream() -> AsyncIterator[str]:
            async for event in action_bus.subscribe(clean):
                yield ": ping\n\n" if event is None else _sse(event)

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers=dict(SSE_HEADERS)
        )

    @router.get("/voices")
    def voices_list() -> list[dict[str, object]]:
        """Библиотека, сгруппированная по человеку: имя → список образцов."""
        return [group.as_dict() for group in list_voice_groups(resolve_voices())]

    @router.post("/voices", status_code=201)
    async def voices_upload(
        file: Annotated[UploadFile, File()],
        name: Annotated[str, Form()],
    ) -> dict[str, object]:
        """Добавить образец библиотеки: ``<имя>.wav`` или ``<имя> (N).wav``.

        Существующие образцы не перезаписываются — новый файл получает свободный
        номер в группе имени.
        """
        raw_name = name.strip()
        clean = sanitize_filename(raw_name)
        if not raw_name or not clean:
            raise HTTPException(status_code=400, detail="Не указано имя образца")
        directory = resolve_voices()
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise HTTPException(
                status_code=500, detail=f"Не удалось создать библиотеку: {exc}"
            ) from exc
        target = unique_sample_path(directory, raw_name)
        suffix = Path(file.filename or "").suffix.lower()
        # Потоковая запись на диск с лимитом размера (issue #86) — вместо
        # чтения всей загрузки в память.
        size = await _stream_upload(file, target, max_bytes=_max_sample_upload_bytes())
        if size == 0:
            target.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Пустой файл")
        try:
            quality = _save_upload_to_library(
                target, suffix, target, options=reference_prepare_options()
            )
        except HTTPException:
            target.unlink(missing_ok=True)
            raise
        payload = VoiceSample(name=base_sample_name(target.stem), path=target).as_dict(quality)
        return _with_similar(payload, target, directory)

    @router.get("/voices/samples/{filename}/audio")
    def voice_sample_audio(filename: str) -> Response:
        """Звук конкретного образца по имени файла (поддерживает дубликаты)."""
        sample = find_voice_sample_file(resolve_voices(), filename)
        if sample is None:
            raise HTTPException(status_code=404, detail="Образец не найден")
        return FileResponse(sample.path, media_type="audio/wav", filename=sample.path.name)

    @router.get("/voices/samples/{filename}/envelope")
    def voice_sample_envelope(filename: str, columns: int = 120) -> dict[str, object]:
        sample = find_voice_sample_file(resolve_voices(), filename)
        if sample is None:
            raise HTTPException(status_code=404, detail="Образец не найден")
        width = max(1, min(columns, 2000))
        return {
            "name": sample.name,
            "filename": sample.filename,
            "duration": round(read_duration(sample.path), 2),
            "columns": width,
            "envelope": amplitude_envelope(sample.path, width),
        }

    @router.delete("/voices/samples/{filename}")
    def voice_sample_delete(filename: str) -> dict[str, object]:
        sample = find_voice_sample_file(resolve_voices(), filename)
        if sample is None:
            raise HTTPException(status_code=404, detail="Образец не найден")
        if not delete_voice_sample(sample.path, resolve_voices()):
            raise HTTPException(status_code=404, detail="Образец не найден")
        return {"deleted": sample.filename}

    @router.delete("/voices/people/{name}")
    def voice_person_delete(name: str) -> dict[str, object]:
        """Удаляет **все** образцы человека (всю группу имени)."""
        deleted = delete_voice_samples(resolve_voices(), name)
        if deleted == 0:
            raise HTTPException(status_code=404, detail="Образцы не найдены")
        return {"deleted": name, "count": deleted}

    @router.get("/voices/{name}/audio")
    def voice_audio(name: str) -> Response:
        sample = find_voice_sample(resolve_voices(), name)
        if sample is None:
            raise HTTPException(status_code=404, detail="Образец не найден")
        return FileResponse(sample.path, media_type="audio/wav", filename=sample.path.name)

    @router.get("/voices/{name}/envelope")
    def voice_envelope(name: str, columns: int = 120) -> dict[str, object]:
        sample = find_voice_sample(resolve_voices(), name)
        if sample is None:
            raise HTTPException(status_code=404, detail="Образец не найден")
        width = max(1, min(columns, 2000))
        return {
            "name": sample.name,
            "duration": round(read_duration(sample.path), 2),
            "columns": width,
            "envelope": amplitude_envelope(sample.path, width),
        }

    @router.delete("/voices/{name}")
    def voice_delete(name: str) -> dict[str, object]:
        sample = find_voice_sample(resolve_voices(), name)
        if sample is None:
            raise HTTPException(status_code=404, detail="Образец не найден")
        if not delete_voice_sample(sample.path, resolve_voices()):
            raise HTTPException(status_code=404, detail="Образец не найден")
        return {"deleted": sample.filename}

    @router.post("/voices/dedup")
    def voices_dedup(payload: VoiceDedupRequest | None = None) -> dict[str, object]:
        """Аудит библиотеки: группы дубликатов (точные и почти одинаковые).

        Ничего не удаляет — возвращает группы, тип совпадения, оценку и
        подсказку «кого оставить» (#39). Аудио-отпечаток связывает только
        образцы одного имени; разные имена склеиваются лишь по эмбеддингам
        CAM++, и только если движок доступен (issue #116).
        """
        request = payload or VoiceDedupRequest()
        directory = resolve_voices()
        embedder = _voice_embedder() if request.embeddings else None
        error: str | None = None
        try:
            groups = find_duplicate_groups(
                directory,
                near_threshold=request.near_threshold,
                embedding_threshold=request.embedding_threshold,
                embedder=embedder,
            )
        except Exception as exc:  # noqa: BLE001 — аудит не должен ронять сервер
            logger.warning("Аудит дубликатов голосов недоступен: %s", exc)
            groups = []
            error = f"Поиск дубликатов недоступен: {exc}"
        return {
            "groups": [group.as_dict() for group in groups],
            "scanned": len(list_voice_samples(directory)),
            "embeddings": embedder is not None,
            "near_threshold": request.near_threshold,
            "embedding_threshold": request.embedding_threshold,
            "error": error,
        }

    @router.post("/voices/dedup/merge")
    def voices_dedup_merge(payload: VoiceMergeRequest) -> dict[str, object]:
        """Объединяет образцы ``source`` в группу имени ``target`` (#39).

        Один человек под разными именами сводится к одному имени: файлы
        переносятся в свободные ``target.wav``/``target (N).wav``. Существующие
        образцы цели не перезаписываются.
        """
        source = base_sample_name(payload.source.strip())
        target = base_sample_name(payload.target.strip())
        if not source or not target:
            raise HTTPException(status_code=400, detail="Укажите оба имени")
        if source == target:
            raise HTTPException(status_code=400, detail="Имена совпадают")
        moved = merge_voice_people(resolve_voices(), source, target)
        if not moved:
            raise HTTPException(status_code=404, detail="Образцы исходного имени не найдены")
        return {
            "source": source,
            "target": target,
            "count": len(moved),
            "moved": [{"from": old.name, "to": new.name} for old, new in moved],
        }


def _format_size(num_bytes: int) -> str:
    """Человекочитаемый размер (Б/КБ/МБ/ГБ) для текстов ошибок."""
    value = float(num_bytes)
    for unit in ("Б", "КБ", "МБ", "ГБ", "ТБ"):
        if value < 1024 or unit == "ТБ":
            return f"{value:.1f} {unit}" if unit != "Б" else f"{int(value)} Б"
        value /= 1024
    return f"{int(num_bytes)} Б"


def _terminal_message(job: Job) -> str:
    if job.status == STATUS_DONE:
        return "Готово"
    if job.status == STATUS_CANCELLED:
        return "Остановлено пользователем"
    return job.error or "Обработка завершена"


def _require_result(paths: WebPaths, job: Job) -> dict[str, object]:
    """Читает JSON-результат задачи или отвечает 404, если он ещё не готов."""
    result = load_result_file(_result_path(paths, job))
    if result is None:
        raise HTTPException(status_code=404, detail="Результат ещё не готов")
    return result


def _stored_semantic_suggestions(
    config_builder: ConfigBuilder,
    job_id: str,
    job: Job,
    entries: list[object],
    *,
    respect_edited: bool,
) -> list[Suggestion]:
    """Предложения семантической правки (#75) из файла задачи, если он есть.

    Позиции берутся не из файла, а пересчитываются по текущему тексту реплик
    (:func:`suggestions_from_stored_edits`): файл хранит лишь ``before``/``after``,
    поэтому правки остаются корректными после правок текста. Уверенность уже
    отфильтрована при сохранении, поэтому здесь порог не применяется повторно.
    Реплики с ручными правками (#26) по умолчанию пропускаются. Любой сбой
    (нет файла/конфига) — пустой список: редактор не должен падать.
    """
    try:
        config = config_builder(job_id, Path(job.source_path))
        stored = load_stored_edits(
            semantic_suggestions_path(config.output_dir, config.input_file.stem)
        )
    except Exception as exc:  # noqa: BLE001 — файл/конфиг может отсутствовать
        logger.warning("Семантические предложения недоступны: %s", exc)
        return []
    if not stored:
        return []

    texts: list[str] = []
    edited: set[int] = set()
    for index, raw in enumerate(entries):
        text = raw.get("text") if isinstance(raw, Mapping) else None
        texts.append(text if isinstance(text, str) else "")
        if isinstance(raw, Mapping) and raw.get("edited"):
            edited.add(index)

    suggestions = suggestions_from_stored_edits(texts, stored, min_confidence=0.0)
    if respect_edited:
        return [item for item in suggestions if item.index not in edited]
    return suggestions


def _result_samples(result: Mapping[str, object]) -> dict[str, str]:
    """Отображение ``speaker_id -> относительный путь`` из JSON результата."""
    samples = result.get("samples")
    if not isinstance(samples, Mapping):
        return {}
    return {
        str(key): value
        for key, value in samples.items()
        if isinstance(key, str) and isinstance(value, str)
    }


def _sample_path(paths: WebPaths, relative: str) -> Path | None:
    """Разрешает относительный путь образца внутри каталога данных (без выхода)."""
    try:
        root = paths.data_dir.resolve()
        candidate = (root / relative).resolve()
    except OSError:
        return None
    return candidate if candidate.is_relative_to(root) else None


def _slide_image_name(metadata: Mapping[str, object], index: int) -> str | None:
    """Имя файла кадра слайда по его индексу из метаданных ``slides.json``."""
    raw = metadata.get("slides")
    if not isinstance(raw, list):
        return None
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        value = item.get("image")
        if item.get("index") == index and isinstance(value, str) and value:
            return value
    return None


def _write_result(paths: WebPaths, job: Job, payload: Mapping[str, object]) -> None:
    """Перезаписывает JSON результата задачи (как в воркере — с отступами)."""
    path = _result_path(paths, job)
    try:
        write_result_json(path, payload)
    except OSError as exc:
        raise HTTPException(
            status_code=500, detail=f"Не удалось сохранить результат: {exc}"
        ) from exc


def _hardware_presets_payload() -> list[dict[str, str]]:
    """Список готовых профилей настроек для UI (issue #144)."""
    return [
        {"id": key, "label": info.get("label", key), "hint": info.get("hint", "")}
        for key, info in HARDWARE_PRESETS.items()
    ]


def _preset_whisper_model(models_root: Path, preset: str) -> str | None:
    """Путь к подходящей скачанной ggml-модели для профиля железа (#144/#146).

    Для каждого профиля — свой набор предпочтений (от лёгких к тяжёлым);
    возвращается первая найденная на диске модель.
    """
    preferences = {
        "weak": ("ggml-small.bin", "ggml-base.bin"),
        "balanced": ("ggml-small.bin", "ggml-base.bin", "ggml-medium.bin"),
        "performance": (
            "ggml-large-v3-turbo.bin",
            "ggml-medium.bin",
            "ggml-small.bin",
            "ggml-base.bin",
        ),
    }
    directory = models_root / "whisper-models"
    for name in preferences.get((preset or "").strip().casefold(), ()):
        candidate = directory / name
        if candidate.is_file():
            return str(candidate)
    return None


def _store_protocol(
    paths: WebPaths,
    job: Job,
    payload: Mapping[str, object],
    artifacts: ProtocolArtifacts,
) -> dict[str, str]:
    """Сохраняет пути протокола и резюме в JSON результата; возвращает карту путей."""
    protocol_map: dict[str, str] = {}
    for path in artifacts.paths:
        suffix = path.suffix.lstrip(".").casefold()
        if suffix:
            protocol_map[suffix] = str(path)
    updated: dict[str, object] = dict(payload)
    if artifacts.summary is not None:
        updated["summary"] = artifacts.summary
    updated["protocol"] = protocol_map
    _write_result(paths, job, updated)
    return protocol_map


def _protocol_file(paths: WebPaths, job: Job, fmt: str) -> Path | None:
    """Путь к файлу протокола: из JSON результата, иначе — по умолчанию."""
    payload = load_result_file(_result_path(paths, job))
    candidates: list[Path] = []
    if payload is not None:
        protocol_map = payload.get("protocol")
        if isinstance(protocol_map, Mapping):
            raw = protocol_map.get(fmt)
            if isinstance(raw, str) and raw:
                candidates.append(Path(raw))
    source = Path(job.source_path)
    candidates.append(paths.results_dir / job.id / f"{source.stem}.{fmt}")
    root = paths.data_dir.resolve()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved.is_relative_to(root) and resolved.is_file():
            return resolved
    return None


def _resolve_within(root: Path, candidate: Path) -> Path | None:
    """Разрешает ``candidate`` и возвращает его, только если он внутри ``root``.

    Единый хелпер защиты от path traversal/симлинков (issue #86): ``resolve()``
    разворачивает ``..`` и симлинки, затем проверяется вложенность через
    ``is_relative_to``. Путь наружу (в т.ч. абсолютный или через симлинк) —
    ``None``.
    """
    try:
        root_resolved = root.resolve()
        resolved = candidate.resolve()
    except (OSError, ValueError):
        return None
    return resolved if resolved.is_relative_to(root_resolved) else None


def _resolve_within_any(candidate: Path, roots: Sequence[Path]) -> Path | None:
    """Первый разрешённый корень из ``roots``, внутри которого лежит ``candidate``."""
    for root in roots:
        resolved = _resolve_within(root, candidate)
        if resolved is not None:
            return resolved
    return None


def _reference_roots(paths: WebPaths, voices_dir: Path) -> list[Path]:
    """Разрешённые корни явных образцов голоса: каталог данных и библиотека."""
    roots = [paths.data_dir]
    if voices_dir not in roots:
        roots.append(voices_dir)
    return roots


def _explicit_references(
    raw: Mapping[str, str], *, roots: Sequence[Path]
) -> dict[str, list[Path]]:
    """Существующие файлы из тела запроса: ``имя -> [путь]``.

    Путь обязан лежать внутри одного из ``roots`` (issue #86): произвольный
    файл хоста (абсолютный путь, ``..``, симлинк наружу) отклоняется ``400``,
    а не декодируется.
    """
    resolved_roots: list[Path] = []
    for root in roots:
        try:
            resolved_roots.append(root.resolve())
        except OSError:
            continue
    references: dict[str, list[Path]] = {}
    for name, value in raw.items():
        clean = name.strip()
        if not clean or not value.strip():
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = path.resolve()
        resolved = _resolve_within_any(path, resolved_roots)
        if resolved is None:
            raise HTTPException(
                status_code=400,
                detail="Путь образца голоса должен находиться внутри каталога данных",
            )
        if resolved.is_file():
            references.setdefault(clean, []).append(resolved)
    return references


def _local_model_path() -> Path | None:
    """Локальный каталог модели эмбеддингов из настроек (``PYANNOTE_LOCAL_MODEL``)."""
    raw = env_defaults().get("PYANNOTE_LOCAL_MODEL", "").strip()
    return Path(raw) if raw else None


def _voice_embedder() -> SpeakerEmbedder | None:
    """Движок CAM++ для дедупа голосов или ``None``, если он недоступен.

    Модель **не** скачивается: аудит деградирует к сравнению по аудио, а не
    тянет гигабайты из сети по нажатию кнопки.
    """
    try:
        if not embedder_available():
            return None
        model = resolve_embedding_model(download=False)
    except Exception as exc:  # noqa: BLE001 — эмбеддер опционален
        logger.warning("Дедуп голосов: эмбеддер недоступен: %s", exc)
        return None
    if model is None:
        return None
    return SpeakerEmbedder(model)


def _with_similar(
    payload: dict[str, object], target: Path, directory: Path
) -> dict[str, object]:
    """Добавляет к ответу добавления образца список похожих (предупреждение, #39).

    Сравнение идёт по хешу и аудио-отпечатку (без загрузки модели эмбеддингов,
    чтобы обычная загрузка оставалась быстрой): аудио-отпечаток срабатывает
    только для образца с тем же именем, поэтому разных людей с похожим тембром
    предупреждение не задевает (issue #116). Ошибки не роняют ответ.
    """
    try:
        similar = find_similar_samples(target, directory)
    except Exception as exc:  # noqa: BLE001 — предупреждение не критично
        logger.warning("Дедуп голосов: не удалось найти похожие для %s: %s", target, exc)
        similar = []
    payload["similar"] = [item.as_dict() for item in similar]
    return payload


def _apply_names_error(
    result: Mapping[str, object], threshold: float, message: str
) -> Response:
    """Мягкий ответ ``apply-names``: 200 без изменений и с текстом причины."""
    return JSONResponse(
        {
            "result": dict(result),
            "matched": {},
            "best_candidates": {},
            "threshold": threshold,
            "error": message,
        }
    )


def _glossary_apply_error(result: Mapping[str, object], message: str) -> Response:
    """Мягкий ответ ``apply-glossary``: 200 без изменений и с текстом причины."""
    return JSONResponse(
        {
            "result": dict(result),
            "replacements": 0,
            "details": [],
            "skipped_edited": 0,
            "terms": 0,
            "error": message,
        }
    )


def _write_converted_wav(data: bytes, suffix: str, target: Path) -> None:
    """Декодирует загруженный не-WAV файл и сохраняет его как 16 кГц моно WAV."""
    waveform = _decode_upload(data, suffix)
    write_wav(target, waveform)


def _decode_upload(data: bytes, suffix: str) -> np.ndarray:
    """Декодирует загруженные байты аудио в моно waveform 16 кГц float32."""
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix or ".bin", delete=False) as handle:
            handle.write(data)
            temp_path = handle.name
        return load_waveform(Path(temp_path))
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Не удалось декодировать аудио: {exc}"
        ) from exc
    finally:
        if temp_path is not None:
            Path(temp_path).unlink(missing_ok=True)


def _save_upload_to_library(
    raw_path: Path,
    suffix: str,
    target: Path,
    *,
    options: ReferencePrepareOptions,
) -> ReferenceQuality | None:
    """Сохраняет потоково загруженный образец, подготавливая его (VAD + RMS).

    ``raw_path`` — уже записанный на диск сырой файл (см. :func:`_stream_upload`),
    ``target`` — итоговый путь в библиотеке. При выключенной подготовке WAV
    остаётся как есть (без перечитывания в память), прочие форматы
    конвертируются. При включённой — аудио декодируется, обрезается до речи и
    нормализуется, а качество возвращается для API.
    """
    if not options.enabled:
        if suffix == ".wav":
            if raw_path != target:
                try:
                    raw_path.replace(target)
                except OSError as exc:
                    raise HTTPException(
                        status_code=500, detail=f"Не удалось сохранить образец: {exc}"
                    ) from exc
            return None
        data = raw_path.read_bytes()
        _write_converted_wav(data, suffix, target)
        return None

    data = raw_path.read_bytes()
    prepared = prepare_reference(_decode_upload(data, suffix), options=options)
    if prepared.waveform.size == 0:
        raise HTTPException(status_code=400, detail="Пустой или нечитаемый аудиофайл")
    try:
        write_wav(target, prepared.waveform)
    except OSError as exc:
        raise HTTPException(
            status_code=500, detail=f"Не удалось сохранить образец: {exc}"
        ) from exc
    return prepared.quality


def _variant_window(start: float | None, end: float | None) -> tuple[float, float]:
    """Проверяет и нормализует окно варианта ``[start, end)`` (оба конца заданы)."""
    if start is None or end is None:
        raise HTTPException(status_code=400, detail="Нужны обе границы окна: start и end")
    if start < 0 or end <= start:
        raise HTTPException(status_code=400, detail="Некорректное окно: end должен быть больше start")
    return float(start), float(end)


def _save_window_to_library(
    source: Path,
    window: tuple[float, float],
    directory: Path,
    name: str,
    *,
    options: ReferencePrepareOptions,
) -> tuple[Path, ReferenceQuality | None]:
    """Вырезает окно исходного аудио, подготавливает и кладёт в библиотеку.

    К вырезанному окну применяется та же подготовка (#29), что и к прочим
    образцам: VAD-обрезка + RMS-нормализация. Возвращает путь и качество.
    """
    start, end = window
    window_wave = slice_waveform(load_waveform(source), start, end)
    if options.enabled:
        prepared = prepare_reference(window_wave, options=options)
        window_wave = prepared.waveform
        quality = prepared.quality
    else:
        window_wave = normalize_sample(window_wave)
        quality = None
    if window_wave.size == 0:
        raise ValueError("пустое окно образца")
    tmp_dir = Path(tempfile.mkdtemp(prefix="audio-transcriber-window-"))
    try:
        tmp = tmp_dir / "window.wav"
        write_wav(tmp, window_wave)
        return save_speaker_sample(tmp, directory, name), quality
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _index_response() -> Response:
    index_path = STATIC_DIR / "index.html"
    try:
        if index_path.is_file():
            return FileResponse(index_path, media_type="text/html")
    except OSError:
        pass
    return HTMLResponse(_PLACEHOLDER_HTML)


def _resolve_static_file(full_path: str) -> Path | None:
    """Файл статики внутри :data:`STATIC_DIR` или ``None`` (нет файла).

    Защита от path traversal (issue #79): запрошенный путь разрешается
    (``resolve()``) и принимается, только если остаётся внутри каталога
    статики. Попытки выйти наружу — ``../``, ``..%2f`` (после декодирования),
    абсолютный путь — приводят к ``HTTPException(404)``, а не к отдаче
    произвольного файла хоста. Если путь внутри, но файла нет, возвращается
    ``None`` — вызывающий отдаёт SPA-фолбэк (``index.html``).
    """
    static_root = STATIC_DIR.resolve()
    try:
        target = (STATIC_DIR / full_path).resolve()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="Не найдено") from exc
    if not target.is_relative_to(static_root):
        raise HTTPException(status_code=404, detail="Не найдено")
    try:
        if target.is_file():
            return target
    except (OSError, ValueError):
        return None
    return None


def _list_files(
    input_dir: Path,
    *,
    include_processed: bool = False,
    estimate_fn: Callable[[float | None], dict[str, object] | None] | None = None,
) -> list[dict[str, object]]:
    if not input_dir.is_dir():
        return []
    items: list[dict[str, object]] = []
    for path in sorted(input_dir.iterdir(), key=lambda item: item.name.casefold()):
        try:
            if not path.is_file() or path.suffix.lower() not in MEDIA_EXTENSIONS:
                continue
            processed = is_processed(path)
            if processed and not include_processed:
                continue
            duration = _probe_duration(path)
            entry: dict[str, object] = {
                "name": path.name,
                # Абсолютный путь: клиент шлёт его обратно в ``POST /api/jobs``,
                # и он должен приниматься независимо от текущего рабочего каталога.
                "path": str(path.resolve()),
                "size": path.stat().st_size,
                "duration": duration,
                "processed": processed,
            }
            if estimate_fn is not None:
                entry["estimate"] = estimate_fn(duration)
            items.append(entry)
        except OSError:
            continue
    return items


#: Предельный размер загрузки медиафайла (issue #86). Переопределяется
#: переменной ``WEB_MAX_UPLOAD_MB``; ``<= 0`` — без лимита. Файл пишется
#: потоково, целиком в память не читается.
DEFAULT_MAX_UPLOAD_BYTES = 4096 * 1024 * 1024

#: Предельный размер загрузки образца голоса (короткое аудио, но декодируется
#: в память). ``WEB_MAX_SAMPLE_UPLOAD_MB``; ``<= 0`` — без лимита.
DEFAULT_MAX_SAMPLE_UPLOAD_BYTES = 256 * 1024 * 1024

#: Размер чанка потоковой записи загрузки.
_UPLOAD_CHUNK_SIZE = 1024 * 1024


def _upload_limit(env_name: str, default_bytes: int) -> int:
    """Лимит загрузки из переменной окружения (МБ) или значение по умолчанию."""
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default_bytes
    try:
        megabytes = float(raw)
    except ValueError:
        logger.warning("%s=%r — не число, использую лимит по умолчанию", env_name, raw)
        return default_bytes
    if megabytes <= 0:
        return 0
    return int(megabytes * 1024 * 1024)


def _max_upload_bytes() -> int:
    """Предел размера медиазагрузки (issue #86)."""
    return _upload_limit("WEB_MAX_UPLOAD_MB", DEFAULT_MAX_UPLOAD_BYTES)


def _max_sample_upload_bytes() -> int:
    """Предел размера загрузки образца голоса (issue #86)."""
    return _upload_limit("WEB_MAX_SAMPLE_UPLOAD_MB", DEFAULT_MAX_SAMPLE_UPLOAD_BYTES)


class _UploadTooLarge(RuntimeError):
    """Загрузка превысила лимит размера (ответ — 413)."""


async def _stream_upload(file: UploadFile, target: Path, *, max_bytes: int) -> int:
    """Потоково пишет загрузку в ``target``; возвращает число записанных байт.

    Не читает файл целиком в память (issue #86): чанки сразу уходят на диск.
    Лимит размера (413), свободное место (507) и ошибки записи (500)
    контролируются; при сбое частичный файл удаляется.
    """
    declared = getattr(file, "size", None)
    if isinstance(declared, int) and declared > 0:
        if max_bytes and declared > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=(
                    "Файл больше допустимого размера "
                    f"({declared / 1024 / 1024:.1f} МБ > {max_bytes // (1024 * 1024)} МБ)"
                ),
            )
        if free_space(target.parent) < declared:
            raise HTTPException(
                status_code=507, detail="Недостаточно свободного места для файла"
            )
    written = 0
    try:
        with target.open("wb") as handle:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                written += len(chunk)
                if max_bytes and written > max_bytes:
                    raise _UploadTooLarge
                handle.write(chunk)
    except _UploadTooLarge as exc:
        target.unlink(missing_ok=True)
        raise HTTPException(
            status_code=413,
            detail=(
                f"Файл больше допустимого размера ({max_bytes // (1024 * 1024)} МБ)"
            ),
        ) from exc
    except OSError as exc:
        target.unlink(missing_ok=True)
        if exc.errno == errno.ENOSPC:
            raise HTTPException(
                status_code=507, detail="Недостаточно свободного места"
            ) from exc
        raise HTTPException(
            status_code=500, detail=f"Не удалось сохранить файл: {exc}"
        ) from exc
    return written


async def _save_upload(file: UploadFile, input_dir: Path) -> dict[str, object]:
    original = Path(file.filename or "audio")
    safe_stem = sanitize_filename(original.stem, fallback="audio")
    suffix = original.suffix.lower()
    if suffix not in MEDIA_EXTENSIONS:
        suffix = ""
    target = _unique_path(input_dir, f"{safe_stem}{suffix}")
    await _stream_upload(file, target, max_bytes=_max_upload_bytes())
    # Новый файл не может быть «обработан»: снимаем возможный устаревший маркер
    # от прежде удалённого файла с тем же именем (issue #16).
    clear_processed(target)
    return {
        "name": target.name,
        "path": str(target.resolve()),
        "size": target.stat().st_size,
        "duration": None,
        "processed": False,
    }


def _unique_path(directory: Path, name: str) -> Path:
    candidate = directory / name
    if not candidate.exists():
        return candidate
    path = Path(name)
    stem, suffix = path.stem, path.suffix
    counter = 2
    while True:
        candidate = directory / f"{stem} ({counter}){suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def _resolve_input_path(paths: WebPaths, raw: str) -> Path:
    """Приводит присланный клиентом путь к файлу внутри каталога загрузок.

    Принимает несколько форм, чтобы круговой сценарий «``GET /api/files`` →
    ``POST /api/jobs``» был надёжным:

    * абсолютный путь (``/data/web-data/uploads/x.mp4``);
    * простое имя файла (``x.mp4``);
    * относительный путь, уже содержащий каталог загрузок
      (``web-data/uploads/x.mp4``) — например, от старых версий SPA.

    Любой вариант обязан после разрешения лежать внутри каталога загрузок;
    иначе — ``400``. Существующий путь вне каталога не принимается никогда.
    """
    value = raw.strip()
    if not value:
        raise HTTPException(status_code=400, detail="Не указан путь к файлу")
    try:
        input_root = paths.input_dir.resolve()
    except OSError as exc:
        raise HTTPException(
            status_code=500, detail=f"Каталог загрузок недоступен: {exc}"
        ) from exc
    candidate = Path(value).expanduser()
    candidates: list[Path] = []
    if candidate.is_absolute():
        candidates.append(candidate)
    else:
        candidates.append(paths.input_dir / candidate)
        prefix = paths.input_dir.parts
        parts = candidate.parts
        if len(parts) > len(prefix) and parts[: len(prefix)] == prefix:
            candidates.append(paths.input_dir / Path(*parts[len(prefix) :]))
    inside = False
    for item in candidates:
        try:
            resolved = item.resolve()
        except OSError:
            continue
        if not resolved.is_relative_to(input_root):
            continue
        inside = True
        if resolved.is_file():
            return resolved
    if inside:
        raise HTTPException(status_code=404, detail="Файл не найден")
    raise HTTPException(
        status_code=400, detail="Файл должен находиться в каталоге загрузок"
    )


def _resolve_upload_file(paths: WebPaths, name: str) -> Path:
    """Разрешает имя файла загрузки для удаления (безопасно по путям)."""
    value = name.strip()
    if not value:
        raise HTTPException(status_code=400, detail="Не указано имя файла")
    if Path(value).name != value:
        raise HTTPException(status_code=400, detail="Некорректное имя файла")
    try:
        input_root = paths.input_dir.resolve()
        candidate = (paths.input_dir / value).resolve()
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Некорректный путь: {exc}") from exc
    if not candidate.is_relative_to(input_root):
        raise HTTPException(
            status_code=400, detail="Файл должен находиться в каталоге загрузок"
        )
    if candidate.suffix.lower() not in MEDIA_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Можно удалять только медиафайлы")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="Файл не найден")
    return candidate


def _same_file(left: Path, right: Path) -> bool:
    """Сравнивает два пути по разрешённому виду (устойчиво к относительным)."""
    try:
        return left.resolve() == right.resolve()
    except OSError:
        return str(left) == str(right)


def _require_job(store: JobsDB, job_id: str) -> Job:
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Задача не найдена")
    return job


def _validate_speaker_range(
    min_speakers: int | None, max_speakers: int | None
) -> None:
    """Проверяет, что нижняя граница числа говорящих не превышает верхнюю.

    Отдельные значения (>= 1) уже проверены Pydantic; здесь — только
    согласованность диапазона.
    """
    if (
        min_speakers is not None
        and max_speakers is not None
        and min_speakers > max_speakers
    ):
        raise HTTPException(
            status_code=422,
            detail="min_speakers не может быть больше max_speakers",
        )


def _resolve_split_part(
    result: TranscriptionResult, part: SplitPart
) -> tuple[Speaker, dict[str, str] | None]:
    """Разрешает говорящего части разрезаемой реплики (#78).

    Ровно одно из ``speaker_id``/``new_name``. Существующий говорящий ищется по
    id или по имени; если имени нет, создаётся новый (dict — описание созданного).
    """
    target_id = (part.speaker_id or "").strip()
    new_name = (part.new_name or "").strip()
    if bool(target_id) == bool(new_name):
        raise HTTPException(
            status_code=400,
            detail="Укажите ровно одно: говорящего или имя нового",
        )
    if target_id:
        target = find_speaker(result, target_id)
        if target is None:
            raise HTTPException(status_code=404, detail="Говорящий не найден")
        return target, None
    existing = find_speaker_by_name(result, new_name)
    if existing is not None:
        return existing, None
    target = make_speaker(result, new_name)
    return target, {"id": target.id, "display_name": target.display_name}


def _result_path(paths: WebPaths, job: Job) -> Path:
    """Путь к JSON-результату задачи (только внутри каталога результатов).

    ``job.result_path`` берётся из БД и может быть подделан: если он после
    разрешения выходит за пределы ``results_dir`` (issue #86), используется
    штатный путь ``<results_dir>/<job_id>.json`` — читать/писать наружу нельзя.
    """
    root = paths.results_dir
    default = root / f"{job.id}.json"
    if job.result_path:
        resolved = _resolve_within(root, Path(job.result_path))
        if resolved is not None:
            return resolved
        logger.warning(
            "result_path задачи %s вне каталога результатов — использую штатный путь",
            job.id,
        )
    return default


def _remove_job_artifacts(paths: WebPaths, job: Job) -> None:
    """Удаляет JSON-результат и постадийный вывод задачи (безопасно по путям).

    Отсутствие файлов и любые ошибки файловой системы не считаются сбоем
    удаления задачи: сам факт удаления записи важнее очистки артефактов.
    """
    try:
        results_root = paths.results_dir.resolve()
    except OSError:
        return
    for candidate in (_result_path(paths, job), paths.results_dir / job.id):
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if not resolved.is_relative_to(results_root):
            continue
        try:
            if resolved.is_file() or resolved.is_symlink():
                resolved.unlink(missing_ok=True)
            elif resolved.is_dir():
                shutil.rmtree(resolved, ignore_errors=True)
        except OSError:
            continue


#: Кэш длительностей медиафайлов (issue #89): ключ ``(путь, mtime_ns, размер)``,
#: значение — секунды или ``None``. Инвалидируется сменой mtime/размера.
_DURATION_CACHE_LIMIT = 512
_duration_cache: dict[tuple[str, int, int], float | None] = {}
_duration_cache_lock = threading.Lock()


def _probe_duration(path: Path) -> float | None:
    """Длительность аудио из контейнера без декодирования (``None`` при ошибке).

    Результат кэшируется по ``(путь, mtime_ns, размер)``: пока файл не
    перезаписан, длительность не меняется, поэтому повторные ``GET /api/files``
    не переоткрывают контейнер каждого файла заново (раньше это была дорогая
    операция на каждый запрос списка).
    """
    try:
        stat = path.stat()
    except OSError:
        return None
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    with _duration_cache_lock:
        if key in _duration_cache:
            return _duration_cache[key]
    duration = probe_duration(path)
    with _duration_cache_lock:
        _duration_cache[key] = duration
        # Простой FIFO-вытеснитель: не даём кэшу расти безгранично.
        while len(_duration_cache) > _DURATION_CACHE_LIMIT:
            _duration_cache.pop(next(iter(_duration_cache)))
    return duration


#: Размер чанка при потоковой отдаче аудио. Диапазон никогда не
#: материализуется целиком в памяти (issue #80): браузерный
#: ``<audio preload="metadata">`` шлёт ``Range: bytes=0-``, что раньше
#: приводило к чтению всего файла в память.
_STREAM_CHUNK_SIZE = 128 * 1024


def _file_chunks(path: Path, start: int, length: int, chunk_size: int) -> Iterator[bytes]:
    """Потоковое чтение ``length`` байт файла с позиции ``start`` чанками."""
    remaining = length
    with path.open("rb") as handle:
        handle.seek(start)
        while remaining > 0:
            data = handle.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


#: Форматы и MIME-типы дорожки говорящего (#108).
_SPEAKER_TRACK_FORMATS = frozenset({"wav", "m4a"})
_SPEAKER_TRACK_MEDIA_TYPES = {"wav": "audio/wav", "m4a": "audio/mp4"}
_SPEAKER_TRACK_OVERLAP = frozenset({"keep", "mute"})


def _speaker_track_path(
    paths: WebPaths,
    job: Job,
    speaker_id: str,
    fmt: str,
    include_overlap: bool,
    intervals: Sequence[Interval],
    source: Path,
) -> Path:
    """Путь кэша дорожки говорящего, зависящий от интервалов и исходного файла.

    Ключ включает хэш интервалов-заглушений и ``st_size``/``mtime_ns`` исходника,
    поэтому повторный прогон или правка говорящих дают новый файл, а не старый
    кэш.
    """
    key = fingerprint_intervals(intervals)
    try:
        stat = source.stat()
    except OSError:
        stat = None
    if stat is not None:
        key = f"{key}-{stat.st_size}-{stat.st_mtime_ns}"
    mode = "keep" if include_overlap else "mute"
    safe = sanitize_filename(speaker_id, fallback="speaker")
    return paths.cache_dir / "speaker-tracks" / f"{job.id}-{safe}-{fmt}-{mode}-{key}.{fmt}"


def _build_speaker_track(
    source: Path, destination: Path, intervals: Sequence[Interval], fmt: str
) -> None:
    """Собирает дорожку: декодирует исходник, глушит ``intervals``, пишет атомарно."""
    waveform = load_waveform(source)
    processed = apply_track(waveform, intervals=intervals)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(f"{destination.name}.{uuid.uuid4().hex}.part")
    try:
        if fmt == "m4a":
            write_m4a(tmp, processed)
        else:
            write_wav(tmp, processed)
        os.replace(tmp, destination)
    finally:
        tmp.unlink(missing_ok=True)


def _range_response(
    path: Path,
    range_header: str | None,
    *,
    media_type: str,
    filename: str | None = None,
) -> Response:
    """Ответ с поддержкой HTTP Range для прослушивания исходного аудио.

    Тело отдаётся потоково (``StreamingResponse``) чанками по
    :data:`_STREAM_CHUNK_SIZE` — без чтения диапазона (и тем более всего файла
    при ``Range: bytes=0-``) в память. Заголовки ``Content-Range``,
    ``Content-Length`` и ``Accept-Ranges`` формируются по правилам RFC 7233.

    ``filename`` задаёт имя для скачивания (``Content-Disposition``, RFC 5987:
    кириллица уходит в ``filename*=UTF-8''…``, ASCII-дубль — из расширения).
    """
    size = path.stat().st_size
    headers = {"Accept-Ranges": "bytes"}
    if filename:
        fallback = f"speaker-track{Path(filename).suffix}"
        headers["Content-Disposition"] = (
            f'inline; filename="{fallback}"; filename*=UTF-8\'\'{quote(filename, safe="")}'
        )
    if range_header and range_header.startswith("bytes=") and size > 0:
        spec = range_header[len("bytes=") :].split(",", 1)[0].strip()
        first, _, last = spec.partition("-")
        resolved = _parse_range(first, last, size)
        if resolved is None:
            return Response(
                status_code=416,
                headers={"Content-Range": f"bytes */{size}", "Accept-Ranges": "bytes"},
            )
        start, end = resolved
        length = end - start + 1
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        headers["Content-Length"] = str(length)
        return StreamingResponse(
            _file_chunks(path, start, length, _STREAM_CHUNK_SIZE),
            status_code=206,
            media_type=media_type,
            headers=headers,
        )
    headers["Content-Length"] = str(size)
    return StreamingResponse(
        _file_chunks(path, 0, size, _STREAM_CHUNK_SIZE),
        status_code=200,
        media_type=media_type,
        headers=headers,
    )


def _parse_range(first: str, last: str, size: int) -> tuple[int, int] | None:
    """Разбирает ``bytes=first-last``; ``None`` — недопустимый диапазон."""
    try:
        if first:
            start = int(first)
            end = int(last) if last else size - 1
        elif last:
            start = max(0, size - int(last))
            end = size - 1
        else:
            return None
    except ValueError:
        return None
    start = max(0, start)
    end = min(end, size - 1)
    if start > end or start >= size:
        return None
    return start, end


def serve(
    *,
    host: str = "127.0.0.1",
    port: int = DEFAULT_WEB_PORT,
    open_browser: bool = True,
    reload: bool = False,
) -> None:
    """Поднимает uvicorn; по умолчанию открывает браузер на ``http://host:port/``."""
    import uvicorn

    if reload:
        uvicorn.run(
            "audio_transcriber.web.app:create_app",
            factory=True,
            host=host,
            port=port,
            reload=True,
        )
        return
    if open_browser:
        opener = threading.Timer(1.0, lambda: webbrowser.open(f"http://{host}:{port}/"))
        opener.daemon = True
        opener.start()
    app = create_app()
    # Фактический адрес сервера — доступен в ``/api/health`` (issue #27).
    app.state.server_host = host
    app.state.server_port = port
    uvicorn.run(app, host=host, port=port, log_level="info")
