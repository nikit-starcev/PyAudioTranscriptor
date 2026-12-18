"""Значения :class:`AppConfig` из ``config.env`` для CLI (issue #76).

CLI без явных флагов должен вести себя ровно так же, как ``config.env``
(единый источник настроек, как у веба через
:func:`audio_transcriber.web.config.build_job_config`), а флаги — только
переопределять отдельные настройки. Модуль собирает kwargs для
:class:`AppConfig` из словаря ``config.env``: отсутствующая или пустая
настройка означает «значение по умолчанию :class:`AppConfig`» (для
bool-настроек это ``true`` — как в ``config.example.env``).

Разбор намеренно мягкий (как в вебе): некорректное значение не роняет CLI, а
трактуется как «настройка не задана» — дальше действует дефолт или флаг.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from audio_transcriber.cleaning.repetition_filter import (
    DEFAULT_REPEAT_MIN_WORDS,
    DEFAULT_REPEAT_SIMILARITY,
)
from audio_transcriber.config.defaults import (
    DEFAULT_DEEP_FILTER_BINARY,
    DEFAULT_DIARIZATION_ESTIMATE_SECONDS,
    DEFAULT_DIARIZATION_ESTIMATE_THRESHOLD,
    DEFAULT_DIARIZATION_HYBRID_MAX_SPLIT_DEPTH,
    DEFAULT_DIARIZATION_HYBRID_MIN_SPEAKER_SECONDS,
    DEFAULT_DIARIZATION_HYBRID_OVERLAP_SECONDS,
    DEFAULT_DIARIZATION_HYBRID_SUBWINDOW_SECONDS,
    DEFAULT_DIARIZATION_HYBRID_THRESHOLD,
    DEFAULT_DIARIZATION_HYBRID_WINDOW_SECONDS,
    DEFAULT_DIARIZATION_MIN_DURATION_OFF,
    DEFAULT_DIARIZATION_ROUTE_MAX_SPEAKERS,
    DEFAULT_DIARIZATION_SHERPA_THRESHOLD,
    DEFAULT_ENROLLMENT_MAX_SAMPLE_SECONDS,
    DEFAULT_ENROLLMENT_MIN_SAMPLE_SECONDS,
    DEFAULT_ENROLLMENT_MIN_SIMILARITY,
    DEFAULT_EXTERNAL_API_MAX_RETRIES,
    DEFAULT_EXTERNAL_API_POLL_INTERVAL,
    DEFAULT_EXTERNAL_API_TIMEOUT,
    DEFAULT_HYBRID_CONTEXT_SECONDS,
    DEFAULT_HYBRID_LOW_LOGPROB_THRESHOLD,
    DEFAULT_HYBRID_MIN_SEGMENT_SECONDS,
    DEFAULT_HYBRID_NO_SPEECH_THRESHOLD,
    DEFAULT_HYBRID_SILENCE_RMS_THRESHOLD,
    DEFAULT_LLM_REQUEST_TIMEOUT,
    DEFAULT_LLM_SEMANTIC_MIN_CONFIDENCE,
    DEFAULT_LOW_CONFIDENCE_THRESHOLD,
    DEFAULT_REFERENCE_PREPARE,
    DEFAULT_REFERENCE_TARGET_DBFS,
    DEFAULT_SENTENCE_MERGE_MAX_GAP,
    VALID_ENGINE_ISOLATION,
)
from audio_transcriber.config.settings import AppConfig
from audio_transcriber.correction.defaults import (
    DEFAULT_CORRECTION_MAX_CANDIDATES,
    DEFAULT_CORRECTION_MIN_SIMILARITY,
    DEFAULT_CORRECTION_MIN_WORD_LENGTH,
)
from audio_transcriber.domain.enums import AsrBackend, Device, ExportFormat
from audio_transcriber.llm.client import DEFAULT_CONTEXT_SIZE as DEFAULT_LLM_CONTEXT_SIZE
from audio_transcriber.utils.config_env import parse_bool
from audio_transcriber.utils.device import parse_device_value
from audio_transcriber.utils.exceptions import ConfigurationError
from audio_transcriber.utils.glossary_paths import normalize_glossary_paths_tuple


def as_bool(raw: str | None, default: bool = False) -> bool:
    """Разбирает булево значение ``config.env`` (``true/1/yes/on/да``)."""
    return parse_bool(raw, default)


def as_int(raw: str | None, default: int) -> int:
    if raw is None or not raw.strip().isdigit():
        return default
    return int(raw.strip())


def as_float(raw: str | None, default: float) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def as_optional_float(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        return float(raw.strip())
    except ValueError:
        return None


def as_optional_int(raw: str | None) -> int | None:
    if raw is None or not raw.strip().isdigit():
        return None
    return int(raw.strip())


def env_export_formats(env: Mapping[str, str]) -> tuple[ExportFormat, ...] | None:
    """Форматы экспорта из ``EXPORT_FORMATS`` (веб) или ``FORMATS`` (CLI/TUI)."""
    raw = (env.get("EXPORT_FORMATS") or env.get("FORMATS") or "").strip()
    if not raw:
        return None
    formats: list[ExportFormat] = []
    for item in raw.replace(";", ",").split(","):
        value = item.strip()
        if not value:
            continue
        try:
            formats.append(ExportFormat(value))
        except ValueError:
            continue
    deduplicated = tuple(dict.fromkeys(formats))
    return deduplicated or None


def env_backend(env: Mapping[str, str]) -> AsrBackend:
    raw = (env.get("ASR_BACKEND") or "").strip().casefold()
    try:
        return AsrBackend(raw)
    except ValueError:
        return AsrBackend.FASTER_WHISPER


def env_device(env: Mapping[str, str]) -> Device:
    raw = (env.get("DEVICE") or "").strip().casefold()
    try:
        return parse_device_value(raw)[0]
    except ConfigurationError:
        return Device.AUTO


def env_device_spec(env: Mapping[str, str]) -> tuple[Device, int | None]:
    """Устройство и индекс CUDA из ``DEVICE`` (некорректное → ``auto``)."""
    raw = (env.get("DEVICE") or "").strip().casefold()
    try:
        return parse_device_value(raw)
    except ConfigurationError:
        return Device.AUTO, None


def _split_list(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def collect_env_kwargs(
    env: Mapping[str, str],
    *,
    input_file: Path,
    output_dir: Path,
) -> dict[str, object]:
    """Собирает kwargs :class:`AppConfig` из настроек ``config.env``.

    Возвращает только те поля, для которых в ``config.env`` задано непустое
    значение. Остальные поля остаются на дефолтах :class:`AppConfig`, которые
    совпадают с дефолтами CLI-опций, — поэтому «пустой» ``config.env`` даёт
    прежнее поведение CLI.
    """
    kwargs: dict[str, object] = {"input_file": input_file, "output_dir": output_dir}

    def val(key: str) -> str:
        return (env.get(key) or "").strip()

    def has(key: str) -> bool:
        return bool(val(key))

    def put(field: str, value: object) -> None:
        kwargs[field] = value

    # --- ASR/модель ---------------------------------------------------------
    if has("MODEL"):
        put("model_name", val("MODEL"))
    if has("ASR_BACKEND"):
        put("asr_backend", env_backend(env))
    if has("WHISPER_CPP_MODEL"):
        put("whisper_cpp_model", Path(val("WHISPER_CPP_MODEL")))
    if has("WHISPER_CPP_BINARY"):
        put("whisper_cpp_binary", val("WHISPER_CPP_BINARY"))
    if has("WHISPER_CPP_LIB_PATH"):
        put("whisper_cpp_lib_path", val("WHISPER_CPP_LIB_PATH"))
    if has("WHISPER_CPP_THREADS"):
        put("whisper_cpp_threads", as_optional_int(val("WHISPER_CPP_THREADS")))
    if has("WHISPER_CPP_DEVICE"):
        put("whisper_cpp_device", as_int(val("WHISPER_CPP_DEVICE"), 0))

    # --- GigaAM (#46) -------------------------------------------------------
    if has("GIGAAM_MODEL"):
        put("gigaam_model", val("GIGAAM_MODEL"))
    if has("GIGAAM_MODEL_PATH"):
        put("gigaam_model_path", Path(val("GIGAAM_MODEL_PATH")))
    if has("GIGAAM_QUANTIZATION"):
        put("gigaam_quantization", val("GIGAAM_QUANTIZATION"))
    if has("GIGAAM_VAD"):
        put("gigaam_vad", as_bool(val("GIGAAM_VAD")))

    # --- Гибридный ASR (#57) ------------------------------------------------
    if has("HYBRID_ASR"):
        put("hybrid_asr", as_bool(val("HYBRID_ASR")))
    if has("HYBRID_FALLBACK_BACKEND"):
        raw = val("HYBRID_FALLBACK_BACKEND").casefold()
        if raw in {item.value for item in AsrBackend}:
            put("hybrid_fallback_backend", AsrBackend(raw))
    if has("HYBRID_LOW_LOGPROB_THRESHOLD"):
        put("hybrid_low_logprob_threshold", as_float(
            val("HYBRID_LOW_LOGPROB_THRESHOLD"), DEFAULT_HYBRID_LOW_LOGPROB_THRESHOLD
        ))
    if has("HYBRID_NO_SPEECH_THRESHOLD"):
        put("hybrid_no_speech_threshold", as_float(
            val("HYBRID_NO_SPEECH_THRESHOLD"), DEFAULT_HYBRID_NO_SPEECH_THRESHOLD
        ))
    if has("HYBRID_SILENCE_RMS_THRESHOLD"):
        put("hybrid_silence_rms_threshold", as_float(
            val("HYBRID_SILENCE_RMS_THRESHOLD"), DEFAULT_HYBRID_SILENCE_RMS_THRESHOLD
        ))
    if has("HYBRID_MIN_SEGMENT_SECONDS"):
        put("hybrid_min_segment_seconds", as_float(
            val("HYBRID_MIN_SEGMENT_SECONDS"), DEFAULT_HYBRID_MIN_SEGMENT_SECONDS
        ))
    if has("HYBRID_CONTEXT_SECONDS"):
        put("hybrid_context_seconds", as_float(
            val("HYBRID_CONTEXT_SECONDS"), DEFAULT_HYBRID_CONTEXT_SECONDS
        ))

    # --- Изоляция тяжёлых Python-движков в отдельный процесс (#143) ----------
    if has("ENGINE_ISOLATION"):
        raw = val("ENGINE_ISOLATION").casefold()
        if raw in VALID_ENGINE_ISOLATION:
            put("engine_isolation", raw)

    # --- Язык/устройство/форматы -------------------------------------------
    if has("LANGUAGE"):
        put("language", val("LANGUAGE"))
    if has("DEVICE"):
        device, device_index = env_device_spec(env)
        put("device", device)
        if device_index is not None:
            put("cuda_device_index", device_index)
    formats = env_export_formats(env)
    if formats is not None:
        put("export_formats", formats)

    # --- Подсказка ASR (INITIAL_PROMPT) ------------------------------------
    # Раньше INITIAL_PROMPT проводился только TUI/вебом, а CLI терял его
    # (issue #90): без флага подсказку из config.env нужно перенести и здесь.
    if has("INITIAL_PROMPT"):
        put("initial_prompt", val("INITIAL_PROMPT"))

    # --- Диаризация: число говорящих и гиперпараметры -----------------------
    if has("NUM_SPEAKERS"):
        num_speakers = as_optional_int(val("NUM_SPEAKERS"))
        if num_speakers is not None:
            put("num_speakers", num_speakers)
    if has("MIN_SPEAKERS"):
        min_speakers = as_optional_int(val("MIN_SPEAKERS"))
        if min_speakers is not None:
            put("min_speakers", min_speakers)
    if has("MAX_SPEAKERS"):
        max_speakers = as_optional_int(val("MAX_SPEAKERS"))
        if max_speakers is not None:
            put("max_speakers", max_speakers)
    if has("DIARIZATION_ENABLED"):
        put("diarization_enabled", as_bool(val("DIARIZATION_ENABLED"), default=True))
    if has("DIARIZATION_MIN_DURATION_OFF"):
        put("diarization_min_duration_off", as_float(
            val("DIARIZATION_MIN_DURATION_OFF"), DEFAULT_DIARIZATION_MIN_DURATION_OFF
        ))
    if has("DIARIZATION_CLUSTERING_THRESHOLD"):
        put("diarization_clustering_threshold", as_optional_float(
            val("DIARIZATION_CLUSTERING_THRESHOLD")
        ))
    if has("DIARIZATION_CLUSTERING_FB"):
        put("diarization_clustering_fb", as_optional_float(val("DIARIZATION_CLUSTERING_FB")))

    # --- Движок диаризации и NeMo-Speech.cpp (#62) -------------------------
    if has("DIARIZATION_ENGINE"):
        put("diarization_engine", val("DIARIZATION_ENGINE").casefold())
    if has("NEMO_SPEECH_BINARY"):
        put("nemo_speech_binary", val("NEMO_SPEECH_BINARY"))
    if has("NEMO_SPEECH_LIB_PATH"):
        put("nemo_speech_lib_path", val("NEMO_SPEECH_LIB_PATH"))
    if has("NEMO_SPEECH_MODEL"):
        put("nemo_speech_model", val("NEMO_SPEECH_MODEL"))
    if has("NEMO_SPEECH_DEVICE"):
        put("nemo_speech_device", val("NEMO_SPEECH_DEVICE").casefold())

    # --- Оценщик числа говорящих и маршрутизация auto (#64) ----------------
    if has("DIARIZATION_ESTIMATE_ENABLED"):
        put("diarization_estimate_enabled", as_bool(
            val("DIARIZATION_ESTIMATE_ENABLED"), default=True
        ))
    if has("DIARIZATION_ESTIMATE_SECONDS"):
        put("diarization_estimate_seconds", as_float(
            val("DIARIZATION_ESTIMATE_SECONDS"), DEFAULT_DIARIZATION_ESTIMATE_SECONDS
        ))
    if has("DIARIZATION_ESTIMATE_THRESHOLD"):
        put("diarization_estimate_threshold", as_float(
            val("DIARIZATION_ESTIMATE_THRESHOLD"), DEFAULT_DIARIZATION_ESTIMATE_THRESHOLD
        ))
    if has("DIARIZATION_ESTIMATE_MODEL"):
        put("diarization_estimate_model", val("DIARIZATION_ESTIMATE_MODEL"))
    if has("DIARIZATION_ROUTE_MAX_SPEAKERS"):
        put("diarization_route_max_speakers", as_int(
            val("DIARIZATION_ROUTE_MAX_SPEAKERS"), DEFAULT_DIARIZATION_ROUTE_MAX_SPEAKERS
        ))

    # --- Собственные параметры кластеризации движка sherpa (#133) -----------
    if has("DIARIZATION_SHERPA_THRESHOLD"):
        put("diarization_sherpa_threshold", as_float(
            val("DIARIZATION_SHERPA_THRESHOLD"), DEFAULT_DIARIZATION_SHERPA_THRESHOLD
        ))
    if has("DIARIZATION_SHERPA_LINKAGE"):
        put("diarization_sherpa_linkage", val("DIARIZATION_SHERPA_LINKAGE").casefold())

    # --- Гибридная диаризация (#64, часть 2) --------------------------------
    if has("DIARIZATION_HYBRID_ENABLED"):
        put("diarization_hybrid_enabled", as_bool(
            val("DIARIZATION_HYBRID_ENABLED"), default=True
        ))
    if has("DIARIZATION_HYBRID_WINDOW_SECONDS"):
        put("diarization_hybrid_window_seconds", as_float(
            val("DIARIZATION_HYBRID_WINDOW_SECONDS"), DEFAULT_DIARIZATION_HYBRID_WINDOW_SECONDS
        ))
    if has("DIARIZATION_HYBRID_OVERLAP_SECONDS"):
        put("diarization_hybrid_overlap_seconds", as_float(
            val("DIARIZATION_HYBRID_OVERLAP_SECONDS"),
            DEFAULT_DIARIZATION_HYBRID_OVERLAP_SECONDS,
        ))
    if has("DIARIZATION_HYBRID_MIN_SPEAKER_SECONDS"):
        put("diarization_hybrid_min_speaker_seconds", as_float(
            val("DIARIZATION_HYBRID_MIN_SPEAKER_SECONDS"),
            DEFAULT_DIARIZATION_HYBRID_MIN_SPEAKER_SECONDS,
        ))
    if has("DIARIZATION_HYBRID_LINKAGE"):
        put("diarization_hybrid_linkage", val("DIARIZATION_HYBRID_LINKAGE").casefold())
    if has("DIARIZATION_HYBRID_THRESHOLD"):
        put("diarization_hybrid_threshold", as_float(
            val("DIARIZATION_HYBRID_THRESHOLD"), DEFAULT_DIARIZATION_HYBRID_THRESHOLD
        ))
    if has("DIARIZATION_HYBRID_OVERLOAD_SPLIT"):
        put("diarization_hybrid_overload_split", as_bool(
            val("DIARIZATION_HYBRID_OVERLOAD_SPLIT"), default=True
        ))
    if has("DIARIZATION_HYBRID_SUBWINDOW_SECONDS"):
        put("diarization_hybrid_subwindow_seconds", as_float(
            val("DIARIZATION_HYBRID_SUBWINDOW_SECONDS"),
            DEFAULT_DIARIZATION_HYBRID_SUBWINDOW_SECONDS,
        ))
    if has("DIARIZATION_HYBRID_MAX_SPLIT_DEPTH"):
        put("diarization_hybrid_max_split_depth", as_int(
            val("DIARIZATION_HYBRID_MAX_SPLIT_DEPTH"), DEFAULT_DIARIZATION_HYBRID_MAX_SPLIT_DEPTH
        ))

    # --- HF-токен и локальная модель диаризации -----------------------------
    if has("HF_TOKEN"):
        put("hf_token", val("HF_TOKEN"))
    if has("PYANNOTE_LOCAL_MODEL"):
        put("pyannote_local_model", Path(val("PYANNOTE_LOCAL_MODEL")))

    # --- Имена/образцы говорящих -------------------------------------------
    if has("SPEAKER_NAMES"):
        put("speaker_names", AppConfig.parse_speaker_names(_split_list(val("SPEAKER_NAMES"))))
    if has("SPEAKER_REFERENCES"):
        put(
            "speaker_references",
            AppConfig.parse_speaker_references(_split_list(val("SPEAKER_REFERENCES"))),
        )
    if has("ENROLLMENT_MIN_SIMILARITY"):
        put("enrollment_min_similarity", as_float(
            val("ENROLLMENT_MIN_SIMILARITY"), DEFAULT_ENROLLMENT_MIN_SIMILARITY
        ))
    if has("VOICES_DIR"):
        put("voices_dir", Path(val("VOICES_DIR")))
    if has("EXPORT_SPEAKER_SAMPLES"):
        put("export_speaker_samples", as_bool(val("EXPORT_SPEAKER_SAMPLES"), default=True))

    # --- Подготовка эталона голоса (#29) ------------------------------------
    if has("REFERENCE_PREPARE"):
        put("reference_prepare", as_bool(val("REFERENCE_PREPARE"), default=DEFAULT_REFERENCE_PREPARE))
    if has("ENROLLMENT_MIN_SAMPLE_SECONDS"):
        put("enrollment_min_sample_seconds", as_float(
            val("ENROLLMENT_MIN_SAMPLE_SECONDS"), DEFAULT_ENROLLMENT_MIN_SAMPLE_SECONDS
        ))
    if has("ENROLLMENT_MAX_SAMPLE_SECONDS"):
        put("enrollment_max_sample_seconds", as_float(
            val("ENROLLMENT_MAX_SAMPLE_SECONDS"), DEFAULT_ENROLLMENT_MAX_SAMPLE_SECONDS
        ))
    if has("REFERENCE_TARGET_DBFS"):
        put("reference_target_dbfs", as_float(
            val("REFERENCE_TARGET_DBFS"), DEFAULT_REFERENCE_TARGET_DBFS
        ))

    # --- LLM-постобработка --------------------------------------------------
    if has("LLM_ENABLED"):
        put("llm_enabled", as_bool(val("LLM_ENABLED")))
    if has("LLM_PROVIDER"):
        put("llm_provider", val("LLM_PROVIDER").casefold())
    if has("LLM_BASE_URL"):
        put("llm_base_url", val("LLM_BASE_URL"))
    if has("LLM_MODEL_NAME"):
        put("llm_model_name", val("LLM_MODEL_NAME"))
    if has("LLM_API_KEY"):
        put("llm_api_key", val("LLM_API_KEY"))
    if has("LLM_MODEL"):
        put("llm_model", Path(val("LLM_MODEL")))
    if has("LLM_BINARY"):
        put("llm_binary", val("LLM_BINARY"))
    if has("LLM_LIB_PATH"):
        put("llm_lib_path", val("LLM_LIB_PATH"))
    if has("LLM_GPU"):
        put("llm_gpu", as_bool(val("LLM_GPU"), default=True))
    if has("LLM_CONTEXT"):
        put("llm_context_size", as_int(val("LLM_CONTEXT"), DEFAULT_LLM_CONTEXT_SIZE))
    if has("LLM_REQUEST_TIMEOUT"):
        put("llm_request_timeout", as_float(
            val("LLM_REQUEST_TIMEOUT"), DEFAULT_LLM_REQUEST_TIMEOUT
        ))
    if has("LLM_EXTRACT_NAMES"):
        put("llm_extract_names", as_bool(val("LLM_EXTRACT_NAMES")))
    if has("LLM_SUGGEST_TERMS"):
        put("llm_suggest_terms", as_bool(val("LLM_SUGGEST_TERMS")))
    if has("LLM_SUMMARY"):
        put("llm_summary", as_bool(val("LLM_SUMMARY"), default=True))
    if has("LLM_CORRECT_SEMANTIC"):
        put("llm_correct_semantic", as_bool(val("LLM_CORRECT_SEMANTIC")))
    if has("LLM_SEMANTIC_MIN_CONFIDENCE"):
        put(
            "llm_semantic_min_confidence",
            as_float(val("LLM_SEMANTIC_MIN_CONFIDENCE"), DEFAULT_LLM_SEMANTIC_MIN_CONFIDENCE),
        )
    if has("LLM_SUMMARY_PROMPT"):
        put("llm_summary_prompt", val("LLM_SUMMARY_PROMPT"))
    if has("LLM_PROMPT_EXTRA"):
        put("llm_prompt_extra", val("LLM_PROMPT_EXTRA"))
    if has("LLM_PROMPT_FILE"):
        put("llm_prompt_file", Path(val("LLM_PROMPT_FILE")))

    # --- Внешние облачные API ASR/диаризации (#151) -------------------------
    for env_key, field_name in (
        ("OPENAI_API_KEY", "openai_api_key"),
        ("OPENAI_API_BASE_URL", "openai_api_base_url"),
        ("OPENAI_API_MODEL", "openai_api_model"),
        ("DEEPGRAM_API_KEY", "deepgram_api_key"),
        ("DEEPGRAM_API_BASE_URL", "deepgram_api_base_url"),
        ("DEEPGRAM_API_MODEL", "deepgram_api_model"),
        ("ASSEMBLYAI_API_KEY", "assemblyai_api_key"),
        ("ASSEMBLYAI_API_BASE_URL", "assemblyai_api_base_url"),
        ("SPEECHMATICS_API_KEY", "speechmatics_api_key"),
        ("SPEECHMATICS_API_BASE_URL", "speechmatics_api_base_url"),
    ):
        if has(env_key):
            put(field_name, val(env_key))
    if has("EXTERNAL_API_TIMEOUT"):
        put(
            "external_api_timeout",
            as_float(val("EXTERNAL_API_TIMEOUT"), DEFAULT_EXTERNAL_API_TIMEOUT),
        )
    if has("EXTERNAL_API_MAX_RETRIES"):
        put(
            "external_api_max_retries",
            as_int(val("EXTERNAL_API_MAX_RETRIES"), DEFAULT_EXTERNAL_API_MAX_RETRIES),
        )
    if has("EXTERNAL_API_POLL_INTERVAL"):
        put(
            "external_api_poll_interval",
            as_float(val("EXTERNAL_API_POLL_INTERVAL"), DEFAULT_EXTERNAL_API_POLL_INTERVAL),
        )

    # --- Глоссарий ----------------------------------------------------------
    if has("GLOSSARY_PATH"):
        put("glossary_path", normalize_glossary_paths_tuple(val("GLOSSARY_PATH")))
    if has("GLOSSARY_DB"):
        put("glossary_db", Path(val("GLOSSARY_DB")))
    if has("GLOSSARY_ENABLED"):
        put("glossary_enabled", as_bool(val("GLOSSARY_ENABLED"), default=True))

    # --- Артефакты/очистка/качество -----------------------------------------
    if has("CLEAN_ARTIFACTS"):
        put("clean_artifacts", as_bool(val("CLEAN_ARTIFACTS"), default=True))
    if has("COLLAPSE_REPEATS"):
        put("collapse_repeats", as_bool(val("COLLAPSE_REPEATS"), default=True))
    if has("REPEAT_MIN_WORDS"):
        put("repeat_min_words", as_int(val("REPEAT_MIN_WORDS"), DEFAULT_REPEAT_MIN_WORDS))
    if has("REPEAT_SIMILARITY"):
        put("repeat_similarity", as_float(val("REPEAT_SIMILARITY"), DEFAULT_REPEAT_SIMILARITY))
    if has("NORMALIZE_TEXT"):
        put("normalize_text", as_bool(val("NORMALIZE_TEXT"), default=True))
    if has("MARK_OVERLAP"):
        put("mark_overlap", as_bool(val("MARK_OVERLAP"), default=True))
    if has("MERGE_SAME_NAME_SPEAKERS"):
        put("merge_same_name_speakers", as_bool(
            val("MERGE_SAME_NAME_SPEAKERS"), default=True
        ))
    if has("SENTENCE_MERGE_MAX_GAP"):
        put("sentence_merge_max_gap", as_float(
            val("SENTENCE_MERGE_MAX_GAP"), DEFAULT_SENTENCE_MERGE_MAX_GAP
        ))
    if has("LOW_CONFIDENCE_THRESHOLD"):
        put("low_confidence_threshold", as_float(
            val("LOW_CONFIDENCE_THRESHOLD"), DEFAULT_LOW_CONFIDENCE_THRESHOLD
        ))
    if has("DENOISE"):
        put("denoise", as_bool(val("DENOISE"), default=True))
    if has("DEEP_FILTER_BINARY"):
        put(
            "deep_filter_binary",
            val("DEEP_FILTER_BINARY").strip() or DEFAULT_DEEP_FILTER_BINARY,
        )
    if has("USE_CACHE"):
        put("use_cache", as_bool(val("USE_CACHE"), default=True))
    if has("CACHE_DIR"):
        put("cache_dir", Path(val("CACHE_DIR")))
    if has("CACHE_MAX_BYTES"):
        put("cache_max_bytes", as_int(val("CACHE_MAX_BYTES"), 0))
    if has("CACHE_TTL_SECONDS"):
        put("cache_ttl_seconds", as_float(val("CACHE_TTL_SECONDS"), 0.0))
    if has("NOTIFICATIONS"):
        put("notifications", as_bool(val("NOTIFICATIONS"), default=True))
    if has("TIMELINE"):
        put("timeline", as_bool(val("TIMELINE"), default=True))
    if has("WORD_TIMESTAMPS"):
        put("word_timestamps", as_bool(val("WORD_TIMESTAMPS"), default=True))
    if has("PROTOCOL_AUTO"):
        put("protocol_auto", as_bool(val("PROTOCOL_AUTO"), default=True))
    if has("SLIDES_ENABLED"):
        put("slides_enabled", as_bool(val("SLIDES_ENABLED"), default=False))
    if has("ENABLE_CORRECTION"):
        put("enable_correction", as_bool(val("ENABLE_CORRECTION")))
    if has("CORRECTION_MIN_WORD_LENGTH"):
        put("correction_min_word_length", as_int(
            val("CORRECTION_MIN_WORD_LENGTH"), DEFAULT_CORRECTION_MIN_WORD_LENGTH
        ))
    if has("CORRECTION_MIN_SIMILARITY"):
        put("correction_min_similarity", as_float(
            val("CORRECTION_MIN_SIMILARITY"), DEFAULT_CORRECTION_MIN_SIMILARITY
        ))
    if has("CORRECTION_MAX_CANDIDATES"):
        put("correction_max_candidates", as_int(
            val("CORRECTION_MAX_CANDIDATES"), DEFAULT_CORRECTION_MAX_CANDIDATES
        ))
    if has("VERBOSE"):
        put("verbose", as_bool(val("VERBOSE")))

    return kwargs
