"""Самопроверка окружения (команда ``audio-transcriber doctor``).

Проверяет версию Python, ключевые зависимости, бинарники и модели, наличие
GPU-Vulkan, ``config.env``, токен Hugging Face (значение не печатается) и
доступность на запись каталогов результатов и кэша.

Особенности:

- никаких тяжёлых вычислений и загрузки моделей — проверки быстрые;
- ничего не роняет: отсутствие компонента — это и есть результат проверки;
- каждый пункт имеет признак «критичности»: код возврата 1, только если
  что-то критичное не в порядке; необязательные компоненты дают лишь ✗/предупреждение.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import shutil
import stat
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from audio_transcriber.config.defaults import (
    DEFAULT_DEEP_FILTER_BINARY,
    DEFAULT_DIARIZATION_ENGINE,
    DEFAULT_DIARIZATION_ESTIMATE_MODEL,
    DEFAULT_NEMO_SPEECH_BINARY,
    DEFAULT_NEMO_SPEECH_DEVICE,
    DEFAULT_NEMO_SPEECH_MODEL,
    NEMO_SPEECH_FORBIDDEN_LIBS,
)
from audio_transcriber.diarization import nemo_speech_assets
from audio_transcriber.domain.enums import AsrBackend
from audio_transcriber.utils.config_env import load_config_env, parse_bool
from audio_transcriber.utils.env import effective_library_path

__all__ = [
    "DoctorCheck",
    "format_report",
    "has_critical_failures",
    "load_config_env",
    "run_doctor",
]

logger = logging.getLogger(__name__)

#: Минимально поддерживаемая версия Python (синхронизировано с pyproject.toml).
MIN_PYTHON = (3, 12)

#: Значения по умолчанию, если ``config.env`` отсутствует.
DEFAULT_ASR_BACKEND = AsrBackend.FASTER_WHISPER
#: Внешние облачные движки/бэкенды (#151): локальные модели/torch не нужны.
EXTERNAL_DIARIZATION_ENGINES = frozenset({"deepgram", "assemblyai", "speechmatics"})
EXTERNAL_ASR_BACKENDS = frozenset(
    {
        AsrBackend.OPENAI_API.value,
        AsrBackend.DEEPGRAM.value,
        AsrBackend.ASSEMBLYAI.value,
        AsrBackend.SPEECHMATICS.value,
    }
)
DEFAULT_OUTPUT_DIR = "output"
DEFAULT_WHISPER_BINARY = "whisper-cli"
DEFAULT_LLM_BINARY = "llama-server"

#: Ссылки, помогающие устранить проблему (используются веб-интерфейсом).
LINK_WHISPER_CPP = "https://github.com/ggml-org/whisper.cpp"
LINK_LLAMA_CPP = "https://github.com/ggml-org/llama.cpp"
LINK_GGML_MODELS = "https://huggingface.co/ggerganov/whisper.cpp"
LINK_PYANNOTE_MODEL = "https://huggingface.co/pyannote/speaker-diarization-community-1"
LINK_HF_TOKENS = "https://huggingface.co/settings/tokens"
LINK_NEMO_SPEECH = "https://github.com/nvidia/nemo-speech.cpp"
LINK_SHERPA_ONNX = "https://github.com/k2-fsa/sherpa-onnx"
LINK_DEEP_FILTER = "https://github.com/Rikorose/DeepFilterNet/releases"
LINK_TESSERACT = "https://tesseract-ocr.github.io/tessdoc/Installation.html"


@dataclass(frozen=True, slots=True)
class DoctorCheck:
    """Один пункт отчёта самопроверки."""

    key: str
    label: str
    ok: bool
    critical: bool
    detail: str = ""
    hint: str = ""
    links: tuple[str, ...] = ()


def _truthy(value: str | None, default: bool = False) -> bool:
    """Разбирает булево значение ``config.env`` единым хелпером."""
    return parse_bool(value, default)


# --- пробы окружения (легко подменяются в тестах) -------------------------


def _module_available(name: str) -> bool:
    """Доступен ли модуль; сам модуль не импортируется (``find_spec``)."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _binary_available(binary: str) -> bool:
    """Бинарник задан путём и существует либо находится в ``PATH``."""
    if not binary:
        return False
    candidate = Path(binary).expanduser()
    if candidate.is_file():
        return True
    return shutil.which(binary) is not None


def _is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _dir_writable(path: Path) -> bool:
    """Проверяет запись в каталог (создаёт его при необходимости)."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".doctor-write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def _subprocess_env(library_path: str | None) -> dict[str, str]:
    """Окружение для запуска бинарника с учётом каталога библиотек.

    На Linux ``WHISPER_CPP_LIB_PATH`` добавляется в ``LD_LIBRARY_PATH``, чтобы
    динамический загрузчик нашёл ``libwhisper``/``libggml*`` (включая Vulkan).
    На macOS используется ``DYLD_LIBRARY_PATH``, на Windows — ``PATH``. Пустой
    путь ничего не меняет и не приводит к ошибке.
    """
    env = dict(os.environ)
    if not library_path:
        return env
    if sys.platform == "darwin":
        variable = "DYLD_LIBRARY_PATH"
    elif sys.platform.startswith("win"):
        variable = "PATH"
    else:
        variable = "LD_LIBRARY_PATH"
    existing = env.get(variable)
    env[variable] = library_path + (os.pathsep + existing if existing else "")
    return env


def _run_command(
    command: list[str], library_path: str | None = None, *, timeout: int = 10
) -> subprocess.CompletedProcess[str] | None:
    """Запускает бинарник, возвращая результат или ``None`` при сбое запуска."""
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            env=_subprocess_env(library_path),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _vulkan_devices(binary: str, library_path: str | None) -> list[str] | None:
    """Список Vulkan-устройств из ``whisper-cli --list-devices``.

    ``None`` — определить не удалось: бинарник не отработал, не поддерживает
    такой аргумент или его запуск завершился ошибкой. Пустой список означает,
    что проверка выполнилась, но устройств не нашлось.
    """
    proc = _run_command([binary, "--list-devices"], library_path)
    if proc is None:
        return None
    output = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0 or "unknown argument" in output.lower():
        return None
    return [
        line.strip() for line in output.splitlines() if "vulkan" in line.lower()
    ]


def _library_names_present(directory: Path) -> bool:
    """Есть ли в каталоге ``libggml-vulkan.*`` (собранный Vulkan-бэкенд ggml)."""
    if not _is_dir(directory):
        return False
    try:
        entries = os.listdir(directory)
    except OSError:
        return False
    return any(
        name.startswith("libggml-vulkan") or name.startswith("ggml-vulkan")
        for name in entries
    )


def _vulkan_library_present(library_path: str | None, binary: str) -> bool:
    """Найден ли ``libggml-vulkan`` в каталоге библиотек или рядом с бинарником."""
    candidates: list[Path] = []
    if library_path:
        candidates.append(Path(library_path).expanduser())
    resolved = Path(binary).expanduser()
    if not resolved.is_file():
        found = shutil.which(binary)
        if found:
            resolved = Path(found)
    if resolved.is_file():
        candidates.append(resolved.parent)
    return any(_library_names_present(directory) for directory in candidates)


#: GPU-флаги, которые поддерживает билд whisper.cpp с включённым ускорением.
_GPU_FLAG_TOKENS = ("-dev", "--device", "-ng", "--no-gpu")


def _supports_gpu_flags(help_text: str | None) -> bool:
    """Поддерживает ли билд GPU-флаги (``-dev/--device``, ``-ng/--no-gpu``)."""
    if not help_text:
        return False
    lowered = help_text.lower()
    return any(token in lowered for token in _GPU_FLAG_TOKENS)


def _whisper_help(binary: str, library_path: str | None) -> str | None:
    """Вывод ``whisper-cli --help`` (или ``None``, если запустить не удалось)."""
    proc = _run_command([binary, "--help"], library_path)
    if proc is None:
        return None
    return (proc.stdout or "") + (proc.stderr or "")


def _vulkaninfo_devices() -> list[str] | None:
    """Имена устройств из ``vulkaninfo --summary`` (``None``, если недоступно)."""
    if shutil.which("vulkaninfo") is None:
        return None
    proc = _run_command(["vulkaninfo", "--summary"])
    if proc is None:
        return None
    output = (proc.stdout or "") + (proc.stderr or "")
    devices: list[str] = []
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("devicename"):
            _, _, value = stripped.partition("=")
            value = value.strip()
            if value and value not in devices:
                devices.append(value)
    return devices


# --- проверки --------------------------------------------------------------


def _check_python() -> DoctorCheck:
    required = ".".join(str(part) for part in MIN_PYTHON)
    current = ".".join(str(part) for part in sys.version_info[:3])
    ok = sys.version_info >= MIN_PYTHON
    hint = "" if ok else f"Требуется Python {required}+. Установите более новую версию."
    return DoctorCheck(
        key="python",
        label=f"Python {required}+",
        ok=ok,
        critical=True,
        detail=f"текущая {current}",
        hint=hint,
    )


def _diarization_engine(env: Mapping[str, str]) -> str:
    """Эффективный движок диаризации из настроек (без проверки бинарника)."""
    raw = env.get("DIARIZATION_ENGINE", DEFAULT_DIARIZATION_ENGINE).strip().casefold()
    return raw or DEFAULT_DIARIZATION_ENGINE


def _dependencies(env: Mapping[str, str]) -> list[tuple[str, str, bool]]:
    """Список (имя модуля, подпись, критичность) для проверки зависимостей."""
    backend = env.get("ASR_BACKEND", DEFAULT_ASR_BACKEND.value).strip()
    diarization = _truthy(env.get("DIARIZATION_ENABLED"), default=True)
    correction = _truthy(env.get("ENABLE_CORRECTION"), default=False)
    # Оценщик числа говорящих нужен режиму auto, но не критичен: без него
    # маршрутизация безопасно выбирает pyannote (мягкая деградация).
    estimate_enabled = _truthy(env.get("DIARIZATION_ESTIMATE_ENABLED"), default=True)
    # Гибридная диаризация тоже использует sherpa-onnx (эмбеддинги CAM++).
    hybrid_enabled = _truthy(env.get("DIARIZATION_HYBRID_ENABLED"), default=True)
    engine = _diarization_engine(env)
    # При явном nemo-speech/hybrid/sherpa pyannote/torch не нужны (нет
    # fallback); в режиме auto pyannote остаётся резервом, поэтому критичен.
    pyannote_needed = (
        diarization
        and engine not in {"nemo-speech", "hybrid", "sherpa"}
        and engine not in EXTERNAL_DIARIZATION_ENGINES
    )
    checks = [
        ("av", "av (декодирование аудио)", True),
        ("faster_whisper", "faster-whisper", backend == AsrBackend.FASTER_WHISPER.value),
        ("onnx_asr", "onnx-asr (GigaAM)", backend == AsrBackend.GIGAAM.value),
        ("pyannote.audio", "pyannote.audio (диаризация)", pyannote_needed),
        ("torch", "torch", pyannote_needed),
        ("textual", "textual (TUI)", False),
        ("pymorphy3", "pymorphy3 (автоисправление)", correction),
    ]
    # sherpa-onnx нужен оценщику N и гибриду (некритично — есть fallback), а
    # при явном движке ``sherpa`` он обязателен (fallback-движка нет).
    sherpa_explicit = diarization and engine == "sherpa"
    sherpa_optional = diarization and engine not in EXTERNAL_DIARIZATION_ENGINES and (
        estimate_enabled or (hybrid_enabled and engine == "hybrid")
    )
    if sherpa_explicit or sherpa_optional:
        checks.append(
            (
                "sherpa_onnx",
                "sherpa-onnx (оценка говорящих / гибрид / движок sherpa)",
                sherpa_explicit,
            )
        )
    if _truthy(env.get("SLIDES_ENABLED"), default=False):
        checks.append(("rapidocr", "rapidocr (OCR слайдов, extra 'slides')", False))
    return checks


def _check_dependencies(env: Mapping[str, str]) -> list[DoctorCheck]:
    checks: list[DoctorCheck] = []
    for module, label, critical in _dependencies(env):
        available = _module_available(module)
        if available:
            hint = ""
        elif critical:
            hint = f"Установите зависимость: uv sync (модуль '{module}')."
        else:
            hint = f"Необязательно; соответствующая функция будет недоступна ('{module}')."
        checks.append(
            DoctorCheck(
                key=f"dep:{module}",
                label=f"Зависимость: {label}",
                ok=available,
                critical=critical,
                detail="доступна" if available else "не найдена",
                hint=hint,
            )
        )
    return checks


def _tesseract_hint() -> str:
    """Инструкция установки ``tesseract`` под текущую ОС (языки rus+eng)."""
    if sys.platform == "darwin":
        return (
            "Установите tesseract с языками rus и eng: "
            "brew install tesseract tesseract-lang."
        )
    if sys.platform.startswith("win"):
        return (
            "Установите tesseract с языками rus и eng: инсталлятор UB Mannheim "
            "или choco install tesseract."
        )
    return (
        "Установите tesseract с языками rus и eng: пакет дистрибутива "
        "(tesseract-ocr, для кириллицы — tesseract-ocr-rus)."
    )


def _check_binaries(env: Mapping[str, str]) -> list[DoctorCheck]:
    checks: list[DoctorCheck] = []
    backend = env.get("ASR_BACKEND", DEFAULT_ASR_BACKEND.value).strip()
    llm_enabled = _truthy(env.get("LLM_ENABLED"), default=False)

    if backend == AsrBackend.WHISPER_CPP.value:
        binary = env.get("WHISPER_CPP_BINARY", DEFAULT_WHISPER_BINARY).strip()
        available = _binary_available(binary)
        lib_path = env.get("WHISPER_CPP_LIB_PATH", "").strip()
        lib_note = ""
        if available and lib_path:
            lib_note = " (каталог библиотек " + ("найден)" if _is_dir(Path(lib_path)) else "не найден)")
        checks.append(
            DoctorCheck(
                key="bin:whisper-cli",
                label="Бинарник whisper-cli",
                ok=available,
                critical=True,
                detail=f"{binary or 'не задан'}{lib_note}",
                hint="" if available else "Скачайте кнопкой в мастере или задайте WHISPER_CPP_BINARY/--whisper-cpp-binary.",
                links=() if available else (LINK_WHISPER_CPP,),
            )
        )
    else:
        checks.append(
            DoctorCheck(
                key="bin:whisper-cli",
                label="Бинарник whisper-cli",
                ok=True,
                critical=False,
                detail=f"не требуется (бэкенд {backend or DEFAULT_ASR_BACKEND.value})",
            )
        )

    if llm_enabled:
        binary = env.get("LLM_BINARY", DEFAULT_LLM_BINARY).strip()
        available = _binary_available(binary)
        checks.append(
            DoctorCheck(
                key="bin:llama-server",
                label="Бинарник llama-server",
                ok=available,
                critical=True,
                detail=binary or "не задан",
                hint="" if available else "Скачайте кнопкой в мастере или задайте LLM_BINARY/--llm-binary.",
                links=() if available else (LINK_LLAMA_CPP,),
            )
        )
    else:
        checks.append(
            DoctorCheck(
                key="bin:llama-server",
                label="Бинарник llama-server",
                ok=True,
                critical=False,
                detail="не требуется (LLM выключена)",
            )
        )

    # Денойз (#50): внешний Rust-CLI ``deep-filter`` вместо Python-пакета
    # deepfilternet. Проверка не критична: без бинарника этап мягко пропускается.
    deep_filter = (
        env.get("DEEP_FILTER_BINARY", DEFAULT_DEEP_FILTER_BINARY).strip()
        or DEFAULT_DEEP_FILTER_BINARY
    )
    deep_filter_available = _binary_available(deep_filter)
    checks.append(
        DoctorCheck(
            key="bin:deep-filter",
            label="Бинарник deep-filter (денойз)",
            ok=deep_filter_available,
            critical=False,
            detail=deep_filter,
            hint=(
                ""
                if deep_filter_available
                else "Скачайте кнопкой в мастере (DeepFilterNet v0.5.6) или задайте "
                "DEEP_FILTER_BINARY."
            ),
            links=() if deep_filter_available else (LINK_DEEP_FILTER,),
        )
    )

    if _truthy(env.get("SLIDES_ENABLED"), default=False):
        tesseract_available = _binary_available("tesseract")
        checks.append(
            DoctorCheck(
                key="bin:tesseract",
                label="Бинарник tesseract (OCR слайдов)",
                ok=tesseract_available,
                critical=False,
                detail="tesseract",
                hint=(
                    ""
                    if tesseract_available
                    else f"{_tesseract_hint()} Либо установите extra 'slides' "
                    "(RapidOCR)."
                ),
                links=() if tesseract_available else (LINK_TESSERACT,),
            )
        )
    return checks


def _nemo_speech_doctor(
    binary: str, library_path: str | None
) -> tuple[list[str], bool] | None:
    """Запускает ``nemo-speech doctor`` и разбирает устройства.

    Возвращает ``(gpu-устройства, есть ли Vulkan-бэкенд)`` либо ``None``, если
    запустить не удалось. Проверка дешёвая: модель не загружается.
    """
    proc = _run_command([binary, "doctor"], library_path)
    if proc is None or proc.returncode != 0:
        return None
    output = (proc.stdout or "") + (proc.stderr or "")
    gpu_devices = [
        line.strip()
        for line in output.splitlines()
        if line.strip().startswith("[") and "gpu" in line.casefold()
    ]
    has_vulkan = "backend_vulkan" in output.casefold()
    return gpu_devices, has_vulkan


def _nemo_speech_model_status(model: str) -> nemo_speech_assets.NemoSpeechModelStatus:
    """Локальное состояние модели Sortformer (кэш nemo-speech или явный .gguf)."""
    return nemo_speech_assets.model_status(model)


def _check_nemo_speech(env: Mapping[str, str]) -> list[DoctorCheck]:
    """Проверяет бинарник и устройства NeMo-Speech.cpp (#62).

    Проверка выполняется, когда диаризация включена и движок не ``pyannote``.
    При ``auto`` отсутствие бинарника не критично (используется pyannote);
    при явном ``nemo-speech`` — критично.
    """
    if not _truthy(env.get("DIARIZATION_ENABLED"), default=True):
        return []
    engine = _diarization_engine(env)
    if engine in {"pyannote", "sherpa"} or engine in EXTERNAL_DIARIZATION_ENGINES:
        return []

    explicit = engine in {"nemo-speech", "hybrid"}
    binary = (
        env.get("NEMO_SPEECH_BINARY", DEFAULT_NEMO_SPEECH_BINARY).strip()
        or DEFAULT_NEMO_SPEECH_BINARY
    )
    available = _binary_available(binary)
    if not available and not explicit:
        # auto: nemo-speech не найден — будет выбран pyannote, не ошибка.
        return [
            DoctorCheck(
                key="bin:nemo-speech",
                label="Бинарник nemo-speech",
                ok=True,
                critical=False,
                detail=f"не найден ({binary}) — авто-выбор использует pyannote",
            )
        ]

    checks = [
        DoctorCheck(
            key="bin:nemo-speech",
            label="Бинарник nemo-speech",
            ok=available,
            critical=explicit,
            detail=binary or "не задан",
            hint=(
                ""
                if available or not explicit
                else "Соберите nemo-speech (автоскачивание недоступно) и задайте "
                "NEMO_SPEECH_BINARY/--nemo-speech-binary."
            ),
        )
    ]
    if not available:
        return checks

    # Модель: путь к .gguf проверяем как файл, имя/HF-репозиторий грузится по
    # требованию — мягкая проверка.
    model = (
        env.get("NEMO_SPEECH_MODEL", DEFAULT_NEMO_SPEECH_MODEL).strip()
        or DEFAULT_NEMO_SPEECH_MODEL
    )
    if Path(model).suffix.casefold() == ".gguf":
        model_ok = _is_file(Path(model).expanduser())
        checks.append(
            DoctorCheck(
                key="model:nemo-speech",
                label="Модель nemo-speech",
                ok=model_ok,
                critical=explicit,
                detail=model,
                hint=(
                    ""
                    if model_ok
                    else "Укажите путь к существующему .gguf либо HF-репозиторий."
                ),
            )
        )
    else:
        cached = _nemo_speech_model_status(model)
        detail = (
            f"{model} (в кэше: {cached.path})"
            if cached.present and cached.path
            else f"{model} — нет в кэше, будет скачана при первом запуске"
        )
        checks.append(
            DoctorCheck(
                key="model:nemo-speech",
                label="Модель nemo-speech",
                ok=cached.present,
                critical=False,
                detail=detail,
                hint=(
                    ""
                    if cached.present
                    else "Модель можно скачать в веб-интерфейсе: "
                    "Настройки → Диаризация → «Скачать модель Sortformer»."
                ),
            )
        )

    raw_lib = env.get("NEMO_SPEECH_LIB_PATH", "").strip() or None
    safe_lib = (
        effective_library_path(raw_lib, forbidden_libs=NEMO_SPEECH_FORBIDDEN_LIBS)
        if raw_lib
        else None
    )
    requested_device = (
        env.get("NEMO_SPEECH_DEVICE", DEFAULT_NEMO_SPEECH_DEVICE).strip().casefold()
        or DEFAULT_NEMO_SPEECH_DEVICE
    )
    result = _nemo_speech_doctor(binary, safe_lib)
    if result is None:
        checks.append(
            DoctorCheck(
                key="bin:nemo-speech-doctor",
                label="nemo-speech: устройства",
                ok=False,
                critical=explicit,
                detail="не удалось запустить 'nemo-speech doctor'",
                hint=(
                    "Проверьте, что бинарник исполняем, а библиотеки доступны "
                    "(RUNPATH бинарника или NEMO_SPEECH_LIB_PATH)."
                ),
            )
        )
        return checks

    gpu_devices, has_vulkan = result
    if gpu_devices:
        checks.append(
            DoctorCheck(
                key="bin:nemo-speech-doctor",
                label="nemo-speech: устройства",
                ok=True,
                critical=False,
                detail="GPU: " + "; ".join(gpu_devices[:2]),
            )
        )
    elif has_vulkan or requested_device == "vulkan":
        checks.append(
            DoctorCheck(
                key="bin:nemo-speech-doctor",
                label="nemo-speech: устройства",
                ok=False,
                critical=False,
                detail=(
                    "Vulkan-сборка, но GPU не обнаружен — будет использован CPU"
                ),
                hint=(
                    "Проверьте драйвер Vulkan (RADV) и отсутствие "
                    "libstdc++.so.6/libgcc_s.so.1 в каталоге библиотек "
                    "nemo-speech."
                ),
            )
        )
    else:
        checks.append(
            DoctorCheck(
                key="bin:nemo-speech-doctor",
                label="nemo-speech: устройства",
                ok=True,
                critical=False,
                detail="CPU (GPU/Vulkan не обнаружен)",
            )
        )
    return checks


def _check_models(env: Mapping[str, str]) -> list[DoctorCheck]:
    checks: list[DoctorCheck] = []
    backend = env.get("ASR_BACKEND", DEFAULT_ASR_BACKEND.value).strip()
    diarization = _truthy(env.get("DIARIZATION_ENABLED"), default=True)
    llm_enabled = _truthy(env.get("LLM_ENABLED"), default=False)

    if backend == AsrBackend.WHISPER_CPP.value:
        raw = env.get("WHISPER_CPP_MODEL", "").strip()
        path = Path(raw) if raw else None
        ok = path is not None and _is_file(path)
        checks.append(
            DoctorCheck(
                key="model:whisper",
                label="Модель whisper.cpp (ggml)",
                ok=ok,
                critical=True,
                detail=raw or "не задана",
                hint="" if ok else "Задайте WHISPER_CPP_MODEL/--whisper-cpp-model.",
                links=() if ok else (LINK_GGML_MODELS,),
            )
        )
    elif backend == AsrBackend.GIGAAM.value:
        # GigaAM через onnx-asr: модель скачивается с Hugging Face или берётся
        # из GIGAAM_MODEL_PATH. Локальный файл не обязателен — мягкая проверка.
        raw = env.get("GIGAAM_MODEL_PATH", "").strip()
        if raw and _is_dir(Path(raw)):
            detail = f"локальный каталог: {raw}"
        elif raw:
            detail = "путь не найден — модель будет загружена с Hugging Face"
        else:
            detail = "модель будет загружена с Hugging Face при первом запуске"
        checks.append(
            DoctorCheck(
                key="model:gigaam",
                label="Модель GigaAM (onnx-asr)",
                ok=True,
                critical=False,
                detail=detail,
            )
        )

    if llm_enabled:
        raw = env.get("LLM_MODEL", "").strip()
        path = Path(raw) if raw else None
        ok = path is not None and _is_file(path)
        checks.append(
            DoctorCheck(
                key="model:llm",
                label="Модель LLM (GGUF)",
                ok=ok,
                critical=True,
                detail=raw or "не задана",
                hint="" if ok else "Задайте LLM_MODEL/--llm-model.",
                links=() if ok else (LINK_LLAMA_CPP,),
            )
        )

    if (
        diarization
        and _diarization_engine(env) not in {"nemo-speech", "hybrid", "sherpa"}
        and _diarization_engine(env) not in EXTERNAL_DIARIZATION_ENGINES
    ):
        raw = env.get("PYANNOTE_LOCAL_MODEL", "").strip()
        if raw:
            path = Path(raw)
            ok = _is_dir(path)
            checks.append(
                DoctorCheck(
                    key="model:pyannote",
                    label="Локальная модель диаризации",
                    ok=ok,
                    critical=True,
                    detail=raw,
                    hint="" if ok else "Путь PYANNOTE_LOCAL_MODEL не найден.",
                    links=() if ok else (LINK_PYANNOTE_MODEL,),
                )
            )
        else:
            checks.append(
                DoctorCheck(
                    key="model:pyannote",
                    label="Локальная модель диаризации",
                    ok=True,
                    critical=False,
                    detail="не задана (модель будет загружена с Hugging Face)",
                )
            )

    if diarization and _diarization_engine(env) == "sherpa":
        checks.append(_check_sherpa_models(env))
    return checks


def _check_sherpa_models(env: Mapping[str, str]) -> DoctorCheck:
    """Проверяет наличие CAM++ и silero VAD для движка ``sherpa`` (не скачивая).

    Модели грузятся по требованию при первом запуске — отсутствие в кэше не
    критично, но показываем состояние и путь кэша.
    """
    from audio_transcriber.diarization import embeddings, speaker_count

    model = (
        env.get("DIARIZATION_ESTIMATE_MODEL", DEFAULT_DIARIZATION_ESTIMATE_MODEL).strip()
        or DEFAULT_DIARIZATION_ESTIMATE_MODEL
    )
    try:
        embedding_model = embeddings.resolve_embedding_model(model, download=False)
        vad_model = speaker_count.resolve_vad_model(download=False)
    except Exception:  # noqa: BLE001 — проверка не должна ронять доктора
        embedding_model, vad_model = None, None
    ready = embedding_model is not None and vad_model is not None
    cache_dir = embeddings.default_model_cache_dir()
    return DoctorCheck(
        key="model:sherpa",
        label="Модели диаризации sherpa (CAM++ + silero VAD)",
        ok=ready,
        critical=False,
        detail=(
            f"готовы ({cache_dir})"
            if ready
            else f"не в кэше ({cache_dir}) — будут загружены при первом запуске"
        ),
    )


def _check_vulkan(env: Mapping[str, str]) -> DoctorCheck:
    backend = env.get("ASR_BACKEND", DEFAULT_ASR_BACKEND.value).strip()
    if backend != AsrBackend.WHISPER_CPP.value:
        return DoctorCheck(
            key="vulkan",
            label="GPU Vulkan",
            ok=True,
            critical=False,
            detail=f"не применимо (бэкенд {backend or DEFAULT_ASR_BACKEND.value})",
        )
    binary = env.get("WHISPER_CPP_BINARY", DEFAULT_WHISPER_BINARY).strip()
    if not _binary_available(binary):
        return DoctorCheck(
            key="vulkan",
            label="GPU Vulkan",
            ok=False,
            critical=False,
            detail="не удалось проверить: whisper-cli не найден",
            hint="Сначала установите/укажите whisper-cli.",
        )
    lib_path = env.get("WHISPER_CPP_LIB_PATH", "").strip() or None

    # 1. Устройства, если билд поддерживает --list-devices.
    devices = _vulkan_devices(binary, lib_path)
    if devices:
        return DoctorCheck(
            key="vulkan",
            label="GPU Vulkan",
            ok=True,
            critical=False,
            detail="Vulkan: " + "; ".join(devices[:3]),
        )

    # 2. Собран ли Vulkan вообще: libggml-vulkan рядом с бинарником/в lib
    #    либо GPU-флаги в --help (дешёвая проверка, модель не грузим).
    vulkan_built = _vulkan_library_present(lib_path, binary) or _supports_gpu_flags(
        _whisper_help(binary, lib_path)
    )
    if not vulkan_built:
        return DoctorCheck(
            key="vulkan",
            label="GPU Vulkan",
            ok=False,
            critical=False,
            detail="Vulkan не обнаружен (нет libggml-vulkan и билд без GPU-флагов)",
            hint=(
                "Соберите whisper.cpp с Vulkan. "
                "Без Vulkan ASR пойдёт на CPU (медленнее)."
            ),
            links=(LINK_WHISPER_CPP,),
        )

    # 3. Vulkan собран, но whisper-device не перечислил — пробуем vulkaninfo.
    info_devices = _vulkaninfo_devices()
    if info_devices:
        return DoctorCheck(
            key="vulkan",
            label="GPU Vulkan",
            ok=True,
            critical=False,
            detail="Vulkan: " + "; ".join(info_devices[:3]),
        )
    return DoctorCheck(
        key="vulkan",
        label="GPU Vulkan",
        ok=True,
        critical=False,
        detail="Vulkan собран (libggml-vulkan), устройство не определено",
    )


def _unsafe_config_env_mode(config_env_path: Path) -> str | None:
    """Восьмеричный режим ``config.env``, если права шире ``0600``.

    ``None`` — права безопасны либо платформа не POSIX (на Windows
    POSIX-режимы не применяются). Файл содержит живые токены, поэтому доступ
    группе или остальным (любые биты вне ``0600``) небезопасен.
    """
    if os.name != "posix":
        return None
    try:
        mode = stat.S_IMODE(config_env_path.stat().st_mode)
    except OSError:
        return None
    if mode & 0o077:
        return f"{mode:04o}"
    return None


def _check_config_env(config_env_path: Path | None) -> DoctorCheck:
    if config_env_path is None:
        return DoctorCheck(
            key="config_env",
            label="config.env",
            ok=False,
            critical=False,
            detail="не найден",
            hint="Скопируйте config.example.env в config.env (необязательно при CLI-флагах).",
        )
    readable = False
    try:
        with open(config_env_path, encoding="utf-8") as handle:
            handle.read(1)
        readable = True
    except OSError:
        readable = False
    if not readable:
        return DoctorCheck(
            key="config_env",
            label="config.env",
            ok=False,
            critical=False,
            detail=str(config_env_path),
            hint="Файл не читается — проверьте права доступа.",
        )
    unsafe_mode = _unsafe_config_env_mode(config_env_path)
    if unsafe_mode is not None:
        return DoctorCheck(
            key="config_env",
            label="config.env",
            ok=False,
            critical=False,
            detail=f"{config_env_path} (права {unsafe_mode})",
            hint=(
                "Файл содержит токены, но доступен группе/остальным. "
                "Ограничьте доступ: chmod 600 config.env."
            ),
        )
    return DoctorCheck(
        key="config_env",
        label="config.env",
        ok=True,
        critical=False,
        detail=str(config_env_path),
    )


def _check_hf_token(env: Mapping[str, str]) -> DoctorCheck:
    token = (env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    diarization = _truthy(env.get("DIARIZATION_ENABLED"), default=True)
    local_model = env.get("PYANNOTE_LOCAL_MODEL", "").strip()
    engine = _diarization_engine(env)
    needed = (
        diarization
        and not local_model
        and engine not in {"nemo-speech", "hybrid", "sherpa"}
        and engine not in EXTERNAL_DIARIZATION_ENGINES
    )
    if not needed:
        return DoctorCheck(
            key="hf_token",
            label="Токен Hugging Face",
            ok=True,
            critical=False,
            detail="не требуется",
        )
    return DoctorCheck(
        key="hf_token",
        label="Токен Hugging Face",
        ok=bool(token),
        critical=True,
        detail="задан" if token else "не задан",
        hint="" if token else "Задайте HF_TOKEN в config.env или --hf-token (значение не выводится).",
        links=() if token else (LINK_HF_TOKENS, LINK_PYANNOTE_MODEL),
    )


#: Ориентиры «слабое железо» из docs/architecture/memory.md: 4/8/16 ГБ RAM.
_MEMORY_TIERS_GB = (4.0, 8.0, 16.0)


def _total_ram_gb() -> float | None:
    """Физическая RAM машины в ГБ (Linux ``/proc/meminfo``) или ``None``."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return float(line.split()[1]) / (1024 * 1024)
    except (OSError, ValueError, IndexError):
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return None
    if pages <= 0 or page_size <= 0:
        return None
    return pages * page_size / (1024**3)


def _available_ram_gb() -> float | None:
    """Доступная RAM в ГБ (Linux ``/proc/meminfo: MemAvailable``) или ``None``."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / (1024 * 1024)
    except (OSError, ValueError, IndexError):
        return None
    return None


def _gguf_model_gb(name: str, default: float) -> float:
    """Грубая оценка RAM под GGUF-модель по её имени/пути (ГБ)."""
    lowered = name.casefold()
    for token, value in (
        ("0.5b", 0.7),
        ("1.5b", 1.2),
        ("1.5", 1.2),
        ("13b", 8.5),
        ("7b", 4.7),
        ("3b", 2.1),
    ):
        if token in lowered:
            return value
    return default


def _whisper_cpp_model_gb(name: str) -> float:
    """Оценка RAM whisper.cpp на CPU по имени ggml-модели (ГБ)."""
    lowered = name.casefold()
    if "large" in lowered or "turbo" in lowered:
        return 1.9
    if "medium" in lowered:
        return 1.5
    if "small" in lowered:
        return 0.5
    if "base" in lowered:
        return 0.25
    if "tiny" in lowered:
        return 0.15
    return 1.0


def _estimate_config_memory_gb(env: Mapping[str, str]) -> float:
    """Оценка пиковой RAM выбранной конфигурации (ГБ).

    Ориентиры — из эмпирического профиля (docs/architecture/memory-profile.md):
    whisper.cpp на GPU держит модель в VRAM (~0.3 ГБ RAM), на CPU — всю модель
    в памяти; faster-whisper/pyannote живут в процессе вместе с torch; LLM —
    отдельный процесс под размер модели.
    """
    backend = env.get("ASR_BACKEND", DEFAULT_ASR_BACKEND.value).strip().casefold()
    device = env.get("DEVICE", "auto").strip().casefold()
    diarization = _truthy(env.get("DIARIZATION_ENABLED"), default=True)
    engine = (env.get("DIARIZATION_ENGINE", "") or DEFAULT_DIARIZATION_ENGINE).strip().casefold()
    denoise = _truthy(env.get("DENOISE"), default=True)
    llm_enabled = _truthy(env.get("LLM_ENABLED"), default=False)
    llm_provider = env.get("LLM_PROVIDER", "llama").strip().casefold() or "llama"

    needs_torch = (
        backend == AsrBackend.FASTER_WHISPER.value
        or (diarization and engine in {"auto", "pyannote"})
    )
    total = 0.6 if needs_torch else 0.15

    if backend == AsrBackend.FASTER_WHISPER.value:
        total += 1.6
    elif backend == AsrBackend.WHISPER_CPP.value:
        model = env.get("WHISPER_CPP_MODEL", "")
        total += _whisper_cpp_model_gb(model) if device == "cpu" else 0.3
    elif backend == AsrBackend.GIGAAM.value:
        total += 0.4 if env.get("GIGAAM_QUANTIZATION", "").strip() else 0.9

    if diarization:
        if engine == "sherpa":
            total += 0.3
        elif engine == "nemo-speech":
            total += 0.2
        elif engine == "hybrid":
            total += 0.4
        elif engine in EXTERNAL_DIARIZATION_ENGINES:
            pass  # внешний API — локальной модели нет
        else:  # auto / pyannote
            total += 0.9

    if denoise:
        total += 0.5
    if llm_enabled and llm_provider == "llama":
        total += _gguf_model_gb(env.get("LLM_MODEL", ""), 4.7)
    return total


def _check_memory_fit(env: Mapping[str, str]) -> DoctorCheck:
    """Предупреждает, если конфигурация не влезает в доступную RAM (#144).

    Проверка некритичная: даже тяжёлая конфигурация запускается (с риском
    свопа/OOM), поэтому это предупреждение с подсказкой, какие стадии отключить.
    """
    total = _total_ram_gb()
    if total is None:
        return DoctorCheck(
            key="memory_fit",
            label="Память: конфигурация и доступная RAM",
            ok=True,
            critical=False,
            detail="объём RAM не удалось определить",
        )
    available = _available_ram_gb()
    headroom = available if available is not None else total
    need = _estimate_config_memory_gb(env)
    ok = need <= headroom
    tier = next(
        (value for value in _MEMORY_TIERS_GB if value >= need), _MEMORY_TIERS_GB[-1]
    )
    detail = (
        f"оценка конфигурации ~{need:.1f} ГБ (ориентир ~{tier:.0f} ГБ); "
        f"доступно {headroom:.1f} ГБ из {total:.1f} ГБ"
    )
    hint = (
        ""
        if ok
        else (
            "Конфигурация тяжелее доступной памяти — возможны своп и OOM. "
            "Отключите денойз и LLM, выберите движок диаризации sherpa (или "
            "выключите её), модель whisper.cpp base/small или профиль «Слабое железо»."
        )
    )
    return DoctorCheck(
        key="memory_fit",
        label="Память: конфигурация и доступная RAM",
        ok=ok,
        critical=False,
        detail=detail,
        hint=hint,
    )


def _check_writable(env: Mapping[str, str]) -> list[DoctorCheck]:
    output_raw = env.get("OUTPUT_DIR", DEFAULT_OUTPUT_DIR).strip() or DEFAULT_OUTPUT_DIR
    output_dir = Path(output_raw)
    checks = [
        DoctorCheck(
            key="output_dir",
            label="Каталог результатов (запись)",
            ok=_dir_writable(output_dir),
            critical=True,
            detail=str(output_dir),
            hint="Проверьте права на запись в каталог результатов.",
        )
    ]
    cache_dir = output_dir / ".cache"
    checks.append(
        DoctorCheck(
            key="cache_dir",
            label="Каталог кэша (запись)",
            ok=_dir_writable(cache_dir),
            critical=False,
            detail=str(cache_dir),
            hint="Без кэша транскрибация просто пересчитывается каждый раз.",
        )
    )
    return checks


def run_doctor(
    config_env_path: Path | None, env: Mapping[str, str]
) -> list[DoctorCheck]:
    """Прогоняет все проверки и возвращает отчёт в порядке вывода."""
    checks: list[DoctorCheck] = [_check_python()]
    checks.extend(_check_dependencies(env))
    checks.extend(_check_binaries(env))
    checks.extend(_check_nemo_speech(env))
    checks.extend(_check_models(env))
    checks.append(_check_vulkan(env))
    checks.append(_check_config_env(config_env_path))
    checks.append(_check_hf_token(env))
    checks.extend(_check_writable(env))
    checks.append(_check_memory_fit(env))
    return checks


def has_critical_failures(checks: list[DoctorCheck]) -> bool:
    """Есть ли среди проверок критичные провалы (определяет код возврата)."""
    return any((not check.ok) and check.critical for check in checks)


def format_report(checks: list[DoctorCheck]) -> str:
    """Форматирует отчёт со статусами ✓/✗ и подсказками."""
    lines: list[str] = []
    for check in checks:
        mark = "✓" if check.ok else "✗"
        suffix = "" if check.ok or check.critical else " [не критично]"
        line = f"{mark} {check.label}{suffix}"
        if check.detail:
            line += f" — {check.detail}"
        lines.append(line)
        if not check.ok and check.hint:
            lines.append(f"    → {check.hint}")

    failed = sum(1 for check in checks if not check.ok)
    critical = sum(1 for check in checks if not check.ok and check.critical)
    summary = f"Итог: проверок {len(checks)}, проблем {failed} (критичных {critical})."
    if critical == 0:
        summary += " Критичных проблем нет."
    lines.append(summary)
    return "\n".join(lines)
