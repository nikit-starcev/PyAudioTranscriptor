"""Обнаружение GPU-устройств для веб-настроек (человекочитаемый выбор).

Отдаёт структурированные списки устройств для двух независимых перечислений:

* ``whisper.cpp`` (``-dev N``) — порядок из ``vulkaninfo --summary`` (GPU0,
  GPU1, ...), с типом устройства (встроенная/дискретная/программная);
* ``nemo-speech`` (``--device vulkan:N`` / ``cuda:N``) — строки из
  ``nemo-speech doctor`` вида ``[0] integrated-gpu AMD Radeon Graphics ...``.

UI строит по ним выпадающие списки вместо ручного ввода индексов.
"""

from __future__ import annotations

import logging
import re
import shutil
from collections.abc import Mapping, Sequence

from audio_transcriber import doctor
from audio_transcriber.config.defaults import DEFAULT_NEMO_SPEECH_BINARY
from audio_transcriber.diarization import nemo_speech_assets

logger = logging.getLogger(__name__)

_NEMO_DEVICE_RE = re.compile(
    r"^\s*\[(\d+)\]\s+(\S+)\s+(.+?)(?:\s+\(([\d.]+)\s*GiB\))?\s*$"
)

_KIND_BY_VULKAN_TYPE = {
    "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU": "integrated",
    "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU": "discrete",
    "PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU": "virtual",
    "PHYSICAL_DEVICE_TYPE_CPU": "cpu",
    "PHYSICAL_DEVICE_TYPE_OTHER": "other",
}

_KIND_BY_NEMO_KIND = {
    "integrated-gpu": "integrated",
    "gpu": "discrete",
    "cpu": "cpu",
}


def parse_vulkaninfo_summary(text: str) -> list[dict[str, object]]:
    """Разбирает ``vulkaninfo --summary`` в список устройств с индексами GPU."""
    devices: list[dict[str, object]] = []
    current: dict[str, object] | None = None

    def flush() -> None:
        nonlocal current
        if current is not None and current.get("name"):
            devices.append(current)
        current = None

    for line in text.splitlines():
        stripped = line.strip()
        match = re.fullmatch(r"GPU(\d+):", stripped)
        if match:
            flush()
            current = {
                "index": int(match.group(1)),
                "name": "",
                "kind": "other",
            }
            continue
        if current is None or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        key = key.strip()
        value = value.strip()
        if key == "deviceName":
            current["name"] = value
        elif key == "deviceType":
            current["kind"] = _KIND_BY_VULKAN_TYPE.get(value, "other")
    flush()
    return devices


def parse_nemo_speech_devices(
    lines: Sequence[str], *, device_prefix: str = "vulkan"
) -> list[dict[str, object]]:
    """Разбирает строки устройств ``nemo-speech doctor`` в структурированный список."""
    devices: list[dict[str, object]] = []
    for line in lines:
        match = _NEMO_DEVICE_RE.match(line)
        if match is None:
            continue
        index = int(match.group(1))
        raw_kind = match.group(2).casefold()
        name = match.group(3).strip()
        memory = float(match.group(4)) if match.group(4) else None
        kind = _KIND_BY_NEMO_KIND.get(raw_kind, "other")
        devices.append(
            {
                "index": index,
                "value": f"{device_prefix}:{index}",
                "name": name,
                "kind": kind,
                "memory_gib": memory,
            }
        )
    return devices


def _whisper_devices(env: Mapping[str, str]) -> list[dict[str, object]]:
    """Vulkan-устройства whisper.cpp (индекс = номер GPU из vulkaninfo)."""
    devices: list[dict[str, object]] = []
    if shutil.which("vulkaninfo"):
        proc = doctor._run_command(["vulkaninfo", "--summary"])
        if proc is not None:
            output = (proc.stdout or "") + (proc.stderr or "")
            if proc.returncode == 0:
                devices = parse_vulkaninfo_summary(output)
    if devices:
        return devices

    # Fallback: порядок имён из --list-devices/whisper-device, без типа.
    binary = str(env.get("WHISPER_CPP_BINARY", "")).strip() or doctor.DEFAULT_WHISPER_BINARY
    lib_path = str(env.get("WHISPER_CPP_LIB_PATH", "")).strip() or None
    names = doctor._vulkan_devices(binary, lib_path) or doctor._vulkaninfo_devices() or []
    return [
        {
            "index": index,
            "name": name,
            "kind": "cpu" if "llvmpipe" in name.casefold() or "lavapipe" in name.casefold() else "other",
        }
        for index, name in enumerate(names)
    ]


def _recommended_index(devices: Sequence[Mapping[str, object]]) -> int | None:
    for kind in ("discrete", None):
        for device in devices:
            device_kind = device.get("kind")
            if (kind is not None and device_kind == kind) or (
                kind is None and device_kind != "cpu"
            ):
                index = device.get("index")
                if isinstance(index, int):
                    return index
    return None


def detect_gpu_devices(env: Mapping[str, str]) -> dict[str, object]:
    """Собирает списки GPU для whisper.cpp и nemo-speech + рекомендацию."""
    whisper = _whisper_devices(env)
    whisper_hardware = [d for d in whisper if d.get("kind") != "cpu"]
    whisper_recommended = _recommended_index(whisper_hardware)

    nemo_binary = str(env.get("NEMO_SPEECH_BINARY", "")).strip() or DEFAULT_NEMO_SPEECH_BINARY
    nemo_lib = str(env.get("NEMO_SPEECH_LIB_PATH", "")).strip() or None
    try:
        probe = nemo_speech_assets.probe_binary(nemo_binary, nemo_lib)
    except Exception as exc:  # noqa: BLE001 — детект не должен ронять настройки
        logger.debug("Не удалось опросить nemo-speech: %s", exc)
        probe = None
    nemo_lines = tuple(probe.devices) if probe is not None else ()
    prefix = "vulkan" if probe is None or probe.has_vulkan else "cuda"
    nemo = [
        device
        for device in parse_nemo_speech_devices(nemo_lines, device_prefix=prefix)
        if device.get("kind") != "cpu"
    ]
    nemo_recommended = None
    for device in nemo:
        if device.get("kind") == "discrete":
            nemo_recommended = device["value"]
            break
    if nemo_recommended is None and nemo:
        nemo_recommended = nemo[0]["value"]

    return {
        "whisper_cpp": {
            "devices": whisper,
            "recommended": whisper_recommended,
        },
        "nemo_speech": {
            "devices": nemo,
            "recommended": nemo_recommended,
        },
    }
