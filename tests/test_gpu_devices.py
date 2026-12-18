"""Тесты обнаружения GPU для веб-настроек (человекочитаемый выбор)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from audio_transcriber.diarization.nemo_speech_assets import NemoSpeechProbe
from audio_transcriber.web import gpu_devices
from audio_transcriber.web.app import create_app
from audio_transcriber.web.gpu_devices import (
    detect_gpu_devices,
    parse_nemo_speech_devices,
    parse_vulkaninfo_summary,
)
from audio_transcriber.web.paths import WebPaths

VULKANINFO = """\
GPU0:
    deviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
    deviceName         = AMD Radeon Graphics (RADV RENOIR)
GPU1:
    deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
    deviceName         = AMD Radeon RX 590 Series (RADV POLARIS10)
GPU2:
    deviceType         = PHYSICAL_DEVICE_TYPE_CPU
    deviceName         = llvmpipe (LLVM 22.1.1, 256 bits)
"""

NEMO_LINES = (
    "  [0] integrated-gpu AMD Radeon Graphics (RADV RENOIR) (15.9 GiB)",
    "  [1] gpu            AMD Radeon RX 590 Series (RADV POLARIS10) (8.0 GiB)",
    "  [2] cpu            AMD Ryzen 7 5700G with Radeon Graphics (30.7 GiB)",
)


def test_parse_vulkaninfo_summary() -> None:
    devices = parse_vulkaninfo_summary(VULKANINFO)
    assert devices == [
        {"index": 0, "name": "AMD Radeon Graphics (RADV RENOIR)", "kind": "integrated"},
        {
            "index": 1,
            "name": "AMD Radeon RX 590 Series (RADV POLARIS10)",
            "kind": "discrete",
        },
        {"index": 2, "name": "llvmpipe (LLVM 22.1.1, 256 bits)", "kind": "cpu"},
    ]


def test_parse_nemo_speech_devices() -> None:
    devices = parse_nemo_speech_devices(NEMO_LINES)
    assert devices[0] == {
        "index": 0,
        "value": "vulkan:0",
        "name": "AMD Radeon Graphics (RADV RENOIR)",
        "kind": "integrated",
        "memory_gib": 15.9,
    }
    assert devices[1]["value"] == "vulkan:1"
    assert devices[1]["kind"] == "discrete"
    assert devices[2]["kind"] == "cpu"
    assert parse_nemo_speech_devices(NEMO_LINES[:1], device_prefix="cuda")[0]["value"] == "cuda:0"


def test_detect_gpu_devices_recommends_discrete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gpu_devices.shutil, "which", lambda _name: "/usr/bin/vulkaninfo")
    monkeypatch.setattr(
        gpu_devices.doctor,
        "_run_command",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0, stdout=VULKANINFO, stderr=""
        ),
    )
    monkeypatch.setattr(
        gpu_devices.nemo_speech_assets,
        "probe_binary",
        lambda *_args, **_kwargs: NemoSpeechProbe(
            version="0.1.0", devices=NEMO_LINES[:2], has_vulkan=True
        ),
    )
    result = detect_gpu_devices({})
    assert result["whisper_cpp"]["recommended"] == 1
    assert result["nemo_speech"]["recommended"] == "vulkan:1"
    assert all(d["kind"] != "cpu" for d in result["nemo_speech"]["devices"])


def test_detect_gpu_devices_fallback_without_vulkaninfo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gpu_devices.shutil, "which", lambda _name: None)
    monkeypatch.setattr(
        gpu_devices.doctor,
        "_vulkan_devices",
        lambda *_args, **_kwargs: ["AMD Radeon Graphics", "AMD Radeon RX 590"],
    )
    monkeypatch.setattr(
        gpu_devices.nemo_speech_assets,
        "probe_binary",
        lambda *_args, **_kwargs: NemoSpeechProbe(version=None, devices=(), has_vulkan=False),
    )
    result = detect_gpu_devices({})
    assert [d["name"] for d in result["whisper_cpp"]["devices"]] == [
        "AMD Radeon Graphics",
        "AMD Radeon RX 590",
    ]
    assert result["nemo_speech"]["devices"] == []
    assert result["nemo_speech"]["recommended"] is None


def test_gpu_devices_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import audio_transcriber.web.app as app_module

    monkeypatch.setattr(app_module, "env_defaults", lambda: {})
    monkeypatch.setattr(
        app_module,
        "detect_gpu_devices",
        lambda _env: {
            "whisper_cpp": {"devices": [], "recommended": None},
            "nemo_speech": {"devices": [], "recommended": None},
        },
    )
    app = create_app(paths=WebPaths(tmp_path / "web-data"), heartbeat=0.05)
    with TestClient(app) as client:
        response = client.get("/api/gpu-devices")
        assert response.status_code == 200
        body = response.json()
        assert set(body) == {"whisper_cpp", "nemo_speech"}
