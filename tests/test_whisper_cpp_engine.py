"""Тесты whisper.cpp: защита процесса реестром и очистка ресурсов.

Реальный бинарник не запускается — ``subprocess.Popen`` подменяется заглушкой.
"""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from audio_transcriber.transcription import whisper_cpp_engine as whisper_module
from audio_transcriber.transcription.whisper_cpp_engine import WhisperCppRecognizer
from audio_transcriber.utils import subprocess_registry
from audio_transcriber.utils.audio import AudioProbe
from audio_transcriber.utils.exceptions import TranscriptionError


class _FakeProc:
    def __init__(
        self,
        pid: int,
        returncode: int,
        *,
        stderr: list[str] | None = None,
    ) -> None:
        self.pid = pid
        self.returncode = returncode
        self.stderr = iter(stderr if stderr is not None else ["progress = 50%\n"])

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        return self.returncode

    def terminate(self) -> None:
        pass

    def kill(self) -> None:
        pass


def test_whisper_process_is_unregistered_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "model.bin"
    model.write_bytes(b"fake")
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"")

    def _fake_popen(*_args: object, **_kwargs: object) -> _FakeProc:
        return _FakeProc(pid=4242, returncode=1)

    monkeypatch.setattr(
        whisper_module, "load_waveform", lambda _path: np.zeros(16000, dtype=np.float32)
    )
    monkeypatch.setattr(whisper_module, "write_wav", lambda _path, _waveform: None)
    monkeypatch.setattr(whisper_module.subprocess, "Popen", _fake_popen)

    recognizer = WhisperCppRecognizer(model)

    with pytest.raises(TranscriptionError):
        recognizer.transcribe(audio)

    # Процесс зарегистрирован на время работы и снят в finally.
    assert 4242 not in subprocess_registry._active_processes


def _json_payload() -> dict:
    return {
        "result": {"language": "ru"},
        "transcription": [
            {
                "offsets": {"from": 0, "to": 1000},
                "text": " привет",
                "tokens": [{"text": " при", "p": 0.9}],
            },
            {
                "offsets": {"from": 1000, "to": 2500},
                "text": " мир",
                "tokens": [{"text": " мир", "p": 0.8}],
            },
        ],
    }


def _install_fake_popen(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict,
    *,
    captured: list[list[str]] | None = None,
    returncode: int = 0,
    stderr: list[str] | None = None,
    patch_audio: bool = True,
) -> None:
    """Подменяет Popen: пишет JSON-результат туда, куда просит ``-of``."""

    def _fake_popen(cmd: list[str], *_args: object, **_kwargs: object) -> _FakeProc:
        if captured is not None:
            captured.append(list(cmd))
        base = Path(cmd[cmd.index("-of") + 1])
        Path(str(base) + ".json").write_text(json.dumps(payload), encoding="utf-8")
        return _FakeProc(pid=777, returncode=returncode, stderr=stderr)

    if patch_audio:
        monkeypatch.setattr(
            whisper_module, "load_waveform", lambda _path: np.zeros(48000, dtype=np.float32)
        )
        monkeypatch.setattr(whisper_module, "write_wav", lambda _path, _waveform: None)
    monkeypatch.setattr(whisper_module.subprocess, "Popen", _fake_popen)


def _write_wav(
    path: Path, *, sample_rate: int = 16000, channels: int = 1, frames: int = 32000
) -> None:
    """Пишет реальный PCM WAV (s16) для проверки probe/passthrough."""

    t = np.arange(frames, dtype=np.float32) / sample_rate
    mono = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767.0).astype(np.int16)
    data = np.repeat(mono[:, None], channels, axis=1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(data.tobytes())


def test_duration_taken_from_audio_not_last_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "model.bin"
    model.write_bytes(b"fake")
    # 3 секунды аудио при конце последнего сегмента 2.5 с (хвостовая тишина).
    captured: list[list[str]] = []
    _install_fake_popen(monkeypatch, _json_payload(), captured=captured)

    recognizer = WhisperCppRecognizer(model)
    segments, language, duration = recognizer.transcribe(tmp_path / "audio.wav")

    assert language == "ru"
    assert duration == pytest.approx(3.0)
    assert duration >= segments[-1].end
    assert [segment.text for segment in segments] == ["привет", "мир"]


def test_vad_disabled_without_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tmp_path / "model.bin"
    model.write_bytes(b"fake")
    captured: list[list[str]] = []
    _install_fake_popen(monkeypatch, _json_payload(), captured=captured)

    WhisperCppRecognizer(model).transcribe(tmp_path / "audio.wav")

    assert "--vad" not in captured[0]


def test_vad_enabled_with_model_matches_faster_whisper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "model.bin"
    model.write_bytes(b"fake")
    vad_model = tmp_path / "ggml-silero-vad.bin"
    vad_model.write_bytes(b"vad")

    captured: list[list[str]] = []
    _install_fake_popen(monkeypatch, _json_payload(), captured=captured)

    WhisperCppRecognizer(model, vad_model=vad_model).transcribe(tmp_path / "audio.wav")

    cmd = captured[0]
    assert "--vad" in cmd
    assert cmd[cmd.index("-vm") + 1] == str(vad_model)
    # Условия VAD выровнены с faster_whisper.vad.VadOptions по умолчанию.
    assert cmd[cmd.index("-vt") + 1] == "0.5"
    assert cmd[cmd.index("-vspd") + 1] == "0"
    assert cmd[cmd.index("-vsd") + 1] == "2000"
    assert cmd[cmd.index("-vp") + 1] == "400"


def test_vad_skipped_when_model_file_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "model.bin"
    model.write_bytes(b"fake")
    captured: list[list[str]] = []
    _install_fake_popen(monkeypatch, _json_payload(), captured=captured)

    WhisperCppRecognizer(model, vad_model=tmp_path / "missing.bin").transcribe(
        tmp_path / "audio.wav"
    )

    assert "--vad" not in captured[0]


def test_native_16k_mono_wav_is_passed_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """16-кГц моно PCM WAV отдаётся в ``-f`` как есть, без перекодирования."""

    model = tmp_path / "model.bin"
    model.write_bytes(b"fake")
    audio = tmp_path / "audio.wav"
    _write_wav(audio, sample_rate=16000, channels=1, frames=32000)

    captured: list[list[str]] = []
    _install_fake_popen(monkeypatch, _json_payload(), captured=captured, patch_audio=False)

    calls: list[str] = []
    monkeypatch.setattr(
        whisper_module,
        "load_waveform",
        lambda *_a, **_k: calls.append("load") or np.zeros(16000, dtype=np.float32),
    )
    monkeypatch.setattr(whisper_module, "write_wav", lambda *_a, **_k: calls.append("write"))

    segments, _language, duration = WhisperCppRecognizer(model).transcribe(audio)

    cmd = captured[0]
    assert cmd[cmd.index("-f") + 1] == str(audio)
    # Ни декодирования, ни временного WAV — лишний round-trip исключён.
    assert calls == []
    assert duration == pytest.approx(2.0)
    assert [segment.text for segment in segments] == ["привет", "мир"]


def test_non_16k_wav_is_converted_to_temp_wav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WAV с другой частотой перекодируется во временный 16-кГц WAV."""

    model = tmp_path / "model.bin"
    model.write_bytes(b"fake")
    audio = tmp_path / "audio44.wav"
    _write_wav(audio, sample_rate=44100, channels=1, frames=44100)

    captured: list[list[str]] = []
    _install_fake_popen(monkeypatch, _json_payload(), captured=captured, patch_audio=False)

    written: list[Path] = []
    monkeypatch.setattr(
        whisper_module, "load_waveform", lambda _p: np.zeros(16000, dtype=np.float32)
    )
    monkeypatch.setattr(
        whisper_module, "write_wav", lambda path, _waveform: written.append(Path(path))
    )

    WhisperCppRecognizer(model).transcribe(audio)

    cmd = captured[0]
    temp_wav = Path(cmd[cmd.index("-f") + 1])
    assert temp_wav != audio
    assert temp_wav.name == "audio.wav"
    assert written == [temp_wav]


@pytest.mark.parametrize(
    "probe",
    [
        AudioProbe("mov,mp4,m4a,3gp,3g2,mj2", "aac", 44100, 2, 10.0),
        AudioProbe("matroska,webm", "opus", 48000, 2, 10.0),
        AudioProbe("wav", "pcm_s16le", 44100, 1, 10.0),
        AudioProbe("wav", "pcm_s16le", 16000, 2, 10.0),
    ],
)
def test_unsuitable_input_is_converted_to_temp_wav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe: AudioProbe
) -> None:
    """Не-WAV и WAV с неподходящими частотой/каналами конвертируются."""

    model = tmp_path / "model.bin"
    model.write_bytes(b"fake")
    audio = tmp_path / "input.bin"
    audio.write_bytes(b"placeholder")

    captured: list[list[str]] = []
    _install_fake_popen(monkeypatch, _json_payload(), captured=captured, patch_audio=False)

    monkeypatch.setattr(whisper_module, "probe_audio", lambda _p: probe)
    written: list[Path] = []
    monkeypatch.setattr(
        whisper_module, "load_waveform", lambda _p: np.zeros(16000, dtype=np.float32)
    )
    monkeypatch.setattr(
        whisper_module, "write_wav", lambda path, _waveform: written.append(Path(path))
    )

    WhisperCppRecognizer(model).transcribe(audio)

    cmd = captured[0]
    temp_wav = Path(cmd[cmd.index("-f") + 1])
    assert temp_wav != audio
    assert temp_wav.name == "audio.wav"
    assert written == [temp_wav]


def test_probe_failure_falls_back_to_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Если probe не удался (невалидный вход), используется прежний путь."""

    model = tmp_path / "model.bin"
    model.write_bytes(b"fake")
    audio = tmp_path / "broken.wav"
    audio.write_bytes(b"not audio")

    captured: list[list[str]] = []
    _install_fake_popen(monkeypatch, _json_payload(), captured=captured, patch_audio=False)

    written: list[Path] = []
    monkeypatch.setattr(
        whisper_module, "load_waveform", lambda _p: np.zeros(16000, dtype=np.float32)
    )
    monkeypatch.setattr(
        whisper_module, "write_wav", lambda path, _waveform: written.append(Path(path))
    )

    WhisperCppRecognizer(model).transcribe(audio)

    cmd = captured[0]
    assert Path(cmd[cmd.index("-f") + 1]).name == "audio.wav"
    assert written


class _HungProc:
    """Процесс, который никогда не завершается сам (дедлок GPU/Vulkan)."""

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.stderr: object = iter([])
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return -15 if (self.terminated or self.killed) else None

    def wait(self, timeout: float | None = None) -> int:
        raise subprocess.TimeoutExpired(cmd="whisper-cli", timeout=timeout)

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


def test_hung_process_times_out_is_killed_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Зависший whisper-cli не должен ждать вечно: таймаут → terminate + ошибка."""
    model = tmp_path / "model.bin"
    model.write_bytes(b"fake")
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"")

    hung = _HungProc(pid=5150)

    def _fake_popen(*_args: object, **_kwargs: object) -> _HungProc:
        return hung

    monkeypatch.setattr(
        whisper_module, "load_waveform", lambda _path: np.zeros(16000, dtype=np.float32)
    )
    monkeypatch.setattr(whisper_module, "write_wav", lambda _path, _waveform: None)
    monkeypatch.setattr(whisper_module.subprocess, "Popen", _fake_popen)

    recognizer = WhisperCppRecognizer(model, timeout=0.05)

    with pytest.raises(TranscriptionError) as excinfo:
        recognizer.transcribe(audio)

    assert "не завершился" in str(excinfo.value)
    assert hung.terminated and hung.killed
    assert 5150 not in subprocess_registry._active_processes


def test_timeout_none_disables_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``timeout=None`` (или <= 0) — прежнее поведение без дедлайна."""
    model = tmp_path / "model.bin"
    model.write_bytes(b"fake")

    assert WhisperCppRecognizer(model, timeout=None).timeout is None
    assert WhisperCppRecognizer(model, timeout=0).timeout is None
    assert WhisperCppRecognizer(model, timeout=12.5).timeout == 12.5


# --- Разбор битого JSON-вывода (#91) ----------------------------------------


def test_broken_json_output_raises_transcription_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Невалидный JSON от whisper-cli — понятная ошибка, а не сырой JSONDecodeError."""
    model = tmp_path / "model.bin"
    model.write_bytes(b"fake")
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"")

    def _fake_popen(cmd: list[str], *_args: object, **_kwargs: object) -> _FakeProc:
        base = Path(cmd[cmd.index("-of") + 1])
        Path(str(base) + ".json").write_text("{not json", encoding="utf-8")
        return _FakeProc(pid=778, returncode=0)

    monkeypatch.setattr(
        whisper_module, "load_waveform", lambda _path: np.zeros(48000, dtype=np.float32)
    )
    monkeypatch.setattr(whisper_module, "write_wav", lambda _path, _waveform: None)
    monkeypatch.setattr(whisper_module.subprocess, "Popen", _fake_popen)

    with pytest.raises(TranscriptionError) as excinfo:
        WhisperCppRecognizer(model).transcribe(audio)

    message = str(excinfo.value)
    assert "JSON" in message
    assert "whisper.cpp" in message


def test_malformed_segment_raises_transcription_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Сегмент без ``offsets`` — понятная ошибка с контекстом, не KeyError."""
    model = tmp_path / "model.bin"
    model.write_bytes(b"fake")
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"")
    payload = {"result": {}, "transcription": [{"text": "без офсетов"}]}
    _install_fake_popen(monkeypatch, payload)

    with pytest.raises(TranscriptionError) as excinfo:
        WhisperCppRecognizer(model).transcribe(audio)

    message = str(excinfo.value)
    assert "offsets" in message
    assert "whisper.cpp" in message


def test_empty_transcription_is_valid(tmp_path: Path) -> None:
    """Пустой ``transcription`` — валидный результат (тишина), без ошибок."""
    json_path = tmp_path / "result.json"
    json_path.write_text(
        json.dumps({"result": {"language": "ru"}, "transcription": []}),
        encoding="utf-8",
    )

    segments, detected = whisper_module._parse_whisper_output(
        json_path, word_timestamps=True
    )

    assert segments == []
    assert detected == "ru"


# --- Битый UTF-8 в stderr (#130) --------------------------------------------


def test_whisper_stderr_invalid_utf8_does_not_block_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Битый UTF-8 в stderr не убивает читателя и не блокирует whisper-cli (#130).

    Реальный дочерний процесс пишет в stderr невалидные байты и много строк:
    если читатель падает на декодировании, pipe переполняется и процесс встаёт
    на записи в stderr. Обёртка вокруг настоящего ``Popen`` сохраняет боевые
    аргументы (``text=True``/``errors="replace"``), поэтому при регрессии тест
    падает по таймауту, а не проходит.
    """
    model = tmp_path / "model.bin"
    model.write_bytes(b"fake")
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"")

    payload = json.dumps(_json_payload())
    captured_kwargs: list[dict] = []
    real_popen = subprocess.Popen

    def _fake_popen(cmd: list[str], *args: object, **kwargs: object) -> subprocess.Popen:
        captured_kwargs.append(dict(kwargs))
        output_json = str(cmd[cmd.index("-of") + 1]) + ".json"
        script = "\n".join(
            [
                "import os",
                "os.write(2, b'progress = 50%\\n')",
                "os.write(2, b'bad \\xd0\\xb0\\xd0 token\\n')",
                "for _ in range(100000):",
                "    os.write(2, b'x' * 64 + b'\\n')",
                f"open({output_json!r}, 'w').write({payload!r})",
            ]
        )
        return real_popen([sys.executable, "-c", script], *args, **kwargs)

    monkeypatch.setattr(
        whisper_module, "load_waveform", lambda _path: np.zeros(48000, dtype=np.float32)
    )
    monkeypatch.setattr(whisper_module, "write_wav", lambda _path, _waveform: None)
    monkeypatch.setattr(whisper_module.subprocess, "Popen", _fake_popen)

    segments, detected = WhisperCppRecognizer(model, timeout=10.0)._run_whisper(
        input_path=audio, output_base=tmp_path / "result", language=None
    )

    assert captured_kwargs[0].get("errors") == "replace"
    assert captured_kwargs[0].get("text") is True
    assert detected == "ru"
    assert [segment.text for segment in segments] == ["привет", "мир"]


def test_gpu_device_flag_passed_only_when_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "model.bin"
    model.write_bytes(b"fake")
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"")
    captured: list[list[str]] = []
    _install_fake_popen(monkeypatch, _json_payload(), captured=captured)

    WhisperCppRecognizer(model).transcribe(audio)
    WhisperCppRecognizer(model, gpu_device=1).transcribe(audio)

    assert "-dev" not in captured[0]
    index = captured[1].index("-dev")
    assert captured[1][index + 1] == "1"
