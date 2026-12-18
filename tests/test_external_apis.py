"""Тесты внешних облачных API ASR/диаризации (#151) на моках HTTP (без сети)."""

from __future__ import annotations

import json
import urllib.error
from collections.abc import Callable
from pathlib import Path

import pytest

from audio_transcriber.config.settings import AppConfig
from audio_transcriber.diarization.assemblyai_api import AssemblyAIApiDiarizer
from audio_transcriber.diarization.deepgram_api import DeepgramApiDiarizer
from audio_transcriber.diarization.factory import create_diarizer
from audio_transcriber.diarization.speechmatics_api import SpeechmaticsApiDiarizer
from audio_transcriber.domain.enums import AsrBackend, Device, ExportFormat
from audio_transcriber.external_api import (
    encode_multipart,
    http_request,
    normalize_speaker_id,
)
from audio_transcriber.transcription.assemblyai import AssemblyAIRecognizer
from audio_transcriber.transcription.deepgram import DeepgramRecognizer
from audio_transcriber.transcription.openai_api import OpenAIApiRecognizer
from audio_transcriber.transcription.speechmatics import SpeechmaticsRecognizer
from audio_transcriber.utils.audio import write_wav
from audio_transcriber.utils.exceptions import (
    ConfigurationError,
    TranscriptionError,
)
from audio_transcriber.web.config import build_job_config
from audio_transcriber.web.secrets import SecretsStore, effective_provider_api_key
from audio_transcriber.web.settings import (
    SettingsError,
    default_settings,
    validate_settings,
)


class FakeResponse:
    def __init__(
        self,
        payload: object,
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
        raw: bytes | None = None,
    ) -> None:
        self.status = status
        self._body = raw if raw is not None else json.dumps(payload).encode("utf-8")
        self.headers = headers or {"content-type": "application/json"}

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body

    def getcode(self) -> int:
        return self.status


class FakeTransport:
    """Подменяет ``urllib.request.urlopen``: отвечает по очереди или функцией."""

    def __init__(self, responses: list[FakeResponse | Exception] | Callable[[object], FakeResponse]) -> None:
        self._responses = responses
        self.requests: list[object] = []

    def __call__(self, request: object, timeout: float | None = None) -> FakeResponse:
        self.requests.append(request)
        if callable(self._responses):
            return self._responses(request)
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def bodies(self) -> list[str]:
        return [
            (getattr(req, "data", None) or b"").decode("utf-8", errors="replace")
            for req in self.requests
        ]

    def headers(self, index: int = 0) -> dict[str, str]:
        return {k.lower(): v for k, v in self.requests[index].header_items()}  # type: ignore[attr-defined]

    def urls(self) -> list[str]:
        return [str(getattr(req, "full_url", "")) for req in self.requests]


@pytest.fixture
def audio_file(tmp_path: Path) -> Path:
    path = tmp_path / "call.wav"
    path.write_bytes(b"RIFFfake-audio-bytes")
    return path


# --- Общие помощники ---------------------------------------------------------


def test_encode_multipart_contains_fields_and_file() -> None:
    body, content_type = encode_multipart(
        [("model", "whisper-1"), ("timestamp_granularities[]", "word")],
        [("file", "a.wav", b"ABC", "audio/wav")],
    )
    assert content_type.startswith("multipart/form-data; boundary=")
    text = body.decode("utf-8")
    assert 'name="model"' in text and "whisper-1" in text
    assert 'name="timestamp_granularities[]"' in text
    assert 'filename="a.wav"' in text and "ABC" in text


def test_http_request_retries_retryable_status(monkeypatch: pytest.MonkeyPatch) -> None:
    transport = FakeTransport(
        [FakeResponse({}, status=503), FakeResponse({"ok": True}, status=200)]
    )
    sleeps: list[float] = []
    monkeypatch.setattr("audio_transcriber.external_api.urllib.request.urlopen", transport)
    monkeypatch.setattr("audio_transcriber.external_api.time.sleep", sleeps.append)
    response = http_request("GET", "https://example.test/x", max_retries=1, retry_backoff=0.1)
    assert response.status == 200
    assert len(transport.requests) == 2
    assert sleeps == [0.1]


def test_http_request_does_not_retry_400(monkeypatch: pytest.MonkeyPatch) -> None:
    transport = FakeTransport([FakeResponse({}, status=400)])
    monkeypatch.setattr("audio_transcriber.external_api.urllib.request.urlopen", transport)
    with pytest.raises(Exception, match="HTTP 400"):
        http_request("GET", "https://example.test/x", max_retries=3)


def test_normalize_speaker_id() -> None:
    assert normalize_speaker_id(0) == "SPEAKER_00"
    assert normalize_speaker_id(12) == "SPEAKER_12"
    assert normalize_speaker_id("A") == "SPEAKER_00"
    assert normalize_speaker_id("B") == "SPEAKER_01"
    assert normalize_speaker_id("S2") == "SPEAKER_02"
    assert normalize_speaker_id(None) == "SPEAKER_00"


# --- OpenAI Audio Transcriptions --------------------------------------------


def test_openai_recognizer_parses_verbose_json(
    audio_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = {
        "language": "ru",
        "duration": 2.5,
        "segments": [
            {
                "start": 0.0,
                "end": 2.5,
                "text": "привет мир",
                "avg_logprob": -0.2,
                "no_speech_prob": 0.01,
                "words": [
                    {"word": "привет", "start": 0.0, "end": 1.0},
                    {"word": "мир", "start": 1.2, "end": 2.4},
                ],
            }
        ],
    }
    transport = FakeTransport([FakeResponse(payload)])
    monkeypatch.setattr("audio_transcriber.external_api.urllib.request.urlopen", transport)
    recognizer = OpenAIApiRecognizer("sk-test", max_retries=0)
    segments, language, duration = recognizer.transcribe(audio_file, language="ru")
    assert language == "ru" and duration == 2.5
    assert len(segments) == 1
    assert segments[0].text == "привет мир"
    assert segments[0].avg_logprob == -0.2
    assert [w.text for w in segments[0].words] == ["привет", "мир"]
    request = transport.requests[0]
    assert str(request.full_url) == "https://api.openai.com/v1/audio/transcriptions"  # type: ignore[attr-defined]
    assert transport.headers(0)["authorization"] == "Bearer sk-test"
    body = transport.bodies()[0]
    assert 'name="model"' in body and "whisper-1" in body
    assert "verbose_json" in body and "timestamp_granularities[]" in body


def test_openai_recognizer_chunks_large_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    audio_path = tmp_path / "long.wav"
    write_wav(audio_path, np.zeros(3 * 16000, dtype=np.float32))
    payload = {
        "language": "ru",
        "segments": [{"start": 0.0, "end": 1.0, "text": "кусок"}],
    }
    transport = FakeTransport(
        [FakeResponse(payload), FakeResponse(payload), FakeResponse(payload)]
    )
    monkeypatch.setattr("audio_transcriber.external_api.urllib.request.urlopen", transport)
    recognizer = OpenAIApiRecognizer(
        "sk-test",
        max_upload_bytes=1,
        chunk_seconds=1.0,
        max_retries=0,
    )
    segments, language, duration = recognizer.transcribe(audio_path, language="ru")
    assert len(transport.requests) == 3
    assert language == "ru"
    assert duration == pytest.approx(3.0)
    assert [round(segment.start, 2) for segment in segments] == [0.0, 1.0, 2.0]


def test_openai_recognizer_requires_key() -> None:
    with pytest.raises(TranscriptionError):
        OpenAIApiRecognizer(None)


# --- Deepgram ---------------------------------------------------------------


def test_deepgram_recognizer_parses_utterances(
    audio_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = {
        "metadata": {"duration": 4.0},
        "results": {
            "channels": [
                {
                    "detected_language": "ru",
                    "alternatives": [
                        {
                            "transcript": "привет",
                            "words": [
                                {"word": "привет", "start": 0.0, "end": 1.0, "confidence": 0.9}
                            ],
                        }
                    ],
                }
            ],
            "utterances": [
                {
                    "start": 0.0,
                    "end": 1.2,
                    "transcript": "привет",
                    "confidence": 0.9,
                    "words": [
                        {
                            "punctuated_word": "привет",
                            "start": 0.0,
                            "end": 1.1,
                            "confidence": 0.9,
                        }
                    ],
                }
            ],
        },
    }
    transport = FakeTransport([FakeResponse(payload)])
    monkeypatch.setattr("audio_transcriber.external_api.urllib.request.urlopen", transport)
    segments, language, duration = DeepgramRecognizer("dg-key", max_retries=0).transcribe(
        audio_file, language="ru"
    )
    assert language == "ru" and duration == 4.0
    assert segments[0].text == "привет"
    assert segments[0].words[0].text == "привет"
    assert transport.urls()[0].startswith("https://api.deepgram.com/v1/listen?")
    assert "utterances=true" in transport.urls()[0] and "language=ru" in transport.urls()[0]
    assert transport.headers(0)["authorization"] == "Token dg-key"


# --- AssemblyAI -------------------------------------------------------------


def test_assemblyai_recognizer_polls_and_converts_ms(
    audio_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    responses = [
        FakeResponse({"upload_url": "https://cdn.assemblyai.test/upload"}),
        FakeResponse({"id": "tr-1", "status": "queued"}),
        FakeResponse({"id": "tr-1", "status": "processing"}),
        FakeResponse(
            {
                "id": "tr-1",
                "status": "completed",
                "language_code": "ru",
                "audio_duration": 3.0,
                "text": "привет мир",
                "utterances": [
                    {
                        "start": 0,
                        "end": 2500,
                        "text": "привет мир",
                        "confidence": 0.8,
                        "words": [
                            {"text": "привет", "start": 0, "end": 1000, "confidence": 0.9},
                            {"text": "мир", "start": 1200, "end": 2400, "confidence": 0.8},
                        ],
                    }
                ],
            }
        ),
    ]
    transport = FakeTransport(responses)
    monkeypatch.setattr("audio_transcriber.external_api.urllib.request.urlopen", transport)
    segments, language, duration = AssemblyAIRecognizer(
        "aa-key", max_retries=0, poll_interval=0.0
    ).transcribe(audio_file, language="ru")
    assert language == "ru" and duration == 3.0
    assert segments[0].text == "привет мир"
    assert segments[0].words[0].start == 0.0 and segments[0].words[1].start == 1.2
    create_body = json.loads(transport.bodies()[1])
    assert create_body["audio_url"] == "https://cdn.assemblyai.test/upload"
    assert create_body["language_code"] == "ru"
    assert create_body["format_text"] is True
    assert transport.urls()[0] == "https://api.assemblyai.com/v2/upload"
    assert transport.headers(0)["authorization"] == "aa-key"


# --- Speechmatics -----------------------------------------------------------


def test_speechmatics_recognizer_job_protocol(
    audio_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    responses = [
        FakeResponse({"job": {"id": "job-1"}}),
        FakeResponse({"job": {"id": "job-1", "status": "running"}}),
        FakeResponse({"job": {"id": "job-1", "status": "done"}}),
        FakeResponse(
            {
                "metadata": {"duration": 2.0, "language": "ru"},
                "results": [
                    {
                        "type": "word",
                        "start_time": 0.0,
                        "end_time": 0.5,
                        "alternatives": [{"content": "привет", "confidence": 0.9}],
                    },
                    {
                        "type": "punctuation",
                        "start_time": 0.5,
                        "end_time": 0.5,
                        "alternatives": [{"content": ","}],
                    },
                    {
                        "type": "word",
                        "start_time": 0.6,
                        "end_time": 1.0,
                        "alternatives": [{"content": "мир", "confidence": 0.8}],
                    },
                ],
            }
        ),
    ]
    transport = FakeTransport(responses)
    monkeypatch.setattr("audio_transcriber.external_api.urllib.request.urlopen", transport)
    segments, language, duration = SpeechmaticsRecognizer(
        "sm-key", max_retries=0, poll_interval=0.0
    ).transcribe(audio_file, language="ru")
    assert language == "ru" and duration == 2.0
    assert segments[0].text == "привет, мир"
    assert segments[0].words[0].text == "привет,"
    submit_body = transport.bodies()[0]
    assert 'name="config"' in submit_body and '"language": "ru"' in submit_body
    assert 'name="data_file"' in submit_body
    assert transport.headers(0)["authorization"] == "Bearer sm-key"


# --- Адаптеры диаризации ----------------------------------------------------


def test_deepgram_diarizer_builds_speaker_segments(
    audio_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = {
        "results": {
            "utterances": [
                {"start": 0.0, "end": 1.0, "speaker": 1},
                {"start": 1.1, "end": 2.0, "speaker": 1},
                {"start": 2.2, "end": 3.0, "speaker": 0},
            ]
        }
    }
    transport = FakeTransport([FakeResponse(payload)])
    monkeypatch.setattr("audio_transcriber.external_api.urllib.request.urlopen", transport)
    segments = DeepgramApiDiarizer("dg-key", max_retries=0).diarize(audio_file)
    assert [(s.start, s.end, s.speaker_id) for s in segments] == [
        (0.0, 2.0, "SPEAKER_01"),
        (2.2, 3.0, "SPEAKER_00"),
    ]
    assert "diarize=true" in transport.urls()[0]


def test_assemblyai_diarizer_builds_speaker_segments(
    audio_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    responses = [
        FakeResponse({"upload_url": "https://cdn.assemblyai.test/upload"}),
        FakeResponse({"id": "tr-d", "status": "queued"}),
        FakeResponse(
            {
                "id": "tr-d",
                "status": "completed",
                "utterances": [
                    {"start": 0, "end": 1500, "speaker": "A"},
                    {"start": 1600, "end": 3000, "speaker": "B"},
                ],
            }
        ),
    ]
    transport = FakeTransport(responses)
    monkeypatch.setattr("audio_transcriber.external_api.urllib.request.urlopen", transport)
    segments = AssemblyAIApiDiarizer(
        "aa-key", max_retries=0, poll_interval=0.0
    ).diarize(audio_file)
    assert [(s.start, s.end, s.speaker_id) for s in segments] == [
        (0.0, 1.5, "SPEAKER_00"),
        (1.6, 3.0, "SPEAKER_01"),
    ]
    create_body = json.loads(transport.bodies()[1])
    assert create_body["speaker_labels"] is True


def test_speechmatics_diarizer_builds_speaker_segments(
    audio_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    responses = [
        FakeResponse({"job": {"id": "job-d"}}),
        FakeResponse({"job": {"id": "job-d", "status": "done"}}),
        FakeResponse(
            {
                "results": [
                    {
                        "type": "word",
                        "start_time": 0.0,
                        "end_time": 1.0,
                        "alternatives": [{"content": "да", "speaker": "S1"}],
                    },
                    {
                        "type": "word",
                        "start_time": 1.1,
                        "end_time": 2.0,
                        "alternatives": [{"content": "нет", "speaker": "S2"}],
                    },
                ]
            }
        ),
    ]
    transport = FakeTransport(responses)
    monkeypatch.setattr("audio_transcriber.external_api.urllib.request.urlopen", transport)
    segments = SpeechmaticsApiDiarizer(
        "sm-key", max_retries=0, poll_interval=0.0
    ).diarize(audio_file)
    assert [(s.start, s.end, s.speaker_id) for s in segments] == [
        (0.0, 1.0, "SPEAKER_01"),
        (1.1, 2.0, "SPEAKER_02"),
    ]
    assert '"diarization": "speaker"' in transport.bodies()[0]


# --- Конфигурация и веб-слой -------------------------------------------------


def _config(audio_file: Path, **kwargs: object) -> AppConfig:
    defaults: dict[str, object] = {
        "input_file": audio_file,
        "export_formats": (ExportFormat.TXT,),
    }
    defaults.update(kwargs)
    return AppConfig(**defaults)  # type: ignore[arg-type]


def test_external_backends_require_api_keys(audio_file: Path) -> None:
    for backend, field in (
        (AsrBackend.OPENAI_API, "openai_api_key"),
        (AsrBackend.DEEPGRAM, "deepgram_api_key"),
        (AsrBackend.ASSEMBLYAI, "assemblyai_api_key"),
        (AsrBackend.SPEECHMATICS, "speechmatics_api_key"),
    ):
        with pytest.raises(ConfigurationError, match="не задан ключ"):
            _config(audio_file, asr_backend=backend)
        config = _config(audio_file, asr_backend=backend, **{field: "secret"})
        assert config.asr_backend is backend
    for engine, field in (
        ("deepgram", "deepgram_api_key"),
        ("assemblyai", "assemblyai_api_key"),
        ("speechmatics", "speechmatics_api_key"),
    ):
        with pytest.raises(ConfigurationError, match="не задан ключ"):
            _config(audio_file, diarization_engine=engine)
        assert _config(audio_file, diarization_engine=engine, **{field: "secret"})


def test_invalid_external_base_url_rejected(audio_file: Path) -> None:
    with pytest.raises(ConfigurationError):
        _config(
            audio_file,
            asr_backend=AsrBackend.OPENAI_API,
            openai_api_key="k",
            openai_api_base_url="not-a-url",
        )


def test_factory_builds_external_diarizers(audio_file: Path) -> None:
    config = _config(
        audio_file, diarization_engine="deepgram", deepgram_api_key="dg", language="ru"
    )
    diarizer = create_diarizer(config, Device.CPU)
    assert isinstance(diarizer, DeepgramApiDiarizer)
    assert diarizer._language == "ru"
    config = _config(
        audio_file, diarization_engine="assemblyai", assemblyai_api_key="aa"
    )
    assert isinstance(create_diarizer(config, Device.CPU), AssemblyAIApiDiarizer)
    config = _config(
        audio_file, diarization_engine="speechmatics", speechmatics_api_key="sm"
    )
    assert isinstance(create_diarizer(config, Device.CPU), SpeechmaticsApiDiarizer)


def test_web_settings_external_fields(tmp_path: Path) -> None:
    settings = default_settings(
        {
            "ASR_BACKEND": "openai-api",
            "DIARIZATION_ENGINE": "deepgram",
            "OPENAI_API_MODEL": "gpt-4o-transcribe",
            "EXTERNAL_API_TIMEOUT": "120",
        }
    )
    assert settings.asr_backend == "openai-api"
    assert settings.diarization_engine == "deepgram"
    assert settings.openai_api_model == "gpt-4o-transcribe"
    assert settings.external_api_timeout == 120.0
    validate_settings(settings)
    settings.openai_api_base_url = "ftp://bad"
    with pytest.raises(SettingsError):
        validate_settings(settings)


def test_build_job_config_maps_external_fields(
    audio_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("audio_transcriber.web.config.env_defaults", lambda: {})
    config = build_job_config(
        audio_file,
        output_dir=tmp_path / "out",
        data_dir=tmp_path / "data",
        overrides={
            "ASR_BACKEND": "openai-api",
            "OPENAI_API_KEY": "sk-secret",
            "OPENAI_API_MODEL": "gpt-4o-transcribe",
            "DIARIZATION_ENGINE": "speechmatics",
            "SPEECHMATICS_API_KEY": "sm-secret",
            "EXTERNAL_API_MAX_RETRIES": "3",
        },
    )
    assert config.asr_backend is AsrBackend.OPENAI_API
    assert config.openai_api_key == "sk-secret"
    assert config.openai_api_model == "gpt-4o-transcribe"
    assert config.diarization_engine == "speechmatics"
    assert config.speechmatics_api_key == "sm-secret"
    assert config.external_api_max_retries == 3


def test_secrets_store_provider_keys(tmp_path: Path) -> None:
    store = SecretsStore(tmp_path / "secrets.json")
    store.set_provider_api_key("openai_api_key", "sk-secret-123456")
    assert store.get_provider_api_key("openai_api_key") == "sk-secret-123456"
    assert effective_provider_api_key(store, "OPENAI_API_KEY", {}) == "sk-secret-123456"
    assert (tmp_path / "secrets.json").stat().st_mode & 0o777 == 0o600
    store.set_provider_api_key("openai_api_key", "")
    assert store.get_provider_api_key("openai_api_key") is None
    assert effective_provider_api_key(store, "OPENAI_API_KEY", {"OPENAI_API_KEY": "env"}) == "env"


def test_external_api_key_not_leaked_in_error(
    audio_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = urllib.error.HTTPError(
        "https://api.openai.com/v1/audio/transcriptions",
        401,
        "Unauthorized",
        {},
        None,  # type: ignore[arg-type]
    )
    transport = FakeTransport([error])
    monkeypatch.setattr("audio_transcriber.external_api.urllib.request.urlopen", transport)
    with pytest.raises(TranscriptionError) as excinfo:
        OpenAIApiRecognizer("sk-super-secret", max_retries=0).transcribe(audio_file)
    assert "sk-super-secret" not in str(excinfo.value)
