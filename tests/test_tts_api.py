"""The neural voice endpoints (/tts/voices, /tts) and the capabilities flags.

A fake engine stands in for Kokoro so these run without the ``voice`` extra or
the model files. One optional test uses the real model when it is installed.
"""
from __future__ import annotations

import io
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from voice_intake.api.app import create_app
from voice_intake.config import Settings
from voice_intake.tts import CURATED_VOICES, MAX_TTS_CHARS, TTSVoice, _to_wav, build_tts


class FakeTTS:
    default_voice = "af_heart"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None, float]] = []

    def voices(self) -> tuple[TTSVoice, ...]:
        return CURATED_VOICES[:2]

    def synthesize(self, text: str, voice: str | None = None, speed: float = 1.0) -> bytes:
        if voice not in (None, "af_heart", "af_bella"):
            raise ValueError(f"unknown voice {voice!r}")
        self.calls.append((text, voice, speed))
        return _to_wav([0.0, 0.5, -0.5, 1.0], 24000)


class BrokenTTS(FakeTTS):
    def voices(self) -> tuple[TTSVoice, ...]:
        raise RuntimeError("model file is corrupt")


def _client(tts=None, **settings) -> TestClient:
    app = create_app(
        settings=Settings(
            database_url="sqlite:///:memory:",
            mock_llm=True,
            mock_asr=True,
            mock_rag=True,
            audit_hmac_secret="test-audit-secret",
            stream_auth_secret="test-stream-secret",
            **settings,
        )
    )
    app.state.tts = tts  # the lifespan (which would build the real one) doesn't run here
    return TestClient(app)


def test_voices_lists_the_installed_neural_voices():
    resp = _client(FakeTTS()).get("/tts/voices")
    assert resp.status_code == 200
    assert resp.json() == {
        "engine": "kokoro",
        "default": "af_heart",
        "voices": [
            {"id": "af_heart", "label": CURATED_VOICES[0].label},
            {"id": "af_bella", "label": CURATED_VOICES[1].label},
        ],
    }


@pytest.mark.parametrize("tts", [None, BrokenTTS()], ids=["not-installed", "broken"])
def test_voices_is_empty_without_a_working_engine(tts):
    resp = _client(tts).get("/tts/voices")
    assert resp.status_code == 200
    assert resp.json() == {"engine": None, "default": None, "voices": []}


def test_tts_returns_a_wav_clip_that_is_not_cached():
    tts = FakeTTS()
    resp = _client(tts).post("/tts", json={"text": "What's your date of birth?", "voice": "af_bella"})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"
    assert resp.headers["cache-control"] == "no-store"
    with wave.open(io.BytesIO(resp.content)) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 24000)
        assert wav.getnframes() == 4
    assert tts.calls == [("What's your date of birth?", "af_bella", 1.0)]


def test_tts_unknown_voice_is_422():
    resp = _client(FakeTTS()).post("/tts", json={"text": "Hello.", "voice": "zz_nobody"})
    assert resp.status_code == 422


@pytest.mark.parametrize(
    "body",
    [
        {"text": ""},
        {"text": "x" * (MAX_TTS_CHARS + 1)},
        {"text": "Hello.", "speed": 3},
        {"text": "Hello.", "voice": "v" * 41},
    ],
    ids=["empty", "too-long", "too-fast", "voice-id-too-long"],
)
def test_tts_rejects_bad_requests(body):
    assert _client(FakeTTS()).post("/tts", json=body).status_code == 422


def test_tts_without_the_neural_voice_is_503():
    resp = _client(None).post("/tts", json={"text": "Hello."})
    assert resp.status_code == 503
    assert "make install-voice" in resp.json()["detail"]


def test_to_wav_clips_out_of_range_samples():
    with wave.open(io.BytesIO(_to_wav([2.0, -2.0], 16000))) as wav:
        frames = wav.readframes(2)
    assert frames == (32767).to_bytes(2, "little", signed=True) + (-32767).to_bytes(2, "little", signed=True)


def test_build_tts_is_none_without_model_files(tmp_path):
    assert build_tts(str(tmp_path), "kokoro-v1.0.int8.onnx", "af_heart") is None


@pytest.mark.parametrize(
    "settings, natural_replies",
    [
        ({"demo_router": True, "natural_replies": True}, True),
        ({"demo_router": True, "natural_replies": False}, False),
        # The model only words replies in the scripted demo.
        ({"demo_router": False, "natural_replies": True}, False),
    ],
)
def test_capabilities_report_natural_replies(settings, natural_replies):
    body = _client(None, **settings).get("/capabilities").json()
    assert body["natural_replies"] is natural_replies


def test_capabilities_report_the_neural_voice():
    assert _client(FakeTTS()).get("/capabilities").json()["neural_voice"] is True
    assert _client(None).get("/capabilities").json()["neural_voice"] is False


_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "kokoro"


@pytest.mark.skipif(
    build_tts(str(_MODEL_DIR), "kokoro-v1.0.int8.onnx", "af_heart") is None,
    reason="neural voice not installed (make install-voice)",
)
def test_real_kokoro_speaks_a_short_line():
    tts = build_tts(str(_MODEL_DIR), "kokoro-v1.0.int8.onnx", "af_heart")
    assert tts is not None
    assert {v.id for v in tts.voices()} == {v.id for v in CURATED_VOICES}
    with wave.open(io.BytesIO(tts.synthesize("Thanks, Jordan."))) as wav:
        seconds = wav.getnframes() / wav.getframerate()
    assert 0.4 < seconds < 3.0
    with pytest.raises(ValueError):
        tts.synthesize("Hello.", voice="zz_nobody")


@pytest.mark.parametrize(
    "configured, default",
    [("af_sky", "af_sky"), ("af_bella", "af_bella"), ("not_a_voice", "af_heart")],
)
def test_the_default_voice_can_always_be_spoken(monkeypatch, tmp_path, configured, default):
    """TTS_VOICE may name an installed voice outside the short list. Listing it
    as the default and then refusing to speak it would silence the voice."""
    import sys
    import types

    from voice_intake.tts import KokoroTTS

    class FakeKokoro:
        def __init__(self, model, voices) -> None: ...

        def get_voices(self):
            return ["af_heart", "af_bella", "af_sky"]

        def create(self, text, voice, speed, lang):
            return [0.0, 0.1], 24000

    monkeypatch.setitem(sys.modules, "kokoro_onnx", types.SimpleNamespace(Kokoro=FakeKokoro))
    tts = KokoroTTS(tmp_path / "m", tmp_path / "v", configured)
    assert default in {v.id for v in tts.voices()}
    assert tts.default_voice == default
    assert tts.synthesize("Hello.")[:4] == b"RIFF"
