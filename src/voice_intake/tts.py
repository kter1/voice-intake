"""Local neural text-to-speech for the browser demo (Kokoro, via kokoro-onnx).

Optional: needs the ``voice`` extra and the model files (``make install-voice``).
When either is missing the demo keeps using the browser's own voices.

Runs fully on this machine, so the assistant's lines (which can include the
caller's first name) never leave it. Text is never logged.
"""

from __future__ import annotations

import io
import logging
import threading
import wave
from dataclasses import dataclass
from pathlib import Path

_log = logging.getLogger(__name__)

MAX_TTS_CHARS = 400


@dataclass(frozen=True)
class TTSVoice:
    id: str
    label: str


# Kokoro's best-rated English voices; the full pack has 54, most of them weaker.
CURATED_VOICES: tuple[TTSVoice, ...] = (
    TTSVoice("af_heart", "Heart (US English, female)"),
    TTSVoice("af_bella", "Bella (US English, female)"),
    TTSVoice("af_nicole", "Nicole (US English, female, soft)"),
    TTSVoice("am_michael", "Michael (US English, male)"),
    TTSVoice("am_fenrir", "Fenrir (US English, male)"),
    TTSVoice("am_puck", "Puck (US English, male)"),
    TTSVoice("bf_emma", "Emma (UK English, female)"),
    TTSVoice("bm_george", "George (UK English, male)"),
)


class TTSUnavailable(RuntimeError):
    """The neural voice can't be used (extra not installed or files missing)."""


class KokoroTTS:
    """Thread-safe, lazily loaded Kokoro synthesizer that returns WAV bytes."""

    def __init__(self, model_path: Path, voices_path: Path, default_voice: str) -> None:
        self.model_path = model_path
        self.voices_path = voices_path
        self._lock = threading.Lock()
        self._engine = None
        self._voices: tuple[TTSVoice, ...] = ()
        self.default_voice = default_voice

    def _load(self):
        if self._engine is None:
            try:
                from kokoro_onnx import Kokoro
            except ImportError as exc:  # pragma: no cover - depends on the extra
                raise TTSUnavailable("kokoro-onnx is not installed") from exc
            engine = Kokoro(str(self.model_path), str(self.voices_path))
            available = set(engine.get_voices())
            self._voices = tuple(v for v in CURATED_VOICES if v.id in available)
            if self.default_voice not in {v.id for v in self._voices}:
                if self.default_voice in available:
                    # TTS_VOICE names an installed voice outside the short list.
                    chosen = TTSVoice(self.default_voice, self.default_voice)
                    self._voices = (chosen, *self._voices)
                elif self._voices:
                    self.default_voice = self._voices[0].id
            self._engine = engine
        return self._engine

    def load(self) -> None:
        with self._lock:
            self._load()

    def voices(self) -> tuple[TTSVoice, ...]:
        self.load()
        return self._voices

    def synthesize(self, text: str, voice: str | None = None, speed: float = 1.0) -> bytes:
        text = " ".join(text.split())[:MAX_TTS_CHARS]
        if not text:
            raise ValueError("empty text")
        with self._lock:
            engine = self._load()
            voice_id = voice or self.default_voice
            if voice_id not in {v.id for v in self._voices}:
                raise ValueError(f"unknown voice {voice_id!r}")
            lang = "en-gb" if voice_id.startswith("b") else "en-us"
            samples, sample_rate = engine.create(text, voice=voice_id, speed=speed, lang=lang)
        return _to_wav(samples, sample_rate)


def _to_wav(samples, sample_rate: int) -> bytes:
    import numpy as np

    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return buffer.getvalue()


def build_tts(model_dir: str, model_file: str, default_voice: str) -> KokoroTTS | None:
    """A KokoroTTS when the package and model files are present, else None."""
    root = Path(model_dir)
    model_path, voices_path = root / model_file, root / "voices-v1.0.bin"
    if not model_path.is_file() or not voices_path.is_file():
        _log.info("neural voice off: no model files in %s (run `make install-voice`)", root)
        return None
    try:
        import kokoro_onnx  # noqa: F401
    except ImportError:
        _log.info("neural voice off: kokoro-onnx not installed (run `make install-voice`)")
        return None
    return KokoroTTS(model_path, voices_path, default_voice)
