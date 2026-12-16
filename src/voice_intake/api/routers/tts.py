"""Neural voice for the browser demo.

GET /tts/voices lists the voices (empty when the neural voice isn't
installed, so the dashboard keeps the browser's own voices). POST /tts returns
one WAV clip; the dashboard asks for one sentence at a time and plays each
while the next is made.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from voice_intake.tts import MAX_TTS_CHARS, KokoroTTS

router = APIRouter(tags=["tts"])


class TTSVoiceSchema(BaseModel):
    id: str
    label: str


class TTSVoicesResponse(BaseModel):
    engine: str | None
    default: str | None
    voices: list[TTSVoiceSchema]


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TTS_CHARS)
    voice: str | None = Field(default=None, max_length=40)
    speed: float = Field(default=1.0, ge=0.7, le=1.4)


def _engine(request: Request) -> KokoroTTS | None:
    return getattr(request.app.state, "tts", None)


@router.get("/tts/voices", response_model=TTSVoicesResponse)
def list_voices(request: Request) -> TTSVoicesResponse:
    engine = _engine(request)
    if engine is None:
        return TTSVoicesResponse(engine=None, default=None, voices=[])
    try:
        voices = engine.voices()
    except Exception:  # noqa: BLE001 - a broken install just means "no neural voice"
        return TTSVoicesResponse(engine=None, default=None, voices=[])
    return TTSVoicesResponse(
        engine="kokoro",
        default=engine.default_voice,
        voices=[TTSVoiceSchema(id=v.id, label=v.label) for v in voices],
    )


# Sync on purpose: synthesis is CPU-bound and runs in FastAPI's threadpool.
@router.post("/tts", response_class=Response)
def synthesize(body: TTSRequest, request: Request) -> Response:
    engine = _engine(request)
    if engine is None:
        raise HTTPException(status_code=503, detail="Neural voice not installed: run `make install-voice`.")
    try:
        audio = engine.synthesize(body.text, voice=body.voice, speed=body.speed)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Response(content=audio, media_type="audio/wav", headers={"Cache-Control": "no-store"})
