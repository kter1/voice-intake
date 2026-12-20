from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False, extra="ignore")

    database_url: str = "sqlite:///./voice_intake.db"
    llm_provider: Literal["remote", "ollama"] = "remote"
    llm_prompt_profile: Literal["default", "demo", "recruiter_demo"] = "default"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    deepgram_api_key: str = ""
    mock_llm: bool = False
    mock_asr: bool = False
    # When true, skip RAG retriever construction entirely so the embedding model
    # never loads. Used by `make dev` and `make test` for the zero-network promise.
    mock_rag: bool = False
    # When true, routes browser /turn calls through DemoRouter instead of MockLLM
    # or a remote/Ollama LLM.  Set DEMO_ROUTER=true to enable the scheduling demo
    # flow.  Has no effect on the telephony WebSocket path.
    demo_router: bool = False
    # Selects the call-flow policy profile.  "demo" skips recording / AI-assistance
    # consent gates and enters at OPENING (used by the public scheduling demo,
    # which is not actually recording calls).  Independent of demo_router.
    policy_profile: Literal["default", "demo"] = "default"
    # With DEMO_ROUTER: let the local Ollama model word the script's replies
    # (a short acknowledgment, answers to off-script questions from the
    # practice facts). The router still decides every step; any model line
    # that is slow or fails its checks is dropped for the script wording.
    natural_replies: bool = False
    reply_timeout_seconds: float = 8.0
    # How long Ollama keeps the reply model loaded after a reply. A negative
    # duration such as "-1m" means "until told otherwise" (make demo-local).
    reply_model_keep_alive: str = "30m"
    # Neural voice for the browser demo (Kokoro, `make install-voice`). Used
    # automatically when its files are present; TTS_ENABLED=false turns it off.
    tts_enabled: bool = True
    tts_model_dir: str = "models/kokoro"
    # The int8 model is about twice as fast on a laptop CPU as the full
    # kokoro-v1.0.onnx, which `make install-voice KOKORO_MODEL=...` can fetch.
    tts_model_file: str = "kokoro-v1.0.int8.onnx"
    tts_voice: str = "af_heart"
    llm_chat_completions_path: str = "/v1/chat/completions"
    llm_timeout_seconds: float = 8.0
    # 0 means one attempt. Negative values would mean no attempt at all.
    llm_max_retries: int = Field(default=3, ge=0)
    api_key: str = ""
    stream_auth_secret: str = ""
    audit_hmac_secret: str = ""
    debug: bool = False
    log_level: str = "INFO"
    # Knowledge & RAG (Phase 4)
    chroma_path: str = ":memory:"
    mock_eligibility: bool = False
    mock_patient_lookup: bool = False
    patient_lookup_csv: str = ""
    # CORS (comma-separated origins added to the defaults localhost:5173 + 4173)
    cors_origins: list[str] = []
    # Where scripts/run-stack.sh is serving the dashboard, added to the origins
    # above. Set by the launcher when port 5173 is taken.
    dashboard_origin: str = ""
    # Telephony - Twilio (Phase 8)
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_phone_number: str = ""
    human_agent_queue: str = "human-agent-queue"
    # Set to True to skip Twilio signature validation (tests / local dev)
    mock_twilio_validate: bool = False
    # When non-empty and mock_rag=false, seed this directory into ChromaDB at startup.
    rag_seed_path: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
