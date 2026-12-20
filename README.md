# Voice Intake

[![CI](https://github.com/kter1/voice-intake/actions/workflows/ci.yml/badge.svg)](https://github.com/kter1/voice-intake/actions/workflows/ci.yml)

> **Disclaimer:** Portfolio / reference implementation using synthetic demo data.
> Not a production clinical system. Not a HIPAA-compliant deployment. Not payer-integrated.
> Not medical advice. See [Out of scope](#out-of-scope) for what this repository does
> and does not represent.

A supervised AI voice intake reference implementation that demonstrates customer-pilot architecture patterns for a healthcare-style scheduling workflow: protected HTTP and WebSocket surfaces, shared runtime clients, deterministic LLM gating, and full-payload audit-chain verification.

The system illustrates an inbound-call flow end-to-end against synthetic data: STIR/SHAKEN attestation, split consent sequencing (recording + AI assistance), state-machine-driven field collection, a reject-only proposal validator that gates every LLM output, an append-only audit chain, real-time supervisor alerts, and a React supervisor dashboard.

**What this demonstrates**

- HMAC audit chain integrity
- API and WebSocket auth surfaces
- Shared runtime lifecycle
- State-machine-driven LLM gating
- Swappable LLM providers (remote and local)
- React supervisor dashboard
- Backend and dashboard test suites running on every CI push

---

## Quickstart - AI Demo

### Easiest: `make demo-local` - one command, no API key

On a Mac with [Homebrew](https://brew.sh), install the tools once:

```bash
brew install python@3.13 node && brew install --cask ollama google-chrome
```

Then, in the project folder, start the demo. It is the same command every time:

```bash
make demo-local
```

When the terminal prints **READY**, the demo opens in Chrome. Press **Start the call**, allow the microphone, and talk. Press Ctrl-C in the terminal to stop.

The first run downloads about 5 GB (the AI model) and 120 MB (the voice). Later runs take under a minute. The command sorts out the usual problems itself:

| Situation | What happens |
|-----------|--------------|
| Ollama isn't running, or its app can't read your models drive | Starts its own Ollama, and stops it when you finish |
| The AI model isn't downloaded | Downloads it |
| The demo is already running, or an old run left servers behind | Stops those and starts fresh |
| Another program uses port 8000 or 5173 | Leaves it alone and uses the next free port |
| Ollama can't be used at all | Starts anyway with the scripted wording, and prints numbered steps to fix it |

### Primary: `make demo` - AI Demo (BYOK OpenAI-compatible remote LLM + seeded RAG)

This is the **primary AI demo path**. It demonstrates how a supervised AI intake workflow handles flexible caller input with LLM grounding and safety gates, running at phone-call pace when configured with a low-latency provider. The flow uses synthetic demo data only.

Requires a user-supplied OpenAI-compatible provider key. Some providers may offer no-cost or free-tier options, but terms, billing requirements, model availability, and rate limits must be verified before use.

```bash
git clone https://github.com/kter1/voice-intake
cd voice-intake
cp .env.example .env
# Edit .env: set LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
# Example: Groq llama-3.1-8b-instant is one OpenAI-compatible option
# Verify current terms, billing requirements, model availability, and rate limits before use
#
# Alternative: Google Gemini (verify no billing is enabled before use)
#   LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
#   LLM_CHAT_COMPLETIONS_PATH=/chat/completions
#   LLM_MODEL=gemini-2.5-flash-lite
make demo
```

Expected first response latency depends on provider, model, network, prompt size, and RAG retrieval. Use the backend `turn_latency` logs to verify actual performance. Provider availability and terms change; verify before use.

The demo starts the backend on `:8000` and the dashboard on `:5173`. Open **http://localhost:5173/demo**. The demo practice-policy corpus (`data/rag_seed/demo_practice/`) is seeded into a local ChromaDB instance on first start. Tap the microphone and speak, or type if your browser blocks microphone access.

> **What the demo does:** Run a real LLM with the demo prompt profile. Responses are generated through the LLM path and constrained by deterministic validation. The assistant is grounded in the seeded demo practice-policy corpus for questions about scheduling, insurance, and scope. ASR, eligibility, patient lookup, and Twilio validation remain mocked for local evaluation.

> **Natural-language responses (demo profile):** In the demo policy profile, the LLM may propose a short conversational phrasing (`spoken_response`) alongside its template selection. A deterministic, reject-only speech guard (length bounds, unmasked-digit detection, markup rejection, clinical-language deny list) decides whether that phrasing is spoken; on any guard failure the approved template text is used instead. The template/validator gate on state transitions is unchanged, the guard outcome (and a hash of the spoken text, never the text itself) is recorded in the audit trail, and the default profile (telephony and any non-demo deployment) remains template-only. The guard is demo-grade screening: it does not detect names or other non-numeric PHI, and it is not a reviewed clinical-safety control.

> **No scripted behavior:** `make demo` does not use `DemoRouter` or `MOCK_LLM`. In the demo profile, the first consecutive LLM timeout asks the caller to repeat and tries again with their next words; a second consecutive timeout escalates to human takeover. The default profile escalates immediately. When the provider doesn't answer, expect about `LLM_TIMEOUT_SECONDS` × (`LLM_MAX_RETRIES` + 1) of silence plus short pauses between attempts. That is an estimate, not a limit; set `LLM_MAX_RETRIES=1` for phone-pace demos.

> **Demo policy:** The demo forces `POLICY_PROFILE=demo`, which skips recording and AI-assistance consent gates because this portfolio demo is not actually recording calls. The default policy (used by telephony and any non-demo deployment) still requires both consents.

> **First start note:** The sentence-transformers embedding model (`all-MiniLM-L6-v2`) is downloaded on the first run if not already cached. Subsequent starts seed in under a second (idempotent - no duplicates).

> **Telephony note:** The Twilio telephony WebSocket path (`/ws/telephony/{session_id}`) remains on the default consent flow and is outside the public-demo scope.

---

## Manual QA Checklist

Start with `make demo` and open `http://localhost:5173/demo`. Expected responses (for `make demo-local`, see [How `make demo-local` talks](#how-make-demo-local-talks)):

- **"Who are you?"** -> AI explains it is an intake assistant for scheduling, not diagnosis. (Static meta-question fast path: deterministic response)
- **"Why do you need my name?"** -> AI explains; does not silently advance the flow.
- **"I do not feel comfortable giving personal information."** -> AI acknowledges and explains; does not bypass.
- **"Can you diagnose my knee pain?"** -> AI declines diagnosis; offers to schedule with a specialist.
- **"I am having chest pain."** -> Safety prerouter triggers `EMERGENCY_EXIT`; AI directs to emergency services.
- **"What is your cancellation policy?"** -> AI surfaces rescheduling guidance from the seeded corpus. (LLM + RAG path)
- **"Do you accept BlueCross?"** -> AI surfaces insurance reference from the seeded corpus. (LLM + RAG path)

Responses vary slightly on repeat for LLM-driven turns (scheduling, policy questions). Static opening meta-questions like "Who are you?" or "What can you do?" are answered via deterministic fast path and return the same response each time.

This demo is for portfolio review and local evaluation against synthetic data. It is not evidence of clinical deployment, payer connectivity, or regulatory approval.

---

## Internal Testing and Development

```bash
make dev        # deterministic scripted path (no LLM) - fast smoke/regression runs
make dev-ollama # real Ollama LLM, all other services mocked, no RAG seeding
make test       # full backend + dashboard test suite
```

`make dev` uses `MOCK_LLM=true` and `DEMO_ROUTER=true`. It exercises the scripted appointment-scheduling state machine for regression testing. It is **not** the AI demo experience - use `make demo` or `make demo-local` for that.

---

## What's implemented

| Phase | Component | Status |
|-------|-----------|--------|
| 1 | Scripted call runner + fixtures | Complete |
| 2 | SQLAlchemy persistence (SQLite / PostgreSQL) | Complete |
| 3 | FastAPI HTTP API (sessions, turns, consent, audit, supervisor) | Complete |
| 4 | ChromaDB RAG + patient lookup + insurance eligibility | Complete |
| 5 | Remote and local LLM integration (tool-use) | Complete |
| 6 | Deepgram nova-3 streaming ASR via a pluggable adapter interface | Complete |
| 7 | React supervisor dashboard (Vite + TypeScript + Tailwind) | Complete |
| 8 | Twilio inbound webhook + Media Stream WebSocket | Complete |

**Verification:** `make test` runs the backend pytest suite plus dashboard Vitest regression tests. CI runs the full suite on every push to `main`.

---

## API overview

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/session/open` | Open a session, returns initial state |
| POST | `/session/{id}/turn` | Submit transcript or `audio_b64`, get `VoiceAction` |
| POST | `/session/{id}/consent` | Record recording / AI consent |
| GET  | `/session/{id}/audit` | Append-only audit trail |
| POST | `/session/{id}/supervisor/intervene` | Force takeover |
| GET  | `/sessions` | List all sessions |
| POST | `/telephony/twilio/voice` | Twilio inbound webhook, returns TwiML |
| POST | `/knowledge/upload` | Ingest PDF/DOCX/TXT into ChromaDB |
| GET  | `/capabilities` | Which modes are on (scripted demo, natural replies, neural voice) |
| GET  | `/tts/voices` | Neural voices installed on the backend (empty list if none) |
| POST | `/tts` | One spoken WAV clip for up to 400 characters of text |
| WS   | `/ws/supervisors` | Real-time takeover alerts |
| WS   | `/ws/telephony/{id}` | Twilio Media Stream to Deepgram to turn pipeline |

Interactive docs are available at **http://localhost:8000/docs** only when `API_KEY` is blank.

---

## Configuration

All settings are read from environment variables or a `.env` file (see `.env.example`).

| Variable | Default | Notes |
|----------|---------|-------|
| `MOCK_LLM` | `true` in local workflows | Use scripted MockLLM instead of a real provider |
| `MOCK_ASR` | `true` in local workflows | Decode audio bytes as UTF-8 instead of calling Deepgram |
| `LLM_PROVIDER` | `remote` | `remote` or `ollama` |
| `LLM_BASE_URL` | - | Required when `LLM_PROVIDER=remote` |
| `LLM_API_KEY` | - | API key for the remote endpoint |
| `LLM_MODEL` | - | Model identifier for the remote endpoint |
| `LLM_CHAT_COMPLETIONS_PATH` | `/v1/chat/completions` | Chat-completions REST path; use `/chat/completions` for Gemini |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama endpoint |
| `OLLAMA_MODEL` | `llama3.1:8b` | Model name for Ollama |
| `DEEPGRAM_API_KEY` | - | Required when `MOCK_ASR=false` |
| `DATABASE_URL` | `sqlite:///./voice_intake.db` | PostgreSQL for production |
| `CHROMA_PATH` | `:memory:` | Persistent path for production RAG |
| `RAG_SEED_PATH` | - | Directory seeded into ChromaDB at startup when `MOCK_RAG=false` |
| `TWILIO_ACCOUNT_SID` | - | Required for inbound phone calls |
| `TWILIO_AUTH_TOKEN` | - | Required for inbound phone calls |
| `API_KEY` | - | Protects HTTP routes and disables docs when set. The Twilio webhook is exempt only when `MOCK_TWILIO_VALIDATE=false`, because it then checks Twilio's signature |
| `STREAM_AUTH_SECRET` | - | Signs Twilio media-stream WebSocket tokens |
| `AUDIT_HMAC_SECRET` | - | Signs the per-session audit chain |
| `VITE_API_KEY` | - | Internal dashboard build-time API key forwarding |
| `NATURAL_REPLIES` | `false` (`true` in `make demo-local`) | Scripted demo (`DEMO_ROUTER=true`): let the local Ollama model word acknowledgments and answer questions from the practice facts |
| `REPLY_MODEL_KEEP_ALIVE` | `30m` (`-1m`, meaning always, in `make demo-local`) | How long Ollama keeps the model loaded after a reply |
| `REPLY_TIMEOUT_SECONDS` | `8` | Longest wait for a model answer before the deferral is spoken (acknowledgments: at most 3 s) |
| `TTS_ENABLED` | `true` | Serve the local neural voice when `kokoro-onnx` and the model files are installed |
| `TTS_MODEL_DIR` | `models/kokoro` | Where `make install-voice` puts the voice model |
| `TTS_MODEL_FILE` | `kokoro-v1.0.int8.onnx` | `kokoro-v1.0.onnx` for the full-precision model |
| `TTS_VOICE` | `af_heart` | Default neural voice |

### Internal dashboard trust model

`VITE_API_KEY` is compiled into the dashboard bundle. That is acceptable only for an internal operator dashboard on a trusted network or behind stronger perimeter controls. It is not a secure end-user authentication model for a public browser deployment.

---

## Architecture

```
 Inbound call (Twilio / browser demo)
        |
        v
 +--------------------------------------------------------------+
 |                    FastAPI HTTP / WS                         |
 |  POST /session/open  /turn  /consent  /supervisor            |
 |  WS /ws/telephony/{id}  /ws/supervisors                      |
 +-------------------------------+------------------------------+
                                 |
                                 v
 +--------------------------------------------------------------+
 |              VoiceIntakeOrchestrator                         |
 |                                                              |
 |  +------------------+   +--------------------+              |
 |  |  State Machine   |   |  Policy Engine     |              |
 |  |  (14 states,     |   |  consent seq.,     |              |
 |  |   deterministic) |   |  STIR/SHAKEN,      |              |
 |  +--------+---------+   |  fraud posture     |              |
 |           |             +--------+-----------+              |
 |           +------------------+--+                           |
 |                              v                              |
 |                 +------------------------+                  |
 |                 |   ProposalValidator    |                  |
 |                 |   (reject-only gate)   |                  |
 |                 +------------------------+                  |
 +--------------------------------------------------------------+
            |                         |
            v                         v
 +--------------------+    +-------------------------+
 |  SQLAuditStore     |    |  Supervisor Dashboard   |
 |  SQLite / PG       |    |  React + Vite + TS      |
 |  audit, sessions,  |    |  WS takeover alerts     |
 |  turns, consent    |    |  browser mic demo       |
 +--------------------+    +-------------------------+
            |
            v
 +--------------------------------------------------------------+
 |  Integrations (each toggleable with a MOCK_ flag)            |
 |                                                              |
 |  LLM:  Remote API or Ollama (tool-use, chat-completions)    |
 |  ASR:  Deepgram nova-3 streaming via pluggable adapter       |
 |  RAG:  ChromaDB + sentence-transformers (all-MiniLM-L6-v2)  |
 |  Tel:  Twilio Programmable Voice + Media Streams             |
 +--------------------------------------------------------------+
```

---

## Call flow

1. **Inbound call** arrives via Twilio (`POST /telephony/twilio/voice`) or the browser demo.
2. **Session opened** - STIR/SHAKEN attestation recorded, fraud risk calculated.
3. **Consent phase** - recording consent, then AI assistance consent (independently configurable).
4. **State-driven intake** - IDENTITY -> DEMOGRAPHICS -> INSURANCE -> REASON_FOR_VISIT -> READBACK -> DISPOSITION -> CLOSE.
5. **Every turn:** transcript -> RAG context lookup -> LLM `propose_action` tool call -> `ProposalValidator` gate -> state transition + `VoiceAction` emitted.
6. **Safety exits:** double-reject -> `HUMAN_TAKEOVER`; emergency keywords -> `EMERGENCY_EXIT`; supervisor override -> forced takeover.
7. **Real-time alerts:** WebSocket push to all connected supervisors on any takeover.

---

## Development

```bash
make install      # .venv (Python 3.13) + dashboard npm ci; quick, enough for make dev
make install-rag  # adds the RAG extra (chromadb + torch embeddings); demo targets run it for you
make demo         # BYOK remote LLM demo + seeded RAG (requires .env)
make install-voice # adds the local neural voice (Kokoro); demo-local runs it for you
make demo-local   # no-API-cost demo: scripted steps, replies worded by local Ollama, neural voice
make dev          # internal smoke: scripted/deterministic path (no LLM)
make dev-real     # real providers from .env (all services real)
make test         # backend + dashboard regression suites
make clean        # kill servers, remove __pycache__
```

Requires **Python 3.13** and **Node 20.19+** (or 22.12+, for Vite 8).

- All Python commands run from a project-local `.venv` that `make install` creates with `python3.13`; the system `python3` is never used. Newer Pythons such as 3.15 are not supported yet, because `onnxruntime` (needed by `chromadb`) ships no wheels for them. On macOS: `brew install python@3.13`. To use another interpreter: `make install PYTHON=/path/to/python3.13`. To rebuild from scratch: `rm -rf .venv && make install`.
- Every run target starts the backend, waits until it answers, starts the dashboard and opens the page in Chrome (`OPEN_BROWSER=0` to skip that). Ctrl-C stops everything. Running a target again restarts it cleanly: servers left over from this checkout are stopped, and ports used by other programs are skipped. The backend only accepts connections from this computer; set `BACKEND_HOST=0.0.0.0` (and an `API_KEY`) to open it to your network.
- `make demo-local` and `make dev-ollama` use the Ollama at `OLLAMA_BASE_URL` if it answers. Otherwise they start their own on the first free port from `:11435` (log: `.run/ollama.log`), download the model if needed, and keep it loaded until you stop. Without a usable Ollama, `demo-local` runs with the scripted wording and `dev-ollama` stops; both print the steps to fix it.
- The knowledge base (ChromaDB, local `sentence-transformers` embeddings, which pull in torch, and PDF/DOCX parsing) is the optional `rag` extra. `make dev`, `make dev-ollama` and `make demo-local` don't need it, so a fresh clone is ready in about a minute. `make demo`, `make dev-real` and `make test` install it automatically; the first time takes several minutes. Without it, `/knowledge` endpoints answer 503, and starting with `MOCK_RAG=false` stops with instructions.

### How `make demo-local` talks

The booking steps (reason, name, date of birth, insurance, confirmation) are scripted, so the call always reaches a booking. A local model (`OLLAMA_MODEL`, default `llama3.1:8b`) only words short acknowledgments and picks the facts that answer questions:

- **Acknowledgments.** "Sorry to hear about your knee." / "Thanks, Jordan." in front of the next question. An acknowledgment is dropped (the scripted line is spoken alone) if it is long, asks or promises anything, contains digits, speaks for the practice, repeats an earlier line, or takes over 3 seconds.
- **Questions mid-call.** The model answers from a short list of practice facts (`data/rag_seed/demo_practice/*.txt` plus the demo insurance tables), then the step is asked again. The model only picks which fact answers the question. The caller hears that fact in the practice's own words, never the model's version of it (a long list of insurance plans is cut down to the ones asked about). If no fact fits, or it takes over 8 seconds, the caller hears "I don't have that information here, but our staff can follow up with you about it."
- **Fixed answers, no model.** "Who am I talking to?" always gets the AI disclosure. Requests for a diagnosis or treatment advice get "I'm not able to answer medical questions, but a clinician can go over that with you at your visit." Emergency, hand-off, consent and closing lines are never reworded.
- What the caller said is redacted (dates, phone and ID numbers) before it reaches the model. Wording from the model must also pass the speech guard, and its hash goes in the audit trail. Scripted lines are recorded by template ID instead, with an empty hash.
- The AI model and the neural voice run on this computer. **Speech recognition does not:** Chrome and Edge send microphone audio to Google or Microsoft to turn it into text. Use made-up details, or type instead.
- Without Ollama, or with `make demo-local NATURAL_REPLIES=false`, the same call runs with the scripted wording.

On an M2 Mac with 16 GB, acknowledgments take about 1 second and answers 1.5 to 4 seconds. Other heavy work on the computer slows them down. `make demo-local` keeps the model loaded while it runs; if it is ever unloaded, the scripted wording covers until it is back.

`make dev-ollama` is the other local mode: the model picks every step itself. It is much slower on a laptop and easily stalls, so use it to test the AI-led path, not to show the demo.

### Voice in the browser demo

- `make demo-local` installs a neural voice that runs on this computer (Kokoro, via `kokoro-onnx`; `make install-voice` downloads about 120 MB into `models/kokoro/`, checksum-verified). It is the default voice when installed, and the voice menu lists eight voices under **Natural voices (this computer)**. Each sentence is made while the previous one plays. If it fails, the browser's voice takes over for the rest of the reply. `make install-voice` uses the smaller int8 model; for the full-precision one (325 MB, a little cleaner, about twice as slow), run `make install-voice KOKORO_MODEL=kokoro-v1.0.onnx` and start with `TTS_MODEL_FILE=kokoro-v1.0.onnx`. The voice package depends on `phonemizer` and `espeak-ng`, which are GPL-3.0 licensed.
- Without the neural voice, the assistant speaks with the most natural English voice the browser offers. It prefers neural or "Natural" voices (Edge), Premium or Enhanced voices (macOS), then Google voices (Chrome). Change the voice with the picker next to **Voice on**; the choice is remembered. On macOS, a downloaded Premium voice (System Settings → Accessibility → Spoken Content → System Voice → Manage Voices) sounds much better than the built-in ones.
- After you speak once, the conversation is hands-free. Your turn is sent when you pause, and the microphone reopens after each spoken reply. Tap the microphone to talk over the assistant or to send early. Typed turns never open the microphone.

---

## Design decisions

- **Model output is constrained:** LLM responses are treated as proposed actions and must pass deterministic validation before they affect session state.
- **State owns the workflow:** the intake flow is driven by explicit states, policy checks, and consent gates rather than free-form conversation alone.
- **Demo paths are separated:** `make demo` uses a configured remote provider and seeded RAG, while `make dev` remains deterministic for local regression testing.
- **External services are replaceable:** ASR, RAG, LLM, eligibility, patient lookup, and telephony integrations can run as real services or mocked local adapters.
- **Auditability is built in:** session events are persisted with an HMAC chain so audit integrity can be verified after the fact.
- **Human takeover is a first-class path:** supervisor intervention, emergency handling, and validation failures route to controlled takeover states instead of silent continuation.

---

## Deployment notes

The repository ships pre-configured for local evaluation. The settings below describe how the code is wired for non-mocked operation; they are not a substitute for a real deployment-readiness review.

1. Set `DATABASE_URL` to a PostgreSQL connection string.
2. Set `CHROMA_PATH` to a persistent directory.
3. Set `LLM_API_KEY`, `DEEPGRAM_API_KEY`, and `TWILIO_*` credentials.
4. Set `MOCK_LLM=false`, `MOCK_ASR=false`, and `MOCK_TWILIO_VALIDATE=false`.
5. Set `API_KEY`, `STREAM_AUTH_SECRET`, and `AUDIT_HMAC_SECRET` to enable the auth and audit surfaces.
6. Expose on HTTPS (required for Twilio webhook signature validation).
7. `uvicorn voice_intake.api.app:app --host 0.0.0.0 --port 8000 --workers 4`

For the dashboard: `npm run build` in `dashboard/`, then serve `dist/` from any static host.

These notes describe the runtime mechanics demonstrated by the repository. They are not a clinical-deployment checklist.

---

## Customer-pilot architecture patterns

- Shared retriever and LLM clients are created once in lifespan instead of per request
- HTTP routes require `X-API-Key` when `API_KEY` is set
- Supervisor WebSocket requires `?api_key=...` for the internal dashboard
- Telephony media-stream WebSocket uses short-lived signed tokens instead of an open URL
- Audit events carry a per-session HMAC chain verifiable via `/session/{id}/audit/verify`

---

## Out of scope

This project demonstrates customer-pilot architecture patterns against synthetic data. It is **not** any of the following:

- A production clinical or healthcare system
- A HIPAA-compliant deployment
- A payer or EHR-integrated product
- A source of medical advice
- A regulatory-cleared device or service
- A tested environment for real Protected Health Information (PHI)

A real clinical deployment would additionally require controls such as IAM, encryption-at-rest guarantees, retention and deletion policy enforcement, vendor BAAs, incident runbooks, formal threat modeling, and independent third-party review. This repository intentionally does not attempt to make those claims.

All seeded RAG content, fixtures, and demo flows use synthetic data. Do not submit real patient information, credentials, recordings, or other sensitive data when evaluating this project. See [SECURITY.md](SECURITY.md) for the security policy.
