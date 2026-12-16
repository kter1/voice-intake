# voice-intake - developer workflow
# Usage:
#   make demo          BYOK OpenAI-compatible remote LLM demo + seeded RAG (requires .env)
#   make demo-local    no API cost; scripted steps, replies worded by local Ollama,
#                      natural voice on this computer
#   make dev           internal smoke mode (scripted/deterministic) - regression testing only
#   make dev-real      real APIs from .env  (set LLM_BASE_URL, LLM_API_KEY, LLM_MODEL)
#   make dev-ollama    local Ollama LLM + mock services
#   make test          backend + dashboard tests
#   make install       install Python + Node dependencies (scripted demo, no RAG)
#   make install-rag   also install the RAG extra (chromadb, torch embeddings)
#   make install-voice also install the local neural voice (Kokoro, ~120 MB download)
#   make clean         kill background servers, remove caches
#
# Every run target starts the backend (:8000), waits until it answers, starts
# the dashboard (:5173) and opens the page in Chrome. Ctrl-C stops everything.
# scripts/run-stack.sh handles leftover servers, busy ports and (for
# demo-local and dev-ollama) starting Ollama and downloading the model.

.PHONY: install install-rag install-voice demo demo-local dev dev-real dev-ollama test clean

# Python environment
# All Python commands run from a project-local virtualenv built with Python
# 3.13, the version CI tests. The system python3 is never used: Homebrew moves
# it to new releases (3.15 at the time of writing) before onnxruntime (needed
# by chromadb) ships wheels for them, which makes the install fail.
# Use another 3.13 interpreter with:  make install PYTHON=/path/to/python3.13
# Rebuild the environment from scratch with:  rm -rf .venv && make install
PYTHON ?= python3.13
VENV := .venv
PY := $(VENV)/bin/python
PY_DEPS_STAMP := $(VENV)/.deps-installed
RAG_DEPS_STAMP := $(VENV)/.rag-deps-installed
VOICE_DEPS_STAMP := $(VENV)/.voice-deps-installed

# Neural voice (Kokoro). Files come from the kokoro-onnx release and are
# checked against these SHA-256 sums. KOKORO_MODEL=kokoro-v1.0.onnx (325 MB)
# sounds slightly better but is about half as fast; set TTS_MODEL_FILE to match.
KOKORO_DIR := models/kokoro
KOKORO_MODEL ?= kokoro-v1.0.int8.onnx
KOKORO_URL := https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0
SHA256_kokoro-v1.0.int8.onnx := 6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb
SHA256_kokoro-v1.0.onnx := 7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5
SHA256_voices-v1.0.bin := bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d
NODE_DEPS_STAMP := dashboard/node_modules/.deps-installed

# Which Python an interpreter is. Inside .venv it names the one .venv was built
# from. Compared only when PYTHON=... is given, so a plain `make` never rebuilds
# an environment that was made with a chosen interpreter.
PY_ID := -c 'import os, sys; print("%d.%d.%d" % sys.version_info[:3], os.path.realpath(sys.base_prefix))'
ifneq ($(origin PYTHON),file)
ifneq ($(shell $(PYTHON) $(PY_ID) 2>/dev/null),$(shell $(PY) $(PY_ID) 2>/dev/null))
PYTHON_CHANGED := FORCE
endif
endif

RUN_STACK := PY=$(PY) bash scripts/run-stack.sh

# In demo-local a local model words the replies. Turn it off with
#   make demo-local NATURAL_REPLIES=false
# OLLAMA_BASE_URL and OLLAMA_MODEL are not set here: run-stack.sh and the
# backend read them from the environment, then .env, then the app's defaults.
NATURAL_REPLIES ?= true

ifdef API_KEY
  BACKEND_AUTH_ENV := API_KEY=$(API_KEY)
  DASHBOARD_AUTH_ENV := VITE_API_KEY=$(API_KEY)
else
  BACKEND_AUTH_ENV :=
  DASHBOARD_AUTH_ENV :=
endif

BACKEND_DEV_BASE := MOCK_ASR=true MOCK_RAG=true MOCK_ELIGIBILITY=true MOCK_PATIENT_LOOKUP=true \
	MOCK_TWILIO_VALIDATE=true DATABASE_URL=sqlite:///./voice_intake.db \
	CHROMA_PATH=':memory:'

# Demo base: real RAG (no MOCK_RAG, no CHROMA_PATH override - demo sets those directly).
BACKEND_DEMO_BASE := MOCK_ASR=true MOCK_ELIGIBILITY=true MOCK_PATIENT_LOOKUP=true \
	MOCK_TWILIO_VALIDATE=true DATABASE_URL=sqlite:///./voice_intake.db

# demo (BYOK remote LLM + seeded RAG; requires .env)
# Bring your own OpenAI-compatible provider key. Some providers may offer
# no-cost or free-tier options; verify current terms, billing requirements,
# model availability, and rate limits before use.
demo:
	@test -f .env || \
		(echo ""; \
		 echo "  ERROR: .env not found."; \
		 echo "  Run:  cp .env.example .env"; \
		 echo "  Then set LLM_BASE_URL, LLM_API_KEY, LLM_MODEL in .env."; \
		 echo "  Use a provider/key you have intentionally configured."; \
		 echo "  Alternatively, run: make demo-local  (no API key needed)"; \
		 echo ""; \
		 exit 1)
	@. ./.env && test -n "$$LLM_BASE_URL" || \
		(echo "ERROR: LLM_BASE_URL not set in .env - set your OpenAI-compatible provider endpoint." && exit 1)
	@. ./.env && test -n "$$LLM_API_KEY" || \
		(echo "ERROR: LLM_API_KEY not set in .env - set your provider API key." && exit 1)
	@. ./.env && test -n "$$LLM_MODEL" || \
		(echo "ERROR: LLM_MODEL not set in .env - e.g. llama-3.1-8b-instant for Groq." && exit 1)
	$(MAKE) install-rag
	@echo ""
	@echo "  Starting Voice Intake AI DEMO (remote low-latency provider)"
	@echo "  LLM: configured provider (LLM_BASE_URL / LLM_MODEL from .env)"
	@echo "  RAG: demo practice-policy corpus seeded into .chroma-demo/"
	@echo ""
	@echo "  Note: Verify provider terms before use. Check turn_latency logs for actual latency."
	@echo ""
	env LLM_PROVIDER=remote MOCK_LLM=false DEMO_ROUTER=false \
		MOCK_RAG=false CHROMA_PATH='.chroma-demo/' RAG_SEED_PATH='data/rag_seed/demo_practice' \
		LLM_PROMPT_PROFILE=demo POLICY_PROFILE=demo \
		$(BACKEND_DEMO_BASE) $(BACKEND_AUTH_ENV) $(DASHBOARD_AUTH_ENV) \
		BACKEND_LOG_LEVEL=info $(RUN_STACK)

# demo local (no API cost: scripted steps, local Ollama wording, neural voice)
# The script runs the booking, so a small local model only has to word short
# replies (about 2 s each on an M2) and answer side questions from the demo
# practice facts. Letting an 8B model drive the whole call stalled in testing.
# `make dev-ollama` still runs that model-led path for engineering work.
# The neural voice is optional here: without it the browser's voice is used.
demo-local: install
	@if $(PY) -c 'import sys; from voice_intake.config import Settings; sys.exit(not Settings().tts_enabled)'; then \
		$(MAKE) --no-print-directory install-voice || { \
			echo ""; \
			echo "  NATURAL VOICE IS OFF FOR THIS RUN: it could not be installed (see above)."; \
			echo "  The demo still works, with the browser's own voice."; \
			echo "  To try again: check your internet connection and run this command again."; \
		}; \
	fi
	@echo ""
	@echo "  Starting Voice Intake DEMO-LOCAL (no API cost; the AI model and voice run on this computer)"
	env OLLAMA=optional DEMO_ROUTER=true NATURAL_REPLIES=$(NATURAL_REPLIES) MOCK_LLM=true LLM_PROVIDER=ollama \
		POLICY_PROFILE=demo MOCK_RAG=true CHROMA_PATH=':memory:' \
		RAG_SEED_PATH='data/rag_seed/demo_practice' \
		$(BACKEND_DEMO_BASE) $(BACKEND_AUTH_ENV) $(DASHBOARD_AUTH_ENV) \
		BACKEND_LOG_LEVEL=info $(RUN_STACK)

# install
# Each step is skipped when nothing changed: Python deps are reinstalled when
# pyproject.toml changes, dashboard deps when package.json or its lockfile do.
# `install` is enough for the scripted demo and is quick. `install-rag` adds
# ChromaDB and local embeddings (torch), a much bigger download, needed only
# when RAG is real (demo, dev-real) and for the full test suite.
install: $(PY_DEPS_STAMP) $(NODE_DEPS_STAMP)

install-rag: install $(RAG_DEPS_STAMP)

# Optional neural voice: kokoro-onnx plus about 120 MB of model files. Once it
# is installed every run target uses it automatically (TTS_ENABLED=false: off).
install-voice: install $(VOICE_DEPS_STAMP) $(KOKORO_DIR)/$(KOKORO_MODEL) $(KOKORO_DIR)/voices-v1.0.bin

$(VOICE_DEPS_STAMP): $(PY_DEPS_STAMP)
	@echo "Installing neural voice dependencies into $(VENV)..."
	$(PY) -m pip install -q -e ".[dev,voice]"
	@touch $@

$(KOKORO_DIR)/%:
	@test -n "$(SHA256_$*)" || { echo "ERROR: no checksum on file for $*"; exit 1; }
	@mkdir -p $(KOKORO_DIR)
	@echo "Downloading $* ..."
	curl -fL --progress-bar --retry 3 -C - -o $@.part $(KOKORO_URL)/$*
	@echo "$(SHA256_$*)  $@.part" | shasum -a 256 -c - >/dev/null || \
		{ echo "ERROR: checksum mismatch for $*; removing the download."; rm -f $@.part; exit 1; }
	@mv $@.part $@

$(RAG_DEPS_STAMP): $(PY_DEPS_STAMP)
	@echo "Installing RAG dependencies into $(VENV) (first time: several minutes)..."
	$(PY) -m pip install -q -e ".[dev,rag]"
	@touch $@

$(PY_DEPS_STAMP): pyproject.toml $(PYTHON_CHANGED)
	@command -v $(PYTHON) >/dev/null 2>&1 || \
		(echo ""; \
		 echo "  ERROR: $(PYTHON) not found."; \
		 echo "  This project needs Python 3.13 (the version CI tests). Newer releases"; \
		 echo "  such as 3.15 are not supported yet: onnxruntime, which chromadb needs,"; \
		 echo "  publishes no wheels for them."; \
		 echo "  macOS:  brew install python@3.13"; \
		 echo "  Or use another 3.13 interpreter:  make install PYTHON=/path/to/python3.13"; \
		 echo ""; \
		 exit 1)
	@want=$$($(PYTHON) -c 'import sys; print("%d.%d" % sys.version_info[:2])'); \
	have=$$($(PY) -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true); \
	if [ "$$want" != "$$have" ] || [ -n "$(PYTHON_CHANGED)" ]; then \
		echo "Creating $(VENV) with Python $$want..."; \
		rm -rf $(VENV) && $(PYTHON) -m venv $(VENV) || exit 1; \
	fi
	@echo "Installing Python dependencies into $(VENV)..."
	$(PY) -m pip install -q --upgrade pip
	$(PY) -m pip install -q -e ".[dev]"
	@touch $@

$(NODE_DEPS_STAMP): dashboard/package.json dashboard/package-lock.json
	@node scripts/check-node.js 2>/dev/null || \
		(echo ""; \
		 echo "  ERROR: this project needs Node.js 20.19+ (20.x) or 22.12 or newer (found: $$(node --version 2>/dev/null || echo none))."; \
		 echo "  macOS:  brew install node"; \
		 echo "  Then run the same command again."; \
		 echo ""; \
		 exit 1)
	@echo "Installing dashboard dependencies..."
	npm --prefix dashboard ci --no-audit --no-fund --loglevel=error
	@touch $@

# dev (internal smoke scripted/deterministic, no real LLM)
# NOTE: For portfolio demo use `make demo`. This target is for regression testing only.
dev: install
	@echo ""
	@echo "  Starting Voice Intake in MOCK mode"
	@echo ""
	env MOCK_LLM=true DEMO_ROUTER=true $(BACKEND_DEV_BASE) $(BACKEND_AUTH_ENV) $(DASHBOARD_AUTH_ENV) \
		BACKEND_LOG_LEVEL=warning $(RUN_STACK)

# dev real (reads .env real remote AI endpoint + Deepgram)
dev-real: install-rag
	@test -f .env || { echo "ERROR: .env not found. Run: cp .env.example .env"; exit 1; }
	@echo ""
	@echo "  Starting Voice Intake with REAL APIs (reading .env)"
	@echo ""
	env $(BACKEND_AUTH_ENV) $(DASHBOARD_AUTH_ENV) BACKEND_LOG_LEVEL=info $(RUN_STACK)

# dev ollama (local Ollama model, no remote API key needed)
dev-ollama: install
	@echo ""
	@echo "  Starting Voice Intake with local Ollama (the model leads the call)"
	env LLM_PROVIDER=ollama MOCK_LLM=false OLLAMA=required \
		$(BACKEND_DEV_BASE) $(BACKEND_AUTH_ENV) $(DASHBOARD_AUTH_ENV) \
		BACKEND_LOG_LEVEL=warning $(RUN_STACK)

# test
test: install-rag
	PYTHONPATH=src \
	MOCK_LLM=true \
	MOCK_ASR=true \
	MOCK_RAG=true \
	MOCK_ELIGIBILITY=true \
	MOCK_PATIENT_LOOKUP=true \
	MOCK_TWILIO_VALIDATE=true \
	DATABASE_URL='sqlite:///:memory:' \
	CHROMA_PATH=':memory:' \
	$(PY) -m pytest tests/ -v
	npm --prefix dashboard test -- --run

# clean
clean:
	-pkill -f "uvicorn voice_intake" 2>/dev/null
	-pkill -f "vite" 2>/dev/null
	find . -name "__pycache__" -not -path "./.venv/*" -exec rm -rf {} + 2>/dev/null; true
	find . -name "*.pyc" -not -path "./.venv/*" -delete 2>/dev/null; true
	@echo "Done."

# A prerequisite that is always out of date (see PYTHON_CHANGED).
.PHONY: FORCE
FORCE:
