#!/usr/bin/env bash
# Start the FastAPI backend and the Vite dashboard together, open the demo
# page, and stop everything on Ctrl-C.
#
# Called by the Makefile run targets (dev, demo, demo-local, ...). The backend's
# configuration comes from the environment the Makefile sets. This script owns
# everything a person would otherwise have to sort out by hand:
#
#   1. Ollama (OLLAMA=required or optional). Uses a running Ollama if one
#      answers. Otherwise starts its own on a free port from :11435 and stops it
#      on exit, which also works when the Ollama app can't read models on an
#      external drive. Never relies on one another checkout started.
#      Downloads the model if it is missing and loads it before saying ready.
#      OLLAMA=optional (demo-local): if Ollama can't be used, say why and how to
#      fix it, and run with the scripted wording instead of failing.
#   2. Ports. If this checkout's demo is already running, or left servers
#      behind, it is stopped first, so running the command again is always a
#      clean restart. If another program holds :8000 or :5173, the next free port is
#      used and the dashboard is pointed at it.
#   3. Startup. Waits for the backend (the first demo start may download the
#      embedding model), then the dashboard, then opens the page in Chrome.
#   4. Exit. Ctrl-C, or either server stopping, stops everything it started.
#
# Environment:
#   PY                     Python interpreter (default: .venv/bin/python)
#   BACKEND_LOG_LEVEL      uvicorn log level (default: info)
#   BACKEND_READY_TIMEOUT  seconds to wait for the backend (default: 300)
#   OLLAMA                 required | optional | empty (not used)
#   OLLAMA_BASE_URL        Ollama to try first  \ read the way the backend does:
#   OLLAMA_MODEL           model to use         / environment, .env, then defaults
#   NATURAL_REPLIES        false with OLLAMA=optional: don't use Ollama at all
#   BACKEND_HOST           address the backend listens on (default: 127.0.0.1,
#                          this computer only)
#   OPEN_PATH              page to open (default: /demo)
#   OPEN_BROWSER           0 to not open a browser (default: 1)
#
# Written for macOS's built-in bash 3.2.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$PWD"

PY="${PY:-.venv/bin/python}"
LOG_LEVEL="${BACKEND_LOG_LEVEL:-info}"
READY_TIMEOUT="${BACKEND_READY_TIMEOUT:-300}"
OLLAMA_MODE="${OLLAMA:-}"
BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
OPEN_PATH="${OPEN_PATH:-/demo}"
OPEN_BROWSER="${OPEN_BROWSER:-1}"
RUN_DIR="$ROOT/.run"
mkdir -p "$RUN_DIR"

say() { printf '  %s\n' "$*"; }
rule() { printf '  %s\n' "------------------------------------------------------------------"; }

http_ok() { curl -sf -m "${2:-3}" -o /dev/null "$1" 2>/dev/null; }

port_in_use() {
  "$PY" - "$1" <<'EOF'
import errno, socket, sys
# Both addresses: Vite listens on "localhost", which can be IPv6 only.
for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
    try:
        with socket.socket(family) as s:
            s.settimeout(0.5)
            if s.connect_ex((host, int(sys.argv[1]))) == 0:
                sys.exit(0)
    except OSError:
        pass
# A server stuck while starting holds its port without answering on it. macOS
# refuses such a port to a new server; Linux allows it, so there it is free.
for family, host in (
    (socket.AF_INET, "127.0.0.1"), (socket.AF_INET, "0.0.0.0"),
    (socket.AF_INET6, "::1"), (socket.AF_INET6, "::"),
):
    try:
        with socket.socket(family) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if family == socket.AF_INET6:
                s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            s.bind((host, int(sys.argv[1])))
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            sys.exit(0)
sys.exit(1)
EOF
}

# The processes holding port $1, whether or not they answer on it. Programs
# only connected to it (shown as "local->remote") are left out.
port_holders() {
  lsof -nP -iTCP:"$1" -Fpn 2>/dev/null \
    | awk '/^p/ { pid = substr($0, 2) } /^n/ && !/->/ { print pid }' | sort -u || true
}

process_cwd() { lsof -a -p "$1" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p' | head -1 || true; }

# True if $1 is a backend or dashboard server started from this checkout.
ours() {
  local cmd cwd
  cmd="$(ps -o command= -p "$1" 2>/dev/null || true)"
  cwd="$(process_cwd "$1")"
  case "$cmd" in
    *voice_intake.api.app*) [ "$cwd" = "$ROOT" ] && return 0 ;;
    *vite*) [ "$cwd" = "$ROOT/dashboard" ] && return 0 ;;
  esac
  return 1
}

# Every process started by $1, directly or not.
descendants() {
  local child
  for child in $(pgrep -P "$1" 2>/dev/null || true); do
    echo "$child"
    descendants "$child"
  done
}

any_alive() {
  local pid
  for pid in "$@"; do
    if kill -0 "$pid" 2>/dev/null; then return 0; fi
  done
  return 1
}

# Stop $1 and everything it started, giving them $2 tenths of a second (default
# 5 s) to finish cleanly. uvicorn --reload serves from a child process, which
# would outlive its parent if only the parent were killed. Returns once all of
# them are gone, or 1 if some are still there 5 s after being killed.
stop_pid() {
  local i=0 pid tree
  tree="$1 $(descendants "$1" | tr '\n' ' ')"
  kill "$1" 2>/dev/null || true
  # shellcheck disable=SC2086  # a list of PIDs
  while any_alive $tree && [ "$i" -lt "${2:-50}" ]; do sleep 0.1; i=$((i + 1)); done
  # shellcheck disable=SC2086
  any_alive $tree || return 0
  # Include anything started since the first look.
  tree="$tree $(for pid in $tree; do descendants "$pid"; done | tr '\n' ' ')"
  for pid in $tree; do kill -9 "$pid" 2>/dev/null || true; done
  i=0
  # shellcheck disable=SC2086
  while any_alive $tree; do
    if [ "$i" -ge 50 ]; then return 1; fi
    sleep 0.1
    i=$((i + 1))
  done
  return 0
}

# True only if the server on port $1 is known to be process $2 or one it
# started. Linux may not have lsof, but says the same in /proc: the sockets
# listening on a port (state 0A), and the sockets each process has open.
served_by() {
  local listeners pid
  if command -v lsof >/dev/null 2>&1; then
    listeners="$(lsof -nP -t -iTCP:"$1" -sTCP:LISTEN 2>/dev/null || true)"
    for pid in "$2" $(descendants "$2"); do
      if printf '%s\n' "$listeners" | grep -qx "$pid"; then return 0; fi
    done
  elif [ -r /proc/net/tcp ]; then
    listeners="$(cat /proc/net/tcp /proc/net/tcp6 2>/dev/null \
      | awk -v port="$(printf ':%04X' "$1")" \
        '$4 == "0A" && substr($2, length($2) - 4) == port { print "socket:[" $10 "]" }' || true)"
    [ -n "$listeners" ] || return 1
    for pid in "$2" $(descendants "$2"); do
      if ls -l "/proc/$pid/fd" 2>/dev/null | grep -F "$listeners" >/dev/null; then return 0; fi
    done
  fi
  return 1
}

# The PID saved in .run/$1, if that process is still the one we started:
# running from this checkout, with $2 in its command line.
saved_pid() {
  local pid
  pid="$(cat "$RUN_DIR/$1" 2>/dev/null || true)"
  case "$pid" in ''|*[!0-9]*) return 0 ;; esac
  case "$(ps -o command= -p "$pid" 2>/dev/null || true)" in
    *"$2"*) if [ "$(process_cwd "$pid")" = "$ROOT" ]; then echo "$pid"; fi ;;
  esac
  return 0
}

# Print the first port from $1 on that nothing uses. Prints nothing if none.
free_port() {
  local port="$1" last=$(( $1 + 20 ))
  while [ "$port" -le "$last" ]; do
    if ! port_in_use "$port"; then echo "$port"; return 0; fi
    port=$((port + 1))
  done
  return 0
}

# Print the first usable port from $1 on: a leftover server of ours is
# stopped, a port another program uses is skipped. Prints nothing if none.
claim_port() {
  local port="$1" last=$(( $1 + 20 )) pid stopped
  while [ "$port" -le "$last" ]; do
    if ! port_in_use "$port"; then echo "$port"; return 0; fi
    stopped=""
    for pid in $(port_holders "$port"); do
      if ours "$pid"; then
        [ -n "$stopped" ] || say "Stopping a server left over from an earlier run (port $port)..." >&2
        stopped=1
        stop_pid "$pid" || true
      fi
    done
    if [ -n "$stopped" ]; then
      sleep 0.5
      if ! port_in_use "$port"; then echo "$port"; return 0; fi
    fi
    port=$((port + 1))
  done
  return 0
}

# ── Processes we start, stopped on exit ─────────────────────────────────────
backend_pid=""
dashboard_pid=""
ollama_pid=""
helper_pid=""
release_model=""
cleanup() {
  trap - EXIT INT TERM
  local pid running="" stuck=""
  for pid in "$helper_pid" "$dashboard_pid" "$backend_pid" "$ollama_pid"; do
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then running=1; fi
  done
  if [ -n "$running" ]; then
    echo ""
    say "Stopping..."
    for pid in "$helper_pid" "$dashboard_pid" "$backend_pid" "$ollama_pid"; do
      if [ -n "$pid" ]; then stop_pid "$pid" || stuck=1; fi
    done
  fi
  # These also apply when startup failed before any server was running.
  if [ "$(cat "$RUN_DIR/launcher.pid" 2>/dev/null || true)" = "$$" ]; then
    rm -f "$RUN_DIR/launcher.pid" "$RUN_DIR/ollama.pid" "$RUN_DIR/ollama.port"
  fi
  if [ -n "$release_model" ] && [ -z "$ollama_pid" ]; then
    # Someone else's Ollama: let it unload the model after its usual 5 minutes.
    curl -sf -m 5 -o /dev/null "$OLLAMA_URL/api/generate" \
      -d "{\"model\":\"$OLLAMA_MODEL\",\"keep_alive\":\"5m\"}" 2>/dev/null || true
  fi
  if [ -n "$stuck" ]; then
    say "Part of the demo has not shut down yet. Running the same command again is"
    say "fine. If it does not start, restart your computer first."
  elif [ -n "$running" ]; then
    say "Stopped. Run the same command to start again."
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# Run a long command in the background and wait for it. bash handles Ctrl-C, or
# a second launch asking this one to stop, only between foreground commands.
interruptible() {
  local status=0
  "$@" &
  helper_pid=$!
  wait "$helper_pid" || status=$?
  helper_pid=""
  return "$status"
}

# ── Already running? Stop that one first ────────────────────────────────────
# Before Ollama: the other run would otherwise take its Ollama down with it
# after this one had started using it.
previous="$(saved_pid launcher.pid scripts/run-stack.sh)"
if [ -n "$previous" ] && [ "$previous" != "$$" ]; then
  say "The demo is already running in another window. Restarting it here..."
  stop_pid "$previous" 300 || true
fi
echo "$$" >"$RUN_DIR/launcher.pid"

# ── Ollama ──────────────────────────────────────────────────────────────────
ollama_bin() {
  if command -v ollama 2>/dev/null; then return 0; fi
  local app=/Applications/Ollama.app/Contents/Resources/ollama
  if [ -x "$app" ]; then echo "$app"; fi
  return 0
}

has_model() {
  curl -sf -m 5 "$1/api/tags" 2>/dev/null | "$PY" -c '
import json, sys
want = sys.argv[1] if ":" in sys.argv[1] else sys.argv[1] + ":latest"
names = {m.get("name") for m in json.load(sys.stdin).get("models", [])}
sys.exit(0 if want in names else 1)' "$OLLAMA_MODEL" 2>/dev/null
}

models_dir() {
  if [ -n "${OLLAMA_MODELS:-}" ]; then echo "$OLLAMA_MODELS"; return 0; fi
  "$PY" -c 'import os; print(os.path.realpath(os.path.expanduser("~/.ollama/models")))'
}

app_name() {
  case "${TERM_PROGRAM:-}" in
    Apple_Terminal) echo "Terminal" ;;
    iTerm.app) echo "iTerm" ;;
    vscode) echo "Visual Studio Code" ;;
    WarpTerminal) echo "Warp" ;;
    *) echo "the app you ran this command in" ;;
  esac
}

# The Ollama address and model the backend will use (Settings reads the
# environment, then .env, then its defaults), so both always agree.
OLLAMA_URL=""
read_ollama_settings() {
  local model=""
  { read -r OLLAMA_URL; read -r model; } <<EOF || true
$("$PY" -c 'from voice_intake.config import Settings
s = Settings()
print(s.ollama_base_url)
print(s.ollama_model)' 2>/dev/null || true)
EOF
  OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
  OLLAMA_URL="${OLLAMA_URL%/}"
  OLLAMA_MODEL="${model:-llama3.1:8b}"
}

# Start an Ollama of our own ($1, with the models in $2) and leave OLLAMA_URL
# pointing at it. Another checkout starting at the same moment can take the port
# first. Its Ollama would then answer on it, and would stop when that checkout
# does, so an answer counts only if it comes from ours.
start_private_ollama() {
  local from=11435 port url waited
  for _ in 1 2 3 4 5; do
    port="$(free_port "$from")"
    if [ -z "$port" ]; then break; fi
    url="http://127.0.0.1:$port"
    OLLAMA_HOST="127.0.0.1:$port" OLLAMA_MODELS="$2" OLLAMA_KEEP_ALIVE=-1 \
      "$1" serve >"$RUN_DIR/ollama.log" 2>&1 &
    ollama_pid=$!
    echo "$ollama_pid" >"$RUN_DIR/ollama.pid"
    echo "$port" >"$RUN_DIR/ollama.port"
    waited=0
    while :; do
      if ! kill -0 "$ollama_pid" 2>/dev/null; then
        ollama_pid=""
        if grep -qsi "address already in use" "$RUN_DIR/ollama.log"; then
          break
        fi
        if grep -qs "operation not permitted" "$RUN_DIR/ollama.log"; then
          OLLAMA_PROBLEM="macOS did not let $(app_name) read the Ollama models folder ($2)."
          OLLAMA_FIX="1. Open System Settings > Privacy & Security > Files & Folders.
  2. Find $(app_name) and turn on \"Removable Volumes\".
  3. Quit $(app_name) completely, open it again, and run this command again."
        else
          OLLAMA_PROBLEM="Ollama stopped while starting. Its log is in .run/ollama.log"
          OLLAMA_FIX="1. Open the Ollama app once (it may need to finish an update), then quit it.
  2. Run this command again."
        fi
        return 1
      fi
      if http_ok "$url/api/tags"; then
        if served_by "$port" "$ollama_pid"; then
          OLLAMA_URL="$url"
          return 0
        fi
        stop_pid "$ollama_pid" || true
        ollama_pid=""
        break
      fi
      if [ "$waited" -ge 60 ]; then
        OLLAMA_PROBLEM="Ollama did not answer within 60 seconds. Its log is in .run/ollama.log"
        OLLAMA_FIX="1. Run this command again."
        return 1
      fi
      sleep 1
      waited=$((waited + 1))
    done
    from=$((port + 1))
  done
  OLLAMA_PROBLEM="Ollama could not get a port of its own (it tried from 11435 up)."
  OLLAMA_FIX="1. Restart your computer.
  2. Run this command again."
  return 1
}

# Leaves OLLAMA_URL pointing at a working Ollama with the model loaded, or
# sets OLLAMA_PROBLEM (one line) and OLLAMA_FIX (numbered steps), returns 1.
OLLAMA_PROBLEM=""
OLLAMA_FIX=""
ensure_ollama() {
  local bin dir volume port private="" leftover
  bin="$(ollama_bin)"
  # One this checkout started in a run that crashed. An Ollama on :11435 that is
  # not ours may belong to another checkout, which stops it when it exits.
  leftover="$(saved_pid ollama.pid "ollama serve")"
  if [ -n "$leftover" ]; then
    port="$(cat "$RUN_DIR/ollama.port" 2>/dev/null || true)"
    case "$port" in ''|*[!0-9]*) ;; *) private="http://127.0.0.1:$port" ;; esac
  fi

  if http_ok "$OLLAMA_URL/api/tags"; then
    say "Using the Ollama already running at $OLLAMA_URL."
    if [ -n "$leftover" ] && [ "$private" != "$OLLAMA_URL" ]; then stop_pid "$leftover" || true; fi
  elif [ -n "$private" ] && http_ok "$private/api/tags" && served_by "$port" "$leftover"; then
    OLLAMA_URL="$private"
    ollama_pid="$leftover"
    say "Using the Ollama left running by an earlier run at $OLLAMA_URL."
  else
    if [ -n "$leftover" ]; then stop_pid "$leftover" || true; fi
    if [ -z "$bin" ]; then
      OLLAMA_PROBLEM="Ollama is not installed."
      OLLAMA_FIX="1. Install it:  brew install --cask ollama
     (or download it from https://ollama.com/download and open it once)
  2. Run this command again."
      return 1
    fi
    dir="$(models_dir)"
    case "$dir" in
      /Volumes/*)
        volume="/Volumes/$(printf '%s' "${dir#/Volumes/}" | cut -d/ -f1)"
        if [ ! -d "$volume" ]; then
          OLLAMA_PROBLEM="Your Ollama models are on $volume, which is not connected."
          OLLAMA_FIX="1. Plug in that drive.
  2. Run this command again."
          return 1
        fi
        ;;
    esac
    mkdir -p "$dir" 2>/dev/null || true
    say "Starting Ollama (models in $dir)..."
    say "If macOS asks to allow access to a removable volume, click Allow."
    start_private_ollama "$bin" "$dir" || return 1
  fi

  if ! has_model "$OLLAMA_URL"; then
    say "Downloading the AI model $OLLAMA_MODEL (about 5 GB, only the first time)..."
    interruptible "$PY" scripts/pull_model.py "$OLLAMA_URL" "$OLLAMA_MODEL" || true
    if ! has_model "$OLLAMA_URL"; then
      OLLAMA_PROBLEM="The AI model $OLLAMA_MODEL could not be downloaded."
      OLLAMA_FIX="1. Check your internet connection and that about 5 GB of disk is free.
  2. Run this command again. The download continues where it stopped."
      return 1
    fi
  fi

  say "Loading the AI model $OLLAMA_MODEL (can take a minute the first time)..."
  if ! interruptible curl -sf -m 300 -o /dev/null "$OLLAMA_URL/api/generate" \
      -d "{\"model\":\"$OLLAMA_MODEL\",\"keep_alive\":\"-1m\"}" 2>/dev/null; then
    OLLAMA_PROBLEM="Ollama could not load $OLLAMA_MODEL (probably not enough free memory)."
    OLLAMA_FIX="1. Quit other large apps (browsers with many tabs, other AI apps).
  2. Run this command again."
    return 1
  fi
  return 0
}

AI_STATUS=""
if [ "$OLLAMA_MODE" = optional ]; then
  case "${NATURAL_REPLIES:-true}" in
    false|False|FALSE|0|no|off)
      OLLAMA_MODE=""
      AI_STATUS="AI wording: off, as you asked (NATURAL_REPLIES=${NATURAL_REPLIES:-})."
      ;;
  esac
fi
if [ -n "$OLLAMA_MODE" ]; then
  read_ollama_settings
  echo ""
  if ensure_ollama; then
    # Keep the model loaded while the demo runs, so a call after a long break
    # is as quick as the first (cleanup lets Ollama unload it again).
    export OLLAMA_BASE_URL="$OLLAMA_URL" OLLAMA_MODEL REPLY_MODEL_KEEP_ALIVE=-1m
    release_model=1
    AI_STATUS="AI model: $OLLAMA_MODEL is loaded and ready."
  else
    if [ -n "$ollama_pid" ]; then stop_pid "$ollama_pid" || true; ollama_pid=""; fi
    echo ""
    rule
    if [ "$OLLAMA_MODE" = "required" ]; then
      say "CANNOT START: $OLLAMA_PROBLEM"
      say ""
      say "To fix it:"
      say "$OLLAMA_FIX"
      rule
      echo ""
      exit 1
    fi
    say "AI WORDING IS OFF FOR THIS RUN: $OLLAMA_PROBLEM"
    say "The demo still works. Replies use the scripted wording."
    say ""
    say "To turn the AI wording on:"
    say "$OLLAMA_FIX"
    rule
    export NATURAL_REPLIES=false
    AI_STATUS="AI wording: OFF. $OLLAMA_PROBLEM (fix: see the box above)"
  fi
fi

# ── Ports ───────────────────────────────────────────────────────────────────
BACKEND_PORT="$(claim_port 8000)"
DASHBOARD_PORT="$(claim_port 5173)"
if [ -z "$BACKEND_PORT" ] || [ -z "$DASHBOARD_PORT" ]; then
  echo ""
  say "CANNOT START: every port from 8000 to 8020 (or 5173 to 5193) is in use."
  say "See what holds them:  lsof -nP -iTCP:8000 -sTCP:LISTEN"
  exit 1
fi
if [ "$BACKEND_PORT" != 8000 ]; then
  say "Port 8000 is used by another program, so the backend uses $BACKEND_PORT."
fi
if [ "$DASHBOARD_PORT" != 5173 ]; then
  say "Port 5173 is used by another program, so the dashboard uses $DASHBOARD_PORT."
  export DASHBOARD_ORIGIN="http://localhost:$DASHBOARD_PORT"
fi
export VITE_API_BASE="${VITE_API_BASE:-http://localhost:$BACKEND_PORT}"

# ── Backend ─────────────────────────────────────────────────────────────────
echo ""
"$PY" -m uvicorn voice_intake.api.app:app \
  --host "$BACKEND_HOST" --port "$BACKEND_PORT" \
  --reload --reload-dir src \
  --log-level "$LOG_LEVEL" &
backend_pid=$!

say "Waiting for the backend on :$BACKEND_PORT (the first start can take a few minutes)..."
waited=0
until http_ok "http://127.0.0.1:$BACKEND_PORT/healthz" 2; do
  if ! kill -0 "$backend_pid" 2>/dev/null; then
    echo ""
    say "CANNOT START: the backend stopped during startup. The reason is in the lines above."
    exit 1
  fi
  if [ "$waited" -ge "$READY_TIMEOUT" ]; then
    echo ""
    say "CANNOT START: the backend did not answer within ${READY_TIMEOUT}s. See the lines above."
    exit 1
  fi
  sleep 1
  waited=$((waited + 1))
done

if ! served_by "$BACKEND_PORT" "$backend_pid"; then
  echo ""
  say "CANNOT START: another server took port $BACKEND_PORT at the same moment."
  say "Run the same command again."
  exit 1
fi

# ── Dashboard ───────────────────────────────────────────────────────────────
# Run vite itself (not through npm) so stopping this PID stops the server.
(cd dashboard && exec ./node_modules/.bin/vite --strictPort --port "$DASHBOARD_PORT") &
dashboard_pid=$!
waited=0
until http_ok "http://localhost:$DASHBOARD_PORT/"; do
  if ! kill -0 "$dashboard_pid" 2>/dev/null || [ "$waited" -ge 60 ]; then
    echo ""
    say "CANNOT START: the dashboard did not start. The reason is in the lines above."
    exit 1
  fi
  sleep 1
  waited=$((waited + 1))
done

if ! served_by "$DASHBOARD_PORT" "$dashboard_pid"; then
  echo ""
  say "CANNOT START: another server took port $DASHBOARD_PORT at the same moment."
  say "Run the same command again."
  exit 1
fi

# From here on Ctrl-C is the normal way to finish, not an error.
trap "exit 0" INT TERM
PAGE="http://localhost:$DASHBOARD_PORT$OPEN_PATH"
echo ""
rule
say "READY:  $PAGE"
if [ -n "$AI_STATUS" ]; then say "$AI_STATUS"; fi
say "Use Google Chrome (it can hear your microphone). Allow the microphone"
say "when Chrome asks, then press Start the call."
say "Chrome sends what you say to Google to turn it into text, so use made-up"
say "names and dates, or type instead."
say "Press Ctrl-C here to stop."
rule
echo ""

if [ "$OPEN_BROWSER" = 1 ]; then
  if [ "$(uname)" = Darwin ]; then
    open -a "Google Chrome" "$PAGE" 2>/dev/null || open "$PAGE" 2>/dev/null || true
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$PAGE" >/dev/null 2>&1 || true
  fi
fi

while kill -0 "$backend_pid" 2>/dev/null && kill -0 "$dashboard_pid" 2>/dev/null; do
  sleep 1
done
echo ""
say "A server stopped unexpectedly (see the lines above), so the other one is being stopped too."
exit 1
