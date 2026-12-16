"""scripts/run-stack.sh and scripts/pull_model.py: the parts that can be checked
without starting the whole demo."""
from __future__ import annotations

import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run-stack.sh"

_spec = importlib.util.spec_from_file_location("pull_model", ROOT / "scripts" / "pull_model.py")
pull_model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pull_model)


def _functions(*names: str) -> str:
    """The named shell functions, copied out of the launcher."""
    text = LAUNCHER.read_text(encoding="utf-8")
    found = []
    for name in names:
        start = text.index(f"\n{name}() {{\n") + 1
        found.append(text[start : text.index("\n}\n", start) + 3])
    return "\n".join(found)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_stopping_a_server_also_stops_what_it_started(tmp_path):
    """uvicorn --reload serves from a child; killing only the parent left it."""
    pid_file = tmp_path / "child.pid"
    child = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    parent = (
        "import signal, subprocess, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"p = subprocess.Popen([sys.executable, '-c', {child!r}])\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid)); time.sleep(60)"
    )
    script = f"""
set -euo pipefail
{_functions("descendants", "any_alive", "stop_pid")}
"{sys.executable}" -c "$PARENT" &
pid=$!
while [ ! -s "{pid_file}" ]; do sleep 0.1; done
sleep 0.3
stop_pid "$pid" 5
"""
    subprocess.run(
        ["bash", "-c", script], env={**os.environ, "PARENT": parent}, timeout=30,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.2)
    assert not _alive(int(pid_file.read_text()))


def test_a_long_step_is_interrupted_at_once():
    """bash runs traps only between foreground commands, so a download in the
    foreground ignored Ctrl-C and the second launch that tries to stop it."""
    script = f"""
set -euo pipefail
helper_pid=""
{_functions("interruptible")}
trap 'kill "$helper_pid"; exit 130' TERM
echo ready
interruptible sleep 30 || true
"""
    proc = subprocess.Popen(["bash", "-c", script], stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline() == "ready\n"
    time.sleep(0.3)
    started = time.monotonic()
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=10) == 130
    assert time.monotonic() - started < 5


@pytest.mark.parametrize("answers", [True, False], ids=["answering", "stuck"])
def test_a_port_is_free_only_if_a_server_can_start_on_it(answers):
    """A server stuck while starting holds its port but doesn't answer on it.
    Calling that port free made the new backend crash with "in use" on macOS.
    Linux lets a new server take such a port, so there it really is free."""
    with socket.socket() as held:
        held.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        held.bind(("127.0.0.1", 0))
        if answers:
            held.listen()
        port = held.getsockname()[1]
        with socket.socket() as new:  # starts the way uvicorn does
            new.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                new.bind(("127.0.0.1", port))
                new.listen()
                can_start = True
            except OSError:
                can_start = False
        script = f"""
set -euo pipefail
PY="{sys.executable}"
{_functions("port_in_use", "port_holders")}
if port_in_use {port}; then echo in use; else echo free; fi
if command -v lsof >/dev/null 2>&1; then port_holders {port}; else echo {os.getpid()}; fi
"""
        run = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
    if answers or sys.platform == "darwin":
        assert not can_start
    answer, holder = run.stdout.split("\n")[:2]
    assert answer == ("free" if can_start else "in use"), run.stderr
    if not can_start:
        assert holder == str(os.getpid())


def test_launcher_waits_on_the_open_health_check():
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "/healthz" in text
    assert "/capabilities" not in text  # needs the API key when one is set


def test_backend_listens_on_this_computer_only_by_default():
    text = LAUNCHER.read_text(encoding="utf-8")
    assert 'BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"' in text
    assert "--host 0.0.0.0" not in text


@pytest.fixture
def ollama():
    """A fake Ollama whose /api/pull sends ``server.events``."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            try:
                for event in self.server.events():
                    self.wfile.write(json.dumps(event).encode() + b"\n")
                    self.wfile.flush()
            except OSError:
                pass

        def log_message(self, *args) -> None: ...

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    server.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_pull_succeeds(ollama):
    ollama.events = lambda: [
        {"status": "pulling", "total": 100_000_000, "completed": 50_000_000},
        {"status": "success"},
    ]
    assert pull_model.pull(ollama.url, "m", 5) is None


def test_slow_pull_that_keeps_moving_is_not_cut_off(ollama):
    def events():
        for i in range(8):
            time.sleep(0.1)
            yield {"status": "pulling", "total": 8, "completed": i}
        yield {"status": "success"}

    ollama.events = events
    assert pull_model.pull(ollama.url, "m", 0.4) is None


def test_pull_gives_up_when_nothing_moves(ollama):
    def repeats():
        while True:
            time.sleep(0.05)
            yield {"status": "pulling", "total": 9, "completed": 3}

    ollama.events = repeats
    assert "no progress" in pull_model.pull(ollama.url, "m", 0.4)

    def silence():
        yield {"status": "pulling"}
        time.sleep(3)

    ollama.events = silence
    assert "no answer" in pull_model.pull(ollama.url, "m", 0.4)


def test_pull_reports_errors(ollama):
    ollama.events = lambda: [{"error": "pull model manifest: file does not exist"}]
    assert "does not exist" in pull_model.pull(ollama.url, "m", 5)
    ollama.events = lambda: [{"status": "pulling"}]
    assert "ended early" in pull_model.pull(ollama.url, "m", 5)
    assert pull_model.pull("http://127.0.0.1:1", "m", 5) is not None
