"""Download an Ollama model through its API, and give up if it stalls.

Usage: python scripts/pull_model.py http://localhost:11434 llama3.1:8b

`ollama pull` can wait forever on a dead connection. This exits 1 when nothing
has moved for PULL_STALL_SECONDS (default 300, long enough for the silent
checksum step at the end on a slow drive). Slow downloads that keep moving are
never cut off. Ollama keeps what arrived, so running it again continues.
"""
from __future__ import annotations

import http.client
import json
import os
import sys
import threading
import time
import urllib.request


def _stalled(seconds: float) -> str:
    return f"no progress for {seconds:.0f} seconds"


class _Pull(threading.Thread):
    """Reads Ollama's progress lines, noting when one last showed progress."""

    def __init__(self, base_url: str, model: str, stall_seconds: float) -> None:
        super().__init__(daemon=True)  # a stuck read must not keep us running
        self._request = urllib.request.Request(
            f"{base_url.rstrip('/')}/api/pull",
            data=json.dumps({"model": model, "stream": True}).encode(),
            headers={"Content-Type": "application/json"},
        )
        self._timeout = stall_seconds
        self.last_change = time.monotonic()
        self.given_up = False
        self.problem: str | None = None

    def run(self) -> None:
        try:
            self.problem = self._read()
        except TimeoutError:  # the same limit, noticed here first
            self.problem = _stalled(self._timeout)
        except (OSError, ValueError, http.client.HTTPException) as exc:
            reason = getattr(exc, "reason", None) or exc
            self.problem = str(reason) or type(exc).__name__

    def _read(self) -> str | None:
        last_progress: tuple[object, ...] = ()
        shown = ""
        with urllib.request.urlopen(self._request, timeout=self._timeout) as response:
            for line in response:
                if self.given_up:
                    return None
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("error"):
                    return str(event["error"])
                if event.get("status") == "success":
                    if shown:
                        print()
                    return None
                progress = (event.get("status"), event.get("completed"))
                if progress != last_progress:
                    last_progress, self.last_change = progress, time.monotonic()
                total, done = event.get("total") or 0, event.get("completed") or 0
                if total > 50_000_000:
                    text = f"  {100 * done / total:3.0f}% of {total / 1e9:.1f} GB"
                    if text != shown:
                        print(f"\r{text}", end="", flush=True)
                        shown = text
        return "the download ended early"


def pull(base_url: str, model: str, stall_seconds: float) -> str | None:
    """Return None on success, else the reason it failed.

    The clock runs here, not between reads: silence, blank lines, half a line
    and the same progress over and over all count as a stall.
    """
    reader = _Pull(base_url, model, stall_seconds)
    reader.start()
    while reader.is_alive():
        left = reader.last_change + stall_seconds - time.monotonic()
        if left <= 0:
            reader.given_up = True
            return _stalled(stall_seconds)
        reader.join(left)
    return reader.problem


def main() -> int:
    stall_seconds = float(os.environ.get("PULL_STALL_SECONDS", "300"))
    problem = pull(sys.argv[1], sys.argv[2], stall_seconds)
    if problem:
        print(f"\n  Download stopped: {problem}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
