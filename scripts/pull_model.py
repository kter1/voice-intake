"""Download an Ollama model through its API, and give up if it stalls.

Usage: python scripts/pull_model.py http://localhost:11434 llama3.1:8b

`ollama pull` can wait forever on a dead connection. This exits 1 when nothing
has moved for PULL_STALL_SECONDS (default 300, long enough for the silent
checksum step at the end on a slow drive). Slow downloads that keep moving are
never cut off. Ollama keeps what arrived, so running it again continues.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request


def pull(base_url: str, model: str, stall_seconds: float) -> str | None:
    """Return None on success, else the reason it failed."""
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/pull",
        data=json.dumps({"model": model, "stream": True}).encode(),
        headers={"Content-Type": "application/json"},
    )
    last_progress: tuple[object, ...] = ()
    last_change = time.monotonic()
    shown = ""
    try:
        # The timeout covers silence; the check below covers an Ollama that
        # keeps repeating the same progress line.
        with urllib.request.urlopen(request, timeout=stall_seconds) as response:
            for line in response:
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
                    last_progress, last_change = progress, time.monotonic()
                elif time.monotonic() - last_change > stall_seconds:
                    return f"no progress for {stall_seconds:.0f} seconds"
                total, done = event.get("total") or 0, event.get("completed") or 0
                if total > 50_000_000:
                    text = f"  {100 * done / total:3.0f}% of {total / 1e9:.1f} GB"
                    if text != shown:
                        print(f"\r{text}", end="", flush=True)
                        shown = text
    except TimeoutError:
        return f"no answer for {stall_seconds:.0f} seconds"
    except (OSError, ValueError) as exc:
        reason = getattr(exc, "reason", None) or exc
        return str(reason) or type(exc).__name__
    return "the download ended early"


def main() -> int:
    stall_seconds = float(os.environ.get("PULL_STALL_SECONDS", "300"))
    problem = pull(sys.argv[1], sys.argv[2], stall_seconds)
    if problem:
        print(f"\n  Download stopped: {problem}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
