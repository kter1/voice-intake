"""The dashboard renders template text from its own copy of the template
content (TEMPLATE_CONTENT in DemoPage.tsx). Keep that copy identical to the
backend's approved bundle, so the words shown and spoken in the demo are
exactly the words the validator approved."""
from __future__ import annotations

import json
import re
from pathlib import Path

from voice_intake.templates import DEFAULT_TEMPLATE_BUNDLE

DEMO_PAGE = Path("dashboard/src/pages/DemoPage.tsx")
_ENTRY_RE = re.compile(r'^ {2}(\w+):\s*((?:"(?:[^"\\]|\\.)*"\s*\+?\s*)+),', re.M)
_STRING_RE = re.compile(r'"(?:[^"\\]|\\.)*"')


def _frontend_templates() -> dict[str, str]:
    text = DEMO_PAGE.read_text(encoding="utf-8")
    start = text.index("export const TEMPLATE_CONTENT")
    block = text[text.index("{", start) + 1 : text.index("\n};\n", start)]
    block = re.sub(r"^\s*//.*$", "", block, flags=re.M)
    return {
        m.group(1): "".join(json.loads(lit) for lit in _STRING_RE.findall(m.group(2)))
        for m in _ENTRY_RE.finditer(block)
    }


def test_frontend_template_copy_matches_backend_bundle():
    backend = {tid: t.content for tid, t in DEFAULT_TEMPLATE_BUNDLE.templates.items()}
    frontend = _frontend_templates()

    assert set(frontend) == set(backend)
    mismatched = {tid for tid in backend if frontend[tid] != backend[tid]}
    assert not mismatched, f"DemoPage.tsx TEMPLATE_CONTENT differs from templates.py for: {sorted(mismatched)}"
