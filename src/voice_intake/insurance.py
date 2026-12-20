"""Deterministic mock insurance network checker for the public scheduling demo.

These sets are intentionally small and illustrative - this is not a real payer
directory.  The demo discloses that network status is mock ("for this demo").
"""
from __future__ import annotations

import re

from .models import InsuranceNetworkStatus

# Canonical lowercase names that are in-network for the demo
IN_NETWORK: frozenset[str] = frozenset(
    {
        "aetna",
        "blue cross",
        "blue shield",
        "blue cross blue shield",
        "bcbs",
        "cigna",
        "united healthcare",
        "uhc",
    }
)

# Canonical lowercase names that are out-of-network for the demo
OUT_OF_NETWORK: frozenset[str] = frozenset({"kaiser", "oscar", "ambetter"})

# Expressions indicating the caller has no insurance / will self-pay.
# Entries must be in POST-normalization form: _normalize() strips punctuation
# (including hyphens), so "self-pay" → "selfpay" before the set lookup.
SELF_PAY: frozenset[str] = frozenset(
    {"none", "self pay", "selfpay", "no insurance", "uninsured"}
)

_STRIP_RE = re.compile(r"[^\w\s]")  # strip punctuation except spaces/word chars
_DISPLAY_SAFE_RE = re.compile(r"[^A-Za-z0-9 \-&'.]")


def _normalize(raw: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    stripped = _STRIP_RE.sub("", raw.lower()).strip()
    return " ".join(stripped.split())


def _safe_unknown_display(raw: str) -> str:
    safe = _DISPLAY_SAFE_RE.sub("", raw.strip())
    safe = " ".join(safe.split())
    return safe.title() if safe else "Unknown"


# How callers say it: "I have Aetna", "it's Cigna", "my insurance is Kaiser",
# "I'm on United Healthcare", "we've got Oscar". Stripped before matching so
# the exact-match tables still decide the status.
_LEAD_IN_RE = re.compile(
    r"^(?:(?:um|uh|yes|yeah|sure|ok|okay|so|well)\s+)*"
    r"(?:(?:i|we)\s+(?:have|use|got|ve\s+got|have\s+got)|(?:i|we)ve\s+got|its|it\s+is"
    r"|im\s+on|i\s+am\s+on|were\s+on|we\s+are\s+on|i\s+go\s+through|through"
    r"|(?:my|our)\s+(?:insurance|insurance\s+company|plan|carrier)(?:\s+is)?)\s+",
)
_TRAILING_RE = re.compile(r"\s+(?:insurance|please|thanks|thank\s+you)$")

# "I don't have insurance", "I'll pay out of pocket", "I have no insurance".
_NO_INSURANCE_RE = re.compile(
    r"\b(?:(?:dont|do\s+not|doesnt)\s+have(?:\s+any)?|no|without(?:\s+any)?)\s+insurance\b"
    r"|\bout\s+of\s+pocket\b|\bself\s?pay\b|\buninsured\b"
)

_KNOWN_CARRIERS = sorted(IN_NETWORK | OUT_OF_NETWORK, key=len, reverse=True)


def find_known_carrier(raw: str) -> str | None:
    """Return the first known demo carrier named anywhere in ``raw``.

    Used for questions such as "Do you take Aetna?", where the caller is
    really giving an answer. Longest names win ("blue cross blue shield"
    over "blue cross").
    """
    norm = f" {_normalize(raw)} "
    for name in _KNOWN_CARRIERS:
        if f" {name} " in norm:
            return name
    return None


def _strip_lead_in(norm: str) -> str:
    stripped = _LEAD_IN_RE.sub("", norm, count=1)
    stripped = _TRAILING_RE.sub("", stripped).strip()
    return stripped or norm


def check_network_status(raw: str) -> tuple[InsuranceNetworkStatus, str]:
    """Return (network_status, display_name) for a raw insurance string.

    Display name is the raw value title-cased when unknown, or the canonical
    form for known entries.  Self-pay / no-insurance returns NOT_PROVIDED with
    display name "self-pay".
    """
    full = _normalize(raw)
    norm = _strip_lead_in(full)
    if norm != full:
        # Display the plan, not the lead-in: "I have FooCare" -> "Foocare".
        raw = norm

    if full in SELF_PAY or norm in SELF_PAY or _NO_INSURANCE_RE.search(full):
        return InsuranceNetworkStatus.NOT_PROVIDED, "self-pay"

    if norm in IN_NETWORK:
        # Return title-cased canonical form (e.g. "Aetna", "Blue Cross")
        display = " ".join(w.capitalize() for w in norm.split())
        return InsuranceNetworkStatus.IN_NETWORK, display

    if norm in OUT_OF_NETWORK:
        display = " ".join(w.capitalize() for w in norm.split())
        return InsuranceNetworkStatus.OUT_OF_NETWORK, display

    # Unknown: preserve caller wording where possible, but keep template-safe chars.
    display = _safe_unknown_display(raw)
    return InsuranceNetworkStatus.UNKNOWN, display
