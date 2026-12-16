from __future__ import annotations

import re
from datetime import datetime, timezone

from .models import FieldCandidate, NormalizationResult, NormalizedSegment, VerificationStatus, VoiceTurn


PHONE_RE = re.compile(r"(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?){2}\d{4}")
DIGIT_BLOCK_RE = re.compile(r"\b\d{6,20}\b")
# ── Dates of birth ────────────────────────────────────────────────────────────
# Callers say dates the way people talk ("March 4th, 1985", "the 4th of March
# 1985") and browser speech recognition writes them that way too, so numeric
# M/D/Y alone is not enough. Month-name forms require a 4-digit year so that
# "March 4" or "May 20 minutes" are never read as a date of birth.

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sept": 9, "sep": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}

_ORDINAL_DAY_WORDS: dict[str, int] = {
    word: n
    for n, word in enumerate(
        (
            "first", "second", "third", "fourth", "fifth", "sixth", "seventh",
            "eighth", "ninth", "tenth", "eleventh", "twelfth", "thirteenth",
            "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth",
            "nineteenth", "twentieth",
        ),
        start=1,
    )
}
for _n, _word in enumerate(("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth"), start=1):
    _ORDINAL_DAY_WORDS[f"twenty {_word}"] = 20 + _n
_ORDINAL_DAY_WORDS["thirtieth"] = 30
_ORDINAL_DAY_WORDS["thirty first"] = 31

_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DAY_WORD_ALT = "|".join(
    w.replace(" ", r"[\s-]") for w in sorted(_ORDINAL_DAY_WORDS, key=len, reverse=True)
)
_DAY = rf"(?:\d{{1,2}}(?:st|nd|rd|th)?|{_DAY_WORD_ALT})"

_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_NUMERIC_DATE_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4}|\d{2})\b")
_MONTH_FIRST_RE = re.compile(
    rf"\b({_MONTH_ALT})\.?\s+(?:the\s+)?({_DAY}),?\s+(?:of\s+)?(\d{{4}})\b", re.IGNORECASE
)
_DAY_FIRST_RE = re.compile(
    rf"\b(?:the\s+)?({_DAY})\s+(?:of\s+)?({_MONTH_ALT})\.?,?\s+(\d{{4}})\b", re.IGNORECASE
)

# Any date-of-birth-shaped span. Also used to redact DOBs at the LLM boundary
# (llm/common.py), so spoken-form dates are redacted like numeric ones.
DOB_RE = re.compile(
    "|".join(
        f"(?:{p.pattern})"
        for p in (_ISO_DATE_RE, _NUMERIC_DATE_RE, _MONTH_FIRST_RE, _DAY_FIRST_RE)
    ),
    re.IGNORECASE,
)


def _parse_day(token: str) -> int | None:
    token = token.lower().replace("-", " ")
    token = re.sub(r"\s+", " ", token).strip()
    if token in _ORDINAL_DAY_WORDS:
        return _ORDINAL_DAY_WORDS[token]
    digits = re.match(r"\d{1,2}", token)
    return int(digits.group(0)) if digits else None


def normalize_dob(raw: str) -> str | None:
    """Find a date of birth in ``raw`` and return it as ISO YYYY-MM-DD.

    Accepts the date anywhere in the text ("my birthday is 3/4/1985") in these
    forms: M/D/YY, M/D/YYYY (``/`` or ``-``), YYYY-MM-DD, "March 4, 1985",
    "March 4th 1985", "March fourth 1985", "4 March 1985", "the 4th of March
    1985". Numeric dates are read month-first (US order).

    Uses a current-year pivot for 2-digit years: years <= (current year % 100)
    are mapped to 20xx; years above the pivot are mapped to 19xx.

    Validates the parsed date through datetime() so calendar-impossible inputs
    (e.g. "2/31/01", "13/1/01", "2/30/2024") return None.

    Returns None on any parse failure.
    """
    for match in DOB_RE.finditer(raw):
        parsed = _parse_dob_span(match.group(0))
        if parsed is not None:
            return parsed
    return None


def _parse_dob_span(span: str) -> str | None:
    day: int | None
    if m := _ISO_DATE_RE.fullmatch(span):
        year_s, month, day = m.group(1), int(m.group(2)), int(m.group(3))
    elif m := _NUMERIC_DATE_RE.fullmatch(span):
        month, day, year_s = int(m.group(1)), int(m.group(2)), m.group(3)
    elif m := _MONTH_FIRST_RE.fullmatch(span):
        month, day, year_s = _MONTHS[m.group(1).lower()], _parse_day(m.group(2)), m.group(3)
    elif m := _DAY_FIRST_RE.fullmatch(span):
        day, month, year_s = _parse_day(m.group(1)), _MONTHS[m.group(2).lower()], m.group(3)
    else:
        return None
    if day is None:
        return None
    if len(year_s) == 2:
        pivot = datetime.now(timezone.utc).year % 100
        century = "20" if int(year_s) <= pivot else "19"
        year_s = f"{century}{year_s}"
    try:
        year = int(year_s)
    except ValueError:
        return None
    if not (1900 <= year <= 2100):
        return None
    try:
        parsed = datetime(year, month, day, tzinfo=timezone.utc)
    except ValueError:
        # Calendar-invalid (e.g. Feb 30, month=13, day=32)
        return None
    return parsed.strftime("%Y-%m-%d")


def normalize_turn(turn: VoiceTurn) -> NormalizationResult:
    segments: list[NormalizedSegment] = []
    for match in PHONE_RE.finditer(turn.transcript):
        digits = re.sub(r"\D", "", match.group(0))[-10:]
        segments.append(
            NormalizedSegment(
                field_type="callback_number",
                raw_span=match.group(0),
                normalized_value=digits,
                normalization_confidence=0.98,
            )
        )
    for match in DOB_RE.finditer(turn.transcript):
        # Route through normalize_dob so calendar-impossible dates (e.g.
        # "2/31/01") produce no DOB segment, matching the helper's behavior
        # used by DemoRouter.
        normalized = normalize_dob(match.group(0))
        if normalized is None:
            continue
        segments.append(
            NormalizedSegment(
                field_type="dob",
                raw_span=match.group(0),
                normalized_value=normalized,
                normalization_confidence=0.92,
            )
        )
    for match in DIGIT_BLOCK_RE.finditer(turn.transcript):
        digits = match.group(0)
        if len(digits) >= 8:
            segments.append(
                NormalizedSegment(
                    field_type="member_id",
                    raw_span=digits,
                    normalized_value=digits,
                    normalization_confidence=0.90,
                )
            )
    return NormalizationResult(
        turn_id=turn.turn_id,
        raw_transcript=turn.transcript,
        normalized_segments=segments,
    )


def extract_field_candidates(normalization: NormalizationResult) -> list[FieldCandidate]:
    candidates: list[FieldCandidate] = []
    for segment in normalization.normalized_segments:
        candidates.append(
            FieldCandidate(
                field_name=segment.field_type,
                candidate_value=segment.normalized_value,
                confidence=segment.normalization_confidence,
                verification_status=VerificationStatus.UNVERIFIED,
                source_turn_ids=[normalization.turn_id],
                sensitivity_class="phi",
            )
        )
    return candidates

