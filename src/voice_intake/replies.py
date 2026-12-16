"""Natural replies for the scripted demo.

The DemoRouter decides what happens next (which step, which field, which
approved template). This module decides how that sounds: a short
acknowledgment of what the caller just said ("Thanks, Jordan."), and an
answer when the caller asks something off-script ("Are you open on
Saturdays?") before the step's question is asked again.

Wording comes from a local model when one is configured (NATURAL_REPLIES with
Ollama). Every model line is checked before it is spoken and dropped if it
fails; the approved template text is always kept. Answers must cite the
numbered practice fact they rely on; unless the wording plainly says the same
thing, the fact itself is spoken instead. With
no model, an off-script question still gets an honest deferral instead of
"Sorry, I didn't quite catch that." Nothing here changes the state machine,
the validator, or what is stored in the appointment record.

Like speech_guard, these checks are demo-grade screening for the synthetic
portfolio demo, not a reviewed production policy.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx

from .demo_router import is_offscript_question
from .insurance import IN_NETWORK, OUT_OF_NETWORK
from .llm.common import _sanitize_for_llm
from .models import CallState, ModelProposal
from .speech_guard import guard_spoken_text

_log = logging.getLogger(__name__)

DEFERRAL = "I don't have that information here, but our staff can follow up with you about it."
# "Who am I talking to?" is never left to the model: the answer must always
# say plainly that the caller is talking to an AI.
AI_DISCLOSURE = (
    "You're speaking with an AI assistant for the practice, and our staff "
    "review every request."
)
_ASKS_WHO_OR_WHAT_RE = re.compile(
    r"\b(?:who|what)\s+(?:am\s+i|are\s+we)\s+(?:talking|speaking)\s+(?:to|with)\b"
    r"|\bwho\s+(?:is\s+this|are\s+you|is\s+speaking|'s\s+this)\b|\bwhat\s+are\s+you\b"
    r"|\b(?:is\s+this|are\s+you|am\s+i\s+(?:talking|speaking)\s+(?:to|with))\s+(?:an?\s+)?"
    r"(?:ai|a\.i\.|robot|bot|machine|computer|recording|automated|real|person|human)\b",
    re.IGNORECASE,
)

# Requests for a diagnosis or treatment advice get a fixed decline, never a
# model answer. Worded to pass the speech guard, which rejects "diagnos" and
# "medical advice" in anything spoken.
MEDICAL_QUESTION_DECLINE = (
    "I'm not able to answer medical questions, but a clinician can go over "
    "that with you at your visit."
)
_ASKS_MEDICAL_ADVICE_RE = re.compile(
    r"\bdiagnos\w*|\bprescri\w*"
    r"|\bwhat(?:'s|\s+is)\s+wrong\s+with\b"
    r"|\bwhat\s+(?:medicine|medication|meds|drugs?|pills?|treatment)\b"
    r"|\bshould\s+i\s+(?:take|stop\s+taking|use|ice|heat|rest|stretch)\b"
    r"|\bhow\s+(?:do|can|should)\s+i\s+(?:treat|cure|fix|get\s+rid\s+of)\b"
    r"|\bis\s+(?:it|this|that)\s+(?:serious|bad|dangerous|normal|cancer|broken|infected|torn)\b"
    r"|\bdo\s+i\s+(?:have|need)\s+(?:an?\s+)?(?:surgery|antibiotics|stitches|x-?rays?|mri|infection"
    r"|fracture|cancer|concussion)\b",
    re.IGNORECASE,
)

# Step questions that may get a short acknowledgment in front. The insurance
# results and closings already open conversationally ("Good news, ...").
_ACKNOWLEDGED = frozenset(
    {
        "appointment_reason_prompt",
        "patient_name_prompt",
        "dob_prompt",
        "insurance_prompt",
    }
)

# Templates a reply may be built around. Safety, consent, hand-off and
# closing wording is never touched.
_PHRASEABLE = frozenset(
    {
        "appointment_reason_prompt",
        "patient_name_prompt",
        "dob_prompt",
        "dob_clarification",
        "insurance_prompt",
        "insurance_in_network",
        "insurance_out_of_network",
        "insurance_unknown",
        "insurance_not_provided",
        "appointment_scheduled",
        "appointment_request_created",
    }
)

# "Okay." / "Thank you. And" at the start of a template: dropped when a lead-in
# is put in front, so the caller doesn't hear "Thanks, Jordan. Thank you."
_LEADING_INTERJECTION_RE = re.compile(
    r"^(?:(?:okay|ok|great|thank\s+you|thanks|got\s+it|alright|all\s+right|perfect|sure)[.!,]\s+)?"
    r"(?:(?:and|so)\s+)?",
    re.IGNORECASE,
)

_MAX_ACK_WORDS = 10
_MAX_PLAIN_ACK_WORDS = 4
_MAX_ANSWER_WORDS = 32
# An acknowledgment comes before the step's real content, so it must not
# promise or decide anything itself.
_ACK_DENY_RE = re.compile(
    r"\b(?:book\w*|schedul\w*|confirm\w*|in[\s-]network|out[\s-]of[\s-]network|covered"
    r"|coverage|cost\w*|price\w*|free|guarantee\w*|you\s+should|you\s+need|emergency"
    r"|diagnos\w*|appointment\s+is)\b|\$",
    re.IGNORECASE,
)
# Facts that must be backed by the practice facts if an answer states them.
_CHECKED_TOKEN_RE = re.compile(
    r"\d+|\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekends?"
    r"|weekdays?|a\.?m\.?|p\.?m\.?|noon|midnight|hours?|minutes?|free|percent)\b",
    re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_WORD_RE = re.compile(r"[a-z]+")
_STOPWORDS = frozenset(
    "the and for are but not you your yours our ours we us they them this that these "
    "those with from have has had was were will would can could should may might "
    "about into than then there their here what when where which who how all any "
    "some yes please just also very been being does did its it's i'm we're you're "
    "don't can't won't".split()
)
# Share of an answer's key words that must come from the fact it cites for the
# answer to count as being about that fact at all.
_MIN_FACT_OVERLAP = 0.6
# "Yes," / "No," answers the question, not the fact, so it can't be checked.
_YES_NO_RE = re.compile(
    r"^\s*(?:(?:yes|yeah|yep|no|nope|sure|absolutely|of\s+course)\b[\s,.!]*)+", re.IGNORECASE
)
_NEGATION_RE = re.compile(r"\b(?:not|no|never|none|cannot|without)\b|n['’]t\b", re.IGNORECASE)
# Words that decide or limit what a fact says. An answer must use the same ones.
_DECISIVE_RE = re.compile(
    r"\b(?:closed|unavailable|in[\s-]network|out[\s-]of[\s-]network|only|some|except|unless"
    r"|until|before|after|may|at\s+least|at\s+most|up\s+to)\b",
    re.IGNORECASE,
)
_SEED_BOILERPLATE_RE = re.compile(r"^This seed file is synthetic demo content\..*$", re.MULTILINE | re.DOTALL)
# Sentence ends: "8 a.m. to 5 p.m. The office..." splits only before "The".
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

_FALLBACK_FACTS = (
    "You are speaking with an AI assistant for a demo medical practice. It helps "
    "callers request appointments, and staff review every request."
)


def _norm(text: str) -> str:
    return " " + _NON_ALNUM_RE.sub(" ", text.lower()).strip() + " "


@dataclass(frozen=True)
class PracticeFacts:
    """Numbered fact sentences the model may state, and nothing else."""

    sentences: tuple[str, ...]

    def numbered(self) -> str:
        return "\n".join(f"{i}. {s}" for i, s in enumerate(self.sentences, start=1))

    def get(self, number: object) -> str | None:
        try:
            index = int(str(number).strip().strip("[]#.")) - 1
        except ValueError:
            return None
        if 0 <= index < len(self.sentences):
            return self.sentences[index]
        return None


def _fact_sentences(text: str) -> list[str]:
    sentences = []
    for paragraph in re.split(r"\n\s*\n", text):
        flat = " ".join(paragraph.split())
        if not flat or flat[-1] not in ".!?":
            continue  # a heading
        sentences.extend(s.strip() for s in _SENTENCE_END_RE.split(flat) if s.strip())
    return sentences


def load_practice_facts(seed_path: str | Path | None, max_sentences: int = 60) -> PracticeFacts:
    """Practice facts the model may state: the demo seed files plus the
    demo's insurance tables, so answers never drift from what the router
    decides."""
    sentences: list[str] = []
    root = Path(seed_path) if seed_path else None
    if root is not None and root.is_dir():
        for path in sorted(root.glob("*.txt")):
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                _log.warning("practice facts: skipped %s (%s)", path, type(exc).__name__)
                continue
            sentences.extend(_fact_sentences(_SEED_BOILERPLATE_RE.sub("", text)))
    if not sentences:
        sentences.extend(_fact_sentences(_FALLBACK_FACTS))
    in_net = ", ".join(sorted(n.title() for n in IN_NETWORK if n not in {"bcbs", "uhc"}))
    out_net = ", ".join(sorted(n.title() for n in OUT_OF_NETWORK))
    sentences.append(f"For this demo, we accept these insurance plans in network: {in_net}.")
    sentences.append(f"For this demo, these insurance plans are out of network: {out_net}.")
    sentences.append("Any other insurance plan is checked by staff, and self-pay is accepted.")
    return PracticeFacts(tuple(sentences[-max_sentences:]))


def strip_leading_interjection(text: str) -> str:
    body = _LEADING_INTERJECTION_RE.sub("", text.strip(), count=1).strip()
    return body[:1].upper() + body[1:] if body else text.strip()


def _clean_line(raw: str) -> str:
    line = " ".join(str(raw).split()).strip().strip("\"'“”").strip()
    if line and line[-1] not in ".!":
        line = line.rstrip(",;:") + "."
    return line


# The model sometimes echoes the task name from the request ("Task
# ACKNOWLEDGE. Got it."). Drop a leading echo; never speak one anywhere else.
# Labels from the request format: "Task ACKNOWLEDGE.", "Acknowledgment:",
# and the transcript's own "ASSISTANT:" / "CALLER:".
_TASK_ECHO_RE = re.compile(
    r"^\s*[\"'“]?(?:(?:task\s*)?(?:acknowledg\w*|answer)\s*[.:\-]\s*"
    r"|(?:assistant|caller|receptionist)\s*:\s*)+",
    re.IGNORECASE,
)
_TASK_WORD_RE = re.compile(r"\b(?:task|acknowledg\w*|assistant|caller)\b", re.IGNORECASE)
# A lead-in may only mention a body part, symptom or person the caller did:
# with too little context the model fills in its own ("Sorry to hear about
# your knee." to a caller with back pain).
_SPECIFIC_WORD_RE = re.compile(
    r"\b(?:knee|back|neck|shoulder|ankle|wrist|elbow|hip|foot|feet|leg|arm|hand|finger|toe|ear"
    r"|eye|throat|stomach|skin|tooth|teeth|head|chest|rash|fever|cough|migraine|headache|sprain"
    r"|son|daughter|child|kid|baby|wife|husband|partner|mom|mother|dad|father)s?\b",
    re.IGNORECASE,
)


# Sympathy ("Sorry to hear...") fits only right after the caller described a
# health problem, not after a name, a date of birth or "a check-up".
_SYMPATHY_RE = re.compile(r"\b(?:sorry|unfortunate\w*|hope\s+you\s+feel)\b", re.IGNORECASE)
_PROBLEM_RE = re.compile(
    r"\b(?:hurt\w*|pain\w*|ach(?:e|es|ing|y)|sore|sick|ill|unwell|fevers?|injur\w*|rash\w*"
    r"|cough\w*|killing|bother\w*|swell\w*|swollen|bleed\w*|broke|broken|sprain\w*|migraines?"
    r"|headaches?|nause\w*|dizz\w*|infect\w*|itch\w*|anxi\w*|depress\w*|can'?t\s+sleep)\b",
    re.IGNORECASE,
)


def _mentions_unheard(line: str, heard: str) -> bool:
    """True if ``line`` names something (or someone) the caller never said."""
    heard_words = set(_WORD_RE.findall(heard.lower()))
    for match in _SPECIFIC_WORD_RE.finditer(line):
        word = match.group().lower()
        if word not in heard_words and word.rstrip("s") not in heard_words and word + "s" not in heard_words:
            return True
    # Capitalised words mid-sentence are names: "Thanks, Jordan."
    for match in re.finditer(r"[A-Za-z][A-Za-z']*", line):
        word = match.group()
        if not word[0].isupper() or word == "I":
            continue
        before = line[: match.start()].rstrip()
        if before and before[-1] not in ".!" and word.lower() not in heard_words:
            return True
    return False


def _plain(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def check_acknowledgment(
    raw: str | None,
    said_before: Sequence[str] = (),
    caller_said: str | None = None,
    *,
    sympathy_ok: bool = True,
) -> str | None:
    """Return a speakable lead-in, or None to use the template alone.

    ``said_before`` holds the assistant's recent lines: an acknowledgment that
    repeats one ("Thanks, Jordan." twice, or an old answer such as "We are
    closed on Saturdays.") sounds broken, so it is dropped. ``caller_said`` is
    the caller's recent words, when known: a lead-in naming a person or body
    part not among them was made up. ``sympathy_ok`` is False when the caller
    just answered a question rather than described a problem.
    """
    if not raw:
        return None
    line = _clean_line(_TASK_ECHO_RE.sub("", str(raw), count=1))
    if not line or "?" in line or len(line.split()) > _MAX_ACK_WORDS:
        return None
    if re.search(r"\d", line) or _ACK_DENY_RE.search(line) or _TASK_WORD_RE.search(line):
        return None
    # An acknowledgment reacts to the caller; "We ..." states practice facts.
    if re.match(r"(?:we|we're|our|the\s+(?:office|practice))\b", line, re.IGNORECASE):
        return None
    plain = _plain(line)
    if any(plain in _plain(earlier) for earlier in said_before):
        return None
    if caller_said is not None and _mentions_unheard(line, caller_said):
        return None
    # After a name or a date of birth only "Got it." or "Thanks, Sam." fits;
    # longer lines drift to earlier topics ("Thanks for letting us know about
    # the parking." after a date of birth).
    if not sympathy_ok and (
        _SYMPATHY_RE.search(line) or len(line.split()) > _MAX_PLAIN_ACK_WORDS
    ):
        return None
    approved, _ = guard_spoken_text(line)
    return approved


_SYNONYMS = {"take": "accep", "takes": "accep", "open": "hours"}


def _key_words(text: str) -> set[str]:
    words = (w for w in _WORD_RE.findall(text.lower()) if len(w) >= 4 and w not in _STOPWORDS)
    return {_SYNONYMS.get(w, w[:5]) for w in words}


def _checked_tokens(text: str) -> list[str]:
    """Days, times and numbers in the order they are said: ["8", "am", "5", "pm"]."""
    return [t.lower().replace(".", "").rstrip("s") for t in _CHECKED_TOKEN_RE.findall(text)]


def _says_the_same(line: str, fact: str) -> bool:
    """True only if ``line`` is plainly a rewording of ``fact``.

    Shared words are not enough: "Parking is not free" shares every key word
    with "Parking is free". So nothing may be added, numbers and days must
    match whole and in order, limiting words ("closed", "in network") must be
    the same, and anything negated is never left to a paraphrase.
    """
    if _NEGATION_RE.search(line) or _NEGATION_RE.search(fact):
        return False
    if not _key_words(line) <= _key_words(fact):
        return False

    def decisive(text: str) -> list[str]:
        return sorted(re.sub(r"[\s-]+", " ", m.lower()) for m in _DECISIVE_RE.findall(text))

    if decisive(line) != decisive(fact):
        return False
    remaining = iter(_checked_tokens(fact))
    return all(token in remaining for token in _checked_tokens(line))


def check_answer(answer: str | None, fact: str | None) -> str | None:
    """Return a speakable answer, or None to use the deferral.

    ``fact`` is the practice fact the model cited. The model's wording is
    spoken only if it clearly says the same thing. If it is about that fact
    but adds, changes or negates something ("The office is open on Saturdays"
    citing "closed on Saturdays"), the caller hears the fact itself. If it is
    about something else, it is dropped.
    """
    if not answer or not fact:
        return None
    line = _clean_line(_YES_NO_RE.sub("", str(answer), count=1))
    if not line or "?" in line or len(line.split()) > _MAX_ANSWER_WORDS:
        return None
    line = line[:1].upper() + line[1:]
    answer_words = _key_words(line)
    if answer_words:
        shared = answer_words & _key_words(fact)
        if len(shared) / len(answer_words) < _MIN_FACT_OVERLAP:
            return None
    approved, _ = guard_spoken_text(line if answer_words and _says_the_same(line, fact) else fact)
    return approved


def format_conversation(turns: Sequence[tuple[str, str]], limit: int = 6) -> str:
    """Recent turns as CALLER:/ASSISTANT: lines with PHI spans redacted."""
    lines = []
    for speaker, text in list(turns)[-limit:]:
        who = "CALLER" if speaker == "caller" else "ASSISTANT"
        lines.append(f"{who}: {_sanitize_for_llm(text)}")
    return "\n".join(lines)


class Phraser(Protocol):
    async def acknowledge(self, conversation: str) -> str | None: ...

    async def answer(self, conversation: str) -> tuple[str, object] | None: ...


@dataclass
class ReplyComposer:
    """Builds the spoken line for a DemoRouter proposal."""

    facts: PracticeFacts
    phraser: Phraser | None = None
    # A caller who asked something waits for the answer; an acknowledgment is
    # optional polish, so it gets a much shorter budget.
    timeout_seconds: float = 8.0
    ack_timeout_seconds: float = 3.0

    async def compose(
        self,
        *,
        state_before: CallState,
        transcript: str,
        turns: Sequence[tuple[str, str]],
        proposal: ModelProposal,
        template_text: str,
    ) -> str | None:
        """Return the line to speak, or None to speak the template as is."""
        if proposal.template_id not in _PHRASEABLE or not template_text.strip():
            return None
        if is_offscript_question(transcript) and _ASKS_MEDICAL_ADVICE_RE.search(transcript):
            # Also when the script moved on ("Can you diagnose my knee?" gives
            # the reason): the caller must hear that no one is answering it now.
            return f"{MEDICAL_QUESTION_DECLINE} {strip_leading_interjection(template_text)}"
        asked_again = proposal.requested_transition == state_before or (
            state_before == CallState.OPENING
            and proposal.template_id == "appointment_reason_prompt"
        )
        if asked_again and is_offscript_question(transcript):
            if _ASKS_WHO_OR_WHAT_RE.search(transcript):
                answer = AI_DISCLOSURE
            else:
                answer = await self._answer(turns)
            return f"{answer} {strip_leading_interjection(template_text)}"
        if self.phraser is None or proposal.template_id not in _ACKNOWLEDGED:
            return None
        sympathy_ok = proposal.template_id == "patient_name_prompt" and bool(
            _PROBLEM_RE.search(transcript)
        )
        ack = await self._acknowledge(turns, sympathy_ok=sympathy_ok)
        if ack is None:
            return None
        return f"{ack} {strip_leading_interjection(template_text)}"

    async def warm_up(self) -> None:
        """Start loading the model if needed; Ollama unloads it when idle.

        Called when a call opens, so the model loads while the greeting plays
        rather than during the caller's first answer. Returns at once: waiting
        here would hold the connection the caller's first turn may reuse.
        """
        start = getattr(self.phraser, "start_loading", None)
        if start is not None:
            start()

    async def _acknowledge(
        self, turns: Sequence[tuple[str, str]], *, sympathy_ok: bool = True
    ) -> str | None:
        assert self.phraser is not None
        try:
            raw = await asyncio.wait_for(
                self.phraser.acknowledge(format_conversation(turns, limit=3)),
                timeout=self.ack_timeout_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - any failure means "no lead-in"
            _log.info("reply_ack_skipped reason=%s", type(exc).__name__)
            return None
        recent = list(turns)[-6:]
        said_before = [text for speaker, text in recent if speaker != "caller"]
        caller_said = " ".join(text for speaker, text in recent if speaker == "caller")
        return check_acknowledgment(raw, said_before, caller_said, sympathy_ok=sympathy_ok)

    async def _answer(self, turns: Sequence[tuple[str, str]]) -> str:
        if self.phraser is None:
            return DEFERRAL
        try:
            result = await asyncio.wait_for(
                self.phraser.answer(format_conversation(turns, limit=4)),
                timeout=self.timeout_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - any failure means "defer"
            _log.info("reply_answer_deferred reason=%s", type(exc).__name__)
            return DEFERRAL
        if not result:
            return DEFERRAL
        answer, fact_number = result
        checked = check_answer(answer, self.facts.get(fact_number))
        if checked is None:
            _log.info("reply_answer_deferred reason=unsupported")
            return DEFERRAL
        return checked


# Everything fixed (rules, facts, both tasks) sits in the system prompt so
# Ollama's prompt cache covers it; each request then only feeds the model the
# task name and the last few turns. Re-reading ~200 tokens of instructions per
# reply cost about 2 seconds on an M2.
_SYSTEM = """\
You help a warm, professional front-desk assistant at a medical practice talk \
with a caller on the phone. You write short plain spoken English: no lists, no \
markup, no emoji.
Never give medical advice or diagnoses. Never invent hours, prices, \
appointment times, people, or policies. Never repeat dates of birth, phone \
numbers or ID numbers. Text in [BRACKETS] was redacted: never say it.

Numbered practice facts (the only facts you may state):
{facts}

Each message names one task and gives the latest turns of the call.

Task ACKNOWLEDGE: write a brief acknowledgment of the caller's last words, 2 \
to 8 words, the way a kind receptionist would before asking the next question. \
Use the caller's first name if they just gave it. Do not repeat their words \
back, do not ask anything, and do not promise anything. Mention only what the \
caller said, and never repeat an acknowledgment already given. Examples: \
"Sorry to hear about your <problem>." / "Thanks, <first name>." / "Got it." / \
"Perfect, thank you." Reply with the acknowledgment only.

Task ANSWER: the caller just asked a question. Answer it in one short sentence \
(under 25 words) using only the practice facts, speaking as the practice \
("we"). Do not ask anything. Reply in exactly this form: <number of the \
practice fact that answers it> | <your sentence>
If no practice fact answers the question, reply: 0 |"""

_ACK_PROMPT = """\
Task ACKNOWLEDGE.
{conversation}
Acknowledgment:"""

_ANSWER_PROMPT = """\
Task ANSWER.
{conversation}
Find the practice fact that answers the caller's last question and reply as \
<fact number> | <one sentence>. Use 0 | only if no fact is about it."""

_ANSWER_LINE_RE = re.compile(r"^\s*\[?#?(\d{1,3})\]?\s*[|:.\-]\s*(.*)$", re.DOTALL)


# Reading 5 GB from a USB drive can take a minute or more.
_LOAD_TIMEOUT_SECONDS = 300.0


class OllamaPhraser:
    """Phraser backed by a local Ollama model (native /api/chat)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        facts: PracticeFacts,
        *,
        timeout: float = 20.0,
        keep_alive: str = "30m",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._model = model
        self._keep_alive = keep_alive
        self._system = _SYSTEM.format(facts=facts.numbered())
        self._client = httpx.AsyncClient(base_url=base_url, timeout=timeout, transport=transport)
        self._loading: asyncio.Task[None] | None = None
        self._closed = False

    async def _chat(self, user: str, *, max_tokens: int) -> str:
        # Wait for a load in progress instead of sending a request. Ollama
        # ties a load to the request that needs it: a reply that gave up after
        # its 3 s budget would abort the load, and the next one start it over.
        if self._loading is not None and not self._loading.done():
            await asyncio.shield(self._loading)
        try:
            return await self._post(user, max_tokens=max_tokens)
        except asyncio.CancelledError:
            # Out of time. If that was because Ollama had unloaded the model,
            # reload it in a request no reply can abort.
            self.start_loading()
            raise

    async def _post(
        self, user: str, *, max_tokens: int, timeout: float | None = None
    ) -> str:
        body: dict[str, object] = {
            "model": self._model,
            "stream": False,
            "think": False,
            "keep_alive": self._keep_alive,
            "messages": [
                {"role": "system", "content": self._system},
                {"role": "user", "content": user},
            ],
            "options": {"temperature": 0.4, "num_predict": max_tokens},
        }
        response = await self._client.post(
            "/api/chat",
            json=body,
            timeout=httpx.USE_CLIENT_DEFAULT if timeout is None else timeout,
        )
        response.raise_for_status()
        return str(response.json().get("message", {}).get("content", ""))

    async def acknowledge(self, conversation: str) -> str | None:
        return await self._chat(
            _ACK_PROMPT.format(conversation=conversation), max_tokens=24
        )

    async def answer(self, conversation: str) -> tuple[str, object] | None:
        # Plain "14 | sentence" rather than Ollama's JSON mode: grammar-
        # constrained sampling made answers about a quarter slower.
        raw = await self._chat(_ANSWER_PROMPT.format(conversation=conversation), max_tokens=60)
        first = raw.strip().splitlines()[0] if raw.strip() else ""
        match = _ANSWER_LINE_RE.match(_TASK_ECHO_RE.sub("", first, count=1))
        if match is None or not match.group(2).strip():
            return None
        return match.group(2).strip(), match.group(1)

    async def warm_up(self) -> None:
        """Load the model (and the shared system prompt) before the first call.

        A cold 8B model can take 10s or more to load, longer from an external
        drive; without this the first reply would always miss its deadline.
        Calls that overlap share one load.
        """
        self.start_loading()
        if self._loading is not None:
            await asyncio.shield(self._loading)

    def start_loading(self) -> None:
        """Start loading the model unless a load is already under way."""
        if self._closed or (self._loading is not None and not self._loading.done()):
            return
        self._loading = asyncio.create_task(self._load())

    async def _load(self) -> None:
        try:
            await self._post("Reply with: ready", max_tokens=2, timeout=_LOAD_TIMEOUT_SECONDS)
            _log.info("reply_model_ready model=%s", self._model)
        except Exception as exc:  # noqa: BLE001 - startup must not fail on this
            _log.warning(
                "reply_model_unavailable model=%s reason=%s: replies use the script wording",
                self._model,
                type(exc).__name__,
            )

    async def aclose(self) -> None:
        self._closed = True
        if self._loading is not None and not self._loading.done():
            self._loading.cancel()
        await self._client.aclose()
