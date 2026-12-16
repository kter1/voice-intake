"""Reply composer: natural wording around the scripted demo's steps."""
from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest

from voice_intake.models import CallState, ModelProposal
from voice_intake.replies import (
    AI_DISCLOSURE,
    DEFERRAL,
    MEDICAL_QUESTION_DECLINE,
    OllamaPhraser,
    PracticeFacts,
    ReplyComposer,
    check_acknowledgment,
    check_answer,
    format_conversation,
    load_practice_facts,
    strip_leading_interjection,
)
from voice_intake.speech_guard import guard_spoken_text
from voice_intake.templates import DEFAULT_TEMPLATE_BUNDLE

FACTS = PracticeFacts(
    (
        "Office hours are Monday through Friday, 8 a.m. to 5 p.m.",
        "The office is closed on Saturdays, Sundays, and major holidays.",
        "To cancel or reschedule, please give at least 24 hours of notice.",
        "Parking is free in the lot next to the building.",
    )
)


def _template(template_id: str) -> str:
    return DEFAULT_TEMPLATE_BUNDLE.template_for(template_id).content


def _proposal(template_id: str, transition: CallState) -> ModelProposal:
    return ModelProposal(
        proposal_id="p1",
        source_turn_id="t1",
        template_id=template_id,
        variables={},
        requested_transition=transition,
        model_version="demo-router",
    )


class FakePhraser:
    def __init__(self, ack=None, answer=None, delay: float = 0.0, error: Exception | None = None):
        self.ack, self.answer_result, self.delay, self.error = ack, answer, delay, error
        self.conversations: list[str] = []

    async def _wait(self, conversation: str):
        self.conversations.append(conversation)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error

    async def acknowledge(self, conversation: str):
        await self._wait(conversation)
        return self.ack

    async def answer(self, conversation: str):
        await self._wait(conversation)
        return self.answer_result


def _compose(composer: ReplyComposer, *, state, transcript, template_id, transition, turns=None):
    return asyncio.run(
        composer.compose(
            state_before=state,
            transcript=transcript,
            turns=turns or [("caller", transcript)],
            proposal=_proposal(template_id, transition),
            template_text=_template(template_id),
        )
    )


# ── Wording helpers ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "template_id, expected",
    [
        ("patient_name_prompt", "Could I get your full name, please?"),
        ("dob_prompt", "What's your date of birth?"),
        ("insurance_prompt", "Which insurance will you be using for this visit?"),
        ("appointment_reason_prompt", "What brings you in today?"),
    ],
)
def test_leading_interjection_is_dropped_before_a_lead_in(template_id, expected):
    assert strip_leading_interjection(_template(template_id)) == expected


@pytest.mark.parametrize("ack", ["Thanks, Jordan.", "Sorry to hear about your knee", "Got it."])
def test_acknowledgments_that_are_short_and_neutral_pass(ack):
    assert check_acknowledgment(ack) is not None


@pytest.mark.parametrize(
    "ack",
    [
        "What seems to be the problem?",  # asks something
        "Thanks, I have you down for 3 pm.",  # digits, a promise
        "Great, I've booked that for you.",  # promises the booking
        "Aetna is in network, so you're covered.",  # insurance claim
        "You should rest that knee.",  # advice
        "Thank you so much for sharing all of that with me today, Jordan.",  # too long
        "<break/> Okay.",  # markup
    ],
)
def test_acknowledgments_that_claim_or_ask_anything_are_dropped(ack):
    assert check_acknowledgment(ack) is None


@pytest.mark.parametrize(
    "ack",
    ["We are closed on Saturdays.", "Our office is happy to help.", "The office can do that."],
)
def test_acknowledgments_that_speak_for_the_practice_are_dropped(ack):
    assert check_acknowledgment(ack) is None


@pytest.mark.parametrize(
    "raw, spoken",
    [
        ("Task ACKNOWLEDGE. Got it.", "Got it."),
        ("Acknowledgment: Thanks, Jordan.", "Thanks, Jordan."),
        ("Got it, task done.", None),
        ("I acknowledge that.", None),
    ],
)
def test_echoed_task_names_are_never_spoken(raw, spoken):
    assert check_acknowledgment(raw) == spoken


@pytest.mark.parametrize(
    "ack, caller_said, spoken",
    [
        ("ASSISTANT: Thanks, Sam.", "Sam Rivera", "Thanks, Sam."),
        ("Sorry to hear about your knee.", "My back has been killing me", None),
        ("Sorry to hear about your back.", "My back has been killing me", "Sorry to hear about your back."),
        ("Sorry to hear about your knees.", "both my knee caps hurt", "Sorry to hear about your knees."),
        ("Thanks, Jordan.", "Sam Rivera", None),
        ("Thanks, Sam.", "Sam Rivera", "Thanks, Sam."),
        ("Got it. Thanks for that.", "July 4th 1990", "Got it. Thanks for that."),
        ("Sorry your son is unwell.", "I have a fever", None),
    ],
)
def test_acknowledgment_mentions_only_what_the_caller_said(ack, caller_said, spoken):
    assert check_acknowledgment(ack, caller_said=caller_said) == spoken


@pytest.mark.parametrize(
    "transcript, template_id, transition, expected",
    [
        ("My back has been killing me", "patient_name_prompt", CallState.IDENTITY_CAPTURE, True),
        ("I need a check-up", "patient_name_prompt", CallState.IDENTITY_CAPTURE, False),
        ("July 4th 1990", "insurance_prompt", CallState.INSURANCE, False),
        ("Sam Rivera", "dob_prompt", CallState.DEMOGRAPHICS, False),
    ],
)
def test_sympathy_only_follows_a_described_problem(transcript, template_id, transition, expected):
    composer = ReplyComposer(facts=FACTS, phraser=FakePhraser(ack="Sorry to hear that."))
    spoken = _compose(
        composer,
        state=CallState.REASON_FOR_VISIT,
        transcript=transcript,
        template_id=template_id,
        transition=transition,
    )
    assert (spoken is not None and spoken.startswith("Sorry to hear that.")) is expected


@pytest.mark.parametrize(
    "ack, spoken",
    [
        ("Got it.", "Got it."),
        ("Perfect, thank you.", "Perfect, thank you."),
        ("Thanks for letting us know about the parking.", None),
    ],
)
def test_after_a_plain_answer_only_a_short_acknowledgment_fits(ack, spoken):
    said = "Is parking free? March 3rd 1985"
    assert check_acknowledgment(ack, caller_said=said, sympathy_ok=False) == spoken


def test_acknowledgment_that_repeats_an_earlier_line_is_dropped():
    said = ["We are closed on Saturdays. Could I get your full name, please?", "Thanks, Jordan. What's your date of birth?"]
    assert check_acknowledgment("Thanks, Jordan.", said) is None
    assert check_acknowledgment("thanks jordan", said) is None
    assert check_acknowledgment("Perfect, thank you.", said) == "Perfect, thank you."


def test_step_acknowledgment_is_not_a_repeat_of_the_last_reply():
    composer = ReplyComposer(facts=FACTS, phraser=FakePhraser(ack="Thanks, Jordan."))
    spoken = _compose(
        composer,
        state=CallState.DEMOGRAPHICS,
        transcript="March 3rd 1985",
        template_id="insurance_prompt",
        transition=CallState.INSURANCE,
        turns=[
            ("assistant", "Thanks, Jordan. What's your date of birth?"),
            ("caller", "March 3rd 1985"),
        ],
    )
    assert spoken is None  # the template alone, not "Thanks, Jordan." again


@pytest.mark.parametrize(
    "answer, fact",
    [
        ("We're closed on Saturdays.", 2),
        ("We're open Monday through Friday, 8 a.m. to 5 p.m.", 1),
        ("Please give us at least 24 hours of notice to cancel or reschedule.", 3),
    ],
)
def test_answers_backed_by_the_cited_fact_pass(answer, fact):
    assert check_answer(answer, FACTS.get(fact)) is not None


@pytest.mark.parametrize(
    "answer, fact",
    [
        ("Yes, we're open on Saturdays.", 2),  # contradicts the fact it cites
        ("We don't share prices over the phone.", 4),  # nothing to do with its fact
        ("We're open Saturdays.", 0),  # no fact
        ("We're open Saturdays.", 99),  # no such fact
        ("Do you want to reschedule?", 3),  # a question
    ],
)
def test_answers_not_backed_by_the_cited_fact_are_dropped(answer, fact):
    assert check_answer(answer, FACTS.get(fact)) is None


HOURS = "Office hours are Monday through Friday, 8 a.m. to 5 p.m."
VISIT = "A new-patient visit takes about 45 minutes."
WALK_IN = "Walk-in visits are not available, so please call to schedule a visit."
OUT = "For this demo, these insurance plans are out of network: Ambetter, Kaiser, Oscar."


@pytest.mark.parametrize(
    "answer, fact",
    [
        ("We're open Monday through Friday, 9 a.m. to 6 p.m.", HOURS),  # wrong hours
        ("We're open Monday through Friday, 5 a.m. to 8 p.m.", HOURS),  # right numbers, swapped
        ("The office is open on Saturdays, Sundays, and major holidays.", FACTS.get(2)),
        ("Parking is not free in the lot next to the building.", FACTS.get(4)),
        ("Parking isn't free in the lot next to the building.", FACTS.get(4)),
        ("Parking is free in any lot.", FACTS.get(4)),  # broader than the fact
        ("Parking is free.", FACTS.get(4)),  # leaves out where
        ("A visit takes about 45 minutes.", VISIT),  # leaves out which visit
        ("A new-patient visit takes about 4 minutes.", VISIT),  # "4" is inside "45"
        ("Walk-in visits are available.", WALK_IN),
        ("Yes, it is.", FACTS.get(4)),  # yes to what?
        ("We're closed on Saturdays.", FACTS.get(2)),  # true, but still not ours to reword
    ],
)
def test_the_caller_hears_the_fact_not_the_models_version_of_it(answer, fact):
    """Sharing the fact's words is not agreeing with it."""
    assert check_answer(answer, fact) == fact


@pytest.mark.parametrize(
    "answer, spoken",
    [
        ("Kaiser is out of network.", "For this demo, Kaiser is out of network."),
        ("Kaiser is in network.", "For this demo, Kaiser is out of network."),  # the list decides
        ("Kaiser and Oscar are out of network.", "For this demo, Kaiser and Oscar are out of network."),
        ("Those plans are out of network.", OUT),
    ],
)
def test_a_list_of_plans_is_cut_down_to_the_ones_asked_about(answer, spoken):
    assert check_answer(answer, OUT) == spoken
    assert guard_spoken_text(spoken)[0] == spoken


def test_every_shipped_fact_can_be_spoken_as_is():
    for fact in load_practice_facts("data/rag_seed/demo_practice").sentences:
        assert guard_spoken_text(fact)[0] == fact


def test_unreadable_facts_file_is_skipped(tmp_path):
    (tmp_path / "old.txt").write_bytes("Café hours vary.".encode("latin-1"))
    (tmp_path / "ok.txt").write_text("Parking is free.", encoding="utf-8")
    sentences = load_practice_facts(tmp_path).sentences
    assert "Parking is free." in sentences
    assert not any("hours vary" in s for s in sentences)


@pytest.mark.parametrize(
    "spoken_id",
    [
        "AB12345678", "W123 456 789", "123 456 789", "1 2 3 4 5 6 7", "1EG4-TE5-MK73",
        "AB12 CD34 EF56", "ab12 cd34", "1EG4 TE5 MK73", "ABC 123 DEF 456", "a b 1 2 c d 3 4",
    ],
)
def test_member_ids_never_reach_the_model(spoken_id):
    text = format_conversation([("caller", f"I need a checkup, my member ID is {spoken_id}")])
    assert text == "CALLER: I need a checkup, my member ID is [MEMBER_ID]"


@pytest.mark.parametrize("spoken_id", ["AB12 CD34 EF56", "1EG4 TE5 MK73", "XY98-76Z-54"])
def test_grouped_ids_are_caught_without_being_called_an_id(spoken_id):
    text = format_conversation([("caller", f"It says {spoken_id} on the card")])
    assert text == "CALLER: It says [MEMBER_ID] on the card"


@pytest.mark.parametrize(
    "said",
    [
        "I'm free after 3:30 on the 12th, room 204, and it has hurt for 10 days",
        "The 12th or 13th, between 10am and 11am, 10am 11am or 12pm 1pm",
        "I take 50mg 2 times a day and 100mg 1 time at night",
        "It's the C5 C6 C7 T1 area, and I had a B12 shot 2 weeks ago",
        "My number one problem is my knee, a group of 4 of us played",
        "Is there an ID I need to bring, and what is the policy on being 15 minutes late?",
        "I'm a member of a gym and I hurt 2 fingers",
    ],
)
def test_redaction_leaves_ordinary_numbers_alone(said):
    assert format_conversation([("caller", said)]) == f"CALLER: {said}"


def test_conversation_sent_to_the_model_has_phi_redacted():
    text = format_conversation([("ai", "And what's your date of birth?"), ("caller", "March 4th, 1985")])
    assert "1985" not in text
    assert "CALLER: [DOB]" in text
    assert text.startswith("ASSISTANT: ")


def test_practice_facts_include_seed_files_and_the_insurance_tables():
    facts = load_practice_facts("data/rag_seed/demo_practice")
    text = facts.numbered()
    assert "Office hours are Monday through Friday" in text
    assert "Aetna" in text and "Kaiser" in text
    assert "synthetic demo content" not in text  # seed boilerplate is dropped
    assert all(s.endswith((".", "!", "?")) for s in facts.sentences)


def test_practice_facts_without_a_seed_folder_still_disclose_the_ai():
    assert "AI assistant" in load_practice_facts(None).numbered()


# ── Composer ─────────────────────────────────────────────────────────────────


def test_step_gets_a_checked_acknowledgment_in_front():
    composer = ReplyComposer(facts=FACTS, phraser=FakePhraser(ack="Thanks, Jordan."))
    spoken = _compose(
        composer,
        state=CallState.IDENTITY_CAPTURE,
        transcript="Sure, it's Jordan Rivera",
        template_id="dob_prompt",
        transition=CallState.DEMOGRAPHICS,
    )
    assert spoken == "Thanks, Jordan. What's your date of birth?"


def test_rejected_acknowledgment_leaves_the_template_alone():
    composer = ReplyComposer(facts=FACTS, phraser=FakePhraser(ack="You should ice it."))
    spoken = _compose(
        composer,
        state=CallState.REASON_FOR_VISIT,
        transcript="my knee hurts",
        template_id="patient_name_prompt",
        transition=CallState.IDENTITY_CAPTURE,
    )
    assert spoken is None


def test_off_script_question_is_answered_then_the_step_asked_again():
    composer = ReplyComposer(
        facts=FACTS, phraser=FakePhraser(answer=("We're closed on Saturdays.", "2"))
    )
    spoken = _compose(
        composer,
        state=CallState.DEMOGRAPHICS,
        transcript="Are you open on Saturdays?",
        template_id="dob_prompt",
        transition=CallState.DEMOGRAPHICS,
    )
    assert spoken == (
        "The office is closed on Saturdays, Sundays, and major holidays. What's your date of birth?"
    )


def test_unsupported_answer_becomes_an_honest_deferral():
    composer = ReplyComposer(
        facts=FACTS, phraser=FakePhraser(answer=("Yes, we're open on Saturdays.", "2"))
    )
    spoken = _compose(
        composer,
        state=CallState.DEMOGRAPHICS,
        transcript="Are you open on Saturdays?",
        template_id="dob_prompt",
        transition=CallState.DEMOGRAPHICS,
    )
    assert spoken == f"{DEFERRAL} What's your date of birth?"


def test_without_a_model_questions_still_get_a_deferral_and_steps_stay_scripted():
    composer = ReplyComposer(facts=FACTS)
    question = _compose(
        composer,
        state=CallState.INSURANCE,
        transcript="Do you take walk-ins?",
        template_id="insurance_prompt",
        transition=CallState.INSURANCE,
    )
    assert question == f"{DEFERRAL} Which insurance will you be using for this visit?"
    step = _compose(
        composer,
        state=CallState.IDENTITY_CAPTURE,
        transcript="Jordan Rivera",
        template_id="dob_prompt",
        transition=CallState.DEMOGRAPHICS,
    )
    assert step is None


@pytest.mark.parametrize("question", ["Who am I talking to?", "Hey there, is this a robot?"])
def test_who_am_i_talking_to_always_gets_the_fixed_ai_disclosure(question):
    phraser = FakePhraser(answer=("You're speaking with our office.", "1"))
    composer = ReplyComposer(facts=FACTS, phraser=phraser)
    spoken = _compose(
        composer,
        state=CallState.OPENING,
        transcript=question,
        template_id="appointment_reason_prompt",
        transition=CallState.REASON_FOR_VISIT,
    )
    assert spoken == f"{AI_DISCLOSURE} What brings you in today?"
    assert phraser.conversations == []  # never left to the model


def test_medical_question_decline_passes_the_speech_guard():
    assert guard_spoken_text(MEDICAL_QUESTION_DECLINE) == (MEDICAL_QUESTION_DECLINE, "accepted")


def test_medical_question_is_declined_even_when_the_script_moved_on():
    """"Can you diagnose my knee pain?" gives the reason, so the next step is
    the name; the caller still hears that the question isn't being answered."""
    phraser = FakePhraser(ack="Sorry about your knee.", answer=("It sounds like a sprain.", "1"))
    composer = ReplyComposer(facts=FACTS, phraser=phraser)
    spoken = _compose(
        composer,
        state=CallState.OPENING,
        transcript="Can you diagnose my knee pain?",
        template_id="patient_name_prompt",
        transition=CallState.IDENTITY_CAPTURE,
    )
    assert spoken == (
        f"{MEDICAL_QUESTION_DECLINE} {strip_leading_interjection(_template('patient_name_prompt'))}"
    )
    assert phraser.conversations == []  # never left to the model


@pytest.mark.parametrize(
    "question",
    [
        "Is it serious?",
        "What's wrong with my knee?",
        "Should I take ibuprofen for it?",
        "What medication should I use?",
        "Do I need an x-ray?",
        "How do I treat a sprain?",
    ],
)
def test_medical_questions_at_a_step_get_the_fixed_decline(question):
    phraser = FakePhraser(answer=("Rest and ice should help.", "1"))
    spoken = _compose(
        ReplyComposer(facts=FACTS, phraser=phraser),
        state=CallState.IDENTITY_CAPTURE,
        transcript=question,
        template_id="patient_name_prompt",
        transition=CallState.IDENTITY_CAPTURE,
    )
    assert spoken.startswith(MEDICAL_QUESTION_DECLINE)
    assert phraser.conversations == []


@pytest.mark.parametrize(
    "question",
    ["Do you take Aetna?", "What time do you open?", "Should I bring my insurance card?"],
)
def test_ordinary_questions_still_go_to_the_model(question):
    phraser = FakePhraser(answer=("Parking is free in the lot next to the building.", "4"))
    spoken = _compose(
        ReplyComposer(facts=FACTS, phraser=phraser),
        state=CallState.IDENTITY_CAPTURE,
        transcript=question,
        template_id="patient_name_prompt",
        transition=CallState.IDENTITY_CAPTURE,
    )
    assert not spoken.startswith(MEDICAL_QUESTION_DECLINE)
    assert len(phraser.conversations) == 1


class WarmablePhraser(FakePhraser):
    warmed = 0

    def start_loading(self) -> None:
        self.warmed += 1


def test_warm_up_reloads_the_model_and_is_a_no_op_without_one():
    phraser = WarmablePhraser()
    asyncio.run(ReplyComposer(facts=FACTS, phraser=phraser).warm_up())
    assert phraser.warmed == 1
    asyncio.run(ReplyComposer(facts=FACTS).warm_up())  # no model
    asyncio.run(ReplyComposer(facts=FACTS, phraser=FakePhraser()).warm_up())  # no warm_up


def test_slow_model_falls_back_in_time():
    composer = ReplyComposer(
        facts=FACTS,
        phraser=FakePhraser(ack="Thanks.", answer=("We're closed on Saturdays.", "2"), delay=1.0),
        timeout_seconds=0.05,
        ack_timeout_seconds=0.05,
    )
    ack = _compose(
        composer,
        state=CallState.IDENTITY_CAPTURE,
        transcript="Jordan Rivera",
        template_id="dob_prompt",
        transition=CallState.DEMOGRAPHICS,
    )
    assert ack is None
    answer = _compose(
        composer,
        state=CallState.DEMOGRAPHICS,
        transcript="Are you open on Saturdays?",
        template_id="dob_prompt",
        transition=CallState.DEMOGRAPHICS,
    )
    assert answer == f"{DEFERRAL} What's your date of birth?"


def test_model_errors_fall_back():
    composer = ReplyComposer(facts=FACTS, phraser=FakePhraser(error=httpx.ConnectError("down")))
    assert (
        _compose(
            composer,
            state=CallState.IDENTITY_CAPTURE,
            transcript="Jordan Rivera",
            template_id="dob_prompt",
            transition=CallState.DEMOGRAPHICS,
        )
        is None
    )


@pytest.mark.parametrize(
    "template_id, transition",
    [
        ("emergency_redirect", CallState.EMERGENCY_EXIT),
        ("human_handoff", CallState.HUMAN_TAKEOVER),
        ("cannot_schedule_without_identity", CallState.HUMAN_TAKEOVER),
    ],
)
def test_safety_and_handoff_wording_is_never_touched(template_id, transition):
    phraser = FakePhraser(ack="Okay.", answer=("We're closed on Saturdays.", "2"))
    composer = ReplyComposer(facts=FACTS, phraser=phraser)
    spoken = _compose(
        composer,
        state=CallState.INSURANCE,
        transcript="Can I talk to a person?",
        template_id=template_id,
        transition=transition,
    )
    assert spoken is None
    assert phraser.conversations == []


def test_conversation_given_to_the_model_is_redacted():
    phraser = FakePhraser(ack="Got it.")
    composer = ReplyComposer(facts=FACTS, phraser=phraser)
    _compose(
        composer,
        state=CallState.DEMOGRAPHICS,
        transcript="March 4th, 1985",
        template_id="insurance_prompt",
        transition=CallState.INSURANCE,
        turns=[("ai", "What's your date of birth?"), ("caller", "March 4th, 1985")],
    )
    assert "1985" not in phraser.conversations[0]


# ── Ollama phraser ───────────────────────────────────────────────────────────


def _ollama(reply: str, seen: list[dict]) -> OllamaPhraser:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": reply}})

    return OllamaPhraser(
        "http://ollama.test", "llama3.1:8b", FACTS, transport=httpx.MockTransport(handler)
    )


def test_ollama_answer_parses_fact_number_and_sentence():
    seen: list[dict] = []
    phraser = _ollama("2 | We're closed on Saturdays.", seen)
    assert asyncio.run(phraser.answer("CALLER: Are you open Saturdays?")) == (
        "We're closed on Saturdays.",
        "2",
    )
    body = seen[0]
    assert body["think"] is False and body["stream"] is False
    assert "format" not in body  # plain text: JSON mode was slower
    assert "2. The office is closed on Saturdays" in body["messages"][0]["content"]


def test_ollama_answer_ignores_an_echoed_task_name():
    phraser = _ollama("Task ANSWER. 2 | We're closed on Saturdays.", [])
    assert asyncio.run(phraser.answer("CALLER: Are you open Saturdays?")) == (
        "We're closed on Saturdays.",
        "2",
    )


def test_ollama_prompts_keep_instructions_in_the_cached_system_message():
    """Only the task name and recent turns change per request, so Ollama's
    prompt cache covers the facts and both tasks' instructions."""
    seen: list[dict] = []
    phraser = _ollama("Got it.", seen)
    asyncio.run(phraser.acknowledge("CALLER: Jordan Lee"))
    asyncio.run(phraser.answer("CALLER: Is parking free?"))
    systems = {body["messages"][0]["content"] for body in seen}
    assert len(systems) == 1
    system = systems.pop()
    assert "Task ACKNOWLEDGE" in system and "Task ANSWER" in system
    for body in seen:
        assert len(body["messages"][1]["content"]) < 300


@pytest.mark.parametrize("reply", ["0 |", "I'm not sure.", ""])
def test_ollama_answer_without_a_fact_is_none(reply):
    assert asyncio.run(_ollama(reply, []).answer("CALLER: How much is a visit?")) is None


def test_replies_wait_for_a_load_instead_of_aborting_it():
    """Regression: a reply that timed out while the model loaded closed its
    request, Ollama aborted the load, and the next reply started it over."""
    seen: list[str] = []

    async def scenario():
        loaded = asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            prompt = json.loads(request.content)["messages"][1]["content"]
            seen.append(prompt)
            if prompt.startswith("Reply with"):
                await loaded.wait()
            return httpx.Response(200, json={"message": {"content": "Got it."}})

        phraser = OllamaPhraser(
            "http://ollama.test", "llama3.1:8b", FACTS, transport=httpx.MockTransport(handler)
        )
        composer = ReplyComposer(facts=FACTS, phraser=phraser, ack_timeout_seconds=0.05)
        first = asyncio.create_task(phraser.warm_up())
        second = asyncio.create_task(phraser.warm_up())
        await asyncio.sleep(0)
        turns = [("caller", "July 4th 1990")]
        assert await composer._acknowledge(turns) is None  # gave up waiting
        assert len(seen) == 1  # one shared load, and no reply request yet
        loaded.set()
        await asyncio.gather(first, second)  # the load survived the timeout
        assert await composer._acknowledge(turns) == "Got it."
        await phraser.aclose()

    asyncio.run(scenario())
    assert len(seen) == 2


def test_a_reply_that_gives_up_triggers_one_protected_reload():
    """If Ollama unloaded the model mid-call, the wording comes back by itself."""
    state = {"loaded": False, "loads": 0}

    async def scenario():
        async def handler(request: httpx.Request) -> httpx.Response:
            prompt = json.loads(request.content)["messages"][1]["content"]
            if prompt.startswith("Reply with"):
                state["loads"] += 1
                await asyncio.sleep(0.1)  # longer than a reply waits
                state["loaded"] = True
            elif not state["loaded"]:
                await asyncio.sleep(10)  # Ollama loading for this request only
            return httpx.Response(200, json={"message": {"content": "Got it."}})

        phraser = OllamaPhraser(
            "http://ollama.test", "llama3.1:8b", FACTS, transport=httpx.MockTransport(handler)
        )
        composer = ReplyComposer(facts=FACTS, phraser=phraser, ack_timeout_seconds=0.03)
        turns = [("caller", "July 4th 1990")]
        assert await composer._acknowledge(turns) is None  # aborted its own load
        assert await composer._acknowledge(turns) is None  # waits on the reload
        await asyncio.sleep(0.15)
        assert await composer._acknowledge(turns) == "Got it."
        await phraser.aclose()

    asyncio.run(scenario())
    assert state["loads"] == 1


def test_ollama_warm_up_failure_does_not_raise():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    phraser = OllamaPhraser(
        "http://ollama.test", "llama3.1:8b", FACTS, transport=httpx.MockTransport(handler)
    )
    asyncio.run(phraser.warm_up())


@pytest.mark.parametrize("start, repeated", [("id ", "a "), ("", "1-"), ("", "id is "), ("id ", "a 1 ")])
def test_redaction_stays_fast_on_very_long_text(start, repeated):
    """Unlimited repeats in the patterns took 10 to 25 seconds on these."""
    started = time.monotonic()
    format_conversation([("caller", start + repeated * 10_000)])
    assert time.monotonic() - started < 2
