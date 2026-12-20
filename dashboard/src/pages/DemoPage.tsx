/**
 * DemoPage - interactive guided demo of the voice intake system.
 *
 * - Auto-opens a session on mount
 * - Accepts speech via the browser microphone (Chrome/Edge) or typed text (all browsers)
 * - Renders AI responses by substituting {{variable}} placeholders in template content
 * - Shows the current state via StateIndicator
 * - Shows a live appointment-request panel (refreshed after each turn)
 * - "Reset" starts a fresh session
 */

import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { getAppointment, getCapabilities, openSession, submitTurn } from "../api";
import type { AppointmentRequest, Capabilities, SessionSummary, TurnResponse } from "../api";
import { StateIndicator } from "../components/StateIndicator";
import { VoiceInputPanel } from "../components/VoiceInputPanel";
import type { TranscriptSource } from "../components/VoiceInputPanel";
import { speak, speechRecognitionSupported, stopSpeaking, useVoices } from "../speech";

// Frontend template content - must match DEFAULT_TEMPLATE_BUNDLE in templates.py.
// All backend-approved templates that may be emitted in demo or demo-local mode
// must appear here; missing entries render as [template_id] in the UI.
export const TEMPLATE_CONTENT: Record<string, string> = {
  // Core / consent / state-machine templates
  opening_disclosure:
    "Hi there! You're speaking with an AI assistant. I can help you book an appointment. " +
    "What can I do for you today?",
  demo_capabilities_prompt:
    "I can help you book an appointment, answer some questions about the practice's " +
    "policies, and connect you with staff, or with emergency help if you need it. To get " +
    "started, what brings you in today?",
  recording_consent_prompt: "Do you consent to call recording where required by law?",
  ai_assistance_consent_prompt:
    "Do you consent to speaking with an AI assistant supervised by staff?",
  collect_field_prompt: "Could you tell me your {{field_label}}?",
  readback_confirmation: "I have your {{field_label}} ending in {{masked_value}}. Is that right?",
  identity_threshold_denial: "I'm sorry, I can't continue until a staff member joins the call.",
  hold_message: "Just one moment, please.",
  timeout_retry_prompt: "Sorry, I missed that. Could you say it again, please?",
  emergency_redirect:
    "This sounds like an emergency. Please dial 911 now or seek emergency care " +
    "immediately. I'll stop the intake and alert staff.",
  closing_prompt: "Thank you. Your intake has been recorded for staff follow-up.",

  // Demo scheduling-flow templates
  appointment_reason_prompt: "What brings you in today?",
  patient_name_prompt: "Okay. Could I get your full name, please?",
  dob_prompt: "Thank you. And what's your date of birth?",
  dob_clarification:
    "Sorry, I didn't quite catch that. Could you tell me your date of birth, like March " +
    "4th, 1985?",
  insurance_prompt: "Great. Which insurance will you be using for this visit?",
  insurance_in_network:
    "Good news, {{insurance_name}} is in network. Would you like me to go ahead and book " +
    "the appointment?",
  insurance_out_of_network:
    "It looks like {{insurance_name}} is out of network for this demo, so your " +
    "out-of-pocket costs may be higher. Would you still like to continue?",
  insurance_unknown:
    "I'm not able to verify {{insurance_name}} in this demo, but I can still send your " +
    "request to our staff to review. Would that be okay?",
  insurance_not_provided:
    "No problem. I can continue without insurance, though our staff may need to review " +
    "the request. Is that all right?",
  appointment_scheduled:
    "You're all set. Your appointment is booked, and a staff member can review the " +
    "details if anything needs a follow-up. Thanks for calling!",
  appointment_request_created:
    "All done. I've sent your appointment request to our staff for review, and they'll " +
    "follow up if anything else is needed. Thanks for calling!",
  human_handoff: "Of course. I'll get a staff member to help you from here.",
  cannot_schedule_without_identity:
    "I understand. I can't book the appointment without that information, but I can have " +
    "a staff member help you from here.",
  field_explanation_for_reason:
    "It helps our staff understand what kind of appointment you need. So, what brings you" +
    " in today?",
  field_explanation_for_name:
    "It helps our staff find the right patient record and prepare your appointment " +
    "request. Could I get your full name, please?",
  field_explanation_for_dob:
    "It helps our staff match the right patient record, so people with similar names " +
    "don't get mixed up. What's your date of birth?",
  field_explanation_for_insurance:
    "It helps our staff check network status for this demo and prepare your appointment " +
    "request. Which insurance will you be using?",
};

function renderTemplate(templateId: string, variables: Record<string, string>): string {
  let text = TEMPLATE_CONTENT[templateId] ?? `[${templateId}]`;
  for (const [key, val] of Object.entries(variables)) {
    text = text.replaceAll(`{{${key}}}`, val);
  }
  return text;
}

interface Message {
  id: string;
  role: "caller" | "ai" | "system";
  text: string;
  state?: string;
}

const STATE_FINAL = new Set(["close", "consent_declined", "human_takeover", "emergency_exit"]);
// Once booked, the assistant has said goodbye: don't open the microphone again.
// Typing still works, and any reply closes the call.
const HANDS_FREE_OVER = new Set([...STATE_FINAL, "disposition"]);

// ── Appointment panel ─────────────────────────────────────────────────────────

function networkBadge(status: string) {
  const labels: Record<string, string> = {
    in_network: "in network",
    out_of_network: "out of network",
    unknown: "unknown",
    not_provided: "self-pay / not provided",
  };
  const colours: Record<string, string> = {
    in_network: "text-green-700 bg-green-50",
    out_of_network: "text-amber-700 bg-amber-50",
    unknown: "text-gray-500 bg-gray-50",
    not_provided: "text-blue-700 bg-blue-50",
  };
  return (
    <span
      className={`text-xs font-medium px-1.5 py-0.5 rounded ${colours[status] ?? "text-gray-500 bg-gray-50"}`}
    >
      {labels[status] ?? status}
    </span>
  );
}

function statusBadge(status: string) {
  const labels: Record<string, string> = {
    collecting: "collecting",
    scheduled: "scheduled",
    staff_review: "staff review",
    emergency_redirect: "emergency",
    human_takeover: "staff handoff",
  };
  const colours: Record<string, string> = {
    collecting: "text-gray-500 bg-gray-100",
    scheduled: "text-green-700 bg-green-100",
    staff_review: "text-amber-700 bg-amber-100",
    emergency_redirect: "text-red-700 bg-red-100",
    human_takeover: "text-purple-700 bg-purple-100",
  };
  return (
    <span
      className={`text-xs font-semibold px-1.5 py-0.5 rounded ${colours[status] ?? "text-gray-500 bg-gray-100"}`}
    >
      {labels[status] ?? status}
    </span>
  );
}

function AppointmentPanel({ appt }: { appt: AppointmentRequest | null }) {
  const dash = <span className="text-gray-300">-</span>;
  const rows: { label: string; value: React.ReactNode }[] = [
    { label: "Status", value: appt ? statusBadge(appt.appointment_status) : dash },
    { label: "Reason", value: appt?.reason_for_visit ?? dash },
    { label: "Name", value: appt?.patient_name ?? dash },
    { label: "DOB", value: appt?.date_of_birth ?? dash },
    {
      label: "Insurance",
      value: appt?.insurance_name ?? dash,
    },
    {
      label: "Network",
      value: appt ? networkBadge(appt.insurance_network_status) : dash,
    },
    {
      label: "Scheduled slot",
      value: appt?.scheduled_slot
        ? <span className="font-mono text-xs">{appt.scheduled_slot}</span>
        : dash,
    },
  ];

  return (
    <div className="bg-white border rounded-xl p-4 shadow-sm">
      <h3 className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-3">
        Appointment Request
      </h3>
      <dl className="space-y-1.5">
        {rows.map(({ label, value }) => (
          <div key={label} className="flex justify-between gap-2 text-xs">
            <dt className="text-gray-400 shrink-0">{label}</dt>
            <dd className="text-gray-800 text-right">{value}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

// ── Main page ─────────────────────────────────────────────────────────────────

export function DemoPage() {
  const [session, setSession] = useState<SessionSummary | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [appointment, setAppointment] = useState<AppointmentRequest | null>(null);
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
  const [voiceOn, setVoiceOn] = useState(true);
  // Replies arrive seconds after they were asked for, so they check the current
  // choice (and that the page is still open), not the one from back then.
  const voiceOnRef = useRef(true);
  const pageOpenRef = useRef(true);
  // Gives the turn back to the caller once the reply being spoken is over.
  const handBackRef = useRef<(() => void) | null>(null);
  const { voices, selectedId, selectVoice } = useVoices();
  // Hands-free turn-taking: once the caller talks to the assistant, the mic
  // reopens by itself after each spoken reply, like a phone call.
  const [listenRequest, setListenRequest] = useState(0);
  const [callNumber, setCallNumber] = useState(0);
  const lastInputRef = useRef<TranscriptSource | null>(null);
  const [callStarted, setCallStarted] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);
  const hasStarted = useRef(false);
  const sessionRequestId = useRef(0);

  // Fetch capabilities once on mount (for forward-compat info display)
  useEffect(() => {
    getCapabilities().then(setCapabilities).catch(() => {/* non-critical */});
  }, []);

  useEffect(() => {
    pageOpenRef.current = true;
    return () => {
      pageOpenRef.current = false;
      interruptSpeech();
    };
  }, []);

  useEffect(() => {
    if (hasStarted.current) return;
    hasStarted.current = true;
    startSession();
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // Speak an assistant reply, then hand the turn back to the caller.
  function replyAloud(text: string, state: string) {
    if (!pageOpenRef.current) return;
    const handBack = () => {
      handBackRef.current = null;
      if (lastInputRef.current === "voice" && !HANDS_FREE_OVER.has(state)) {
        setListenRequest((n) => n + 1);
      }
    };
    handBackRef.current = handBack;
    if (voiceOnRef.current) speak(text, handBack);
    else handBack();
  }

  // The caller talked over the reply, reset, or left: nothing to hand back.
  function interruptSpeech() {
    handBackRef.current = null;
    stopSpeaking();
  }

  // Muting or changing the voice mid-reply cuts the reply short, but it is
  // still the caller's turn next.
  function toggleVoice() {
    const turnOn = !voiceOnRef.current;
    voiceOnRef.current = turnOn;
    setVoiceOn(turnOn);
    if (turnOn) return;
    stopSpeaking();
    handBackRef.current?.();
  }

  function changeVoice(id: string) {
    selectVoice(id);
    speak("Hi, this is how I'll sound.", () => handBackRef.current?.());
  }

  async function startSession() {
    interruptSpeech();
    // A new call starts with the microphone closed, even if it was open when
    // the last one ended: a fresh panel drops what the old one was hearing.
    // "Start the call" comes back to go hands-free again.
    lastInputRef.current = null;
    setCallStarted(false);
    setListenRequest(0);
    setCallNumber((n) => n + 1);
    const requestId = ++sessionRequestId.current;
    setLoading(true);
    setError(null);
    setSession(null);
    setMessages([]);
    setAppointment(null);
    try {
      const s = await openSession("demo");
      if (requestId !== sessionRequestId.current) return;
      setSession(s);
      // Show the opening AI message
      const greeting = renderTemplate("opening_disclosure", {});
      addMessage({ role: "ai", text: greeting, state: s.current_state });
      // Browsers only allow speech after the user has interacted with the
      // page, so the greeting is spoken on Reset but not on first load.
      if (navigator.userActivation?.hasBeenActive) {
        replyAloud(greeting, s.current_state);
      }
    } catch (e) {
      if (requestId !== sessionRequestId.current) return;
      setError(e instanceof Error ? e.message : "Failed to open session");
    } finally {
      if (requestId === sessionRequestId.current) {
        setLoading(false);
      }
    }
  }

  function addMessage(msg: Omit<Message, "id">) {
    setMessages((prev) => [...prev, { ...msg, id: `${Date.now()}-${Math.random()}` }]);
  }

  async function refreshAppointment(sessionId: string) {
    try {
      const appt = await getAppointment(sessionId);
      setAppointment(appt);
    } catch {
      // Non-critical; appointment panel just stays stale
    }
  }

  async function handleTranscript(transcript: string, source: TranscriptSource) {
    if (!session) return;
    lastInputRef.current = source;
    setLoading(true);
    setError(null);

    addMessage({ role: "caller", text: transcript });

    try {
      const result: TurnResponse = await submitTurn(session.session_id, transcript);

      // Update session state
      setSession((prev) => prev ? { ...prev, current_state: result.current_state } : prev);

      if (result.voice_action) {
        // Guard-approved natural phrasing wins; template content is the fallback.
        const aiText = result.voice_action.spoken_text ||
          renderTemplate(
            result.voice_action.template_id,
            result.voice_action.allowed_variables,
          );
        addMessage({ role: "ai", text: aiText, state: result.current_state });
        replyAloud(aiText, result.current_state);
      } else if (result.rejection) {
        // Provide humane rejection message instead of raw technical copy
        const rejectionMessages: Record<string, string> = {
          staff_takeover: "A staff member has joined and will help you from here.",
          session_changed: "Sorry, I was still on your last answer. Please say that again.",
          llm_timeout: "I'm having trouble responding quickly. Please try again or ask to speak with staff.",
          disallowed_transition: "That request can't be processed right now. Please try something else.",
          invalid_template_id: "I didn't understand that properly. Please try again.",
          pii_in_variables: "I can't process that information that way. Please try again.",
          injection_marker: "I can't process that. Please try again.",
        };
        const rejectionText = rejectionMessages[result.rejection.reason] ||
          `Response not accepted. Please try again.`;
        addMessage({
          role: "system",
          text: rejectionText,
          state: result.current_state,
        });
        replyAloud(rejectionText, result.current_state);
      }

      // Refresh appointment panel after every turn
      await refreshAppointment(session.session_id);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Request failed");
    } finally {
      setLoading(false);
    }
  }

  const isFinal = session ? STATE_FINAL.has(session.current_state) : false;
  // Before the caller's first turn, offer a one-tap start: browsers only allow
  // speech after a click, so this is what lets the greeting be heard and the
  // whole call run hands-free from there.
  const showStartCall =
    !callStarted && !!session && !isFinal && messages.length > 0 &&
    !messages.some((m) => m.role === "caller");

  function startCall() {
    if (!session) return;
    setCallStarted(true);
    if (speechRecognitionSupported()) lastInputRef.current = "voice";
    replyAloud(renderTemplate("opening_disclosure", {}), session.current_state);
  }

  return (
    <div className="min-h-screen bg-gray-50 flex flex-col">
      {/* Header */}
      <div className="bg-white border-b px-6 py-3 flex items-center justify-between shadow-sm">
        <div className="flex items-center gap-3">
          <Link to="/" className="text-blue-600 hover:underline text-sm">
            ← Supervisor view
          </Link>
          <h1 className="text-lg font-semibold text-gray-800">Voice Intake Demo</h1>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={toggleVoice}
            className="text-sm text-gray-500 hover:text-gray-700 border rounded px-3 py-1"
            title="Toggle spoken responses"
          >
            {voiceOn ? "🔊 Voice on" : "🔇 Voice off"}
          </button>
          {voiceOn && voices.length > 1 && (
            <select
              aria-label="Assistant voice"
              value={selectedId ?? ""}
              onChange={(e) => changeVoice(e.target.value)}
              className="text-sm text-gray-600 border rounded px-2 py-1 max-w-48"
              title="Assistant voice"
            >
              {voices.some((v) => v.natural) ? (
                <>
                  <optgroup label="Natural voices (this computer)">
                    {voices
                      .filter((v) => v.natural)
                      .map((v) => (
                        <option key={v.id} value={v.id}>
                          {v.label}
                        </option>
                      ))}
                  </optgroup>
                  <optgroup label="Browser voices">
                    {voices
                      .filter((v) => !v.natural)
                      .map((v) => (
                        <option key={v.id} value={v.id}>
                          {v.label}
                        </option>
                      ))}
                  </optgroup>
                </>
              ) : (
                voices.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.label}
                  </option>
                ))
              )}
            </select>
          )}
          <button
            onClick={startSession}
            disabled={loading}
            className="text-sm text-gray-500 hover:text-gray-700 border rounded px-3 py-1 disabled:opacity-40"
          >
            Reset
          </button>
        </div>
      </div>

      <div className="flex flex-1 max-w-4xl mx-auto w-full gap-4 p-4">
        {/* Chat area */}
        <div className="flex-1 flex flex-col min-h-0">
          <div className="flex-1 overflow-y-auto space-y-3 pb-4">
            {messages.length === 0 && !loading && (
              <div className="text-center text-gray-400 italic mt-12">
                {error ? (
                  <p className="text-red-500">{error}</p>
                ) : (
                  <p>Starting session…</p>
                )}
              </div>
            )}

            {messages.map((msg) => (
              <div
                key={msg.id}
                className={`flex ${msg.role === "caller" ? "justify-end" : "justify-start"}`}
              >
                <div
                  className={[
                    "max-w-xs lg:max-w-md px-4 py-2.5 rounded-2xl text-sm shadow-sm",
                    msg.role === "caller"
                      ? "bg-blue-600 text-white rounded-br-sm"
                      : msg.role === "system"
                      ? "bg-yellow-50 border border-yellow-200 text-yellow-800 rounded-bl-sm"
                      : "bg-white border text-gray-800 rounded-bl-sm",
                  ].join(" ")}
                >
                  <p>{msg.text}</p>
                </div>
              </div>
            ))}

            {showStartCall && (
              <div className="flex flex-col items-center gap-1 pt-4">
                <button
                  onClick={startCall}
                  className="px-5 py-2.5 rounded-full bg-green-600 text-white text-sm font-medium shadow hover:bg-green-700 active:scale-95"
                >
                  📞 Start the call
                </button>
                <p className="text-xs text-gray-400">
                  {speechRecognitionSupported()
                    ? "The assistant greets you, then listens. Just talk; pause when you're done."
                    : "The assistant greets you out loud. Type your replies below."}
                </p>
              </div>
            )}

            {loading && (
              <div className="flex justify-start">
                <div className="bg-white border rounded-2xl rounded-bl-sm px-4 py-2.5 text-sm text-gray-400 shadow-sm">
                  Thinking…
                </div>
              </div>
            )}

            {error && messages.length > 0 && (
              <p className="text-center text-sm text-red-500">{error}</p>
            )}

            <div ref={bottomRef} />
          </div>

          {/* Input */}
          {!isFinal ? (
            <div className="border-t bg-white rounded-xl p-3 shadow-sm">
              <VoiceInputPanel
                key={callNumber}
                onTranscript={handleTranscript}
                disabled={loading || !session}
                listenRequest={listenRequest}
                onListenStart={interruptSpeech}
              />
            </div>
          ) : (
            <div className="border-t bg-green-50 rounded-xl p-4 text-center">
              <p className="text-green-700 font-medium text-sm">
                Session ended - state: <span className="font-mono">{session?.current_state}</span>
              </p>
              <button
                onClick={startSession}
                className="mt-2 text-sm text-blue-600 hover:underline"
              >
                Start a new session
              </button>
            </div>
          )}
        </div>

        {/* Right panel - state + appointment */}
        <div className="hidden md:flex flex-col w-56 shrink-0 gap-4 self-start sticky top-4">
          <div className="bg-white border rounded-xl p-4 shadow-sm">
            <h3 className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-3">
              State Machine
            </h3>
            {session ? (
              <StateIndicator currentState={session.current_state} />
            ) : (
              <p className="text-xs text-gray-400 italic">No session yet</p>
            )}
            {session && (
              <p className="mt-3 text-xs text-gray-400">
                Session{" "}
                <span className="font-mono">{session.session_id.slice(0, 8)}…</span>
              </p>
            )}
            {capabilities?.backend_asr_configured && (
              <p className="mt-2 text-xs text-green-600">Backend ASR configured</p>
            )}
            {capabilities?.demo_router && (
              <p className="mt-2 text-xs text-gray-400">
                {capabilities.natural_replies
                  ? "Scripted booking steps, replies worded by a local AI model"
                  : "Scripted booking steps and replies"}
                {capabilities.neural_voice ? " · natural voice on this computer" : ""}
              </p>
            )}
          </div>

          <AppointmentPanel appt={appointment} />
        </div>
      </div>
    </div>
  );
}
