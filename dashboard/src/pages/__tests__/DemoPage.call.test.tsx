import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const api = vi.hoisted(() => ({
  openSession: vi.fn(),
  getCapabilities: vi.fn(),
  getAppointment: vi.fn(),
  submitTurn: vi.fn(),
}));
vi.mock("../../api", () => api);

const tts = vi.hoisted(() => ({ speak: vi.fn(), stopSpeaking: vi.fn() }));
vi.mock("../../speech", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../../speech")>()),
  speak: tts.speak,
  stopSpeaking: tts.stopSpeaking,
  useVoices: () => ({
    voices: [
      { id: "kokoro:af_heart", label: "Heart", natural: true },
      { id: "kokoro:am_michael", label: "Michael", natural: true },
    ],
    selectedId: "kokoro:af_heart",
    selectVoice: vi.fn(),
  }),
}));

class MockSpeechRecognition {
  static instances: MockSpeechRecognition[] = [];
  lang = "";
  interimResults = false;
  continuous = false;
  onresult: ((event: unknown) => void) | null = null;
  onerror: ((event: unknown) => void) | null = null;
  onend: (() => void) | null = null;
  start = vi.fn();
  stop = vi.fn(() => this.onend?.());
  abort = vi.fn();
  constructor() {
    MockSpeechRecognition.instances.push(this);
  }
}

async function renderDemoPage() {
  const { DemoPage } = await import("../DemoPage");
  return render(
    <MemoryRouter>
      <DemoPage />
    </MemoryRouter>,
  );
}

function reply(templateId: string, state: string) {
  return {
    session_id: "session-1",
    turn_id: "turn-1",
    current_state: state,
    voice_action: {
      action_type: "speak",
      template_id: templateId,
      allowed_variables: {},
      interruptible: true,
      timeout_ms: 8000,
    },
    rejection: null,
  };
}

/** Keep "speaking" until finish() is called. */
function holdSpeech() {
  let done: (() => void) | undefined;
  tts.speak.mockImplementation((_text: string, onDone?: () => void) => {
    done = onDone;
  });
  return { finish: () => act(() => done?.()) };
}

/** Say something into the open microphone and end the turn. */
async function say(text: string) {
  const mic = MockSpeechRecognition.instances.at(-1)!;
  const heard = Object.assign([{ transcript: text }], { isFinal: true });
  act(() => mic.onresult?.({ resultIndex: 0, results: [heard] }));
  await userEvent.click(screen.getByTitle("Stop microphone"));
}

const mics = () => MockSpeechRecognition.instances.length;

describe("DemoPage call start", () => {
  beforeEach(() => {
    vi.resetModules();
    // jsdom does not implement scrolling.
    Element.prototype.scrollIntoView = vi.fn();
    MockSpeechRecognition.instances = [];
    Object.defineProperty(window, "SpeechRecognition", {
      configurable: true,
      value: MockSpeechRecognition,
    });
    api.openSession.mockResolvedValue({
      session_id: "session-1",
      current_state: "opening",
      mode: "ai_led",
      started_at: "2026-12-14T00:00:00Z",
      operator_id: "demo",
      ended_at: null,
      disposition: null,
    });
    api.getCapabilities.mockResolvedValue({
      mock_asr: true,
      mock_llm: true,
      mock_rag: true,
      demo_router: true,
      backend_asr_configured: false,
      voice_modes: ["browser_speech", "text"],
    });
    api.getAppointment.mockResolvedValue(null);
    // Finish "speaking" immediately.
    tts.speak.mockImplementation((_text: string, onDone?: () => void) => onDone?.());
  });

  afterEach(() => {
    delete (window as Window & { SpeechRecognition?: unknown }).SpeechRecognition;
  });

  it("speaks the greeting, then opens the microphone hands-free", async () => {
    const speech = holdSpeech();
    await renderDemoPage();

    const start = await screen.findByRole("button", { name: /start the call/i });
    expect(MockSpeechRecognition.instances).toHaveLength(0);

    await userEvent.click(start);

    expect(tts.speak).toHaveBeenCalledWith(
      expect.stringContaining("You're speaking with an AI assistant"),
      expect.any(Function),
    );
    expect(mics()).toBe(0); // never while the assistant is still talking
    speech.finish();
    await waitFor(() => expect(MockSpeechRecognition.instances).toHaveLength(1));
    expect(MockSpeechRecognition.instances[0].start).toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: /start the call/i })).toBeNull();
  });

  it("drops the start button once the caller has typed a turn", async () => {
    api.submitTurn.mockResolvedValue({
      session_id: "session-1",
      turn_id: "turn-1",
      current_state: "reason_for_visit",
      voice_action: {
        action_type: "speak",
        template_id: "appointment_reason_prompt",
        allowed_variables: {},
        interruptible: true,
        timeout_ms: 8000,
      },
      rejection: null,
    });
    await renderDemoPage();
    await screen.findByRole("button", { name: /start the call/i });

    await userEvent.click(screen.getByRole("button", { name: /type instead/i }));
    await userEvent.type(screen.getByRole("textbox"), "I need an appointment{Enter}");

    await screen.findByText("What brings you in today?");
    expect(screen.queryByRole("button", { name: /start the call/i })).toBeNull();
    // Typed turns never open the microphone.
    expect(MockSpeechRecognition.instances).toHaveLength(0);
  });

  async function startCall() {
    const page = await renderDemoPage();
    await userEvent.click(await screen.findByRole("button", { name: /start the call/i }));
    await waitFor(() => expect(mics()).toBe(1));
    return page;
  }

  it("leaves the microphone closed once the appointment is booked", async () => {
    await startCall();
    api.submitTurn.mockResolvedValue(reply("insurance_prompt", "insurance"));
    await say("March fourth 1985");
    await waitFor(() => expect(mics()).toBe(2));

    api.submitTurn.mockResolvedValue(reply("appointment_scheduled", "disposition"));
    await say("Yes");
    await screen.findByText(/You're all set/);
    expect(mics()).toBe(2);
  });

  it.each([
    ["muting", async () => userEvent.click(screen.getByTitle("Toggle spoken responses"))],
    ["changing the voice", async () => {
      const speech = holdSpeech();
      await userEvent.selectOptions(screen.getByLabelText("Assistant voice"), "kokoro:am_michael");
      expect(mics()).toBe(1); // after the sample, not during it
      speech.finish();
    }],
  ])("still hands the turn back after %s mid-reply", async (_name, interrupt) => {
    await startCall();
    holdSpeech();
    api.submitTurn.mockResolvedValue(reply("dob_prompt", "demographics"));
    await say("Jordan Lee");
    await screen.findByText(/date of birth/);
    expect(mics()).toBe(1);
    await interrupt();
    await waitFor(() => expect(mics()).toBe(2));
  });

  it("stays silent when the voice is turned off while a reply is on its way", async () => {
    await startCall();
    let answer: (value: unknown) => void = () => {};
    api.submitTurn.mockReturnValue(new Promise((resolve) => (answer = resolve)));
    await say("Jordan Lee");
    await userEvent.click(screen.getByTitle("Toggle spoken responses"));
    tts.speak.mockClear();
    await act(async () => answer(reply("dob_prompt", "demographics")));
    await screen.findByText(/date of birth/);
    expect(tts.speak).not.toHaveBeenCalled();
    await waitFor(() => expect(mics()).toBe(2));
  });

  it("says nothing more once the page is closed", async () => {
    const page = await startCall();
    let answer: (value: unknown) => void = () => {};
    api.submitTurn.mockReturnValue(new Promise((resolve) => (answer = resolve)));
    await say("Jordan Lee");
    tts.speak.mockClear();
    tts.stopSpeaking.mockClear();
    page.unmount();
    expect(tts.stopSpeaking).toHaveBeenCalled();
    await act(async () => answer(reply("dob_prompt", "demographics")));
    expect(tts.speak).not.toHaveBeenCalled();
  });

  it("keeps the microphone closed after a reset until the call is started again", async () => {
    Object.defineProperty(navigator, "userActivation", {
      configurable: true,
      value: { hasBeenActive: true },
    });
    try {
      await startCall();
      api.submitTurn.mockResolvedValue(reply("dob_prompt", "demographics"));
      await say("Jordan Lee");
      await waitFor(() => expect(mics()).toBe(2));

      // Reset while the microphone is open and has just heard something.
      const oldMic = MockSpeechRecognition.instances[1];
      const heard = Object.assign([{ transcript: "March fourth" }], { isFinal: true });
      act(() => oldMic.onresult?.({ resultIndex: 0, results: [heard] }));
      api.submitTurn.mockClear();
      tts.speak.mockClear();
      const speech = holdSpeech();
      await userEvent.click(screen.getByRole("button", { name: "Reset" }));
      expect(oldMic.abort).toHaveBeenCalled();
      act(() => oldMic.onend?.());
      await waitFor(() => expect(tts.speak).toHaveBeenCalledTimes(1)); // the new greeting
      speech.finish();
      await act(async () => {});
      expect(mics()).toBe(2);
      expect(api.submitTurn).not.toHaveBeenCalled();

      await userEvent.click(await screen.findByRole("button", { name: /start the call/i }));
      speech.finish();
      await waitFor(() => expect(mics()).toBe(3));
    } finally {
      Reflect.deleteProperty(navigator, "userActivation");
    }
  });
});
