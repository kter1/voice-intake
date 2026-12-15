import { render, screen, waitFor } from "@testing-library/react";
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
  useVoices: () => ({ voices: [], selectedId: null, selectVoice: vi.fn() }),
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
  render(
    <MemoryRouter>
      <DemoPage />
    </MemoryRouter>,
  );
}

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
    await renderDemoPage();

    const start = await screen.findByRole("button", { name: /start the call/i });
    expect(MockSpeechRecognition.instances).toHaveLength(0);

    await userEvent.click(start);

    expect(tts.speak).toHaveBeenCalledWith(
      expect.stringContaining("You're speaking with an AI assistant"),
      expect.any(Function),
    );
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
});
