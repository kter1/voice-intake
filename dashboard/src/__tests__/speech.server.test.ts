import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../api", () => {
  class SpeechServiceError extends Error {
    readonly status: number;
    constructor(status: number) {
      super(`HTTP ${status}`);
      this.status = status;
    }
  }
  return { getServerVoices: vi.fn(), synthesizeSpeech: vi.fn(), SpeechServiceError };
});

import { getServerVoices, SpeechServiceError, synthesizeSpeech } from "../api";
import { act, renderHook } from "@testing-library/react";
import {
  CLIP_TIMEOUT_MS,
  loadServerVoices,
  resetServerVoices,
  speak,
  stopSpeaking,
  useVoices,
  VOICE_STORAGE_KEY,
} from "../speech";

const mockedVoices = vi.mocked(getServerVoices);
const mockedSynthesize = vi.mocked(synthesizeSpeech);

class FakeAudio {
  static instances: FakeAudio[] = [];
  onended: (() => void) | null = null;
  onerror: (() => void) | null = null;
  paused = false;
  readonly src: string;
  constructor(src: string) {
    this.src = src;
    FakeAudio.instances.push(this);
  }
  play(): Promise<void> {
    return Promise.resolve();
  }
  pause(): void {
    this.paused = true;
  }
}

class FakeUtterance {
  onend: (() => void) | null = null;
  onerror: ((event: { error: string }) => void) | null = null;
  voice: SpeechSynthesisVoice | null = null;
  lang = "";
  rate = 1;
  pitch = 1;
  readonly text: string;
  constructor(text: string) {
    this.text = text;
  }
}

let spoken: FakeUtterance[] = [];

/** Let queued promise callbacks (clip fetches, play()) run. */
const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

beforeEach(async () => {
  FakeAudio.instances = [];
  spoken = [];
  window.localStorage.clear();
  vi.stubGlobal("Audio", FakeAudio);
  vi.stubGlobal("SpeechSynthesisUtterance", FakeUtterance);
  vi.stubGlobal("speechSynthesis", {
    speak: (u: FakeUtterance) => spoken.push(u),
    cancel: vi.fn(),
    resume: vi.fn(),
    getVoices: () => [],
  });
  URL.createObjectURL = vi.fn((blob: Blob) => `blob:${(blob as Blob & { label?: string }).label}`);
  URL.revokeObjectURL = vi.fn();

  mockedVoices.mockResolvedValue({
    engine: "kokoro",
    default: "af_heart",
    voices: [
      { id: "af_heart", label: "Heart" },
      { id: "am_michael", label: "Michael" },
    ],
  });
  mockedSynthesize.mockImplementation(async (text: string) =>
    Object.assign(new Blob([text]), { label: text }),
  );
  resetServerVoices();
  await loadServerVoices();
});

afterEach(() => {
  stopSpeaking();
  vi.unstubAllGlobals();
});

describe("speaking with the neural voice", () => {
  it("plays one clip per sentence, in order, then reports done", async () => {
    const onDone = vi.fn();
    speak("Thanks, Jordan. What's your date of birth?", onDone);
    await settle();

    expect(FakeAudio.instances.map((a) => a.src)).toEqual(["blob:Thanks, Jordan."]);
    // The second sentence is made while the first one plays.
    expect(mockedSynthesize.mock.calls.map(([text, voice]) => [text, voice])).toEqual([
      ["Thanks, Jordan.", "af_heart"],
      ["What's your date of birth?", "af_heart"],
    ]);
    expect(onDone).not.toHaveBeenCalled();

    FakeAudio.instances[0].onended?.();
    await settle();
    expect(FakeAudio.instances.map((a) => a.src)).toEqual([
      "blob:Thanks, Jordan.",
      "blob:What's your date of birth?",
    ]);
    expect(onDone).not.toHaveBeenCalled();

    FakeAudio.instances[1].onended?.();
    await settle();
    expect(onDone).toHaveBeenCalledTimes(1);
    expect(URL.revokeObjectURL).toHaveBeenCalledTimes(2);
    expect(spoken).toEqual([]);
  });

  it("uses the neural voice the caller picked", async () => {
    window.localStorage.setItem(VOICE_STORAGE_KEY, "kokoro:am_michael");
    speak("Hello there.");
    await settle();
    expect(mockedSynthesize).toHaveBeenCalledWith("Hello there.", "am_michael", expect.any(AbortSignal));
  });

  it("falls back to the browser voice for the rest when a clip fails", async () => {
    mockedSynthesize.mockImplementation(async (text: string) => {
      if (text.startsWith("What")) throw new SpeechServiceError(500);
      return Object.assign(new Blob([text]), { label: text });
    });
    const onDone = vi.fn();
    speak("Thanks, Jordan. What's your date of birth?", onDone);
    await settle();
    FakeAudio.instances[0].onended?.();
    await settle();

    expect(FakeAudio.instances).toHaveLength(1);
    expect(spoken.map((u) => u.text)).toEqual(["What's your date of birth?"]);
    expect(onDone).not.toHaveBeenCalled();
    spoken[0].onend?.();
    expect(onDone).toHaveBeenCalledTimes(1);
  });

  it("stops asking the backend once it says the voice is gone", async () => {
    mockedSynthesize.mockRejectedValue(new SpeechServiceError(503));
    speak("Hello there.");
    await settle();
    expect(spoken.map((u) => u.text)).toEqual(["Hello there."]);

    mockedSynthesize.mockClear();
    speak("Still there?");
    await settle();
    expect(mockedSynthesize).not.toHaveBeenCalled();
    expect(spoken.map((u) => u.text)).toEqual(["Hello there.", "Still there?"]);
  });

  it("falls back when the browser blocks playback", async () => {
    vi.spyOn(FakeAudio.prototype, "play").mockRejectedValue(new Error("NotAllowedError"));
    speak("Hello there.");
    await settle();
    expect(spoken.map((u) => u.text)).toEqual(["Hello there."]);
  });

  it("goes quiet, without reporting done, when stopped mid-sentence", async () => {
    const onDone = vi.fn();
    speak("Thanks, Jordan. What's your date of birth?", onDone);
    await settle();
    const signal = mockedSynthesize.mock.calls[0][2] as AbortSignal;

    stopSpeaking();
    expect(FakeAudio.instances[0].paused).toBe(true);
    expect(signal.aborted).toBe(true);
    expect(URL.revokeObjectURL).toHaveBeenCalledTimes(1); // the cut-off clip is freed
    FakeAudio.instances[0].onended?.();
    await settle();
    expect(FakeAudio.instances).toHaveLength(1);
    expect(onDone).not.toHaveBeenCalled();
    expect(spoken).toEqual([]);
  });
});

describe("when a clip goes wrong", () => {
  it("falls back once when a clip reports the same failure twice", async () => {
    vi.spyOn(FakeAudio.prototype, "play").mockImplementation(function (this: FakeAudio) {
      this.onerror?.();
      return Promise.reject(new Error("NotSupportedError"));
    });
    const onDone = vi.fn();
    speak("Hello there.", onDone);
    await settle();
    expect(spoken.map((u) => u.text)).toEqual(["Hello there."]);
    spoken.forEach((u) => u.onend?.());
    expect(onDone).toHaveBeenCalledTimes(1);
  });

  it("uses the browser voice when the backend never answers", async () => {
    vi.useFakeTimers();
    try {
      mockedSynthesize.mockImplementation(() => new Promise(() => {}));
      const onDone = vi.fn();
      speak("Hello there. How can I help?", onDone);
      const signal = mockedSynthesize.mock.calls[0][2] as AbortSignal;
      await vi.advanceTimersByTimeAsync(CLIP_TIMEOUT_MS - 1);
      expect(spoken).toEqual([]);
      await vi.advanceTimersByTimeAsync(1);
      expect(spoken.map((u) => u.text)).toEqual(["Hello there.", "How can I help?"]);
      expect(signal.aborted).toBe(true);
      spoken[1].onend?.();
      expect(onDone).toHaveBeenCalledTimes(1);
    } finally {
      vi.useRealTimers();
    }
  });

  it("uses the picked voice even when it cannot be saved", async () => {
    const { result } = renderHook(() => useVoices());
    await act(settle);
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    act(() => result.current.selectVoice("kokoro:am_michael"));
    speak("Hello there.");
    await settle();
    expect(result.current.selectedId).toBe("kokoro:am_michael");
    expect(mockedSynthesize).toHaveBeenCalledWith("Hello there.", "am_michael", expect.any(AbortSignal));
  });
});

describe("without the neural voice", () => {
  it("speaks with the browser voice and never calls the backend", async () => {
    mockedVoices.mockRejectedValue(new Error("HTTP 404"));
    resetServerVoices();
    await loadServerVoices();
    const onDone = vi.fn();
    speak("Hello there. How can I help?", onDone);
    await settle();
    expect(mockedSynthesize).not.toHaveBeenCalled();
    expect(spoken.map((u) => u.text)).toEqual(["Hello there.", "How can I help?"]);
    spoken[1].onend?.();
    expect(onDone).toHaveBeenCalledTimes(1);
  });
});
