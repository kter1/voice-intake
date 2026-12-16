/**
 * Spoken replies for the demo, tuned to sound less robotic.
 *
 * - Uses the backend's neural voice (Kokoro, running on this computer) when it
 *   is installed: one clip per sentence, the next made while the current one
 *   plays. Any failure falls back to the browser's voice for the rest.
 * - Otherwise picks the most natural English voice the browser offers
 *   (neural/"Natural" voices in Edge, Premium/Enhanced voices on macOS, Google
 *   voices in Chrome) and skips novelty voices.
 * - Speaks one sentence at a time: the pauses between sentences sound more
 *   like a person, and Chrome cuts off long single utterances.
 * - Reports when it has finished (not when it was interrupted), so the page
 *   can open the microphone for the caller's reply.
 *
 * Feature-detected throughout: where no voice is available (older browsers,
 * jsdom in tests) speaking just reports that it is done.
 */

import { useEffect, useState } from "react";
import { getServerVoices, SpeechServiceError, synthesizeSpeech } from "./api";

export const VOICE_STORAGE_KEY = "voice-intake.tts-voice";

/** True where the browser can transcribe the microphone (Chrome, Edge). */
export function speechRecognitionSupported(): boolean {
  if (typeof window === "undefined") return false;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const w = window as any;
  return Boolean(w.SpeechRecognition ?? w.webkitSpeechRecognition);
}

function synth(): SpeechSynthesis | null {
  return typeof window !== "undefined" && window.speechSynthesis ? window.speechSynthesis : null;
}

// macOS novelty and "Eloquence" voices: fun, but they make the demo sound broken.
const NOVELTY_VOICE =
  /\b(albert|bad news|bahh|bells|boing|bubbles|cellos|deranged|good news|hysterical|jester|organ|superstar|trinoids|whisper|wobble|zarvox|fred|junior|ralph|kathy|grandma|grandpa|eddy|flo|reed|rocko|sandy|shelley)\b/i;
const NATURAL_VOICE_MARKER = /\b(natural|neural)\b/i;
const KNOWN_GOOD_VOICE =
  /\b(samantha|ava|allison|susan|zoe|evan|nathan|joelle|noelle|serena|daniel|karen|moira|tessa|aria|jenny|guy)\b/i;

/** Higher is more natural; negative means "only if nothing else exists". */
export function scoreVoice(voice: Pick<SpeechSynthesisVoice, "name" | "lang" | "default">): number {
  const lang = voice.lang.toLowerCase().replace("_", "-");
  if (!lang.startsWith("en")) return -1000;
  let score = lang === "en-us" ? 20 : 10;
  if (NOVELTY_VOICE.test(voice.name)) score -= 500;
  if (NATURAL_VOICE_MARKER.test(voice.name)) score += 100;
  if (/premium/i.test(voice.name)) score += 90;
  if (/enhanced/i.test(voice.name)) score += 80;
  if (/^google\b/i.test(voice.name)) score += 60;
  if (KNOWN_GOOD_VOICE.test(voice.name)) score += 30;
  if (voice.default) score += 5;
  return score;
}

/** English voices, most natural first. */
export function rankVoices(voices: SpeechSynthesisVoice[]): SpeechSynthesisVoice[] {
  return voices
    .filter((v) => scoreVoice(v) > -1000)
    .sort((a, b) => scoreVoice(b) - scoreVoice(a) || a.name.localeCompare(b.name));
}

export function pickVoice(
  voices: SpeechSynthesisVoice[],
  preferredURI?: string | null,
): SpeechSynthesisVoice | null {
  if (preferredURI) {
    const preferred = voices.find((v) => v.voiceURI === preferredURI);
    if (preferred) return preferred;
  }
  return rankVoices(voices)[0] ?? null;
}

/** Split text into sentences, keeping their punctuation. */
export function splitSentences(text: string): string[] {
  const pieces = (text.match(/[^.!?]+(?:[.!?]+["')\]]*|$)/g) ?? [])
    .map((s) => s.trim())
    .filter(Boolean);
  // Fragments this short are abbreviations ("Dr.", "e.g."), not sentences.
  const sentences: string[] = [];
  let carry = "";
  for (const piece of pieces) {
    const joined = carry ? `${carry} ${piece}` : piece;
    if (piece.length <= 3) carry = joined;
    else {
      sentences.push(joined);
      carry = "";
    }
  }
  if (carry) sentences.push(carry);
  return sentences;
}

// What was picked on this visit. localStorage only carries it to the next one,
// and can be blocked (private mode), so it is not the source of truth.
let pickedVoiceId: string | null = null;

function savedVoiceId(): string | null {
  if (pickedVoiceId !== null) return pickedVoiceId;
  try {
    return window.localStorage.getItem(VOICE_STORAGE_KEY);
  } catch {
    return null;
  }
}

// ── Neural voice served by the backend ───────────────────────────────────────

/** Saved choices for a backend voice look like "kokoro:af_heart". */
export const SERVER_VOICE_PREFIX = "kokoro:";

export interface ServerVoice {
  id: string;
  label: string;
}

let serverVoices: ServerVoice[] = [];
let serverDefault: string | null = null;
let serverLoad: Promise<void> | null = null;

/** Ask the backend once which neural voices it has (none if not installed). */
export function loadServerVoices(): Promise<void> {
  if (!serverLoad) {
    serverLoad = getServerVoices()
      .then((info) => {
        serverVoices = info.voices ?? [];
        serverDefault = info.default ?? serverVoices[0]?.id ?? null;
      })
      .catch(() => {
        serverVoices = [];
        serverDefault = null;
      });
  }
  return serverLoad;
}

/** For tests: forget what the backend said and which voice was picked. */
export function resetServerVoices(): void {
  pickedVoiceId = null;
  serverVoices = [];
  serverDefault = null;
  serverLoad = null;
}

type VoiceChoice =
  | { kind: "server"; id: string }
  | { kind: "browser"; voice: SpeechSynthesisVoice | null };

function browserVoices(): SpeechSynthesisVoice[] {
  return synth()?.getVoices() ?? [];
}

/** The saved voice if it still exists, else the neural voice, else the best browser voice. */
function chooseVoice(): VoiceChoice {
  const saved = savedVoiceId();
  if (saved?.startsWith(SERVER_VOICE_PREFIX)) {
    const id = saved.slice(SERVER_VOICE_PREFIX.length);
    if (serverVoices.some((v) => v.id === id)) return { kind: "server", id };
  } else if (saved) {
    const voice = browserVoices().find((v) => v.voiceURI === saved);
    if (voice) return { kind: "browser", voice };
  }
  if (serverDefault) return { kind: "server", id: serverDefault };
  return { kind: "browser", voice: pickVoice(browserVoices()) };
}

/**
 * Every speak()/stopSpeaking() call bumps this, so callbacks from speech that
 * was cancelled never fire onDone for the newer speech.
 */
let generation = 0;
let currentAudio: HTMLAudioElement | null = null;
/** Frees the clip that is playing; also needed when it is cut off. */
let releaseCurrent: (() => void) | null = null;
let currentRequests: AbortController | null = null;

export function stopSpeaking(): void {
  generation += 1;
  synth()?.cancel();
  currentAudio?.pause();
  releaseCurrent?.();
  currentRequests?.abort();
  currentRequests = null;
}

/**
 * Speak `text` with the selected (or best available) voice. `onDone` runs once
 * the last sentence finishes playing; it does not run if the speech is
 * interrupted by stopSpeaking() or a newer speak() call. Where speech is
 * unavailable, `onDone` runs immediately.
 */
export function speak(text: string, onDone?: () => void): void {
  const sentences = splitSentences(text);
  stopSpeaking();
  if (sentences.length === 0) {
    onDone?.();
    return;
  }
  const myGeneration = generation;
  const choice = chooseVoice();
  if (choice.kind === "server" && typeof Audio !== "undefined") {
    speakWithServer(sentences, choice.id, myGeneration, onDone);
  } else {
    speakWithBrowser(
      sentences,
      myGeneration,
      onDone,
      choice.kind === "browser" ? choice.voice : pickVoice(browserVoices()),
    );
  }
}

/**
 * Longest wait for one clip before the browser's voice takes over. Clips take
 * 1-3 s; the first one after a start also waits for the voice model to load.
 */
export const CLIP_TIMEOUT_MS = 12_000;

function withDeadline<T>(work: Promise<T>, ms: number): Promise<T> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("timed out")), ms);
    work.then(resolve, reject).finally(() => clearTimeout(timer));
  });
}

function speakWithServer(
  sentences: string[],
  voiceId: string,
  myGeneration: number,
  onDone?: () => void,
): void {
  const requests = new AbortController();
  currentRequests = requests;
  const fetchClip = (i: number) => {
    const clip = synthesizeSpeech(sentences[i], voiceId, requests.signal);
    clip.catch(() => {}); // awaited below; this only marks it handled
    return clip;
  };
  // A clip can report the same failure twice (an error event and a rejected
  // play()); the rest of the reply must be spoken once.
  let fellBack = false;
  const fallBack = (from: number, error?: unknown) => {
    if (generation !== myGeneration || fellBack) return;
    fellBack = true;
    requests.abort();
    // The backend lost its voice (restarted without it): stop asking.
    if (error instanceof SpeechServiceError && error.status === 503) {
      serverVoices = [];
      serverDefault = null;
    }
    speakWithBrowser(sentences.slice(from), myGeneration, onDone, pickVoice(browserVoices()));
  };

  let next = fetchClip(0);
  let index = 0;
  const playNext = async (): Promise<void> => {
    if (generation !== myGeneration) return;
    if (index >= sentences.length) {
      onDone?.();
      return;
    }
    const at = index;
    let clip: Blob;
    try {
      clip = await withDeadline(next, CLIP_TIMEOUT_MS);
    } catch (error) {
      fallBack(at, error);
      return;
    }
    if (generation !== myGeneration) return;
    index += 1;
    if (index < sentences.length) next = fetchClip(index);

    const url = URL.createObjectURL(clip);
    const audio = new Audio(url);
    currentAudio = audio;
    let released = false;
    const release = () => {
      if (released) return;
      released = true;
      URL.revokeObjectURL(url);
      if (currentAudio === audio) {
        currentAudio = null;
        releaseCurrent = null;
      }
    };
    releaseCurrent = release;
    audio.onended = () => {
      release();
      void playNext();
    };
    audio.onerror = () => {
      release();
      fallBack(at);
    };
    audio.play().catch((error: unknown) => {
      release();
      // Paused by stopSpeaking(): nothing to do. Blocked or broken: use the browser voice.
      if (generation === myGeneration) fallBack(at, error);
    });
  };
  void playNext();
}

function speakWithBrowser(
  sentences: string[],
  myGeneration: number,
  onDone: (() => void) | undefined,
  voice: SpeechSynthesisVoice | null,
): void {
  const s = synth();
  if (!s || typeof SpeechSynthesisUtterance === "undefined" || sentences.length === 0) {
    onDone?.();
    return;
  }
  // Chrome can leave the queue paused after a tab was in the background.
  s.resume();

  sentences.forEach((sentence, index) => {
    const utterance = new SpeechSynthesisUtterance(sentence);
    if (voice) {
      utterance.voice = voice;
      utterance.lang = voice.lang;
    }
    utterance.rate = 1;
    utterance.pitch = 1;
    if (index === sentences.length - 1) {
      utterance.onend = () => {
        if (generation === myGeneration) onDone?.();
      };
      // A blocked or failed utterance (e.g. no user gesture yet) must not
      // leave the conversation waiting for speech that never comes.
      utterance.onerror = (event) => {
        if (generation !== myGeneration) return;
        if (event.error === "interrupted" || event.error === "canceled") return;
        onDone?.();
      };
    }
    s.speak(utterance);
  });
}

/** One entry in the voice picker. */
export interface VoiceOption {
  id: string;
  label: string;
  /** A neural voice from the backend, rather than one of the browser's. */
  natural: boolean;
}

function currentVoiceId(): string | null {
  const choice = chooseVoice();
  if (choice.kind === "server") return SERVER_VOICE_PREFIX + choice.id;
  return choice.voice?.voiceURI ?? null;
}

/**
 * The voices on offer, neural ones first, and the one in use. Browser voices
 * load asynchronously in Chrome, hence the `voiceschanged` listener.
 */
export function useVoices(): {
  voices: VoiceOption[];
  selectedId: string | null;
  selectVoice: (id: string) => void;
} {
  const [voices, setVoices] = useState<VoiceOption[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const s = synth();
    const refresh = () => {
      if (!active) return;
      const ranked = rankVoices(browserVoices());
      // Keep novelty voices out of the picker unless they are all there is.
      const usable = ranked.filter((v) => scoreVoice(v) > 0);
      const browser = (usable.length > 0 ? usable : ranked).map((v) => ({
        id: v.voiceURI,
        label: v.name,
        natural: false,
      }));
      const natural = serverVoices.map((v) => ({
        id: SERVER_VOICE_PREFIX + v.id,
        label: v.label,
        natural: true,
      }));
      setVoices([...natural, ...browser]);
      setSelectedId(currentVoiceId());
    };
    refresh();
    void loadServerVoices().then(refresh);
    s?.addEventListener?.("voiceschanged", refresh);
    return () => {
      active = false;
      s?.removeEventListener?.("voiceschanged", refresh);
    };
  }, []);

  function selectVoice(id: string) {
    pickedVoiceId = id;
    try {
      window.localStorage.setItem(VOICE_STORAGE_KEY, id);
    } catch {
      // Private mode etc.: the choice just won't persist.
    }
    setSelectedId(id);
  }

  return { voices, selectedId, selectVoice };
}
