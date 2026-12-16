/**
 * VoiceInputPanel - browser-based speech input with graceful text fallback.
 *
 * Chrome / Edge:  Uses the Web Speech API (SpeechRecognition).
 *                 Zero cost, zero API keys. Tap to speak; the turn is sent when
 *                 the caller pauses (or taps again), like a phone conversation.
 * Other browsers: Falls back to a plain textarea + Send button.
 *
 * Props:
 *   onTranscript   called with the final recognised text and its source
 *   disabled       disable input while a request is in-flight
 *   listenRequest  bump this number to open the microphone hands-free (the
 *                  page does so after the assistant finishes speaking)
 *   onListenStart  called when the microphone opens (lets the page stop
 *                  speaking, so the caller can talk over the assistant)
 *   pauseMs        silence after the caller's last words before sending
 */

import { useEffect, useRef, useState } from "react";

export type TranscriptSource = "voice" | "text";

interface Props {
  onTranscript: (text: string, source: TranscriptSource) => void;
  disabled?: boolean;
  listenRequest?: number;
  onListenStart?: () => void;
  pauseMs?: number;
}

// Long enough that a caller pausing mid-date ("March... 4th... 1985") is not
// cut off, short enough that the reply does not feel delayed.
export const DEFAULT_PAUSE_MS = 1600;

// Not real failures: the caller said nothing for a while, or we stopped the
// recognizer ourselves. Quietly close the mic instead of forcing text mode.
const BENIGN_RECOGNITION_ERRORS = new Set(["no-speech", "aborted"]);

// Grab the SpeechRecognition constructor from the window - works on Chrome/Edge.
// We use `any` because Web Speech API types aren't consistently available across TS versions.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const SpeechRecognitionCtor: (new () => any) | undefined =
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  (window as any).SpeechRecognition ?? (window as any).webkitSpeechRecognition;

function hasSpeechRecognition(): boolean {
  return !!SpeechRecognitionCtor;
}

export function VoiceInputPanel({
  onTranscript,
  disabled = false,
  listenRequest = 0,
  onListenStart,
  pauseMs = DEFAULT_PAUSE_MS,
}: Props) {
  const [listening, setListening] = useState(false);
  const [interimText, setInterimText] = useState("");
  const [textInput, setTextInput] = useState("");
  const [speechSupported] = useState(hasSpeechRecognition);
  const [forceText, setForceText] = useState(false);
  const [recognitionError, setRecognitionError] = useState<string | null>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const recognitionRef = useRef<any>(null);
  const accumulatedRef = useRef("");
  const shouldSubmitOnEndRef = useRef(false);
  const pauseTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const pendingListenRef = useRef(false);
  const showText = !speechSupported || forceText;

  function clearPauseTimer() {
    if (pauseTimerRef.current !== null) {
      clearTimeout(pauseTimerRef.current);
      pauseTimerRef.current = null;
    }
  }

  useEffect(() => {
    return () => {
      clearPauseTimer();
      shouldSubmitOnEndRef.current = false; // the end is reported after the abort
      recognitionRef.current?.abort();
    };
  }, []);

  // Hands-free turn-taking: the page asks for the mic after the assistant has
  // finished speaking. If a request is still in flight, open it once it ends.
  useEffect(() => {
    if (listenRequest > 0) pendingListenRef.current = true;
  }, [listenRequest]);

  useEffect(() => {
    if (!pendingListenRef.current || disabled || showText || listening) return;
    pendingListenRef.current = false;
    startListening();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [listenRequest, disabled, showText, listening]);

  // ── Chrome / Edge path ────────────────────────────────────────────────────

  function startListening() {
    if (!SpeechRecognitionCtor) return;
    clearPauseTimer();
    recognitionRef.current?.abort();
    onListenStart?.();
    setInterimText("");
    setRecognitionError(null);
    accumulatedRef.current = "";
    shouldSubmitOnEndRef.current = false;

    const recognition = new SpeechRecognitionCtor();
    recognition.lang = "en-US";
    recognition.interimResults = true;
    recognition.continuous = true;
    recognitionRef.current = recognition;

    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    recognition.onresult = (e: any) => {
      let interim = "";
      for (let i = e.resultIndex; i < (e.results as ArrayLike<unknown>).length; i++) {
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        const result = (e.results as any)[i];
        if (result.isFinal) {
          const segment = (result[0].transcript as string).trim();
          accumulatedRef.current = accumulatedRef.current
            ? `${accumulatedRef.current} ${segment}`
            : segment;
        } else {
          interim = result[0].transcript as string;
        }
      }
      const composed = [accumulatedRef.current, interim].filter(Boolean).join(" ").trim();
      setInterimText(composed);

      // Send the turn once the caller pauses after finishing a phrase. While
      // words are still arriving (interim results), keep waiting.
      clearPauseTimer();
      if (accumulatedRef.current && !interim) {
        pauseTimerRef.current = setTimeout(() => {
          pauseTimerRef.current = null;
          stopListening();
        }, pauseMs);
      }
    };

    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    recognition.onerror = (event: any) => {
      clearPauseTimer();
      setListening(false);
      setInterimText("");
      accumulatedRef.current = "";
      shouldSubmitOnEndRef.current = false;
      const code: string = event?.error ?? "unknown";
      if (BENIGN_RECOGNITION_ERRORS.has(code)) return;
      setRecognitionError(
        `Microphone unavailable (${code}). You can type instead.`
      );
      setForceText(true);
    };

    recognition.onend = () => {
      clearPauseTimer();
      setListening(false);
      setInterimText("");
      if (shouldSubmitOnEndRef.current) {
        const text = accumulatedRef.current.trim();
        accumulatedRef.current = "";
        shouldSubmitOnEndRef.current = false;
        if (text) {
          onTranscript(text, "voice");
        }
        return;
      }
      accumulatedRef.current = "";
    };

    try {
      recognition.start();
      setListening(true);
    } catch {
      setRecognitionError("Microphone could not start. You can type instead.");
      setForceText(true);
    }
  }

  function stopListening() {
    clearPauseTimer();
    shouldSubmitOnEndRef.current = true;
    recognitionRef.current?.stop();
    setListening(false);
    setInterimText("");
  }

  // Leaving voice mode drops what was heard so far: the caller chose to type
  // it instead, so the pause timer must not send it as well.
  function switchToText() {
    clearPauseTimer();
    shouldSubmitOnEndRef.current = false;
    accumulatedRef.current = "";
    pendingListenRef.current = false;
    recognitionRef.current?.abort();
    recognitionRef.current = null;
    setListening(false);
    setInterimText("");
    setForceText(true);
  }

  function handleMicClick() {
    if (disabled) return;
    if (listening) {
      stopListening();
      return;
    }
    startListening();
  }

  // ── Text fallback path ────────────────────────────────────────────────────

  function handleSend() {
    const t = textInput.trim();
    if (!t) return;
    setTextInput("");
    onTranscript(t, "text");
  }

  function handleKeyDown(e: React.KeyboardEvent) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  }

  // ── Render ────────────────────────────────────────────────────────────────

  if (!showText) {
    return (
      <div className="flex flex-col items-center gap-3 py-4">
        {interimText && (
          <p className="text-sm text-gray-500 italic">"{interimText}…"</p>
        )}
        {recognitionError && (
          <p className="text-xs text-red-500">{recognitionError}</p>
        )}
        <button
          onClick={handleMicClick}
          aria-pressed={listening}
          disabled={disabled}
          className={[
            "w-20 h-20 rounded-full text-3xl shadow-lg transition-all select-none",
            listening
              ? "bg-red-500 text-white scale-110 ring-4 ring-red-300 animate-pulse"
              : "bg-blue-600 text-white hover:bg-blue-700 active:scale-95",
            disabled ? "opacity-40 cursor-not-allowed" : "cursor-pointer",
          ].join(" ")}
          title={listening ? "Stop microphone" : "Use microphone"}
        >
          {listening ? "🔴" : "🎙"}
        </button>
        <p className="text-xs text-gray-400">
          {listening ? "Listening… pause when you're done" : disabled ? "Waiting…" : "Tap to speak"}
        </p>
        <p className="text-xs text-gray-300">
          or{" "}
          <button
            className="underline"
            onClick={switchToText}
            disabled={disabled}
          >
            type instead
          </button>
        </p>
      </div>
    );
  }

  // Text fallback
  return (
    <div className="flex flex-col gap-2">
      {recognitionError && (
        <p className="text-xs text-red-500 px-1">{recognitionError}</p>
      )}
      <div className="flex gap-2 items-end">
        <textarea
          rows={2}
          value={textInput}
          onChange={(e) => setTextInput(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={disabled}
          placeholder="Type a message and press Enter (or click Send)…"
          className="flex-1 border rounded-lg px-3 py-2 text-sm resize-none focus:outline-none focus:ring-2 focus:ring-blue-400 disabled:opacity-50"
        />
        {speechSupported && (
          <button
            onClick={() => setForceText(false)}
            disabled={disabled}
            className="px-4 py-2 border rounded-lg text-sm font-medium hover:bg-gray-50 disabled:opacity-40 disabled:cursor-not-allowed"
          >
            Use microphone
          </button>
        )}
        <button
          onClick={handleSend}
          disabled={disabled || !textInput.trim()}
          className="px-4 py-2 bg-blue-600 text-white rounded-lg text-sm font-medium hover:bg-blue-700 disabled:opacity-40 disabled:cursor-not-allowed"
        >
          {disabled ? "…" : "Send"}
        </button>
      </div>
    </div>
  );
}
