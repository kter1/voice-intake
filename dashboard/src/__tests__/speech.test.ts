import { describe, expect, it } from "vitest";
import { pickVoice, rankVoices, scoreVoice, splitSentences } from "../speech";

function voice(name: string, lang = "en-US", isDefault = false): SpeechSynthesisVoice {
  return {
    name,
    lang,
    default: isDefault,
    localService: true,
    voiceURI: name,
  } as SpeechSynthesisVoice;
}

describe("voice selection", () => {
  it("prefers natural/neural, premium and Google voices over the OS default", () => {
    const voices = [
      voice("Albert", "en-US", true),
      voice("Samantha"),
      voice("Google US English"),
      voice("Microsoft Aria Online (Natural) - English (United States)"),
      voice("Ava (Premium)"),
    ];
    expect(rankVoices(voices).map((v) => v.name).slice(0, 3)).toEqual([
      "Microsoft Aria Online (Natural) - English (United States)",
      "Ava (Premium)",
      "Google US English",
    ]);
  });

  it("never prefers a novelty voice when a normal one exists", () => {
    const best = pickVoice([voice("Zarvox", "en-US", true), voice("Fred"), voice("Samantha")]);
    expect(best?.name).toBe("Samantha");
  });

  it("ignores non-English voices", () => {
    expect(scoreVoice(voice("Amélie", "fr-CA"))).toBeLessThan(0);
    expect(rankVoices([voice("Amélie", "fr-CA")])).toEqual([]);
  });

  it("honours a saved choice when that voice still exists", () => {
    const voices = [voice("Samantha"), voice("Google US English")];
    expect(pickVoice(voices, "Samantha")?.name).toBe("Samantha");
    expect(pickVoice(voices, "Gone Voice")?.name).toBe("Google US English");
  });
});

describe("splitSentences", () => {
  it("splits on sentence punctuation and keeps it", () => {
    expect(
      splitSentences("Hi there! You're speaking with an AI assistant. What can I do for you today?"),
    ).toEqual(["Hi there!", "You're speaking with an AI assistant.", "What can I do for you today?"]);
  });

  it("keeps abbreviations with the sentence that follows", () => {
    expect(splitSentences("Dr. Lee can see you Tuesday. Does that work?")).toEqual([
      "Dr. Lee can see you Tuesday.",
      "Does that work?",
    ]);
  });

  it("keeps a trailing fragment without punctuation", () => {
    expect(splitSentences("Thanks. One moment")).toEqual(["Thanks.", "One moment"]);
  });
});
