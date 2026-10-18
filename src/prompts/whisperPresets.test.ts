import { expect, test } from "bun:test";
import {
  getPredefinedWhisperPrompt,
  resolveWhisperPrompt,
} from "./whisperPresets";

test("predefined prompts are available for each language offered in Whisper settings", () => {
  for (const language of ["en", "es", "fr", "de", "it", "pt", "ru", "ja", "ko", "zh"]) {
    expect(getPredefinedWhisperPrompt(language).trim().length).toBeGreaterThan(0);
  }
  expect(getPredefinedWhisperPrompt("auto")).toBe("");
});

test("prompt resolution uses only the selected mode and language", () => {
  expect(resolveWhisperPrompt({
    promptMode: "none",
    prompt: "ignored custom prompt",
    language: "fr",
  })).toBe("");

  expect(resolveWhisperPrompt({
    promptMode: "predefined",
    prompt: "ignored custom prompt",
    language: "fr",
  })).toContain("Transcription de texte technique");
  expect(resolveWhisperPrompt({ promptMode: "predefined", language: "auto" })).toBe("");

  expect(resolveWhisperPrompt({
    promptMode: "custom",
    prompt: "  termes français  ",
    language: "fr",
  })).toBe("termes français");
  expect(resolveWhisperPrompt({ prompt: "legacy prompt", language: "fr" })).toBe("");
});
