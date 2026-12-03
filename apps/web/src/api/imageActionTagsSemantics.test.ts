import { describe, expect, it } from "vitest";
import {
  assertImageSemanticsCapabilities,
  imageSemanticsCapabilityIssue,
  mapImageSemantics,
  normalizeImageSemantics,
  restoreImageSemantics,
  snakeImageSemantics,
} from "./imageGenerationSemantics";
import type { ImageGenerationSemantics } from "./imageGenerationTypes";

const semantics: ImageGenerationSemantics = {
  characters: [{ prompt: "girl", negativePrompt: "", actionTags: ["source#smiling", "target#pointing"] }],
  preserveCharacterOrder: true,
  vibes: [],
};

describe("image action-tag semantic mapping", () => {
  it("roundtrips ordered raw tags and omits empty tags for legacy byte compatibility", () => {
    const body = snakeImageSemantics(semantics);
    expect(body?.characters).toEqual([{
      prompt: "girl",
      negative_prompt: "",
      action_tags: ["source#smiling", "target#pointing"],
    }]);
    expect(mapImageSemantics(body)).toEqual(semantics);
    expect(restoreImageSemantics(body)).toEqual(semantics);

    const empty = snakeImageSemantics({ characters: [{ prompt: "girl", actionTags: [] }], preserveCharacterOrder: true, vibes: [] });
    expect(empty?.characters).toEqual([{ prompt: "girl", negative_prompt: "" }]);
  });

  it("rejects action tags explicitly when the selected capability does not support them", () => {
    const unsupported = { characterActionTags: false } as const;
    expect(imageSemanticsCapabilityIssue(semantics, unsupported)).toMatch(/does not support NovelAI action tags/);
    expect(() => assertImageSemanticsCapabilities(semantics, unsupported)).toThrow(/does not support NovelAI action tags/);
    expect(() => snakeImageSemantics(semantics, unsupported)).toThrow(/does not support NovelAI action tags/);
    expect(() => normalizeImageSemantics(semantics, unsupported)).toThrow(/does not support NovelAI action tags/);
    expect(imageSemanticsCapabilityIssue(semantics, { characterActionTags: true })).toBeUndefined();
  });
});
