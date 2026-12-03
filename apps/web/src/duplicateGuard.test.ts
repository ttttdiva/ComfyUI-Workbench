import { describe, expect, it } from "vitest";
import { generationFingerprint, hasFixedSeed, shouldWarnDuplicate } from "./duplicateGuard";

const base = { prompt: "1girl ", negativePrompt: "lowres", imageModelSelectionId: "sel_a", generationSettings: { steps: 28, seed: 7 }, inputAssetIds: ["ast_1"], idempotencyKey: "a" };

describe("duplicate generation guard", () => {
  it("ignores volatile transport fields and key order", () => {
    expect(generationFingerprint(base)).toBe(generationFingerprint({ ...base, idempotencyKey: "b", generationSettings: { seed: 7, steps: 28 }, prompt: "1girl" }));
    expect(generationFingerprint(base)).not.toBe(generationFingerprint({ ...base, inputAssetIds: ["ast_2"] }));
  });

  it("warns only for a fixed seed that is pending or just submitted", () => {
    const previous = { fingerprint: generationFingerprint(base), submittedAt: 1_000, status: "succeeded" };
    expect(shouldWarnDuplicate(previous, base, 5_000)).toBe(true);
    expect(shouldWarnDuplicate(previous, base, 60_000)).toBe(false);
    expect(shouldWarnDuplicate({ ...previous, status: "running" }, base, 60_000)).toBe(true);
    expect(shouldWarnDuplicate(previous, { ...base, generationSettings: { steps: 28 } }, 5_000)).toBe(false);
    expect(shouldWarnDuplicate(previous, { ...base, prompt: "1boy" }, 5_000)).toBe(false);
    expect(shouldWarnDuplicate(undefined, base, 5_000)).toBe(false);
    expect(hasFixedSeed({ seed: 3 })).toBe(true);
    expect(hasFixedSeed({ generationSettings: { seed: -1 } })).toBe(false);
  });
});
