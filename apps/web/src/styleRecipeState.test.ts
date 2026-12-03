import { describe, expect, it } from "vitest";
import { resolveStylePreset, resolveStyleReference, stylePresetKey } from "./styleRecipeState";

const pin = { preset_id: "pst_example123", revision: 2, checksum: "a".repeat(64) };
const presets = [{ presetId: pin.preset_id, revision: 3, checksum: "b".repeat(64) }];
const current = { asset_id: "ast_reference1", checksum: "a".repeat(64), role: "vibe" as const, strength: 0.6, information_extracted: 1 };
const controls = { role: "style" as const, strength: 0.4, information_extracted: 0.8 };

describe("Style immutable resource pins", () => {
  it("keeps the pinned preset revision when the catalog advances", () => {
    expect(resolveStylePreset(pin, stylePresetKey(pin), presets)).toEqual(pin);
  });
  it("changes revision only on explicit selection", () => {
    expect(resolveStylePreset(pin, `${pin.preset_id}:3`, presets)).toEqual({ preset_id: pin.preset_id, revision: 3, checksum: "b".repeat(64) });
  });
  it("does not turn an unavailable preset into no preset", () => {
    expect(() => resolveStylePreset(null, "pst_missing:1", [])).toThrow();
    expect(resolveStylePreset(pin, "", presets)).toBeNull();
  });
  it("keeps the saved asset checksum while adjusting reference controls", () => {
    expect(resolveStyleReference(current, current.asset_id, [], controls)).toEqual([{ ...current, ...controls }]);
    expect(current.strength).toBe(0.6);
  });
  it("does not silently drop an unavailable new reference", () => {
    expect(() => resolveStyleReference(current, "ast_missing1", [], controls)).toThrow();
  });
  it("accepts only ready images for new references", () => {
    const image = { assetId: "ast_newimage1", checksum: "c".repeat(64), state: "ready" as const, mimeType: "image/png" };
    expect(resolveStyleReference(current, image.assetId, [image], controls)[0].checksum).toBe(image.checksum);
    expect(() => resolveStyleReference(current, image.assetId, [{ ...image, mimeType: "video/mp4" }], controls)).toThrow();
  });
  it("allows explicit reference removal", () => {
    expect(resolveStyleReference(current, "", [], controls)).toEqual([]);
  });
});
