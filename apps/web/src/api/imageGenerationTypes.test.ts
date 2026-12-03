import { describe, expect, it } from "vitest";
import { flux3KleinSizePresets, isFlux3KleinImageSelection, isPh3ImageSelection, type ImageModelSelection } from "./imageGenerationTypes";

const base = { imageModelSelectionId: "ims_other", label: "Model", available: true, issues: [], controls: [] } as unknown as ImageModelSelection;
const withControls = (ids: string[], extra: Partial<ImageModelSelection> = {}) => ({ ...base, ...extra, controls: ids.map(id => ({ id, label: id, type: "boolean" })) } as unknown as ImageModelSelection);

describe("画像モデル種別の判定", () => {
  it("P-H3はプロンプト拡張controlを持ってもFLUX3 Kleinとして扱わない", () => {
    const ph3 = withControls(["width", "height", "seed", "prompt_upsampling_enabled"], { imageModelSelectionId: "ims_1899d4cc4e1137c74fe627048ac4a473" });
    expect(isPh3ImageSelection(ph3)).toBe(true);
    expect(isFlux3KleinImageSelection(ph3)).toBe(false);
    expect(flux3KleinSizePresets(ph3)).toEqual([]);
  });
  it("workflow keyを持たないFLUX3系selectionは従来どおりcontrolから判定する", () => {
    const flux = withControls(["prompt_upsampling_enabled", "face_refine_enabled"]);
    expect(isPh3ImageSelection(flux)).toBe(false);
    expect(isFlux3KleinImageSelection(flux)).toBe(true);
  });
});
