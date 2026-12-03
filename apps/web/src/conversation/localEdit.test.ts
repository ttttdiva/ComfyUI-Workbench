import { describe, expect, it } from "vitest";
import { maskedEditIssue, requestsMaskedEdit, segmentationTarget } from "./localEdit";
import { prepareImagePreviewState } from "./previewAdapter";
import type { LibraryAsset } from "../api/coreTypes";
import type { CreationArtifactOutput } from "../api/creationArtifactsClient";

describe("明示した局所編集はマスクなし全体生成へ落とさない", () => {
  it.each(["目だけ開いて、口と胴体はそのまま", "目を開けて他を保持", "目を開けて、他はそのまま", "この部分を修正", "Change only the eyes; keep the mouth unchanged"])("局所指示: %s", text => expect(requestsMaskedEdit(text)).toBe(true));
  it("対象を意味名へ解決し、保持対象や固定座標を混ぜない", () => {
    expect(segmentationTarget("目を開けて、他はそのまま")).toBe("eyes");
    expect(segmentationTarget("口だけ変えて、目はそのまま")).toBe("mouth");
    expect(segmentationTarget("Change only the red car into a blue car; keep everything else")).toBe("red car");
    expect(segmentationTarget("選択範囲だけ修正")).toBeUndefined();
  });
  it("局所範囲をcanonical設定へ保持し、マスク未指定を拒否する", () => {
    const output = { media: "image", status: "succeeded", assetId: "ast_source", outputVersionId: "outv_source", checksum: "a".repeat(64) } as CreationArtifactOutput;
    const assets = [{ mediaType: "picture", state: "ready", assetId: output.assetId, checksum: output.checksum }] as LibraryAsset[];
    const state = prepareImagePreviewState(output, assets, {}, ["inpaint"], "目だけ開いて");
    expect(state.settings).toMatchObject({ preview_conversation_context: { edit_scope: "masked" } });
    expect(maskedEditIssue(state.settings!, state.references!)).toContain("マスク");
    state.settings!.image_semantics = { inpaint: { assetId: output.assetId, maskAssetId: "ast_mask", addOriginalImage: true } };
    expect(maskedEditIssue(state.settings!, state.references!)).toContain("不変参照");
    state.references!.push({ reference_id: "ast_mask", checksum: "b".repeat(64), source_type: "asset", role: "mask" });
    expect(maskedEditIssue(state.settings!, state.references!)).toBeUndefined();
    state.settings!.image_semantics = {};
    expect(maskedEditIssue(state.settings!, state.references!)).toContain("マスク");
  });
  it("通常の別案は局所指示にしない", () => expect(requestsMaskedEdit("別の構図で描いて")).toBe(false));
});
