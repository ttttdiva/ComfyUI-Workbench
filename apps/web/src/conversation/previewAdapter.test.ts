import { describe, expect, it } from "vitest";
import { prepareImagePreviewState, previewSelectionKey, samePreviewState } from "./previewAdapter";
import type { LibraryAsset } from "../api/coreTypes";
import type { CreationArtifactOutput } from "../api/creationArtifactsClient";

const checksum = "a".repeat(64);
const output: CreationArtifactOutput = { assetId: "ast_source", outputVersionId: "outv_source", checksum, media: "image", status: "succeeded", createdAt: "", updatedAt: "" };
const assets = [{ assetId: "ast_source", checksum, state: "ready", mediaType: "picture" }] as LibraryAsset[];
describe("同じAssetのrole切替は1Asset1pin", () => {
  it.each(["reference", "vibe", "inpaint"])("既存の %s をimg2imgに置換し別Assetを保持する", role => {
    const existing = { source_type: "asset" as const, reference_id: "ast_source", checksum, role };
    const auxiliary = { ...existing, reference_id: "ast_aux", role: "vibe" };
    const next = prepareImagePreviewState(output, assets, { references: [auxiliary, existing] }, ["image-to-image"]);
    expect(next.references).toEqual([auxiliary, { ...existing, role: "image-to-image" }]);
    expect(new Set(next.references?.map(pin => `${pin.source_type}:${pin.reference_id}`)).size).toBe(next.references?.length);
  });
  it("inpaintへ変更するときにも同じAssetの別roleを追加しない", () => {
    const next = prepareImagePreviewState(output, assets, { references: [{ source_type: "asset", reference_id: "ast_source", checksum, role: "reference" }], settings: { image_semantics: { inpaint: { assetId: "ast_source", maskAssetId: "ast_mask" } } } }, ["inpaint"]);
    expect(next.references).toEqual([{ source_type: "asset", reference_id: "ast_source", checksum, role: "inpaint" }]);
  });
});
describe("中央プレビューの会話参照adapter", () => {
  it("実APIのserver設定と同じcontrolはkey順やundefinedだけで別CASにしない", () => {
    const settings = { provider_id: "manual", model_id: "manual", external_egress_approved: false, width: 768, height: 1024, image_semantics: { inpaint: { assetId: "ast_source", maskAssetId: "ast_mask" } } };
    const reversed = Object.fromEntries(Object.entries(settings).reverse());
    expect(samePreviewState({ settings }, { settings: { ...reversed, unused: undefined } })).toBe(true);
    expect(samePreviewState({ settings }, { settings: { ...settings, width: 1024 } })).toBe(false);
  });
  it("表示画像を生成用img2img参照へ固定し、他の参照と設定を保持する", () => {
    const state = prepareImagePreviewState(output, assets, { references: [{ reference_id: "ast_style", checksum, source_type: "asset", role: "vibe" }], settings: { seed: 12345 } }, ["image-to-image"]);
    expect(state.references).toEqual(expect.arrayContaining([{ reference_id: "ast_source", checksum, role: "image-to-image", source_type: "asset" }]));
    expect(state.references).toHaveLength(2);
    expect(state.settings).toMatchObject({ seed: 12345, image_semantics: { imageToImage: { assetId: "ast_source" } } });
  });
  it("参照画像のみ対応するモデルはgeneric referenceとして固定する", () => {
    expect(prepareImagePreviewState(output, assets, {}, ["reference"]).references?.[0].role).toBe("reference");
  });
  it("A→B→Cで会話由来の参照だけを置換し、補助参照を保持する", () => {
    const auxiliary = { reference_id: "ast_auxiliary", checksum, source_type: "asset" as const, role: "reference" };
    let state = { references: [auxiliary], settings: {} };
    for (const name of ["A", "B", "C"]) {
      const selected = { ...output, assetId: `ast_${name}`, outputVersionId: `outv_${name}` };
      const library = [{ ...assets[0], assetId: selected.assetId }];
      state = prepareImagePreviewState(selected, library, state, ["reference"]) as typeof state;
      expect(state.references).toEqual([auxiliary, { reference_id: selected.assetId, checksum, role: "reference", source_type: "asset" }]);
    }
  });
  it("元からユーザーが追加した同じ参照は会話対象を切り替えても消さない", () => {
    const auxiliary = { reference_id: output.assetId!, checksum, source_type: "asset" as const, role: "reference" };
    const first = prepareImagePreviewState(output, assets, { references: [auxiliary] }, ["reference"]);
    const next = { ...output, assetId: "ast_next", outputVersionId: "outv_next" };
    const second = prepareImagePreviewState(next, [...assets, { ...assets[0], assetId: next.assetId }], first, ["reference"]);
    expect(second.references).toContainEqual(auxiliary);
    expect(second.references).toHaveLength(2);
  });
  it.each([[[]], [["vibe"]]])("対応しないモデルを送信前に拒否する %j", roles => {
    expect(() => prepareImagePreviewState(output, assets, {}, roles)).toThrow(/対応していません/);
  });
  it("checksumの異なるAssetと不変OutputVersion欠落を拒否する", () => {
    expect(() => prepareImagePreviewState({ ...output, checksum: "b".repeat(64) }, assets, {}, ["reference"])).toThrow(/checksum/);
    expect(() => prepareImagePreviewState({ ...output, outputVersionId: undefined }, assets, {}, ["reference"])).toThrow(/不変参照/);
  });
  it("同じ画像のマスクを保持し、別画像のマスクへ流用しない", () => {
    const state = { settings: { image_semantics: { inpaint: { assetId: "ast_source", maskAssetId: "ast_mask", addOriginalImage: true } } } };
    expect(prepareImagePreviewState(output, assets, state, ["inpaint"]).settings).toMatchObject(state.settings);
    expect(() => prepareImagePreviewState(output, assets, state, ["image-to-image"])).toThrow(/対応していません/);
    expect(() => prepareImagePreviewState(output, assets, { settings: { image_semantics: { inpaint: { assetId: "ast_other" } } } }, ["image-to-image"])).toThrow(/元画像/);
  });
  it("選択identityはAsset・OutputVersion・checksumの切替を検出する", () => {
    expect(previewSelectionKey(output)).not.toBe(previewSelectionKey({ ...output, outputVersionId: "outv_new" }));
    expect(previewSelectionKey(output)).not.toBe(previewSelectionKey({ ...output, checksum: "b".repeat(64) }));
  });
});
