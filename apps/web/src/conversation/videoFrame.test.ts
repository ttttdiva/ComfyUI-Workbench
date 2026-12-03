import { describe, expect, it } from "vitest";
import { videoFrameDraftInput, videoFramePreview, type VideoFrameCapture } from "./videoFrame";
import { prepareImagePreviewState } from "./previewAdapter";
import type { LibraryAsset } from "../api/coreTypes";
import type { CreationArtifact } from "../api/creationArtifactsClient";

const sourceChecksum = "a".repeat(64); const frameChecksum = "b".repeat(64);
const capture: VideoFrameCapture = { source: { media: "video", status: "succeeded", assetId: "ast_video", outputVersionId: "outv_video", checksum: sourceChecksum, durationMs: 1625, width: 768, height: 768, createdAt: "", updatedAt: "" }, timestampMs: 500, width: 768, height: 768, file: new File(["synthetic"], "frame.png", { type: "image/png" }) };
const asset: LibraryAsset = { assetId: "ast_frame", label: "Frame", mediaType: "picture", mimeType: "image/png", state: "ready", width: 768, height: 768, checksum: frameChecksum, contentUrl: "/api/v1/assets/ast_frame/content" };
const videoAsset: LibraryAsset = { ...asset, assetId: capture.source.assetId!, checksum: sourceChecksum, mediaType: "video", mimeType: "video/mp4" };
const library = [asset, videoAsset];
function artifact(): CreationArtifact { const input = videoFrameDraftInput(capture, asset); return { ...input, label: input.label!, id: "pdr_frame", status: "draft", revisionId: "prv_frame", revisionChecksum: "c".repeat(64), revision: 1, references: input.references!, settings: input.settings!, outputIds: [], outputCount: 0, createdAt: "", updatedAt: "" }; }

describe("動画フレームの不変文脈と既存Image経路", () => {
  it("再読込で元動画と時刻を保持し、OutputVersionを捏造せずready Assetを表示する", () => {
    const stored = JSON.parse(JSON.stringify(artifact())) as CreationArtifact;
    const preview = videoFramePreview(stored, library);
    expect(preview).toMatchObject({ sourceKind: "video_frame", status: "ready", assetId: asset.assetId, checksum: frameChecksum, width: 768, height: 768 });
    expect(preview?.outputVersionId).toBeUndefined(); expect(preview?.runId).toBeUndefined();
    expect(stored.settings.video_frame_context).toMatchObject({ timestamp_ms: 500, edit_scope: "single_frame", capture_method: "browser_decoded_frame", source_checksum: sourceChecksum });
    const prepared = prepareImagePreviewState(preview!, library, stored, ["image-to-image"]);
    expect(prepared.references?.filter(pin => pin.role !== "source_asset")).toEqual([{ reference_id: asset.assetId, checksum: frameChecksum, source_type: "asset", role: "image-to-image" }]);
    expect(prepared.references?.filter(pin => pin.role === "source_asset")).toHaveLength(1);
    expect(prepared.settings).toMatchObject({ image_semantics: { imageToImage: { assetId: asset.assetId } }, video_frame_context: { source_checksum: sourceChecksum } });
  });
  it("生成された新画像を選択するとフレーム参照だけを置換し元動画の来歴を残す", () => {
    const stored = artifact(); const preview = videoFramePreview(stored, library)!;
    const first = prepareImagePreviewState(preview, library, stored, ["reference"]);
    const generated = { ...preview, sourceKind: undefined, outputVersionId: "outv_edited", assetId: "ast_edited", checksum: "d".repeat(64), status: "succeeded" };
    const second = prepareImagePreviewState(generated, [...library, { ...asset, assetId: generated.assetId, checksum: generated.checksum }], first, ["reference"]);
    expect(second.references?.filter(pin => pin.role !== "source_asset")).toHaveLength(1);
    expect(second.references?.filter(pin => pin.role === "source_asset")).toEqual(stored.references.filter(pin => pin.role === "source_asset"));
  });
  it.each([{ checksum: "d".repeat(64) }, { width: 640 }, { state: "quarantined" }, { mimeType: "image/jpeg" }])("誤ったupload応答を作品にしない %j", invalid => {
    const modified = { ...asset, ...invalid } as LibraryAsset;
    if ("checksum" in invalid) { modified.checksum = "bad"; }
    expect(() => videoFrameDraftInput(capture, modified)).toThrow();
  });
  it.each(["frame_checksum", "source_checksum", "source_output_version_id", "width"])("保存文脈 %s が改変されていたら送信対象にしない", field => {
    const stored = artifact(); (stored.settings.video_frame_context as Record<string, unknown>)[field] = "invalid";
    expect(videoFramePreview(stored, library)).toBeUndefined();
  });
  it("動画の範囲外時刻とOutputVersion欠落を拒否する", () => {
    expect(() => videoFrameDraftInput({ ...capture, timestampMs: 1626 }, asset)).toThrow(/範囲外/);
    expect(() => videoFrameDraftInput({ ...capture, source: { ...capture.source, outputVersionId: undefined } }, asset)).toThrow(/不変参照/);
  });
  it("履歴の生成結果をフレームpreviewで覆わない", () => {
    const stored = artifact(); stored.latestOutput = { ...capture.source, media: "image" };
    expect(videoFramePreview(stored, library)).toBeUndefined();
  });
  it("upload/listに寸法が無くても保存時にserver inspectで照合した寸法を再表示する", () => {
    const stored = artifact(); const withoutDimensions = { ...asset, width: undefined, height: undefined };
    expect(videoFramePreview(stored, [withoutDimensions, videoAsset])).toMatchObject({ width: 768, height: 768, checksum: frameChecksum });
    expect(videoFramePreview(stored, [{ ...asset, width: 640 }, videoAsset])).toBeUndefined();
  });
});
