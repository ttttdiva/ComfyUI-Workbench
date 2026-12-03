import type { LibraryAsset } from "../api/coreTypes";
import type { CreationArtifact, CreationArtifactCreateInput, CreationArtifactOutput } from "../api/creationArtifactsClient";

export interface VideoFrameCapture {
  source: CreationArtifactOutput;
  file: File;
  timestampMs: number;
  width: number;
  height: number;
}

export interface VideoFrameContext {
  version: 1;
  capture_method: "browser_decoded_frame";
  edit_scope: "single_frame";
  source_asset_id: string;
  source_output_version_id: string;
  source_checksum: string;
  timestamp_ms: number;
  frame_asset_id: string;
  frame_checksum: string;
  width: number;
  height: number;
}

const hasChecksum = (value: unknown): value is string => typeof value === "string" && /^[a-f0-9]{64}$/i.test(value);
const dimension = (value: unknown): value is number => Number.isInteger(value) && Number(value) > 0 && Number(value) <= 16384;

export function videoFrameDraftInput(capture: VideoFrameCapture, asset: LibraryAsset): CreationArtifactCreateInput {
  const { source } = capture;
  if (source.media !== "video" || source.status !== "succeeded" || !source.assetId || !source.outputVersionId || !hasChecksum(source.checksum)) throw new Error("動画の不変参照が不足しています。履歴を再読込してください。");
  if (!Number.isFinite(capture.timestampMs) || capture.timestampMs < 0 || (source.durationMs != null && capture.timestampMs > source.durationMs)) throw new Error("選択時刻が動画の範囲外です。");
  if (asset.state !== "ready" || asset.mediaType !== "picture" || asset.mimeType !== "image/png" || !hasChecksum(asset.checksum) || !dimension(asset.width) || !dimension(asset.height) || asset.width !== capture.width || asset.height !== capture.height) throw new Error("取得フレームの寸法・checksumを確認できません。");
  const target = { source_type: "asset" as const, reference_id: asset.assetId, checksum: asset.checksum, role: "reference" };
  const context: VideoFrameContext = {
    version: 1, capture_method: "browser_decoded_frame", edit_scope: "single_frame",
    source_asset_id: source.assetId, source_output_version_id: source.outputVersionId, source_checksum: source.checksum,
    timestamp_ms: capture.timestampMs, frame_asset_id: asset.assetId, frame_checksum: asset.checksum, width: asset.width, height: asset.height,
  };
  return {
    media: "image", label: `動画フレーム · ${(capture.timestampMs / 1000).toFixed(3)}s`,
    prompt: "A still image preserving the selected video frame, subject and background.",
    references: [target, { source_type: "output_version", reference_id: source.outputVersionId, checksum: source.checksum, role: "source_asset" }],
    settings: { width: asset.width, height: asset.height, video_frame_context: context, preview_conversation_context: { kind: "image", target_reference: target, owns_target_reference: true } },
    idempotencyKey: `video-frame:${source.outputVersionId}:${capture.timestampMs}:${asset.checksum}`,
  };
}

/** 保存済み文脈を不変Assetの参照と照合する。任意URLや偽OutputVersionを作らない。 */
export function videoFramePreview(artifact?: CreationArtifact, assets: LibraryAsset[] = []): CreationArtifactOutput | undefined {
  if (artifact?.media !== "image" || artifact.latestOutput) return undefined;
  const context = artifact.settings.video_frame_context as VideoFrameContext | undefined;
  if (!context || context.version !== 1 || context.capture_method !== "browser_decoded_frame" || context.edit_scope !== "single_frame" || !Number.isFinite(context.timestamp_ms) || context.timestamp_ms < 0 || !hasChecksum(context.source_checksum) || !hasChecksum(context.frame_checksum) || !dimension(context.width) || !dimension(context.height)) return undefined;
  const pinned = (id: string, checksum: string, type: string) => artifact.references.some(pin => pin.reference_id === id && pin.checksum === checksum && pin.source_type === type);
  if (!pinned(context.source_output_version_id, context.source_checksum, "output_version") || !pinned(context.frame_asset_id, context.frame_checksum, "asset")) return undefined;
  if (!assets.some(item => item.assetId === context.source_asset_id && item.checksum === context.source_checksum && item.state === "ready" && item.mediaType === "video")) return undefined;
  const asset = assets.find(item => item.assetId === context.frame_asset_id && item.checksum === context.frame_checksum && item.state === "ready" && item.mediaType === "picture" && (item.width == null || item.width === context.width) && (item.height == null || item.height === context.height));
  if (!asset?.contentUrl) return undefined;
  return { sourceKind: "video_frame", media: "image", status: "ready", assetId: asset.assetId, checksum: asset.checksum, assetRoute: asset.contentUrl, width: context.width, height: context.height, mimeType: asset.mimeType, label: artifact.label, createdAt: artifact.createdAt, updatedAt: artifact.updatedAt };
}

export async function captureVideoFrame(video: HTMLVideoElement, source: CreationArtifactOutput, isCurrent: () => boolean): Promise<VideoFrameCapture> {
  if (!isCurrent() || video.readyState < 2 || video.seeking || !dimension(video.videoWidth) || !dimension(video.videoHeight)) throw new Error("フレームが読み込み中です。再生位置を止めてから試してください。");
  video.pause();
  const timestampMs = Math.round(video.currentTime * 1000);
  const width = video.videoWidth; const height = video.videoHeight;
  const canvas = document.createElement("canvas"); canvas.width = width; canvas.height = height;
  const context = canvas.getContext("2d");
  if (!context) throw new Error("フレームを取得できません。");
  context.drawImage(video, 0, 0, width, height);
  const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(value => value ? resolve(value) : reject(new Error("フレームをPNGに変換できません。")), "image/png"));
  if (!isCurrent()) throw new Error("選択動画が変わりました。現在の動画からフレームを選び直してください。");
  return { source, timestampMs, width, height, file: new File([blob], `video-frame-${timestampMs}ms.png`, { type: "image/png" }) };
}
