import type { AssistantArtifact } from "../api/assistantEditingTypes";
import type { LibraryAsset } from "../api/coreTypes";
import type { CreationArtifactDraftState, CreationArtifactOutput } from "../api/creationArtifactsClient";
import type { ImageGenerationSemantics } from "../api/imageGenerationTypes";
import type { GenerationReferencePin } from "../api/assistantEditingTypes";
import { videoFramePreview } from "./videoFrame";
import type { CreationArtifact } from "../api/creationArtifactsClient";
import { requestsMaskedEdit } from "./localEdit";

/** UI選択だけを運ぶ。履歴、proposal、Runは既存APIが所有する。 */
export interface PreviewConversationBinding {
  key: string;
  label: string;
  blockedReason?: string;
  prepare: (instruction?: string, signal?: AbortSignal) => Promise<AssistantArtifact>;
  editRegion?: () => void;
  generate: (revision: AssistantArtifact) => void | Promise<void>;
  generateReady: boolean;
  generateReason?: string;
}

export function previewSelectionKey(output?: CreationArtifactOutput): string {
  return output ? `${output.media}:${output.assetId ?? ""}:${output.outputVersionId ?? ""}:${output.checksum ?? ""}` : "draft";
}

/** JSON objectの順序差・未定義値だけでCAS revisionを進めない。配列順は保持する。 */
export function samePreviewState(a: CreationArtifactDraftState, b: CreationArtifactDraftState): boolean {
  const ordered = (value: unknown): unknown => Array.isArray(value) ? value.map(ordered) : value && typeof value === "object" ? Object.fromEntries(Object.entries(value).filter(([, child]) => child !== undefined).sort(([left], [right]) => left.localeCompare(right)).map(([key, child]) => [key, ordered(child)])) : value;
  return JSON.stringify(ordered({ negative: a.negative ?? "", references: a.references ?? [], settings: a.settings ?? {} })) === JSON.stringify(ordered({ negative: b.negative ?? "", references: b.references ?? [], settings: b.settings ?? {} }));
}

/** モデルの実capabilityに従って現在の画像を既存semantic経路へ固定する。 */
export function prepareImagePreviewState(output: CreationArtifactOutput, assets: LibraryAsset[], state: CreationArtifactDraftState, roles: string[], instruction?: string): CreationArtifactDraftState {
  const frame = output.sourceKind === "video_frame" ? videoFramePreview({ media: "image", settings: state.settings ?? {}, references: state.references ?? [] } as CreationArtifact, assets) : undefined;
  const validFrame = Boolean(frame && frame.assetId === output.assetId && frame.checksum === output.checksum && frame.width === output.width && frame.height === output.height);
  if (output.media !== "image" || !(validFrame ? output.status === "ready" : output.status === "succeeded" && output.outputVersionId) || !output.assetId || !/^[a-f0-9]{64}$/i.test(output.checksum ?? "")) {
    throw new Error("選択画像の不変参照を確認できません。履歴を再読み込みしてください。");
  }
  const asset = assets.find(item => item.assetId === output.assetId && item.state === "ready" && item.mediaType === "picture" && item.checksum === output.checksum);
  if (!asset) throw new Error("選択画像とAssetのchecksumが一致しません。再読み込みしてください。");
  const settings = { ...state.settings };
  const semantics = settings.image_semantics as ImageGenerationSemantics | undefined;
  const masked = semantics?.inpaint?.assetId === asset.assetId;
  const role = masked || requestsMaskedEdit(instruction) && roles.includes("inpaint") ? roles.includes("inpaint") ? "inpaint" : undefined : roles.includes("image-to-image") ? "image-to-image" : roles.includes("reference") ? "reference" : undefined;
  if (!role) throw new Error("選択モデルは画像参照に対応していません。対応モデルを選択してください。");
  if (semantics?.inpaint && !masked) throw new Error("マスクの元画像が現在のプレビューと異なります。マスクを描き直してください。");
  const previous = settings.preview_conversation_context as { target_reference?: GenerationReferencePin; owns_target_reference?: boolean } | undefined;
  const samePin = (a: GenerationReferencePin, b?: GenerationReferencePin) => Boolean(b && a.source_type === b.source_type && a.reference_id === b.reference_id && a.checksum === b.checksum && a.role === b.role);
  let references = (state.references ?? []).filter(item => !(previous?.owns_target_reference && samePin(item, previous.target_reference)) && !(role === "image-to-image" && item.role === "image-to-image"));
  const target: GenerationReferencePin = { reference_id: asset.assetId, checksum: asset.checksum, role, source_type: "asset" };
  const existingIndex = references.findIndex(item => item.source_type === "asset" && item.reference_id === asset.assetId);
  const ownsTarget = existingIndex < 0;
  if (ownsTarget) references.push(target);
  else references = references.filter((item, index) => item.source_type !== "asset" || item.reference_id !== asset.assetId || index === existingIndex).map((item, index) => index === existingIndex ? target : item);
  const editScope = requestsMaskedEdit(instruction) || (settings.preview_conversation_context as { edit_scope?: string } | undefined)?.edit_scope === "masked" ? "masked" : undefined;
  settings.preview_conversation_context = { ...previous, kind: "image", target_reference: target, owns_target_reference: ownsTarget, output_version_id: output.outputVersionId, edit_scope: editScope };
  if (role === "image-to-image") settings.image_semantics = {
    characters: [], preserveCharacterOrder: true, vibes: [], ...semantics,
    imageToImage: { assetId: asset.assetId, strength: semantics?.imageToImage?.assetId === asset.assetId ? semantics.imageToImage.strength : 0.7, noise: 0 },
  } satisfies ImageGenerationSemantics;
  return { ...state, references, settings };
}
