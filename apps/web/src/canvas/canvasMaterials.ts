/**
 * Pure, browser-only projection for the Project Materials tray.
 *
 * A material is a presentation item, not a new domain object.  The tray may
 * place an existing Asset or OutputVersion on a Canvas, but it must never copy
 * bytes, call an upload API, or expose storage paths/credentials.  The
 * adapters below intentionally accept small structural records so they can be
 * used with the existing Library, Gallery, Storyboard, Preset, and Template
 * DTOs without making those APIs depend on Canvas.
 */

export type CanvasMaterialOrigin = "asset" | "generated" | "history" | "storyboard" | "preset" | "template";

export interface CanvasMaterial {
  key: string;
  origin: CanvasMaterialOrigin;
  title: string;
  sourceType?: "asset" | "output_version";
  sourceId?: string;
  sourceChecksum?: string;
  assetId?: string;
  outputVersionId?: string;
  mediaType?: "picture" | "video" | "audio";
  mimeType?: string;
  previewUrl?: string;
  thumbnailUrl?: string;
  createdAt?: string;
  placeable: boolean;
  disabledReason?: string;
}

export const CANVAS_MATERIAL_DISABLED_REASONS = {
  sourceMissing: "A canonical Asset or OutputVersion source is required.",
  invalidSource: "The material source is not a canonical Asset or OutputVersion.",
  assetTrashed: "The Asset is trashed and cannot be placed.",
  assetQuarantined: "The Asset is quarantined and cannot be placed.",
  assetNotReady: "The Asset is not ready and cannot be placed.",
  unsafeSource: "Raw URLs, paths, credentials, and storage handles cannot be placed.",
  unsafePreview: "The media preview is not a protected same-origin route.",
} as const;

type CanvasMaterialSourceType = "asset" | "output_version";
type CanvasMaterialState = "uploading" | "ready" | "quarantined" | "trashed" | string;

/**
 * Deliberately structural input.  LibraryAsset/CoreGalleryItem and the
 * sequence/preset/template DTOs are assignable to this shape, while optional
 * transport-like fields let the projection fail closed when a malformed or
 * legacy record contains a raw URL/path/credential.
 */
export interface CanvasMaterialSource {
  id?: string | null;
  key?: string | null;
  presetId?: string | null;
  templateId?: string | null;
  title?: string | null;
  name?: string | null;
  label?: string | null;
  origin?: CanvasMaterialOrigin;
  sourceType?: CanvasMaterialSourceType | null;
  sourceId?: string | null;
  sourceChecksum?: string | null;
  checksum?: string | null;
  assetId?: string | null;
  outputVersionId?: string | null;
  mediaType?: "picture" | "video" | "audio" | "image" | "video/mp4" | "audio/mpeg" | string | null;
  mimeType?: string | null;
  previewUrl?: string | null;
  thumbnailUrl?: string | null;
  posterUrl?: string | null;
  contentUrl?: string | null;
  createdAt?: string | null;
  state?: CanvasMaterialState | null;
  /** Legacy/unsafe transport fields.  They are never copied to the result. */
  url?: unknown;
  rawUrl?: unknown;
  raw_url?: unknown;
  path?: unknown;
  storageKey?: unknown;
  storage_key?: unknown;
  storagePath?: unknown;
  storage_path?: unknown;
  credential?: unknown;
  credentials?: unknown;
  token?: unknown;
  accessToken?: unknown;
  access_token?: unknown;
  authorization?: unknown;
  secret?: unknown;
}

export interface CanvasLibraryAssetSource extends CanvasMaterialSource {
  assetId: string;
  label: string;
  mediaType: "picture" | "video" | "audio";
  mimeType: string;
  state: CanvasMaterialState;
  checksum: string;
  contentUrl: string;
}

export interface CanvasGallerySource extends CanvasMaterialSource {
  id: string;
}

export interface CanvasSequenceOutputSource extends CanvasMaterialSource {
  outputVersionId: string;
  runId?: string | null;
}

export interface CanvasReferenceBindingSource extends CanvasMaterialSource {
  sourceType: CanvasMaterialSourceType;
}

export interface CanvasPresetSource extends CanvasMaterialSource {
  presetId?: string | null;
  revisionId?: string | null;
  attachments?: readonly CanvasReferenceBindingSource[] | null;
}

export interface CanvasTemplateItemSource {
  title?: string | null;
  referenceBindings?: readonly CanvasReferenceBindingSource[] | null;
  runs?: readonly CanvasTemplateRunSource[] | null;
}

export interface CanvasTemplateRunSource {
  outputs?: readonly CanvasSequenceOutputSource[] | null;
}

export interface CanvasTemplateSource extends CanvasMaterialSource {
  templateId?: string | null;
  items?: readonly CanvasTemplateItemSource[] | null;
}

export interface CanvasMaterialProjectionInput {
  assets?: readonly CanvasLibraryAssetSource[];
  generated?: readonly CanvasGallerySource[];
  history?: readonly CanvasGallerySource[];
  /** Alias for history used by callers that already name the API page gallery. */
  gallery?: readonly CanvasGallerySource[];
  galleryItems?: readonly CanvasGallerySource[];
  storyboard?: readonly CanvasSequenceOutputSource[];
  storyboardOutputs?: readonly CanvasSequenceOutputSource[];
  sequenceOutputs?: readonly CanvasSequenceOutputSource[];
  presets?: readonly CanvasPresetSource[];
  templates?: readonly CanvasTemplateSource[];
}

const ROUTE_ORIGIN = "http://studio.local";
const MEDIA_ROUTE = /^\/api\/v1\/assets\/ast_[A-Za-z0-9_-]+\/(?:content|thumbnail|poster)$/;
const OPAQUE_ID = /^[a-z][a-z0-9]{1,15}_[A-Za-z0-9_-]{8,160}$/;
const SHA256 = /^[0-9a-f]{64}$/;

function nonEmpty(value: unknown): string | undefined {
  if (typeof value !== "string") return undefined;
  const trimmed = value.trim();
  return trimmed || undefined;
}

function unsafeLabel(value: string): boolean {
  return value.includes("\0") || /(?:https?:\/\/|file:\/\/|^[A-Za-z]:[\\/]|^[/\\]{1,2})/i.test(value);
}

function normalizeMediaType(value: unknown, mimeType?: string): "picture" | "video" | "audio" | undefined {
  if (value === "picture" || value === "video" || value === "audio") return value;
  if (value === "image") return "picture";
  if (typeof value === "string") {
    if (value.startsWith("image/")) return "picture";
    if (value.startsWith("video/")) return "video";
    if (value.startsWith("audio/")) return "audio";
  }
  if (mimeType?.startsWith("video/")) return "video";
  if (mimeType?.startsWith("audio/")) return "audio";
  if (mimeType?.startsWith("image/")) return "picture";
  return undefined;
}

function protectedRoute(value: unknown): string | undefined {
  const raw = nonEmpty(value);
  if (!raw) return undefined;
  try {
    const parsed = new URL(raw, ROUTE_ORIGIN);
    if (parsed.origin !== ROUTE_ORIGIN || parsed.search || parsed.hash || !MEDIA_ROUTE.test(parsed.pathname)) return undefined;
    return parsed.pathname;
  } catch {
    return undefined;
  }
}

function hasUnsafeTransportField(source: CanvasMaterialSource): boolean {
  const unsafeKeys = new Set([
    "url", "rawurl", "path", "storagekey", "storagepath", "credential", "credentials", "token", "accesstoken", "authorization", "secret",
  ]);
  return Object.entries(source).some(([key, value]) => {
    const normalized = key.toLowerCase().replace(/[_-]/g, "");
    if (!unsafeKeys.has(normalized)) return false;
    return value !== undefined && value !== null && (typeof value !== "string" || Boolean(value.trim()));
  });
}

function routeFields(source: CanvasMaterialSource): { preview?: string; thumbnail?: string; invalid: boolean } {
  const values = [source.previewUrl, source.thumbnailUrl, source.posterUrl, source.contentUrl];
  const nonEmptyValues = values.map(nonEmpty);
  const invalid = nonEmptyValues.some((value) => Boolean(value) && !protectedRoute(value));
  const preview = protectedRoute(source.previewUrl) ?? protectedRoute(source.contentUrl) ?? protectedRoute(source.posterUrl) ?? protectedRoute(source.thumbnailUrl);
  const thumbnail = protectedRoute(source.thumbnailUrl) ?? protectedRoute(source.posterUrl);
  return { preview, thumbnail, invalid };
}

interface CanonicalSource {
  sourceType: CanvasMaterialSourceType;
  sourceId: string;
  assetId?: string;
  outputVersionId?: string;
}

function canonicalId(sourceType: CanvasMaterialSourceType, value: string): boolean {
  return OPAQUE_ID.test(value) && value.startsWith(`${sourceType === "asset" ? "ast" : "outv"}_`);
}

function hasInvalidCanonicalFields(source: CanvasMaterialSource): boolean {
  const outputVersionId = nonEmpty(source.outputVersionId);
  const assetId = nonEmpty(source.assetId);
  const sourceId = nonEmpty(source.sourceId);
  const sourceChecksum = nonEmpty(source.sourceChecksum) ?? nonEmpty(source.checksum);
  if (outputVersionId && !canonicalId("output_version", outputVersionId)) return true;
  if (assetId && !canonicalId("asset", assetId)) return true;
  if (sourceTypeAndIdPresent(source) && sourceId && !canonicalId(source.sourceType!, sourceId)) return true;
  if (sourceTypeAndIdPresent(source) && source.sourceType === "output_version" && outputVersionId && sourceId !== outputVersionId) return true;
  if (sourceTypeAndIdPresent(source) && source.sourceType === "asset" && assetId && sourceId !== assetId) return true;
  return Boolean(sourceChecksum && !SHA256.test(sourceChecksum));
}

function sourceTypeAndIdPresent(source: CanvasMaterialSource): source is CanvasMaterialSource & { sourceType: CanvasMaterialSourceType; sourceId: string } {
  return (source.sourceType === "asset" || source.sourceType === "output_version") && Boolean(nonEmpty(source.sourceId));
}

function canonicalSource(source: CanvasMaterialSource): CanonicalSource | undefined {
  const outputVersionId = nonEmpty(source.outputVersionId);
  const assetId = nonEmpty(source.assetId);
  // OutputVersion is the immutable lineage identity and therefore wins over
  // an associated Asset when both are present.
  if (outputVersionId) return { sourceType: "output_version", sourceId: outputVersionId, outputVersionId, assetId };
  if (assetId) return { sourceType: "asset", sourceId: assetId, assetId };
  const sourceId = nonEmpty(source.sourceId);
  if (!sourceId || (source.sourceType !== "asset" && source.sourceType !== "output_version")) return undefined;
  return source.sourceType === "output_version"
    ? { sourceType: "output_version", sourceId, outputVersionId: sourceId }
    : { sourceType: "asset", sourceId, assetId: sourceId };
}

function titleFor(source: CanvasMaterialSource): string {
  // Opaque source identities are adapter-only and must never become visible
  // fallback labels in the Project tray, including disabled/malformed rows.
  const candidate = nonEmpty(source.title) ?? nonEmpty(source.label) ?? nonEmpty(source.name);
  return candidate && !OPAQUE_ID.test(candidate) ? candidate : "Untitled material";
}

function keyFor(source: CanvasMaterialSource, origin: CanvasMaterialOrigin, canonical?: CanonicalSource): string {
  const explicit = nonEmpty(source.key);
  if (explicit) return explicit;
  // Presets/Templates are semantic tray entries; their key must remain stable
  // when a backing attachment/output is replaced.  Media entries instead key
  // by their immutable source identity where available.
  const collectionIdentity = origin === "preset"
    ? nonEmpty(source.presetId) ?? nonEmpty(source.id)
    : origin === "template"
      ? nonEmpty(source.templateId) ?? nonEmpty(source.id)
      : undefined;
  const identity = collectionIdentity ?? canonical?.sourceId ?? nonEmpty(source.id) ?? nonEmpty(source.presetId) ?? nonEmpty(source.templateId) ?? titleFor(source);
  return `${origin}:${identity}`;
}

function stateReason(state: CanvasMaterialState | null | undefined): string | undefined {
  if (state === "trashed") return CANVAS_MATERIAL_DISABLED_REASONS.assetTrashed;
  if (state === "quarantined") return CANVAS_MATERIAL_DISABLED_REASONS.assetQuarantined;
  if (state && state !== "ready") return CANVAS_MATERIAL_DISABLED_REASONS.assetNotReady;
  return undefined;
}

/** Project one structural source without performing I/O or mutation. */
export function projectCanvasMaterial(source: CanvasMaterialSource, origin = source.origin ?? "history"): CanvasMaterial {
  const canonical = canonicalSource(source);
  const routes = routeFields(source);
  const sourceChecksum = nonEmpty(source.sourceChecksum) ?? nonEmpty(source.checksum);
  const invalidCanonical = hasInvalidCanonicalFields(source);
  const title = titleFor(source);
  let disabledReason: string | undefined;
  if (hasUnsafeTransportField(source)) disabledReason = CANVAS_MATERIAL_DISABLED_REASONS.unsafeSource;
  else if (unsafeLabel(title)) disabledReason = CANVAS_MATERIAL_DISABLED_REASONS.unsafeSource;
  else if (stateReason(source.state)) disabledReason = stateReason(source.state);
  else if (routes.invalid) disabledReason = CANVAS_MATERIAL_DISABLED_REASONS.unsafePreview;
  else if (invalidCanonical) disabledReason = CANVAS_MATERIAL_DISABLED_REASONS.invalidSource;
  else if (!canonical) disabledReason = CANVAS_MATERIAL_DISABLED_REASONS.sourceMissing;

  const mimeType = nonEmpty(source.mimeType);
  const result: CanvasMaterial = {
    key: keyFor(source, origin, canonical),
    origin,
    title,
    placeable: !disabledReason,
  };
  if (canonical) {
    result.sourceType = canonical.sourceType;
    result.sourceId = canonical.sourceId;
    if (canonical.assetId) result.assetId = canonical.assetId;
    if (canonical.outputVersionId) result.outputVersionId = canonical.outputVersionId;
  }
  const mediaType = normalizeMediaType(source.mediaType, mimeType);
  if (sourceChecksum) result.sourceChecksum = sourceChecksum;
  if (mediaType) result.mediaType = mediaType;
  if (mimeType) result.mimeType = mimeType;
  if (routes.preview) result.previewUrl = routes.preview;
  if (routes.thumbnail) result.thumbnailUrl = routes.thumbnail;
  const createdAt = nonEmpty(source.createdAt);
  if (createdAt) result.createdAt = createdAt;
  if (disabledReason) result.disabledReason = disabledReason;
  return result;
}

export function projectLibraryAsset(asset: CanvasLibraryAssetSource): CanvasMaterial {
  return projectCanvasMaterial(asset, "asset");
}

export function projectGalleryItem(item: CanvasGallerySource, origin: "generated" | "history" = "history"): CanvasMaterial {
  return projectCanvasMaterial(item, origin);
}

export function projectGeneratedOutput(item: CanvasGallerySource): CanvasMaterial {
  return projectGalleryItem(item, "generated");
}

export function projectSequenceOutput(output: CanvasSequenceOutputSource, origin: "storyboard" | "generated" = "storyboard"): CanvasMaterial {
  return projectCanvasMaterial(output, origin);
}

function firstCanonicalReference(references: readonly CanvasMaterialSource[] | null | undefined): CanvasMaterialSource | undefined {
  const usable = (references ?? []).filter((reference) => canonicalSource(reference));
  // Keep the immutable output lineage whenever a record contains one, even
  // when an older adapter also supplied its backing Asset.
  return usable.find((reference) => nonEmpty(reference.outputVersionId) || (reference.sourceType === "output_version" && nonEmpty(reference.sourceId))) ?? usable.find((reference) => nonEmpty(reference.assetId) || (reference.sourceType === "asset" && nonEmpty(reference.sourceId)));
}

export function projectPreset(preset: CanvasPresetSource): CanvasMaterial {
  const reference = firstCanonicalReference(preset.attachments);
  const source: CanvasMaterialSource = reference
    ? { ...preset, ...reference, id: nonEmpty(preset.presetId) ?? nonEmpty(preset.id), title: nonEmpty(preset.title) ?? nonEmpty(preset.name) ?? nonEmpty(preset.label) }
    : { ...preset, id: nonEmpty(preset.presetId) ?? nonEmpty(preset.id), title: nonEmpty(preset.title) ?? nonEmpty(preset.name) ?? nonEmpty(preset.label) };
  return projectCanvasMaterial(source, "preset");
}

function firstTemplateReference(template: CanvasTemplateSource): CanvasMaterialSource | undefined {
  const direct = canonicalSource(template) ? template : undefined;
  if (direct) return direct;
  const references = (template.items ?? []).flatMap((item) => [
    ...(item.referenceBindings ?? []),
    ...((item.runs ?? []).flatMap((run) => run.outputs ?? [])),
  ]);
  return firstCanonicalReference(references);
}

export function projectTemplate(template: CanvasTemplateSource): CanvasMaterial {
  const reference = firstTemplateReference(template);
  const source: CanvasMaterialSource = reference
    ? { ...template, ...reference, id: nonEmpty(template.templateId) ?? nonEmpty(template.id), title: nonEmpty(template.title) ?? nonEmpty(template.name) ?? nonEmpty(template.label) }
    : { ...template, id: nonEmpty(template.templateId) ?? nonEmpty(template.id), title: nonEmpty(template.title) ?? nonEmpty(template.name) ?? nonEmpty(template.label) };
  return projectCanvasMaterial(source, "template");
}

/**
 * サーバーが返した作成時刻だけを使い、安定した新しい順の表示を返す。
 * 正規時刻がない項目は時刻付き項目の後ろで入力順を保ち、時刻や不透明な
 * source idから順序を推測しない。
 */
export function sortCanvasMaterialsNewestFirst(materials: readonly CanvasMaterial[]): CanvasMaterial[] {
  return materials
    .map((material, index) => ({ material, index, createdAt: material.createdAt ? Date.parse(material.createdAt) : Number.NaN }))
    .sort((left, right) => {
      const leftHasTime = Number.isFinite(left.createdAt);
      const rightHasTime = Number.isFinite(right.createdAt);
      if (leftHasTime && rightHasTime && left.createdAt !== right.createdAt) return right.createdAt - left.createdAt;
      if (leftHasTime !== rightHasTime) return leftHasTime ? -1 : 1;
      return left.index - right.index;
    })
    .map(({ material }) => material);
}

/** Project all available tray collections in a deterministic, UI-only order. */
export function projectCanvasMaterials(input: CanvasMaterialProjectionInput | readonly CanvasMaterialSource[]): CanvasMaterial[] {
  if (Array.isArray(input)) return sortCanvasMaterialsNewestFirst(input.map((source) => projectCanvasMaterial(source)));
  const collections = input as CanvasMaterialProjectionInput;
  const gallery = collections.history ?? collections.gallery ?? collections.galleryItems ?? [];
  const storyboard = collections.storyboard ?? collections.storyboardOutputs ?? collections.sequenceOutputs ?? [];
  return sortCanvasMaterialsNewestFirst([
    ...(collections.assets ?? []).map(projectLibraryAsset),
    ...(collections.generated ?? []).map(projectGeneratedOutput),
    ...gallery.map((item) => projectGalleryItem(item, "history")),
    ...storyboard.map((output) => projectSequenceOutput(output, "storyboard")),
    ...(collections.presets ?? []).map(projectPreset),
    ...(collections.templates ?? []).map(projectTemplate),
  ]);
}

// Descriptive aliases keep the adapter usable by callers that name the source
// type explicitly; all aliases remain pure and perform no upload/CAS work.
export const canvasMaterialFromLibraryAsset = projectLibraryAsset;
export const canvasMaterialFromGalleryItem = projectGalleryItem;
export const canvasMaterialFromSequenceOutput = projectSequenceOutput;
export const canvasMaterialFromPreset = projectPreset;
export const canvasMaterialFromTemplate = projectTemplate;
