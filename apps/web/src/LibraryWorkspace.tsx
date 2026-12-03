import { SharedCharacters, SharedCharacterReference } from "./SharedCharacters";
import { isCharacterComponent } from "./characterComponent";
import type { AdoptedCharacter, SharedCharacterClient } from "./api/sharedCharacterClient";
import type { AssistantEditingApiClient } from "./api/assistantEditingClient";
import { StoryboardLibrary } from "./StoryboardLibrary";
import type { SequenceApiClient } from "./api/sequenceTypes";
import { GeneratedGallery } from "./GeneratedGallery";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ChangeEvent, ReactNode } from "react";
import type { CoreStudioApiClient, LibraryAsset } from "./api/coreTypes";
import type { ImageTransformApiClient } from "./api/imageTransformTypes";
import { ImageTransformDialog, imageTransformSource, type ImageTransformSource } from "./ImageTransformDialog";
import { parsePresetImport, presetInputFromExport, serializePresetExport } from "./api/presetClient";
import type { PresetApiClient, PresetImportPreview, PresetRevision } from "./api/presetTypes";
import type { PromptComponent, PromptComponentCreateInput, PromptComponentKind, PromptTemplateSegment, VariationProgramApiClient } from "./api/variationProgramTypes";
import { useLocale } from "./i18n";
import {
  GalleryMediaCard,
  useProtectedMedia,
  VirtualizedGalleryGrid,
  type GalleryMediaItem,
  type ProtectedMediaLoader,
} from "./Gallery";
import type { LibrarySection } from "./studioNavigation";
import type { IibApiClient } from "./api/iibClient";
import type { ImageToolsApiClient, ImageToolSource } from "./api/imageToolsClient";
import type { ImageGenerationApiClient } from "./api/imageGenerationTypes";
import type { MossCaptionApiClient } from "./api/mossCaptionTypes";
import { ImageToolsWorkspace } from "./ImageToolsWorkspace";
import { BatchImageToolsPanel } from "./BatchImageToolsPanel";
import { SendToDatasetPanel } from "./SendToDatasetPanel";
import { MossCaptionPanel, type MossCaptionPanelSource } from "./MossCaptionPanel";
import { WildcardManager } from "./WildcardManager";
import { TagDictionaryManager } from "./TagDictionaryManager";
import { usePromptAssistSettings } from "./PromptAssist";
import { PromptSearchPanel } from "./PromptSearchPanel";
import { dedupeHistoryPrompts, type PromptSearchEntry } from "./promptSearch";
import { escapeTemplateLiteral } from "./promptText";
import { InlineHelp } from "./components/ui";
import { Dialog } from "./StudioPrimitives";
import { MaterialEditor } from "./MaterialEditor";
import { materialThumbnailUrl, materialContentUrl } from "./MaterialMentionTextarea";
import { CharacterCatalogPicker } from "./CharacterCatalogPicker";
import type { CharacterCatalogApiClient } from "./api/characterCatalogClient";
import type { MaterialCategory } from "./api/variationProgramTypes";
import { ImageDropPurposeModal } from "./ImageDropPurposeModal";
import type { CanvasApiClient } from "./api/canvasTypes";

export interface LibraryCollectionItem {
  id: string;
  label: string;
  description?: string;
  meta?: string[];
  /** Optional semantic marker used for filtering without exposing transport ids. */
  kind?: string;
  actionLabel?: string;
  disabled?: boolean;
  children?: ReactNode;
  /** Optional server record retained for Use actions; never rendered. */
  preset?: PresetRevision;
}

export interface LibraryWorkspaceProps {
  sharedCharacterClient?: SharedCharacterClient;
  identityPacks?: { id: string; name: string }[];
  /** Generated keeps the existing Gallery DTOs, including old outputs. */
  generated?: GalleryMediaItem[];
  /** Optional legacy Gallery detail projection embedded in Generated. */
  generatedDetail?: ReactNode;
  sequenceApiClient?: SequenceApiClient;
  galleryStatus?: "ready" | "loading" | "error";
  onOpenStoryboard?: (id: string) => void;
  /** Alias for callers migrating from GalleryView. */
  galleryItems?: GalleryMediaItem[];
  assets?: LibraryAsset[];
  presets?: LibraryCollectionItem[];
  /** Optional typed Preset API. When present the Library hydrates Generation Presets itself. */
  presetApiClient?: PresetApiClient;
  /** Prompt Component V2 service used by the simple Prompt Library editor. */
  variationProgramApiClient?: VariationProgramApiClient;
  activePresetIds?: readonly string[];
  onPresetStackChange?: (presetIds: string[]) => void;
  onPresetChanged?: (preset: PresetRevision) => void;
  onPresetDeleted?: (presetId: string) => void;
  onSelectPromptComponent?: (component: PromptComponent) => void | Promise<void>;
  onOpenHelp?: (topic?: string) => void;
  templates?: LibraryCollectionItem[];
  /** Evidence-backed cross-generation knowledge management surface. */
  creativeMemory?: ReactNode;
  creativeMemoryCount?: number;
  /** Optional authenticated companion browser; never a canonical Asset store. */
  iibApiClient?: IibApiClient;
  activeSection?: LibrarySection;
  onSectionChange?: (section: LibrarySection) => void;
  loadAssetMedia?: ProtectedMediaLoader;
  onOpenCreate?: () => void;
  onUploadAsset?: (file: File) => Promise<LibraryAsset | void> | void;
  characterCatalogApiClient?: CharacterCatalogApiClient;
  projectId?: string;
  canvasApiClient?: Pick<CanvasApiClient, "requestImageContext"> & Partial<Pick<CanvasApiClient, "analyzeAssetTags">>;
  /** Rename a scoped LibraryAsset; labels remain management metadata only. */
  onRenameAsset?: (asset: LibraryAsset, label: string) => Promise<void> | void;
  onSelectAsset?: (asset: LibraryAsset) => void;
  imageTransformApiClient?: ImageTransformApiClient;
  transformJobClient?: Pick<CoreStudioApiClient, "getJob">;
  onImageTransformCompleted?: () => void | Promise<void>;
  onSelectPreset?: (preset: LibraryCollectionItem) => void;
  onSelectTemplate?: (template: LibraryCollectionItem) => void;
  /** Image post-processing uses the canonical Run/OutputVersion lane. */
  imageToolsApiClient?: ImageToolsApiClient;
  assistantEditingApiClient?: AssistantEditingApiClient;
  /** MOSS captioning is an independent saved-job workflow. */
  mossCaptionApiClient?: MossCaptionApiClient;
  imageGenerationApiClient?: ImageGenerationApiClient;
  onImageToolRunCreated?: (runId: string) => void;
  onImageToolUsePrompt?: (prompt: string) => void;
  onImageToolLoadSettings?: (metadata: Record<string, unknown>) => void;
  onImageToolUseAsReference?: (item: GalleryMediaItem, suggestedPrompt?: string) => void;
  onImageToolCreateVariation?: (item: GalleryMediaItem, suggestedPrompt?: string) => void;
  /** OutputVersion ids hidden from Library/History (soft, restorable). */
  hiddenOutputVersionIds?: ReadonlySet<string>;
  /** Hide or restore outputs; never deletes bytes, Runs or lineage. */
  onSetOutputsHidden?: (items: GalleryMediaItem[], hidden: boolean) => Promise<void>;
  /** Set or clear the Evaluation "Favorite" decision. */
  onSetOutputsFavorite?: (items: GalleryMediaItem[], favorite: boolean) => Promise<void>;
  /** Start a new Creation with every selected output as a reference. */
  onUseOutputsAsReference?: (items: GalleryMediaItem[]) => void;
  /** Load the prompt of an output into Create (settings restore stays in History). */
  onUseOutputPrompt?: (item: GalleryMediaItem) => void;
  /** Review several concrete prompts as one batch in Create. */
  onQueuePromptBatch?: (prompts: string[]) => void;
  /** Keep a compact test/embedding surface without forcing a host title. */
  title?: string;
  description?: string;
}

const BASE_SECTIONS: readonly LibrarySection[] = ["generated", "assets"];
type IibFrameState = { status: "idle" | "loading" | "ready" | "error"; path?: string };

const labels: Record<"ja" | "en", {
  generated: string;
  assets: string;
  materials: string;
  presets: string;
  templates: string;
  memory: string;
  browser: string;
  browserTitle: string;
  browserCopy: string;
  browserLoading: string;
  browserUnavailable: string;
  browserRetry: string;
  search: string;
  searchPlaceholder: string;
  generatedTitle: string;
  generatedCopy: string;
  newGeneration: string;
  emptyGenerated: string;
  emptyGeneratedCopy: string;
  assetsTitle: string;
  assetsCopy: string;
  upload: string;
  uploadCopy: string;
  uploadHint: string;
  emptyAssets: string;
  presetsTitle: string;
  presetsCopy: string;
  templatesTitle: string;
  templatesCopy: string;
  use: string;
  emptyCollection: string;
  uploadFailed: string;
}> = {
  ja: {
    generated: "Generated",
    assets: "Assets",
    materials: "素材",
    presets: "Presets",
    templates: "Templates",
    memory: "Creative Memory",
    browser: "画像ブラウザ",
    browserTitle: "画像・動画ブラウザ",
    browserCopy: "Infinite Image Browsingで生成物を横断閲覧します。Generation StudioのAsset/Output正本は変更しません。",
    browserLoading: "画像ブラウザへ安全に接続しています…",
    browserUnavailable: "画像ブラウザを利用できません。IIBの起動状態を確認してください。",
    browserRetry: "再接続",
    search: "ライブラリを検索",
    searchPlaceholder: "名前、タグ、Promptを検索",
    generatedTitle: "生成結果",
    generatedCopy: "生成した画像・動画・音声を、来歴を保ったまま確認します。",
    newGeneration: "新しく生成",
    emptyGenerated: "生成結果はまだありません。",
    emptyGeneratedCopy: "Createから最初の画像または動画を生成すると、ここに表示されます。",
    assetsTitle: "参照アセット",
    assetsCopy: "Identity、参照画像、音声、動画を安全に再利用します。",
    upload: "アセットを追加",
    uploadCopy: "クリックまたはファイルをドロップ",
    uploadHint: "画像、動画、音声。ファイルは認証済みスコープへ保存されます。",
    emptyAssets: "保存済みアセットはありません。",
    presetsTitle: "Presets",
    presetsCopy: "繰り返し使う設定を、明示的な入力として選びます。",
    templatesTitle: "Templates",
    templatesCopy: "作業の型を選び、Createへ戻って入力を確認します。",
    use: "使う",
    emptyCollection: "項目はまだありません。",
    uploadFailed: "アセットを追加できませんでした。再試行してください。",
  },
  en: {
    generated: "Generated",
    assets: "Assets",
    materials: "Materials",
    presets: "Presets",
    templates: "Templates",
    memory: "Creative Memory",
    browser: "Browser",
    browserTitle: "Image & video browser",
    browserCopy: "Browse generated media with Infinite Image Browsing without changing Generation Studio canonical Assets or Outputs.",
    browserLoading: "Opening a secure image browser session…",
    browserUnavailable: "The image browser is unavailable. Check the IIB companion runtime.",
    browserRetry: "Retry",
    search: "Search library",
    searchPlaceholder: "Search names, tags, or prompts",
    generatedTitle: "Generated",
    generatedCopy: "Review images, videos, and audio while keeping immutable provenance visible.",
    newGeneration: "New generation",
    emptyGenerated: "No generated outputs yet.",
    emptyGeneratedCopy: "Generate your first image or video from Create and it will appear here.",
    assetsTitle: "Assets",
    assetsCopy: "Reuse scoped identity references, images, video, and audio safely.",
    upload: "Add asset",
    uploadCopy: "Choose a file or drop it here",
    uploadHint: "Images, video, and audio are stored in the authenticated scope.",
    emptyAssets: "No assets yet.",
    presetsTitle: "Presets",
    presetsCopy: "Choose repeatable settings as explicit, reviewable inputs.",
    templatesTitle: "Templates",
    templatesCopy: "Start from a reusable shape, then return to Create to review inputs.",
    use: "Use",
    emptyCollection: "No items yet.",
    uploadFailed: "The asset could not be added. Try again.",
  },
};

function sectionLabel(section: LibrarySection, copy: typeof labels.en): string {
  return copy[section];
}

/** Convert canonical LibraryAsset metadata into the render-only Gallery DTO. */
export function libraryAssetToMediaItem(asset: LibraryAsset): GalleryMediaItem {
  return {
    id: `asset:${asset.assetId}`,
    sourceType: "history",
    title: asset.label,
    eyebrow: "Assets",
    status: asset.state === "ready" ? "Ready" : asset.state,
    stage: "library",
    meta: [asset.mediaType, ...(asset.width && asset.height ? [`${asset.width} × ${asset.height}`] : []), ...(asset.durationMs ? [`${Math.round(asset.durationMs / 1000)}s`] : [])],
    mediaType: asset.mediaType,
    mimeType: asset.mimeType,
    thumbnailUrl: asset.thumbnailUrl,
    posterUrl: asset.posterUrl,
    contentUrl: asset.contentUrl,
    width: asset.width,
    height: asset.height,
    durationMs: asset.durationMs,
    label: asset.label,
  };
}

const MOSS_CAPTION_MIME_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);
function isMossCaptionableAsset(asset: { mediaType: string; state: string; mimeType: string }): boolean {
  return asset.mediaType === "picture" && asset.state === "ready" && MOSS_CAPTION_MIME_TYPES.has(asset.mimeType.toLowerCase());
}

function matchesSearch(value: string, query: string): boolean {
  return !query || value.toLocaleLowerCase().includes(query.toLocaleLowerCase());
}

const record = (value: unknown): Record<string, unknown> => value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};

export const PROMPT_LIBRARY_EXPORT_SCHEMA = "generation-studio-prompt-library/v1" as const;
const PROMPT_LIBRARY_ROLES = ["character", "pose", "outfit", "expression", "situation", "composition", "background", "camera", "lighting", "snippet"] as const;
type PromptLibraryRole = (typeof PROMPT_LIBRARY_ROLES)[number];
export interface PromptLibraryExportItem {
  positiveSegments?: PromptTemplateSegment[];
  label: string;
  namespacePath: string;
  componentKind: PromptComponentKind;
  roleId?: string;
  templateSource: string;
  negativeTemplateSource?: string;
  metadata?: Record<string, unknown>;
}
const hasControlCharacters = (value: string): boolean => Array.from(value).some((character) => { const code = character.charCodeAt(0); return code < 32 || code === 127; });
const hasUnsafePromptSource = (value: string): boolean => /(?:https?:\/\/|file:\/\/|(?:^|\s)(?:bearer\s+|(?:api[_-]?key|access[_-]?token|password|secret)\s*[:=])|(?:^|\s)(?:[A-Za-z]:[\\/]|\.\.?[\\/])|(?:^|\s)[^\s,]+[\\/][^\s,]+\.(?:safetensors|ckpt|pt|pth|bin|json|ya?ml|png|jpe?g|webp)(?:$|\s))/iu.test(value);

const PROMPT_METADATA_KEYS = new Set([
  "kind",
  "mode",
  "allow_duplicate",
  "allow_duplicate_in_scene",
  "identity_version_id",
  "party_size",
  "frames",
  "slot_overrides",
  "slot_requirements",
  "visibility",
  "wearable_state_requirements",
  "wearables",
]);

/**
 * Keep imported metadata inside the domain's typed, extra-forbid shapes.
 * Exported server projections can contain both snake_case and browser-facing
 * aliases; normalize only the fields the API understands and surface a
 * warning for everything else rather than allowing a late 422 after earlier
 * import items have already been created.
 */
function normalizePromptLibraryMetadata(value: unknown, warnings: string[], label: string): Record<string, unknown> {
  const source = record(value);
  const metadata: Record<string, unknown> = {};
  const unknownKeys = Object.keys(source).filter((key) => !PROMPT_METADATA_KEYS.has(key) && ![
    "allowDuplicate",
    "allowDuplicateInScene",
    "identityVersion",
    "identityVersionId",
    "partySize",
    "slotOverrides",
    "slotRequirements",
    "wearableStateRequirements",
  ].includes(key));
  if (unknownKeys.length) warnings.push(`${label}: unsupported metadata fields were ignored (${unknownKeys.slice(0, 4).join(", ")}${unknownKeys.length > 4 ? ", …" : ""}).`);

  const kind = source.kind;
  if (kind === "generic" || kind === "character" || kind === "outfit" || kind === "pose") metadata.kind = kind;
  const mode = source.mode;
  if (mode === "literal" || mode === "one-of-lines") metadata.mode = mode;

  const allowDuplicate = typeof source.allow_duplicate === "boolean" ? source.allow_duplicate : source.allowDuplicate;
  if (typeof allowDuplicate === "boolean") metadata.allow_duplicate = allowDuplicate;
  const allowDuplicateInScene = typeof source.allow_duplicate_in_scene === "boolean" ? source.allow_duplicate_in_scene : source.allowDuplicateInScene;
  if (typeof allowDuplicateInScene === "boolean") metadata.allow_duplicate_in_scene = allowDuplicateInScene;

  const identityVersion = typeof source.identity_version_id === "string" ? source.identity_version_id : typeof source.identityVersionId === "string" ? source.identityVersionId : typeof source.identityVersion === "string" ? source.identityVersion : undefined;
  if (identityVersion?.trim()) metadata.identity_version_id = identityVersion.trim();

  const partySize = typeof source.party_size === "number" ? source.party_size : source.partySize;
  if (typeof partySize === "number" && Number.isInteger(partySize) && partySize >= 1 && partySize <= 8) metadata.party_size = partySize;

  // These structures are already domain-shaped in server exports.  Preserve
  // them only when the top-level value has the expected container type; the
  // server remains authoritative for nested validation.
  for (const key of ["frames", "slot_overrides", "slot_requirements", "visibility", "wearable_state_requirements"] as const) {
    const alias = key === "slot_overrides" ? "slotOverrides" : key === "slot_requirements" ? "slotRequirements" : key === "wearable_state_requirements" ? "wearableStateRequirements" : key;
    const candidate = source[key] ?? source[alias];
    if (Array.isArray(candidate)) metadata[key] = candidate;
  }
  if (source.wearables && typeof source.wearables === "object" && !Array.isArray(source.wearables)) metadata.wearables = source.wearables;
  return metadata;
}

/** Convert the simple editor's line mode to the existing server-safe choice
 * syntax. The browser never evaluates or randomly selects the choice. */
function canonicalPromptTemplate(source: string, mode: "literal" | "one-of-lines"): string {
  if (mode === "literal") return source;
  // Workbench exports retain the already-compiled safe choice expression. Do
  // not wrap that expression a second time on import (``{{a|b}}`` is invalid
  // in the bounded template grammar).
  const trimmed = source.trim();
  if (/^\{[^{}\r\n]+\}$/u.test(trimmed) && trimmed.includes("|")) return trimmed;
  const lines = source.split(/\r?\n/u).map((line) => line.trim()).filter(Boolean);
  return lines.length ? `{${lines.join("|")}}` : "";
}
const stripPromptExportValue = (value: unknown, key = ""): unknown => {
  if (/(?:owner|workspace|project|principal|token|secret|credential|password|session|cookie|(?:^|[_-])(?:provider(?:[_-]?(?:payload|request|response|config))?|raw|graph|workflow|checkpoint|ckpt|filesystem|runtime|executable|command|endpoint|url|host|path)(?:$|[_-]))/i.test(key)) return undefined;
  if (typeof value === "string") return Array.from(value).filter((character) => { const code = character.charCodeAt(0); return code >= 32 && code !== 127; }).join("");
  if (Array.isArray(value)) return value.map((item) => stripPromptExportValue(item)).filter((item) => item !== undefined);
  if (value && typeof value === "object") return Object.fromEntries(Object.entries(value as Record<string, unknown>).flatMap(([entryKey, entryValue]) => { const next = stripPromptExportValue(entryValue, entryKey); return next === undefined ? [] : [[entryKey, next]]; }));
  return value;
};

function promptLibraryExportItem(component: PromptComponent): PromptLibraryExportItem | undefined {
  const revision = component.latestRevision;
  if (!revision || component.status !== "active") return undefined;
  // Legacy rows may predate the server-side source safety guard.  Omit those
  // entries rather than exporting a URL, credential-shaped value, or model
  // filesystem path into an interchange file.
  if (hasUnsafePromptSource(revision.templateSource) || (revision.negativeTemplateSource && hasUnsafePromptSource(revision.negativeTemplateSource)) || revision.positiveSegments.some(segment => hasUnsafePromptSource(segment.templateSource))) return undefined;
  return {
    label: revision.label,
    namespacePath: component.namespacePath,
    componentKind: component.componentKind,
    ...(component.roleId ? { roleId: component.roleId } : {}),
    templateSource: revision.templateSource,
    ...(revision.positiveSegments.length ? { positiveSegments: revision.positiveSegments.map(segment => ({ segmentKey: segment.segmentKey, category: segment.category, templateSource: segment.templateSource, weight: segment.weight, ...(segment.literalTag === true ? { literalTag: true } : {}) })) } : {}),
    negativeTemplateSource: revision.negativeTemplateSource || undefined,
    metadata: (stripPromptExportValue(revision.metadata ?? {}) ?? {}) as Record<string, unknown>,
  };
}

export function serializePromptLibrary(components: readonly PromptComponent[]): string {
  return JSON.stringify({ schema: PROMPT_LIBRARY_EXPORT_SCHEMA, exportedAt: new Date().toISOString(), components: components.map(promptLibraryExportItem).filter((item): item is PromptLibraryExportItem => Boolean(item)) }, null, 2);
}

export function parsePromptLibraryImport(input: string, maxBytes = 512 * 1024): { valid: boolean; items: PromptLibraryExportItem[]; errors: string[]; warnings: string[] } {
  const errors: string[] = [];
  const warnings: string[] = [];
  const bytes = typeof TextEncoder === "undefined" ? input.length * 2 : new TextEncoder().encode(input).byteLength;
  if (bytes > maxBytes) return { valid: false, items: [], errors: [`Import is too large (maximum ${Math.floor(maxBytes / 1024)} KiB).`], warnings };
  let parsed: unknown;
  try { parsed = JSON.parse(input); } catch { return { valid: false, items: [], errors: ["Import must be valid JSON."], warnings }; }
  const root = parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed as Record<string, unknown> : {};
  let values: unknown[];
  if (root.schema === PROMPT_LIBRARY_EXPORT_SCHEMA) {
    values = Array.isArray(root.components) ? root.components : [];
  } else {
    // NovelAI Prompt Preset / Wildcards Manager exports a deliberately small
    // object map: { "preset name": "prompt text" }.  Import it as fragments
    // only; never preserve its token syntax or opaque browser identity.
    const externalEntries = Object.entries(root);
    if (!externalEntries.length || externalEntries.some(([, value]) => typeof value !== "string")) return { valid: false, items: [], errors: [`Unsupported Prompt Library schema. Expected ${PROMPT_LIBRARY_EXPORT_SCHEMA}.`], warnings };
    values = externalEntries.map(([name, prompt]) => {
      const promptText = typeof prompt === "string" ? prompt : "";
      return ({
      label: name,
      namespacePath: `imports/novelai/${name.normalize("NFKC").toLowerCase().replace(/[^a-z0-9_.-]+/gu, "-").replace(/^-+|-+$/gu, "").slice(0, 160) || "preset"}`,
      componentKind: "fragment",
      templateSource: promptText,
      metadata: { kind: "generic", mode: promptText.includes("\n") && promptText.split(/\r?\n/u).filter((line: string) => line.trim()).length > 1 ? "one-of-lines" : "literal" },
    });
    });
    warnings.push("NovelAI Prompt Preset / Wildcards Manager format detected; imported as new Prompt Library snippets.");
  }
  if (!values.length) errors.push("Import does not contain any Prompt Library components.");
  const items: PromptLibraryExportItem[] = [];
  const seenNamespaces = new Set<string>();
  values.forEach((value, index) => {
    const raw = value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
    const label = typeof raw.label === "string" ? raw.label.trim() : "";
    const namespacePath = typeof raw.namespacePath === "string" ? raw.namespacePath.trim() : "imports/prompt-library";
    const rawTemplateSource = typeof raw.templateSource === "string" ? raw.templateSource : "";
    const rawMode = record(raw.metadata).mode === "one-of-lines" ? "one-of-lines" : "literal";
    const templateSource = canonicalPromptTemplate(rawTemplateSource, rawMode);
    const componentKind: PromptComponentKind = raw.componentKind === "fragment" ? "fragment" : "selectable";
    if (!label) { errors.push(`Component ${index + 1} needs a name.`); return; }
    if (label.length > 160) { errors.push(`${label.slice(0, 40)}: name is too long.`); return; }
    const positiveSegments: PromptTemplateSegment[] = [];
    if (raw.positiveSegments !== undefined) {
      if (!Array.isArray(raw.positiveSegments) || raw.positiveSegments.length > 256) { errors.push(`${label}: invalid positive segments.`); return; }
      const segmentKeys = new Set<string>();
      for (const value of raw.positiveSegments) {
        const segment = record(value);
        const key = segment.segmentKey;
        const source = segment.templateSource;
        const category = segment.category;
        const weight = segment.weight ?? 1;
        if (typeof key !== "string" || !/^[A-Za-z0-9_][A-Za-z0-9_.:-]{0,79}$/u.test(key) || segmentKeys.has(key)
          || typeof source !== "string" || !source.length || source.length > 100_000 || source.includes("\0") || hasUnsafePromptSource(source)
          || typeof category !== "string" || !category.length || category.length > 80 || hasControlCharacters(category)
          || typeof weight !== "number" || !Number.isFinite(weight) || weight === 0 || weight < -10 || weight > 10
          || (segment.literalTag !== undefined && typeof segment.literalTag !== "boolean")) { errors.push(`${label}: invalid or unsafe positive segment.`); return; }
        segmentKeys.add(key);
        positiveSegments.push({ segmentKey: key, category, templateSource: source, weight, ...(segment.literalTag === true ? { literalTag: true } : {}) });
      }
    }
    if (!templateSource.trim() && !positiveSegments.length) { errors.push(`${label}: positive prompt is empty.`); return; }
    if (hasUnsafePromptSource(templateSource)) { errors.push(`${label}: prompt contains a secret, URL, or filesystem path.`); return; }
    if (hasControlCharacters(label) || hasControlCharacters(namespacePath) || namespacePath.length > 512 || !/^[a-z0-9][a-z0-9_.-]*(?:\/[a-z0-9][a-z0-9_.-]*)*$/iu.test(namespacePath) || namespacePath.startsWith("/") || namespacePath.includes("..") || namespacePath.includes("\\")) { errors.push(`${label}: invalid folder or namespace.`); return; }
    const roleId = typeof raw.roleId === "string" && raw.roleId.trim() ? raw.roleId.trim() : undefined;
    const negativeTemplateSource = typeof raw.negativeTemplateSource === "string" ? raw.negativeTemplateSource : undefined;
    if (negativeTemplateSource && negativeTemplateSource.length > 100_000) { errors.push(`${label}: negative prompt is too long.`); return; }
    if (negativeTemplateSource && hasUnsafePromptSource(negativeTemplateSource)) { errors.push(`${label}: negative prompt contains a secret, URL, or filesystem path.`); return; }
    const namespaceKey = namespacePath.toLocaleLowerCase();
    if (seenNamespaces.has(namespaceKey)) { errors.push(`${label}: duplicate folder or namespace in this import.`); return; }
    seenNamespaces.add(namespaceKey);
    const metadata = normalizePromptLibraryMetadata(raw.metadata, warnings, label);
    metadata.mode = rawMode;
    items.push({ label, ...(positiveSegments.length ? { positiveSegments } : {}), namespacePath: namespacePath || "imports/prompt-library", componentKind, ...(roleId ? { roleId } : {}), templateSource, negativeTemplateSource, metadata });
    if ("componentId" in raw || "componentRevisionId" in raw) warnings.push(`${label}: server-owned identity fields were ignored.`);
  });
  return { valid: errors.length === 0, items, errors, warnings };
}

function downloadJson(filename: string, body: string): void {
  if (typeof document === "undefined" || typeof URL === "undefined" || typeof URL.createObjectURL !== "function") return;
  const url = URL.createObjectURL(new Blob([body], { type: "application/json" }));
  const anchor = document.createElement("a"); anchor.href = url; anchor.download = filename; anchor.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

function readFileText(file: File): Promise<string> {
  if (typeof file.text === "function") return file.text();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(typeof reader.result === "string" ? reader.result : "");
    reader.onerror = () => reject(reader.error ?? new Error("Unable to read file"));
    reader.readAsText(file);
  });
}

function CollectionCard({ item, actionLabel, onAction, renderExtraActions }: { item: LibraryCollectionItem; actionLabel: string; onAction?: (item: LibraryCollectionItem) => void; renderExtraActions?: (item: LibraryCollectionItem) => ReactNode }) {
  // Keep the stable item identity in the existing automation/test hook.  The
  // semantic kind is additive so selectors that depended on the opaque id do
  // not silently start matching every preset/component card.
  return <article className="library-collection-card panel-card" data-library-item={item.id} data-library-kind={item.kind ?? "collection-item"}>
    <div className="library-collection-mark" aria-hidden="true">✦</div>
    <div className="library-collection-copy"><h3>{item.label}</h3>{item.description && <p>{item.description}</p>}{item.meta && <div className="library-card-meta">{item.meta.map((value) => <span key={value}>{value}</span>)}</div>}</div>
    <div className="library-collection-actions"><button type="button" className="secondary-button tiny" disabled={item.disabled} onClick={() => onAction?.(item)}>{item.actionLabel ?? actionLabel}</button>{renderExtraActions?.(item)}</div>
    {item.children}
  </article>;
}

/**
 * Consolidated Library surface. Gallery's media and virtualization primitives
 * are intentionally reused so historical outputs never disappear when the
 * Gallery route is folded into Generated.
 */
function MaterialThumbnail({ route, fallbackRoute, loadAssetMedia }: { route?: string; fallbackRoute?: string; loadAssetMedia?: ProtectedMediaLoader }) {
  // thumbnail が無い Asset（アップロード画像など）は本体へ切り替える。
  const media = useProtectedMedia(route, loadAssetMedia);
  const fallback = useProtectedMedia(media.error ? fallbackRoute : undefined, loadAssetMedia);
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [route, media.url, fallback.url]);
  const source = loadAssetMedia ? (media.url ?? fallback.url) : route;
  return <div className="material-card-thumbnail">{source && !failed ? <img src={source} alt="" onError={() => setFailed(true)} /> : <span aria-label="画像なし">✦</span>}</div>;
}

const materialLabels: Record<MaterialCategory, string> = { character: "キャラ", style: "画風", prop: "小道具", background: "背景", outfit: "衣装" };

export function LibraryWorkspace({ sharedCharacterClient, identityPacks, generated, galleryItems, generatedDetail, sequenceApiClient, galleryStatus, onOpenStoryboard, assets = [], presets, presetApiClient, variationProgramApiClient, activePresetIds, onPresetStackChange, onPresetChanged, onPresetDeleted, onSelectPromptComponent, onOpenHelp, templates, creativeMemory, creativeMemoryCount = 0, iibApiClient, activeSection, onSectionChange, loadAssetMedia, onOpenCreate, onUploadAsset, onRenameAsset, onSelectAsset, characterCatalogApiClient, projectId, canvasApiClient, imageTransformApiClient, transformJobClient, onImageTransformCompleted, onSelectPreset, onSelectTemplate, imageToolsApiClient, mossCaptionApiClient, assistantEditingApiClient, imageGenerationApiClient, onImageToolRunCreated, onImageToolUsePrompt, onImageToolLoadSettings, onImageToolUseAsReference, onImageToolCreateVariation, hiddenOutputVersionIds, onSetOutputsHidden, onSetOutputsFavorite, onUseOutputsAsReference, onUseOutputPrompt, onQueuePromptBatch, title, description }: LibraryWorkspaceProps) {
  const { locale } = useLocale();
  const copy = labels[locale];
  const [internalSection, setInternalSection] = useState<LibrarySection>(activeSection ?? "generated");
  const [query, setQuery] = useState("");
  const [loadedPresets, setLoadedPresets] = useState<PresetRevision[]>([]);
  const [presetsLoaded, setPresetsLoaded] = useState(false);
  const [presetImportPreview, setPresetImportPreview] = useState<PresetImportPreview>();
  const presetImportRef = useRef<HTMLInputElement>(null);
  const [promptComponents, setPromptComponents] = useState<PromptComponent[]>([]);
  const [materialCategory, setMaterialCategory] = useState<MaterialCategory | null>("character");
  const [materialQuery, setMaterialQuery] = useState("");
  const [materialEditor, setMaterialEditor] = useState<{ component?: PromptComponent; category?: MaterialCategory | null; asset?: LibraryAsset; duplicate?: boolean }>();
  const [selectedAsset, setSelectedAsset] = useState<LibraryAsset>();
  const [catalogOpen, setCatalogOpen] = useState(false);
  const [sharedCharactersOpen, setSharedCharactersOpen] = useState(false);
  const [references, setReferences] = useState<Record<string, AdoptedCharacter[]>>({});
  const [referenceEpoch, setReferenceEpoch] = useState(0);
  useEffect(() => { if (!sharedCharacterClient) return; let active = true; void sharedCharacterClient.reverseAll().then(result => { if (!active) return; const grouped: Record<string, AdoptedCharacter[]> = {}; result.items.filter(item => item.asset_type === "prompt_component").forEach(item => { (grouped[item.asset_id] ??= []).push(item.character); }); setReferences(grouped); }).catch(() => { if (active) setMaterialError("共有キャラクターの参照を取得できませんでした。"); }); return () => { active = false; }; }, [sharedCharacterClient, referenceEpoch, projectId]);
  const [dropFiles, setDropFiles] = useState<File[]>([]);
  const [materialError, setMaterialError] = useState<string>();
  const reloadMaterials = useCallback(async () => {
    if (!variationProgramApiClient) return;
    try { setPromptComponents(await variationProgramApiClient.listComponents({ includeRevisions: true })); }
    catch (error) { setMaterialError(error instanceof Error ? error.message : "素材の一覧を取得できませんでした。"); }
  }, [variationProgramApiClient]);
  const [presetImportConflicts, setPresetImportConflicts] = useState<string[]>([]);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState(false);
  const [iibFrame, setIibFrame] = useState<IibFrameState>({ status: "idle" });
  const [iibRetryEpoch, setIibRetryEpoch] = useState(0);
  const [renamingAssetId, setRenamingAssetId] = useState<string>();
  const [renameAssetValue, setRenameAssetValue] = useState("");
  const [selectedTransformAssetIds, setSelectedTransformAssetIds] = useState<Set<string>>(new Set());
  const [selectedCaptionAssetIds, setSelectedCaptionAssetIds] = useState<Set<string>>(new Set());
  const [mossCaptionPanelSources, setMossCaptionPanelSources] = useState<MossCaptionPanelSource[]>();
  const [transformSources, setTransformSources] = useState<ImageTransformSource[]>();
  const [selectionMode, setSelectionMode] = useState(false);
  const [reviewOpen, setReviewOpen] = useState(false);
  const [selectedOutputIds, setSelectedOutputIds] = useState<Set<string>>(() => new Set());
  const [imageToolItem, setImageToolItem] = useState<GalleryMediaItem>();
  const [batchToolsOpen, setBatchToolsOpen] = useState(false);
  const [datasetHandoffOpen, setDatasetHandoffOpen] = useState(false);
  const [generatedView, setGeneratedView] = useState<"all" | "favorites" | "hidden">("all");
  const [mediaFilter, setMediaFilter] = useState<"all" | "picture" | "video">("all");
  const [bulkBusy, setBulkBusy] = useState(false);
  const [bulkNotice, setBulkNotice] = useState<string>();
  const availableSections = useMemo<LibrarySection[]>(() => [...BASE_SECTIONS, ...(iibApiClient ? ["browser" as const] : []), ...(variationProgramApiClient ? ["materials" as const] : []), ...(presets !== undefined || presetApiClient ? ["presets" as const] : []), ...(templates !== undefined ? ["templates" as const] : []), ...(creativeMemory !== undefined ? ["memory" as const] : [])], [creativeMemory, iibApiClient, presetApiClient, presets, templates, variationProgramApiClient]);
  const { tagDictionary } = usePromptAssistSettings();
  const promptSearchEntries = useMemo<PromptSearchEntry[]>(() => [
    ...dedupeHistoryPrompts((generated ?? galleryItems ?? []).filter((item) => item.prompt?.trim()).map((item) => ({ id: item.id, source: "history" as const, prompt: item.prompt as string, createdAt: item.createdAt, ref: item }))),
    ...promptComponents.filter((item) => item.status === "active" && item.latestRevision?.templateSource).map((item) => ({ id: item.componentId, source: "library" as const, prompt: item.latestRevision?.templateSource ?? "", label: item.latestRevision?.label })),
  ], [galleryItems, generated, promptComponents]);
  const currentSection = availableSections.includes(activeSection ?? internalSection) ? (activeSection ?? internalSection) : "generated";
  const outputs = useMemo(() => generated ?? galleryItems ?? [], [generated, galleryItems]);
  const isHidden = useCallback((item: GalleryMediaItem) => Boolean(item.outputVersionId && hiddenOutputVersionIds?.has(item.outputVersionId)), [hiddenOutputVersionIds]);
  const hiddenCount = useMemo(() => outputs.filter(isHidden).length, [isHidden, outputs]);
  const filteredOutputs = useMemo(() => outputs.filter((item) => {
    if (generatedView === "hidden" ? !isHidden(item) : isHidden(item)) return false;
    if (generatedView === "favorites" && !item.favorite) return false;
    if (mediaFilter !== "all" && (item.mediaType ?? "picture") !== mediaFilter) return false;
    return matchesSearch([item.title, item.label, item.prompt, ...(item.meta ?? [])].filter(Boolean).join(" "), query);
  }), [generatedView, isHidden, mediaFilter, outputs, query]);
  const selectedOutputs = useMemo(() => outputs.filter((item) => selectedOutputIds.has(item.id)), [outputs, selectedOutputIds]);
  const editableSelectedOutputs = useMemo(
    () => selectedOutputs.filter((item) => item.mediaType !== "video" && item.mediaType !== "audio" && Boolean(item.outputVersionId || item.assetId) && Boolean(item.contentUrl)),
    [selectedOutputs],
  );
  const selectedCaptionOutputs = useMemo(() => selectedOutputs.filter((item) => item.mediaType !== "video" && item.mediaType !== "audio" && Boolean(item.outputVersionId || item.assetId)), [selectedOutputs]);
  const selectedUnsupportedCaptionOutputs = useMemo(() => selectedOutputs.filter((item) => item.mediaType === "video" || item.mediaType === "audio"), [selectedOutputs]);
  const selectedCaptionOutputSources = useMemo<MossCaptionPanelSource[]>(() => selectedCaptionOutputs.flatMap((item) => {
    const sourceType = item.outputVersionId ? "output_version" as const : "asset" as const;
    const sourceId = item.outputVersionId ?? item.assetId;
    const assetChecksum = item.backingAssetChecksum ?? (item.assetId ? assets.find((asset) => asset.assetId === item.assetId)?.checksum : undefined);
    const checksum = item.outputVersionId ? assetChecksum : item.checksum ?? assetChecksum;
    return sourceId && checksum ? [{ sourceType, sourceId, checksum, label: item.label ?? item.title }] : [];
  }), [assets, selectedCaptionOutputs]);
  const filteredAssets = useMemo(() => assets.filter((asset) => matchesSearch(`${asset.label} ${asset.mediaType}`, query)), [assets, query]);
  const captionUnsupportedCount = useMemo(() => filteredAssets.filter((asset) => asset.mediaType === "picture" && asset.state === "ready" && asset.mimeType.startsWith("image/") && !isMossCaptionableAsset(asset)).length, [filteredAssets]);
  const allCaptionableAssets = useMemo(() => assets.filter((asset) => isMossCaptionableAsset(asset)), [assets]);
  const captionableAssets = useMemo(() => filteredAssets.filter((asset) => isMossCaptionableAsset(asset)), [filteredAssets]);
  const selectedCaptionAssetSources = useMemo<MossCaptionPanelSource[]>(() => allCaptionableAssets.flatMap((asset) => selectedCaptionAssetIds.has(asset.assetId)
    ? [{ sourceType: "asset" as const, sourceId: asset.assetId, checksum: asset.checksum, label: asset.label }]
    : []), [allCaptionableAssets, selectedCaptionAssetIds]);
  const transformAvailable = Boolean(imageTransformApiClient && transformJobClient);
  const transformableAssets = useMemo(() => filteredAssets.flatMap((asset) => {
    const source = imageTransformSource(asset);
    return source ? [{ asset, source }] : [];
  }), [filteredAssets]);
  const transformSourcesByAssetId = useMemo(() => new Map(transformableAssets.map(({ source }) => [source.assetId, source])), [transformableAssets]);
  const selectedTransformSources = useMemo(() => Array.from(selectedTransformAssetIds).flatMap((assetId) => {
    const source = transformSourcesByAssetId.get(assetId);
    return source ? [source] : [];
  }), [selectedTransformAssetIds, transformSourcesByAssetId]);
  const hydratedPresetItems = useMemo<LibraryCollectionItem[]>(() => loadedPresets.map((item) => ({ id: item.presetId, label: item.name, description: item.description, meta: [`Revision ${item.revision}`, ...(item.modelFamily ? [item.modelFamily] : [])], preset: item })), [loadedPresets]);
  const effectivePresets = presetsLoaded ? hydratedPresetItems : (presets ?? hydratedPresetItems);
  const filteredPresets = useMemo(() => effectivePresets.filter((item) => matchesSearch(`${item.label} ${item.description ?? ""} ${(item.meta ?? []).join(" ")}`, query)), [effectivePresets, query]);
  const filteredTemplates = useMemo(() => (templates ?? []).filter((item) => matchesSearch(`${item.label} ${item.description ?? ""} ${(item.meta ?? []).join(" ")}`, query)), [templates, query]);

  useEffect(() => {
    setSelectedTransformAssetIds((current) => {
      const allowed = new Set(assets.map((asset) => asset.assetId));
      const next = new Set(Array.from(current).filter((assetId) => allowed.has(assetId)));
      const unchanged = next.size === current.size && Array.from(next).every((assetId) => current.has(assetId));
      return unchanged ? current : next;
    });
  }, [assets]);

  useEffect(() => {
    setSelectedCaptionAssetIds((current) => {
      const allowed = new Set(assets.filter((asset) => isMossCaptionableAsset(asset)).map((asset) => asset.assetId));
      const next = new Set(Array.from(current).filter((assetId) => allowed.has(assetId)));
      const unchanged = next.size === current.size && Array.from(next).every((assetId) => current.has(assetId));
      return unchanged ? current : next;
    });
  }, [assets]);

  const toggleTransformAsset = useCallback((assetId: string) => {
    setSelectedTransformAssetIds((current) => {
      const next = new Set(current);
      if (next.has(assetId)) next.delete(assetId); else next.add(assetId);
      return next;
    });
  }, []);
  const toggleCaptionAsset = useCallback((assetId: string) => {
    setSelectedCaptionAssetIds((current) => {
      const next = new Set(current);
      if (next.has(assetId)) next.delete(assetId); else next.add(assetId);
      return next;
    });
  }, []);
  const selectAllTransformable = useCallback(() => {
    setSelectedTransformAssetIds(new Set(transformableAssets.map(({ source }) => source.assetId)));
  }, [transformableAssets]);
  const clearTransformSelection = useCallback(() => setSelectedTransformAssetIds(new Set()), []);
  const clearCaptionAssetSelection = useCallback(() => setSelectedCaptionAssetIds(new Set()), []);
  const selectAllCaptionAssets = useCallback(() => setSelectedCaptionAssetIds(new Set(captionableAssets.map((asset) => asset.assetId))), [captionableAssets]);
  const openMossCaptionPanel = useCallback((sources: MossCaptionPanelSource[]) => {
    if (sources.length > 0) setMossCaptionPanelSources(sources);
  }, []);
  const openSelectedTransforms = useCallback(() => {
    if (selectedTransformSources.length) setTransformSources(selectedTransformSources);
  }, [selectedTransformSources]);

  useEffect(() => {
    let active = true;
    if (currentSection !== "browser" || !iibApiClient) return () => { active = false; };
    setIibFrame({ status: "loading" });
    void iibApiClient.openSession().then((session) => {
      if (!active) return;
      if (!session.enabled || !session.available || !session.path) { setIibFrame({ status: "error" }); return; }
      setIibFrame({ status: "ready", path: session.path });
    }).catch(() => { if (active) setIibFrame({ status: "error" }); });
    return () => { active = false; };
  }, [currentSection, iibApiClient, iibRetryEpoch]);

  useEffect(() => {
    let active = true;
    if (!presetApiClient) return () => { active = false; };
    void presetApiClient.list().then((result) => { if (active) { setLoadedPresets(result.items); setPresetsLoaded(true); } }).catch(() => { if (active) { setLoadedPresets([]); setPresetsLoaded(true); } });
    return () => { active = false; };
  }, [presetApiClient]);

  useEffect(() => {
    let active = true;
    if (!variationProgramApiClient) return () => { active = false; };
    void variationProgramApiClient.listComponents({ includeRevisions: true }).then((items) => { if (active) setPromptComponents(items.filter((item) => Boolean(item.latestRevision))); }).catch(() => { if (active) setPromptComponents([]); });
    return () => { active = false; };
  }, [variationProgramApiClient]);

  const setPresetStack = useCallback((next: string[]) => {
    onPresetStackChange?.([...next]);
  }, [onPresetStackChange]);
  const usePreset = useCallback((item: LibraryCollectionItem) => {
    const id = item.preset?.presetId ?? item.id;
    const current = activePresetIds ? [...activePresetIds] : [];
    if (!current.includes(id)) setPresetStack([...current, id]);
    onSelectPreset?.(item);
  }, [activePresetIds, onSelectPreset, setPresetStack]);
  const patchPreset = useCallback(async (item: LibraryCollectionItem, patch: { name?: string; description?: string }) => {
    if (!presetApiClient || !item.preset) return;
    try {
      const updated = await presetApiClient.patch(item.preset.presetId, patch, item.preset.revision);
      setLoadedPresets((current) => current.map((entry) => entry.presetId === updated.presetId ? updated : entry));
      onPresetChanged?.(updated);
    } catch {
      setLoadedPresets((current) => current);
    }
  }, [onPresetChanged, presetApiClient]);
  const presetExtraActions = useCallback((item: LibraryCollectionItem) => {
    if (!presetApiClient || !item.preset) return null;
    return <>
      <button type="button" className="text-button tiny" onClick={() => { const name = window.prompt("Preset name", item.preset?.name)?.trim(); if (name && name !== item.preset?.name) void patchPreset(item, { name }); }}>Rename</button>
      <button type="button" className="text-button tiny" onClick={() => { const description = window.prompt("Preset description", item.preset?.description ?? ""); if (description !== null) void patchPreset(item, { description }); }}>Edit</button>
      <button type="button" className="text-button tiny danger" onClick={() => { if (window.confirm(`Delete ${item.preset?.name ?? "this preset"}?`)) { void presetApiClient.remove(item.preset!.presetId).then(() => { setLoadedPresets((current) => current.filter((entry) => entry.presetId !== item.preset!.presetId)); setPresetStack((activePresetIds ? [...activePresetIds] : []).filter((id) => id !== item.preset!.presetId)); onPresetDeleted?.(item.preset!.presetId); }).catch(() => undefined); } }}>Delete</button>
    </>;
  }, [activePresetIds, onPresetDeleted, patchPreset, presetApiClient, setPresetStack]);

  const exportGenerationPresets = useCallback(() => {
    const records = loadedPresets.length ? loadedPresets : effectivePresets.map((item) => item.preset).filter((item): item is PresetRevision => Boolean(item));
    if (!records.length) return;
    downloadJson("generation-presets.json", serializePresetExport(records));
  }, [effectivePresets, loadedPresets]);
  const readPresetImport = async (file: File | undefined) => {
    if (!file) return;
    try {
      const preview = parsePresetImport(await readFileText(file));
      const existing = new Set(effectivePresets.map((item) => item.label.trim().toLocaleLowerCase()));
      const conflicts = preview.items.filter((item) => existing.has(item.name.trim().toLocaleLowerCase())).map((item) => item.name);
      setPresetImportConflicts(conflicts);
      setPresetImportPreview({ ...preview, warnings: [...preview.warnings, ...conflicts.map((name) => `${name}: choose Rename or Skip before importing.`)] });
    }
    catch { setPresetImportConflicts([]); setPresetImportPreview({ valid: false, items: [], errors: ["Unable to read the import file."], warnings: [] }); }
    finally { if (presetImportRef.current) presetImportRef.current.value = ""; }
  };
  const commitPresetImport = async () => {
    if (!presetApiClient || !presetImportPreview?.valid || !presetImportPreview.items.length || presetImportConflicts.length) return;
    const created: PresetRevision[] = [];
    try {
      for (const item of presetImportPreview.items) created.push(await presetApiClient.create(presetInputFromExport(item)));
      setLoadedPresets((current) => [...current, ...created]); created.forEach((item) => onPresetChanged?.(item)); setPresetImportPreview(undefined); setPresetImportConflicts([]);
    } catch {
      for (const item of created.reverse()) {
        try { await presetApiClient.remove(item.presetId); } catch { /* best-effort rollback; keep the error visible */ }
      }
      // The preview is intentionally retained so a transient write failure is
      // visible and can be retried without mutating existing revisions.
    }
  };
  const presetHeaderActions = presetApiClient ? <><button type="button" className="secondary-button tiny" onClick={exportGenerationPresets} disabled={!loadedPresets.length && !effectivePresets.some((item) => Boolean(item.preset))}>Export</button><button type="button" className="secondary-button tiny" onClick={() => presetImportRef.current?.click()}>Import</button><input ref={presetImportRef} type="file" accept="application/json,.json" className="sr-only" onChange={(event) => void readPresetImport(event.target.files?.[0])} /></> : undefined;
  const presetImportDialog = presetImportPreview ? <section className="preset-import-preview panel-card" aria-label="Preset import preview"><h3>Import preview</h3>{presetImportPreview.errors.map((item) => <p className="form-error" role="alert" key={item}>{item}</p>)}{presetImportPreview.warnings.map((item) => <p className="form-hint" key={item}>{item}</p>)}{presetImportConflicts.length > 0 && <div className="preset-import-conflicts" role="alert"><p>Existing preset names need an explicit conflict choice before import.</p><button type="button" onClick={() => { setPresetImportPreview((current) => current ? { ...current, items: current.items.map((item) => presetImportConflicts.includes(item.name) ? { ...item, name: `${item.name} (imported)` } : item) } : current); setPresetImportConflicts([]); }}>Rename</button><button type="button" onClick={() => { setPresetImportPreview((current) => current ? { ...current, items: current.items.filter((item) => !presetImportConflicts.includes(item.name)) } : current); setPresetImportConflicts([]); }}>Skip</button></div>}{presetImportPreview.items.map((item) => <p key={item.name}>{item.name}</p>)}<button type="button" onClick={() => { setPresetImportPreview(undefined); setPresetImportConflicts([]); }}>Cancel</button><button type="button" onClick={() => void commitPresetImport()} disabled={!presetImportPreview.valid || !presetImportPreview.items.length || Boolean(presetImportConflicts.length)}>Import presets</button></section> : null;

  useEffect(() => {
    const visibleIds = new Set(outputs.map((item) => item.id));
    setSelectedOutputIds((current) => {
      const next = new Set(Array.from(current).filter((id) => visibleIds.has(id)));
      return next.size === current.size ? current : next;
    });
  }, [outputs]);

  const runBulk = async (action: () => Promise<void>, message: string) => {
    setBulkBusy(true);
    setBulkNotice(undefined);
    try {
      await action();
      setBulkNotice(message);
      setSelectedOutputIds(new Set());
    } catch (reason) {
      setBulkNotice(reason instanceof Error ? reason.message : "The action could not be completed.");
    } finally {
      setBulkBusy(false);
    }
  };
  const toggleOutputSelection = (id: string) => {
    setSelectedOutputIds((current) => {
      const next = new Set(current);
      if (next.has(id)) next.delete(id); else next.add(id);
      return next;
    });
  };

  const outputSource = (item: GalleryMediaItem): ImageToolSource | undefined =>
    item.outputVersionId
      ? { sourceType: "output_version", sourceId: item.outputVersionId }
      : item.assetId
        ? { sourceType: "asset", sourceId: item.assetId }
        : undefined;

  const selectedBatchSources = useMemo(
    () => editableSelectedOutputs.map(outputSource).filter((item): item is ImageToolSource => Boolean(item)),
    [editableSelectedOutputs],
  );

  const datasetHandoffSources = useMemo(
    () => editableSelectedOutputs.flatMap((item) => {
      const source = outputSource(item);
      return source ? [{ ...source, label: item.label ?? item.title }] : [];
    }),
    [editableSelectedOutputs],
  );

  const setSection = (section: LibrarySection) => {
    setInternalSection(section);
    onSectionChange?.(section);
  };
  const handleUpload = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file || !onUploadAsset) return;
    setUploading(true);
    setUploadError(false);
    try { await onUploadAsset(file); } catch { setUploadError(true); }
    finally { setUploading(false); }
  };
  const beginAssetRename = (asset: LibraryAsset) => {
    setRenamingAssetId(asset.assetId);
    setRenameAssetValue(asset.label);
  };
  const submitAssetRename = async (asset: LibraryAsset) => {
    const next = renameAssetValue.trim();
    if (!next || !onRenameAsset) {
      setRenamingAssetId(undefined);
      return;
    }
    try {
      await onRenameAsset(asset, next);
      setRenamingAssetId(undefined);
    } catch {
      // Keep the form open so a transient scoped write failure is recoverable
      // without losing the user's proposed name.
    }
  };

  const filteredMaterials = promptComponents.filter(item => (item.materialCategory ?? null) === materialCategory && [item.latestRevision?.label, item.handle, ...(item.aliases ?? []), item.latestRevision?.templateSource, ...(item.latestRevision?.positiveSegments ?? []).map(segment => segment.templateSource)].join(" ").toLocaleLowerCase().includes(materialQuery.toLocaleLowerCase()));

  return <section className="library-workspace" data-library-workspace data-library-section={currentSection}>
    <header className="page-heading library-workspace-heading">
      <div><h1>{title ?? "Library"}</h1>{description && <p className="heading-copy">{description}</p>}</div>
      <div className="library-workspace-actions">{onOpenCreate && <button type="button" className="primary-button small" onClick={onOpenCreate}>{copy.newGeneration}</button>}</div>
    </header>
    <div className="library-toolbar">
      <div className="library-sections" role="tablist" aria-label="Library sections">
        {availableSections.map((section) => <button key={section} type="button" role="tab" aria-selected={currentSection === section} aria-controls={`library-panel-${section}`} className={`library-section-tab ${currentSection === section ? "active" : ""}`} onClick={() => setSection(section)}>{sectionLabel(section, copy)}{section !== "browser" && <span>{section === "generated" ? outputs.length : section === "assets" ? assets.length : section === "materials" ? promptComponents.filter(item => item.materialCategory != null).length : section === "presets" ? effectivePresets.length : section === "templates" ? (templates ?? []).length : creativeMemoryCount}</span>}</button>)}
      </div>
      {currentSection !== "browser" && <label className="library-search"><span className="sr-only">{copy.search}</span><input className="studio-input" type="search" value={query} onChange={(event) => setQuery(event.target.value)} placeholder={copy.searchPlaceholder} aria-label={copy.search} /></label>}
    </div>

    <div className="library-panel" id={`library-panel-${currentSection}`} role="tabpanel" aria-label={sectionLabel(currentSection, copy)}>
      {currentSection === "generated" && <>
        {sequenceApiClient && <StoryboardLibrary client={sequenceApiClient} outputs={outputs} galleryStatus={galleryStatus} hiddenOutputVersionIds={hiddenOutputVersionIds} loadAssetMedia={loadAssetMedia} onOpenStoryboard={onOpenStoryboard} />}
        <div className="section-heading">
          <h2 className="sr-only">{copy.generatedTitle}</h2>
          <div className="section-heading-actions">
            <div className="library-generated-filters" role="group" aria-label="Generated filters">
              <button type="button" className="secondary-button tiny" aria-pressed={generatedView === "all"} onClick={() => setGeneratedView("all")}>All</button>
              <button type="button" className="secondary-button tiny" aria-pressed={generatedView === "favorites"} onClick={() => setGeneratedView("favorites")}>★ Favorites</button>
              {onSetOutputsHidden && <button type="button" className="secondary-button tiny" aria-pressed={generatedView === "hidden"} onClick={() => setGeneratedView("hidden")}>Hidden{hiddenCount ? ` (${hiddenCount})` : ""}</button>}
              <select className="studio-select library-media-filter" aria-label="Media type" value={mediaFilter} onChange={(event) => setMediaFilter(event.target.value as "all" | "picture" | "video")}><option value="all">All media</option><option value="picture">Images</option><option value="video">Videos</option></select>
            </div>
            {(imageToolsApiClient || mossCaptionApiClient || onSetOutputsHidden || onSetOutputsFavorite) && <button type="button" className="secondary-button tiny" aria-pressed={selectionMode} onClick={() => { setSelectionMode((value) => !value); setBatchToolsOpen(false); setBulkNotice(undefined); }}>{selectionMode ? "Done selecting" : "Select"}</button>}
            <span className="section-meta">{filteredOutputs.length} output{filteredOutputs.length === 1 ? "" : "s"}</span>
          </div>
        </div>
        {selectionMode && <div className="library-selection-bar" role="toolbar" aria-label="Generated selection">
          <strong>{selectedOutputIds.size} selected</strong>
          <button type="button" className="secondary-button tiny" onClick={() => setSelectedOutputIds(new Set(filteredOutputs.map((item) => item.id)))}>Select visible</button>
          <button type="button" className="secondary-button tiny" onClick={() => setSelectedOutputIds(new Set())} disabled={!selectedOutputIds.size}>Clear</button>
          {mossCaptionApiClient && selectedCaptionOutputSources.length > 0 && <button type="button" className="secondary-button tiny" disabled={selectedCaptionOutputSources.length !== selectedCaptionOutputs.length || selectedUnsupportedCaptionOutputs.length > 0} onClick={() => openMossCaptionPanel(selectedCaptionOutputSources)}>Caption images with MOSS</button>}
          {mossCaptionApiClient && selectedUnsupportedCaptionOutputs.length > 0 && <span className="form-hint" role="status">Clear selected videos or audio; MOSS captions accept images only.</span>}
          {imageToolsApiClient && <button type="button" className="primary-button tiny" disabled={editableSelectedOutputs.length !== 1} onClick={() => setImageToolItem(editableSelectedOutputs[0])}>Image Tools</button>}
          {imageToolsApiClient && <button type="button" className="secondary-button tiny" disabled={selectedBatchSources.length < 2} onClick={() => setBatchToolsOpen(true)}>Batch Tools</button>}
          {imageToolsApiClient?.createDatasetHandoff && <button type="button" className="secondary-button tiny" disabled={!datasetHandoffSources.length} onClick={() => setDatasetHandoffOpen(true)}>Send to LoRA Dataset</button>}
          {onSetOutputsFavorite && <button type="button" className="secondary-button tiny" disabled={bulkBusy || !selectedOutputs.some((item) => item.runId)} onClick={() => void runBulk(() => onSetOutputsFavorite(selectedOutputs.filter((item) => item.runId), !selectedOutputs.every((item) => item.favorite)), selectedOutputs.every((item) => item.favorite) ? "Removed Favorite" : "Marked as Favorite")}>{selectedOutputs.length && selectedOutputs.every((item) => item.favorite) ? "Unfavorite" : "★ Favorite"}</button>}
          {onUseOutputsAsReference && <button type="button" className="secondary-button tiny" disabled={!editableSelectedOutputs.length || editableSelectedOutputs.length > 8} onClick={() => onUseOutputsAsReference(editableSelectedOutputs)}>Use as reference</button>}
          {onImageToolCreateVariation && <button type="button" className="secondary-button tiny" disabled={editableSelectedOutputs.length !== 1} onClick={() => onImageToolCreateVariation(editableSelectedOutputs[0], editableSelectedOutputs[0].prompt)}>Create variation</button>}
          {onUseOutputPrompt && <button type="button" className="secondary-button tiny" disabled={selectedOutputs.length !== 1 || !selectedOutputs[0]?.prompt} onClick={() => onUseOutputPrompt(selectedOutputs[0])}>Use prompt</button>}
          {onSetOutputsHidden && (generatedView === "hidden"
            ? <button type="button" className="secondary-button tiny" disabled={bulkBusy || !selectedOutputs.some((item) => item.outputVersionId)} onClick={() => void runBulk(() => onSetOutputsHidden(selectedOutputs.filter((item) => item.outputVersionId), false), "Restored to Library")}>Restore</button>
            : <button type="button" className="secondary-button tiny studio-button-danger" disabled={bulkBusy || !selectedOutputs.some((item) => item.outputVersionId)} onClick={() => { if (window.confirm(`Hide ${selectedOutputs.length} output(s) from Library? Files, Run history and lineage are kept and can be restored from Hidden.`)) void runBulk(() => onSetOutputsHidden(selectedOutputs.filter((item) => item.outputVersionId), true), "Hidden from Library (restorable)"); }}>Delete (hide)</button>)}
          <span className="form-hint" role="status">{bulkNotice ?? (selectedBatchSources.length > 1 ? "Each selected image will run as its own durable Image Tool job." : "")}</span>
        </div>}
        {filteredOutputs.length
            ? <GeneratedGallery items={filteredOutputs} loadAssetMedia={loadAssetMedia} selectedIds={selectedOutputIds} onSelect={selectionMode ? item => toggleOutputSelection(item.id) : undefined} />
            : <div className="library-empty panel-card"><div className="empty-icon" aria-hidden="true">✦</div><div><h3>{copy.emptyGenerated}</h3><p>{copy.emptyGeneratedCopy}</p></div>{onOpenCreate && <button type="button" className="secondary-button tiny" onClick={onOpenCreate}>{copy.newGeneration}</button>}</div>}
      </>}
      {currentSection === "generated" && generatedDetail && <details className="generated-advanced" open={reviewOpen} onToggle={event => setReviewOpen(event.currentTarget.open)}><summary>Review / Compare / Output actions</summary>{reviewOpen && generatedDetail}</details>}
      {currentSection === "assets" && <div onDragOver={event => { if (event.dataTransfer.types.includes("Files")) event.preventDefault(); }} onDrop={event => { event.preventDefault(); setDropFiles(Array.from(event.dataTransfer.files).filter(file => file.type.startsWith("image/"))); }}>
        <div className="section-heading"><div><p className="eyebrow">ASSETS</p><h2>{copy.assetsTitle} <InlineHelp label={copy.assetsTitle}>{copy.assetsCopy}</InlineHelp></h2></div><span className="section-meta">{filteredAssets.length} asset{filteredAssets.length === 1 ? "" : "s"}</span></div>
        {mossCaptionApiClient && (captionableAssets.length > 0 || selectedCaptionAssetSources.length > 0) && <div className="moss-caption-asset-selection-bar" role="toolbar" aria-label="MOSS caption selection">
          <strong>{selectedCaptionAssetSources.length ? `${selectedCaptionAssetSources.length} image${selectedCaptionAssetSources.length === 1 ? "" : "s"} selected` : "Select image Assets for MOSS captions"}</strong>
          <div><button type="button" className="text-button tiny" onClick={selectAllCaptionAssets} disabled={!captionableAssets.length}>Select visible</button>
            {selectedCaptionAssetSources.length > 0 && <><button type="button" className="text-button tiny" onClick={clearCaptionAssetSelection}>Clear</button><button type="button" className="secondary-button tiny" onClick={() => openMossCaptionPanel(selectedCaptionAssetSources)}>Caption selected</button></>}
          </div>
          <small className="moss-caption-format-note">Caption supports PNG, JPEG and WebP only. Animated WebP is captioned from its first frame.{captionUnsupportedCount > 0 ? ` ${captionUnsupportedCount} other image format${captionUnsupportedCount === 1 ? " is" : "s are"} not selectable.` : ""}</small>
        </div>}
        {transformAvailable && transformableAssets.length > 0 && <div className="image-transform-selection-bar" role="toolbar" aria-label="Image transform selection">
          <strong>{selectedTransformSources.length ? `${selectedTransformSources.length} image${selectedTransformSources.length === 1 ? "" : "s"} selected` : "Select images to transform"}</strong>
          <div className="image-transform-selection-actions">
            <button type="button" className="text-button tiny" onClick={selectAllTransformable}>Select all images</button>
            {selectedTransformSources.length > 0 && <><button type="button" className="text-button tiny" onClick={clearTransformSelection}>Clear</button><button type="button" className="secondary-button tiny" onClick={openSelectedTransforms}>Transform selected</button></>}
          </div>
        </div>}
        {onUploadAsset && <label className={`upload-zone library-upload-zone ${uploading ? "is-uploading" : ""}`}><input type="file" accept="image/*,video/*,audio/*" onChange={(event) => void handleUpload(event)} disabled={uploading} /><span className="upload-icon" aria-hidden="true">+</span><strong>{uploading ? "Uploading…" : copy.uploadCopy}</strong><span>{copy.upload}</span><small>{copy.uploadHint}</small></label>}
        {uploadError && <p className="form-error" role="alert">{copy.uploadFailed}</p>}
        {filteredAssets.length ? <VirtualizedGalleryGrid className="library-assets-grid" items={filteredAssets.map(libraryAssetToMediaItem)} renderItem={(item, index) => {
          const asset = filteredAssets[index];
          if (!asset) return null;
          const renaming = renamingAssetId === asset.assetId;
          const transformSource = imageTransformSource(asset);
          const transformSelected = selectedTransformAssetIds.has(asset.assetId);
          const captionableAsset = isMossCaptionableAsset(asset);
          const transformControls = transformAvailable && transformSource ? <div className="image-transform-card-controls" onClick={(event) => event.stopPropagation()}>
            <label className="image-transform-select"><input type="checkbox" aria-label={`Select ${asset.label} for transform`} checked={transformSelected} onChange={() => toggleTransformAsset(asset.assetId)} />Select</label>
            <button type="button" className="secondary-button tiny" onClick={() => setTransformSources([transformSource])}>Transform</button>
          </div> : undefined;
          const cardControls = mossCaptionApiClient && captionableAsset
            ? <div className="library-asset-action-controls" onClick={(event) => event.stopPropagation()}>
              <label className="library-moss-caption-select"><input type="checkbox" aria-label={`Select ${asset.label} for MOSS captions`} checked={selectedCaptionAssetIds.has(asset.assetId)} onChange={() => toggleCaptionAsset(asset.assetId)} />Caption</label>
              {transformControls}
            </div>
            : transformControls;
          return <div key={item.id} className={`${"library-asset-selectable "}image-transform-selectable ${transformSelected ? "is-transform-selected" : ""}`.trim()}>
            <GalleryMediaCard item={{ ...item, children: cardControls }} loadAssetMedia={loadAssetMedia} onOpen={renaming ? undefined : () => { setSelectedAsset(asset); onSelectAsset?.(asset); }} />
            {variationProgramApiClient && asset.mediaType === "picture" && <div onClick={event => event.stopPropagation()}><button type="button" className="text-button tiny" onClick={() => setMaterialEditor({ category: "character", asset })}>キャラ素材を作る</button><button type="button" className="text-button tiny" onClick={() => setMaterialEditor({ category: "outfit", asset })}>衣装素材を作る</button><button type="button" className="text-button tiny" onClick={() => setMaterialEditor({ category: "style", asset })}>画風素材を作る</button></div>}
            {onRenameAsset && (renaming ? <form className="library-asset-rename" aria-label={`Rename ${asset.label}`} onSubmit={(event) => { event.preventDefault(); void submitAssetRename(asset); }} onClick={(event) => event.stopPropagation()}>
              <label>Asset name<input aria-label="Asset name" value={renameAssetValue} maxLength={160} autoFocus onChange={(event) => setRenameAssetValue(event.target.value)} /></label>
              <div><button type="submit" className="secondary-button tiny" disabled={!renameAssetValue.trim()}>Save name</button><button type="button" className="text-button tiny" onClick={() => setRenamingAssetId(undefined)}>Cancel</button></div>
            </form> : <button type="button" className="text-button tiny library-asset-rename-trigger" onClick={(event) => { event.stopPropagation(); beginAssetRename(asset); }}>Rename</button>)}
          </div>;
        }} /> : <div className="library-empty panel-card"><div className="empty-icon" aria-hidden="true">⌂</div><div><h3>{copy.emptyAssets}</h3><p>{copy.uploadHint}</p></div></div>}
      </div>}
      {currentSection === "browser" && <>
        <div className="section-heading"><div><p className="eyebrow">BROWSER</p><h2>{copy.browserTitle} <InlineHelp label={copy.browserTitle}>{copy.browserCopy}</InlineHelp></h2></div></div>
        {(iibFrame.status === "idle" || iibFrame.status === "loading") && <div className="library-empty panel-card" role="status"><div className="empty-icon" aria-hidden="true">⌁</div><div><h3>{copy.browserLoading}</h3></div></div>}
        {iibFrame.status === "error" && <div className="library-empty panel-card" role="alert"><div className="empty-icon" aria-hidden="true">!</div><div><h3>{copy.browserUnavailable}</h3></div><button type="button" className="secondary-button tiny" onClick={() => setIibRetryEpoch((value) => value + 1)}>{copy.browserRetry}</button></div>}
        {iibFrame.status === "ready" && iibFrame.path && <iframe className="library-iib-frame" src={iibFrame.path} title={copy.browserTitle} />}
      </>}
      {currentSection === "materials" && variationProgramApiClient && <section onDragOver={event => { if (event.dataTransfer.types.includes("Files")) event.preventDefault(); }} onDrop={event => { event.preventDefault(); setDropFiles(Array.from(event.dataTransfer.files).filter(file => file.type.startsWith("image/"))); }}>
        <div className="section-heading"><h2>素材</h2><div>{sharedCharacterClient && <button type="button" className="secondary-button small" onClick={() => setSharedCharactersOpen(true)}>共有キャラクター</button>}<button type="button" className="primary-button small" onClick={() => setMaterialEditor({ category: materialCategory })}>素材を作る</button>{characterCatalogApiClient && <button type="button" className="secondary-button small" onClick={() => setCatalogOpen(true)} disabled={!projectId}>作品から取り込む</button>}</div></div>
        <div className="library-sections" role="tablist" aria-label="素材カテゴリ">{([["character", "キャラ"], ["outfit", "衣装"], ["style", "画風"], ["prop", "小道具"], ["background", "背景"], [null, "テキスト"]] as const).map(([value, label]) => <button type="button" role="tab" aria-selected={materialCategory === value} className={`library-section-tab ${materialCategory === value ? "active" : ""}`} key={label} onClick={() => setMaterialCategory(value)}>{label}</button>)}</div>
        <label className="library-search">素材を検索<input className="studio-input" type="search" value={materialQuery} onChange={event => setMaterialQuery(event.target.value)} /></label>
        {materialError && <p className="form-error" role="alert">{materialError}</p>}
        {filteredMaterials.length === 0 && <div className="library-empty panel-card"><div className="empty-icon" aria-hidden="true">✦</div><div><h3>{materialQuery ? "検索条件に一致する素材はありません。" : "この分類の素材はまだありません。画像を D&D するか「素材を作る」から登録できます。"}</h3></div></div>}
        <div className="library-collection-grid">{filteredMaterials.map(item => {
          const revision = item.latestRevision;
          const imageRef = revision?.referenceAssets?.find(ref => ref.role === "primary") ?? revision?.referenceAssets?.[0];
          const asset = assets.find(candidate => candidate.assetId === imageRef?.assetId);
          const thumbnail = imageRef && materialThumbnailUrl(imageRef.assetId);
          return <article className="library-collection-card material-card panel-card" key={item.componentId}>
            <MaterialThumbnail route={asset?.thumbnailUrl ?? thumbnail} fallbackRoute={imageRef ? materialContentUrl(imageRef.assetId) : undefined} loadAssetMedia={loadAssetMedia} />
            <div className="library-collection-copy"><h3>{revision?.label}</h3>{item.handle && <p className="eyebrow">@{item.handle}</p>}<span className="studio-badge info">{item.materialCategory ? materialLabels[item.materialCategory] : "テキスト"}</span><p className="material-card-tags">{revision?.templateSource?.split(",").slice(0, 4).join(", ")}</p><small>{new Date(item.updatedAt).toLocaleString()}</small></div>
            <div className="library-collection-actions material-card-actions">
            <button type="button" className="secondary-button tiny" onClick={() => setMaterialEditor({ component: item })}>編集</button>
            <button type="button" className="secondary-button tiny" onClick={() => setMaterialEditor({ component: item, duplicate: true })}>複製</button>
            <button type="button" className="secondary-button tiny" onClick={() => void (item.status === "archived" ? variationProgramApiClient.restoreComponent(item.componentId, item.latestRevisionId) : variationProgramApiClient.archiveComponent(item.componentId, item.latestRevisionId)).then(reloadMaterials).catch(error => setMaterialError(error instanceof Error ? error.message : "更新できませんでした。"))}>{item.status === "archived" ? "Restore" : "Archive"}</button>
            <button type="button" className="secondary-button tiny" disabled={item.status !== "active"} onClick={() => void onSelectPromptComponent?.(item)}>Create で使う</button>
            </div>
          </article>;
        })}</div>
        <details className="library-manager panel-card"><summary className="eyebrow">Prompt Library の作成・Import / Export</summary><PromptLibraryPanel references={references} sharedCharacterClient={sharedCharacterClient} apiClient={variationProgramApiClient} components={promptComponents.filter(item => item.status === "active")} onComponentsChange={items => setPromptComponents(current => [...current.filter(item => item.status === "archived"), ...items])} onSelect={onSelectPromptComponent} /></details>
      </section>}
      {currentSection === "presets" && (
        <>
          <CollectionSection
            title="Generation Presets"
            copy={`${copy.presetsCopy} Save current Create settings as a preset, then use it to return to Create.`}
            items={filteredPresets}
            actionLabel={copy.use}
            onAction={usePreset}
            empty={copy.emptyCollection}
            headerActions={<>{presetHeaderActions}{onOpenHelp && <button type="button" className="text-button tiny" onClick={() => onOpenHelp("generation-presets")}>Presets vs Prompt Library · Help</button>}</>}
            renderExtraActions={presetExtraActions}
          />
          {presetImportDialog}
          {variationProgramApiClient ? <WildcardManager apiClient={variationProgramApiClient} components={promptComponents} onComponentsChange={setPromptComponents} /> : null}
          {tagDictionary ? <TagDictionaryManager apiClient={tagDictionary} /> : null}
          <PromptSearchPanel
            entries={promptSearchEntries}
            onUsePrompt={onImageToolUsePrompt}
            onSaveAsSnippet={variationProgramApiClient ? async (entry) => {
              const created = await variationProgramApiClient.createComponent({ componentKind: "fragment", namespacePath: `prompt-search/saved-${Date.now().toString(36)}`, label: entry.prompt.slice(0, 60), templateSource: escapeTemplateLiteral(entry.prompt), defaultCategory: "positive", metadata: { kind: "generic", mode: "literal" }, idempotencyKey: `prompt-search-save-${Date.now()}-${Math.random().toString(36).slice(2, 8)}` });
              setPromptComponents((current) => [created, ...current]);
            } : undefined}
            onCreateVariation={onImageToolCreateVariation ? (entry) => { if (entry.ref) onImageToolCreateVariation(entry.ref as GalleryMediaItem, entry.prompt); } : undefined}
            onAddToBatch={onQueuePromptBatch}
          />
        </>
      )}
      {currentSection === "templates" && <CollectionSection title={copy.templatesTitle} copy={copy.templatesCopy} items={filteredTemplates} actionLabel={copy.use} onAction={onSelectTemplate} empty={copy.emptyCollection} />}
      {currentSection === "memory" && creativeMemory}
    </div>
    {selectedAsset && <Dialog title={selectedAsset.label} onClose={() => setSelectedAsset(undefined)}><GalleryMediaCard item={libraryAssetToMediaItem(selectedAsset)} loadAssetMedia={loadAssetMedia} />{onRenameAsset && <button type="button" onClick={() => { beginAssetRename(selectedAsset); setSelectedAsset(undefined); }}>Rename</button>}{variationProgramApiClient && selectedAsset.mediaType === "picture" && <div><button type="button" onClick={() => { setMaterialEditor({ category: "character", asset: selectedAsset }); setSelectedAsset(undefined); }}>この画像からキャラ素材を作る</button><button type="button" onClick={() => { setMaterialEditor({ category: "style", asset: selectedAsset }); setSelectedAsset(undefined); }}>この画像から画風素材を作る</button></div>}</Dialog>}
    {sharedCharactersOpen && sharedCharacterClient && <SharedCharacters client={sharedCharacterClient} components={promptComponents} identityPacks={identityPacks} onClose={() => setSharedCharactersOpen(false)} onReferencesChanged={() => setReferenceEpoch(value => value + 1)} />}
    {materialEditor && variationProgramApiClient && <MaterialEditor sharedCharacterClient={sharedCharacterClient} assistantEditingApiClient={assistantEditingApiClient} component={materialEditor.component} duplicate={materialEditor.duplicate} canvasApiClient={canvasApiClient} category={materialEditor.category} initialAsset={materialEditor.asset} assets={assets} apiClient={variationProgramApiClient} uploadAsset={onUploadAsset ? async file => { const asset = await onUploadAsset(file); if (!asset) throw new Error("アップロードした Asset を取得できませんでした。"); return asset; } : undefined} mossCaptionApiClient={mossCaptionApiClient} onClose={() => setMaterialEditor(undefined)} onSaved={() => { setMaterialEditor(undefined); void reloadMaterials(); }} />}
    {catalogOpen && characterCatalogApiClient && <CharacterCatalogPicker apiClient={characterCatalogApiClient} projectId={projectId ?? ""} slotIndex={0} onClose={() => setCatalogOpen(false)} onSelect={component => { void variationProgramApiClient?.patchComponent(component.componentId, { materialCategory: "character", handle: component.handle ?? null, aliases: component.aliases ?? [] }).then(reloadMaterials).catch(error => setMaterialError(error instanceof Error ? error.message : "取込みに失敗しました。")); }} />}
    {dropFiles.length > 0 && <ImageDropPurposeModal open files={dropFiles} onClose={() => setDropFiles([])} onApply={decision => { const file = dropFiles[0]; setDropFiles([]); if (decision.purpose !== "material" || !file || !onUploadAsset) return; void Promise.resolve(onUploadAsset(file)).then(asset => { if (asset) setMaterialEditor({ category: decision.materialCategory, asset }); else setMaterialError("アップロードした Asset を取得できませんでした。"); }).catch(error => setMaterialError(error instanceof Error ? error.message : "アップロードに失敗しました。")); }} />}
    {transformSources && imageTransformApiClient && transformJobClient && <ImageTransformDialog key={transformSources.map((source) => source.assetId).join(":")} sources={transformSources} apiClient={imageTransformApiClient} jobClient={transformJobClient} onCompleted={async () => { await onImageTransformCompleted?.(); clearTransformSelection(); }} onClose={() => setTransformSources(undefined)} />}
    {imageToolItem && imageToolsApiClient && <ImageToolsWorkspace item={imageToolItem} apiClient={imageToolsApiClient} imageGenerationApiClient={imageGenerationApiClient} assets={assets} loadAssetMedia={loadAssetMedia} onRunCreated={onImageToolRunCreated} onUsePrompt={onImageToolUsePrompt} onLoadSettings={onImageToolLoadSettings} onUseAsReference={onImageToolUseAsReference} onCreateVariation={onImageToolCreateVariation} onClose={() => setImageToolItem(undefined)} />}
    {mossCaptionPanelSources && mossCaptionApiClient && <MossCaptionPanel sources={mossCaptionPanelSources} apiClient={mossCaptionApiClient} onUsePrompt={onImageToolUsePrompt} onClose={() => setMossCaptionPanelSources(undefined)} />}
    {datasetHandoffOpen && imageToolsApiClient && datasetHandoffSources.length > 0 && <SendToDatasetPanel sources={datasetHandoffSources} apiClient={imageToolsApiClient} onClose={() => setDatasetHandoffOpen(false)} />}
    {batchToolsOpen && imageToolsApiClient && selectedBatchSources.length > 1 && <BatchImageToolsPanel sources={selectedBatchSources} apiClient={imageToolsApiClient} onRunCreated={onImageToolRunCreated} onClose={() => setBatchToolsOpen(false)} />}
  </section>;
}

function CollectionSection({ title, copy, items, actionLabel, onAction, empty, headerActions, renderExtraActions }: { title: string; copy: string; items: LibraryCollectionItem[]; actionLabel: string; onAction?: (item: LibraryCollectionItem) => void; empty: string; headerActions?: ReactNode; renderExtraActions?: (item: LibraryCollectionItem) => ReactNode }) {
  return <><div className="section-heading"><div><p className="eyebrow">LIBRARY</p><h2>{title} <InlineHelp label={title}>{copy}</InlineHelp></h2></div><div className="section-heading-actions">{headerActions}<span className="section-meta">{items.length} item{items.length === 1 ? "" : "s"}</span></div></div>{items.length ? <div className="library-collection-grid">{items.map((item) => <CollectionCard key={item.id} item={item} actionLabel={actionLabel} onAction={onAction} renderExtraActions={renderExtraActions} />)}</div> : <div className="library-empty panel-card"><div className="empty-icon" aria-hidden="true">✦</div><div><h3>{empty}</h3></div></div>}</>;
}

interface PromptLibraryPanelProps {
  references: Record<string, AdoptedCharacter[]>;
  sharedCharacterClient?: SharedCharacterClient;
  apiClient: VariationProgramApiClient;
  components: PromptComponent[];
  onComponentsChange: (components: PromptComponent[]) => void;
  onSelect?: (component: PromptComponent) => void | Promise<void>;
}

/** Simple Prompt Library editor backed by Prompt Component V2. */
function PromptLibraryPanel({ references, sharedCharacterClient, apiClient, components, onComponentsChange, onSelect }: PromptLibraryPanelProps) {
  const [role, setRole] = useState<PromptLibraryRole>("snippet");
  const [label, setLabel] = useState("");
  const [namespacePath, setNamespacePath] = useState("prompt-library");
  const [positive, setPositive] = useState("");
  const [negative, setNegative] = useState("");
  const [mode, setMode] = useState<"literal" | "one-of-lines">("literal");
  const [query, setQuery] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();
  const [importPreview, setImportPreview] = useState<ReturnType<typeof parsePromptLibraryImport>>();
  const importRef = useRef<HTMLInputElement>(null);
  const [promptImportConflicts, setPromptImportConflicts] = useState<string[]>([]);

  const importConflictUi = promptImportConflicts.length > 0 ? <div className="prompt-library-import-conflicts" role="alert">
    <p>Existing Prompt Library names need an explicit conflict choice before import.</p>
    <button type="button" onClick={() => {
      setImportPreview((current) => current ? {
        ...current,
        items: current.items.map((item, index) => promptImportConflicts.includes(`${item.label}::${item.namespacePath}`) ? { ...item, label: `${item.label} (imported)`, namespacePath: `${item.namespacePath}-imported-${index + 1}` } : item),
      } : current);
      setPromptImportConflicts([]);
    }}>Rename</button>
    <button type="button" onClick={() => {
      setImportPreview((current) => current ? {
        ...current,
        items: current.items.filter((item) => !promptImportConflicts.includes(`${item.label}::${item.namespacePath}`)),
      } : current);
      setPromptImportConflicts([]);
    }}>Skip</button>
  </div> : null;

  const filtered = useMemo(() => {
    const normalized = query.trim().toLocaleLowerCase();
    const activeComponents = components.filter((item) => item.status === "active" && Boolean(item.latestRevision));
    return normalized ? activeComponents.filter((item) => `${item.latestRevision?.label ?? ""} ${item.namespacePath} ${item.roleId ?? ""}`.toLocaleLowerCase().includes(normalized)) : activeComponents;
  }, [components, query]);

  const create = async () => {
    if (!label.trim() || !positive.trim()) { setError("Name and positive prompt are required."); return; }
    setBusy(true); setError(undefined); setNotice(undefined);
    try {
      const templateSource = canonicalPromptTemplate(positive, mode);
      const validation = await apiClient.validateTemplate(templateSource, { componentKind: role === "snippet" ? "fragment" : "selectable", roleId: role === "snippet" ? undefined : role, defaultCategory: "positive" });
      if (!validation.valid) { setError(validation.errors[0]?.message ?? "Prompt template is invalid."); return; }
      const input: PromptComponentCreateInput = {
        componentKind: role === "snippet" ? "fragment" : "selectable",
        ...(role === "snippet" ? {} : { roleId: role }),
        namespacePath: namespacePath.trim() || "prompt-library",
        label: label.trim(),
        templateSource,
        defaultCategory: "positive",
        ...(negative.trim() ? { negativeTemplateSource: negative } : {}),
        metadata: { kind: "generic", mode },
      };
      const created = await apiClient.createComponent(input);
      onComponentsChange([...components, created]);
      setLabel(""); setPositive(""); setNegative(""); setNotice("Prompt Library item saved.");
    } catch (reason: unknown) { setError(reason instanceof Error ? reason.message : "Unable to save Prompt Library item."); }
    finally { setBusy(false); }
  };

  const archive = async (component: PromptComponent) => {
    setBusy(true); setError(undefined); setNotice(undefined);
    try { const updated = await apiClient.archiveComponent(component.componentId, component.latestRevisionId); onComponentsChange(components.map((item) => item.componentId === updated.componentId ? updated : item)); setNotice("Prompt Library item archived."); }
    catch (reason: unknown) { setError(reason instanceof Error ? reason.message : "Unable to archive Prompt Library item."); }
    finally { setBusy(false); }
  };

  const exportItems = () => { if (!components.length) { setNotice("There are no Prompt Library items to export."); return; } downloadJson("prompt-library.json", serializePromptLibrary(components)); setNotice("Prompt Library exported."); };
  const validatePromptImportPreview = async (preview: ReturnType<typeof parsePromptLibraryImport>) => {
    const errors = [...preview.errors];
    const seen = new Set<string>();
    for (const item of preview.items) {
      const namespaceKey = item.namespacePath.toLocaleLowerCase();
      if (seen.has(namespaceKey)) errors.push(`${item.label}: duplicate folder or namespace in this import.`);
      seen.add(namespaceKey);
      try {
        const validation = await apiClient.validateTemplate(item.templateSource, { componentKind: item.componentKind, roleId: item.roleId, defaultCategory: "positive" });
        if (!validation.valid) errors.push(`${item.label}: ${validation.errors[0]?.message ?? "Prompt template is invalid."}`);
        if (item.negativeTemplateSource) {
          const negativeValidation = await apiClient.validateTemplate(item.negativeTemplateSource, { componentKind: item.componentKind, roleId: item.roleId, defaultCategory: "negative" });
          if (!negativeValidation.valid) errors.push(`${item.label}: negative prompt template is invalid.`);
        }
      } catch {
        errors.push(`${item.label}: Prompt template validation is unavailable; import was not committed.`);
      }
    }
    return { ...preview, valid: errors.length === 0, errors };
  };
  const readImport = async (file: File | undefined) => {
    if (!file) return;
    setError(undefined); setNotice(undefined);
    try {
      const parsedPreview = parsePromptLibraryImport(await readFileText(file));
      const preview = await validatePromptImportPreview(parsedPreview);
      const existing = new Set(components.filter((item) => item.status === "active").map((item) => item.namespacePath.toLocaleLowerCase()));
      const conflicts = preview.items.filter((item) => existing.has(item.namespacePath.toLocaleLowerCase())).map((item) => `${item.label}::${item.namespacePath}`);
      setPromptImportConflicts(conflicts);
      setImportPreview({ ...preview, warnings: [...preview.warnings, ...conflicts.map((key) => `${key.replace("::", " / ")}: choose Rename or Skip before importing.`)] });
    }
    catch { setPromptImportConflicts([]); setImportPreview({ valid: false, items: [], errors: ["Unable to read the import file."], warnings: [] }); }
    finally { if (importRef.current) importRef.current.value = ""; }
  };
  const commitImport = async () => {
    if (!importPreview?.valid || !importPreview.items.length || promptImportConflicts.length) return;
    setBusy(true); setError(undefined);
    const created: PromptComponent[] = [];
    try {
      for (const item of importPreview.items) {
        for (const source of [item.templateSource, ...(item.positiveSegments ?? []).map(segment => segment.templateSource)].filter(Boolean)) {
          const validation = await apiClient.validateTemplate(source, { componentKind: item.componentKind, roleId: item.roleId });
          if (!validation.valid) throw new Error(`${item.label}: ${validation.errors[0]?.message ?? "Prompt template is invalid."}`);
        }
        const metadataKind = item.componentKind === "fragment" ? "generic" : item.roleId === "character" || item.roleId === "outfit" || item.roleId === "pose" ? item.roleId : "generic";
        const importedMetadata: Record<string, unknown> = { ...(item.metadata ?? {}), kind: metadataKind };
        // Role-specific metadata is rejected by the typed domain models when
        // a legacy export labels a non-role component (for example an
        // expression) with stale fields.  Keep the import deterministic by
        // retaining only the generic shape for those roles.
        if (metadataKind === "generic") {
          for (const key of ["allow_duplicate_in_scene", "party_size", "frames", "slot_overrides", "slot_requirements", "visibility", "wearable_state_requirements", "wearables"] as const) delete importedMetadata[key];
        }
        created.push(await apiClient.createComponent({ componentKind: item.componentKind, ...(item.roleId ? { roleId: item.roleId } : {}), namespacePath: item.namespacePath, label: item.label, templateSource: item.templateSource, ...(item.positiveSegments?.length ? { positiveSegments: item.positiveSegments } : {}), defaultCategory: "positive", ...(item.negativeTemplateSource ? { negativeTemplateSource: item.negativeTemplateSource } : {}), metadata: importedMetadata }));
      }
      onComponentsChange([...components, ...created]); setImportPreview(undefined); setPromptImportConflicts([]); setNotice(`${created.length} Prompt Library item${created.length === 1 ? "" : "s"} imported.`);
    } catch (reason: unknown) {
      // A namespace race or transient failure can still occur after preview.
      // Archive any rows created by this batch so a later retry cannot see a
      // partially imported active collection.  Existing revisions are never
      // overwritten.
      for (const item of created.reverse()) {
        try { await apiClient.archiveComponent(item.componentId, item.latestRevisionId); } catch { /* best-effort rollback; keep the error visible */ }
      }
      setError(reason instanceof Error ? reason.message : "Prompt Library import failed; existing items were not overwritten.");
    }
    finally { setBusy(false); }
  };

  return <section className="prompt-library-panel" aria-label="Prompt Library"><div className="section-heading"><div><p className="eyebrow">PROMPT LIBRARY</p><h2>Prompt Library <InlineHelp label="Prompt Library">Reusable Character, Pose, Situation, and Snippet prompt parts. Templates stay server-validated.</InlineHelp></h2></div><span className="section-meta">{filtered.length} item{filtered.length === 1 ? "" : "s"}</span></div><div className="library-toolbar"><label className="library-search"><span>Search Prompt Library</span><input className="studio-input" type="search" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search name or folder" aria-label="Search Prompt Library" /></label><div className="prompt-library-actions"><button type="button" onClick={exportItems} disabled={busy || !components.length}>Export</button><button type="button" onClick={() => importRef.current?.click()} disabled={busy}>Import</button><input ref={importRef} type="file" accept="application/json,.json" className="sr-only" onChange={(event) => void readImport(event.target.files?.[0])} /></div></div>{error && <p className="form-error" role="alert">{error}</p>}{notice && <p className="form-hint" role="status">{notice}</p>}{importPreview && <section className="prompt-library-import-preview panel-card" aria-label="Prompt Library import preview"><h3>Import preview</h3>{importPreview.errors.map((item) => <p className="form-error" role="alert" key={item}>{item}</p>)}{importPreview.warnings.map((item) => <p className="form-hint" key={item}>{item}</p>)}{importConflictUi}{importPreview.items.length > 0 && <ul>{importPreview.items.map((item) => <li key={`${item.label}-${item.namespacePath}`}>{item.label} · {item.componentKind === "fragment" ? "Snippet" : item.roleId ?? "Prompt part"}</li>)}</ul>}<button type="button" onClick={() => { setImportPreview(undefined); setPromptImportConflicts([]); }}>Cancel</button><button type="button" onClick={() => void commitImport()} disabled={!importPreview.valid || !importPreview.items.length || Boolean(promptImportConflicts.length) || busy}>Import items</button></section>}<div className="prompt-library-grid">{filtered.map((component) => <article className="library-collection-card panel-card" key={component.componentId}><div className="library-collection-mark" aria-hidden="true">✦</div><div className="library-collection-copy"><h3>{component.latestRevision?.label ?? "Prompt component"}</h3><p>{component.componentKind === "fragment" ? "Snippet" : component.roleId ? component.roleId[0].toUpperCase() + component.roleId.slice(1) : "Prompt part"} · {component.namespacePath}</p>{component.latestRevision?.metadata?.mode === "one-of-lines" && <small>One of lines</small>}{sharedCharacterClient && isCharacterComponent(component) && <SharedCharacterReference client={sharedCharacterClient} componentId={component.componentId} references={references[component.componentId] ?? []} collapsible />}<details className="prompt-library-advanced"><summary>Advanced details</summary><dl><div><dt>Revision</dt><dd>{component.latestRevision?.revision ?? "-"}</dd></div><div><dt>Compatibility</dt><dd>{component.latestRevision?.compatibility.provides.length ?? 0} labels</dd></div><div><dt>Duplicate</dt><dd>{component.latestRevision?.metadata?.allowDuplicate ? "Allowed" : "Single"}</dd></div></dl></details></div><button type="button" className="secondary-button tiny" onClick={() => void onSelect?.(component)} disabled={busy}>Use</button><button type="button" className="text-button tiny" onClick={() => void archive(component)} disabled={busy}>Archive</button></article>)}</div><form className="prompt-library-editor" onSubmit={(event) => { event.preventDefault(); void create(); }}><h3>Add Prompt Library item</h3><label>Type<select className="studio-select" value={role} onChange={(event) => setRole(event.target.value as PromptLibraryRole)}>{PROMPT_LIBRARY_ROLES.map((item) => <option key={item} value={item}>{item === "snippet" ? "Snippet" : item[0].toUpperCase() + item.slice(1)}</option>)}</select></label><label>Name<input value={label} onChange={(event) => setLabel(event.target.value)} placeholder="e.g. Warm smile" /></label><label>Folder / Namespace<input value={namespacePath} onChange={(event) => setNamespacePath(event.target.value)} placeholder="prompt-library/portraits" /></label><label>Positive prompt<textarea className="studio-textarea" value={positive} onChange={(event) => setPositive(event.target.value)} rows={3} placeholder={mode === "one-of-lines" ? "One option per line" : "Describe the reusable prompt part"} /></label><label>Negative prompt (optional)<textarea className="studio-textarea" value={negative} onChange={(event) => setNegative(event.target.value)} rows={2} /></label><label>Mode<select className="studio-select" value={mode} onChange={(event) => setMode(event.target.value as "literal" | "one-of-lines")}><option value="literal">Literal</option><option value="one-of-lines">One of lines</option></select></label><button type="submit" disabled={busy || !label.trim() || !positive.trim()}>Save Prompt Library item</button></form></section>;
}

export default LibraryWorkspace;
