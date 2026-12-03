import { compatibleH3Variants, h3MethodLabel, h3ProfileMatches, h3ProfileSelection, legacyH3UpscaleActive, pikaModelMatches, uniqueH3Variant } from "./h3ProfileSelection";
import type { H3MethodSelection } from "./h3ProfileSelection";
import { MaterialMentionTextarea, retainMaterialBindings, type MaterialBinding } from "./MaterialMentionTextarea";
import { readSavedMaterialBindings } from "./materialBindings";
import { VideoComponentPicker } from "./VideoComponentPicker";
import type { VariationProgramApiClient } from "./api/variationProgramTypes";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { ClipboardEvent, DragEvent, Ref } from "react";
import type { LibraryAsset } from "./api/coreTypes";
import type { CreationArtifactSaveTransitionReceipt } from "./api/creationArtifactsClient";
import { StudioApiError } from "./api/client";
import { videoSettingsFromSaved, wireRecommendationSwitches } from "./api/videoClient";
import { DEFAULT_VIDEO_POSTPROCESS, validateVideoPostProcessSettings } from "./api/videoPostprocess";
import type { ProtectedMediaLoader } from "./Gallery";
import { useLocale } from "./i18n";
import { NumberInput, SelectMenu } from "./StudioPrimitives";
import type { AssistantArtifact } from "./api/assistantEditingClient";
import type { GenerationReferencePin } from "./api/assistantEditingTypes";
import type { PrimaryGenerateState } from "./CurrentCreation";
import { handleTablistKeydown } from "./studioKeyboardShortcuts";
import type {
  VideoApiClient,
  VideoAssetBinding,
  VideoAssetUploadResult,
  VideoCapabilities,
  VideoJob,
  VideoPlan,
  VideoPlanInput,
  VideoReusePlanInput,
  VideoPreview,
  VideoProfile,
  VideoSavedRefmod,
  VideoSettings,
  VideoApplication,
  VideoBindingRole,
  VideoLocalLoraSelection,
  VideoRecommendationPresetRef,
  VideoRecommendationSwitches,
} from "./api/videoTypes";
import { InlineHelp } from "./components/ui";
import { VideoPostProcessControls } from "./VideoPostProcessControls";
import { H3LoraPresets } from "./H3LoraPresets";
import type { H3LoraRecommendationImport, H3LoraSelection } from "./api/h3LoraPresetClient";

type VideoMode = "natural" | "manual";
type Slot = { role: VideoBindingRole; label: string; media: "picture" | "video" | "audio"; required?: boolean; enabled?: boolean; verification?: string; capability?: string };
type H3LoraDraft = { client: VideoApiClient; profileId: string; adapterId: string; strength: string };
type LocalLoraDraft = { client: VideoApiClient; profileId: string; adapterId: string; strength: string; stage: "high" | "low" | "model" };

/** Describes why the workspace emitted a job update to its host shell. */
export type VideoJobChangeOrigin = "restore" | "poll" | "user-start" | "retry";

export interface VideoJobChangeMeta {
  origin: VideoJobChangeOrigin;
}

const slots: Slot[] = [
  { role: "first_frame", label: "First frame", media: "picture" },
  { role: "last_frame", label: "Last frame", media: "picture" },
  { role: "reference_picture", label: "Reference picture", media: "picture" },
  { role: "reference_video", label: "Reference video", media: "video" },
  { role: "reference_audio", label: "Reference audio", media: "audio" },
];

const mediaKindFromMime = (mime: string): "picture" | "video" | "audio" => mime.toLowerCase().startsWith("video/") ? "video" : mime.toLowerCase().startsWith("audio/") ? "audio" : "picture";
const roleLabel = (role: VideoBindingRole) => role.replaceAll("_", " ").replace(/\b\w/g, (char) => char.toUpperCase());
const canonicalAssetRoute = (assetId: string) => /^ast_[A-Za-z0-9_-]+$/.test(assetId) ? `/api/v1/assets/${assetId}/content` : "";

async function fileChecksum(file: File): Promise<string | undefined> {
  try {
    if (typeof crypto === "undefined" || !crypto.subtle) return undefined;
    const digest = await crypto.subtle.digest("SHA-256", await file.arrayBuffer());
    return Array.from(new Uint8Array(digest), (value) => value.toString(16).padStart(2, "0")).join("");
  } catch {
    return undefined;
  }
}

const readableMime = (asset: LibraryAsset) => `${asset.mimeType}${asset.durationMs ? ` · ${Math.round(asset.durationMs / 100) / 10}s` : ""}`;
const hasAssetChecksum = (asset: LibraryAsset) => /^[a-f0-9]{64}$/i.test(asset.checksum);
const hasSha256 = (value: string | undefined): value is string => Boolean(value && /^[a-f0-9]{64}$/i.test(value));

function decodeSavedH3Loras(saved: Record<string, unknown>): Array<{ adapterId: string; strength: number }> {
  const hasLegacy = Object.prototype.hasOwnProperty.call(saved, "h3_lora");
  const hasMany = Object.prototype.hasOwnProperty.call(saved, "h3_loras");
  const legacy = saved.h3_lora;
  const many = saved.h3_loras;
  const decodeOne = (raw: unknown): { adapterId: string; strength: number } => {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) throw new Error("Saved H3 LoRA selection is invalid.");
    const value = raw as Record<string, unknown>;
    const adapterId = typeof value.adapter_id === "string" ? value.adapter_id : typeof value.adapterId === "string" ? value.adapterId : "";
    const strength = value.strength === undefined ? 1 : value.strength;
    if (!/^wad_[A-Za-z0-9_-]{8,160}$/.test(adapterId) || typeof strength !== "number" || !Number.isFinite(strength) || strength < 0 || strength > 2) throw new Error("Saved H3 LoRA selection is invalid.");
    return { adapterId, strength };
  };
  const decodedMany: Array<{ adapterId: string; strength: number }> = [];
  if (hasMany && many !== null) {
    if (!Array.isArray(many) || many.length > 8) throw new Error("Saved H3 LoRA list is invalid.");
    const ids = new Set<string>();
    many.forEach((item) => {
      const decoded = decodeOne(item);
      if (ids.has(decoded.adapterId)) throw new Error("Saved H3 LoRA list contains duplicates.");
      ids.add(decoded.adapterId);
      decodedMany.push(decoded);
    });
  }
  if (hasLegacy && legacy !== null) {
    const decodedLegacy = decodeOne(legacy);
    if (decodedMany.length) throw new Error("Saved H3 LoRA fields conflict.");
    return [decodedLegacy];
  }
  return decodedMany;
}

function decodeSavedLocalLoras(saved: Record<string, unknown>): VideoLocalLoraSelection[] {
  const raw = saved.local_loras;
  if (raw === undefined || raw === null) return [];
  if (!Array.isArray(raw) || raw.length > 3) throw new Error("Saved local Wan LoRA list is invalid.");
  const ids = new Set<string>();
  const stages = new Set<string>();
  return raw.map((item) => {
    if (!item || typeof item !== "object" || Array.isArray(item)) throw new Error("Saved local Wan LoRA selection is invalid.");
    const value = item as Record<string, unknown>;
    const adapterId = typeof value.adapter_id === "string" ? value.adapter_id : typeof value.adapterId === "string" ? value.adapterId : "";
    const stage = value.stage;
    const strength = value.strength === undefined ? 1 : value.strength;
    if (!/^wad_[A-Za-z0-9_-]{8,160}$/.test(adapterId) || (stage !== "high" && stage !== "low" && stage !== "model") || typeof strength !== "number" || !Number.isFinite(strength) || strength < 0 || strength > 2) throw new Error("Saved local Wan LoRA selection is invalid.");
    if (ids.has(adapterId) || stages.has(stage)) throw new Error("Saved local Wan LoRA list contains duplicates.");
    ids.add(adapterId); stages.add(stage);
    return { adapterId, strength, stage };
  });
}

function normalizeSavedRecommendationSwitches(raw: unknown): VideoRecommendationSwitches | undefined {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return undefined;
  const value = raw as Record<string, unknown>;
  const readSwitch = (entry: unknown): { settingsEnabled: boolean; promptEnabled: boolean } => {
    const item = entry && typeof entry === "object" && !Array.isArray(entry) ? entry as Record<string, unknown> : {};
    const readBool = (snake: string, camel: string) => typeof item[snake] === "boolean" ? item[snake] as boolean : item[camel] === true;
    return {
      settingsEnabled: readBool("settings_enabled", "settingsEnabled"),
      promptEnabled: readBool("prompt_enabled", "promptEnabled"),
    };
  };
  const model = readSwitch(value.model);
  const lorasRaw = value.loras;
  const loras = lorasRaw && typeof lorasRaw === "object" && !Array.isArray(lorasRaw)
    ? Object.fromEntries(Object.entries(lorasRaw as Record<string, unknown>).map(([adapterId, entry]) => [adapterId, readSwitch(entry)]))
    : {};
  return { model, loras };
}

const mimeMatches = (asset: LibraryAsset, media: "picture" | "video" | "audio") => asset.mimeType.toLowerCase().startsWith(`${media === "picture" ? "image" : media}/`);
const shortChecksum = (checksum: string) => checksum ? `${checksum.slice(0, 8)}…` : "unavailable";
const isReady = (verification: string, enabled: boolean, allowSimulation: boolean) => enabled && (verification === "verified" || (allowSimulation && verification === "fake"));
const isAssistantReady = (item: { verification: string; enabled: boolean; configured?: boolean; available?: boolean; status?: string }, allowSimulation: boolean) => {
  if (!item.enabled || item.available === false) return false;
  if (item.verification === "verified") return true;
  if (allowSimulation && item.verification === "fake") return true;
  return item.verification === "configured" && item.configured === true && item.available === true && item.status !== "blocked";
};
const jobTerminal = (status: VideoJob["status"]) => ["succeeded", "failed", "cancelled", "quarantined"].includes(status);
const jobLabel = (status: VideoJob["status"]) => ({ draft: "Draft", queued: "Queued", claimed: "Preparing", running: "Rendering", output_pending: "Finishing", succeeded: "Ready", failed: "Needs attention", cancel_requested: "Cancellation requested", cancelled: "Cancelled", quarantined: "Quarantined" }[status] ?? status);

/**
 * Native media elements cannot attach the bearer credential held by the
 * authenticated API transport.  Keep the protected-media boundary narrow:
 * only same-origin, canonical Asset routes are fetched through the loader.
 * Simulation adapters and other direct URLs remain native URLs so their
 * existing behaviour is not changed.
 */
const PROTECTED_ASSET_ROUTE = /^\/api\/v1\/assets\/ast_[A-Za-z0-9_-]+\/(?:content|thumbnail|poster)$/;

function protectedAssetRoute(value: string | undefined): string | undefined {
  if (!value) return undefined;
  try {
    const origin = typeof window !== "undefined" && window.location.origin !== "null" ? window.location.origin : "http://studio.local";
    const parsed = new URL(value, origin);
    if (parsed.origin !== origin || parsed.search || parsed.hash || !PROTECTED_ASSET_ROUTE.test(parsed.pathname)) return undefined;
    return parsed.pathname;
  } catch {
    return undefined;
  }
}

interface VideoMediaState {
  contentUrl?: string;
  posterUrl?: string;
  loading: boolean;
  error: boolean;
}

/**
 * Resolve protected video content and poster bytes into short-lived object
 * URLs.  Both URLs share one lifecycle so a lineage change never leaves a
 * previous output playable, and every created URL is revoked on replacement
 * or unmount.  The loader is intentionally optional for simulation/direct
 * URLs and remains a no-op in that case.
 */
function useVideoMedia(assetRoute: string | undefined, posterRoute: string | undefined, loader: ProtectedMediaLoader | undefined) {
  const contentRoute = protectedAssetRoute(assetRoute);
  const protectedPosterRoute = protectedAssetRoute(posterRoute);
  const [state, setState] = useState<VideoMediaState>({ contentUrl: assetRoute, posterUrl: posterRoute, loading: Boolean(loader && (contentRoute || protectedPosterRoute)), error: false });
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let active = true;
    const objectUrls: string[] = [];
    const protectedContent = Boolean(loader && contentRoute);
    const protectedPoster = Boolean(loader && protectedPosterRoute);
    if (!protectedContent && !protectedPoster) {
      setState({ contentUrl: assetRoute, posterUrl: posterRoute, loading: false, error: false });
      return () => { active = false; };
    }

    // Clear the old blob URLs before resolving the new lineage.  This keeps
    // the previous output from flashing while a protected fetch is pending.
    setState({ contentUrl: protectedContent ? undefined : assetRoute, posterUrl: protectedPoster ? undefined : posterRoute, loading: true, error: false });
    const tasks: Array<Promise<{ kind: "content" | "poster"; blob: Blob }>> = [];
    if (protectedContent && contentRoute) tasks.push(loader!(contentRoute).then((blob) => ({ kind: "content", blob })));
    if (protectedPoster && protectedPosterRoute) tasks.push(loader!(protectedPosterRoute).then((blob) => ({ kind: "poster", blob })));
    void Promise.all(tasks).then((results) => {
      if (!active) return;
      let contentUrl = assetRoute;
      let resolvedPoster = posterRoute;
      results.forEach(({ kind, blob }) => {
        const objectUrl = URL.createObjectURL(blob);
        objectUrls.push(objectUrl);
        if (kind === "content") contentUrl = objectUrl;
        else resolvedPoster = objectUrl;
      });
      setState({ contentUrl, posterUrl: resolvedPoster, loading: false, error: false });
    }).catch(() => {
      if (active) setState({ contentUrl: undefined, posterUrl: undefined, loading: false, error: true });
    });
    return () => {
      active = false;
      objectUrls.forEach((url) => URL.revokeObjectURL(url));
    };
  }, [assetRoute, contentRoute, loader, posterRoute, protectedPosterRoute, attempt]);

  return {
    ...state,
    retry: () => setAttempt((value) => value + 1),
    markError: () => setState((current) => ({ ...current, error: true, loading: false, contentUrl: undefined, posterUrl: undefined })),
  };
}

function VideoMediaFallback({ error, onRetry }: { error: boolean; onRetry: () => void }) {
  return <div className="video-media-fallback" role={error ? "alert" : "status"}><strong>{error ? "Video media is temporarily unavailable." : "Loading protected video…"}</strong>{error && <><span>The scoped media receipt could not be resolved.</span><button type="button" className="secondary-button tiny" onClick={onRetry}>Retry media</button></>}</div>;
}

export function ProtectedVideo({ assetRoute, posterRoute, label, className, loadAssetMedia, videoRef, onFramePositionChange }: { assetRoute: string; posterRoute?: string; label: string; className?: string; loadAssetMedia?: ProtectedMediaLoader; videoRef?: Ref<HTMLVideoElement>; onFramePositionChange?: () => void }) {
  const media = useVideoMedia(assetRoute, posterRoute, loadAssetMedia);
  if (media.loading || media.error || !media.contentUrl) return <VideoMediaFallback error={media.error} onRetry={media.retry} />;
  return <video ref={videoRef} className={className} controls preload="metadata" poster={media.posterUrl} src={media.contentUrl} aria-label={label} onError={media.markError} onLoadedData={onFramePositionChange} onPause={onFramePositionChange} onSeeked={onFramePositionChange} />;
}

/** The final remains the default and the Gallery's primary output. */
export function VideoOutputSwitcher({ job, label, className, loadAssetMedia }: { job: VideoJob; label: string; className?: string; loadAssetMedia?: ProtectedMediaLoader }) {
  const { t } = useLocale();
  const [selected, setSelected] = useState<string>();
  const final = job.output; const candidate = job.previewOutput;
  const preview = job.status === "succeeded" && final?.runId && /^run_[A-Za-z0-9_-]+$/.test(final.runId) && candidate?.runId === final.runId
    && final.immutable === true && candidate.immutable === true && /^ast_[A-Za-z0-9_-]+$/.test(candidate.assetId ?? "")
    && /^outv_[A-Za-z0-9_-]+$/.test(candidate.outputVersionId ?? "")
    && candidate.assetId !== final.assetId && candidate.outputVersionId !== final.outputVersionId
    && candidate.assetRoute === `/api/v1/assets/${candidate.assetId}/content` ? candidate : undefined;
  const identity = `${job.id}:${final?.runId ?? ""}:${final?.outputVersionId ?? ""}`;
  const showPreview = Boolean(preview && selected === identity);
  const output = showPreview && preview ? preview : final;
  if (!output) return null;
  return <div>{preview && <div role="group" aria-label={t("video.outputChoice")}>
    <button type="button" className="secondary-button tiny" aria-pressed={!showPreview} onClick={() => setSelected(undefined)}>{t("video.final")}</button>
    <button type="button" className="secondary-button tiny" aria-pressed={showPreview} onClick={() => setSelected(identity)}>{t("video.preview")}</button>
  </div>}<ProtectedVideo key={`${identity}:${output.outputVersionId ?? ""}:${output.assetRoute}`} assetRoute={output.assetRoute} posterRoute={showPreview ? undefined : output.posterRoute} label={label} className={className} loadAssetMedia={loadAssetMedia} /></div>;
}

function profileModelIds(profile?: VideoProfile): string[] {
  return profile?.generationModelIds ?? (profile?.modelId ? [profile.modelId] : []);
}

function initialGenerationModel(profile?: VideoProfile): string {
  const ids = profileModelIds(profile);
  return profile?.modelId && ids.includes(profile.modelId) ? profile.modelId : ids[0] ?? "";
}

function initialSettings(profile?: VideoProfile): VideoSettings {
  const defaults = profile?.defaults ?? {};
  const numberDefault = (key: string, fallback: number) => typeof defaults[key] === "number" ? defaults[key] as number : fallback;
  const localCfg = profile?.localSamplingControls?.cfg;
  return {
    durationMs: profile?.verifiedCanvas ? Math.round(profile.verifiedCanvas.frameCount * 1000 / profile.verifiedCanvas.fps) : numberDefault("duration_ms", profile?.durationMs ?? (profile?.nativeH3 ? 5167 : 5000)),
    fps: profile?.verifiedCanvas?.fps ?? numberDefault("fps", profile?.fps ?? 24),
    width: profile?.verifiedCanvas?.width ?? numberDefault("width", profile?.nativeH3 ? 1344 : profile?.localVideoAdapterId ? 640 : 1280),
    height: profile?.verifiedCanvas?.height ?? numberDefault("height", profile?.nativeH3 ? 768 : profile?.localVideoAdapterId ? 384 : 720),
    codec: typeof defaults.codec === "string" ? defaults.codec : profile?.codec ?? "h264",
    audio: typeof defaults.audio === "boolean" ? defaults.audio : profile?.audio ?? false,
    audioCodec: "aac",
    sampleRateHz: profile?.nativeH3 ? null : 48000,
    channels: profile?.nativeH3 ? null : 2,
    posterEnabled: typeof defaults.poster_enabled === "boolean" ? defaults.poster_enabled : true,
    posterMode: "first_frame",
    posterTimestampMs: null,
    posterAssetId: null,
    seed: 42,
    variation: 0.2,
    strength: 0.65,
    denoise: profile?.nativeH3 ? 1 : numberDefault("denoise", 0.35),
    stageValues: {},
    ...(profile?.generationMethod === "h3_turbo" ? { turboSteps: 6 } : {}),
    ...(localCfg ? { cfg: localCfg.default } : {}),
  };
}

function preferredDefaultProfile(profiles: VideoProfile[]): VideoProfile | undefined {
  return profiles.find(item => !item.feihou)
    ?? profiles.find(item => item.feihouModel === "v0.6-int8-convrot-v2")
    ?? profiles[0];
}

function samplingSettingsForProfile(settings: VideoSettings, profile?: VideoProfile): VideoSettings {
  settings = { ...settings };
  if (profile?.generationMethod === "h3_turbo") settings.turboSteps ??= 6;
  else delete settings.turboSteps;
  const control = profile?.localVideoAdapterId ? profile.localSamplingControls?.cfg : undefined;
  if (!control) {
    if (settings.cfg === undefined) return settings;
    const next = { ...settings };
    delete next.cfg;
    return next;
  }
  const cfg = typeof settings.cfg === "number" && control.values.includes(settings.cfg) ? settings.cfg : control.default;
  return { ...settings, cfg };
}

function assetAsBinding(asset: LibraryAsset | undefined, role: VideoBindingRole, media: "picture" | "video" | "audio"): VideoAssetBinding | undefined {
  if (!asset || asset.state !== "ready" || asset.mediaType !== media || !mimeMatches(asset, media) || !hasAssetChecksum(asset)) return undefined;
  return { role, label: asset.label, mediaKind: media, mimeType: asset.mimeType, assetId: asset.assetId, sourceId: asset.assetId, sourceType: "asset", sourceChecksum: asset.checksum, contentUrl: asset.contentUrl };
}

/**
 * App pins a generated output as an immutable OutputVersion plus its backing
 * Asset.  The output pin uses the generic `source` role, while the asset pin
 * carries the semantic video role.  Resolve that pair here without asking the
 * Library projection to contain an OutputVersion record.
 */
function outputVersionPinForRole(references: GenerationReferencePin[], role: VideoBindingRole): GenerationReferencePin | undefined {
  const direct = references.find((reference) => reference.source_type === "output_version" && reference.reference_id.startsWith("outv_") && reference.role === role && hasSha256(reference.checksum));
  return direct ?? pairedOutputVersionPin(references, role);
}

function pairedOutputVersionPin(references: GenerationReferencePin[], role: VideoBindingRole): GenerationReferencePin | undefined {
  const asset = references.find((reference) => reference.source_type === "asset" && reference.reference_id.startsWith("ast_") && reference.role === role && hasSha256(reference.checksum));
  return asset ? references.find((reference) => reference.source_type === "output_version" && reference.reference_id.startsWith("outv_") && reference.role === "source" && reference.checksum === asset.checksum) : undefined;
}

export interface VideoWorkspaceProps {
  variationProgramApiClient?: VariationProgramApiClient;
  apiClient: VideoApiClient;
  /** Scoped ready Library assets. Their MIME/type comes from the API adapter. */
  assets?: LibraryAsset[];
  onOpenLibrary?: () => void;
  onOpenGallery?: () => void;
  onJobChange?: (job: VideoJob | undefined, meta: VideoJobChangeMeta) => void;
  /** Fetches same-origin Asset bytes through the authenticated transport. */
  loadAssetMedia?: ProtectedMediaLoader;
  /** Fake capabilities are opt-in and remain explicitly simulation-only. */
  allowSimulation?: boolean;
  /** Reports the durable video artifact to the app-level Assistant sheet. */
  onAssistantArtifactChange?: (artifactId: string | undefined, media?: "image" | "video" | "h3") => void;
  /** Hydrated Assistant artifact used to refresh the local plan after Apply or reload. */
  assistantArtifact?: AssistantArtifact;
  /** Imperative bridge for the artifact shell's single Generate action. */
  primaryGenerateRef?: { current?: () => void | Promise<void> };
  /** App-owned Current Creation prompt bridge. */
  currentPrompt?: string;
  onCurrentPromptChange?: (value: string) => void;
  /** Existing Project pins that must survive a settings/reference save. */
  creationArtifactReferences?: GenerationReferencePin[];
  /** Hide component taxonomy when rendered below the unified Create shell. */
  consolidatedPrimary?: boolean;
  /** Reports current semantic references/settings for artifact Save. */
  onCurrentCreationStateChange?: (state: { negative?: string; references?: GenerationReferencePin[]; settings?: Record<string, unknown> }) => void;
  /** Keep the app-owned Library projection fresh after inline upload/rename. */
  onAssetChange?: (asset: LibraryAsset) => void;
  /** Media-first Primary Create presentation; plan/queue owners stay here. */
  mediaFirst?: boolean;
  referencePickerRef?: { current?: (assetId?: string) => void };
  /** Reports the live capability/input gate for the shell Generate action. */
  onPrimaryGenerateStateChange?: (state: PrimaryGenerateState) => void;
  /** Project revision pin copied into the readiness projection. */
  creationArtifactSaving?: boolean;
  creationArtifactId?: string;
  creationArtifactSettings?: Record<string, unknown>;
  creationArtifactRestoreEpoch?: number;
  creationArtifactRevisionId?: string;
  creationArtifactRevisionChecksum?: string;
  videoSaveTransitionToken?: VideoSaveTransitionToken;
  recommendationPresetRefs?: VideoRecommendationPresetRef[];
}

export type VideoSaveTransitionReceipt = CreationArtifactSaveTransitionReceipt;

export interface VideoSaveTransitionToken extends VideoSaveTransitionReceipt {
  saveEpoch: number;
}

export function VideoWorkspace({ variationProgramApiClient, apiClient, assets = [], onOpenLibrary, onOpenGallery, onJobChange, loadAssetMedia, allowSimulation = false, onAssistantArtifactChange, assistantArtifact, primaryGenerateRef, currentPrompt, onCurrentPromptChange, creationArtifactReferences, consolidatedPrimary = false, onCurrentCreationStateChange, onAssetChange, mediaFirst = false, onPrimaryGenerateStateChange, creationArtifactSaving = false, creationArtifactId, creationArtifactSettings, creationArtifactRestoreEpoch = 0, creationArtifactRevisionId, creationArtifactRevisionChecksum, videoSaveTransitionToken, referencePickerRef, recommendationPresetRefs = [] }: VideoWorkspaceProps) {
  const { t } = useLocale();
  const [mode, setMode] = useState<VideoMode>("natural");
  const [mediaInspectorTab, setMediaInspectorTab] = useState<"model" | "inputs" | "settings" | "advanced">("model");
  const [requestBindings, setRequestBindings] = useState<MaterialBinding[]>([]);
  const [promptBindings, setPromptBindings] = useState<MaterialBinding[]>([]);
  const [request, setRequest] = useState("A short cinematic movement through a quiet room, preserving the natural light");
  const [prompt, setPrompt] = useState("");
  const [provider, setProvider] = useState("");
  const [model, setModel] = useState("");
  const modelRef = useRef(model);
  modelRef.current = model;
  const [externalEgressApproved, setExternalEgressApproved] = useState(false);
  const [capabilities, setCapabilities] = useState<VideoCapabilities>();
  const [profiles, setProfiles] = useState<VideoProfile[]>([]);
  const [savedRefmods, setSavedRefmods] = useState<VideoSavedRefmod[]>([]);
  const [shareConnectionId, setShareConnectionId] = useState("");
  const [shareConnections, setShareConnections] = useState<Array<{ connectionId: string; label: string }>>([]);
  const [shareConnectionsStatus, setShareConnectionsStatus] = useState<"loading" | "ready" | "failed">("loading");
  useEffect(() => { let active = true; setShareConnections([]); setShareConnectionId(""); setShareConnectionsStatus("loading"); if (!apiClient.listRefmodShareConnections) { setShareConnectionsStatus("failed"); return () => { active = false; }; } void apiClient.listRefmodShareConnections().then(items => { if (active) { setShareConnections(items); setShareConnectionsStatus("ready"); } }).catch(() => { if (active) setShareConnectionsStatus("failed"); }); return () => { active = false; }; }, [apiClient]);
  const [shareJson, setShareJson] = useState("");
  const [shareMessage, setShareMessage] = useState("");
  const [shareBusy, setShareBusy] = useState(false);
  const shareEpoch = useRef(0);
  const [savedRefmodsStatus, setSavedRefmodsStatus] = useState<"loading" | "ready" | "failed">("loading");
  const [savedRefmodsReloadEpoch, setSavedRefmodsReloadEpoch] = useState(0);
  useEffect(() => {
    let active = true;
    setSavedRefmods([]);
    setSavedRefmodsStatus("loading");
    if (!apiClient.listSavedRefmods) {
      setSavedRefmodsStatus("failed");
      return;
    }
    void apiClient.listSavedRefmods().then(items => {
      if (active) { setSavedRefmods(items); setSavedRefmodsStatus("ready"); }
    }).catch(() => { if (active) setSavedRefmodsStatus("failed"); });
    return () => { active = false; };
  }, [apiClient, savedRefmodsReloadEpoch]);
  const [profile, setProfile] = useState("");
  const profileRef = useRef(profile);
  profileRef.current = profile;
  const [catalogReloadEpoch, setCatalogReloadEpoch] = useState(0);
  const [catalogIssue, setCatalogIssue] = useState<"slow" | "failed">();
  const [assistantCatalogIssue, setAssistantCatalogIssue] = useState(false);
  const [h3SelectionOverride, setH3SelectionOverride] = useState<H3MethodSelection | null>(null);
  useEffect(() => setH3SelectionOverride(null), [apiClient, profile]);
  const [workflow, setWorkflow] = useState("");
  const [workflowVersion, setWorkflowVersion] = useState("");
  const [renderProfile, setRenderProfile] = useState("");
  const [generationModel, setGenerationModel] = useState("");
  const [adapter, setAdapter] = useState("");
  // scope/profileが変わったrenderでも、前のLoRAを送信条件へ持ち越さない。
  const [h3LoraSelections, setH3LoraSelections] = useState<H3LoraDraft[]>([]);
  const [localLoraSelections, setLocalLoraSelections] = useState<LocalLoraDraft[]>([]);
  const [preset, setPreset] = useState("");
  // Recommendation values are opt-in per resource/channel.  Keep an
  // explicit false in the UI state so historical model defaults cannot turn
  // a newly selected recommendation on during restore or reuse.
  const [recommendationModelSettingsEnabled, setRecommendationModelSettingsEnabled] = useState<boolean>(false);
  const [recommendationModelPromptEnabled, setRecommendationModelPromptEnabled] = useState<boolean>(false);
  const [recommendationLoraSwitches, setRecommendationLoraSwitches] = useState<Record<string, { settingsEnabled?: boolean | null; promptEnabled?: boolean | null }>>({});
  const [importedRecommendationPresetRefs, setImportedRecommendationPresetRefs] = useState<VideoRecommendationPresetRef[]>([]);
  const [settings, setSettings] = useState<VideoSettings>(initialSettings());
  const [restoredArtifactKey, setRestoredArtifactKey] = useState<string>();
  const [restoreError, setRestoreError] = useState<string>();
  const rawMotionHandoff = creationArtifactSettings?.previs_motion_handoff;
  const motionHandoff = rawMotionHandoff && typeof rawMotionHandoff === "object" && !Array.isArray(rawMotionHandoff)
    ? rawMotionHandoff as Record<string, unknown>
    : undefined;
  const hasMotionHandoff = motionHandoff?.version === 1;
  const previousProfileRef = useRef<{ client: VideoApiClient; profile: string }>({ client: apiClient, profile: "" });
  const restoreProfileIntentRef = useRef<{ client: VideoApiClient; profile: string; restoreKey?: string }>();
  const firstFrameImageReferenceRef = useRef<GenerationReferencePin>();
  const motionHandoffRef = useRef(hasMotionHandoff);
  motionHandoffRef.current = hasMotionHandoff;
  const autoFirstFrameProfileRef = useRef<VideoProfile>();
  const hydrationDefaultProfileRef = useRef<{ client: VideoApiClient; restoreKey?: string; profile: string; workflow: string; workflowVersion: string; renderProfile: string; generationModel: string; adapter: string; preset: string }>();
  const controlsEditEpoch = useRef(0);
  const restoreArtifactId = creationArtifactId ?? (assistantArtifact?.media === "video" ? assistantArtifact.artifactId : undefined);
  const immutablePlanRestore = restoreArtifactId?.startsWith("vpl_") ?? false;
  const restoreKey = restoreArtifactId ? `${restoreArtifactId}:${creationArtifactRevisionId ?? assistantArtifact?.currentRevision.revisionId ?? ""}:${creationArtifactRevisionChecksum ?? ""}:${creationArtifactRestoreEpoch}` : undefined;
  const restoreArtifactIdRef = useRef(restoreArtifactId);
  restoreArtifactIdRef.current = restoreArtifactId;
  const restoreKeyRef = useRef(restoreKey);
  restoreKeyRef.current = restoreKey;
  const creationArtifactRevisionIdRef = useRef(creationArtifactRevisionId);
  creationArtifactRevisionIdRef.current = creationArtifactRevisionId;
  const creationArtifactRevisionChecksumRef = useRef(creationArtifactRevisionChecksum);
  creationArtifactRevisionChecksumRef.current = creationArtifactRevisionChecksum;
  const creationArtifactRestoreEpochRef = useRef(creationArtifactRestoreEpoch);
  creationArtifactRestoreEpochRef.current = creationArtifactRestoreEpoch;
  const restoredArtifactKeyRef = useRef<string>();
  restoredArtifactKeyRef.current = restoredArtifactKey;
  const videoSaveTransitionTokenRef = useRef(videoSaveTransitionToken);
  videoSaveTransitionTokenRef.current = videoSaveTransitionToken;
  const hydrationIdentityRef = useRef<{ client: VideoApiClient; restoreKey?: string }>({ client: apiClient, restoreKey });
  const allowLateReferenceProfileRef = useRef(true);
  const restorationPending = Boolean(restoreKey && restoredArtifactKey !== restoreKey);
  const restoreSettingsReady = useMemo(() => {
    if (!creationArtifactSettings) return false;
    const identityKeys = ["workflow", "workflow_selector_id", "workflow_version", "workflow_version_id", "render_profile", "render_profile_id", "generation_model", "generation_model_id"];
    return identityKeys.some((key) => typeof creationArtifactSettings[key] === "string" && Boolean(creationArtifactSettings[key]))
      || creationArtifactSettings.local_loras !== undefined
      || creationArtifactSettings.localLoras !== undefined;
  }, [creationArtifactSettings]);
  const restoreSettingsReadyRef = useRef(restoreSettingsReady);
  useEffect(() => {
    const wasReady = restoreSettingsReadyRef.current;
    if (restoreArtifactId && restoreSettingsReady && !wasReady) {
      setRestoredArtifactKey(undefined);
      setRestoreError(undefined);
    }
    restoreSettingsReadyRef.current = restoreSettingsReady;
  }, [restoreArtifactId, restoreSettingsReady]);
  useEffect(() => {
    const previous = previousProfileRef.current;
    const intent = restoreProfileIntentRef.current;
    const restoringProfile = Boolean(intent && intent.client === apiClient && intent.restoreKey === restoreKey && intent.profile === profile);
    if (!restorationPending && (previous.client !== apiClient || previous.profile !== profile) && !restoringProfile) {
      setH3LoraSelections([]);
      setLocalLoraSelections([]);
    }
    if (intent && (restoringProfile || intent.client !== apiClient || intent.restoreKey !== restoreKey || intent.profile !== profile)) restoreProfileIntentRef.current = undefined;
    previousProfileRef.current = { client: apiClient, profile };
  }, [apiClient, profile, restoreKey, restorationPending]);
  const creationSettingsRef = useRef(creationArtifactSettings);
  creationSettingsRef.current = creationArtifactSettings;
  const effectiveRecommendationPresetRefs = useMemo<VideoRecommendationPresetRef[]>(() => {
    const raw = creationArtifactSettings?.recommendation_preset_refs ?? creationArtifactSettings?.recommendationPresetRefs;
    const persisted = Array.isArray(raw) ? raw.flatMap((item) => {
      if (!item || typeof item !== "object" || Array.isArray(item)) return [];
      const value = item as Record<string, unknown>;
      const presetId = typeof value.preset_id === "string" ? value.preset_id : typeof value.presetId === "string" ? value.presetId : "";
      const revision = typeof value.preset_revision === "number" ? value.preset_revision : typeof value.presetRevision === "number" ? value.presetRevision : undefined;
      const revisionId = typeof value.preset_revision_id === "string" ? value.preset_revision_id : typeof value.presetRevisionId === "string" ? value.presetRevisionId : undefined;
      const checksum = typeof value.checksum === "string" && /^[a-f0-9]{64}$/.test(value.checksum) ? value.checksum : undefined;
      return /^pst_[A-Za-z0-9_-]{8,160}$/.test(presetId) ? [{ presetId, ...(revision !== undefined ? { presetRevision: revision } : {}), ...(revisionId ? { presetRevisionId: revisionId } : {}), ...(checksum ? { checksum } : {}) }] : [];
    }) : [];
    const merged = [...recommendationPresetRefs, ...persisted, ...importedRecommendationPresetRefs];
    const seen = new Set<string>();
    return merged.filter((ref) => {
      const key = `${ref.presetId}:${ref.presetRevisionId ?? ref.presetRevision ?? "latest"}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
  }, [creationArtifactSettings, importedRecommendationPresetRefs, recommendationPresetRefs]);
  const creationReferencesKey = creationArtifactReferences === undefined ? undefined : JSON.stringify(creationArtifactReferences);
  const creationReferencesRef = useRef(creationArtifactReferences);
  const creationReferencesIdentityRef = useRef({ client: apiClient, restoreKey, referencesKey: creationReferencesKey });
  const referenceIdentity = creationReferencesIdentityRef.current;
  // profile切替では最新draftを維持し、明示解除を古い保存propsから復活させない。
  // 別document・revision・外部参照更新は新しい正本として読み直す。
  if (referenceIdentity.client !== apiClient || referenceIdentity.restoreKey !== restoreKey || referenceIdentity.referencesKey !== creationReferencesKey) {
    creationReferencesRef.current = creationArtifactReferences;
    creationReferencesIdentityRef.current = { client: apiClient, restoreKey, referencesKey: creationReferencesKey };
  }
  const creationReferencesIdentity = creationReferencesIdentityRef.current;
  const [hydratedReferencesIdentity, setHydratedReferencesIdentity] = useState<typeof creationReferencesIdentity>();
  const [hydratedReferenceRoles, setHydratedReferenceRoles] = useState<Slot[]>();


  const [bindings, setBindings] = useState<Record<VideoBindingRole, string>>({ first_frame: "", last_frame: "", reference_picture: "", reference_video: "", reference_audio: "" });
  // UI selects remain asset-backed, while an immutable OutputVersion pin is
  // carried separately so it can survive restore/reuse without entering the
  // allAssets Library lookup.
  const [bindingSourcePins, setBindingSourcePins] = useState<Partial<Record<VideoBindingRole, GenerationReferencePin>>>({});
  const [plan, setPlan] = useState<VideoPlan>();
  const [preview, setPreview] = useState<VideoPreview>();
  const [application, setApplication] = useState<VideoApplication>();
  const [jobs, setJobs] = useState<VideoJob[]>([]);
  const [historyPlans, setHistoryPlans] = useState<VideoPlan[]>([]);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [editing, setEditing] = useState(false);
  const [editedPrompt, setEditedPrompt] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string>();
  const [error, setError] = useState<string>();
  const [localAssets, setLocalAssets] = useState<LibraryAsset[]>([]);
  const [dropActive, setDropActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [renamingAssetId, setRenamingAssetId] = useState<string>();
  const [renameAssetValue, setRenameAssetValue] = useState("");
  const [renameAssetBusy, setRenameAssetBusy] = useState(false);
  const uploadInputRef = useRef<HTMLInputElement>(null);
  const finalPromptDirtyRef = useRef(false);
  const requestDirtyRef = useRef(false);
  const generatedPromptBaselineRef = useRef<{ planId: string; controls: string }>();
  const appliedControlsDigestRef = useRef<string>();
  const planEpochRef = useRef(0);
  const busyOperationIdRef = useRef(0);
  const beginBusyOperation = () => {
    const operationId = ++busyOperationIdRef.current;
    setBusy(true);
    return operationId;
  };
  const endBusyOperation = (operationId: number) => {
    if (busyOperationIdRef.current === operationId) setBusy(false);
  };
  const planRef = useRef<VideoPlan>();
  planRef.current = plan;
  const previewRef = useRef<VideoPreview>();
  previewRef.current = preview;
  const applicationRef = useRef<VideoApplication>();
  applicationRef.current = application;
  const primaryGenerateStateChangeRef = useRef(onPrimaryGenerateStateChange);
  primaryGenerateStateChangeRef.current = onPrimaryGenerateStateChange;

  useEffect(() => () => {
    planEpochRef.current += 1;
    onAssistantArtifactChange?.(undefined, "video");
  }, [onAssistantArtifactChange]);

  // Historyの明示復元と初回再読込を同じ経路へ。catalog既定値の遅延応答が
  // 保存値を上書きしないよう、profileの取得後に正本の全controlsを復元する。
  useEffect(() => {
    if (!restoreArtifactId || !restoreKey) { setRestoreError(undefined); setRestoredArtifactKey(undefined); return; }
    if (!profiles.length || restoredArtifactKey === restoreKey) return;
    setBusy(false);
    let active = true;
    const epoch = ++planEpochRef.current;
    const editEpoch = controlsEditEpoch.current;
    setRestoreError(undefined);
    const restore = (nextPlan?: VideoPlan) => {
      if (!active || epoch !== planEpochRef.current) return;
      if (controlsEditEpoch.current !== editEpoch) {
        setRestoreError("Controls changed while history was loading. Load the saved settings again or choose a profile for a new video.");
        setRestoredArtifactKey(restoreKey);
        return;
      }
      const saved = creationSettingsRef.current ?? {};
      const savedMaterials = readSavedMaterialBindings(nextPlan ? nextPlan.materialBindings : saved.material_bindings);
      setPromptBindings(nextPlan ? retainMaterialBindings(nextPlan.prompt, savedMaterials) : savedMaterials);
      setRequestBindings(nextPlan ? retainMaterialBindings(nextPlan.request, savedMaterials) : []);
      const applySavedWithoutProfile = () => setSettings(videoSettingsFromSaved(saved, initialSettings()));
      setImportedRecommendationPresetRefs(nextPlan?.recommendationPresetRefs ?? []);
      const savedRecommendationSwitches = normalizeSavedRecommendationSwitches(nextPlan?.recommendationSwitchesSnapshot ?? saved.recommendation_switches);
      if (savedRecommendationSwitches) {
        setRecommendationModelSettingsEnabled(savedRecommendationSwitches.model?.settingsEnabled === true);
        setRecommendationModelPromptEnabled(savedRecommendationSwitches.model?.promptEnabled === true);
        setRecommendationLoraSwitches(savedRecommendationSwitches.loras ?? {});
      } else {
        setRecommendationModelSettingsEnabled(false);
        setRecommendationModelPromptEnabled(false);
        setRecommendationLoraSwitches({});
      }
      const savedText = (...keys: string[]) => keys.map(key => saved[key]).find((value): value is string => typeof value === "string" && Boolean(value));
      const selection = nextPlan?.selection;
      if (nextPlan && !selection) { setSettings(nextPlan.settings); setProfile(""); setRestoreError("The saved workflow identity is unavailable. Select a profile for a new video."); setRestoredArtifactKey(restoreKey); return; }
      const workflowId = selection?.workflowSelectorId ?? savedText("workflow", "workflow_selector_id");
      const versionId = selection?.workflowVersionId ?? savedText("workflow_version", "workflow_version_id", "workflowVersion");
      const renderId = selection?.renderProfileId ?? savedText("render_profile", "render_profile_id", "renderProfile");
      const modelId = selection?.generationModelId ?? savedText("generation_model", "generation_model_id", "generationModel");
      const hasIdentity = Boolean(workflowId || versionId || renderId || modelId);
      const firstFrameReference = firstFrameImageReferenceRef.current;
      const firstFrameProfile = autoFirstFrameProfileRef.current;
      if (!nextPlan && !hasIdentity && firstFrameReference && firstFrameProfile) {
        setProfile(firstFrameProfile.value);
        setWorkflow(firstFrameProfile.workflowSelectorId ?? "");
        setWorkflowVersion(firstFrameProfile.workflowVersionId ?? "");
        setRenderProfile(firstFrameProfile.renderProfileId ?? firstFrameProfile.value);
        setGenerationModel(initialGenerationModel(firstFrameProfile));
        setAdapter(firstFrameProfile.adapterId ?? "");
        setPreset(firstFrameProfile.presetId ?? "");
      }
      if (!nextPlan && !hasIdentity && firstFrameReference && !firstFrameProfile) {
        applySavedWithoutProfile(); setProfile(""); setRestoreError("The saved first-frame image is not supported by any verified video profile. Select a compatible profile before generating."); setRestoredArtifactKey(restoreKey); return;
      }
      if (!nextPlan && !hasIdentity && !firstFrameReference) {
        const firstFrameCandidateAvailable = profiles.some((item) => item.enabled && item.verification === "verified" && item.supportedBindingRoles?.some((role) => typeof role === "string" ? role === "first_frame" : role.role === "first_frame" && role.enabled !== false));
        const waitingForTypedReference = firstFrameCandidateAvailable && creationArtifactReferences !== undefined && allowLateReferenceProfileRef.current && hydrationDefaultProfileRef.current?.client === apiClient && hydrationDefaultProfileRef.current.restoreKey === restoreKey;
        if (waitingForTypedReference) {
          setRestoreError("The saved workflow identity is unavailable. Waiting for the typed first-frame reference before choosing a compatible profile.");
          return;
        }
        if (Object.keys(saved).length === 0 && (!creationArtifactReferences?.some((ref) => ref.role === "first_frame") || !firstFrameCandidateAvailable)) {
          setRestoreError(undefined);
          setRestoredArtifactKey(restoreKey);
          return;
        }
        applySavedWithoutProfile(); setProfile(""); setRestoreError("The saved workflow identity is unavailable. Select a profile for a new video."); setRestoredArtifactKey(restoreKey); return;
      }
      const selected = !nextPlan && !hasIdentity && firstFrameReference && firstFrameProfile
        ? firstFrameProfile
        : profiles.find(item => (!workflowId || item.workflowSelectorId === workflowId) && (!versionId || item.workflowVersionId === versionId) && (!renderId || item.renderProfileId === renderId) && (!modelId || profileModelIds(item).includes(modelId)) && isReady(item.verification, item.enabled, allowSimulation));
      // 正本selectionが返らない旧adapterは現在のcatalog以外へ権限を広げない。
      if (!selected) {
        applySavedWithoutProfile(); setProfile(""); setRestoreError("The saved video workflow or model is unavailable. Select an available profile for a new video."); setRestoredArtifactKey(restoreKey); return;
      }
      restoreProfileIntentRef.current = { client: apiClient, profile: selected.value, restoreKey };
      hydrationDefaultProfileRef.current = undefined;
      setProfile(selected.value);
      setWorkflow(workflowId ?? selected.workflowSelectorId ?? "");
      setWorkflowVersion(versionId ?? selected.workflowVersionId ?? "");
      setRenderProfile(renderId ?? selected.renderProfileId ?? selected.value);
      setGenerationModel(modelId ?? initialGenerationModel(selected));
      setAdapter(selection?.adapterId ?? (typeof saved.adapter === "string" ? saved.adapter : selected.adapterId ?? ""));
      setPreset(selection?.presetId ?? (typeof saved.preset === "string" ? saved.preset : selected.presetId ?? ""));
      setSettings(nextPlan
        ? samplingSettingsForProfile({ ...nextPlan.settings, ...(nextPlan.inheritsDenoise && selected.nativeH3 ? { denoise: 1 } : {}) }, selected)
        : samplingSettingsForProfile(videoSettingsFromSaved(saved, initialSettings(selected)), selected));
      let restoredLoras: Array<{ adapterId: string; strength: number }>;
      let restoredLocalLoras: VideoLocalLoraSelection[];
      try {
        restoredLoras = nextPlan
          ? (nextPlan.h3Loras?.length ? nextPlan.h3Loras : nextPlan.h3Lora ? [nextPlan.h3Lora] : [])
          : decodeSavedH3Loras(saved);
        restoredLocalLoras = nextPlan?.localLoras ?? decodeSavedLocalLoras(saved);
      } catch (reason) {
        setProfile("");
        setRestoreError(reason instanceof Error ? reason.message : "Saved H3 LoRA selection is invalid.");
        setRestoredArtifactKey(restoreKey);
        return;
      }
      setH3LoraSelections(restoredLoras.map((lora) => ({ client: apiClient, profileId: selected.value, adapterId: lora.adapterId, strength: String(lora.strength) })));
      setLocalLoraSelections(restoredLocalLoras.map((lora) => ({ client: apiClient, profileId: selected.value, adapterId: lora.adapterId, strength: String(lora.strength), stage: lora.stage })));
      if (restoredLoras.some((lora) => !selected.h3LoraOptions?.some(item => item.id === lora.adapterId))) setRestoreError("The saved H3 LoRA is unavailable. Select a profile for a new video; it will not be silently omitted.");
      if (nextPlan) {
        const nextBindings: Record<string, string> = {};
        const nextSourcePins: Partial<Record<VideoBindingRole, GenerationReferencePin>> = {};
        nextPlan.bindings.forEach(binding => {
          const role = binding.role as VideoBindingRole;
          const sourceType = binding.sourceType ?? (binding.outputVersionId ? "output_version" : "asset");
          const sourceId = binding.sourceId ?? (sourceType === "output_version" ? binding.outputVersionId : binding.assetId);
          if (sourceType === "asset" && sourceId) nextBindings[role] = sourceId;
          if (sourceType === "output_version" && sourceId && binding.sourceChecksum) nextSourcePins[role] = { reference_id: sourceId, checksum: binding.sourceChecksum, role, source_type: "output_version" };
        });
        setBindings(nextBindings);
        setBindingSourcePins(nextSourcePins);
        setPlan(nextPlan); setPrompt(nextPlan.prompt); setRequest(nextPlan.request || nextPlan.prompt); setEditedPrompt(nextPlan.prompt);
        finalPromptDirtyRef.current = false; requestDirtyRef.current = false;
      } else {
        setPlan(undefined);
      }
      setPreview(undefined); setApplication(undefined); setEditing(false);
      generatedPromptBaselineRef.current = undefined;
      setRestoredArtifactKey(restoreKey);
    };
    if (restoreArtifactId.startsWith("vpl_")) {
      void apiClient.getPlan(restoreArtifactId).then(restore).catch(() => {
        if (active && epoch === planEpochRef.current) { setRestoreError("Saved video settings could not be loaded. Select history again or choose a profile for a new video."); setRestoredArtifactKey(restoreKey); }
      });
    } else {
      restore();
    }
    return () => { active = false; };
  }, [apiClient, creationArtifactReferences, restoreArtifactId, restoreKey, restoreSettingsReady, restoredArtifactKey, profiles, allowSimulation]);

  const simulation = Boolean(capabilities?.capabilities.some((item) => item.verification === "fake") || profiles.some((item) => item.verification === "fake"));
  const profileInfo = profiles.find((item) => item.value === profile);
  const verifiedCanvas = profileInfo?.verifiedCanvas;
  const legacyUpscaleConflict = Boolean(profileInfo?.relayHires && legacyH3UpscaleActive(creationArtifactSettings));
  const preservedLegacyKey = JSON.stringify({
    ...(creationArtifactSettings && Object.prototype.hasOwnProperty.call(creationArtifactSettings, "h3_upscale") ? { h3_upscale: creationArtifactSettings.h3_upscale } : {}),
    ...(creationArtifactSettings && Object.prototype.hasOwnProperty.call(creationArtifactSettings, "workflow_controls") ? { workflow_controls: creationArtifactSettings.workflow_controls } : {}),
  });
  const preservedLegacySettings = useMemo(() => JSON.parse(preservedLegacyKey) as Record<string, unknown>, [preservedLegacyKey]);
  const canvasReady = !profileInfo?.verifiedCanvasInvalid && (!verifiedCanvas || (settings.width === verifiedCanvas.width
    && settings.height === verifiedCanvas.height && settings.fps === verifiedCanvas.fps
    && settings.durationMs === Math.round(verifiedCanvas.frameCount * 1000 / verifiedCanvas.fps)));
  const canvasBlockReason = profileInfo?.verifiedCanvasInvalid ? t("h3.canvasInvalid")
    : legacyUpscaleConflict ? t("h3.legacyUpscaleConflict")
    : !canvasReady ? t("h3.canvasLoading") : undefined;
  useEffect(() => {
    if (!verifiedCanvas) return;
    const durationMs = Math.round(verifiedCanvas.frameCount * 1000 / verifiedCanvas.fps);
    setSettings((current) => current.width === verifiedCanvas.width && current.height === verifiedCanvas.height
      && current.fps === verifiedCanvas.fps && current.durationMs === durationMs ? current
      : { ...current, width: verifiedCanvas.width, height: verifiedCanvas.height, fps: verifiedCanvas.fps, durationMs });
  }, [verifiedCanvas, settings.width, settings.height, settings.fps, settings.durationMs]);

  const h3Selection = h3SelectionOverride ?? h3ProfileSelection(profileInfo);
  const h3SelectionMismatch = Boolean(profileInfo?.nativeH3 && !profileInfo.feihou && !h3ProfileMatches(profileInfo, h3Selection));
  const matchingH3Profiles = profileInfo?.variantGroup
    ? compatibleH3Variants(profileInfo, profiles, h3Selection)
    : profiles.filter((item) => item.nativeH3 && h3ProfileMatches(item, h3Selection) && isReady(item.verification, item.enabled, allowSimulation));
  const h3VariantHasLora = h3LoraSelections.some((item) => item.client === apiClient && item.profileId === profile)
    || localLoraSelections.some((item) => item.client === apiClient && item.profileId === profile);

  const workflowOptions = useMemo(() => {
    const options = (capabilities?.workflows ?? []).filter((item, index, all) => all.findIndex((candidate) => candidate.value === item.value) === index);
    const seen = new Set(options.map((item) => item.value));
    profiles.forEach((item) => {
      const value = item.workflowSelectorId;
      if (!value || seen.has(value)) return;
      seen.add(value);
      options.push({ value, label: item.label, enabled: item.enabled, verification: item.verification, workflowVersionId: item.workflowVersionId, renderProfileId: item.renderProfileId });
    });
    return options;
  }, [capabilities?.workflows, profiles]);
  const assistantProviderOptions = useMemo(() => capabilities?.capabilities.filter((item) => item.providerId) ?? [], [capabilities?.capabilities]);
  const assistantModelOptions = useMemo(() => capabilities?.models.filter((item) => item.provider) ?? [], [capabilities?.models]);
  const generationModelOptions = useMemo(() => profileModelIds(profileInfo).map((id, index) => ({
    value: id,
    label: profileInfo?.generationModelOptions?.find((item) => item.id === id)?.label || `${profileInfo?.label || "Video profile"} · Model ${index + 1}`,
    enabled: profileInfo?.enabled ?? false,
    verification: profileInfo?.verification ?? "unverified",
  })), [profileInfo]);
  const nativeH3Ready = Boolean(profileInfo?.nativeH3 && profileInfo.generationMethod !== "pika_h3_flex" && profileInfo.enabled && profileInfo.verification === "verified");
  const h3LoraOptions = useMemo(() => nativeH3Ready ? profileInfo?.h3LoraOptions ?? [] : [], [nativeH3Ready, profileInfo?.h3LoraOptions]);
  const selectedH3Loras = useMemo(
    () => h3LoraSelections.filter((item) => item.client === apiClient && item.profileId === profile),
    [apiClient, h3LoraSelections, profile],
  );
  const h3LoraIds = new Set(selectedH3Loras.map((item) => item.adapterId));
  const h3LoraValid = selectedH3Loras.length <= 8
    && h3LoraIds.size === selectedH3Loras.length
    && selectedH3Loras.every((item) => h3LoraOptions.some((option) => option.id === item.adapterId) && item.strength.trim() !== "" && Number.isFinite(Number(item.strength)) && Number(item.strength) >= 0 && Number(item.strength) <= 2);
  const validH3LoraValues = useMemo(
    () => h3LoraValid ? selectedH3Loras.map((item) => ({ adapterId: item.adapterId, strength: Number(item.strength) })) : [],
    [h3LoraValid, selectedH3Loras],
  );
  const h3Lora = validH3LoraValues.length === 1 ? validH3LoraValues[0] : null;
  const h3Loras = validH3LoraValues.length > 1 ? validH3LoraValues : null;
  const persistedH3LoraValues = useMemo(() => selectedH3Loras.flatMap((item) => {
    const strength = Number(item.strength);
    return Number.isFinite(strength) && strength >= 0 && strength <= 2 ? [{ adapterId: item.adapterId, strength }] : [];
  }), [selectedH3Loras]);
  const h3LoraSelectOptions = useMemo(() => [
    ...h3LoraOptions.map((item) => ({ value: item.id, label: item.label })),
    ...selectedH3Loras.filter((item) => !h3LoraOptions.some((option) => option.id === item.adapterId)).map((item) => ({ value: item.adapterId, label: `${item.adapterId} · unavailable`, disabled: true })),
  ], [h3LoraOptions, selectedH3Loras]);
  const localLoraOptions = useMemo(() => profileInfo?.localLoraOptions ?? [], [profileInfo?.localLoraOptions]);
  const selectedLocalLoras = useMemo(
    () => localLoraSelections.filter((item) => item.client === apiClient && item.profileId === profile),
    [apiClient, localLoraSelections, profile],
  );
  const localLoraIds = new Set(selectedLocalLoras.map((item) => item.adapterId));
  const localLoraStages = new Set(selectedLocalLoras.map((item) => item.stage));
  const localLoraValid = selectedLocalLoras.length <= 3
    && localLoraIds.size === selectedLocalLoras.length
    && localLoraStages.size === selectedLocalLoras.length
    && selectedLocalLoras.every((item) => {
      const option = localLoraOptions.find((candidate) => candidate.id === item.adapterId);
      return Boolean(option?.stages.includes(item.stage)) && item.strength.trim() !== "" && Number.isFinite(Number(item.strength)) && Number(item.strength) >= 0 && Number(item.strength) <= 2;
    });
  const validLocalLoraValues = useMemo<VideoLocalLoraSelection[]>(
    () => localLoraValid ? selectedLocalLoras.map((item) => ({ adapterId: item.adapterId, strength: Number(item.strength), stage: item.stage })) : [],
    [localLoraValid, selectedLocalLoras],
  );
  const recommendationSwitchesSnapshot = useMemo(() => {
    if (!effectiveRecommendationPresetRefs.length) return undefined;
    const adapterIds = Array.from(new Set([...selectedH3Loras.map((item) => item.adapterId), ...selectedLocalLoras.map((item) => item.adapterId)]));
    return wireRecommendationSwitches({
      model: { settingsEnabled: recommendationModelSettingsEnabled === true, promptEnabled: recommendationModelPromptEnabled === true },
      loras: Object.fromEntries(adapterIds.map((adapterId) => {
        const current = recommendationLoraSwitches[adapterId] ?? {};
        return [adapterId, { settingsEnabled: current.settingsEnabled === true, promptEnabled: current.promptEnabled === true }];
      })),
    });
  }, [effectiveRecommendationPresetRefs.length, recommendationLoraSwitches, recommendationModelPromptEnabled, recommendationModelSettingsEnabled, selectedH3Loras, selectedLocalLoras]);
  const localLoraSelectOptions = useMemo(() => [
    ...localLoraOptions.filter((item) => !selectedLocalLoras.some((selected) => selected.adapterId === item.id)).map((item) => ({ value: item.id, label: item.label })),
  ], [localLoraOptions, selectedLocalLoras]);
  const h3PresetSelection = useMemo<H3LoraSelection[]>(
    () => persistedH3LoraValues.map((item) => ({ adapterId: item.adapterId, strength: item.strength })),
    [persistedH3LoraValues],
  );
  const applyH3Preset = useCallback((selection: H3LoraSelection[]) => {
    if (!nativeH3Ready || selection.length > 8 || selection.some((item) => !h3LoraOptions.some((option) => option.id === item.adapterId))) {
      setError("The saved H3 LoRA combination is unavailable in the current profile.");
      return;
    }
    const ids = new Set(selection.map((item) => item.adapterId));
    if (ids.size !== selection.length || selection.some((item) => !Number.isFinite(item.strength) || item.strength < 0 || item.strength > 2)) {
      setError("The saved H3 LoRA combination is invalid.");
      return;
    }
    setH3LoraSelections(selection.map((item) => ({ client: apiClient, profileId: profile, adapterId: item.adapterId, strength: String(item.strength) })));
    setError(undefined);
    setNotice("Applied saved H3 LoRA combination to the current video selection.");
  }, [nativeH3Ready, h3LoraOptions, apiClient, profile]);
  const onRecommendationImported = useCallback((imported: H3LoraRecommendationImport) => {
    setImportedRecommendationPresetRefs((current) => {
      const next: VideoRecommendationPresetRef = {
        presetId: imported.presetId,
        presetRevision: imported.revision,
        presetRevisionId: imported.revisionId,
        ...(imported.checksum ? { checksum: imported.checksum } : {}),
      };
      const key = `${next.presetId}:${next.presetRevisionId ?? next.presetRevision ?? "latest"}`;
      return [...current.filter((item) => `${item.presetId}:${item.presetRevisionId ?? item.presetRevision ?? "latest"}` !== key), next];
    });
    setNotice("Imported recommendation Preset; choose its model and LoRA channels below.");
  }, []);
  const filteredAssistantModels = useMemo(
    () => provider ? assistantModelOptions.filter((item) => item.provider === provider) : assistantModelOptions,
    [assistantModelOptions, provider],
  );
  const selectedAssistantProvider = assistantProviderOptions.find((item) => item.providerId === provider);
  const selectedAssistantModel = assistantModelOptions.find((item) => item.value === model);
  const selectedAssistantPolicy = selectedAssistantModel ?? selectedAssistantProvider;
  const assistantRequiresEgress = selectedAssistantPolicy?.requiresExternalEgress === true;
  const assistantCostBudget = selectedAssistantPolicy?.defaultMaxCostMicros;
  const selectedAssistantReady = Boolean(selectedAssistantModel && isAssistantReady(selectedAssistantModel, allowSimulation));
  const adapterOptions = useMemo(() => {
    if (capabilities?.adapters.length) return capabilities.adapters;
    // 複数のH3 modeが同一runtime adapterを共有しても候補を重複させない。
    return Array.from(new Map(profiles.filter((item) => item.adapterId).map((item) => [item.adapterId!, { value: item.adapterId!, label: `${item.label} adapter`, enabled: item.enabled, verification: item.verification }])).values());
  }, [capabilities?.adapters, profiles]);
  const presetOptions = useMemo(() => {
    if (capabilities?.presets.length) return capabilities.presets;
    return profiles.filter((item) => item.presetId).map((item) => ({ value: item.presetId!, label: `${item.label} preset`, enabled: item.enabled, verification: item.verification }));
  }, [capabilities?.presets, profiles]);
  const readyWorkflow = workflowOptions.find((item) => item.value === workflow && isReady(item.verification, item.enabled, allowSimulation));
  const selectedGenerationModelReady = generationModelOptions.some((item) => item.value === generationModel && isReady(item.verification, item.enabled, allowSimulation));
  const selectionComplete = Boolean((workflow || profileInfo?.workflowSelectorId) && (workflowVersion || profileInfo?.workflowVersionId || (allowSimulation && simulation)) && (renderProfile || profileInfo?.renderProfileId || (allowSimulation && simulation)) && selectedGenerationModelReady);
  const pikaModelValid = pikaModelMatches(profileInfo, generationModel);
  const workflowSelectionReady = Boolean(!canvasBlockReason && pikaModelValid && !h3SelectionMismatch && selectionComplete && h3LoraValid && localLoraValid && !(localLoraSelections.length && h3LoraSelections.length) && isReady(profileInfo?.verification ?? "unverified", profileInfo?.enabled ?? false, allowSimulation) && (readyWorkflow || profileInfo?.verification === "verified" || (allowSimulation && simulation)));
  const roleSlots = useMemo<Slot[]>(() => {
    // A selected profile's typed role contract is authoritative. The global
    // capability role union remains only the compatibility fallback for older
    // non-local profile responses.
    const profileInputRoles = profileInfo?.inputRoles;
    const declared = profileInputRoles ?? capabilities?.inputRoles ?? [];
    const rolesDeclared = profileInputRoles !== undefined || capabilities?.inputRolesDeclared === true;
    const declaredByRole = new Map(declared.map((item) => [item.role, item]));
    const merged: Slot[] = slots.map((slot) => {
      const declaration = declaredByRole.get(slot.role);
      return declaration ? { ...slot, label: declaration.label, media: declaration.media, required: declaration.required, enabled: declaration.enabled, verification: declaration.verification, capability: declaration.capability } : rolesDeclared ? { ...slot, enabled: false, verification: "blocked" } : { ...slot, enabled: true, verification: "verified" };
    });
    declared.forEach((declaration) => {
      if (!merged.some((slot) => slot.role === declaration.role)) merged.push({ role: declaration.role, label: declaration.label || roleLabel(declaration.role), media: declaration.media, required: declaration.required, enabled: declaration.enabled, verification: declaration.verification, capability: declaration.capability });
    });
    const profileRoles = profileInputRoles ?? profileInfo?.supportedBindingRoles;
    const allowed = profileRoles ? new Set(profileRoles.filter(role => typeof role === "string" || role.enabled !== false).map(role => typeof role === "string" ? role : role.role).filter(Boolean)) : undefined;
    const declaredRequired = profileInfo?.requiredBindingRoles ?? profileInputRoles?.filter((role) => typeof role !== "string" && role.required).map((role) => typeof role === "string" ? role : role.role).filter((role): role is string => Boolean(role)) ?? [];
    const legacyNativeRequired = profileInputRoles === undefined && !profileInfo?.requiredBindingRoles && profileInfo?.nativeH3
      ? (profileInfo.mode === "I2VA" ? ["first_frame"] : profileInfo.mode === "FL2VA" ? ["first_frame", "last_frame"] : profileInfo.mode === "L2VA" ? ["last_frame"] : [])
      : [];
    const required = new Set<string>([...declaredRequired, ...legacyNativeRequired]);
    return merged.map(slot => ({ ...slot, enabled: slot.enabled !== false && (!allowed || allowed.has(slot.role)), required: slot.required || required.has(slot.role) }));
  }, [capabilities?.inputRoles, capabilities?.inputRolesDeclared, profileInfo?.inputRoles, profileInfo?.requiredBindingRoles, profileInfo?.supportedBindingRoles, profileInfo?.nativeH3, profileInfo?.mode]);
  const allAssets = useMemo(() => {
    const merged = new Map<string, LibraryAsset>();
    localAssets.forEach((asset) => merged.set(asset.assetId, asset));
    // Parent hydration wins over the optimistic local projection once the
    // server returns authoritative label/checksum/derivative metadata.
    assets.forEach((asset) => merged.set(asset.assetId, asset));
    return Array.from(merged.values());
  }, [assets, localAssets]);
  const readyAssets = useMemo(() => allAssets.filter((asset) => asset.state === "ready"), [allAssets]);
  const bindableAssets = useMemo(() => readyAssets.filter(hasAssetChecksum), [readyAssets]);
  const draftCreationReferences = creationReferencesRef.current;
  const firstFrameImageReference = draftCreationReferences?.find((reference) => reference.source_type === "asset" && reference.role === "first_frame" && Boolean(reference.reference_id));
  const firstFrameAssetReady = useMemo(() => {
    const outputPin = bindingSourcePins.first_frame;
    if (outputPin?.source_type === "output_version" && outputPin.reference_id.startsWith("outv_") && hasSha256(outputPin.checksum)) return true;
    if (!firstFrameImageReference) return false;
    const asset = allAssets.find((item) => item.assetId === firstFrameImageReference.reference_id);
    return Boolean(asset && asset.state === "ready" && asset.mediaType === "picture" && mimeMatches(asset, "picture") && hasAssetChecksum(asset));
  }, [allAssets, bindingSourcePins, firstFrameImageReference]);
  const autoFirstFrameProfile = useMemo(() => {
    if (!firstFrameImageReference) return undefined;
    const availableRoles = new Set((draftCreationReferences ?? []).flatMap((reference) => reference.reference_id ? [reference.role] : []));
    return preferredDefaultProfile(profiles.filter((candidate) => {
      if (!candidate.enabled || candidate.verification !== "verified") return false;
      const declared = candidate.supportedBindingRoles;
      if (declared === undefined || !declared.some((role) => typeof role === "string" ? role === "first_frame" : role.role === "first_frame" && role.enabled !== false)) return false;
      const typedRequiredRoles = candidate.requiredBindingRoles ?? candidate.inputRoles?.filter((role) => role.required).map((role) => role.role);
      const mode = candidate.mode?.toUpperCase();
      const requiredRoles = typedRequiredRoles ?? (mode === "FL2VA" ? ["first_frame", "last_frame"] : mode === "L2VA" ? ["last_frame"] : mode === "S2V" ? ["reference_video", "reference_audio"] : []);
      return requiredRoles.every((role) => availableRoles.has(role));
    }));
  }, [draftCreationReferences, firstFrameImageReference, profiles]);
  firstFrameImageReferenceRef.current = firstFrameImageReference;
  autoFirstFrameProfileRef.current = autoFirstFrameProfile;
  const hasSavedWorkflowIdentity = useMemo(() => {
    // Immutable History plans keep their workflow identity in video/plans,
    // not in CreationArtifact.settings. Do not let the first-frame default
    // selector reinterpret one as a new draft and overwrite restored controls.
    if (immutablePlanRestore) return true;
    const saved = creationArtifactSettings ?? {};
    return ["workflow", "workflow_selector_id", "workflow_version", "workflow_version_id", "render_profile", "render_profile_id", "generation_model", "generation_model_id"].some((key) => typeof saved[key] === "string" && Boolean(saved[key]));
  }, [creationArtifactSettings, immutablePlanRestore]);
  // A new Project video draft may carry a typed first-frame reference without
  // a saved workflow identity. Pick only a ready verified profile whose role
  // contract proves first_frame; keep the reference and block Generate when no
  // such profile exists instead of falling back to T2V.
  useEffect(() => {
    if (hasSavedWorkflowIdentity || !firstFrameImageReference || !profiles.length) return;
    if (!autoFirstFrameProfile) {
      setRestoreError("The saved first-frame image is not supported by any verified video profile. Select a compatible profile before generating.");
      return;
    }
    const autoProfileSelected = profile === autoFirstFrameProfile.value;
    const defaultSelection = hydrationDefaultProfileRef.current;
    const profileIsUneditedHydrationDefault = Boolean(defaultSelection
      && defaultSelection.client === apiClient
      && defaultSelection.restoreKey === restoreKey
      && defaultSelection.profile === profile
      && defaultSelection.workflow === workflow
      && defaultSelection.workflowVersion === workflowVersion
      && defaultSelection.renderProfile === renderProfile
      && defaultSelection.generationModel === generationModel
      && defaultSelection.adapter === adapter
      && defaultSelection.preset === preset);
    if ((profile || workflow || workflowVersion || renderProfile || generationModel) && !autoProfileSelected && !profileIsUneditedHydrationDefault) return;
    setRestoreError(firstFrameAssetReady ? undefined : "The saved first-frame image is still loading or unavailable. The reference is retained until its scoped asset is ready.");
    if (autoProfileSelected) return;
    hydrationDefaultProfileRef.current = undefined;
    setProfile(autoFirstFrameProfile.value);
    setWorkflow(autoFirstFrameProfile.workflowSelectorId ?? "");
    setWorkflowVersion(autoFirstFrameProfile.workflowVersionId ?? "");
    setRenderProfile(autoFirstFrameProfile.renderProfileId ?? autoFirstFrameProfile.value);
    setGenerationModel(initialGenerationModel(autoFirstFrameProfile));
    setAdapter(autoFirstFrameProfile.adapterId ?? "");
    setPreset(autoFirstFrameProfile.presetId ?? "");
    setSettings({ ...initialSettings(autoFirstFrameProfile), ...(settings.postprocess ? { postprocess: settings.postprocess } : {}) });
  }, [adapter, autoFirstFrameProfile, firstFrameAssetReady, firstFrameImageReference, generationModel, hasSavedWorkflowIdentity, preset, profile, profiles.length, renderProfile, restoreKey, settings.postprocess, workflow, workflowVersion, apiClient]);
  const currentBindings = useMemo(() => roleSlots.flatMap((slot) => {
    if (slot.enabled === false || !isReady(slot.verification ?? "verified", Boolean(slot.enabled ?? true), allowSimulation)) return [];
    const outputPin = bindingSourcePins[slot.role];
    if (outputPin && outputPin.reference_id.startsWith("outv_") && hasSha256(outputPin.checksum)) return [{ role: slot.role, label: slot.label, mediaKind: slot.media, mimeType: slot.media === "picture" ? "image/png" : slot.media === "video" ? "video/mp4" : "audio/wav", sourceId: outputPin.reference_id, outputVersionId: outputPin.reference_id, sourceType: "output_version" as const, sourceChecksum: outputPin.checksum } satisfies VideoAssetBinding];
    const asset = bindableAssets.find((item) => item.assetId === bindings[slot.role] && item.mediaType === slot.media);
    const binding = assetAsBinding(asset, slot.role, slot.media);
    return binding ? [binding] : [];
  }), [allowSimulation, bindingSourcePins, bindings, bindableAssets, roleSlots]);
  const motionReferencePin = (creationArtifactReferences ?? []).filter((reference) => reference.role === "reference_video" && reference.source_type === "asset");
  const motionReferenceAsset = hasMotionHandoff
    ? allAssets.find((asset) => asset.assetId === motionHandoff.source_video_asset_id)
    : undefined;
  const motionHandoffBlockReason = hasMotionHandoff ? (() => {
    const assetId = typeof motionHandoff.source_video_asset_id === "string" ? motionHandoff.source_video_asset_id : "";
    const checksum = typeof motionHandoff.source_video_checksum === "string" ? motionHandoff.source_video_checksum : "";
    const durationMs = typeof motionHandoff.duration_ms === "number" ? motionHandoff.duration_ms : NaN;
    const fps = typeof motionHandoff.fps === "number" ? motionHandoff.fps : NaN;
    if (!assetId || !hasSha256(checksum) || !Number.isSafeInteger(motionHandoff.source_revision) || !Number.isSafeInteger(motionHandoff.candidate_revision)
      || !Number.isSafeInteger(durationMs) || durationMs <= 0 || !Number.isFinite(fps) || fps <= 0
      || !Array.isArray(motionHandoff.camera_timing) || !motionHandoff.camera_timing.length
      || !Array.isArray(motionHandoff.action_timing) || !motionHandoff.action_timing.length) {
      return "Motion handoff provenance is incomplete. The source video remains pinned and generation is blocked.";
    }
    if (motionReferencePin.length !== 1 || motionReferencePin[0]?.reference_id !== assetId || motionReferencePin[0]?.checksum !== checksum) {
      return "The immutable reference_video pin does not match its handoff provenance. The saved pin is retained and generation is blocked.";
    }
    if (!motionReferenceAsset || motionReferenceAsset.state !== "ready" || motionReferenceAsset.mediaType !== "video" || !motionReferenceAsset.mimeType.startsWith("video/") || motionReferenceAsset.checksum !== checksum) {
      return "The pinned reference video is not a ready, checksum-matched project Asset. The handoff is retained and generation is blocked.";
    }
    if (!profileInfo) return "No video profile is selected. The reference video remains pinned; no T2V/I2V fallback will be submitted.";
    if (profileInfo.enabled !== true || profileInfo.verification !== "verified") return `${profileInfo.label} is not verified and ready for motion-reference generation.`;
    const selectedWorkflow = workflowOptions.find((item) => item.value === workflow);
    if (selectedWorkflow?.enabled !== true || selectedWorkflow.verification !== "verified") return `${profileInfo.label} has no verified ready workflow selected for this motion handoff.`;
    const selectedGenerationModel = generationModelOptions.find((item) => item.value === generationModel);
    if (selectedGenerationModel?.enabled !== true || selectedGenerationModel.verification !== "verified") return `${profileInfo.label} has no verified ready video model selected for this motion handoff.`;
    if (!Array.isArray(profileInfo.inputRoles)) return `${profileInfo.label} has no typed input-role contract. It cannot receive this motion-reference handoff.`;
    const role = profileInfo.inputRoles.find((item) => item.role === "reference_video");
    if (!role || role.media !== "video" || role.enabled !== true || role.verification !== "verified") return `${profileInfo.label} does not declare a verified, ready reference_video role. The source pin is retained; no fallback is submitted.`;
    const bound = currentBindings.some((binding) => binding.role === "reference_video" && binding.mediaKind === "video" && (binding.sourceId ?? binding.assetId) === assetId && binding.sourceChecksum === checksum);
    if (!bound) return `${profileInfo.label} did not preserve the source Asset/checksum as its reference_video binding. Generation is blocked.`;
    const requiredRoles = new Set([...(profileInfo.requiredBindingRoles ?? []), ...profileInfo.inputRoles.filter((item) => item.required).map((item) => item.role)]);
    const missing = [...requiredRoles].filter((required) => !currentBindings.some((binding) => binding.role === required));
    if (missing.length) return `${profileInfo.label} is missing required input role(s): ${missing.join(", ")}. The source video stays pinned and generation is blocked.`;
    return `${profileInfo.label} declares reference_video, but no confirmed R2V motion-input/length contract is available yet. The source video stays pinned and generation is blocked.`;
  })() : undefined;
  const canRun = Boolean(plan && preview?.status === "valid" && application?.status === "awaiting_confirmation" && workflowSelectionReady && !motionHandoffBlockReason);
  useEffect(() => {
    // An undefined prop means this standalone Video surface has no Project
    // document to hydrate. Do not clear a user's live bindings when the
    // capability catalog finishes loading or a role list is reshaped.
    const creationArtifactReferences = creationReferencesRef.current;
    if (creationArtifactReferences === undefined) return;
    const next: Record<VideoBindingRole, string> = { first_frame: "", last_frame: "", reference_picture: "", reference_video: "", reference_audio: "" };
    const nextSourcePins: Partial<Record<VideoBindingRole, GenerationReferencePin>> = {};
    creationArtifactReferences.forEach((reference) => {
      const role = reference.role as VideoBindingRole;
      if (reference.source_type === "asset" && reference.reference_id && roleSlots.some((slot) => slot.role === role)) next[role] = reference.reference_id;
    });
    roleSlots.forEach((slot) => {
      const outputPin = outputVersionPinForRole(creationArtifactReferences, slot.role);
      if (outputPin) nextSourcePins[slot.role] = outputPin;
    });
    setBindings((current) => Object.entries(next).every(([role, assetId]) => current[role as VideoBindingRole] === assetId) ? current : next);
    setBindingSourcePins((current) => {
      const currentKeys = Object.keys(current);
      const nextKeys = Object.keys(nextSourcePins);
      if (currentKeys.length === nextKeys.length && nextKeys.every((role) => current[role as VideoBindingRole]?.reference_id === nextSourcePins[role as VideoBindingRole]?.reference_id && current[role as VideoBindingRole]?.checksum === nextSourcePins[role as VideoBindingRole]?.checksum)) return current;
      return nextSourcePins;
    });
    setHydratedReferencesIdentity(creationReferencesIdentity);
    setHydratedReferenceRoles(roleSlots);
  }, [creationReferencesIdentity, creationReferencesKey, restoreKey, roleSlots]);
  const roleIsAvailable = (role: VideoBindingRole, media: "picture" | "video" | "audio") => {
    const slot = roleSlots.find(item => item.role === role && item.media === media);
    return Boolean(slot && isReady(slot.verification ?? "verified", slot.enabled !== false, allowSimulation));
  };
  const defaultRoleForMedia = (media: "picture" | "video" | "audio"): VideoBindingRole => {
    const preferred: Record<"picture" | "video" | "audio", VideoBindingRole> = { picture: "first_frame", video: "reference_video", audio: "reference_audio" };
    const preferredRole = preferred[media];
    if (roleIsAvailable(preferredRole, media)) return preferredRole;
    const fallback = roleSlots.find((slot) => slot.media === media && slot.enabled !== false && isReady(slot.verification ?? "verified", Boolean(slot.enabled ?? true), allowSimulation));
    return fallback?.role ?? preferredRole;
  };
  const draftPromptBindings = useMemo(() => retainMaterialBindings(prompt, promptBindings), [prompt, promptBindings]);
  const hasSavedPromptBindings = creationArtifactSettings?.material_bindings !== undefined;
  useEffect(() => {
    if (!onCurrentCreationStateChange) return;
    // 新scope/profileの参照を復元した次renderまで、旧bindingsから保存snapshotを作らない。
    if (creationArtifactReferences !== undefined && (hydratedReferencesIdentity !== creationReferencesIdentity || hydratedReferenceRoles !== roleSlots)) return;
    // このformが所有する入力roleは現在の選択で置換する。asset IDだけで
    // mergeすると明示的に外したfirst-frameが保存後に復活してしまう。
    // 新profileが未対応のroleは明示解除ではない。保存pinを維持し、今回のrequestからだけ外す。
    const controlledRoles = new Set(profile ? roleSlots.filter((slot) => slot.enabled !== false && isReady(slot.verification ?? "verified", Boolean(slot.enabled ?? true), allowSimulation)).map((slot) => slot.role) : []);
    const currentBindingRoles = new Set(currentBindings.map((binding) => binding.role));
    const preservedPins = (creationReferencesRef.current ?? []).filter((reference) => {
      // Keep an accepted previz video pin even when the selected profile
      // cannot bind it. Generate is gated separately below.
      if (hasMotionHandoff && reference.source_type === "asset" && reference.role === "reference_video") return true;
      if (reference.source_type !== "asset" || !controlledRoles.has(reference.role)) return true;
      const currentBinding = currentBindings.find((binding) => binding.role === reference.role);
      // Keep the backing Asset half of an App output pair when the immutable
      // OutputVersion is the authoritative binding for this role.
      if (currentBinding?.sourceType === "output_version") return true;
      if (currentBindingRoles.has(reference.role)) return false;
      const asset = allAssets.find((item) => item.assetId === reference.reference_id);
      return !asset || asset.state !== "ready" || !hasAssetChecksum(asset);
    });
    const nextReferences = [...preservedPins];
    currentBindings.forEach((binding) => {
      const sourceType = binding.sourceType ?? (binding.outputVersionId ? "output_version" : "asset");
      const sourceId = binding.sourceId ?? (sourceType === "output_version" ? binding.outputVersionId : binding.assetId);
      if (!sourceId || !binding.sourceChecksum) return;
      const alreadyPinned = preservedPins.some((reference) => reference.source_type === sourceType && reference.reference_id === sourceId && reference.checksum === binding.sourceChecksum && (reference.role === binding.role || (sourceType === "output_version" && reference.role === "source")));
      if (!alreadyPinned) nextReferences.push({ reference_id: sourceId, checksum: binding.sourceChecksum, role: binding.role, source_type: sourceType });
    });
    if (creationArtifactReferences !== undefined) creationReferencesRef.current = nextReferences;
    onCurrentCreationStateChange({
      references: nextReferences,
      settings: { ...settings, ...(verifiedCanvas ? { width: verifiedCanvas.width, height: verifiedCanvas.height, fps: verifiedCanvas.fps, durationMs: Math.round(verifiedCanvas.frameCount * 1000 / verifiedCanvas.fps) } : {}), ...preservedLegacySettings, workflow, workflow_version: workflowVersion, render_profile: renderProfile, generation_model: generationModel, adapter, ...(hasMotionHandoff ? { previs_motion_handoff: motionHandoff } : {}), ...(profileInfo?.localVideoAdapterId ? { local_video_adapter_id: profileInfo.localVideoAdapterId } : {}), ...(draftPromptBindings.length || hasSavedPromptBindings ? { material_bindings: draftPromptBindings } : {}), ...(effectiveRecommendationPresetRefs.length ? { recommendation_preset_refs: effectiveRecommendationPresetRefs, recommendation_switches: recommendationSwitchesSnapshot } : {}), h3_lora: persistedH3LoraValues.length === 1 ? { adapter_id: persistedH3LoraValues[0].adapterId, strength: persistedH3LoraValues[0].strength } : null, ...(persistedH3LoraValues.length > 1 ? { h3_loras: persistedH3LoraValues.map((item) => ({ adapter_id: item.adapterId, strength: item.strength })) } : {}), ...(validLocalLoraValues.length ? { local_loras: validLocalLoraValues.map((item) => ({ adapter_id: item.adapterId, strength: item.strength, stage: item.stage })) } : {}), preset, provider },
    });
  }, [adapter, allAssets, allowSimulation, creationArtifactReferences, creationReferencesIdentity, hydratedReferencesIdentity, hydratedReferenceRoles, preservedLegacySettings, verifiedCanvas, currentBindings, effectiveRecommendationPresetRefs, generationModel, h3Lora, hasMotionHandoff, motionHandoff, model, onCurrentCreationStateChange, persistedH3LoraValues, preset, profile, profileInfo?.localVideoAdapterId, profileInfo?.modelId, draftPromptBindings, hasSavedPromptBindings, provider, recommendationLoraSwitches, recommendationModelPromptEnabled, recommendationModelSettingsEnabled, recommendationSwitchesSnapshot, renderProfile, roleSlots, settings, validLocalLoraValues, workflow, workflowVersion]);
  const generationMode = hasMotionHandoff && motionHandoffBlockReason
    ? "V2V (blocked)"
    : currentBindings.some((binding) => binding.mediaKind === "video" || binding.role === "reference_video")
      ? "V2V"
      : currentBindings.some((binding) => binding.mediaKind === "picture" || binding.role === "first_frame" || binding.role === "last_frame" || binding.role === "reference_picture")
        ? "I2V"
        : "T2V";
  const generationModeDetail = hasMotionHandoff && motionHandoffBlockReason
    ? "The accepted video stays pinned; no fallback request is submitted."
    : generationMode === "V2V"
      ? "Reference video drives the motion transfer"
      : generationMode === "I2V"
        ? "Picture or frame references guide the motion"
        : "Natural language drives the motion";
  const stageDefinitions = useMemo(() => profileInfo?.nativeH3 ? [] : profileInfo?.stages.length ? profileInfo.stages : capabilities?.stages ?? [], [capabilities?.stages, profileInfo?.stages, profileInfo?.nativeH3]);
  const localCfgControl = profileInfo?.localVideoAdapterId ? profileInfo.localSamplingControls?.cfg : undefined;
  const localCfgValue = localCfgControl && typeof settings.cfg === "number" && localCfgControl.values.includes(settings.cfg) ? settings.cfg : localCfgControl?.default;
  const stageSettings = useMemo(() => stageDefinitions.map((stage) => ({ stage: stage.key, enabled: Boolean(settings.stageValues[`${stage.key}.enabled`] ?? true), strength: typeof settings.stageValues[`${stage.key}.strength`] === "number" ? Number(settings.stageValues[`${stage.key}.strength`]) : settings.strength, denoise: typeof settings.stageValues[`${stage.key}.denoise`] === "number" ? Number(settings.stageValues[`${stage.key}.denoise`]) : settings.denoise, seed: typeof settings.stageValues[`${stage.key}.seed`] === "number" ? Number(settings.stageValues[`${stage.key}.seed`]) : settings.seed, namedParameters: stage.settings.map((setting) => ({ name: setting.key, value: settings.stageValues[`${stage.key}.${setting.key}`] ?? setting.value })) })), [stageDefinitions, settings.denoise, settings.seed, settings.stageValues, settings.strength]);

  useEffect(() => {
    let active = true;
    const previousHydration = hydrationIdentityRef.current;
    const hydrationChanged = previousHydration.client !== apiClient || previousHydration.restoreKey !== restoreKey;
    const isRetry = catalogReloadEpoch > 0 && !hydrationChanged;
    hydrationIdentityRef.current = { client: apiClient, restoreKey };
    if (hydrationChanged) allowLateReferenceProfileRef.current = false;
    setRestoreError(undefined);
    // Keep saved controls available while the initial capability/profile
    // catalog arrives. Clear them only for a new client/document identity;
    // otherwise the dedicated restore effect hydrates the same-profile values.
    if (!isRetry && (hydrationChanged || !restoreKey)) {
      hydrationDefaultProfileRef.current = undefined;
      setRestoredArtifactKey(undefined);
      setH3LoraSelections([]);
      setLocalLoraSelections([]);
      setProfile("");
      setGenerationModel("");
    }
    setCapabilities(undefined);
    setCatalogIssue(undefined);
    setAssistantCatalogIssue(false);
    const slowTimer = window.setTimeout(() => { if (active) setCatalogIssue("slow"); }, 10000);
    let assistantTimer: number | undefined;
    // Profiles belong to the API client, not the selected creation document.
    // Keep the last same-client catalog so an immutable plan can hydrate before
    // a refreshed catalog returns; only discard it when the client changes.
    if (previousHydration.client !== apiClient) setProfiles([]);
    void apiClient.listJobs().then((nextJobs) => {
      if (!active) return;
      setJobs(nextJobs); nextJobs[0] && onJobChange?.(nextJobs[0], { origin: "restore" });
    }).catch(() => undefined);
    const capabilityRequest = apiClient.getVideoCapabilities?.() ?? apiClient.getCapabilities();
    void capabilityRequest.then((nextCapabilities) => {
      if (!active) return;
      setCapabilities(nextCapabilities);
      if (!apiClient.getAssistantEnrichedCapabilities) return;
      assistantTimer = window.setTimeout(() => { if (active) setAssistantCatalogIssue(true); }, 10000);
      void apiClient.getAssistantEnrichedCapabilities(nextCapabilities).then((enriched) => {
        if (!active) return;
        if (assistantTimer !== undefined) window.clearTimeout(assistantTimer);
        setAssistantCatalogIssue(false);
        setCapabilities(enriched);
        const firstModel = enriched.models.find((item) => item.provider && isAssistantReady(item, allowSimulation));
        if (!immutablePlanRestore && firstModel && !modelRef.current) { setModel(firstModel.value); setProvider(firstModel.provider ?? ""); }
      }).catch(() => { if (active) { if (assistantTimer !== undefined) window.clearTimeout(assistantTimer); setAssistantCatalogIssue(true); } });
    }).catch(() => undefined);
    void Promise.all([capabilityRequest, apiClient.listProfiles()]).then(([nextCapabilities, nextProfiles]) => {
      if (!active) return;
      window.clearTimeout(slowTimer);
      setCatalogIssue(undefined);
      setProfiles(nextProfiles);
      const savedNow = creationSettingsRef.current;
      const hasSavedDocumentSettings = Boolean(restoreKey && savedNow && Object.keys(savedNow).length > 0);
      const readyProfile = (item: VideoProfile) => isReady(item.verification, item.enabled, allowSimulation);
      const firstProfile = preferredDefaultProfile(nextProfiles.filter(readyProfile)) ?? nextProfiles[0];
      if (firstProfile && (!isRetry || !profileRef.current) && !immutablePlanRestore && !hasSavedDocumentSettings && !motionHandoffRef.current && (!restoreKey || (!restoreSettingsReady && !firstFrameImageReferenceRef.current))) {
        const defaultWorkflow = firstProfile.workflowSelectorId ?? "";
        const defaultWorkflowVersion = firstProfile.workflowVersionId ?? "";
        const defaultRenderProfile = firstProfile.renderProfileId ?? firstProfile.value;
        const defaultGenerationModel = initialGenerationModel(firstProfile);
        const defaultAdapter = firstProfile.adapterId ?? "";
        const defaultPreset = firstProfile.presetId ?? "";
        hydrationDefaultProfileRef.current = { client: apiClient, restoreKey, profile: firstProfile.value, workflow: defaultWorkflow, workflowVersion: defaultWorkflowVersion, renderProfile: defaultRenderProfile, generationModel: defaultGenerationModel, adapter: defaultAdapter, preset: defaultPreset };
        setProfile(firstProfile.value); setSettings({ ...initialSettings(firstProfile), ...(settings.postprocess ? { postprocess: settings.postprocess } : {}) }); setWorkflow(defaultWorkflow); setWorkflowVersion(defaultWorkflowVersion); setRenderProfile(defaultRenderProfile); setGenerationModel(defaultGenerationModel); setAdapter(defaultAdapter); setPreset(defaultPreset);
      }
      const firstWorkflow = nextCapabilities.workflows.find((item) => isReady(item.verification, item.enabled, allowSimulation));
      const firstModel = nextCapabilities.models.find((item) => item.provider && isAssistantReady(item, allowSimulation));
      // Catalog defaults belong to a new draft. A restored immutable plan owns
      // its exact workflow/profile/model controls even if those catalogs arrive late.
      if ((!isRetry || !profileRef.current) && !immutablePlanRestore && !hasSavedDocumentSettings) {
        if (firstWorkflow && !firstProfile?.workflowSelectorId) { setWorkflow(firstWorkflow.value); setWorkflowVersion(firstWorkflow.workflowVersionId ?? ""); setRenderProfile(firstWorkflow.renderProfileId ?? ""); }
      }
      if (!immutablePlanRestore && firstModel && !modelRef.current) {
        setModel(firstModel.value);
        setProvider(firstModel.provider ?? "");
      }
    }).catch(() => { if (active) { window.clearTimeout(slowTimer); setCatalogIssue("failed"); } });
    return () => { active = false; window.clearTimeout(slowTimer); if (assistantTimer !== undefined) window.clearTimeout(assistantTimer); };
    // The load is intentionally keyed to the client; selection changes must
    // not reset the user's in-progress plan.  The callback/state values are
    // only used for the initial hydration closure.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [apiClient, allowSimulation, restoreKey, catalogReloadEpoch]);

  // Prompt revisions are durable shared history, not a local Create-tab
  // cache. Hydrate the plan portion separately so a transient history error
  // never blocks capability/profile hydration or manual operation.
  useEffect(() => {
    let active = true;
    void apiClient.listHistory().then((page) => {
      if (!active) return;
      setHistoryPlans(page.items.filter((item): item is VideoPlan => "prompt" in item && "source" in item));
    }).catch(() => undefined);
    return () => { active = false; };
  }, [apiClient]);

  useEffect(() => { if (plan) setEditedPrompt(plan.prompt); }, [plan]);
  useEffect(() => {
    if (currentPrompt === undefined || currentPrompt === prompt) return;
    setPrompt(currentPrompt);
    // A Project/parent prompt is already the user's final semantic source.
    // Keep it in the final prompt field so consolidated Primary Generate
    // continues to submit the visible final text even if the Assistant
    // instruction changes afterward.
    finalPromptDirtyRef.current = Boolean(currentPrompt.trim());
    requestDirtyRef.current = false;
    // Natural mode uses the request as the planning instruction while the
    // canonical prompt remains the value shown by Current Creation.  Keep
    // both in sync when the shell edits the active artifact.
    if (!plan) setRequest(currentPrompt);
  }, [currentPrompt, plan, prompt]);
  useEffect(() => {
    const activeJobs = jobs.filter((job) => !jobTerminal(job.status));
    if (!activeJobs.length) return;
    const timer = window.setInterval(() => { activeJobs.forEach((job) => { void apiClient.getJob(job.id).then((next) => { setJobs((current) => current.map((item) => item.id === next.id ? next : item)); onJobChange?.(next, { origin: "poll" }); }).catch(() => undefined); }); }, 1200);
    return () => window.clearInterval(timer);
  }, [apiClient, jobs, onJobChange]);

  const changeSetting = <K extends keyof VideoSettings>(key: K, value: VideoSettings[K]) => { controlsEditEpoch.current += 1; setSettings((current) => ({ ...current, [key]: value })); };
  const recommendationSwitches = useMemo<VideoRecommendationSwitches | undefined>(() => effectiveRecommendationPresetRefs.length ? {
    model: { settingsEnabled: recommendationModelSettingsEnabled === true, promptEnabled: recommendationModelPromptEnabled === true },
    loras: Object.fromEntries(Array.from(new Set([...selectedH3Loras.map((item) => item.adapterId), ...selectedLocalLoras.map((item) => item.adapterId)])).map((adapterId) => {
      const current = recommendationLoraSwitches[adapterId] ?? {};
      return [adapterId, { settingsEnabled: current.settingsEnabled === true, promptEnabled: current.promptEnabled === true }];
    })),
  } : undefined, [effectiveRecommendationPresetRefs.length, recommendationLoraSwitches, recommendationModelPromptEnabled, recommendationModelSettingsEnabled, selectedH3Loras, selectedLocalLoras]);
  const savedRefmodId = String(settings.stageValues["feihou.saved_refmod_id"] ?? "");
  const savedRefmodRevision = Number(settings.stageValues["feihou.saved_refmod_revision"]);
  const savedRefmodSha256 = String(settings.stageValues["feihou.saved_refmod_sha256"] ?? "");
  const savedRefmodSourceChecksum = String(settings.stageValues["feihou.saved_refmod_source_checksum"] ?? "");
  const savedRefmodPin = savedRefmodId ? { refmodId: savedRefmodId, revision: savedRefmodRevision, sha256: savedRefmodSha256, sourceChecksum: savedRefmodSourceChecksum } : undefined;
  useEffect(() => { shareEpoch.current += 1; setShareJson(""); setShareMessage(""); setShareBusy(false); }, [savedRefmodId, savedRefmodRevision, savedRefmodSha256, savedRefmodSourceChecksum, shareConnectionId, apiClient]);
  const selectedSavedRefmod = savedRefmods.find(item => item.refmodId === savedRefmodPin?.refmodId && item.revision === savedRefmodPin.revision && item.sha256 === savedRefmodPin.sha256 && item.sourceChecksum === savedRefmodPin.sourceChecksum);
  const unavailableRefmodValue = "__unavailable_refmod__";
  const savedRefmodValue = savedRefmodId && !selectedSavedRefmod ? unavailableRefmodValue : savedRefmodId;
  const savedRefmodLabels = savedRefmods.map(item => {
    const source = readyAssets.find(asset => asset.mediaType === "picture" && asset.assetId === item.sourceAssetId && asset.checksum === item.sourceChecksum);
    return { id: item.refmodId, label: `${source?.label || item.label} · ${item.variant === "compressed" ? "Compressed" : "Full"}` };
  });
  const savedRefmodLabel = (item: VideoSavedRefmod) => {
    const label = savedRefmodLabels.find(entry => entry.id === item.refmodId)?.label ?? item.label;
    return savedRefmodLabels.some(entry => entry.id !== item.refmodId && entry.label === label) ? `${label} · ${item.refmodId.slice(-8)}` : label;
  };
  const setSavedRefmod = (id: string) => { const item = savedRefmods.find(entry => entry.refmodId === id); setSettings(current => ({ ...current, stageValues: { ...current.stageValues, "feihou.saved_refmod_id": item?.refmodId ?? "", "feihou.saved_refmod_revision": item?.revision ?? 0, "feihou.saved_refmod_sha256": item?.sha256 ?? "", "feihou.saved_refmod_source_checksum": item?.sourceChecksum ?? "" } })); };
  const input: VideoPlanInput = { savedRefmod: savedRefmodPin, creationArtifactPin: creationArtifactId?.startsWith("pdr_") && creationArtifactRevisionId && creationArtifactRevisionChecksum ? { artifactId: creationArtifactId, revisionId: creationArtifactRevisionId, revisionChecksum: creationArtifactRevisionChecksum } : undefined, nativeH3: profileInfo?.nativeH3, feihou: profileInfo?.feihou, namedParameters: profileInfo?.feihou ? [...([ ["steps", 8], ["split_step", 4], ["sampler", "euler"], ["scheduler", "beta"], ["upscale_by", 2] ] as const).map(([name, fallback]) => ({ name, value: settings.stageValues[`feihou.${name}`] ?? fallback })), ...(settings.stageValues["feihou.inline_refmod"] === true ? [{ name: "inline_refmod", value: true }] : [])] : undefined, h3Turbo: profileInfo?.generationMethod === "h3_turbo", h3VideoVae: profileInfo?.videoVaeId === "seamless_anime" ? "seamless_anime" : undefined, source: mode, request: mode === "natural" ? request : undefined, prompt: mode === "natural" ? prompt : editedPrompt || prompt, workflow: workflow || profileInfo?.workflowSelectorId || "", workflowVersion: workflowVersion || profileInfo?.workflowVersionId, renderProfile: renderProfile || profileInfo?.renderProfileId || profile, generationModel, model: model || "", adapter: adapter || profileInfo?.adapterId, h3Lora, h3Loras, localVideoAdapterId: profileInfo?.localVideoAdapterId, localLoras: validLocalLoraValues.length ? validLocalLoraValues : null, recommendationPresetRefs: effectiveRecommendationPresetRefs, recommendationSwitches, preset: preset || profileInfo?.presetId, profile, settings: samplingSettingsForProfile(settings, profileInfo), bindings: currentBindings, materialBindings: mode === "natural" ? retainMaterialBindings(request, requestBindings) : retainMaterialBindings(editedPrompt || prompt, promptBindings), stageSettings, provider, externalEgressApproved: assistantRequiresEgress ? externalEgressApproved : false, maxCostMicros: assistantRequiresEgress && externalEgressApproved ? assistantCostBudget : undefined, fewShot: mode === "natural" ? "video-general-v1" : undefined, outputFormat: "video-plan-v1", versionRefs: capabilities?.versionRefs };
  const naturalAssistantReady = Boolean(
    (input.versionRefs || (allowSimulation && simulation))
    && selectedAssistantReady
    && (!assistantRequiresEgress || externalEgressApproved),
  );
  const primarySurfaceGenerate = consolidatedPrimary || mediaFirst;
  const generatePromptValue = primarySurfaceGenerate ? prompt : (mode === "natural" ? request : prompt);
  const generatePromptReady = Boolean(generatePromptValue.trim());
  const generateRequiresAssistant = mode === "natural" && !primarySurfaceGenerate && !naturalAssistantReady;
  const capabilitiesLoaded = capabilities !== undefined;
  const missingRequiredRole = roleSlots.find(slot => slot.required && slot.enabled !== false && !currentBindings.some(binding => binding.role === slot.role));
  const postprocess = settings.postprocess ?? DEFAULT_VIDEO_POSTPROCESS;
  const postprocessErrors = validateVideoPostProcessSettings(postprocess);
  const postprocessEnabled = postprocess.frame_interpolation || postprocess.upscale;
  const postprocessUnavailable = postprocessEnabled && Boolean(profileInfo) && profileInfo?.postprocessAvailable !== true;
  const postprocessError = postprocessErrors.target_fps ?? postprocessErrors.scale
    ?? (postprocessUnavailable ? "このprofileでは動画後処理を利用できません。local FFmpeg/ffprobe対応profileを選択してください。" : undefined);
  const frameCount = Math.round(settings.durationMs * 24 / 1000);
  const feihouSteps = Number(settings.stageValues["feihou.steps"] ?? 8);
  const feihouSplit = Number(settings.stageValues["feihou.split_step"] ?? 4);
  const feihouUpscale = Number(settings.stageValues["feihou.upscale_by"] ?? 2);
  const feihouFrameAndReference = currentBindings.some(binding => binding.role === "first_frame" || binding.role === "last_frame") && currentBindings.some(binding => /^reference_(picture|video|audio)_/.test(binding.role));
  const feihouSampler = String(settings.stageValues["feihou.sampler"] ?? "euler");
  const feihouScheduler = String(settings.stageValues["feihou.scheduler"] ?? "beta");
  const inlineRefmod = settings.stageValues["feihou.inline_refmod"] === true;
  const nativeH3SettingsError = savedRefmodPin && (!profileInfo?.feihou || !profileInfo.feihouSavedRefmodAvailable)
    ? "Saved RefMod is unavailable for this profile. Clear it or select a compatible FeiHou profile."
    : savedRefmodPin && savedRefmodsStatus !== "ready"
    ? "Saved RefMod catalog is unavailable. Retry after it becomes available."
    : savedRefmodPin && !selectedSavedRefmod
    ? "The saved RefMod revision is unavailable or has changed. Select another RefMod or clear it."
    : savedRefmodPin && inlineRefmod
    ? "Saved and inline RefMod cannot be used together."
    : savedRefmodPin && currentBindings.length > 0
    ? "Saved RefMod cannot be combined with reference media or First / Last frames."
    : profileInfo?.feihou && inlineRefmod && !profileInfo.feihouInlineRefmodAvailable
    ? "Inline Full RefMod is unavailable for this profile. Turn it off or select a compatible profile."
    : profileInfo?.feihou && inlineRefmod && (currentBindings.length !== 1 || currentBindings[0]?.role !== "reference_picture_1" || currentBindings[0]?.mediaKind !== "picture")
    ? "Inline Full RefMod requires exactly one Picture 1 image and no other reference media."
    : profileInfo?.feihou && (!profileInfo.feihouSamplerOptions?.includes(feihouSampler) || !profileInfo.feihouSchedulerOptions?.includes(feihouScheduler))
    ? "FeiHou sampler or scheduler is unavailable in the current runtime."
    : profileInfo?.feihou && (settings.fps !== 24 || !settings.width || !settings.height || settings.width < 32 || settings.height < 32 || settings.width % 32 !== 0 || settings.height % 32 !== 0)
    ? "FeiHou requires 24 fps and base width and height in multiples of 32."
    : profileInfo?.feihou && (settings.durationMs < 200 || settings.durationMs > 30000 || !Number.isFinite(settings.durationMs))
    ? "FeiHou duration must be between 0.2 and 30 seconds."
    : profileInfo?.feihou && (!Number.isInteger(feihouSteps) || feihouSteps < 2 || feihouSteps > 200 || !Number.isInteger(feihouSplit) || feihouSplit < 1 || feihouSplit >= feihouSteps || !Number.isFinite(feihouUpscale) || feihouUpscale < 1 || feihouUpscale > 4)
    ? "FeiHou requires 2–200 steps, a split between 1 and steps − 1, and upscale between 1 and 4."
    : profileInfo?.feihou && feihouFrameAndReference
    ? "FeiHou First / Last frames cannot be combined with reference media."
    : profileInfo?.generationMethod === "h3_turbo" && ![4, 6, 8].includes(settings.turboSteps ?? 6)
    ? "Turbo steps must be 4, 6 or 8."
    : profileInfo?.nativeH3 && settings.denoise !== 1
    ? "This saved H3 Denoise is unsupported. Native H3 starts from an empty latent and requires Denoise 1.0 for a new video."
    : profileInfo?.nativeH3 && !profileInfo.feihou && (settings.fps !== 24 || frameCount < 5 || frameCount % 17 !== 5 || Math.abs(settings.durationMs - Math.round(frameCount * 1000 / 24)) > 0.5)
    ? "H3 uses 24 fps and 17k+5 frames. Enter an exact duration, such as 1625 ms (39 frames) or 5167 ms (124 frames)."
    : undefined;
  const localFrameValue = settings.durationMs * settings.fps / 1000;
  const localShapeError = profileInfo?.localVideoAdapterId && profileInfo.widthMultiple && profileInfo.heightMultiple && profileInfo.frameMultiple
    && (settings.width == null || settings.height == null || settings.width % profileInfo.widthMultiple !== 0 || settings.height % profileInfo.heightMultiple !== 0 || !Number.isInteger(localFrameValue) || (localFrameValue - (profileInfo.frameRemainder ?? 0)) % profileInfo.frameMultiple !== 0)
    ? `Local Video requires ${profileInfo.widthMultiple}×${profileInfo.heightMultiple} dimensions and ${profileInfo.frameMultiple}k+${profileInfo.frameRemainder ?? 0} frames; adjust the saved settings.`
    : undefined;
  const canPrimaryGenerate = !restorationPending && !restoreError && !motionHandoffBlockReason && !nativeH3SettingsError && !localShapeError && !postprocessError && capabilitiesLoaded && !busy && generatePromptReady && workflowSelectionReady && !generateRequiresAssistant && !missingRequiredRole;
  const primaryGenerateReason = (restorationPending ? "Loading saved video settings." : restoreError) ?? motionHandoffBlockReason ?? canvasBlockReason ?? nativeH3SettingsError ?? localShapeError ?? (!capabilitiesLoaded && (error || catalogIssue === "failed")
    ? "Video capability evidence is unavailable; generation stays blocked until a verified workflow is ready."
    : !capabilitiesLoaded
      ? "Checking video generation readiness."
      : busy
        ? "Video generation is already being prepared."
        : !generatePromptReady
          ? "Enter a video prompt before generating."
          : missingRequiredRole
            ? `${missingRequiredRole.label} is required for the selected video workflow.`
          : postprocessError
            ? postprocessError
          : !h3LoraValid
            ? "H3 LoRA strength must be a number from 0 to 2."
          : !workflowSelectionReady
            ? "A verified workflow, version, render profile, and model are required for video generation."
            : generateRequiresAssistant
              ? "Pinned video assistant instructions are unavailable; natural planning is unavailable."
              : "Video generation is not ready yet.");
  const primaryGenerateState = useMemo<PrimaryGenerateState>(() => ({
    ready: canPrimaryGenerate,
    reason: canPrimaryGenerate ? undefined : primaryGenerateReason,
    artifactId: creationArtifactId,
    revisionId: creationArtifactRevisionId,
    revisionChecksum: creationArtifactRevisionChecksum,
  }), [canPrimaryGenerate, creationArtifactId, creationArtifactRevisionChecksum, creationArtifactRevisionId, primaryGenerateReason]);
  useLayoutEffect(() => {
    primaryGenerateStateChangeRef.current?.(primaryGenerateState);
    return () => {
      primaryGenerateStateChangeRef.current?.({
        ready: false,
        reason: "Video generation readiness is reloading.",
        artifactId: creationArtifactId,
        revisionId: creationArtifactRevisionId,
        revisionChecksum: creationArtifactRevisionChecksum,
      });
    };
  }, [creationArtifactId, creationArtifactRevisionChecksum, creationArtifactRevisionId, primaryGenerateState]);
  // Assistantの指示文は生成条件に含めず、実行に使う選択・設定だけを比較する。
  const canonicalGenerationPrompt = currentPrompt ?? prompt;
  const canonicalGenerationSource: VideoMode = mode;
  const generationControlsFor = (finalPrompt: string, source: VideoMode) => JSON.stringify({ source, finalPrompt, creationArtifactPin: input.creationArtifactPin, savedRefmod: input.savedRefmod, h3VideoVae: input.h3VideoVae, h3Turbo: input.h3Turbo, workflow: input.workflow, workflowVersion: input.workflowVersion, renderProfile: input.renderProfile, generationModel: input.generationModel, model: input.model, profile: input.profile, adapter: input.adapter, h3Lora: input.h3Lora, h3Loras: input.h3Loras, localVideoAdapterId: input.localVideoAdapterId, localLoras: input.localLoras, recommendationPresetRefs: input.recommendationPresetRefs, recommendationSwitches: input.recommendationSwitches, preset: input.preset, settings: input.settings, bindings: input.bindings, materialBindings: input.materialBindings, stageSettings: input.stageSettings, namedParameters: input.namedParameters });
  const generationControls = generationControlsFor(canonicalGenerationPrompt, canonicalGenerationSource);
  const generationControlsRef = useRef(generationControls);
  generationControlsRef.current = generationControls;
  const queueTransactionRef = useRef<{ planId: string; artifactId?: string; restoreKey?: string; controls: string; saveTransitionToken?: VideoSaveTransitionToken; invalidated: boolean }>();
  const beginQueueTransaction = (planId: string) => {
    queueTransactionRef.current = { planId, artifactId: restoreArtifactIdRef.current, restoreKey: restoreKeyRef.current, controls: generationControlsRef.current, saveTransitionToken: videoSaveTransitionTokenRef.current, invalidated: false };
  };
  useLayoutEffect(() => {
    const transaction = queueTransactionRef.current;
    if (transaction && (transaction.artifactId !== restoreArtifactId || transaction.restoreKey !== restoreKey || transaction.controls !== generationControls)) transaction.invalidated = true;
  }, [generationControls, restoreArtifactId, restoreKey]);
  const sameSaveTransition = (left?: VideoSaveTransitionToken, right?: VideoSaveTransitionToken) => left === undefined && right === undefined || Boolean(left && right
    && left.artifactId === right.artifactId
    && left.previousRevisionId === right.previousRevisionId
    && left.previousRevisionChecksum === right.previousRevisionChecksum
    && left.nextRevisionId === right.nextRevisionId
    && left.nextRevisionChecksum === right.nextRevisionChecksum
    && left.saveEpoch === right.saveEpoch
    && left.expectedRestoreKey === right.expectedRestoreKey
    && left.expectedRestoreEpoch === right.expectedRestoreEpoch);
  type VideoExecutionContext = {
    planId?: string;
    previewId?: string;
    applicationId?: string;
    artifactId?: string;
    restoreKey?: string;
    restoreEpoch: number;
    restoredArtifactKey?: string;
    controls: string;
    saveTransitionToken?: VideoSaveTransitionToken;
  };
  const captureExecutionContext = (overrides: Partial<VideoExecutionContext> = {}): VideoExecutionContext => ({
    planId: planRef.current?.id,
    previewId: previewRef.current?.id,
    applicationId: applicationRef.current?.id,
    artifactId: restoreArtifactIdRef.current,
    restoreKey: restoreKeyRef.current,
    restoreEpoch: creationArtifactRestoreEpochRef.current,
    restoredArtifactKey: restoredArtifactKeyRef.current,
    controls: generationControlsRef.current,
    saveTransitionToken: videoSaveTransitionTokenRef.current,
    ...overrides,
  });
  const executionContextMatches = (context: VideoExecutionContext, checks: { plan?: boolean; preview?: boolean; application?: boolean } = {}) => {
    if (context.controls !== generationControlsRef.current
      || context.artifactId !== restoreArtifactIdRef.current
      || context.restoreKey !== restoreKeyRef.current
      || context.restoreEpoch !== creationArtifactRestoreEpochRef.current
      || context.restoredArtifactKey !== restoredArtifactKeyRef.current
      || !sameSaveTransition(context.saveTransitionToken, videoSaveTransitionTokenRef.current)) return false;
    if (checks.plan && context.planId !== planRef.current?.id) return false;
    if (checks.preview && context.previewId !== previewRef.current?.id) return false;
    if (checks.application && context.applicationId !== applicationRef.current?.id) return false;
    return true;
  };
  const userStartJobIdsRef = useRef(new Set<string>());
  const notifyUserStartOnce = (job: VideoJob | undefined) => {
    if (!job || userStartJobIdsRef.current.has(job.id)) return;
    userStartJobIdsRef.current.add(job.id);
    onJobChange?.(job, { origin: "user-start" });
  };
  useEffect(() => {
    if (appliedControlsDigestRef.current !== undefined && appliedControlsDigestRef.current !== generationControls) {
      appliedControlsDigestRef.current = undefined;
      setPreview(undefined);
      setApplication(undefined);
      setNotice("Video controls changed; review and apply the current settings again.");
    }
  }, [generationControls]);

  const preparePlanInFlightRef = useRef(false);
  const preparePlan = async ({ queue = false }: { queue?: boolean } = {}) => {
    if (busy || preparePlanInFlightRef.current) return;
    preparePlanInFlightRef.current = true;
    try {
    if (postprocessError) { setError(postprocessError); return; }
    if (queue && !prompt.trim()) { setError("Enter a video prompt before generating."); return; }
    // Primaryでは表示中の最終promptが実行正本。下の一致判定で既存の
    // Assistant planを使える場合を除き、manual typed-plan境界へ進む。
    // Assistant指示によってGenerate時のpromptを再生成しない。
    const primaryFinalPrompt = queue && prompt.trim() ? prompt.trim() : "";
    const effectiveMode: VideoMode = primaryFinalPrompt ? "manual" : mode;
    const effectiveInput: VideoPlanInput = effectiveMode === "manual"
      ? { ...input, source: "manual", request: undefined, prompt: primaryFinalPrompt || editedPrompt.trim() || input.prompt.trim(), materialBindings: retainMaterialBindings(primaryFinalPrompt || editedPrompt.trim() || input.prompt.trim(), promptBindings), fewShot: undefined, versionRefs: undefined }
      : input;
    if ((effectiveMode === "natural" ? request : effectiveInput.prompt).trim() === "") { setError("Enter a video prompt before generating."); return; }
    if (motionHandoffBlockReason) { setError(motionHandoffBlockReason); return; }
    const missingRole = missingRequiredRole;
    if (missingRole) { setError(`${missingRole.label} is required for the selected video workflow.`); return; }
    if (restorationPending || restoreError) { setError(restoreError ?? "Loading saved video settings."); return; }
    if (videoSaveTransitionToken && (!sameSaveTransition(videoSaveTransitionToken, videoSaveTransitionTokenRef.current)
      || videoSaveTransitionToken.artifactId !== restoreArtifactIdRef.current
      || videoSaveTransitionToken.nextRevisionId !== creationArtifactRevisionIdRef.current
      || videoSaveTransitionToken.nextRevisionChecksum !== creationArtifactRevisionChecksumRef.current
      || videoSaveTransitionToken.expectedRestoreEpoch !== creationArtifactRestoreEpochRef.current
      || videoSaveTransitionToken.expectedRestoreKey !== restoreKeyRef.current
      || restoredArtifactKeyRef.current !== restoreKeyRef.current)) {
      setError("The saved video revision is still hydrating. Review the current revision before generating.");
      return;
    }
    if (canvasBlockReason) { setError(canvasBlockReason); return; }
    if (nativeH3SettingsError) { setError(nativeH3SettingsError); return; }
    if (localShapeError) { setError(localShapeError); return; }
    if (!h3LoraValid) { setError("H3 LoRA strength must be a number from 0 to 2."); return; }
    if (!localLoraValid) { setError("Local Wan LoRA stage and strength are invalid."); return; }
    if (!workflowSelectionReady) { setError("A verified workflow, version, render profile, and model are required for video generation."); return; }
    // 未編集のAssistant成果は同じtyped planをqueueし、来歴を維持する。
    // 設定や最終promptが変わった場合は、下の既存manual境界で新規planを作る。
    if (queue && plan?.source === "natural" && plan.promptProvenance
      && plan.prompt.trim() === primaryFinalPrompt
      && generatedPromptBaselineRef.current?.planId === plan.id
      && generatedPromptBaselineRef.current.controls === generationControls) {
      beginQueueTransaction(plan.id);
      await queueVideo(plan);
      return;
    }
    if (effectiveMode === "natural" && !naturalAssistantReady) {
      setError(assistantRequiresEgress && !externalEgressApproved
        ? "Approve external Prompt LLM access for this turn before updating the video prompt."
        : "Select an available Prompt LLM with pinned video assistant instructions.");
      return;
    }
    if (effectiveMode === "natural" && plan && (plan.source === "natural" || Boolean(plan.promptProvenance))) {
      const provenance = plan.promptProvenance;
      const currentProvider = provider || (allowSimulation ? plan.provider ?? "" : "");
      const currentModel = model || (allowSimulation ? plan.model : "");
      if (!provenance || !hasSha256(plan.planChecksum) || !hasSha256(provenance.outputChecksum) || !provenance.promptRevisionId || !capabilities?.versionRefs || !currentProvider || !currentModel) {
        // An existing current prompt must never fall back to the initial
        // natural endpoint with an empty prompt.  Missing lineage is a
        // server-owned recovery problem, so fail closed and let the user
        // refresh history instead of silently replacing the revision.
        setError("The current video prompt has incomplete Assistant lineage; refresh history before requesting another edit.");
        return;
      }
      const reused = await reusePlan(plan, request);
      if (queue && reused) { beginQueueTransaction(reused.id); await queueVideo(reused); }
      return;
    }
    const epoch = ++planEpochRef.current;
    const requestedMode = effectiveMode;
    const requestedNaturalPrompt = request;
    const requestedManualPrompt = prompt;
    setBusy(true); setError(undefined); setNotice(undefined); setPreview(undefined); setApplication(undefined);
    try {
      if (effectiveMode === "natural") {
        // The initial natural endpoint owns creation from natural_request and
        // rejects a prompt field. Existing revisions use the explicit /reuse
        // boundary above, where the server restores the current prompt by
        // provenance and CAS.
        const generated = await apiClient.createNaturalPlan(effectiveInput);
        let nextPlan: VideoPlan | undefined;
        if (generated.planId) nextPlan = await apiClient.getPlan(generated.planId);
        // Prompt generation may be asynchronous on a production provider.
        // Resolve its typed plan briefly in-place instead of asking the user
        // to retry or exposing the old intermediate planning state.
        for (let attempt = 0; !nextPlan && attempt < 4; attempt += 1) {
          if (attempt > 0) await new Promise((resolve) => setTimeout(resolve, 180));
          if (epoch !== planEpochRef.current || requestedMode !== effectiveMode || requestedNaturalPrompt !== request || requestedManualPrompt !== prompt) return;
          const nextJobs = await apiClient.listJobs();
          setJobs(nextJobs);
          const job = nextJobs.find((item) => item.id === generated.jobId);
          if (job?.planId) nextPlan = await apiClient.getPlan(job.planId);
        }
        if (!nextPlan) throw new Error("The video assistant did not return a plan yet.");
        if (epoch !== planEpochRef.current || requestedMode !== effectiveMode || requestedNaturalPrompt !== request || requestedManualPrompt !== prompt) return;
        generatedPromptBaselineRef.current = { planId: nextPlan.id, controls: generationControlsFor(nextPlan.prompt, "natural") };
        setPlan(nextPlan); setPrompt(nextPlan.prompt); finalPromptDirtyRef.current = false; requestDirtyRef.current = false; setEditedPrompt(nextPlan.prompt); onCurrentPromptChange?.(nextPlan.prompt); onAssistantArtifactChange?.(nextPlan.id, "video"); setHistoryPlans((current) => [nextPlan, ...current.filter((item) => item.id !== nextPlan.id)]); if (!queue) setNotice(consolidatedPrimary ? "Assistant updated the final prompt. Generate when ready." : "Natural-language video plan ready for review");
        if (queue) { beginQueueTransaction(nextPlan.id); await queueVideo(nextPlan); }
      } else {
        const nextPlan = await apiClient.createManualPlan(effectiveInput);
        if (epoch !== planEpochRef.current || requestedMode !== effectiveMode || requestedNaturalPrompt !== request || requestedManualPrompt !== prompt) return;
        // @素材を展開した plan では editor に入力どおりの @handle を残す。展開文で置き換えると
        // binding が外れ、生成 control の digest も変わって queue が黙って中断していた。
        const shownPrompt = nextPlan.materialExpanded ? prompt : nextPlan.prompt;
        setPlan(nextPlan); setPrompt(shownPrompt); finalPromptDirtyRef.current = false; requestDirtyRef.current = false; setEditedPrompt(shownPrompt); onCurrentPromptChange?.(shownPrompt); onAssistantArtifactChange?.(nextPlan.id, "video"); setHistoryPlans((current) => [nextPlan, ...current.filter((item) => item.id !== nextPlan.id)]); if (!queue) setNotice(consolidatedPrimary ? "Final prompt updated. Generate when ready." : "Manual video plan ready for review");
        if (queue) { beginQueueTransaction(nextPlan.id); await queueVideo(nextPlan); }
      }
    } catch (reason) { if (epoch === planEpochRef.current) setError(reason instanceof StudioApiError && reason.code === "invalid_request" ? reason.message : "Video plan could not be prepared. Check capability evidence and try again."); } finally { if (epoch === planEpochRef.current) setBusy(false); }
    } finally {
      preparePlanInFlightRef.current = false;
    }
  };
  async function queueVideo(resolvedPlan: VideoPlan) {
    let epoch = planEpochRef.current;
    const controlsAtStart = generationControlsRef.current;
    const queueIsCurrent = () => {
      if (controlsAtStart !== generationControlsRef.current) return false;
      const transaction = queueTransactionRef.current;
      if (epoch !== planEpochRef.current || !transaction || transaction.invalidated || transaction.planId !== resolvedPlan.id || transaction.controls !== generationControlsRef.current || transaction.artifactId !== restoreArtifactIdRef.current || transaction.restoreKey !== restoreKeyRef.current || restoredArtifactKeyRef.current !== restoreKeyRef.current) return false;
      return sameSaveTransition(transaction.saveTransitionToken, videoSaveTransitionTokenRef.current);
    };
    setBusy(true); setError(undefined); setNotice(undefined);
    try {
      // The review-oriented endpoints remain the durable server contract.  In
      // Primary they are an internal transaction: resolve the typed plan,
      // validate it, pin the workflow proposal, then queue one shared Run.
      const nextPreview = await apiClient.previewPlan(resolvedPlan.id, { expectedPlanChecksum: resolvedPlan.planChecksum });
      if (!queueIsCurrent()) return;
      if (controlsAtStart !== generationControlsRef.current) { setPreview(undefined); setApplication(undefined); setNotice("Video controls changed while preparing; review and apply again."); return; }
      setPreview(nextPreview);
      const validationChecks = nextPreview.checks ?? [];
      if (nextPreview.status !== "valid" || validationChecks.some((check) => !check.ok)) {
        const failed = validationChecks.find((check) => !check.ok);
        throw new Error(failed ? `${failed.label}: ${failed.detail}` : "Video validation failed for the selected capability.");
      }
      const nextApplication = await apiClient.applyPreview(nextPreview.id, { expectedPreviewChecksum: nextPreview.previewChecksum });
      if (!queueIsCurrent()) return;
      if (controlsAtStart !== generationControlsRef.current) { setPreview(undefined); setApplication(undefined); setNotice("Video controls changed while applying; review and apply again."); return; }
      setApplication(nextApplication);
      appliedControlsDigestRef.current = generationControlsRef.current;
      if (nextApplication.status !== "awaiting_confirmation") throw new Error("The verified workflow proposal is not ready to run.");
      if (controlsAtStart !== generationControlsRef.current) { setPreview(undefined); setApplication(undefined); setNotice("Video controls changed before confirmation; review and apply again."); return; }
      const next = await apiClient.confirmApplication(nextApplication.id, { proposalChecksum: nextApplication.proposalChecksum });
      if (!queueIsCurrent()) {
        // POST後に選択が変わっても、既に作成したRunはAppのQueueへ通知する。
        // 選択中のformへ旧plan/applicationを戻さない。
        if ("progress" in next) notifyUserStartOnce(next);
        return;
      }
      let queuedJob: VideoJob | undefined;
      if ("progress" in next) {
        const confirmed = { ...nextApplication, status: "confirmed" as const, runId: next.id };
        setApplication(confirmed);
        queuedJob = next;
      } else {
        setApplication(next);
        if (next.runId) {
          const linked = await apiClient.getJob(next.runId).catch(() => undefined);
          if (linked) queuedJob = linked;
        }
      }
      let nextJobs: VideoJob[] = [];
      try { nextJobs = await apiClient.listJobs(); } catch { /* The Run is already queued; history can refresh independently. */ }
      const linked = queuedJob ?? ("progress" in next ? next : nextJobs.find((job) => job.id === next.runId));
      setJobs((current) => {
        const merged = [...nextJobs];
        if (linked && !merged.some((job) => job.id === linked.id)) merged.unshift(linked);
        return merged.length ? merged : linked ? [linked, ...current.filter((job) => job.id !== linked.id)] : current;
      });
      notifyUserStartOnce(linked);
      if (queueIsCurrent()) setNotice("Video queued · Run added to Activity");
    } catch (reason) {
      if (queueIsCurrent()) setError(reason instanceof Error ? reason.message : "Video generation could not be queued.");
    } finally {
      if (queueTransactionRef.current?.planId === resolvedPlan.id) queueTransactionRef.current = undefined;
      if (epoch === planEpochRef.current) setBusy(false);
    }
  }
  if (primaryGenerateRef) primaryGenerateRef.current = () => preparePlan({ queue: consolidatedPrimary || mediaFirst });
  const showInspectorSection = (section: "model" | "inputs" | "settings" | "advanced") => !mediaFirst || mediaInspectorTab === section;

  const createPreview = async () => {
    const currentPlan = planRef.current;
    if (!currentPlan || busy) return;
    const context = captureExecutionContext({ planId: currentPlan.id, previewId: previewRef.current?.id, applicationId: applicationRef.current?.id });
    const operationId = beginBusyOperation();
    setError(undefined);
    try {
      const next = await apiClient.previewPlan(currentPlan.id, { expectedPlanChecksum: currentPlan.planChecksum });
      if (next.planId !== currentPlan.id || !executionContextMatches(context, { plan: true, preview: true, application: true })) {
        endBusyOperation(operationId);
        setNotice("The video plan changed while the preview was loading. Review the current plan again.");
        return;
      }
      setPreview(next);
      setEditedPrompt(next.prompt || currentPlan.prompt);
      setNotice("Preview validated; edit before applying if needed");
    } catch {
      if (executionContextMatches(context, { plan: true, preview: true, application: true })) setError("Video prompt preview is unavailable yet.");
      else endBusyOperation(operationId);
    } finally {
      endBusyOperation(operationId);
    }
  };

  const saveEditedPlan = async () => {
    if (!editedPrompt.trim() || busy) return;
    const epoch = ++planEpochRef.current;
    const requestedEditedPrompt = editedPrompt;
    setBusy(true); setError(undefined);
    try { const next = await apiClient.createManualPlan({ ...input, source: "manual", prompt: editedPrompt, materialBindings: retainMaterialBindings(editedPrompt, promptBindings) }); if (epoch !== planEpochRef.current || requestedEditedPrompt !== editedPrompt) return; setPlan(next); onAssistantArtifactChange?.(next.id, "video"); setPreview(undefined); setApplication(undefined); setEditing(false); setNotice("Edited prompt saved as a new immutable plan"); } catch { if (epoch === planEpochRef.current) setError("The edited prompt could not be saved."); } finally { if (epoch === planEpochRef.current) setBusy(false); }
  };

  const apply = async () => {
    const currentPreview = previewRef.current;
    const currentPlan = planRef.current;
    if (!currentPlan || !currentPreview || currentPreview.status !== "valid" || busy) return;
    if (currentPreview.planId !== currentPlan.id) {
      setPreview(undefined); setApplication(undefined); setNotice("The preview belongs to an older video plan. Preview the current plan again.");
      return;
    }
    const context = captureExecutionContext({ planId: currentPlan.id, previewId: currentPreview.id, applicationId: applicationRef.current?.id });
    const operationId = beginBusyOperation();
    setError(undefined);
    try {
      const next = await apiClient.applyPreview(currentPreview.id, { expectedPreviewChecksum: currentPreview.previewChecksum });
      if (!executionContextMatches(context, { plan: true, preview: true, application: true })) {
        setPreview(undefined); setApplication(undefined); setNotice("Video controls changed while applying; review and apply again."); return;
      }
      setApplication(next);
      appliedControlsDigestRef.current = context.controls;
      setNotice("Workflow proposal ready; confirm to create a Run");
    } catch { setError("The workflow proposal could not be applied."); } finally { endBusyOperation(operationId); }
  };

  const confirm = async () => {
    const currentApplication = applicationRef.current;
    if (!currentApplication || currentApplication.status !== "awaiting_confirmation" || !canRun || busy) return;
    if (currentApplication.planId !== planRef.current?.id || previewRef.current?.planId !== planRef.current?.id) {
      setApplication(undefined); setPreview(undefined); setError("The workflow proposal belongs to an older video plan. Review the current plan again.");
      return;
    }
    if (appliedControlsDigestRef.current !== generationControlsRef.current) {
      setApplication(undefined);
      setPreview(undefined);
      setError("Video controls changed after Apply. Review and apply the current settings again.");
      return;
    }
    const context = captureExecutionContext({ planId: planRef.current?.id, previewId: previewRef.current?.id, applicationId: currentApplication.id });
    const operationId = beginBusyOperation();
    setError(undefined);
    try {
      const next = await apiClient.confirmApplication(currentApplication.id, { proposalChecksum: currentApplication.proposalChecksum });
      if ("progress" in next) {
        notifyUserStartOnce(next);
        if (next.planId && next.planId !== context.planId) return;
        if (!executionContextMatches(context, { plan: true, preview: true, application: true })) return;
        setApplication((current) => current ? { ...current, status: "confirmed", runId: next.id } : current);
      } else {
        if (next.planId !== context.planId) return;
        if (!executionContextMatches(context, { plan: true, preview: true, application: true })) return;
        setApplication(next);
      }
      let nextJobs: VideoJob[] = [];
      let linkedJob: VideoJob | undefined = "progress" in next ? next : undefined;
      try {
        nextJobs = await apiClient.listJobs();
      } catch {
        // If the confirmation response only carries a run id, recover the
        // exact job once so the host still receives one user-start event.
        if (!linkedJob && !("progress" in next) && next.runId) linkedJob = await apiClient.getJob(next.runId).catch(() => undefined);
      }
      if (!executionContextMatches(context, { plan: true, preview: true, application: true })) return;
      setJobs(nextJobs);
      const linked = linkedJob ?? (!("progress" in next) ? nextJobs.find((job) => job.id === next.runId) : undefined);
      if (linked) notifyUserStartOnce(linked);
      setNotice("Confirmed; shared video Run added to Activity");
    } catch { setError("The video Run could not be confirmed. No raw workflow was changed."); } finally { endBusyOperation(operationId); }
  };

  const reusePlan = async (sourcePlan: VideoPlan, naturalRequestOverride?: string): Promise<VideoPlan | undefined> => {
    if (!workflowSelectionReady) { setError("A verified video pipeline is required for reuse."); return undefined; }
    if (motionHandoffBlockReason) { setError(motionHandoffBlockReason); return undefined; }
    if (postprocessError) { setError(postprocessError); return undefined; }
    if (!h3LoraValid) { setError("H3 LoRA strength must be a number from 0 to 2."); return undefined; }
    if (!localLoraValid) { setError("Local Wan LoRA stage and strength are invalid."); return undefined; }
    if (canvasBlockReason) { setError(canvasBlockReason); return undefined; }
    if (nativeH3SettingsError) { setError(nativeH3SettingsError); return undefined; }
    const provenance = sourcePlan.promptProvenance;
    if (!provenance) { setError("This plan has no immutable Assistant revision to reuse."); return undefined; }
    const reuseProvider = provider || (allowSimulation ? sourcePlan.provider ?? "" : "");
    const reuseModel = model || (allowSimulation ? sourcePlan.model : "");
    if (!hasSha256(sourcePlan.planChecksum) || !hasSha256(provenance.outputChecksum) || !capabilities?.versionRefs || !reuseProvider || !reuseModel) { setError("Select a provider, Assistant model, pinned versions, and a checksum-valid source plan before reuse."); return undefined; }
    const explicitNaturalRequest = naturalRequestOverride !== undefined;
    const naturalRequest = naturalRequestOverride ?? sourcePlan.request ?? sourcePlan.prompt;
    const reuseInput: VideoReusePlanInput = {
      h3VideoVae: input.h3VideoVae,
      h3Turbo: input.h3Turbo,
      feihou: input.feihou,
      namedParameters: input.namedParameters,
      creationArtifactPin: input.creationArtifactPin,
      nativeH3: profileInfo?.nativeH3,
      savedRefmod: input.savedRefmod,
      sourcePromptRevisionId: provenance.promptRevisionId,
      expectedSourcePlanChecksum: sourcePlan.planChecksum,
      expectedSourceRevisionChecksum: provenance.outputChecksum,
      naturalRequest,
      provider: reuseProvider,
      model: reuseModel,
      generationModel,
      workflow: workflow || profileInfo?.workflowSelectorId || "",
      workflowVersion: workflowVersion || profileInfo?.workflowVersionId,
      renderProfile: renderProfile || profileInfo?.renderProfileId || profile,
      adapter: adapter || profileInfo?.adapterId,
      h3Lora,
      h3Loras,
      localVideoAdapterId: profileInfo?.localVideoAdapterId,
      localLoras: validLocalLoraValues.length ? validLocalLoraValues : null,
      recommendationPresetRefs: effectiveRecommendationPresetRefs,
      recommendationSwitches,
      preset: preset || profileInfo?.presetId,
      profile,
      settings: input.settings,
      bindings: currentBindings,
      stageSettings,
      versionRefs: capabilities.versionRefs,
    };
    const epoch = ++planEpochRef.current;
    setBusy(true); setError(undefined); setNotice(undefined);
    try {
      const nextPlan = await apiClient.reusePlan(sourcePlan.id, reuseInput);
      if (epoch !== planEpochRef.current || (explicitNaturalRequest && naturalRequest !== request)) return undefined;
      generatedPromptBaselineRef.current = { planId: nextPlan.id, controls: generationControls };
      setMode("natural"); setPlan(nextPlan); onAssistantArtifactChange?.(nextPlan.id, "video"); setPrompt(nextPlan.prompt); finalPromptDirtyRef.current = false; requestDirtyRef.current = false; onCurrentPromptChange?.(nextPlan.prompt); setRequest(nextPlan.request || sourcePlan.request || sourcePlan.prompt); setSettings(nextPlan.settings); setBindingSourcePins((current) => { const next = { ...current }; nextPlan.bindings.forEach((binding) => { const sourceType = binding.sourceType ?? (binding.outputVersionId ? "output_version" : "asset"); const sourceId = binding.sourceId ?? (sourceType === "output_version" ? binding.outputVersionId : binding.assetId); if (sourceType === "output_version" && sourceId && binding.sourceChecksum) next[binding.role] = { reference_id: sourceId, checksum: binding.sourceChecksum, role: binding.role, source_type: "output_version" }; else delete next[binding.role]; }); return next; }); setBindings((current) => { const next = { ...current }; nextPlan.bindings.forEach((binding) => { const sourceType = binding.sourceType ?? (binding.outputVersionId ? "output_version" : "asset"); const sourceId = binding.sourceId ?? (sourceType === "output_version" ? binding.outputVersionId : binding.assetId); if (sourceType === "asset" && sourceId) next[binding.role] = sourceId; }); return next; }); setPreview(undefined); setApplication(undefined); setEditedPrompt(nextPlan.prompt); setHistoryPlans((current) => [nextPlan, ...current.filter((item) => item.id !== nextPlan.id)]); setNotice("Reused prompt revision loaded with current verified controls");
      return nextPlan;
    } catch { setError("The source prompt revision could not be reused; refresh history and try again."); return undefined; } finally { setBusy(false); }
  };
  const refreshHistory = async () => { setBusy(true); try { const page = await apiClient.listHistory(); const nextJobs = page.items.filter((item): item is VideoJob => "status" in item && "progress" in item).map((item) => item); const nextPlans = page.items.filter((item): item is VideoPlan => "prompt" in item && "source" in item).map((item) => item); setJobs(nextJobs); setHistoryPlans(nextPlans); setNotice("Shared video history refreshed"); } catch { setError("Video history is temporarily stale."); } finally { setBusy(false); } };
  const cancel = async (jobId: string) => { try { const next = await apiClient.cancelJob(jobId); setJobs((current) => current.map((item) => item.id === next.id ? next : item)); setNotice("Video Run cancellation requested"); } catch { setError("The video Run could not be cancelled."); } };
  const retry = async (jobId: string) => { try { const next = await apiClient.retryJob(jobId); setJobs((current) => [next, ...current.filter((item) => item.id !== next.id)]); onJobChange?.(next, { origin: "retry" }); setNotice("Video Run retry requested"); } catch { setError("The video Run could not be retried."); } };

  const clearBindingSourcePins = (roles: VideoBindingRole[]) => {
    const references = creationReferencesRef.current;
    if (references) {
      const affectedOutputs = new Set(roles.map((role) => pairedOutputVersionPin(references, role)));
      const remaining = references.filter((reference) => !roles.includes(reference.role) || (
        reference.source_type !== "asset" && reference.source_type !== "output_version"
      ) || (hasMotionHandoff && reference.source_type === "asset" && reference.role === "reference_video"));
      // A generic Stage OutputVersion belongs to the backing Asset's role.
      // Keep it when a remaining reference still uses it.
      const retainedOutputs = new Set(remaining
        .filter((reference) => reference.source_type === "asset")
        .map((reference) => pairedOutputVersionPin(remaining, reference.role)));
      creationReferencesRef.current = remaining.filter((reference) => !affectedOutputs.has(reference) || retainedOutputs.has(reference));
    }
    setBindingSourcePins((current) => {
      const next = { ...current };
      roles.forEach(role => { delete next[role]; });
      return next;
    });
  };
  const updateBinding = (role: VideoBindingRole, assetId: string) => {
    const movedRoles = assetId ? Object.keys(bindings).filter(key => key !== role && bindings[key] === assetId) : [];
    clearBindingSourcePins([role, ...movedRoles]);
    setBindings((current) => {
      const next = { ...current };
      // A single asset should not silently occupy two semantic roles. Moving
      // it through the compact role menu clears its previous slot while a
      // regular slot select remains deterministic.
      if (assetId) Object.keys(next).forEach((key) => { if (key !== role && next[key as VideoBindingRole] === assetId) next[key as VideoBindingRole] = ""; });
      next[role] = assetId;
      return next;
    });
  };

  const uploadFiles = async (files: File[]) => {
    const upload = apiClient.uploadAsset ?? apiClient.uploadMedia;
    const mediaFiles = files.filter((file) => /^(?:image|video|audio)\//i.test(file.type));
    const invalidFiles = files.length > mediaFiles.length;
    if (!upload || !mediaFiles.length) {
      if (invalidFiles) setError("Only image, video, and audio attachments can be added here.");
      if (files.length && !upload) setError("Direct media upload is unavailable for this video capability; use Library instead.");
      return;
    }
    setUploading(true); setError(invalidFiles ? "Only image, video, and audio attachments can be added here." : undefined); setNotice(undefined);
    const nextAssets: LibraryAsset[] = [];
    const nextBindings = { ...bindings };
    const changedRoles = new Set<VideoBindingRole>();
    let unboundCount = 0;
    try {
      for (const file of mediaFiles) {
        const result = await upload(file);
        const value = typeof result === "string" ? { assetId: result } : result as VideoAssetUploadResult;
        const assetId = value.assetId ?? value.asset_id;
        if (!assetId) throw new Error("The upload adapter did not return an asset reference.");
        const mimeType = (value.mimeType ?? value.mime_type ?? file.type) || "application/octet-stream";
        const mediaType = value.mediaType ?? value.mediaKind ?? mediaKindFromMime(mimeType);
        const checksum = value.checksum || await fileChecksum(file);
        if (!hasSha256(checksum)) throw new Error("The uploaded media checksum is unavailable; the asset cannot be bound safely.");
        const state = value.state ?? "ready";
        const contentUrl = value.contentUrl ?? value.content_url ?? canonicalAssetRoute(assetId);
        const asset: LibraryAsset = {
          assetId,
          label: value.label || file.name || "Uploaded media",
          mediaType,
          mimeType,
          state,
          checksum,
          contentUrl,
          thumbnailUrl: value.thumbnailUrl ?? value.thumbnail_url,
          posterUrl: value.posterUrl ?? value.poster_url,
          width: value.width,
          height: value.height,
          durationMs: value.durationMs ?? value.duration_ms,
        };
        nextAssets.push(asset);
        onAssetChange?.(asset);
        if (state !== "ready") continue;
        let role = defaultRoleForMedia(mediaType);
        if (!roleIsAvailable(role, mediaType)) { unboundCount += 1; continue; }
        const preferredOccupied = Boolean(nextBindings[role] && nextBindings[role] !== assetId);
        if (preferredOccupied) {
          const fallback = roleSlots.find((slot) => slot.media === mediaType && slot.role !== role && slot.enabled !== false && !nextBindings[slot.role] && roleIsAvailable(slot.role, mediaType));
          if (fallback) role = fallback.role;
        }
        nextBindings[role] = assetId;
        changedRoles.add(role);
      }
      if (nextAssets.length) {
        setLocalAssets((current) => {
          const merged = new Map(current.map((asset) => [asset.assetId, asset]));
          nextAssets.forEach((asset) => merged.set(asset.assetId, asset));
          return Array.from(merged.values());
        });
        if (changedRoles.size) clearBindingSourcePins([...changedRoles]);
        setBindings(nextBindings);
        const readyCount = nextAssets.filter((asset) => asset.state === "ready").length;
        if (unboundCount) setError(`${unboundCount} media attachment${unboundCount === 1 ? "" : "s"} could not be assigned to a supported video role.`);
        else setNotice(`${readyCount} media attachment${readyCount === 1 ? "" : "s"} added to video input`);
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "The media upload could not be completed.");
    } finally {
      setUploading(false);
    }
  };
  const renameLocalAsset = async (asset: LibraryAsset) => {
    const nextLabel = renameAssetValue.trim();
    if (!nextLabel || renameAssetBusy) return;
    if (!apiClient.renameAsset) {
      setError("Asset renaming is unavailable on this server; rename it from Library.");
      return;
    }
    setRenameAssetBusy(true); setError(undefined);
    try {
      const updated = await apiClient.renameAsset(asset.assetId, nextLabel);
      setLocalAssets((current) => current.map((item) => item.assetId === updated.assetId ? { ...item, label: updated.label, ...(updated.checksum ? { checksum: updated.checksum } : {}) } : item));
      const existing = allAssets.find((item) => item.assetId === updated.assetId);
      if (existing) onAssetChange?.({ ...existing, label: updated.label, ...(updated.checksum ? { checksum: updated.checksum } : {}) });
      setRenamingAssetId(undefined);
      setNotice(`Asset renamed to ${updated.label}`);
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : "The asset name could not be saved.");
    } finally {
      setRenameAssetBusy(false);
    }
  };
  const handleDrop = (event: DragEvent<HTMLElement>) => {
    event.preventDefault(); event.stopPropagation(); setDropActive(false);
    if (restorationPending || creationArtifactSaving || busy) return;
    void uploadFiles(Array.from(event.dataTransfer.files ?? []));
  };
  const handlePaste = (event: ClipboardEvent<HTMLElement>) => {
    if (restorationPending || creationArtifactSaving || busy) return;
    const itemFiles = Array.from(event.clipboardData.items ?? [])
      .map((item) => item.kind === "file" ? item.getAsFile() : null)
      .filter((file): file is File => Boolean(file));
    const files = [...Array.from(event.clipboardData.files ?? []), ...itemFiles]
      .filter((file, index, all) => all.findIndex((candidate) => candidate.name === file.name && candidate.size === file.size && candidate.type === file.type) === index);
    if (!files.length) return;
    event.preventDefault();
    event.stopPropagation();
    void uploadFiles(files);
  };

  if (referencePickerRef) referencePickerRef.current = (assetId) => {
    if (restorationPending || creationArtifactSaving || busy) return;
    setMediaInspectorTab("inputs");
    const asset = bindableAssets.find(item => item.assetId === assetId);
    if (!asset) return;
    const role = defaultRoleForMedia(asset.mediaType);
    if (roleIsAvailable(role, asset.mediaType)) updateBinding(role, asset.assetId);
  };
  const changeH3Selection = (selection: H3MethodSelection) => {
    controlsEditEpoch.current += 1; planEpochRef.current += 1;
    const next = uniqueH3Variant(profileInfo, profiles, selection);
    if (!next || h3VariantHasLora || restorationPending || restoreError || busy) { setH3SelectionOverride(selection); return; }
    if (next.value === profile) { setH3SelectionOverride(null); return; }
    hydrationDefaultProfileRef.current = undefined;
    setRestoredArtifactKey(restoreKey);
    setH3SelectionOverride(null); setProfile(next.value);
    setSettings((current) => samplingSettingsForProfile(current, next));
    setWorkflow(next.workflowSelectorId ?? ""); setWorkflowVersion(next.workflowVersionId ?? "");
    setRenderProfile(next.renderProfileId ?? next.value);
    setGenerationModel(next.generationMethod === "pika_h3_flex" ? initialGenerationModel(next)
      : profileModelIds(next).includes(generationModel) ? generationModel : initialGenerationModel(next));
    setAdapter(next.adapterId ?? ""); setPreset(next.presetId ?? "");
  };
  const providerControl = <label>Provider<select className="studio-select" aria-label="Video prompt provider" value={provider} onChange={(event) => {
    const nextProvider = event.target.value;
    setProvider(nextProvider);
    setExternalEgressApproved(false);
    const nextModel = assistantModelOptions.find((item) => item.provider === nextProvider && isAssistantReady(item, allowSimulation));
    setModel(nextModel?.value ?? "");
  }}><option value="">Select a provider</option>{assistantProviderOptions.map((item) => <option key={item.key} value={item.providerId} disabled={!isAssistantReady(item, allowSimulation)}>{item.label}{item.verification === "configured" ? " · configured" : item.verification === "fake" ? " · simulation only" : ""}</option>)}</select></label>;
  const assistantModelControl = <label>Prompt LLM<select className="studio-select" aria-label="Video prompt LLM" value={model} onChange={(event) => {
    const nextModel = assistantModelOptions.find((item) => item.value === event.target.value);
    setModel(event.target.value);
    if (nextModel?.provider) setProvider(nextModel.provider);
    setExternalEgressApproved(false);
  }}><option value="">Select a Prompt LLM</option>{filteredAssistantModels.map((item) => <option key={item.value} value={item.value} disabled={!isAssistantReady(item, allowSimulation)}>{item.label}{item.verification === "configured" ? " · configured" : item.verification === "fake" ? " · simulation only" : ""}</option>)}</select></label>;
  const assistantPolicyControl = assistantRequiresEgress && <label className="video-egress-consent"><input type="checkbox" checked={externalEgressApproved} onChange={(event) => setExternalEgressApproved(event.target.checked)} />Allow this Prompt LLM turn to use the configured remote provider{assistantCostBudget ? ` · max ${(assistantCostBudget / 1_000_000).toFixed(2)}` : ""}</label>;
  const mediaDropZone = <div className={`video-drop-zone${dropActive ? " active" : ""}`} role="region" aria-label="Video media drop zone">
          <strong>{uploading ? "Adding media…" : "Drop or paste media"}</strong>
          <input ref={uploadInputRef} type="file" accept="image/*,video/*,audio/*" multiple hidden onChange={(event) => { const files = Array.from(event.target.files ?? []); event.currentTarget.value = ""; void uploadFiles(files); }} />
          <button className="secondary-button tiny" type="button" onClick={() => uploadInputRef.current?.click()} disabled={uploading || !(apiClient.uploadAsset ?? apiClient.uploadMedia)}>Choose media</button>
        </div>;
  const versionProof = mode === "natural" && capabilities?.versionRefs && <section className="video-version-proof panel-card" aria-label="Pinned assistant versions"><div><p className="eyebrow">PROMPT CONTRACT</p><strong>Version-pinned assistant instructions</strong></div><div className="video-version-list"><span>System instruction v{capabilities.versionRefs.system_instruction.version}</span><span>Few-shot set v{capabilities.versionRefs.few_shot_set.version}</span><span>Output format v{capabilities.versionRefs.output_format.version}</span></div></section>;
  const videoGenerationHelp = <InlineHelp label="Video generation">
    <p>Use the Assistant instruction to shape the final prompt, add optional media inputs, then Generate one shared Run.</p>
    <ul>
      <li>General Video turns natural language into a typed plan with an Assistant; Manual Video writes the plan without an LLM.</li>
      <li>Generate resolves the typed plan, validates and pins the verified workflow, then queues one shared Run.</li>
      <li>Your typed prompt and media inputs are sent through the verified video workflow when you press Generate.</li>
      <li>S2V profiles use the input video's first frame with reference audio; preserving the source video's motion itself is not guaranteed.</li>
      <li>Ready media keeps its server label, MIME type, and checksum. Asset names are for management and are never added to the prompt.</li>
    </ul>
  </InlineHelp>;
  const h3LoraControls = useMemo(() => nativeH3Ready && <div className="video-control-grid">
        <label>H3 LoRA<SelectMenu ariaLabel="H3 LoRA" value={selectedH3Loras[0]?.adapterId ?? "none"} onValueChange={(value) => setH3LoraSelections((current) => value === "none" ? current.slice(1) : [{ client: apiClient, profileId: profile, adapterId: value, strength: String(selectedH3Loras[0]?.strength ?? profileInfo?.h3LoraDefaultStrength ?? 1) }, ...current.slice(1)])} options={[{ value: "none", label: "None" }, ...h3LoraSelectOptions]} disabled={!h3LoraOptions.length && !selectedH3Loras.length} /></label>
        {selectedH3Loras[0] && <label>LoRA strength<NumberInput aria-label="H3 LoRA strength" min={0} max={2} step={0.05} value={selectedH3Loras[0].strength} aria-invalid={!h3LoraValid} onChange={(event) => setH3LoraSelections((current) => current.map((item) => item === selectedH3Loras[0] ? { ...item, strength: event.target.value } : item))} /><small><InlineHelp label="H3 LoRA strength guidance"><p>App default: {(profileInfo?.h3LoraDefaultStrength ?? 1).toFixed(1)}.</p><p>LoRA variant compatibility and publisher recommendations are not verified by this profile.</p></InlineHelp></small></label>}
        {selectedH3Loras.slice(1).map((selection, index) => <div key={`${selection.adapterId}-${index}`} className="video-control-grid"><label>H3 LoRA {index + 2}<SelectMenu ariaLabel={`H3 LoRA ${index + 2}`} value={selection.adapterId} onValueChange={(value) => setH3LoraSelections((current) => current.map((item) => item === selection ? { ...item, adapterId: value } : item))} options={h3LoraSelectOptions} /></label><label>LoRA strength {index + 2}<NumberInput aria-label={`H3 LoRA strength ${index + 2}`} min={0} max={2} step={0.05} value={selection.strength} aria-invalid={!h3LoraValid} onChange={(event) => setH3LoraSelections((current) => current.map((item) => item === selection ? { ...item, strength: event.target.value } : item))} /></label><button type="button" className="secondary-button" aria-label={`Remove H3 LoRA ${index + 2}`} onClick={() => setH3LoraSelections((current) => current.filter((item) => item !== selection))}>Remove</button></div>)}
        {selectedH3Loras.length < 8 && <label>Add H3 LoRA<SelectMenu ariaLabel="Add H3 LoRA" value="none" onValueChange={(value) => { if (value === "none") return; const option = h3LoraOptions.find((item) => item.id === value); if (!option || selectedH3Loras.some((item) => item.adapterId === value)) return; setH3LoraSelections((current) => [...current, { client: apiClient, profileId: profile, adapterId: value, strength: String(profileInfo?.h3LoraDefaultStrength ?? 1) }]); }} options={[{ value: "none", label: selectedH3Loras.length ? "Add another LoRA" : "None" }, ...h3LoraOptions.filter((item) => !selectedH3Loras.some((selected) => selected.adapterId === item.id)).map((item) => ({ value: item.id, label: item.label }))]} disabled={!h3LoraOptions.some((item) => !selectedH3Loras.some((selected) => selected.adapterId === item.id))} /></label>}
        {!h3LoraOptions.length && <p className="form-hint">No H3 LoRA is currently available for this profile.</p>}
        {!h3LoraValid && <p className="form-hint" role="alert">H3 LoRA strength must be a number from 0 to 2.</p>}
      </div>, [nativeH3Ready, selectedH3Loras, h3LoraSelectOptions, h3LoraOptions, apiClient, profile, profileInfo, h3LoraValid]);
  const h3PresetControls = useMemo(() => nativeH3Ready && apiClient.h3LoraPresets && <H3LoraPresets currentSelection={h3PresetSelection} options={h3LoraOptions} client={apiClient.h3LoraPresets} onApply={applyH3Preset} onRecommendationImported={onRecommendationImported} />, [nativeH3Ready, apiClient.h3LoraPresets, h3PresetSelection, h3LoraOptions, applyH3Preset, onRecommendationImported]);
  const localLoraControls = useMemo(() => localLoraOptions.length > 0 && <section className="video-inspector panel-card" aria-label="Local Wan LoRA controls"><div className="llm-card-heading"><div><p className="eyebrow">LOCAL VIDEO / LORA</p><h2>Wan LoRA controls</h2></div><span className="status-badge quiet">Live runtime enum</span></div><label>Local Wan LoRA<select className="studio-select" aria-label="Local Wan LoRA" value="none" onChange={(event) => { const value = event.target.value; if (value === "none" || selectedLocalLoras.some((item) => item.adapterId === value)) return; const option = localLoraOptions.find((item) => item.id === value); setLocalLoraSelections((current) => [...current, { client: apiClient, profileId: profile, adapterId: value, strength: "1", stage: option?.stages[0] ?? "model" }]); }}><option value="none">Add local LoRA</option>{localLoraSelectOptions.map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}</select></label>{selectedLocalLoras.map((selection, index) => { const option = localLoraOptions.find((item) => item.id === selection.adapterId); return <div key={`${selection.adapterId}-${selection.stage}`} className="video-control-grid"><strong>{option?.label ?? "Selected local LoRA"}</strong><label>LoRA {index + 1} stage<select className="studio-select" aria-label={`Local LoRA stage ${index + 1}`} value={selection.stage} onChange={(event) => setLocalLoraSelections((current) => current.map((item) => item === selection ? { ...item, stage: event.target.value as LocalLoraDraft["stage"] } : item))}>{(option?.stages ?? ["model"]).map((stage) => <option key={stage} value={stage}>{stage}</option>)}</select></label><label>LoRA {index + 1} strength<NumberInput aria-label={`Local LoRA strength ${index + 1}`} min={0} max={2} step={0.05} value={selection.strength} aria-invalid={!localLoraValid} onChange={(event) => setLocalLoraSelections((current) => current.map((item) => item === selection ? { ...item, strength: event.target.value } : item))} /></label><button type="button" className="secondary-button" onClick={() => setLocalLoraSelections((current) => current.filter((item) => item !== selection))}>Remove</button></div>; })}{!localLoraValid && <p className="form-hint" role="alert">Local Wan LoRA stage and strength are invalid.</p>}</section>, [localLoraOptions, localLoraSelectOptions, selectedLocalLoras, localLoraValid, apiClient, profile]);
  return <div className={`video-workspace${mediaFirst ? " media-first" : ""}`} data-inspector-tab={mediaFirst ? mediaInspectorTab : undefined} onDragEnter={(event) => { event.preventDefault(); setDropActive(true); }} onDragOver={(event) => { event.preventDefault(); event.dataTransfer.dropEffect = "copy"; setDropActive(true); }} onDragLeave={(event) => { if (event.currentTarget === event.target) setDropActive(false); }} onDrop={handleDrop} onPaste={handlePaste}>
    <fieldset disabled={restorationPending || creationArtifactSaving || busy} style={{ display: "contents" }} aria-label="Video controls">
    {!mediaFirst && <div className="video-heading"><div><p className="eyebrow">CREATE / VIDEO</p><h1 aria-label="Motion, with a plan.">{t("video.title", "Motion, with a plan")} {videoGenerationHelp}</h1></div><div className="video-heading-actions"><span className={`status-badge ${simulation ? "warning" : "quiet"}`}>{simulation ? "Simulation only · not Ready" : "Ready to create"}</span>{onOpenLibrary && <button className="text-button" onClick={onOpenLibrary}>Open Library ↗</button>}</div></div>}
    {simulation && <div className="simulation-badge" role="status">Local video rehearsal only · fake capabilities never count as production evidence or Ready.</div>}
    {(error || notice) && <div className={error ? "video-notice error" : "video-notice"} role={error ? "alert" : "status"}>{error ?? notice}</div>}
    {catalogIssue && <div className="video-notice" role="status">{catalogIssue === "slow" ? "Video readiness is taking longer than expected." : "Video capability evidence could not be loaded."} <button type="button" className="secondary-button tiny" onClick={() => setCatalogReloadEpoch((value) => value + 1)}>Retry video readiness</button></div>}
    {assistantCatalogIssue && !catalogIssue && <div className="video-notice" role="status">Video planning models are still unavailable. <button type="button" className="secondary-button tiny" onClick={() => setCatalogReloadEpoch((value) => value + 1)}>Retry video readiness</button></div>}
    {hasMotionHandoff && <section className="video-inspector panel-card" aria-label="Previsualization motion handoff">
      <div className="llm-card-heading"><div><p className="eyebrow">PINNED MOTION REFERENCE</p><h2>Previsualization handoff</h2></div><span className={`status-badge ${motionHandoffBlockReason || !workflowSelectionReady || missingRequiredRole ? "warning" : "ready"}`}>{motionHandoffBlockReason || !workflowSelectionReady || missingRequiredRole ? "Blocked" : "Ready"}</span></div>
      <p role={motionHandoffBlockReason || !workflowSelectionReady || missingRequiredRole ? "status" : undefined}>{motionHandoffBlockReason ?? (missingRequiredRole ? `${missingRequiredRole.label} is required for the selected video workflow.` : !workflowSelectionReady ? "The selected profile workflow is not ready. The reference video remains pinned and generation is blocked." : "The accepted source video is bound as reference_video. This request keeps the video input and cannot fall back to T2V/I2V.")}</p>
      <p>Asset revision {String(motionHandoff.source_revision)} · candidate revision {String(motionHandoff.candidate_revision)} · {typeof motionHandoff.duration_ms === "number" ? `${(motionHandoff.duration_ms / 1000).toFixed(2)}s` : "duration unavailable"} · {typeof motionHandoff.fps === "number" ? `${motionHandoff.fps} fps` : "fps unavailable"}</p>
      <p>Agent {String((motionHandoff.agent_provenance as Record<string, unknown> | undefined)?.agent_label ?? "manual import")} · {Array.isArray(motionHandoff.camera_timing) ? motionHandoff.camera_timing.length : 0} camera cues · {Array.isArray(motionHandoff.action_timing) ? motionHandoff.action_timing.length : 0} action cues</p>
      <p>Timing cues are preserved in the project handoff and prompt guidance. Structured model consumption is unverified until the selected profile contract declares it.</p>
    </section>}
    {!consolidatedPrimary && <div className="video-mode-tabs" role="tablist" aria-label="Video modes"><button role="tab" aria-selected={mode === "natural"} className={mode === "natural" ? "active" : ""} onClick={() => setMode("natural")}>General Video / Assistant</button><button role="tab" aria-selected={mode === "manual"} className={mode === "manual" ? "active" : ""} onClick={() => setMode("manual")}>Manual Video</button></div>}

    {!mediaFirst && versionProof}
    <div className={mediaFirst ? "video-layout media-first-layout" : "video-layout"} style={mediaFirst ? { display: "contents" } : undefined}>
      <section
        className={`video-request-panel panel-card${mediaFirst ? " media-first-dock" : ""}`}
        onDragEnter={(event) => { event.preventDefault(); setDropActive(true); }}
        onDragOver={(event) => { event.preventDefault(); event.dataTransfer.dropEffect = "copy"; }}
        onDragLeave={(event) => { if (event.currentTarget === event.target) setDropActive(false); }}
        onDrop={handleDrop}
        onPaste={handlePaste}
      >
        <div className="llm-card-heading"><div><p className="eyebrow">01 / PROMPT</p><h2>{mode === "natural" ? "Describe the movement" : "Write the prompt"}{mediaFirst && <> {videoGenerationHelp}</>}</h2></div><span className="status-badge quiet">{mode === "natural" ? "LLM assisted" : "Manual"}</span></div>
        {variationProgramApiClient && <VideoComponentPicker client={variationProgramApiClient} mode="video" context={{ provider: profileInfo?.nativeH3 ? "minimax_h3" : capabilities?.models.find(item => item.value === generationModel)?.provider, workflow: workflow || profileInfo?.workflowSelectorId, family: generationModel || profileInfo?.modelId }} currentPrompt={prompt} onApplyText={(value) => { finalPromptDirtyRef.current = true; requestDirtyRef.current = false; setPrompt(value); onCurrentPromptChange?.(value); }} />}
        <label className="field-label" htmlFor="video-final-prompt">Final video prompt</label>
        <MaterialMentionTextarea loadAssetMedia={loadAssetMedia} id="video-final-prompt" aria-label={mode === "natural" ? "Final video prompt" : "Manual video prompt"} className="video-prompt-input studio-textarea" value={prompt} onValueChange={(value) => { finalPromptDirtyRef.current = true; requestDirtyRef.current = false; setPrompt(value); onCurrentPromptChange?.(value); }} bindings={promptBindings} onBindingsChange={setPromptBindings} searchMentions={(query) => variationProgramApiClient?.searchMentions(query) ?? Promise.resolve([])} rows={mode === "natural" ? 5 : 6} placeholder="Describe the motion, camera, timing, and audio intent." />
        {mediaFirst ? <details className="video-prompt-assistant"><summary>AIで考える</summary><div className="video-control-grid">{providerControl}{assistantModelControl}</div>{assistantPolicyControl}{mode === "natural" && <label className="field-label" htmlFor="video-natural-request">Assistant instruction</label>}
        {mode === "natural" && <MaterialMentionTextarea loadAssetMedia={loadAssetMedia} id="video-natural-request" aria-label="Natural-language video request" data-studio-shortcut-target="prompt" aria-keyshortcuts="Control+J" className="video-prompt-input studio-textarea" value={request} onValueChange={(value) => { requestDirtyRef.current = true; setRequest(value); }} bindings={requestBindings} onBindingsChange={setRequestBindings} searchMentions={(query) => variationProgramApiClient?.searchMentions(query) ?? Promise.resolve([])} rows={4} placeholder="e.g. A slow dolly past a sunlit table; preserve the subject and room tone." />}
        {mode === "natural" && consolidatedPrimary && <button type="button" className="secondary-button" onClick={() => void preparePlan()} disabled={busy || !request.trim() || !workflowSelectionReady || !naturalAssistantReady}>{busy ? "Updating…" : "Update final prompt"}</button>}
{versionProof}</details> : <>        {mode === "natural" && <label className="field-label" htmlFor="video-natural-request">Assistant instruction</label>}
        {mode === "natural" && <MaterialMentionTextarea loadAssetMedia={loadAssetMedia} id="video-natural-request" aria-label="Natural-language video request" data-studio-shortcut-target="prompt" aria-keyshortcuts="Control+J" className="video-prompt-input studio-textarea" value={request} onValueChange={(value) => { requestDirtyRef.current = true; setRequest(value); }} bindings={requestBindings} onBindingsChange={setRequestBindings} searchMentions={(query) => variationProgramApiClient?.searchMentions(query) ?? Promise.resolve([])} rows={4} placeholder="e.g. A slow dolly past a sunlit table; preserve the subject and room tone." />}
        {mode === "natural" && consolidatedPrimary && <button type="button" className="secondary-button" onClick={() => void preparePlan()} disabled={busy || !request.trim() || !workflowSelectionReady || !naturalAssistantReady}>{busy ? "Updating…" : "Update final prompt"}</button>}
</>}
        {mode === "natural" && !mediaFirst && <><div className="video-control-grid">{providerControl}{assistantModelControl}</div>{assistantPolicyControl}</>}
        {(!mediaFirst || plan || preview || application) && <div className="video-actions"><button className="secondary-button" type="button" onClick={() => { setPlan(undefined); setPreview(undefined); setApplication(undefined); finalPromptDirtyRef.current = false; requestDirtyRef.current = false; onAssistantArtifactChange?.(undefined); setNotice("Draft cleared"); }}>Clear</button></div>}
        {!mediaFirst && mediaDropZone}
      </section>
      <div className={mediaFirst ? "media-first-inspector" : undefined} id={mediaFirst ? "media-create-inspector-slot" : undefined} style={mediaFirst ? undefined : { display: "contents" }}>
      {mediaFirst && <div className="media-first-inspector-tabs" role="tablist" aria-label="Generation Inspector" onKeyDown={(event) => handleTablistKeydown(event.nativeEvent)}>
        {([['model', 'Model'], ['inputs', 'Inputs'], ['settings', 'Settings'], ['advanced', 'Advanced']] as const).map(([value, label]) => <button key={value} type="button" role="tab" aria-selected={mediaInspectorTab === value} tabIndex={mediaInspectorTab === value ? 0 : -1} onClick={() => setMediaInspectorTab(value)}>{label}</button>)}
      </div>}
      {showInspectorSection("model") && <section className="video-inspector panel-card" data-inspector-section="model"><div className="llm-card-heading"><div><p className="eyebrow">02 / WORKFLOW</p><h2>Verified controls</h2></div><span className={`status-badge ${workflowSelectionReady ? (simulation ? "warning" : "ready") : "quiet"}`}>{workflowSelectionReady ? (simulation ? "Simulation only" : "Verified") : "Unavailable"}</span></div>{profileInfo?.nativeH3 && !profileInfo.feihou && <><label>{t("h3.method")}<select className="studio-select" aria-label={t("h3.method")} value={h3Selection.hires && h3Selection.method === "h3" ? "h3_relay" : h3Selection.hires ? "unsupported" : h3Selection.method} onChange={(event) => { const value = event.target.value; changeH3Selection({ ...h3Selection, method: value === "h3_relay" ? "h3" : value as H3MethodSelection["method"], hires: value === "h3_relay" }); }}><option value="h3">H3 Standard</option><option value="h3_turbo">H3 Turbo</option><option value="pika_h3_flex">Pika H3 Flex</option><option value="h3_relay">H3 Relay</option><option value="h3_fast_tail">H3 Fast Tail</option><option value="unsupported" disabled>Unsupported combination</option></select></label>{h3Selection.method === "h3_turbo" && !h3Selection.hires && <><label>Turbo steps<select className="studio-select" aria-label="Turbo steps" value={settings.turboSteps ?? 6} onChange={(event) => changeSetting("turboSteps", Number(event.target.value))}><option value={4}>4</option><option value={6}>6</option><option value={8}>8</option></select></label><p role="note">Strength 1 · low VRAM off</p></>}<label>{t("h3.videoVae")}<select aria-label={t("h3.videoVae")} value={h3Selection.videoVae ?? "official"} onChange={(event) => changeH3Selection({ ...h3Selection, videoVae: event.target.value as H3MethodSelection["videoVae"] })}><option value="official">{t("h3.videoVaeOfficial")}</option><option value="seamless_anime" disabled={h3Selection.videoVae !== "seamless_anime" && !uniqueH3Variant(profileInfo, profiles, { ...h3Selection, videoVae: "seamless_anime" })}>Seamless Anime</option></select></label><p role="note">{t("h3.videoVaeHelp")}</p>{profileInfo.samplingNotice && <p role="note">{profileInfo.samplingNotice}</p>}{profileInfo.variantGroup && profileInfo.generationMethod !== "pika_h3_flex" && !h3LoraOptions.length && <p role="note">{t("h3.variantLoraUnavailable")}</p>}{h3Selection.method === "pika_h3_flex" && <p role="note">{t("h3.pikaLora")}</p>}{h3SelectionMismatch && <p role="status">{h3VariantHasLora ? t("h3.loraBlocked") : matchingH3Profiles.length ? t("h3.chooseProfile") : profiles.find((item) => item.nativeH3 && h3ProfileMatches(item, h3Selection) && item.unavailableReason)?.unavailableReason ?? (h3Selection.method === "h3_turbo" ? "H3 Turbo の依存関係または検証済みプロファイルが利用できません。" : t("h3.noProfile"))} {t("h3.blocked")}</p>}</>}<label>Profile<select className="studio-select" aria-label="Video profile" value={profile} onChange={(event) => { const next = profiles.find((item) => item.value === event.target.value); hydrationDefaultProfileRef.current = undefined; controlsEditEpoch.current += 1; planEpochRef.current += 1; setBusy(false); setRestoreError(undefined); setRestoredArtifactKey(restoreKey); setProfile(event.target.value); setH3SelectionOverride(null); setH3LoraSelections([]); if (next) { setSettings({ ...initialSettings(next), ...(settings.postprocess ? { postprocess: settings.postprocess } : {}) }); setWorkflow(next.workflowSelectorId ?? ""); setWorkflowVersion(next.workflowVersionId ?? ""); setRenderProfile(next.renderProfileId ?? next.value); setGenerationModel(initialGenerationModel(next)); setAdapter(next.adapterId ?? ""); setPreset(next.presetId ?? ""); } }}><option value="">Select a profile</option>{profiles.filter((item) => item.feihou || profileInfo?.feihou || !profileInfo?.nativeH3 || !item.nativeH3 || item.value === profile || (profileInfo.variantGroup ? matchingH3Profiles.some((candidate) => candidate.value === item.value) : h3ProfileMatches(item, h3Selection))).map((item) => <option key={item.value} value={item.value} disabled={!isReady(item.verification, item.enabled, allowSimulation)}>{item.label}{item.verification === "fake" ? " · simulation only" : item.verification === "verified" ? " · verified" : " · unavailable"}</option>)}</select></label><label>Workflow<select className="studio-select" aria-label="Video workflow" value={workflow} onChange={(event) => setWorkflow(event.target.value)}><option value="">Select a workflow</option>{workflowOptions.map((item) => <option key={item.value} value={item.value} disabled={!isReady(item.verification, item.enabled, allowSimulation)}>{item.label}{item.verification === "fake" ? " · simulation only" : ""}</option>)}</select></label><label>Video model<SelectMenu ariaLabel="Video model" value={generationModel} onValueChange={setGenerationModel} placeholder="Select a video model" disabled={!generationModelOptions.length || profileInfo?.generationMethod === "pika_h3_flex"} options={generationModelOptions.map((item) => ({ value: item.value, label: item.label, disabled: !isReady(item.verification, item.enabled, allowSimulation) }))} /></label>
      {h3LoraControls}<div className="video-control-grid"><label>Adapter<select className="studio-select" aria-label="Video adapter" value={adapter} onChange={(event) => setAdapter(event.target.value)}><option value="">None</option>{adapterOptions.map((item) => <option key={item.value} value={item.value} disabled={!isReady(item.verification, item.enabled, allowSimulation)}>{item.label}</option>)}</select></label><label>Pipeline preset<select className="studio-select" aria-label="Video pipeline preset" value={preset} onChange={(event) => setPreset(event.target.value)}><option value="">Default</option>{presetOptions.map((item) => <option key={item.value} value={item.value} disabled={!isReady(item.verification, item.enabled, allowSimulation)}>{item.label}</option>)}</select></label></div></section>}
      {showInspectorSection("settings") && profileInfo?.feihou && <section className="video-inspector panel-card" aria-label="FeiHou cinematic settings"><h2>FeiHou Cinematic 2-Pass</h2><button type="button" className="secondary-button" onClick={() => setSettings(current => ({ ...current, durationMs: 12000, stageValues: { ...current.stageValues, "feihou.steps": 8, "feihou.split_step": 4, "feihou.sampler": "euler", "feihou.scheduler": "beta", "feihou.upscale_by": 2 } }))}>Cinematic 2-Passを適用</button><div className="video-control-grid"><label>Base width<input aria-label="FeiHou base width" type="number" min={32} step={32} value={settings.width ?? ""} onChange={event => changeSetting("width", Number(event.target.value))} /></label><label>Base height<input aria-label="FeiHou base height" type="number" min={32} step={32} value={settings.height ?? ""} onChange={event => changeSetting("height", Number(event.target.value))} /></label>{([ ["sampler", "Sampler", "euler", profileInfo.feihouSamplerOptions], ["scheduler", "Scheduler", "beta", profileInfo.feihouSchedulerOptions] ] as const).map(([key, label, fallback, options]) => <label key={key}>{label}<SelectMenu ariaLabel={`FeiHou ${label}`} value={String(settings.stageValues[`feihou.${key}`] ?? fallback)} onValueChange={value => setSettings(current => ({ ...current, stageValues: { ...current.stageValues, [`feihou.${key}`]: value } }))} placeholder="Unavailable" disabled={!options?.length} options={(options ?? []).map(value => ({ value, label: value }))} /></label>)}{([ ["steps", "Steps", 8], ["split_step", "Split step", 4], ["upscale_by", "Latent upscale", 2] ] as const).map(([key, label, fallback]) => <label key={key}>{label}<input aria-label={`FeiHou ${label}`} type={typeof fallback === "number" ? "number" : "text"} value={String(settings.stageValues[`feihou.${key}`] ?? fallback)} min={key === "steps" ? 2 : 1} max={key === "steps" ? 200 : key === "upscale_by" ? 4 : undefined} step={key === "upscale_by" ? 0.1 : 1} onChange={event => setSettings(current => ({ ...current, stageValues: { ...current.stageValues, [`feihou.${key}`]: typeof fallback === "number" ? Number(event.target.value) : event.target.value } }))} /></label>)}</div>{(profileInfo.feihouInlineRefmodAvailable || inlineRefmod) && <label className="checkbox-field"><input type="checkbox" aria-label="画像をFull RefModとして使用" checked={inlineRefmod} disabled={!profileInfo.feihouInlineRefmodAvailable && !inlineRefmod} onChange={event => setSettings(current => ({ ...current, stageValues: { ...current.stageValues, "feihou.inline_refmod": event.target.checked } }))} />画像をFull RefModとして使用</label>}<label>保存済み RefMod<select aria-label="保存済み RefMod" value={savedRefmodValue} onChange={event => setSavedRefmod(event.target.value)} disabled={!profileInfo.feihouSavedRefmodAvailable && !savedRefmodId}><option value="">使用しない</option>{savedRefmodId && !selectedSavedRefmod && <option value={unavailableRefmodValue} disabled>利用不可の保存済みRefMod</option>}{savedRefmods.map(item => <option key={`${item.refmodId}:${item.revision}:${item.sha256}`} value={item.refmodId}>{savedRefmodLabel(item)}</option>)}</select></label>{profileInfo.feihouSavedRefmodAvailable && apiClient.listSavedRefmods && <button type="button" className="secondary-button tiny" disabled={savedRefmodsStatus === "loading"} onClick={() => setSavedRefmodsReloadEpoch(epoch => epoch + 1)}>RefMod一覧を再読込</button>}<p className="form-hint">{!profileInfo.feihouSavedRefmodAvailable ? "このProfileでは保存済みRefModを利用できません。" : savedRefmodsStatus === "failed" ? "保存済みRefModの一覧を取得できません。" : savedRefmodsStatus === "loading" ? "保存済みRefModを確認しています。" : savedRefmods.length === 0 ? "利用できる保存済みRefModはありません。" : "保存済みRefModは画像や他の参照を追加せずに使用します。"}</p>{savedRefmodPin && <div>{shareConnectionsStatus === "loading" ? <p>共有先を確認しています。</p> : shareConnectionsStatus === "failed" ? <p>共有先を取得できません。</p> : shareConnections.length === 0 ? <p>利用できるCineGraph接続がありません。</p> : shareConnections.length === 1 ? <p>共有先: {shareConnections[0].label}</p> : <label>共有先<select aria-label="CineGraph共有先" value={shareConnectionId} onChange={event => setShareConnectionId(event.target.value)}><option value="">共有先を選択</option>{shareConnections.map(connection => <option key={connection.connectionId} value={connection.connectionId}>{connection.label}</option>)}</select></label>}<button type="button" className="secondary-button tiny" disabled={shareBusy || !selectedSavedRefmod || !apiClient.shareSavedRefmod || shareConnectionsStatus !== "ready" || shareConnections.length === 0 || (shareConnections.length > 1 && !shareConnections.some(item => item.connectionId === shareConnectionId))} onClick={() => { const pin = savedRefmodPin; const connection = shareConnectionId || undefined; const epoch = ++shareEpoch.current; setShareBusy(true); setShareJson(""); setShareMessage(""); void apiClient.shareSavedRefmod!(connection, pin).then(async handoff => { if (epoch !== shareEpoch.current) return; const json = JSON.stringify(handoff, null, 2); setShareJson(json); try { await navigator.clipboard.writeText(json); if (epoch === shareEpoch.current) setShareMessage("CineGraph共有JSONをコピーしました。"); } catch { if (epoch === shareEpoch.current) setShareMessage("コピーできません。表示されたJSONを選択してコピーしてください。"); } }).catch(() => { if (epoch === shareEpoch.current) setShareMessage("CineGraph共有JSONを作成できません。接続とRefModの状態を確認してください。"); }).finally(() => { if (epoch === shareEpoch.current) setShareBusy(false); }); }}>CineGraph共有JSONをコピー</button>{shareMessage && <p role="status">{shareMessage}</p>}{shareJson && <textarea aria-label="CineGraph共有JSON" readOnly value={shareJson} rows={8} />}</div>}<p className="form-hint">2×では出力寸法はbaseの各2倍です。他の倍率は32px単位に調整されます。12秒の指定は294 frames（12.25秒）に整列します。4-stepの2nd passには固定sigmasを使用します。</p><p className="form-hint">First / Last frameと複数参照モードは同時に使用できません。</p></section>}
      {showInspectorSection("settings") && <section className="video-inspector panel-card" data-inspector-section="settings"><div className="llm-card-heading"><div><p className="eyebrow">02 / SETTINGS</p><h2>Video settings</h2></div><span className="status-badge quiet">Normal controls</span></div>{canvasBlockReason && <p className="form-hint" role="alert">{canvasBlockReason}</p>}{verifiedCanvas && <p className="form-hint" role="status">{t("h3.fixedCanvas")}: {verifiedCanvas.width} × {verifiedCanvas.height} · {verifiedCanvas.frameCount} {t("h3.frames")} · {verifiedCanvas.fps} fps → {t("h3.finalCanvas")}: {verifiedCanvas.finalWidth} × {verifiedCanvas.finalHeight}</p>}{profileInfo?.nativeH3 && !profileInfo.feihou && !verifiedCanvas && <p className="form-hint">H3 canvas: {settings.width} × {settings.height} · 24 fps · 17k+5 frames · H.264 / AAC. <InlineHelp label="H3 video settings"><p>Audio controls the saved stream. Denoise is fixed at 1.0 for new H3 videos. Generic Strength and Variation are unavailable; LoRA strength is separate.</p></InlineHelp></p>}{nativeH3SettingsError && <p className="form-hint" role="alert">{nativeH3SettingsError}</p>}{profileInfo?.nativeH3 && settings.denoise !== 1 && <button type="button" className="secondary-button" disabled={restorationPending} onClick={() => { changeSetting("denoise", 1); setPlan(undefined); setPreview(undefined); setApplication(undefined); generatedPromptBaselineRef.current = undefined; setError(undefined); setNotice("New video settings use Denoise 1.0. The saved plan and Run are unchanged."); }}>新規生成をDenoise 1.0にする</button>}{restoreError && <p className="form-hint" role="alert">{restoreError}</p>}<div className="video-control-grid"><label>Duration (ms)<input aria-label="Video duration" disabled={Boolean(verifiedCanvas)} type="number" min={profileInfo?.feihou ? 200 : profileInfo?.nativeH3 ? 208 : 500} max={profileInfo?.feihou ? 30000 : undefined} step={profileInfo?.feihou || profileInfo?.nativeH3 ? 1 : 500} value={settings.durationMs} onChange={(event) => changeSetting("durationMs", Number(event.target.value))} /></label><label>FPS<input aria-label="Video FPS" disabled={profileInfo?.nativeH3 || profileInfo?.feihou} type="number" min={1} max={120} value={settings.fps} onChange={(event) => changeSetting("fps", Number(event.target.value))} /></label><label>Codec<select className="studio-select" aria-label="Video codec" disabled={profileInfo?.nativeH3} value={settings.codec} onChange={(event) => changeSetting("codec", event.target.value)}><option value="h264">H.264</option><option value="h265">H.265</option><option value="vp9">VP9</option><option value="av1">AV1</option><option value="webm">WebM</option></select></label><label className="checkbox-field"><input type="checkbox" checked={settings.audio} onChange={(event) => changeSetting("audio", event.target.checked)} /> Audio</label>{localCfgControl && <label>CFG / Guidance<select className="studio-select" aria-label="Local CFG" value={String(localCfgValue ?? localCfgControl.default)} onChange={(event) => changeSetting("cfg", Number(event.target.value))}>{localCfgControl.values.map((value) => <option key={value} value={value}>{value}</option>)}</select><small><InlineHelp label="Local CFG guidance"><p>The verified local profile declares the available CFG values. The compiled default is {localCfgControl.default}; use the alternate value only when the selected LoRA variant calls for it.</p></InlineHelp></small></label>}</div><div className="video-control-grid">{!profileInfo?.nativeH3 && <><label>Variation<input aria-label="Video variation" type="number" min={0} max={1} step={0.05} value={settings.variation} onChange={(event) => changeSetting("variation", Number(event.target.value))} /></label><label>Strength<input aria-label="Video strength" type="number" min={0} max={1} step={0.05} value={settings.strength} onChange={(event) => changeSetting("strength", Number(event.target.value))} /></label></>}<label>Denoise<input aria-label="Video denoise" disabled={Boolean(profileInfo?.nativeH3)} type="number" min={0} max={1} step={0.05} value={settings.denoise} onChange={(event) => changeSetting("denoise", Number(event.target.value))} /></label><label>Seed<input aria-label="Video seed" type="number" value={settings.seed ?? ""} onChange={(event) => changeSetting("seed", event.target.value ? Number(event.target.value) : null)} /></label></div><VideoPostProcessControls postprocess={postprocess} onChange={(value) => changeSetting("postprocess", value)} available={profileInfo?.postprocessAvailable === true} unavailableReason={postprocessError} disabled={restorationPending} /></section>}
       {showInspectorSection("advanced") && <section className="video-inspector panel-card" data-inspector-section="advanced"><div className="llm-card-heading"><div><p className="eyebrow">02 / ADVANCED</p><h2>Stage and provider controls</h2></div><span className="status-badge quiet">Low frequency</span></div>
        {mode === "natural" && mediaFirst && <InlineHelp label="Stage and provider controls"><p>Prompt LLM is selected in the AI prompt section above. Video workflow and model controls remain separate.</p></InlineHelp>}
        {stageDefinitions.length > 0 ? <div className="video-stage-settings"><p className="eyebrow">STAGE SETTINGS</p>{stageDefinitions.map((stage) => <details key={stage.key} open><summary>{stage.label}</summary><div className="video-control-grid">{stage.settings.map((setting) => { const key = `${stage.key}.${setting.key}`; const value = settings.stageValues[key] ?? setting.value; return <label key={key}>{setting.label}{setting.kind === "boolean" ? <input aria-label={`${stage.label} ${setting.label}`} type="checkbox" checked={Boolean(value)} onChange={(event) => setSettings((current) => ({ ...current, stageValues: { ...current.stageValues, [key]: event.target.checked } }))} /> : <input aria-label={`${stage.label} ${setting.label}`} type={setting.kind === "number" ? "number" : "text"} value={String(value ?? "")} min={setting.min} max={setting.max} step={setting.step} onChange={(event) => setSettings((current) => ({ ...current, stageValues: { ...current.stageValues, [key]: setting.kind === "number" ? Number(event.target.value) : event.target.value } }))} />}</label>; })}</div></details>)}</div> : <p className="form-hint" role="status">{capabilitiesLoaded ? "This workflow does not expose advanced stage controls." : "Checking advanced video controls."}</p>}
      </section>}
    {showInspectorSection("inputs") && <section className="video-bindings panel-card" data-inspector-section="inputs">
      <div className="llm-card-heading"><div><p className="eyebrow">03 / REFERENCES</p><h2>Media inputs <InlineHelp label="Media inputs"><p>Ready media keeps its server label, MIME type, and checksum. Names are for asset management and are never injected into the prompt.</p><p>Images default to First frame (I2V), videos to Video input (V2V). Choose another role below.</p></InlineHelp></h2></div><span className="status-badge quiet">Scoped Assets</span></div>
      <div className="video-input-mode" aria-label="Video input mode"><span>Input mode</span><strong>{generationMode}</strong><small>{generationModeDetail}</small></div>
      {mediaFirst && mediaDropZone}
      <div className="video-binding-grid">{roleSlots.filter(slot => slot.enabled !== false).map((slot) => {
        const slotAssets = bindableAssets.filter((asset) => asset.mediaType === slot.media && mimeMatches(asset, slot.media));
        const savedOutput = bindingSourcePins[slot.role] && !slotAssets.some((asset) => asset.assetId === bindings[slot.role]);
        return <label key={slot.role}>{slot.label}
          <select aria-label={`${slot.label} asset`} value={savedOutput ? "__saved_output__" : bindings[slot.role] ?? ""} onChange={(event) => updateBinding(slot.role, event.target.value)}>
            <option value="">No asset</option>
            {savedOutput && <option value="__saved_output__" disabled>Saved output</option>}
            {slotAssets.map((asset) => <option key={asset.assetId} value={asset.assetId}>{asset.label} · {readableMime(asset)}</option>)}
          </select>
        </label>;
      })}</div>
      {currentBindings.length > 0 && <div className="video-binding-chips">{currentBindings.map((binding) => {
        const asset = binding.assetId ? allAssets.find((item) => item.assetId === binding.assetId) : undefined;
        const renaming = Boolean(asset && renamingAssetId === asset.assetId);
        return <article key={binding.role} className="evidence-chip verified">
          <div><strong>{binding.label}</strong><small>{binding.mimeType} · checksum {shortChecksum(binding.sourceChecksum ?? "")}</small></div>
          {binding.assetId
            ? <label className="video-binding-role">Role<select aria-label={`Role for ${binding.label}`} value={binding.role} onChange={(event) => event.target.value ? updateBinding(event.target.value, binding.assetId!) : updateBinding(binding.role, "")}><option value="">Detached</option>{roleSlots.filter((slot) => slot.media === binding.mediaKind && isReady(slot.verification ?? "verified", Boolean(slot.enabled ?? true), allowSimulation)).map((slot) => <option key={slot.role} value={slot.role}>{slot.label}</option>)}</select></label>
            : <button type="button" className="text-button tiny" onClick={() => updateBinding(binding.role, "")}>Detach {binding.label}</button>}
          {asset && (renaming ? <form className="video-asset-rename" aria-label={`Rename ${asset.label}`} onSubmit={(event) => { event.preventDefault(); void renameLocalAsset(asset); }} onClick={(event) => event.stopPropagation()}>
            <input aria-label="Video asset name" value={renameAssetValue} maxLength={160} autoFocus onChange={(event) => setRenameAssetValue(event.target.value)} />
            <button className="text-button tiny" type="submit" disabled={renameAssetBusy || !renameAssetValue.trim()}>Save</button>
            <button className="text-button tiny" type="button" disabled={renameAssetBusy} onClick={() => setRenamingAssetId(undefined)}>Cancel</button>
          </form> : <button className="text-button tiny" type="button" onClick={(event) => { event.stopPropagation(); setRenamingAssetId(asset.assetId); setRenameAssetValue(asset.label); }}>Rename</button>)}
        </article>;
      })}</div>}
    </section>}
    {!mediaFirst && <>
    {consolidatedPrimary ? (
            <section className="video-plan panel-card" aria-label="Video generation details">
        <div className="llm-card-heading"><div><p className="eyebrow">04 / GENERATION</p><h2>{plan?.label ?? "Generation details"}</h2></div><span className={`status-badge ${plan ? "active" : "quiet"}`}>{plan ? (application?.status === "confirmed" ? "Queued" : plan.status) : "Ready when you are"}</span></div>
        {!plan ? null : <div className="video-generation-details"><p>{plan.prompt}</p>{plan.promptProvenance && <div className="video-provenance-summary" aria-label="Prompt provenance"><p className="eyebrow">PROMPT PROVENANCE</p><div className="video-provenance-chips"><span className="evidence-chip verified">{plan.promptProvenance.source}</span><span>{plan.provider ?? "Assistant provider"} · {plan.model}</span><span>{plan.promptProvenance.contextRefs.length} typed context refs</span><span>Input {shortChecksum(plan.promptProvenance.inputChecksum)} · Output {shortChecksum(plan.promptProvenance.outputChecksum)}</span>{plan.promptProvenance.parentPromptRevisionId && <span>Revision lineage preserved</span>}</div></div>}{preview && <div className="video-validation-summary" role="status"><span className={`status-badge ${preview.status === "valid" ? "ready" : "warning"}`}>{preview.status === "valid" ? "Validated" : "Needs attention"}</span>{preview.checks.map((check) => <span key={check.label} className={check.ok ? "check-ok" : "check-error"}>{check.ok ? "✓" : "!"} {check.label}</span>)}</div>}{application && <p className="form-hint">Workflow pinned{application.status === "confirmed" ? " · Run queued" : " · preparing Run"}.</p>}</div>}
      </section>
    ) : (
      <section className="video-plan panel-card"><div className="llm-card-heading"><div><p className="eyebrow">04 / PREVIEW &amp; APPLY</p><h2>{plan?.label ?? "Prompt preview"} <InlineHelp label="Prompt preview"><p>The same prompt can be generated with LLM assistance or written manually. Preview is deterministic and creates no Run.</p></InlineHelp></h2></div><span className={`status-badge ${plan ? "active" : "quiet"}`}>{plan ? plan.status : "Awaiting plan"}</span></div>{plan?.promptProvenance && <div className="video-provenance-summary" aria-label="Prompt provenance"><p className="eyebrow">PROMPT PROVENANCE</p><div className="video-provenance-chips"><span className="evidence-chip verified">{plan.promptProvenance.source}</span><span>{plan.provider ?? "Assistant provider"} ? {plan.model}</span><span>{plan.promptProvenance.contextRefs.length} typed context refs</span><span>Input {shortChecksum(plan.promptProvenance.inputChecksum)} ? Output {shortChecksum(plan.promptProvenance.outputChecksum)}</span>{plan.promptProvenance.parentPromptRevisionId && <span>Revision lineage preserved</span>}</div></div>}{!plan ? <div className="llm-empty-plan"><span className="empty-icon">◌</span><div><h3>Build a plan to preview motion.</h3></div></div> : <div className="video-plan-split"><div><label className="field-label" htmlFor="video-preview-text">Editable prompt preview</label><textarea className="studio-textarea" id="video-preview-text" aria-label="Editable video prompt preview" value={editedPrompt} readOnly={!editing} onChange={(event) => setEditedPrompt(event.target.value)} rows={9} /><div className="video-actions"><button className="secondary-button" type="button" onClick={() => setEditing((current) => !current)}>{editing ? "Stop editing" : "Edit prompt"}</button>{editing && <button className="secondary-button" type="button" onClick={() => void saveEditedPlan()} disabled={busy || !editedPrompt.trim()}>Save edited plan</button>}<button className="primary-button" type="button" onClick={() => void createPreview()} disabled={busy || editing}>{preview ? "Refresh preview" : "Preview prompt"}</button></div></div><div className="video-preview-summary"><p className="eyebrow">TYPED PREVIEW</p>{preview ? <><span className={`status-badge ${preview.status === "valid" ? "ready" : "warning"}`}>{preview.status === "valid" ? "Validated" : "Needs attention"}</span><p>{preview.prompt || editedPrompt}</p><ul>{preview.checks.map((check) => <li key={check.label} className={check.ok ? "check-ok" : "check-error"}>{check.ok ? "✓" : "!"} {check.label} · {check.detail}</li>)}</ul></> : null}</div></div>}{preview?.status === "valid" && <div className="video-apply-bar"><button className="secondary-button" type="button" onClick={() => void apply()} disabled={busy || Boolean(application)}>Apply workflow proposal</button><span>{application ? "Proposal ready for explicit confirmation" : "Review the typed workflow changes before applying."}</span></div>}{application && <div className="video-confirm-bar"><div><strong>Workflow proposal ready</strong><p>{application.workflow} · {application.model}{application.adapter ? ` · ${application.adapter}` : ""}{application.semanticDiff?.length ? ` · ${application.semanticDiff.length} changes` : ""}</p></div><button className="primary-button" type="button" onClick={() => void confirm()} disabled={!canRun || busy}>Confirm &amp; Queue</button></div>}</section>
    )}
    <section className="video-activity panel-card"><div className="llm-card-heading"><div><p className="eyebrow">05 / SHARED RUNS</p><h2>Video Activity</h2></div><div><button className="text-button" onClick={() => setHistoryOpen((current) => !current)}>{historyOpen ? "Close history" : "Open history"}</button><button className="text-button" onClick={() => void refreshHistory()} disabled={busy}>Refresh ↻</button></div></div>{historyOpen && <div className="video-job-list">{historyPlans.length > 0 && <section className="video-plan-history" aria-label="Reusable video prompt history"><p className="eyebrow">PROMPT HISTORY / REUSE</p>{historyPlans.map((historyPlan) => <article key={historyPlan.id} className="video-job-row video-history-plan"><div className="video-job-copy"><strong>{historyPlan.label}</strong><small>{historyPlan.promptProvenance ? `${historyPlan.promptProvenance.source} assistant revision · ${historyPlan.provider ?? "Provider selected"}` : "Manual plan · no Assistant revision"}</small>{historyPlan.settings.stageValues["feihou.saved_refmod_id"] && <small>{(() => { const values = historyPlan.settings.stageValues; const item = savedRefmods.find(entry => entry.refmodId === values["feihou.saved_refmod_id"] && entry.revision === values["feihou.saved_refmod_revision"] && entry.sha256 === values["feihou.saved_refmod_sha256"] && entry.sourceChecksum === values["feihou.saved_refmod_source_checksum"]); return `保存済み RefMod · ${item ? savedRefmodLabel(item) : "利用不可"} · revision ${values["feihou.saved_refmod_revision"]}`; })()}</small>}</div><button className="secondary-button tiny" onClick={() => void reusePlan(historyPlan)} disabled={busy || !historyPlan.promptProvenance || !hasSha256(historyPlan.planChecksum) || !hasSha256(historyPlan.promptProvenance?.outputChecksum)}>Reuse with current controls</button></article>)}</section>}{historyPlans.length === 0 && jobs.length === 0 ? <p className="llm-muted">No video history yet. Confirmed Runs and reusable prompt revisions appear here.</p> : jobs.map((job) => <article key={job.id} className="video-job-row"><div className="video-job-copy"><strong>{job.label}</strong><span className={`status-badge ${job.status === "succeeded" ? "ready" : job.status === "failed" || job.status === "quarantined" ? "warning" : "active"}`}>{jobLabel(job.status)} · {job.progress}%</span>{job.workflow && <small>{job.workflow}</small>}{h3MethodLabel(job.generationMethod, job.relayHires) && <small>{h3MethodLabel(job.generationMethod, job.relayHires)}{job.generationMethod === "h3_turbo" && [4, 6, 8].includes(job.turboSteps ?? 0) ? ` · ${job.turboSteps} steps` : ""}</small>}</div>{job.output ? <div className="video-output-meta"><span>{job.output.durationMs ? `${Math.round(job.output.durationMs / 100) / 10}s` : "Duration pending"}</span><span>{job.output.hasAudio ? "Audio" : "No audio"}</span><span>{job.output.codec ?? "Codec pending"}</span></div> : <div className="video-job-actions">{!jobTerminal(job.status) && <button className="secondary-button tiny" onClick={() => void cancel(job.id)}>Cancel</button>}{job.status === "failed" && <button className="secondary-button tiny" onClick={() => void retry(job.id)}>Retry</button>}</div>}{job.output && <VideoOutputSwitcher key={`${job.id}:${job.output.runId ?? ""}:${job.output.outputVersionId ?? ""}`} job={job} label="Generated video output" className="video-output-player" loadAssetMedia={loadAssetMedia} />}</article>)}</div>}</section>
    {jobs.find((job) => job.status === "succeeded" && job.output) && <section className="video-output panel-card" aria-label="Video output and provenance"><p className="eyebrow">OUTPUT / PROVENANCE</p>{(() => { const outputJob = jobs.find((job) => job.status === "succeeded" && job.output); if (!outputJob?.output) return null; return <><div className="video-output-layout"><VideoOutputSwitcher key={`${outputJob.id}:${outputJob.output.runId ?? ""}:${outputJob.output.outputVersionId ?? ""}`} job={outputJob} label="Latest generated video" className="video-output-player large" loadAssetMedia={loadAssetMedia} /><div><h2>{outputJob.output.label}</h2><p>{outputJob.output.durationMs ? `${Math.round(outputJob.output.durationMs / 100) / 10}s` : "Duration pending"} · {outputJob.output.fps ?? "—"} fps · {outputJob.output.codec ?? "codec pending"}</p><p>{outputJob.output.hasAudio ? "Audio included" : "No audio"} · Immutable output is linked to the shared Run and Asset history.</p>{outputJob.output.posterEnabled !== false && <p className="video-poster-meta">Poster ? {outputJob.output.posterMode === "timestamp" && outputJob.output.posterTimestampMs != null ? `${outputJob.output.posterTimestampMs} ms` : outputJob.output.posterMode === "source_asset" ? "Source asset" : "First frame"}</p>}{outputJob.provenance?.map((item) => <span key={item} className="evidence-chip verified">{item}</span>)}{onOpenGallery && <button className="text-button" onClick={onOpenGallery}>Open Gallery ↗</button>}</div></div></>; })()}</section>}
    </>}
      </div>
    </div>
    {effectiveRecommendationPresetRefs.length > 0 && <section className="video-inspector panel-card" aria-label="Catalog recommendations"><div className="llm-card-heading"><div><p className="eyebrow">CATALOG / RECOMMENDATIONS</p><h2>Optional source settings <InlineHelp label="Catalog recommendations"><p>Recommendations are resolved from the pinned Preset revisions. Your draft prompt remains the base and unsupported settings stay in the trace.</p></InlineHelp></h2></div><span className="status-badge quiet">Pinned revisions</span></div><div className="video-control-grid"><label className="checkbox-field"><input type="checkbox" checked={recommendationModelSettingsEnabled === true} onChange={(event) => setRecommendationModelSettingsEnabled(event.target.checked)} /> Apply model settings</label><label className="checkbox-field"><input type="checkbox" checked={recommendationModelPromptEnabled === true} onChange={(event) => setRecommendationModelPromptEnabled(event.target.checked)} /> Apply model prompt overlay</label></div></section>}
    {effectiveRecommendationPresetRefs.length > 0 && [...selectedH3Loras.map((item) => item.adapterId), ...selectedLocalLoras.map((item) => item.adapterId)].length > 0 && <section className="video-inspector panel-card" aria-label="Recommendation LoRA switches"><p className="eyebrow">LORA RECOMMENDATION SWITCHES</p>{Array.from(new Set([...selectedH3Loras.map((item) => item.adapterId), ...selectedLocalLoras.map((item) => item.adapterId)])).map((adapterId) => { const current = recommendationLoraSwitches[adapterId] ?? {}; const label = h3LoraOptions.find((item) => item.id === adapterId)?.label ?? localLoraOptions.find((item) => item.id === adapterId)?.label ?? "Selected LoRA"; return <div key={adapterId} className="video-control-grid"><span>{label}</span><label className="checkbox-field"><input type="checkbox" checked={current.settingsEnabled === true} onChange={(event) => setRecommendationLoraSwitches((items) => ({ ...items, [adapterId]: { ...items[adapterId], settingsEnabled: event.target.checked } }))} /> Apply settings</label><label className="checkbox-field"><input type="checkbox" checked={current.promptEnabled === true} onChange={(event) => setRecommendationLoraSwitches((items) => ({ ...items, [adapterId]: { ...items[adapterId], promptEnabled: event.target.checked } }))} /> Apply prompt</label></div>; })}</section>}
    {localShapeError && <p className="form-hint" role="alert">{localShapeError}</p>}
    {h3PresetControls}
    {localLoraControls}
    </fieldset>
  </div>;
}
