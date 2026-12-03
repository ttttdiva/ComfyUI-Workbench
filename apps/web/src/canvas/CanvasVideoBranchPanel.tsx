import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import type { CanvasNode, CanvasVideoBranchSubmit } from "../api/canvasTypes";
import type { ProtectedMediaLoader } from "../Gallery";
import { scopedMediaRoute } from "../Gallery";
import type { VideoCapabilities, VideoCapability, VideoProfile, VideoWorkflowOption } from "../api/videoTypes";
import { Button, Dialog, Field, Notice, Select, Textarea } from "../StudioPrimitives";

export interface CanvasVideoBranchProfile {
  profile: VideoProfile;
  selectorId: string;
  workflow?: VideoWorkflowOption;
  capability?: VideoCapability;
}

export interface CanvasVideoBranchPanelProps {
  parent: CanvasNode;
  capabilities: VideoCapabilities;
  profiles: VideoProfile[];
  loadAssetMedia?: ProtectedMediaLoader;
  onSubmit: (draft: CanvasVideoBranchSubmit) => Promise<void> | void;
  onClose: () => void;
  initialInstruction?: string;
}

type SourceMediaState = {
  status: "loading" | "ready" | "error";
  url?: string;
  width?: number;
  height?: number;
  error?: string;
};

function sourcePreviewUrl(parent: CanvasNode): string | undefined {
  const output = parent.currentOutput;
  if (!output) return undefined;
  if (output.previewUrl?.startsWith("blob:") || output.previewUrl?.startsWith("data:")) return output.previewUrl;
  const safePreviewUrl = scopedMediaRoute(output.previewUrl ?? undefined);
  const assetCandidate = output.assetId ?? (output.sourceType === "asset" ? output.sourceId : undefined);
  const assetId = assetCandidate && /^ast_[A-Za-z0-9_-]+$/.test(assetCandidate) ? assetCandidate : undefined;
  if (safePreviewUrl) {
    const previewAssetId = safePreviewUrl.match(/^\/api\/v1\/assets\/(ast_[A-Za-z0-9_-]+)\/content$/)?.[1];
    if (assetId && previewAssetId === assetId) return safePreviewUrl;
  }
  return assetId ? `/api/v1/assets/${assetId}/content` : undefined;
}

function useSourceMedia(parent: CanvasNode, loadAssetMedia?: ProtectedMediaLoader): SourceMediaState {
  const sourceUrl = sourcePreviewUrl(parent);
  const [media, setMedia] = useState<SourceMediaState>(() => sourceUrl ? { status: "loading" } : { status: "error", error: "The selected Canvas output has no protected preview." });
  const epochRef = useRef(0);

  useEffect(() => {
    const epoch = ++epochRef.current;
    let active = true;
    let objectUrl: string | undefined;
    const publish = (next: SourceMediaState) => {
      if (active && epochRef.current === epoch) setMedia(next);
    };
    if (!sourceUrl) {
      publish({ status: "error", error: "The selected Canvas output has no protected preview." });
      return () => { active = false; };
    }
    publish({ status: "loading" });
    const resolvedAlready = sourceUrl.startsWith("blob:") || sourceUrl.startsWith("data:");
    const resolve = async () => {
      let resolvedUrl = sourceUrl;
      if (loadAssetMedia && !resolvedAlready) {
        const blob = await loadAssetMedia(sourceUrl);
        if (!active || epochRef.current !== epoch) return;
        objectUrl = URL.createObjectURL(blob);
        resolvedUrl = objectUrl;
      }
      await new Promise<void>((resolveImage, rejectImage) => {
        const image = new Image();
        image.onload = () => {
          if (!active || epochRef.current !== epoch) { resolveImage(); return; }
          const width = image.naturalWidth || image.width;
          const height = image.naturalHeight || image.height;
          if (!(width > 0 && height > 0)) { rejectImage(new Error("Source image dimensions are unavailable.")); return; }
          publish({ status: "ready", url: resolvedUrl, width, height });
          resolveImage();
        };
        image.onerror = () => rejectImage(new Error("Source image could not be decoded."));
        image.src = resolvedUrl;
      });
    };
    void resolve().catch((reason: unknown) => {
      if (active && epochRef.current === epoch) publish({ status: "error", error: reason instanceof Error ? reason.message : "Source preview unavailable." });
    });
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [loadAssetMedia, sourceUrl]);
  return media;
}

function roleNames(evidence: Pick<VideoProfile, "supportedBindingRoles"> | Pick<VideoCapability, "supportedBindingRoles">): string[] {
  return (evidence.supportedBindingRoles ?? []).flatMap((item) => {
    if (typeof item === "string") return [item];
    return typeof item.role === "string" && item.enabled !== false && item.verification !== "blocked" && item.verification !== "unverified" ? [item.role] : [];
  });
}

function hasFirstFrame(evidence: Pick<VideoProfile, "supportedBindingRoles"> | Pick<VideoCapability, "supportedBindingRoles">): boolean {
  return roleNames(evidence).includes("first_frame");
}

function capabilitySupportsI2VA(capability: VideoCapability): boolean {
  const name = capability.name?.toLowerCase();
  const mode = capability.mode;
  return name === "image_to_video" || name === "i2va" || mode === "I2VA" || capability.capabilities?.includes("image_to_video") === true || capability.capabilities?.includes("i2va") === true;
}

function isLocalI2VA(profile: VideoProfile): boolean {
  return profile.runtimeKind === "local_comfy" || profile.adapterId?.startsWith("wad_h3_native_") === true;
}

function capabilityForProfile(profile: VideoProfile, capabilities: VideoCapabilities): VideoCapability | undefined {
  const capabilityIds = profile.capabilityIds ?? [];
  if (capabilityIds.length === 0) return undefined;
  const matches = capabilities.capabilities.filter((item) => capabilityIds.includes(item.key)
    && item.enabled
    && item.verification === "verified"
    && capabilitySupportsI2VA(item)
    && hasFirstFrame(item));
  return matches.length === 1 ? matches[0] : undefined;
}

/** Return only server evidence that can safely drive Canvas I2VA branching. */
export function verifiedCanvasI2VAProfiles(capabilities: VideoCapabilities, profiles: VideoProfile[]): CanvasVideoBranchProfile[] {
  return profiles.flatMap((profile) => {
    if (!profile.enabled || profile.verification !== "verified") return [];
    const selectorId = profile.workflowSelectorId;
    if (!selectorId) return [];
    if (profile.mode !== "I2VA" || profile.nativeH3 !== true || !hasFirstFrame(profile) || !isLocalI2VA(profile)) return [];
    const workflow = capabilities.workflows.find((item) => item.value === selectorId);
    if (workflow && (!workflow.enabled || workflow.verification !== "verified")) return [];
    const capability = capabilityForProfile(profile, capabilities);
    if (!capability) return [];
    return [{ profile, selectorId, workflow, capability }];
  });
}

/** Reasons are shown alongside the picker so an unverified FL2VA entry is
 * understandable without making remote MiniMax availability a local gate. */
export function unavailableCanvasVideoReasons(capabilities: VideoCapabilities, profiles: VideoProfile[]): string[] {
  const rows = [
    ...profiles.map((profile) => ({ mode: profile.mode, runtimeKind: profile.runtimeKind, available: profile.enabled && profile.verification === "verified" && profile.nativeH3 === true })),
    ...capabilities.capabilities.map((capability) => ({ mode: capability.mode, runtimeKind: undefined, available: capability.enabled && capability.verification === "verified" && capability.nativeH3 === true })),
  ];
  const reasons: string[] = [];
  if (rows.some((row) => row.mode === "FL2VA" && !row.available)) reasons.push("FL2VA is unavailable because its workflow evidence is not verified.");
  if (rows.some((row) => row.runtimeKind === "minimax_api_v2" && !row.available)) reasons.push("Remote MiniMax V2 is unavailable for this Project; local H3 I2VA remains available when verified.");
  return reasons;
}

function profileSettings(profile: VideoProfile): Record<string, string | number | boolean> {
  // The selector owns executor defaults such as H3's fixed denoise. Canvas
  // accepts only media controls; forwarding the full profile default bag
  // makes the real API reject an otherwise verified I2VA branch.
  const mediaControls = new Set(["duration_ms", "frame_count", "width", "height", "fps", "codec", "audio", "audio_enabled", "audio_codec", "sample_rate_hz", "channels", "poster_enabled", "poster_mode"]);
  const settings: Record<string, string | number | boolean> = Object.fromEntries(
    Object.entries(profile.defaults ?? {}).filter(([key]) => mediaControls.has(key)),
  );
  if (typeof profile.durationMs === "number") settings.duration_ms = profile.durationMs;
  if (typeof profile.fps === "number") settings.fps = profile.fps;
  if (profile.codec) settings.codec = profile.codec;
  if (typeof profile.audio === "boolean") settings.audio = profile.audio;
  return settings;
}

function profileSummary(profile: VideoProfile): string {
  return [
    typeof profile.durationMs === "number" ? `${profile.durationMs / 1000}s` : undefined,
    typeof profile.fps === "number" ? `${profile.fps} fps` : undefined,
    profile.codec,
  ].filter(Boolean).join(" · ");
}

export function CanvasVideoBranchPanel({ parent, capabilities, profiles, loadAssetMedia, onSubmit, onClose, initialInstruction }: CanvasVideoBranchPanelProps) {
  const options = useMemo(() => verifiedCanvasI2VAProfiles(capabilities, profiles), [capabilities, profiles]);
  const [selectorId, setSelectorId] = useState(options[0]?.selectorId ?? "");
  const [instruction, setInstruction] = useState(initialInstruction ?? parent.instruction ?? "");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string>();
  const previousSourceRef = useRef(`${parent.nodeId}:${parent.currentOutput?.bindingId ?? ""}:${parent.currentOutput?.sourceType ?? ""}:${parent.currentOutput?.sourceId ?? ""}:${parent.currentOutput?.assetId ?? ""}:${parent.currentOutput?.outputVersionId ?? ""}:${parent.currentOutput?.sourceChecksum ?? ""}`);
  const source = useSourceMedia(parent, loadAssetMedia);
  const selected = options.find((item) => item.selectorId === selectorId) ?? options[0];
  const reasons = useMemo(() => unavailableCanvasVideoReasons(capabilities, profiles), [capabilities, profiles]);
  const sourceReady = Boolean(source.url && source.width && source.height);
  const canSubmit = Boolean(selected && sourceReady && instruction.trim() && !submitting);

  useEffect(() => {
    const identity = `${parent.nodeId}:${parent.currentOutput?.bindingId ?? ""}:${parent.currentOutput?.sourceType ?? ""}:${parent.currentOutput?.sourceId ?? ""}:${parent.currentOutput?.assetId ?? ""}:${parent.currentOutput?.outputVersionId ?? ""}:${parent.currentOutput?.sourceChecksum ?? ""}`;
    if (previousSourceRef.current === identity) return;
    previousSourceRef.current = identity;
    setInstruction(initialInstruction ?? parent.instruction ?? "");
    setSelectorId(options[0]?.selectorId ?? "");
    setError(undefined);
  }, [initialInstruction, options, parent, parent.currentOutput?.assetId, parent.currentOutput?.bindingId, parent.currentOutput?.outputVersionId, parent.currentOutput?.sourceChecksum, parent.currentOutput?.sourceId, parent.currentOutput?.sourceType]);

  const submit = async () => {
    if (!canSubmit || !selected) return;
    setSubmitting(true);
    setError(undefined);
    try {
      await onSubmit({ operation: "video_i2va", instruction: instruction.trim(), workflowSelectorId: selected.selectorId, generationSettings: profileSettings(selected.profile) });
    } catch (reason: unknown) {
      setError(reason instanceof Error && reason.message ? reason.message : "The Canvas video branch could not be submitted.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Dialog title={`Create video from ${parent.title}`} onClose={submitting ? undefined : onClose} className="canvas-image-branch-dialog canvas-video-branch-dialog">
      <div className="canvas-image-branch-panel canvas-video-branch-panel" data-source-status={source.status}>
        {error && <Notice tone="danger" role="alert">{error}</Notice>}
        <div className="canvas-image-branch-source">
          <div className="canvas-image-branch-source-preview" style={{ aspectRatio: source.width && source.height ? `${source.width} / ${source.height}` : undefined } as CSSProperties}>
            {source.url ? <img src={source.url} alt={`Source: ${parent.title}`} /> : <span>{source.status === "error" ? "Source preview unavailable" : "Loading source preview…"}</span>}
          </div>
          <div><strong>{parent.title}</strong><small>{source.width && source.height ? `${source.width} × ${source.height}` : source.error ?? "Protected source preview"}</small><small>Source remains unchanged; the child stores its own video output.</small></div>
        </div>

        {options.length > 0 ? <Field label="Video profile" htmlFor="canvas-video-branch-profile" hint="Only verified local H3 I2VA profiles can create a Canvas video child.">
          <Select id="canvas-video-branch-profile" value={selected?.selectorId ?? ""} disabled={submitting} onChange={(event) => { setSelectorId(event.target.value); setError(undefined); }}>
            {options.map((item) => <option key={item.selectorId} value={item.selectorId}>{item.profile.label}{profileSummary(item.profile) ? ` · ${profileSummary(item.profile)}` : ""}</option>)}
          </Select>
        </Field> : <Notice tone="warning">No verified local H3 I2VA profile is available in this Project.</Notice>}
        {selected && <div className="canvas-video-branch-evidence" role="status"><strong>{selected.profile.label}</strong><span>Verified local I2VA · first frame from the selected Canvas output</span>{profileSummary(selected.profile) && <small>{profileSummary(selected.profile)}</small>}</div>}
        {reasons.map((reason) => <Notice key={reason} tone="warning">{reason}</Notice>)}

        <Field label="Instruction" htmlFor="canvas-video-branch-instruction" required hint="Describe the motion while keeping the selected image as the first frame.">
          <Textarea id="canvas-video-branch-instruction" rows={4} value={instruction} disabled={submitting} onChange={(event) => setInstruction(event.target.value)} />
        </Field>
        {!sourceReady && <Notice tone="warning">The source image is still loading. Generate becomes available after its protected preview is decoded.</Notice>}
        <div className="canvas-image-branch-actions">
          <Button onClick={onClose} disabled={submitting}>Cancel</Button>
          <Button variant="primary" loading={submitting} disabled={!canSubmit} onClick={() => void submit()}>Generate video</Button>
        </div>
      </div>
    </Dialog>
  );
}

export default CanvasVideoBranchPanel;
