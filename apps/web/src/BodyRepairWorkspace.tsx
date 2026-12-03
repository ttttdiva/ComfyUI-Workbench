import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Job } from "./api/types";
import type {
  BodyRepairCapability,
  BodyRepairGenerateSettings,
  BodyRepairPlan,
  BodyRepairStatus,
  ImageGenerationApiClient,
} from "./api/imageGenerationTypes";
import type { ProtectedMediaLoader } from "./Gallery";
import { ImageMaskEditor, type ImageMaskEditorHandle } from "./components/ImageMaskEditor";

const PLAN_STORAGE_PREFIX = "generation-studio:body-repair:";
const ACTIVE_PLAN_STATUSES: readonly BodyRepairStatus[] = [
  "detect_queued",
  "detecting",
  "analyze_queued",
  "analyzing",
  "generating",
];
const DEFAULT_SETTINGS: BodyRepairGenerateSettings = {
  prompt: "",
  negativePrompt: "",
  denoise: 0.65,
  repairStrength: 1,
  featherPx: 16,
  structureGuideEnabled: true,
  structureStrength: 0.55,
};

interface BodyRepairWorkspaceProps {
  sourceJob: Job;
  apiClient: ImageGenerationApiClient;
  loadAssetMedia?: ProtectedMediaLoader;
  onJobCreated: (job: Job) => void;
  onClose: () => void;
}

function readStoredPlanId(sourceOutputVersionId: string): string | undefined {
  if (typeof window === "undefined") return undefined;
  try {
    const value = window.sessionStorage.getItem(`${PLAN_STORAGE_PREFIX}${sourceOutputVersionId}`) ?? undefined;
    return value?.startsWith("brp_") ? value : undefined;
  } catch {
    return undefined;
  }
}

function writeStoredPlanId(sourceOutputVersionId: string, planId: string) {
  if (typeof window === "undefined" || !planId.startsWith("brp_")) return;
  try { window.sessionStorage.setItem(`${PLAN_STORAGE_PREFIX}${sourceOutputVersionId}`, planId); } catch { /* optional storage */ }
}

function clearStoredPlanId(sourceOutputVersionId: string) {
  if (typeof window === "undefined") return;
  try { window.sessionStorage.removeItem(`${PLAN_STORAGE_PREFIX}${sourceOutputVersionId}`); } catch { /* optional storage */ }
}

function canonicalAssetUrl(assetId: string | undefined): string | undefined {
  return assetId && /^ast_[A-Za-z0-9_-]+$/.test(assetId)
    ? `/api/v1/assets/${assetId}/content`
    : undefined;
}

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error && error.message ? error.message : fallback;
}

function useProtectedImage(url: string | undefined, loader: ProtectedMediaLoader | undefined) {
  const [mediaUrl, setMediaUrl] = useState<string | undefined>(() => loader ? undefined : url);
  const [error, setError] = useState(false);
  useEffect(() => {
    let active = true;
    let objectUrl: string | undefined;
    setError(false);
    setMediaUrl(loader ? undefined : url);
    if (!url || !loader) return () => { active = false; };
    void loader(url).then((blob) => {
      if (!active) return;
      objectUrl = URL.createObjectURL(blob);
      setMediaUrl(objectUrl);
    }).catch(() => { if (active) setError(true); });
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [loader, url]);
  return { mediaUrl, error };
}

function statusLabel(status: BodyRepairStatus | undefined): string {
  switch (status) {
    case "detect_queued": return "Detection queued";
    case "detecting": return "Detecting people";
    case "awaiting_target": return "Choose a person";
    case "analyze_queued": return "Analysis queued";
    case "analyzing": return "Analyzing body pose";
    case "ready": return "Ready to repair";
    case "generating": return "Repair rendering";
    case "completed": return "Repair complete";
    case "failed": return "Repair needs attention";
    default: return "Preparing Body Repair";
  }
}

function statusTone(status: BodyRepairStatus | undefined): "active" | "ready" | "warning" | "quiet" {
  if (status === "completed" || status === "ready") return "ready";
  if (status === "failed") return "warning";
  if (status === "awaiting_target") return "quiet";
  return "active";
}

function defaultCapability(): BodyRepairCapability {
  return { enabled: false, sam31Ready: false, sam3dReady: false, animaInpaintReady: false, structureGuideReady: false, issues: [] };
}

function BodyRepairPersonCard({ person, busy, loadAssetMedia, onSelect }: { person: BodyRepairPlan["persons"][number]; busy: boolean; loadAssetMedia?: ProtectedMediaLoader; onSelect: () => void }) {
  const media = useProtectedImage(person.maskContentUrl, loadAssetMedia);
  return <button type="button" className="body-repair-person-card" onClick={onSelect} disabled={busy} aria-label={`Select person ${person.personIndex + 1}`}>
    {media.mediaUrl ? <img src={media.mediaUrl} alt={`Person ${person.personIndex + 1} mask`} /> : <span className="body-repair-person-placeholder">Person {person.personIndex + 1}</span>}
    <span>Person {person.personIndex + 1}</span>
    <small>{Math.round(person.areaRatio * 100)}% of image</small>
  </button>;
}

/**
 * Gallery-derived Body Repair editor.  The browser owns only an opaque plan
 * identity and a binary mask canvas; model, graph, and storage details remain
 * server-owned by the semantic Body Repair API.
 */
export function BodyRepairWorkspace({ sourceJob, apiClient, loadAssetMedia, onJobCreated, onClose }: BodyRepairWorkspaceProps) {
  const sourceOutputVersionId = sourceJob.outputVersionId;
  const sourceRoute = sourceJob.output?.assetRoute ?? canonicalAssetUrl(sourceJob.assetId);
  const [capability, setCapability] = useState<BodyRepairCapability>();
  const [plan, setPlan] = useState<BodyRepairPlan>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [showInferred, setShowInferred] = useState(true);
  const [maskDirty, setMaskDirty] = useState(false);
  const [maskEditorResetKey, setMaskEditorResetKey] = useState(0);
  const [maskResetToAuto, setMaskResetToAuto] = useState(false);
  const [settings, setSettings] = useState<BodyRepairGenerateSettings>(DEFAULT_SETTINGS);
  const [sourceMedia, setSourceMedia] = useState<string | undefined>(() => loadAssetMedia ? undefined : sourceRoute);
  const [sourceMediaError, setSourceMediaError] = useState(false);
  const maskEditorRef = useRef<ImageMaskEditorHandle>(null);
  const planRequestRef = useRef(0);

  const inferredMedia = useProtectedImage(plan?.overlayContentUrl ?? plan?.inferredMaskContentUrl, loadAssetMedia);

  useEffect(() => {
    let active = true;
    let objectUrl: string | undefined;
    setSourceMediaError(false);
    setSourceMedia(loadAssetMedia ? undefined : sourceRoute);
    if (!sourceRoute || !loadAssetMedia) return () => { active = false; };
    void loadAssetMedia(sourceRoute).then((blob) => {
      if (!active) return;
      objectUrl = URL.createObjectURL(blob);
      setSourceMedia(objectUrl);
    }).catch(() => { if (active) setSourceMediaError(true); });
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [loadAssetMedia, sourceRoute]);

  useEffect(() => {
    let active = true;
    const load = async () => {
      if (!apiClient.getBodyRepairCapability) {
        setCapability(defaultCapability());
        setError("Body Repair capability discovery is unavailable.");
        return;
      }
      try {
        const next = await apiClient.getBodyRepairCapability();
        if (!active) return;
        setCapability(next);
        if (!next.enabled || !sourceOutputVersionId) return;
        const storedPlanId = readStoredPlanId(sourceOutputVersionId);
        if (storedPlanId && apiClient.getBodyRepair) {
          try {
            const restored = await apiClient.getBodyRepair(storedPlanId);
            if (active && restored.sourceOutputVersionId === sourceOutputVersionId) {
              setPlan(restored);
              return;
            }
          } catch {
            clearStoredPlanId(sourceOutputVersionId);
          }
        }
        if (!apiClient.createBodyRepair) {
          setError("Body Repair plan creation is unavailable.");
          return;
        }
        const idempotencyKey = typeof crypto !== "undefined" && "randomUUID" in crypto
          ? `body-repair-${crypto.randomUUID()}`
          : `body-repair-${Date.now()}-${Math.random().toString(36).slice(2)}`;
        const created = await apiClient.createBodyRepair(sourceOutputVersionId, idempotencyKey);
        if (!active) return;
        setPlan(created);
        writeStoredPlanId(sourceOutputVersionId, created.planId);
      } catch (reason: unknown) {
        if (active) setError(errorMessage(reason, "Body Repair could not be started."));
      }
    };
    void load();
    return () => { active = false; };
  }, [apiClient, sourceOutputVersionId]);

  const refreshPlan = useCallback(async () => {
    if (!plan || !apiClient.getBodyRepair) return;
    const requestId = ++planRequestRef.current;
    try {
      const next = await apiClient.getBodyRepair(plan.planId);
      if (requestId === planRequestRef.current) setPlan(next);
    } catch (reason: unknown) {
      if (requestId === planRequestRef.current) setError(errorMessage(reason, "Body Repair plan could not be refreshed."));
    }
  }, [apiClient, plan]);

  useEffect(() => {
    if (!plan || !ACTIVE_PLAN_STATUSES.includes(plan.status) || !apiClient.getBodyRepair) return;
    let active = true;
    const timer = window.setTimeout(() => {
      if (!active) return;
      void refreshPlan();
    }, 800);
    return () => { active = false; window.clearTimeout(timer); };
  }, [apiClient, plan, refreshPlan]);

  const maskAssetId = plan?.finalMaskAssetId ?? plan?.autoMaskAssetId;
  const maskUrl = plan?.finalMaskContentUrl ?? plan?.autoMaskContentUrl;
  const editorMaskUrl = maskResetToAuto ? plan?.autoMaskContentUrl : maskUrl;

  const resetAutoMask = useCallback(() => {
    if (!plan) return;
    setMaskDirty(Boolean(plan.finalMaskAssetId));
    setMaskResetToAuto(true);
    setMaskEditorResetKey((current) => current + 1);
  }, [plan]);

  const persistMask = useCallback(async (): Promise<BodyRepairPlan | undefined> => {
    if (!plan || !maskEditorRef.current || !apiClient.uploadAsset || !apiClient.updateBodyRepairMask) return plan;
    if (!maskDirty && plan.finalMaskAssetId && !maskResetToAuto) return plan;
    setError(undefined);
    try {
      const file = await maskEditorRef.current.exportPNG();
      setBusy(true);
      const assetId = await apiClient.uploadAsset(file);
      const next = await apiClient.updateBodyRepairMask(plan.planId, assetId, plan.revision);
      setPlan(next);
      setMaskResetToAuto(false);
      setMaskDirty(false);
      return next;
    } catch (reason: unknown) {
      setError(errorMessage(reason, "The repair mask could not be saved."));
      return undefined;
    } finally {
      setBusy(false);
    }
  }, [apiClient, maskDirty, maskResetToAuto, plan]);

  const selectTarget = async (personIndex: number) => {
    if (!plan || !apiClient.selectBodyRepairTarget) return;
    setBusy(true);
    setError(undefined);
    try {
      setPlan(await apiClient.selectBodyRepairTarget(plan.planId, personIndex, plan.revision));
    } catch (reason: unknown) {
      setError(errorMessage(reason, "The selected person could not be analyzed."));
    } finally {
      setBusy(false);
    }
  };

  const generate = async () => {
    if (!plan || plan.status !== "ready" || !apiClient.generateBodyRepair) return;
    setError(undefined);
    const persisted = await persistMask();
    if (!persisted) return;
    setBusy(true);
    try {
      const result = await apiClient.generateBodyRepair(persisted.planId, persisted.revision, settings);
      setPlan(result.plan);
      onJobCreated(result.job);
    } catch (reason: unknown) {
      setError(errorMessage(reason, "Body Repair generation could not be queued."));
    } finally {
      setBusy(false);
    }
  };

  const updateSetting = <K extends keyof BodyRepairGenerateSettings>(key: K, value: BodyRepairGenerateSettings[K]) => {
    setSettings((current) => ({ ...current, [key]: value }));
  };

  const ready = plan?.status === "ready";
  const targetWaiting = plan?.status === "awaiting_target";
  const completed = plan?.status === "completed";
  const capabilityIssues = capability?.issues ?? [];
  const personCards = useMemo(() => plan?.persons ?? [], [plan?.persons]);

  return (
    <div className="body-repair-backdrop" role="presentation" onClick={(event) => { if (event.target === event.currentTarget) onClose(); }}>
      <section className="body-repair-dialog" role="dialog" aria-modal="true" aria-labelledby="body-repair-title" onClick={(event) => event.stopPropagation()}>
        <header className="body-repair-heading">
          <div>
            <p className="eyebrow">GALLERY / DERIVED OUTPUT</p>
            <h2 id="body-repair-title">Body Repair</h2>
            <p className="body-repair-copy">Restore a missing or occluded body region without changing the source output.</p>
          </div>
          <button type="button" className="icon-button" aria-label="Close Body Repair" onClick={onClose}>×</button>
        </header>

        {capability && !capability.enabled && <section className="body-repair-unavailable" role="status">
          <strong>Body Repair is unavailable</strong>
          <p>The connected ComfyUI runtime must verify SAM3.1, SAM 3D Body, and the Anima Kawai inpaint path before a repair can be started.</p>
          {capabilityIssues.length > 0 && <ul>{capabilityIssues.map((issue) => <li key={`${issue.code}:${issue.message}`}>{issue.message}</li>)}</ul>}
        </section>}

        {error && <p className="body-repair-error" role="alert">{error}</p>}
        {plan?.warnings.map((warning) => <p className="body-repair-warning" role="status" key={warning}>{warning}</p>)}
        <div className="body-repair-status-row" role="status">
          <span className={`status-badge ${statusTone(plan?.status)}`}>{statusLabel(plan?.status)}</span>
          {busy && <span className="body-repair-spinner" aria-label="Working">Working…</span>}
        </div>

        <div className="body-repair-content">
          <div className="body-repair-preview-column">
            <div className="body-repair-preview" data-body-repair-preview>
              {!ready && (sourceMedia && !sourceMediaError ? <img src={sourceMedia} alt="Source image" /> : <div className="body-repair-media-fallback">{sourceMediaError ? "Source media unavailable" : "Loading source image…"}</div>)}
              {!ready && showInferred && inferredMedia.mediaUrl && <img className="body-repair-inferred-overlay" src={inferredMedia.mediaUrl} alt="SAM3D inferred body overlay" />}
              {plan && ready && <ImageMaskEditor
                key={`${plan.planId}:${plan.revision}:${maskAssetId ?? "none"}:${maskEditorResetKey}`}
                ref={maskEditorRef}
                sourceURL={sourceRoute ?? plan.sourceContentUrl}
                sourceWidth={plan.sourceWidth}
                sourceHeight={plan.sourceHeight}
                initialMaskURL={editorMaskUrl}
                loadAssetMedia={loadAssetMedia}
                disabled={busy || !ready}
                onChange={setMaskDirty}
                overlay={showInferred && inferredMedia.mediaUrl ? <img className="body-repair-inferred-overlay" src={inferredMedia.mediaUrl} alt="SAM3D inferred body overlay" /> : undefined}
              />}
            </div>
            <div className="body-repair-overlay-controls">
              <label><input type="checkbox" checked={showInferred} onChange={(event) => setShowInferred(event.target.checked)} /> Show SAM3D overlay</label>
            </div>
          </div>

          <div className="body-repair-controls">
            {targetWaiting && <section className="body-repair-person-picker" aria-label="Detected people">
              <h3>Choose the person to repair</h3>
              <p>SAM3.1 found {personCards.length} {personCards.length === 1 ? "person" : "people"}. Select one to run SAM 3D Body analysis.</p>
              <div className="body-repair-person-grid">{personCards.map((person) => <BodyRepairPersonCard key={person.personIndex} person={person} busy={busy} loadAssetMedia={loadAssetMedia} onSelect={() => void selectTarget(person.personIndex)} />)}</div>
            </section>}

            {ready && <>
              <section className="body-repair-mask-tools" aria-label="Repair mask tools">
                <h3>Repair Mask</h3>
                <div className="body-repair-tool-buttons"><button type="button" className="secondary-button tiny" onClick={resetAutoMask}>Reset to Auto Mask</button><button type="button" className="secondary-button tiny" onClick={() => void persistMask()} disabled={busy || !maskDirty}>Save mask</button></div>
              </section>
              <section className="body-repair-generation-controls" aria-label="Body Repair generation controls">
                <label>Prompt<textarea aria-label="Body Repair prompt" value={settings.prompt} onChange={(event) => updateSetting("prompt", event.target.value)} rows={3} placeholder="Describe the missing body detail to restore" /></label>
                <label>Negative prompt<textarea aria-label="Body Repair negative prompt" value={settings.negativePrompt} onChange={(event) => updateSetting("negativePrompt", event.target.value)} rows={2} /></label>
                <div className="body-repair-control-grid">
                  <label>Denoise <input aria-label="Denoise" type="number" min="0.05" max="1" step="0.05" value={settings.denoise} onChange={(event) => updateSetting("denoise", Number(event.target.value))} /></label>
                  <label>Repair strength <input aria-label="Repair strength" type="number" min="-10" max="10" step="0.05" value={settings.repairStrength} onChange={(event) => updateSetting("repairStrength", Number(event.target.value))} /></label>
                  <label>Feather (px) <input aria-label="Feather" type="number" min="0" max="128" step="1" value={settings.featherPx} onChange={(event) => updateSetting("featherPx", Math.max(0, Math.floor(Number(event.target.value))))} /></label>
                  <label>Seed <input aria-label="Seed" type="number" min="0" step="1" value={settings.seed ?? ""} onChange={(event) => updateSetting("seed", event.target.value === "" ? undefined : Math.max(0, Math.floor(Number(event.target.value))))} /></label>
                </div>
                <label className="body-repair-structure-toggle"><input type="checkbox" checked={settings.structureGuideEnabled} disabled={!capability?.structureGuideReady} onChange={(event) => updateSetting("structureGuideEnabled", event.target.checked)} /> Use structure guide {!capability?.structureGuideReady && <small>(unavailable)</small>}</label>
                {settings.structureGuideEnabled && <label>Structure strength <input aria-label="Structure strength" type="number" min="-10" max="10" step="0.05" value={settings.structureStrength} disabled={!capability?.structureGuideReady} onChange={(event) => updateSetting("structureStrength", Number(event.target.value))} /></label>}
              </section>
              <button type="button" className="primary-button" onClick={() => void generate()} disabled={busy || !apiClient.generateBodyRepair}>Repair</button>
            </>}

            {plan && ACTIVE_PLAN_STATUSES.includes(plan.status) && !ready && <div className="body-repair-progress" aria-live="polite"><strong>{statusLabel(plan.status)}</strong><p>Keep this dialog open or return later; the durable plan will continue after reload.</p></div>}
            {completed && <section className="body-repair-complete" role="status"><h3>Repair complete</h3><p>The repaired image is queued in Gallery as a new child output. Your source image was not changed.</p>{plan.resultOutputVersionId && <small>Output ready in the shared Gallery.</small>}</section>}
          </div>
        </div>
        <footer className="body-repair-footer"><span>Source output remains immutable.</span><button type="button" className="secondary-button" onClick={onClose}>Close</button></footer>
      </section>
    </div>
  );
}

export default BodyRepairWorkspace;
