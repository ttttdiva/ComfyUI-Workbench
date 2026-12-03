import { ImageWorkspaceLayoutContext } from "./ImageWorkspaceLayout";
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { DEFAULT_FOCUS_INPAINT_SETTINGS, type FocusInpaintSettings } from "./api/imageToolsClient";
import { downloadGalleryMedia, type ProtectedMediaLoader } from "./Gallery";
import type { CreationArtifact, CreationArtifactOutput, CreationArtifactDraftState } from "./api/creationArtifactsClient";
import { imageGenerationErrorMessage, type Job } from "./api/types";
import type { CurrentCreationOutputAction, PrimaryGenerateState } from "./CurrentCreation";
import { Button, Dialog, IconButton, StatusBadge } from "./StudioPrimitives";
import { StudioIcon, type StudioIconName } from "./StudioIcon";
import { MediaStage, creationOutputAsGalleryItem, isSuccessfulCreationOutput, stickySuccessfulOutput, type MediaStageZoom } from "./MediaStage";
import { resolveImageRunOutput } from "./useImageGenerationStage";
import type { ImageMaskEditorHandle } from "./components/ImageMaskEditor";
import type { CreateSubtab, VideoSubtab } from "./studioNavigation";
import { handleTablistKeydown } from "./studioKeyboardShortcuts";
import "./MediaCreateWorkspace.css";
import { CreateDock, useMobileCreate } from "./CreateDock";
import type { VideoFrameEditHandler } from "./VideoFrameEditor";
import type { VideoApiClient } from "./api/videoTypes";

export interface MediaFirstInpaintBridge {
  supported: boolean;
  sourceOutput?: CreationArtifactOutput;
  reason?: string;
  applyMask: (file: File, sourceAssetId: string) => Promise<void>;
  detectMask?: (instruction: string, signal?: AbortSignal) => Promise<CreationArtifactDraftState>;
  /** Focus Inpaint: crop + enlarge around the mask, inpaint, composite back. */
  applyFocusMask?: (file: File, sourceAssetId: string, settings: FocusInpaintSettings) => Promise<void>;
  focusReason?: string;
  focusStrengthSupported?: boolean;
}

interface RailAction {
  id: string;
  label: string;
  icon: StudioIconName;
  disabled?: boolean;
  reason?: string;
  onClick: () => void;
}

function sameImmutableOutput(left?: CreationArtifactOutput, right?: CreationArtifactOutput): boolean {
  if (!left || !right || left.assetId !== right.assetId || left.checksum !== right.checksum) return false;
  // A missing immutable lineage field is unknown, not equivalent to a known
  // sibling.  Keep this symmetric so the selected History output cannot be
  // replaced by a bridge (or vice versa) on an asset-only match.
  if (left.outputVersionId !== right.outputVersionId) return false;
  if (left.runId !== right.runId) return false;
  return true;
}

export interface MediaCreateWorkspaceProps {
  contextNotice?: string;
  onVideoFrameEdit?: VideoFrameEditHandler;
  onOpenStyleTuning?: () => void;
  media: "image" | "video";
  subtab?: CreateSubtab;
  onSubtabChange?: (subtab: CreateSubtab) => void;
  artifact?: CreationArtifact;
  previewOutput?: CreationArtifactOutput;
  onPreviewChange?: (output: CreationArtifactOutput | undefined) => void;
  loadAssetMedia?: ProtectedMediaLoader;
  videoApiClient?: VideoApiClient;
  projectScopeKey?: string;
  primaryGenerateState?: PrimaryGenerateState;
  /** Live image Run shown directly on the center preview stage. */
  generationJob?: Job;
  onOutputAction?: (action: CurrentCreationOutputAction, output?: CreationArtifactOutput) => void;
  onOpenHelp?: (topic?: string) => void;
  onOpenLibrary?: () => void;
  onOpenSettings?: () => void;
  inpaintBridge?: MediaFirstInpaintBridge;
  openInpaintRef?: { current?: () => void };
  /** App-owned Body Repair eligibility for the current canonical output. */
  bodyRepairAvailable?: boolean;
  bodyRepairReason?: string;
  onBodyRepair?: () => void | Promise<void>;
  variationAvailable?: boolean;
  variationReason?: string;
  toolstrip?: ReactNode;
  /** Contextual Creative Memory stays in a drawer instead of enlarging Primary Create. */
  memoryPanel?: ReactNode;
  children?: ReactNode;
  shelf?: ReactNode;
  notice?: string;
  onGenerate?: () => void | Promise<void>;
  generateBusy?: boolean;
  onCancelGeneration?: () => Promise<void>;
  videoSubtab?: VideoSubtab;
  onVideoSubtabChange?: (subtab: VideoSubtab) => void;
  showVideoModes?: boolean;
  videoNavigation?: ReactNode;
}

function TooltipButton({
  label,
  reason,
  disabled,
  onClick,
  children,
}: {
  label: string;
  reason?: string;
  disabled?: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  const tooltipId = useId();
  const title = disabled && reason ? `${label}: ${reason}` : label;
  return (
    <span className="media-create-tooltip">
      <IconButton
        aria-label={label}
        aria-describedby={tooltipId}
        title={title}
        disabled={disabled}
        onClick={onClick}
        className="media-create-rail-button"
      >
        {children}<span className="media-action-label">{label}</span>
      </IconButton>
      <span role="tooltip" id={tooltipId} className="media-create-tooltip-label">{title}</span>
    </span>
  );
}

export function MediaCreateWorkspace({
  contextNotice,
  onVideoFrameEdit,
  onPreviewChange,
  onOpenStyleTuning,
  media,
  artifact,
  previewOutput,
  loadAssetMedia,
  videoApiClient,
  projectScopeKey,
  primaryGenerateState,
  generationJob,
  onOutputAction,
  inpaintBridge,
  openInpaintRef,
  bodyRepairAvailable = false,
  bodyRepairReason,
  onBodyRepair,
  variationAvailable = false,
  variationReason,
  toolstrip,
  memoryPanel,
  children,
  shelf,
  notice,
  onGenerate,
  generateBusy = false,
  onCancelGeneration,
  videoSubtab = "general",
  onVideoSubtabChange,
  showVideoModes = false,
  videoNavigation,
}: MediaCreateWorkspaceProps) {
  const mobile = useMobileCreate();
  const [toolsSlot, setToolsSlot] = useState<HTMLDivElement | null>(null);
  const [settingsSlot, setSettingsSlot] = useState<HTMLDivElement | null>(null);
  const [bottomSlot, setBottomSlot] = useState<HTMLDivElement | null>(null);
  const splitImage = media === "image" && !mobile;
  const [zoom, setZoom] = useState<MediaStageZoom>("fit");
  const [scale, setScale] = useState(1);
  const [inpaintOpen, setInpaintOpen] = useState(false);
  const [maskDirty, setMaskDirty] = useState(false);
  const [inpaintBusy, setInpaintBusy] = useState(false);
  const [focusMode, setFocusMode] = useState(false);
  const [rectangleRequested, setRectangleRequested] = useState(false);
  const [partialDetail, setPartialDetail] = useState(false);
  const stageRef = useRef<HTMLDivElement>(null);
  const applyingMaskRef = useRef(false);
  const [focusSettings, setFocusSettings] = useState<FocusInpaintSettings>(DEFAULT_FOCUS_INPAINT_SETTINGS);
  const [localNotice, setLocalNotice] = useState<string>();
  const [memoryOpen, setMemoryOpen] = useState(false);
  const [documentToolsOpen, setDocumentToolsOpen] = useState(false);
  const documentToolsDialogId = useId();
  const documentToolsTrigger = toolstrip ? <IconButton
    label="Creation / Save / Rename"
    className={`media-create-toolstrip-trigger${mobile ? " mobile-document-tools" : ""}`}
    aria-haspopup="dialog"
    aria-expanded={documentToolsOpen}
    aria-controls={documentToolsDialogId}
    onClick={() => setDocumentToolsOpen(true)}
  ><StudioIcon name="more" /></IconButton> : null;
  const maskEditorRef = useRef<ImageMaskEditorHandle | null>(null);
  const rememberedRef = useRef<{ artifactKey: string; output: CreationArtifactOutput }>();
  const artifactKey = `${artifact?.id ?? "new"}:${artifact?.media ?? media}`;
  if (rememberedRef.current?.artifactKey !== artifactKey) rememberedRef.current = undefined;
  const latest = artifact?.latestOutput;
  if (isSuccessfulCreationOutput(latest)) rememberedRef.current = { artifactKey, output: latest };
  // pin付きRunはCreation投影が遅れても、既存の不変Run/OutputVersion/Asset解決だけで一時表示する。
  // 明示History選択（previewOutput）は常に優先し、別routeはresolverで除外する。
  const generationOutput = media === "image" ? resolveImageRunOutput(generationJob, []) : undefined;
  const projectOutput = isSuccessfulCreationOutput(latest) ? latest : undefined;
  const sameProjectOutput = Boolean(projectOutput && generationOutput
    && projectOutput.outputVersionId === generationOutput.outputVersionId
    && projectOutput.assetId === generationOutput.assetId);
  const projectUpdatedAt = projectOutput ? Date.parse(projectOutput.updatedAt || projectOutput.createdAt) : Number.NaN;
  const generationStartedAt = generationJob ? Date.parse(generationJob.createdAt) : Number.NaN;
  // 同一OutputVersion、またはJobより新しいProject投影がある場合は、古いactiveJobで上書きしない。
  const projectOwnsGeneration = Boolean(projectOutput && generationOutput && (
    sameProjectOutput
    || !Number.isFinite(projectUpdatedAt)
    || !Number.isFinite(generationStartedAt)
    || projectUpdatedAt > generationStartedAt
  ));
  const autoGenerationOutput = projectOwnsGeneration ? undefined : generationOutput;
  const selectedOutput = previewOutput ?? autoGenerationOutput ?? stickySuccessfulOutput(artifact, rememberedRef.current?.artifactKey === artifactKey ? rememberedRef.current.output : undefined);
  const output = sameImmutableOutput(inpaintBridge?.sourceOutput, selectedOutput) ? inpaintBridge!.sourceOutput : selectedOutput;
  const previewChangeRef = useRef(onPreviewChange);
  previewChangeRef.current = onPreviewChange;
  // 同じ不変出力の投影オブジェクト再作成で選択通知をループさせない。
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { previewChangeRef.current?.(output); }, [artifactKey, output?.assetId, output?.outputVersionId, output?.checksum, output?.width, output?.height]);
  useEffect(() => {
    setInpaintOpen(false);
    setMaskDirty(false);
  }, [output?.assetId, output?.outputVersionId, output?.checksum]);
  const [mobileView, setMobileView] = useState<"create" | "result">("create");
  useEffect(() => {
    const edit = () => { setMobileView("create"); setDocumentToolsOpen(false); };
    window.addEventListener("studio:edit-create", edit);
    return () => window.removeEventListener("studio:edit-create", edit);
  }, []);
  const [cancelBusy, setCancelBusy] = useState(false);
  const resultIdentity = `${output?.assetId ?? ""}:${generationJob?.id ?? ""}`;
  useEffect(() => { if (resultIdentity !== ":") setMobileView("result"); }, [resultIdentity]);
  const showResult = !mobile || (mobileView === "result" && Boolean(output || generationJob));
  const cancelGeneration = async () => { setCancelBusy(true); try { await onCancelGeneration?.(); } catch { setLocalNotice("キャンセルできませんでした。Queueで状態を確認してください。"); } finally { setCancelBusy(false); } };
  const bindableOutput = output?.media === "image" && Boolean(output.outputVersionId && output.assetId && output.checksum);

  const inpaintSupported = media === "image" && inpaintBridge?.supported === true;
  const inpaintSourceReady = Boolean(output?.assetId && output.width && output.height && output.assetRoute);
  const inpaintReason = media !== "image"
    ? "Inpaint is available on Image / Generate."
    : !inpaintBridge
      ? "Inpaint is not connected to the image composer."
      : !inpaintSupported
        ? inpaintBridge.reason ?? "The selected model does not support inpaint."
        : !inpaintSourceReady
          ? "A successful image output with dimensions is required before Inpaint."
          : inpaintBridge.reason;
  useEffect(() => {
    if (!openInpaintRef) return;
    const open = () => { if (applyingMaskRef.current) return; if (!inpaintSupported || !inpaintSourceReady) setLocalNotice(inpaintReason); else { setPartialDetail(false); setRectangleRequested(false); setInpaintOpen(true); setMobileView("result"); } };
    openInpaintRef.current = open;
    return () => { if (openInpaintRef.current === open) openInpaintRef.current = undefined; };
  }, [openInpaintRef, inpaintSupported, inpaintSourceReady, inpaintReason]);
  // MediaStage owns the same editor used by ordinary Inpaint. Select its existing
  // Rectangle control once the protected source has finished loading.
  useEffect(() => {
    if (!inpaintOpen || !rectangleRequested || !stageRef.current) return;
    const root = stageRef.current;
    const selectRectangle = () => {
      const button = Array.from(root.querySelectorAll<HTMLButtonElement>("button")).find((item) => item.textContent?.trim() === "Rectangle");
      if (!button || button.disabled) return;
      observer.disconnect();
      button.click();
      setRectangleRequested(false);
    };
    const observer = new MutationObserver(selectRectangle);
    observer.observe(root, { subtree: true, childList: true, attributes: true });
    selectRectangle();
    return () => observer.disconnect();
  }, [inpaintOpen, rectangleRequested]);
  const bodyRepairImageOnly = media === "image";

  const runOutputAction = (action: CurrentCreationOutputAction) => {
    if (mobile && action === "variation") setMobileView("create");
    onOutputAction?.(action, output);
  };

  const applyInpaint = async () => {
    if (!inpaintSupported || !output?.assetId || !maskEditorRef.current || applyingMaskRef.current) return;
    applyingMaskRef.current = true;
    setInpaintBusy(true);
    setLocalNotice(undefined);
    try {
      const file = await maskEditorRef.current.exportPNG();
      if (focusMode && inpaintBridge?.applyFocusMask) {
        await inpaintBridge.applyFocusMask(file, output.assetId, focusSettings);
        setLocalNotice("Focus Inpaint prepared: the enlarged area is attached for inpainting. Generate to create a new version; the original output is unchanged.");
      } else {
        await inpaintBridge!.applyMask(file, output.assetId);
        setLocalNotice("Inpaint mask was attached as a new reference. Source output is unchanged.");
      }
      setInpaintOpen(false);
      setMaskDirty(false);
    } catch (reason: unknown) {
      setLocalNotice(reason instanceof Error ? reason.message : "Inpaint mask could not be applied.");
    } finally {
      applyingMaskRef.current = false;
      setInpaintBusy(false);
    }
  };

  const downloadOutput = async () => {
    if (!output) return;
    const item = creationOutputAsGalleryItem(output, media);
    const ok = await downloadGalleryMedia(item, loadAssetMedia);
    if (!ok) setLocalNotice("Download failed. Protected media must be fetched through the signed-in asset path.");
  };

  const railActions: RailAction[] = [
    { id: "fit", label: "Fit", icon: "fit", onClick: () => { setZoom("fit"); setScale(1); } },
    { id: "actual-size", label: "100%", icon: "actual-size", onClick: () => { setZoom("actual"); setScale(1); } },
    { id: "zoom-in", label: "Zoom in", icon: "zoom-in", onClick: () => { setZoom("actual"); setScale((value) => Math.min(4, Math.round((value + 0.25) * 100) / 100)); } },
    { id: "zoom-out", label: "Zoom out", icon: "zoom-out", onClick: () => { setZoom("actual"); setScale((value) => Math.max(0.25, Math.round((value - 0.25) * 100) / 100)); } },
    {
      id: "inpaint",
      label: "Inpaint",
      icon: "inpaint",
      disabled: !inpaintSupported || !inpaintSourceReady || inpaintBusy,
      reason: inpaintReason,
      onClick: () => { if (applyingMaskRef.current) return; setPartialDetail(false); setRectangleRequested(false); setInpaintOpen((open) => !open); },
    },
    {
      id: "partial-detail",
      label: "部分を高精細化",
      icon: "inpaint",
      disabled: !inpaintSupported || !inpaintSourceReady || !inpaintBridge?.applyFocusMask || inpaintBusy || inpaintOpen,
      reason: inpaintReason ?? inpaintBridge?.focusReason,
      onClick: () => { if (applyingMaskRef.current) return; setPartialDetail(true); setFocusMode(true); setFocusSettings((current) => ({ ...current, scaleFactor: 2 })); setRectangleRequested(true); setInpaintOpen(true); setMobileView("result"); },
    },
    {
      id: "body-repair",
      label: "Body Repair",
      icon: "body-repair",
      disabled: !bodyRepairImageOnly || !bodyRepairAvailable || !onBodyRepair || Boolean(previewOutput && previewOutput.outputVersionId !== artifact?.latestOutput?.outputVersionId),
      reason: bodyRepairImageOnly
        ? bodyRepairReason ?? "Body Repair is unavailable for this output."
        : "Body Repair is only available for image outputs.",
      onClick: () => { if (bodyRepairImageOnly) void onBodyRepair?.(); },
    },
    {
      id: "variation",
      label: "Variation",
      icon: "variation",
      disabled: !variationAvailable,
      reason: variationReason ?? (variationAvailable ? undefined : "Variation is unavailable for this surface."),
      onClick: () => runOutputAction("variation"),
    },
    {
      id: "use-as-reference",
      label: "Use as reference",
      icon: "reference",
      disabled: !bindableOutput,
      reason: bindableOutput ? undefined : "Select a successful image output to use as a reference.",
      onClick: () => runOutputAction("use-as-reference"),
    },
    { id: "open-canvas", label: "Open Canvas", icon: "canvas", onClick: () => runOutputAction("open-canvas") },
    {
      id: "create-video",
      label: "Create Video",
      icon: "video",
      disabled: !bindableOutput,
      reason: bindableOutput ? undefined : "Select a successful image output to use as the first frame.",
      onClick: () => runOutputAction("create-video"),
    },
    { id: "add-storyboard", label: "Add to Storyboard", icon: "storyboard", onClick: () => runOutputAction("add-storyboard") },
    {
      id: "download",
      label: "Download",
      icon: "download",
      disabled: !output?.assetRoute || !loadAssetMedia,
      reason: output?.assetRoute && loadAssetMedia ? undefined : "Protected media is not ready to download.",
      onClick: () => { void downloadOutput(); },
    },
    { id: "history", label: "History", icon: "history", onClick: () => runOutputAction("view-history") },
  ];

  return (
    <ImageWorkspaceLayoutContext.Provider value={splitImage ? { tools: toolsSlot, settings: settingsSlot, bottom: bottomSlot } : null}><CreateDock media={media} hasResult={Boolean(output || generationJob)} onOpenStyleTuning={onOpenStyleTuning}>
      {showVideoModes && media === "video" && <div className="media-create-chrome">
        <div className="media-create-chrome-actions">
          <StatusBadge tone={primaryGenerateState?.ready ? "ready" : "quiet"}>{primaryGenerateState?.ready ? "Ready" : "Not ready"}</StatusBadge>


        </div>
        {showVideoModes && media === "video" && (videoNavigation ?? (
          <div className="video-inner-tabs" role="tablist" aria-label="Video assistant modes" onKeyDown={(event) => handleTablistKeydown(event.nativeEvent)}>
            <button
              id="video-tab-general"
              type="button"
              role="tab"
              aria-label="General Video"
              aria-controls="video-panel-general"
              aria-keyshortcuts="Alt+Shift+V"
              aria-selected={videoSubtab === "general"}
              className={videoSubtab === "general" ? "active" : ""}
              onClick={() => onVideoSubtabChange?.("general")}
            >
              General Video<small>LLM + manual</small>
            </button>
            <button
              id="video-tab-h3"
              type="button"
              role="tab"
              aria-label="MiniMax H3"
              aria-controls="video-panel-h3"
              aria-keyshortcuts="Alt+Shift+H"
              aria-selected={videoSubtab === "h3"}
              className={videoSubtab === "h3" ? "active" : ""}
              onClick={() => onVideoSubtabChange?.("h3")}
            >
              MiniMax H3<small>Base + Reference</small>
            </button>
          </div>
        ))}
      </div>}
      {memoryPanel && memoryOpen && <aside id="media-create-memory-drawer" className={`media-create-memory-drawer ${memoryOpen ? "is-open" : ""}`} aria-hidden={!memoryOpen} aria-label="Creative Memory"><div className="media-create-memory-drawer-heading"><strong>Creative Memory</strong><Button variant="quiet" aria-label="Close Creative Memory" onClick={() => setMemoryOpen(false)}>Close</Button></div>{memoryPanel}</aside>}
      {mobile && <div className="mobile-create-header">
        {output || generationJob ? <div className="mobile-create-switch" role="group" aria-label="Create view"><button type="button" aria-pressed={mobileView === "create"} onClick={() => setMobileView("create")}>Create</button><button type="button" aria-pressed={mobileView === "result"} onClick={() => setMobileView("result")}>Preview</button></div> : <strong>{media === "image" ? "Create" : "Video"}</strong>}
        {media === "image" && onOpenStyleTuning && <Button variant="quiet" onClick={onOpenStyleTuning}>Style tuning</Button>}
        {documentToolsTrigger}
      </div>}
      {splitImage && <aside className="image-tools-sidebar studio-scroll-area" aria-label="制作補助"><h2>制作補助</h2><div ref={setToolsSlot} /></aside>}
      <div className="media-create-host" hidden={mobile && showResult}>{children}</div>
      {splitImage && <aside className="image-settings-sidebar studio-scroll-area" aria-label="生成設定"><h2>生成設定</h2><div ref={setSettingsSlot} /></aside>}
      {splitImage && <section className="image-bottom-controls" aria-label="サイズ・Seedと生成"><div ref={setBottomSlot} /></section>}
      {showResult && <div className="media-create-stage-wrap">
        <nav className="media-preview-toolbar" aria-label="Preview controls">{media === "video" && !showVideoModes && <span className="media-create-chrome-actions"><StatusBadge tone={primaryGenerateState?.ready ? "ready" : "quiet"}>{primaryGenerateState?.ready ? "Ready" : "Not ready"}</StatusBadge></span>}{railActions.slice(0, 4).map(action => <TooltipButton key={action.id} {...action}><StudioIcon name={action.icon} /></TooltipButton>)}<input type="range" aria-label="Preview zoom" min="0.25" max="4" step="0.05" value={scale} onChange={event => { setZoom("actual"); setScale(Number(event.target.value)); }} /><span>{zoom === "fit" ? "Fit" : `${Math.round(scale * 100)}%`}</span>{!mobile && documentToolsTrigger}{memoryPanel && <Button variant="quiet" aria-label="Memory" title="Creative Memory" aria-expanded={memoryOpen} aria-controls="media-create-memory-drawer" onClick={() => setMemoryOpen(open => !open)}><StudioIcon name="draft" /></Button>}</nav>
        {generationJob && media === "image" && <section className="media-create-generation-progress" data-status={generationJob.status} aria-label="Current generation progress" aria-live="polite">
          <div className="media-create-generation-progress-heading">
            <strong>{generationJob.status === "succeeded" ? "Generation complete" : generationJob.status === "failed" || generationJob.status === "quarantined" ? "Generation needs attention" : generationJob.status === "cancelled" ? "Generation cancelled" : generationJob.status === "queued" || generationJob.status === "claimed" ? "Waiting for worker" : generationJob.status === "output_pending" ? "Saving generated image" : "Generating image"}</strong>
            <span>{Math.max(0, Math.min(100, generationJob.progress))}%</span>
          </div>
          <div className="queue-progress" aria-label={`Current generation progress: ${Math.max(0, Math.min(100, generationJob.progress))}%`}><span style={{ width: `${Math.max(0, Math.min(100, generationJob.progress))}%` }} /></div>
          <p>{generationJob.status === "running" ? "Live Qwen inference progress" : generationJob.status === "output_pending" ? "Inference finished; committing the image to the project Library." : generationJob.status === "succeeded" ? "Output saved to project history." : generationJob.status === "queued" || generationJob.status === "claimed" ? "The worker has not started inference yet." : ""}</p>
          {imageGenerationErrorMessage(generationJob.errorCode) && <p className="form-error" role="alert">{imageGenerationErrorMessage(generationJob.errorCode)}</p>}
          {onCancelGeneration && !["succeeded", "failed", "cancelled", "quarantined"].includes(generationJob.status) && <Button variant="secondary" onClick={() => void cancelGeneration()} disabled={cancelBusy}>{cancelBusy ? "Cancelling…" : "Cancel generation"}</Button>}
        </section>}
        {contextNotice && <div className="video-frame-context" role="status">{contextNotice}</div>}
        <div ref={stageRef} style={{ display: "contents" }}><MediaStage
          onVideoFrameEdit={onVideoFrameEdit}
          media={media}
          artifact={artifact}
          previewOutput={output}
          loadAssetMedia={loadAssetMedia}
          videoApiClient={videoApiClient}
          projectScopeKey={projectScopeKey}
          zoom={zoom}
          scale={scale}
          inpaintOpen={inpaintOpen}
          inpaintDisabled={!inpaintSupported}
          maskEditorRef={maskEditorRef}
          initialMaskURL={partialDetail ? undefined : (() => { const mask = (artifact?.settings.image_semantics as { inpaint?: { assetId: string; maskAssetId: string } } | undefined)?.inpaint; return mask && mask.assetId === output?.assetId ? `/api/v1/assets/${mask.maskAssetId}/content` : undefined; })()}
          onMaskDirtyChange={setMaskDirty}
        /></div>
        {inpaintOpen && (
          <div className="media-create-inpaint-actions">
            <label className="media-focus-toggle" title={inpaintBridge?.applyFocusMask ? "Crop around the mask, enlarge, inpaint, then composite back" : inpaintBridge?.focusReason}>
              <input type="checkbox" checked={focusMode && Boolean(inpaintBridge?.applyFocusMask)} disabled={!inpaintBridge?.applyFocusMask || inpaintBusy} onChange={(event) => setFocusMode(event.target.checked)} />Focus
            </label>
            {focusMode && inpaintBridge?.applyFocusMask && <fieldset className="media-focus-settings" aria-label="Focus Inpaint settings">
              <label>Context<select className="studio-select" value={focusSettings.contextMargin} onChange={(event) => setFocusSettings((current) => ({ ...current, contextMargin: Number(event.target.value) }))}><option value={0.1}>Tight (10%)</option><option value={0.25}>Normal (25%)</option><option value={0.5}>Wide (50%)</option><option value={1}>Very wide (100%)</option></select></label>
              <label>Processing scale<select className="studio-select" value={focusSettings.scaleFactor ?? "mp"} onChange={(event) => setFocusSettings((current) => ({ ...current, scaleFactor: event.target.value === "mp" ? undefined : Number(event.target.value) }))}><option value="mp">Resolution (MP)</option><option value={1}>1×</option><option value={2}>2×</option><option value={3}>3×</option><option value={4}>4×</option></select></label>
              <label>Strength (denoise)<input className="studio-input" type="number" min={0} max={1} step={0.05} value={inpaintBridge.focusStrengthSupported ? focusSettings.strength ?? "" : ""} placeholder="既定" disabled={!inpaintBridge.focusStrengthSupported || inpaintBusy} aria-describedby={!inpaintBridge.focusStrengthSupported ? "focus-strength-reason" : undefined} onChange={(event) => { const value = event.target.value; setFocusSettings((current) => ({ ...current, strength: value === "" ? undefined : Math.max(0, Math.min(1, Number(value))) })); }} /></label>{!inpaintBridge.focusStrengthSupported && <span id="focus-strength-reason">このモデルの Inpaint 経路では strength を指定できません。</span>}
              <label>Resolution<select className="studio-select" value={focusSettings.targetMegapixels} disabled={focusSettings.scaleFactor !== undefined} onChange={(event) => setFocusSettings((current) => ({ ...current, targetMegapixels: Number(event.target.value) }))}><option value={0.5}>0.5 MP</option><option value={1}>1 MP</option><option value={1.5}>1.5 MP</option><option value={2}>2 MP</option></select></label>
              <label>Expand mask<input className="studio-input" type="number" min={0} max={128} value={focusSettings.maskExpand} onChange={(event) => setFocusSettings((current) => ({ ...current, maskExpand: Math.max(0, Math.min(128, Math.floor(Number(event.target.value) || 0))) }))} /></label>
              <label>Feather<input className="studio-input" type="number" min={0} max={128} value={focusSettings.feather} onChange={(event) => setFocusSettings((current) => ({ ...current, feather: Math.max(0, Math.min(128, Math.floor(Number(event.target.value) || 0))) }))} /></label>
            </fieldset>}
            <Button variant="secondary" onClick={() => { maskEditorRef.current?.clear(); setMaskDirty(false); }} disabled={inpaintBusy}>Clear mask</Button>
            <Button variant="primary" onClick={() => void applyInpaint()} disabled={inpaintBusy || !maskDirty} loading={inpaintBusy}>Apply mask</Button>
            <Button variant="quiet" disabled={inpaintBusy} onClick={() => { setInpaintOpen(false); setMaskDirty(false); }}>Cancel</Button>
          </div>
        )}
      </div>}
      {showResult && <nav className="media-result-toolbar" aria-label="Stage actions">{railActions.slice(4).filter(action => action.id !== "inpaint" || inpaintSupported).filter(action => action.id !== "body-repair" || media === "image").map(action => <TooltipButton key={action.id} {...action}><StudioIcon name={action.icon} /></TooltipButton>)}</nav>}
      {shelf}
      {onGenerate && (
        <div className="media-create-generate">
          <Button
            variant="primary"
            data-studio-shortcut-action="generate"
            aria-keyshortcuts="Control+Enter Meta+Enter"
            aria-describedby={primaryGenerateState?.ready === false ? "media-create-generate-reason" : undefined}
            loading={generateBusy}
            disabled={generateBusy || primaryGenerateState?.ready === false}
            onClick={() => void onGenerate()}
          >
            Generate
          </Button>
          {primaryGenerateState?.ready === false && <p id="media-create-generate-reason" className="form-hint" role="status">{primaryGenerateState.reason ?? "Generation is not ready yet."}</p>}
        </div>
      )}
      {(notice || localNotice) && <p className="media-create-notice" role="status">{localNotice ?? notice}</p>}
      {toolstrip && typeof document !== "undefined" && createPortal(
        <Dialog open={documentToolsOpen} id={documentToolsDialogId} title="Creation / Save / Rename" onClose={() => setDocumentToolsOpen(false)} className="media-create-document-dialog">
          {toolstrip}
        </Dialog>,
        document.body,
      )}
    </CreateDock></ImageWorkspaceLayoutContext.Provider>
  );
}

export default MediaCreateWorkspace;

import "./ImageWorkspaceLayout.css";
