import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import type { CanvasImageBranchOperation, CanvasImageBranchSubmit, CanvasNode } from "../api/canvasTypes";
import type { ImageControlSpec, ImageGenerationCatalog, ImageModelSelection, ImageRegionPlan } from "../api/imageGenerationTypes";
import { scopedMediaRoute, type ProtectedMediaLoader } from "../Gallery";
import { Button, Dialog, Field, Input, Notice, Select, Switch, Textarea } from "../StudioPrimitives";
import { ImageRegionEditor } from "../components/ImageRegionEditor";
import { emptyImageRegionPlan, imageRegionPlanIssue } from "../api/imageRegionSemantics";
import { ImageMaskEditor } from "../components/ImageMaskEditor";
import {
  imageEditDefaultSettings,
  imageEditNeedsMeteredConfirmation,
  imageEditOperationReason,
  imageSelectionReason,
  isLocalImageSelection,
  localInpaintSizeIssue as localInpaintSizeMessage,
} from "../api/imageEditSemantics";

/** The shared editor keeps the binary mask local until the parent submits. */
interface ImageMaskEditorHandle {
  exportPNG(): Promise<File>;
  clear(): void;
}

export interface CanvasImageBranchPanelProps {
  parent: CanvasNode;
  catalog: ImageGenerationCatalog;
  loadAssetMedia?: ProtectedMediaLoader;
  onSubmit: (draft: CanvasImageBranchSubmit) => Promise<void> | void;
  onClose: () => void;
  initialOperation?: CanvasImageBranchOperation;
  initialInstruction?: string;
}

type SourceMediaState = {
  url?: string;
  width?: number;
  height?: number;
  status: "idle" | "loading" | "ready" | "error";
  error?: string;
};

const OPERATION_LABELS: Record<CanvasImageBranchOperation, string> = {
  inpaint: "Mask / Inpaint",
  ai_edit: "AI Edit",
  variation: "Variation",
  region_edit: "Region edit",
};

function sourcePreviewUrl(parent: CanvasNode): string | undefined {
  const output = parent.currentOutput;
  if (!output) return undefined;
  // A thumbnail is display-only and may have different dimensions from the
  // canonical source. Inpaint masks must always match the source asset's
  // decoded natural dimensions, so use the protected preview or canonical
  // Asset content route and never fall back to thumbnailUrl.
  if (output.previewUrl?.startsWith("blob:")) return output.previewUrl;
  const safePreviewUrl = scopedMediaRoute(output.previewUrl ?? undefined);
  const assetCandidate = output.assetId ?? (output.sourceType === "asset" ? output.sourceId : undefined);
  const assetId = assetCandidate && /^ast_[A-Za-z0-9_-]+$/.test(assetCandidate) ? assetCandidate : undefined;
  if (safePreviewUrl) {
    const previewAssetId = safePreviewUrl.match(/^\/api\/v1\/assets\/(ast_[A-Za-z0-9_-]+)\/content$/)?.[1];
    if (!assetId || previewAssetId === assetId) return safePreviewUrl;
  }
  return assetId && /^ast_[A-Za-z0-9_-]+$/.test(assetId) ? `/api/v1/assets/${assetId}/content` : undefined;
}

function sourceIdentity(parent: CanvasNode): string {
  const output = parent.currentOutput;
  return [parent.nodeId, output?.bindingId, output?.sourceType, output?.sourceId, output?.sourceChecksum, sourcePreviewUrl(parent)].filter(Boolean).join(":");
}

function catalogSelection(parent: CanvasNode, catalog: ImageGenerationCatalog): ImageModelSelection | undefined {
  const modelId = parent.execution?.modelId;
  const exact = modelId ? catalog.selections.find((selection) => selection.imageModelSelectionId === modelId) : undefined;
  const nested = modelId ? catalog.selections.find((selection) => selection.modelId === modelId) : undefined;
  const inherited = exact ?? nested;
  const providerFamily = inherited?.providerFamily
    ?? (parent.execution?.providerId === "openai" || parent.execution?.providerId === "chatgpt_browser" ? "chatgpt" : undefined)
    ?? (parent.execution?.providerId === "google" || parent.execution?.providerId === "gemini_browser" ? "gemini" : undefined);
  // A Canvas branch opened from an API run starts on the browser lane for
  // that provider family. The browser row is retained even when unavailable
  // so the panel reports its connection/login issue instead of falling back
  // to the API row. Once the user changes the select, that explicit choice
  // is respected by the local panel state.
  if (inherited?.transport === "api" || (!inherited && providerFamily)) {
    const providerDefaultId = providerFamily ? catalog.providerDefaults?.[providerFamily] : undefined;
    const browserDefault = (providerDefaultId
      ? catalog.selections.find((selection) => selection.imageModelSelectionId === providerDefaultId && selection.providerFamily === providerFamily && selection.transport === "browser")
      : undefined)
      ?? catalog.selections.find((selection) => selection.providerFamily === providerFamily && selection.transport === "browser" && selection.defaultForProvider === true);
    if (browserDefault) return browserDefault;
  }
  if (inherited) return inherited;
  return catalog.selections.find((selection) => selection.available && selection.issues.length === 0);
}

function controlList(catalog: ImageGenerationCatalog, selection: ImageModelSelection | undefined): ImageControlSpec[] {
  const source = selection?.controls?.length ? selection.controls : catalog.controls;
  return source.filter((control) => control.type !== "unknown" && control.id !== "accept_metered_generation");
}

function isDimensionControl(controlId: string): controlId is "width" | "height" {
  return controlId === "width" || controlId === "height";
}

function greatestCommonDivisor(left: number, right: number): number {
  let a = Math.abs(Math.trunc(left));
  let b = Math.abs(Math.trunc(right));
  while (b) {
    const next = a % b;
    a = b;
    b = next;
  }
  return a || 1;
}

/** Local dimension controls are the output-frame source for region plans.
 * Keep provider-declared aspect controls authoritative for remote selections. */
function imageAspectRatioForDimensions(width: unknown, height: unknown): string | undefined {
  if (typeof width !== "number" || typeof height !== "number" || !Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) return undefined;
  const divisor = greatestCommonDivisor(width, height);
  return `${width / divisor}:${height / divisor}`;
}

function regionOutputAspectRatio(selection: ImageModelSelection | undefined, settings: Record<string, string | number | boolean>): string {
  const localDiffusersSelected = selection?.transport === "local" && selection.executorKind === "remote_image";
  const regionControlsSelected = Boolean(selection?.structuredCapabilities?.regionLayout || selection?.structuredCapabilities?.regionEdit);
  const dimensionControlsSelected = localDiffusersSelected || selection?.executorKind === "comfy";
  const localDimensionAspect = dimensionControlsSelected && regionControlsSelected
    ? imageAspectRatioForDimensions(settings.width, settings.height)
    : undefined;
  return localDimensionAspect ?? (String(settings.aspect_ratio ?? selection?.defaults.aspect_ratio ?? "1:1") || "1:1");
}

const defaultSettings = imageEditDefaultSettings;
const operationReason = imageEditOperationReason;
const needsMeteredConfirmation = imageEditNeedsMeteredConfirmation;
const selectionReason = imageSelectionReason;
export { isLocalImageSelection };

/**
 * Small modal form for an image branch. It intentionally has no knowledge of
 * Canvas actions or image upload routes; those belong to CanvasWorkspace.
 */
export function CanvasImageBranchPanel({ parent, catalog, loadAssetMedia, onSubmit, onClose, initialOperation = "ai_edit", initialInstruction }: CanvasImageBranchPanelProps) {
  const parentSourceIdentity = sourceIdentity(parent);
  const [operation, setOperation] = useState<CanvasImageBranchOperation>(initialOperation);
  const [instruction, setInstruction] = useState(initialInstruction ?? parent.instruction ?? "");
  const initialSelection = useMemo(() => catalogSelection(parent, catalog), [catalog, parent]);
  const initialSettings = defaultSettings(catalog, initialSelection);
  const [selectionId, setSelectionId] = useState(initialSelection?.imageModelSelectionId ?? "");
  const [generationSettings, setGenerationSettings] = useState<Record<string, string | number | boolean>>(() => initialSettings);
  const [regionPlan, setRegionPlan] = useState<ImageRegionPlan>(() => emptyImageRegionPlan("edit", regionOutputAspectRatio(initialSelection, initialSettings)));
  const submitLock = useRef(false);
  const activeIntent = useRef("");
  activeIntent.current = `${parentSourceIdentity}:${selectionId}:${operation}`;
  useEffect(() => () => { activeIntent.current = "closed"; }, []);
  const [acceptMeteredGeneration, setAcceptMeteredGeneration] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string>();
  const maskEditorRef = useRef<ImageMaskEditorHandle>(null);
  const previousSourceRef = useRef(parentSourceIdentity);
  const source = useSourceMedia(parent, loadAssetMedia);

  const selections = catalog.selections ?? [];
  const selection = selections.find((item) => item.imageModelSelectionId === selectionId);
  const controls = useMemo(() => controlList(catalog, selection), [catalog, selection]);
  const outputAspectRatio = regionOutputAspectRatio(selection, generationSettings);
  const regionIssue = operation === "region_edit" ? imageRegionPlanIssue(regionPlan, { capabilities: selection?.structuredCapabilities, aspectRatio: outputAspectRatio, allowUnboundSource: true }) : undefined;
  const gateReason = operationReason(operation, selection) ?? regionIssue;
  const meteredConfirmationRequired = needsMeteredConfirmation(catalog, selection, operation);
  const localInpaint = operation === "inpaint" && isLocalImageSelection(selection);
  const sourceDimensions = localInpaint && source.width && source.height ? { width: source.width, height: source.height } : undefined;
  const sourceWidth = sourceDimensions?.width;
  const sourceHeight = sourceDimensions?.height;
  const localInpaintSizeIssue = localInpaintSizeMessage(sourceWidth, sourceHeight);
  const effectiveGenerationSettings = useMemo(() => {
    if (sourceWidth === undefined || sourceHeight === undefined) return { ...generationSettings };
    return { ...generationSettings, width: sourceWidth, height: sourceHeight };
  }, [generationSettings, sourceHeight, sourceWidth]);
  const sourceReady = Boolean(source.url && source.width && source.height);
  const canSubmit = Boolean(
    sourceReady
      && instruction.trim()
      && !gateReason
      && !localInpaintSizeIssue
      && (!meteredConfirmationRequired || acceptMeteredGeneration)
      && !submitting,
  );

  useEffect(() => {
    if (sourceWidth === undefined || sourceHeight === undefined) return;
    setGenerationSettings((current) => current.width === sourceWidth && current.height === sourceHeight
      ? current
      : { ...current, width: sourceWidth, height: sourceHeight });
  }, [sourceHeight, sourceWidth]);

  // A source/output switch begins a fresh intent. Keep the panel's local form
  // isolated from a late protected-media or mask export result.
  useEffect(() => {
    if (previousSourceRef.current === parentSourceIdentity) return;
    previousSourceRef.current = parentSourceIdentity;
    const next = catalogSelection(parent, catalog);
    setOperation(initialOperation);
    setInstruction(initialInstruction ?? parent.instruction ?? "");
    setSelectionId(next?.imageModelSelectionId ?? "");
    const nextSettings = defaultSettings(catalog, next);
    setGenerationSettings(nextSettings);
    setAcceptMeteredGeneration(false);
    setRegionPlan(emptyImageRegionPlan("edit", regionOutputAspectRatio(next, nextSettings)));
    setError(undefined);
    maskEditorRef.current?.clear();
  }, [catalog, initialOperation, initialInstruction, parent, parentSourceIdentity]);

  const changeSelection = (nextId: string) => {
    const next = selections.find((item) => item.imageModelSelectionId === nextId);
    const nextSettings = defaultSettings(catalog, next);
    setSelectionId(nextId);
    setGenerationSettings(nextSettings);
    setRegionPlan((current) => current.regions.length ? current : emptyImageRegionPlan("edit", regionOutputAspectRatio(next, nextSettings)));
    setAcceptMeteredGeneration(false);
    setError(undefined);
  };

  const updateControl = (control: ImageControlSpec, value: string | number | boolean) => {
    setGenerationSettings((current) => ({ ...current, [control.id]: value }));
  };

  const submit = async () => {
    if (!canSubmit || !selection || submitLock.current) return;
    submitLock.current = true;
    const intent = activeIntent.current;
    setSubmitting(true);
    setError(undefined);
    try {
      const maskFile = operation === "inpaint" ? await maskEditorRef.current?.exportPNG() : undefined;
      if (activeIntent.current !== intent) return;
      await onSubmit({
        operation,
        instruction: instruction.trim(),
        selectionId: selection.imageModelSelectionId,
        ...(maskFile ? { maskFile } : {}),
        ...(operation === "region_edit" ? { regionPlan } : {}),
        generationSettings: effectiveGenerationSettings,
        acceptMeteredGeneration,
      });
    } catch (reason: unknown) {
      if (activeIntent.current !== intent) return;
      setError(reason instanceof Error && reason.message ? reason.message : "The image branch could not be submitted.");
    } finally {
      submitLock.current = false;
      if (activeIntent.current !== "closed") setSubmitting(false);
    }
  };

  return (
    <Dialog title={`${OPERATION_LABELS[operation]} from ${parent.title}`} onClose={submitting ? undefined : onClose} className="canvas-image-branch-dialog">
      <div className="canvas-image-branch-panel" data-operation={operation} data-source-status={source.status}>
        {error && <Notice tone="danger" role="alert">{error}</Notice>}
        <div className="canvas-image-branch-source">
          <div className="canvas-image-branch-source-preview">
            {source.url ? <img src={source.url} alt={`Source: ${parent.title}`} /> : <span>{source.status === "error" ? "Source preview unavailable" : "Loading source preview…"}</span>}
          </div>
          <div>
            <strong>{parent.title}</strong>
            <small>{source.width && source.height ? `${source.width} × ${source.height}` : source.error ?? "Protected source preview"}</small>
          </div>
        </div>

        <Field label="Operation" htmlFor="canvas-image-branch-operation">
          <Select id="canvas-image-branch-operation" value={operation} onChange={(event) => { setOperation(event.target.value as CanvasImageBranchOperation); setAcceptMeteredGeneration(false); setError(undefined); }}>
            <option value="inpaint">Mask / Inpaint</option>
            <option value="ai_edit">AI Edit</option>
            <option value="variation">Variation</option>
            <option value="region_edit">Region edit</option>
          </Select>
        </Field>

        <Field label="Image model" htmlFor="canvas-image-branch-model" error={selectionReason(selection)}>
          <Select id="canvas-image-branch-model" value={selectionId} onChange={(event) => changeSelection(event.target.value)}>
            <option value="" disabled>Select an image model</option>
            {[...selections].sort((left, right) => Number(right.defaultForProvider === true) - Number(left.defaultForProvider === true)).map((item) => {
              const reason = selectionReason(item);
              return <option key={item.imageModelSelectionId} value={item.imageModelSelectionId} disabled={!item.available || item.issues.length > 0} title={reason}>{item.label}{reason ? ` · ${reason}` : ""}</option>;
            })}
          </Select>
        </Field>
        {selection?.transport === "browser" && <Notice tone="info">Browser generation uses the signed-in Web session. Native mask editing is unavailable; choose AI Edit or Variation for browser branches.</Notice>}
        {selections.some((item) => selectionReason(item)) && <Notice tone="warning" className="canvas-image-branch-model-notice">
          <strong>Unavailable image models</strong>
          <ul>{selections.filter((item) => selectionReason(item)).map((item) => <li key={`issue-${item.imageModelSelectionId}`}><strong>{item.label}</strong>: {selectionReason(item)}</li>)}</ul>
        </Notice>}

        <Field label="Instruction" htmlFor="canvas-image-branch-instruction" required hint="Describe the change while keeping the source image as the branch input.">
          <Textarea id="canvas-image-branch-instruction" rows={4} value={instruction} onChange={(event) => setInstruction(event.target.value)} />
        </Field>

        {sourceReady && operation === "inpaint" && selection?.transport !== "browser" && (
          <div className="canvas-image-branch-mask-section">
            <div className="canvas-image-branch-section-heading"><strong>Mask</strong><span>Paint the region to regenerate.</span></div>
            {localInpaint && sourceWidth !== undefined && sourceHeight !== undefined && <Notice tone="info">Local inpaint edits at the original image size ({sourceWidth} × {sourceHeight}). Width and height are fixed to the canonical source.</Notice>}
            {localInpaintSizeIssue && <Notice tone="warning">{localInpaintSizeIssue}</Notice>}
            <div className="canvas-image-branch-mask-editor" style={{ "--canvas-image-branch-source-aspect": `${source.width} / ${source.height}` } as CSSProperties}>
              <ImageMaskEditor
                ref={maskEditorRef}
                sourceURL={source.url}
                sourceWidth={source.width!}
                sourceHeight={source.height!}
                loadAssetMedia={undefined}
                onChange={() => setError(undefined)}
              />
            </div>
          </div>
        )}

        {sourceReady && operation === "region_edit" && <>
          <ImageRegionEditor key={`${parentSourceIdentity}:${selectionId}`} value={regionPlan} onChange={setRegionPlan} sourceURL={source.url} sourceWidth={source.width} sourceHeight={source.height} supportedOperations={selection?.structuredCapabilities?.regionOperations ?? []} disabled={submitting || !selection?.structuredCapabilities?.regionEdit} />
          {regionPlan.targetAspectRatio !== outputAspectRatio && <Button disabled={submitting} onClick={() => setRegionPlan((current) => ({ ...current, targetAspectRatio: outputAspectRatio }))}>Use {outputAspectRatio} output frame</Button>}
        </>}

        {controls.length > 0 && <div className="canvas-image-branch-controls">
          {controls.map((control) => {
            const lockedDimension = sourceDimensions !== undefined && isDimensionControl(control.id);
            const value = lockedDimension ? control.id === "width" ? sourceWidth : sourceHeight : generationSettings[control.id] ?? control.defaultValue ?? "";
            const disabled = submitting || control.enabled === false || Boolean(lockedDimension);
            if (control.type === "boolean") return <Field key={control.id} label={control.label} hint={control.description}><Switch label={control.label} checked={value === true} disabled={submitting || control.enabled === false} onCheckedChange={(next) => updateControl(control, next)} /></Field>;
            if (control.type === "select") return <Field key={control.id} label={control.label} htmlFor={`canvas-image-branch-control-${control.id}`} hint={control.description}><Select id={`canvas-image-branch-control-${control.id}`} value={String(value)} disabled={disabled} onChange={(event) => updateControl(control, event.target.value)}>{(control.options ?? []).map((option) => <option key={option.value} value={option.value} disabled={option.enabled === false}>{option.label}</option>)}</Select></Field>;
            const inputType = control.type === "number" || control.type === "range" ? "number" : "text";
            return <Field key={control.id} label={control.label} htmlFor={`canvas-image-branch-control-${control.id}`} hint={lockedDimension ? "Fixed to the canonical source image size." : control.description}><Input id={`canvas-image-branch-control-${control.id}`} type={inputType} value={String(value)} min={control.min} max={control.max} step={control.step} disabled={disabled} onChange={(event) => updateControl(control, inputType === "number" ? Number(event.target.value) : event.target.value)} /></Field>;
          })}
        </div>}

        {gateReason && <Notice tone="warning">{gateReason}</Notice>}
        {meteredConfirmationRequired && <Switch label="I understand this branch may use metered generation." checked={acceptMeteredGeneration} disabled={submitting} onCheckedChange={setAcceptMeteredGeneration} />}
        {!sourceReady && <Notice tone="warning">The source image is still loading. Generate becomes available after its dimensions are decoded.</Notice>}
        <div className="canvas-image-branch-actions">
          <Button onClick={onClose} disabled={submitting}>Cancel</Button>
          <Button variant="primary" loading={submitting} disabled={!canSubmit} onClick={() => void submit()}>Generate</Button>
        </div>
      </div>
    </Dialog>
  );
}

function useSourceMedia(parent: CanvasNode, loadAssetMedia?: ProtectedMediaLoader): SourceMediaState {
  const sourceUrl = sourcePreviewUrl(parent);
  const sourceKey = sourceIdentity(parent);
  const loadedSourceKey = useRef(sourceKey);
  const [media, setMedia] = useState<SourceMediaState>(() => ({ status: sourceUrl ? "loading" : "error", error: sourceUrl ? undefined : "The selected Canvas output has no protected preview." }));
  const epochRef = useRef(0);

  useEffect(() => {
    const epoch = ++epochRef.current;
    loadedSourceKey.current = sourceKey;
    let active = true;
    let ownedObjectUrl: string | undefined;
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
        ownedObjectUrl = URL.createObjectURL(blob);
        resolvedUrl = ownedObjectUrl;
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
      if (ownedObjectUrl) URL.revokeObjectURL(ownedObjectUrl);
    };
  }, [loadAssetMedia, sourceUrl, sourceKey]);
  return loadedSourceKey.current === sourceKey ? media : { status: "loading" };
}

export default CanvasImageBranchPanel;

