import { useEffect, useMemo, useRef, useState } from "react";
import "./ImageTools.css";
import { CopyFeedbackButton } from "./CopyFeedbackButton";
import type { GalleryMediaItem, ProtectedMediaLoader } from "./Gallery";
import type { LibraryAsset } from "./api/coreTypes";
import type { ImageGenerationApiClient, ImageGenerationCatalog, ImageModelSelection } from "./api/imageGenerationTypes";
import {
  buildImageEditRequest,
  imageEditDefaultSettings,
  imageEditNeedsMeteredConfirmation,
  imageEditOperationReason,
  isLocalImageSelection,
  localInpaintSizeIssue,
} from "./api/imageEditSemantics";
import { ImageMaskEditor, type ImageMaskEditorHandle } from "./components/ImageMaskEditor";
import { BeforeAfterCompare, useProtectedObjectUrl } from "./components/BeforeAfterCompare";
import type {
  AutoCensorStatus,
  ImageToolCapabilities,
  ImageToolMetadata,
  ImageToolOperation,
  ImageToolProfile,
  ImageToolSource,
  ImageToolsApiClient,
} from "./api/imageToolsClient";

type WorkspaceOperation = ImageToolOperation | "ai_edit";

const PROFILE_OPERATIONS = new Set<WorkspaceOperation>(["background_remove", "upscale", "denoise", "deblur", "jpeg_artifact"]);
const TERMINAL_RUN_STATUSES = new Set(["succeeded", "failed", "cancelled", "quarantined"]);

function requestErrorMessage(reason: unknown, fallback: string): string {
  const message = reason instanceof Error ? reason.message : "";
  if (message.includes("(409)")) return fallback + " 選択したprofileが利用できないか、入力が変更されています。";
  if (message.includes("(413)")) return fallback + " 画像が大きすぎます。";
  if (message.includes("(422)")) return fallback + " パラメータを確認してください。";
  return message || fallback;
}

export interface ImageToolsWorkspaceProps {
  item: GalleryMediaItem;
  apiClient: ImageToolsApiClient;
  imageGenerationApiClient?: ImageGenerationApiClient;
  assets?: LibraryAsset[];
  loadAssetMedia?: ProtectedMediaLoader;
  onRunCreated?: (runId: string) => void;
  onUsePrompt?: (prompt: string) => void;
  /** Load allowlisted metadata (prompt, seed, sampler, ...) into Create. */
  onLoadSettings?: (metadata: Record<string, unknown>) => void;
  onUseAsReference?: (item: GalleryMediaItem, suggestedPrompt?: string) => void;
  onCreateVariation?: (item: GalleryMediaItem, suggestedPrompt?: string) => void;
  /** Optional host action for a completed derived OutputVersion (Canvas placement). */
  onPlaceOutput?: (output: { outputVersionId: string; assetId?: string }) => Promise<void> | void;
  placeOutputLabel?: string;
  onClose: () => void;
}

function sourceForItem(item: GalleryMediaItem): ImageToolSource | undefined {
  if (item.outputVersionId) return { sourceType: "output_version", sourceId: item.outputVersionId };
  if (item.assetId) return { sourceType: "asset", sourceId: item.assetId };
  return undefined;
}

function metadataRows(metadata?: ImageToolMetadata): Array<[string, string]> {
  if (!metadata) return [];
  const preferred = [
    "format", "width", "height", "source_format", "prompt", "negative_prompt",
    "seed", "steps", "sampler", "cfg_scale", "model", "model_hash", "size", "aspect_ratio",
    "resolution", "grounding", "safety_tolerance", "version", "quality", "output_format",
    "denoise", "size_preset_id", "image_save",
    "clip_skip", "software", "character_prompts", "has_comfy_prompt", "has_comfy_workflow",
  ];
  return preferred.flatMap((key) => {
    const value = metadata.metadata[key];
    if (value === undefined || value === null || value === "") return [];
    if (key === "image_save" && typeof value === "object" && !Array.isArray(value)) {
      const imageSave = value as { format?: unknown; quality?: unknown; jpeg_background?: unknown; jpegBackground?: unknown };
      const quality = `${String(imageSave.format ?? "").toUpperCase()} · quality ${String(imageSave.quality ?? "")}`;
      const background = imageSave.format === "jpeg" ? ` · background ${String(imageSave.jpeg_background ?? imageSave.jpegBackground ?? "")}` : "";
      return [[key, `${quality}${background}`] as [string, string]];
    }
    if (key === "size" && typeof value === "object" && !Array.isArray(value)) {
      const size = value as { width?: unknown; height?: unknown };
      if (typeof size.width === "number" && typeof size.height === "number") return [[key, `${size.width} × ${size.height}`] as [string, string]];
    }
    return [[key, Array.isArray(value) ? value.join("\n") : String(value)] as [string, string]];
  });
}


function profiles(capabilities: ImageToolCapabilities | undefined, operation: string): ImageToolProfile[] {
  return capabilities?.operations[operation] ?? [];
}

function autoCensorReasonHint(reason: string): string {
  switch (reason) {
    case "ok":
      return "";
    case "model_unavailable":
      return "Detection model is not available.";
    case "engine_unavailable":
      return "Manual Image Censor engine is unavailable.";
    default:
      return reason.replaceAll("_", " ");
  }
}

function aiSelectionUsable(selection: ImageModelSelection): boolean {
  return !imageEditOperationReason("ai_edit", selection, "Image Tools") || !imageEditOperationReason("inpaint", selection, "Image Tools");
}

export function ImageToolsWorkspace({
  item,
  apiClient,
  imageGenerationApiClient,
  assets = [],
  loadAssetMedia,
  onRunCreated,
  onUsePrompt,
  onLoadSettings,
  onUseAsReference,
  onCreateVariation,
  onPlaceOutput,
  placeOutputLabel = "Place result",
  onClose,
}: ImageToolsWorkspaceProps) {
  const source = useMemo(() => sourceForItem(item), [item]);
  const maskRef = useRef<ImageMaskEditorHandle>(null);
  const [metadata, setMetadata] = useState<ImageToolMetadata>();
  const [metadataState, setMetadataState] = useState<"loading" | "ready" | "error">("loading");
  const [capabilities, setCapabilities] = useState<ImageToolCapabilities>();
  const [catalog, setCatalog] = useState<ImageGenerationCatalog>();
  const [operation, setOperation] = useState<WorkspaceOperation>("mosaic");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string>();
  const [maskDirty, setMaskDirty] = useState(false);
  const [blockSize, setBlockSize] = useState(16);
  const [blurRadius, setBlurRadius] = useState(12);
  const [cropX, setCropX] = useState(0);
  const [cropY, setCropY] = useState(0);
  const [cropWidth, setCropWidth] = useState(item.width ?? 1024);
  const [cropHeight, setCropHeight] = useState(item.height ?? 1024);
  const [rotateDegrees, setRotateDegrees] = useState<90 | 180 | 270>(90);
  const [flipAxis, setFlipAxis] = useState<"horizontal" | "vertical">("horizontal");
  const [resizeWidth, setResizeWidth] = useState(item.width ?? 1024);
  const [resizeHeight, setResizeHeight] = useState(item.height ?? 1024);

  const [backgroundProfile, setBackgroundProfile] = useState("solid_color");
  const [backgroundTolerance, setBackgroundTolerance] = useState(24);
  const [backgroundFeather, setBackgroundFeather] = useState(1.5);
  const [brightness, setBrightness] = useState(1);
  const [contrast, setContrast] = useState(1);
  const [saturation, setSaturation] = useState(1);
  const [sharpness, setSharpness] = useState(1);
  const [gamma, setGamma] = useState(1);
  const [autoCutoff, setAutoCutoff] = useState(0.5);
  const [denoiseProfile, setDenoiseProfile] = useState("local_median");
  const [denoiseSize, setDenoiseSize] = useState(3);
  const [deblurProfile, setDeblurProfile] = useState("local_unsharp");
  const [deblurRadius, setDeblurRadius] = useState(2);
  const [deblurPercent, setDeblurPercent] = useState(150);
  const [jpegProfile, setJpegProfile] = useState("local_jpeg_cleanup");
  const [jpegStrength, setJpegStrength] = useState(1);
  const [upscaleProfile, setUpscaleProfile] = useState("local_lanczos");
  const [upscaleScale, setUpscaleScale] = useState(2);
  const [outputFormat, setOutputFormat] = useState<"png" | "jpeg" | "webp" | "tiff">("png");
  const [outputQuality, setOutputQuality] = useState(92);
  const [stripMetadata, setStripMetadata] = useState(true);
  const [watermarkText, setWatermarkText] = useState("");
  const [watermarkFontSize, setWatermarkFontSize] = useState(32);
  const [watermarkOpacity, setWatermarkOpacity] = useState(180);
  const [watermarkTile, setWatermarkTile] = useState(false);
  const [watermarkAssetId, setWatermarkAssetId] = useState("");
  const [watermarkScale, setWatermarkScale] = useState(0.25);
  const [textFontId, setTextFontId] = useState("default");
  const [textColor, setTextColor] = useState("#ffffff");
  const [outlineWidth, setOutlineWidth] = useState(2);
  const [outlineColor, setOutlineColor] = useState("#000000");
  const [overlayRotation, setOverlayRotation] = useState(0);
  const [textAlign, setTextAlign] = useState<"left" | "center" | "right">("left");
  const [textBalloon, setTextBalloon] = useState(false);
  const [overlayX, setOverlayX] = useState(0.02);
  const [overlayY, setOverlayY] = useState(0.02);

  const [previewUrl, setPreviewUrl] = useState<string>();
  const [previewBusy, setPreviewBusy] = useState(false);
  const [compareVisible, setCompareVisible] = useState(false);
  const [lastRun, setLastRun] = useState<{ runId: string; status: string; outputUrl?: string; outputVersionId?: string; outputAssetId?: string }>();
  const [placing, setPlacing] = useState(false);

  const [aiInstruction, setAiInstruction] = useState("");
  const [aiSelectionId, setAiSelectionId] = useState("");
  const [aiUseMask, setAiUseMask] = useState(false);
  const [aiAcceptMetered, setAiAcceptMetered] = useState(false);
  const [autoCensor, setAutoCensor] = useState<AutoCensorStatus>();
  const [autoCensorPresetId, setAutoCensorPresetId] = useState("default");
  const [autoCensorBusy, setAutoCensorBusy] = useState(false);

  useEffect(() => {
    let active = true;
    if (!source) {
      setMetadataState("error");
      return () => { active = false; };
    }
    setMetadataState("loading");
    void Promise.all([
      apiClient.inspect(source),
      apiClient.capabilities().catch(() => undefined),
    ]).then(([result, nextCapabilities]) => {
      if (!active) return;
      setMetadata(result);
      if (nextCapabilities) setCapabilities(nextCapabilities);
      setMetadataState("ready");
    }).catch(() => {
      if (active) setMetadataState("error");
    });
    return () => { active = false; };
  }, [apiClient, source]);

  useEffect(() => {
    let active = true;
    if (!apiClient.autoCensorStatus) {
      setAutoCensor({ available: false, reason: "engine_unavailable", presets: [] });
      return () => { active = false; };
    }
    void apiClient.autoCensorStatus().then((status) => {
      if (!active) return;
      setAutoCensor(status);
      const firstAvailable = status.presets.find((preset) => preset.available !== false)?.id;
      const first = firstAvailable ?? status.presets[0]?.id;
      if (first) setAutoCensorPresetId(first);
    }).catch(() => {
      if (active) setAutoCensor({ available: false, reason: "engine_unavailable", presets: [] });
    });
    return () => { active = false; };
  }, [apiClient]);

  // Prefer an installed Japanese face so CJK text never renders as tofu with
  // the Latin-only builtin default. The user can still pick any font.
  useEffect(() => {
    const preferred = capabilities?.fonts?.find((font) => font.available && font.japanese);
    if (preferred) setTextFontId((current) => current === "default" ? preferred.fontId : current);
  }, [capabilities]);

  useEffect(() => {
    let active = true;
    if (!imageGenerationApiClient?.getImageGenerationCatalog) return () => { active = false; };
    void imageGenerationApiClient.getImageGenerationCatalog().then((next) => {
      if (!active) return;
      setCatalog(next);
      setAiSelectionId((current) => current || next.selections.find(aiSelectionUsable)?.imageModelSelectionId || "");
    }).catch(() => undefined);
    return () => { active = false; };
  }, [imageGenerationApiClient]);

  useEffect(() => {
    const metadataWidth = typeof metadata?.metadata.width === "number" ? metadata.metadata.width : undefined;
    const metadataHeight = typeof metadata?.metadata.height === "number" ? metadata.metadata.height : undefined;
    const width = item.width ?? metadataWidth;
    const height = item.height ?? metadataHeight;
    if (width) { setResizeWidth(width); setCropWidth(width); }
    if (height) { setResizeHeight(height); setCropHeight(height); }
  }, [item.height, item.width, metadata]);

  useEffect(() => {
    setMaskDirty(false);
    setCompareVisible(false);
  }, [operation]);

  useEffect(() => () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  // Follow the most recent derived Run until it is terminal so its canonical
  // OutputVersion can be compared with the source (the AI-profile compare).
  useEffect(() => {
    if (!lastRun || TERMINAL_RUN_STATUSES.has(lastRun.status) || !apiClient.getRun) return undefined;
    let active = true;
    const timer = window.setTimeout(() => {
      void apiClient.getRun!(lastRun.runId).then((result) => {
        if (!active) return;
        setLastRun({ runId: result.runId, status: result.status, outputUrl: result.outputAssetUrls[0], outputVersionId: result.outputVersionIds[0], outputAssetId: result.outputAssetIds[0] });
      }).catch(() => undefined);
    }, 1500);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [apiClient, lastRun]);

  // Exact lineage parent (never "some other output") for Before/After.
  const [parentCompareVisible, setParentCompareVisible] = useState(false);
  const parentObjectUrl = useProtectedObjectUrl(parentCompareVisible && metadata?.parent ? `/api/v1/assets/${metadata.parent.assetId}/content` : undefined, loadAssetMedia);
  const maskWidth = item.width ?? (typeof metadata?.metadata.width === "number" ? metadata.metadata.width : 1);
  const maskHeight = item.height ?? (typeof metadata?.metadata.height === "number" ? metadata.metadata.height : 1);
  const localMaskedOperations = new Set<WorkspaceOperation>([
    "mosaic", "blur", "blackout", "restore_parent", "background_remove", "adjust",
    "auto_color", "denoise", "deblur", "jpeg_artifact",
  ]);
  const contentUrl = item.contentUrl;
  const sourceObjectUrl = useProtectedObjectUrl(contentUrl, loadAssetMedia);
  const lastOutputObjectUrl = useProtectedObjectUrl(lastRun?.status === "succeeded" ? lastRun.outputUrl : undefined, loadAssetMedia);
  const fonts = capabilities?.fonts?.length ? capabilities.fonts : [{ fontId: "default", label: "Default sans (built-in)", available: true, japanese: false }];
  const metadataPreservingFormats = capabilities?.metadataPreservingFormats ?? [];
  const canKeepMetadata = metadataPreservingFormats.includes(outputFormat);
  const selectedProfileId = operation === "background_remove" ? backgroundProfile
    : operation === "upscale" ? upscaleProfile
      : operation === "denoise" ? denoiseProfile
        : operation === "deblur" ? deblurProfile
          : operation === "jpeg_artifact" ? jpegProfile
            : undefined;
  const selectedProfile = selectedProfileId ? profiles(capabilities, operation).find((row) => row.profileId === selectedProfileId) : undefined;
  const externalProfileSelected = PROFILE_OPERATIONS.has(operation) && Boolean(selectedProfile && !selectedProfile.builtin);
  const selectedProfileUnavailable = PROFILE_OPERATIONS.has(operation) && selectedProfile !== undefined && !selectedProfile.available;
  const canPreview = Boolean(apiClient.preview) && operation !== "ai_edit" && operation !== "restore_parent" && !externalProfileSelected;
  const imageAssets = assets.filter((asset) => asset.mediaType === "picture" && asset.state === "ready");
  const selectedAiModel = catalog?.selections.find((selection) => selection.imageModelSelectionId === aiSelectionId);
  const aiOperation = aiUseMask ? "inpaint" : "ai_edit";
  const aiCanInpaint = !imageEditOperationReason("inpaint", selectedAiModel, "Image Tools");
  const aiGateReason = imageEditOperationReason(aiOperation, selectedAiModel, "Image Tools");
  const aiMeteredRequired = Boolean(catalog && imageEditNeedsMeteredConfirmation(catalog, selectedAiModel, aiOperation));
  const aiSizeIssue = aiUseMask && isLocalImageSelection(selectedAiModel) ? localInpaintSizeIssue(maskWidth, maskHeight) : undefined;
  const showsMask = localMaskedOperations.has(operation) || (operation === "ai_edit" && aiUseMask);
  const selectedAutoCensorPreset = (autoCensor?.presets.length ? autoCensor.presets : [{ id: "default", name: "Default", schemaVersion: 1 }]).find(
    (preset) => preset.id === autoCensorPresetId,
  );
  const selectedPresetUnavailable = selectedAutoCensorPreset?.available === false;
  const autoCensorPresets = autoCensor?.presets ?? [];
  const autoCensorListLoaded = autoCensorPresets.length > 0;
  const autoCensorHasAvailablePreset = autoCensorPresets.some((preset) => preset.available !== false);
  const autoCensorSelectorEnabled = Boolean(apiClient.autoCensorMask) && autoCensorListLoaded;
  const autoCensorDetectEnabled = autoCensorSelectorEnabled && autoCensorHasAvailablePreset && !selectedPresetUnavailable;
  const runAutoCensor = async (): Promise<Blob | undefined> => {
    if (!source || !apiClient.autoCensorMask || !autoCensorDetectEnabled || autoCensorBusy) return undefined;
    setAutoCensorBusy(true);
    setMessage(undefined);
    try {
      return await apiClient.autoCensorMask(source, autoCensorPresetId || "default");
    } catch (reason) {
      setMessage(requestErrorMessage(reason, "Auto Censor failed."));
      return undefined;
    } finally {
      setAutoCensorBusy(false);
    }
  };
  const canSubmit = Boolean(
    source
      && contentUrl
      && !busy
      && (operation !== "restore_parent" || metadata?.parentAvailable)
      && (operation !== "crop" || (cropX >= 0 && cropY >= 0 && cropWidth > 0 && cropHeight > 0 && cropX + cropWidth <= maskWidth && cropY + cropHeight <= maskHeight))
      && (operation !== "watermark_text" || watermarkText.trim())
      && (operation !== "watermark_image" || watermarkAssetId)
      && !selectedProfileUnavailable
      && resizeWidth > 0
      && resizeHeight > 0,
  );

  const localParameters = (): Record<string, unknown> => {
    switch (operation) {
      case "mosaic": return { block_size: blockSize };
      case "blur": return { radius: blurRadius };
      case "crop": return { x: cropX, y: cropY, width: cropWidth, height: cropHeight };
      case "rotate": return { degrees: rotateDegrees };
      case "flip": return { axis: flipAxis };
      case "resize": return { width: resizeWidth, height: resizeHeight };
      case "background_remove": return { profile_id: backgroundProfile, mode: "corner", tolerance: backgroundTolerance, feather: backgroundFeather };
      case "adjust": return { brightness, contrast, saturation, sharpness, gamma };
      case "auto_color": return { cutoff: autoCutoff };
      case "denoise": return { profile_id: denoiseProfile, size: denoiseSize };
      case "deblur": return { profile_id: deblurProfile, radius: deblurRadius, percent: deblurPercent, threshold: 3 };
      case "jpeg_artifact": return { profile_id: jpegProfile, strength: jpegStrength };
      case "upscale": return { profile_id: upscaleProfile, scale: upscaleScale };
      case "convert": return { format: outputFormat, quality: outputQuality, strip_metadata: stripMetadata || !canKeepMetadata };
      case "metadata_strip": return { format: outputFormat, quality: outputQuality, strip_metadata: true };
      case "watermark_text": return {
        text: watermarkText,
        font_id: textFontId,
        font_size: watermarkFontSize,
        opacity: watermarkOpacity,
        tile: watermarkTile && !textBalloon,
        balloon: textBalloon,
        color: textColor,
        outline_width: outlineWidth,
        outline_color: outlineColor,
        rotation: overlayRotation,
        align: textAlign,
        x: overlayX,
        y: overlayY,
      };
      case "watermark_image": return { scale: watermarkScale, opacity: watermarkOpacity, rotation: overlayRotation, x: overlayX, y: overlayY };
      default: return {};
    }
  };

  // Export the mask while the editor is still enabled: the editor fences an
  // in-flight export when it becomes disabled, and ``busy`` disables it.
  const exportDirtyMask = async (): Promise<File | undefined> => {
    if (!localMaskedOperations.has(operation) || !maskDirty) return undefined;
    return maskRef.current?.exportPNG();
  };
  const uploadMaskFile = async (mask: File | undefined): Promise<string | undefined> =>
    mask ? (await apiClient.uploadMask(mask)).assetId : undefined;

  const runPreview = async () => {
    if (!source || !canPreview || !apiClient.preview) return;
    setMessage(undefined);
    let maskFile: File | undefined;
    try {
      maskFile = await exportDirtyMask();
    } catch (reason: unknown) {
      setMessage(requestErrorMessage(reason, "Maskを書き出せませんでした。"));
      return;
    }
    setPreviewBusy(true);
    try {
      const maskAssetId = await uploadMaskFile(maskFile);
      const preview = await apiClient.preview({
        ...source,
        operation,
        parameters: localParameters(),
        maskAssetId,
        overlayAssetId: operation === "watermark_image" ? watermarkAssetId : undefined,
        maxEdge: 1280,
      });
      setPreviewUrl(URL.createObjectURL(preview.blob));
      setCompareVisible(true);
      if (preview.outputWidth && preview.outputHeight) setMessage(`Preview: ${preview.outputWidth}×${preview.outputHeight}（保存されていません）`);
    } catch (reason: unknown) {
      setMessage(requestErrorMessage(reason, "Previewを作成できませんでした。"));
    } finally {
      setPreviewBusy(false);
    }
  };

  const submitLocal = async () => {
    if (!source || operation === "ai_edit" || !canSubmit) return;
    setMessage(undefined);
    let maskFile: File | undefined;
    try {
      maskFile = await exportDirtyMask();
    } catch (reason: unknown) {
      setMessage(requestErrorMessage(reason, "Maskを書き出せませんでした。"));
      return;
    }
    setBusy(true);
    try {
      const maskAssetId = await uploadMaskFile(maskFile);
      if (operation === "restore_parent" && !maskAssetId) {
        setMessage("Restore from Parentには復元範囲のMaskが必要です。");
        return;
      }
      const run = await apiClient.createRun({
        ...source,
        operation,
        parameters: localParameters(),
        maskAssetId,
        overlayAssetId: operation === "watermark_image" ? watermarkAssetId : undefined,
        idempotencyKey: "image-tool:" + Date.now() + ":" + operation,
      });
      setMessage("Queued: " + operation);
      setLastRun({ runId: run.runId, status: run.status });
      onRunCreated?.(run.runId);
    } catch (reason: unknown) {
      setMessage(requestErrorMessage(reason, "Image Toolを開始できませんでした。"));
    } finally {
      setBusy(false);
    }
  };

  const submitAiEdit = async () => {
    if (!imageGenerationApiClient || !catalog || !selectedAiModel || !metadata?.assetId || !aiInstruction.trim()) return;
    if (aiGateReason) {
      setMessage(aiGateReason);
      return;
    }
    if (aiSizeIssue) {
      setMessage(aiSizeIssue);
      return;
    }
    if (aiMeteredRequired && !aiAcceptMetered) {
      setMessage("このImage Modelの参照編集にはmetered実行の確認が必要です。");
      return;
    }
    setMessage(undefined);
    let mask: File | undefined;
    if (aiUseMask) {
      if (!maskDirty) {
        setMessage("Mask範囲を指定してください。");
        return;
      }
      try {
        mask = await maskRef.current?.exportPNG();
      } catch (reason: unknown) {
        setMessage(requestErrorMessage(reason, "Maskを書き出せませんでした。"));
        return;
      }
      if (!mask) {
        setMessage("Maskを書き出せませんでした。");
        return;
      }
    }
    setBusy(true);
    try {
      const maskAssetId = mask ? (await apiClient.uploadMask(mask)).assetId : undefined;
      const job = await imageGenerationApiClient.createGeneration(buildImageEditRequest({
        operation: aiOperation,
        instruction: aiInstruction,
        selection: selectedAiModel,
        sourceAssetId: metadata.assetId,
        maskAssetId,
        sourceWidth: maskWidth,
        sourceHeight: maskHeight,
        generationSettings: imageEditDefaultSettings(catalog, selectedAiModel),
        acceptMeteredGeneration: aiAcceptMetered,
        idempotencyKey: "image-tools-ai-edit:" + Date.now(),
      }));
      setMessage("Queued AI Edit: " + selectedAiModel.label);
      onRunCreated?.(job.id);
    } catch (reason: unknown) {
      setMessage(reason instanceof Error ? reason.message : "AI Editを開始できませんでした。");
    } finally {
      setBusy(false);
    }
  };

  const profileOptions = (operationName: string, value: string, onChange: (value: string) => void) => {
    const rows = profiles(capabilities, operationName);
    return <label>Profile
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        {rows.length === 0 && <option value={value}>{value}</option>}
        {rows.map((profile) => <option key={profile.profileId} value={profile.profileId} disabled={!profile.available}>{profile.label}{profile.builtin ? "" : profile.available ? " · AI" : " · Unavailable"}</option>)}
      </select>
    </label>;
  };

  return <div className="image-tools-overlay" role="dialog" aria-modal="true" aria-label="Image Tools">
    <section className="image-tools-workspace panel-card">
      <header className="image-tools-heading">
        <div>
          <p className="eyebrow">IMAGE TOOLS</p>
          <h2>{item.label ?? item.title}</h2>
          <p>元画像を上書きせず、後処理は新しいOutputVersion、AI Editは既存Generation Runとして保存します。</p>
        </div>
        <button type="button" className="icon-button" aria-label="Close Image Tools" onClick={onClose}>×</button>
      </header>

      {!source || !contentUrl ? <p className="form-error" role="alert">この項目には編集可能な画像lineageがありません。</p> : <div className="image-tools-layout">
        <div className="image-tools-editor">
          <div className="image-tools-operation-row">
            <label>Operation
              <select value={operation} onChange={(event) => setOperation(event.target.value as WorkspaceOperation)}>
                <optgroup label="Edit">
                  <option value="mosaic">Mosaic</option>
                  <option value="blur">Blur</option>
                  <option value="blackout">Blackout</option>
                  <option value="restore_parent" disabled={!metadata?.parentAvailable}>Restore from Parent</option>
                  <option value="crop">Crop</option>
                  <option value="rotate">Rotate</option>
                  <option value="flip">Flip</option>
                  <option value="resize">Resize</option>
                </optgroup>
                <optgroup label="Adjust / Enhance">
                  <option value="adjust">Manual Adjust</option>
                  <option value="auto_color">Auto Color</option>
                  <option value="denoise">Denoise</option>
                  <option value="deblur">Deblur</option>
                  <option value="jpeg_artifact">JPEG Cleanup</option>
                </optgroup>
                <optgroup label="Background / Export">
                  <option value="background_remove">Remove Background</option>
                  <option value="upscale">Upscale</option>
                  <option value="convert">Convert / Export</option>
                  <option value="metadata_strip">Strip Metadata</option>
                </optgroup>
                <optgroup label="Text / Overlay">
                  <option value="watermark_text">Text / Balloon</option>
                  <option value="watermark_image">Image / Material overlay</option>
                </optgroup>
                {imageGenerationApiClient && <optgroup label="AI"><option value="ai_edit">AI Edit / Inpaint</option></optgroup>}
              </select>
            </label>

            {operation === "mosaic" && <label>Block size <input type="number" min="2" max="256" value={blockSize} onChange={(event) => setBlockSize(Number(event.target.value))} /></label>}
            {operation === "blur" && <label>Radius <input type="number" min="0.1" max="128" step="0.5" value={blurRadius} onChange={(event) => setBlurRadius(Number(event.target.value))} /></label>}
            {operation === "crop" && <><label>X <input type="number" min="0" value={cropX} onChange={(event) => setCropX(Number(event.target.value))} /></label><label>Y <input type="number" min="0" value={cropY} onChange={(event) => setCropY(Number(event.target.value))} /></label><label>Width <input type="number" min="1" value={cropWidth} onChange={(event) => setCropWidth(Number(event.target.value))} /></label><label>Height <input type="number" min="1" value={cropHeight} onChange={(event) => setCropHeight(Number(event.target.value))} /></label></>}
            {operation === "rotate" && <label>Degrees <select value={rotateDegrees} onChange={(event) => setRotateDegrees(Number(event.target.value) as 90 | 180 | 270)}><option value={90}>90°</option><option value={180}>180°</option><option value={270}>270°</option></select></label>}
            {operation === "flip" && <label>Axis <select value={flipAxis} onChange={(event) => setFlipAxis(event.target.value as "horizontal" | "vertical")}><option value="horizontal">Horizontal</option><option value="vertical">Vertical</option></select></label>}
            {operation === "resize" && <><label>Width <input type="number" min="1" value={resizeWidth} onChange={(event) => setResizeWidth(Number(event.target.value))} /></label><label>Height <input type="number" min="1" value={resizeHeight} onChange={(event) => setResizeHeight(Number(event.target.value))} /></label></>}

            {operation === "background_remove" && <>{profileOptions("background_remove", backgroundProfile, setBackgroundProfile)}{backgroundProfile === "solid_color" && <><label>Tolerance <input type="number" min="0" max="255" value={backgroundTolerance} onChange={(event) => setBackgroundTolerance(Number(event.target.value))} /></label><label>Feather <input type="number" min="0" max="64" step="0.5" value={backgroundFeather} onChange={(event) => setBackgroundFeather(Number(event.target.value))} /></label></>}</>}
            {operation === "adjust" && <><label>Brightness <input type="number" min="0" max="4" step="0.05" value={brightness} onChange={(event) => setBrightness(Number(event.target.value))} /></label><label>Contrast <input type="number" min="0" max="4" step="0.05" value={contrast} onChange={(event) => setContrast(Number(event.target.value))} /></label><label>Saturation <input type="number" min="0" max="4" step="0.05" value={saturation} onChange={(event) => setSaturation(Number(event.target.value))} /></label><label>Sharpness <input type="number" min="0" max="4" step="0.05" value={sharpness} onChange={(event) => setSharpness(Number(event.target.value))} /></label><label>Gamma <input type="number" min="0.1" max="5" step="0.05" value={gamma} onChange={(event) => setGamma(Number(event.target.value))} /></label></>}
            {operation === "auto_color" && <label>Cutoff % <input type="number" min="0" max="20" step="0.1" value={autoCutoff} onChange={(event) => setAutoCutoff(Number(event.target.value))} /></label>}
            {operation === "denoise" && <>{profileOptions("denoise", denoiseProfile, setDenoiseProfile)}{denoiseProfile === "local_median" && <label>Kernel <select value={denoiseSize} onChange={(event) => setDenoiseSize(Number(event.target.value))}><option value={3}>3</option><option value={5}>5</option><option value={7}>7</option><option value={9}>9</option></select></label>}</>}
            {operation === "deblur" && <>{profileOptions("deblur", deblurProfile, setDeblurProfile)}{deblurProfile === "local_unsharp" && <><label>Radius <input type="number" min="0.1" max="16" step="0.1" value={deblurRadius} onChange={(event) => setDeblurRadius(Number(event.target.value))} /></label><label>Percent <input type="number" min="1" max="500" value={deblurPercent} onChange={(event) => setDeblurPercent(Number(event.target.value))} /></label></>}</>}
            {operation === "jpeg_artifact" && <>{profileOptions("jpeg_artifact", jpegProfile, setJpegProfile)}<label>Strength <input type="number" min="0" max="3" step="0.1" value={jpegStrength} onChange={(event) => setJpegStrength(Number(event.target.value))} /></label></>}
            {operation === "upscale" && <>{profileOptions("upscale", upscaleProfile, setUpscaleProfile)}<label>Scale <select value={upscaleScale} onChange={(event) => setUpscaleScale(Number(event.target.value))}><option value={2}>2×</option><option value={3}>3×</option><option value={4}>4×</option></select></label></>}
            {(operation === "convert" || operation === "metadata_strip") && <><label>Format <select value={outputFormat} onChange={(event) => setOutputFormat(event.target.value as typeof outputFormat)}><option value="png">PNG</option><option value="jpeg">JPEG</option><option value="webp">WebP</option><option value="tiff">TIFF</option></select></label><label>Quality <input type="number" min="1" max="100" value={outputQuality} onChange={(event) => setOutputQuality(Number(event.target.value))} /></label>{operation === "convert" && <label className="image-tools-checkbox" title={canKeepMetadata ? "OFFにするとprompt / negative / seed / sampler / modelだけを安全に再埋め込みします。workflow graphや任意chunkはコピーしません。" : "この形式では生成metadataを保持できません。"}><input type="checkbox" checked={stripMetadata || !canKeepMetadata} disabled={!canKeepMetadata} onChange={(event) => setStripMetadata(event.target.checked)} /> Strip metadata{canKeepMetadata ? (stripMetadata ? "" : " (keep prompt/seed/model only)") : " (required for this format)"}</label>}</>}
            {operation === "watermark_text" && <>
              <label className="image-tools-wide">Text <textarea rows={3} value={watermarkText} maxLength={2000} onChange={(event) => setWatermarkText(event.target.value)} placeholder="複数行可" /></label>
              <label>Font <select value={textFontId} onChange={(event) => setTextFontId(event.target.value)}>{fonts.map((font) => <option key={font.fontId} value={font.fontId} disabled={!font.available}>{font.label}{font.available ? "" : " · Unavailable"}</option>)}</select></label>
              <label>Font size <input type="number" min="8" max="512" value={watermarkFontSize} onChange={(event) => setWatermarkFontSize(Number(event.target.value))} /></label>
              <label>Color <input type="color" value={textColor} onChange={(event) => setTextColor(event.target.value)} /></label>
              <label>Outline <input type="number" min="0" max="32" value={outlineWidth} onChange={(event) => setOutlineWidth(Number(event.target.value))} /></label>
              <label>Outline color <input type="color" value={outlineColor} onChange={(event) => setOutlineColor(event.target.value)} /></label>
              <label>Align <select value={textAlign} onChange={(event) => setTextAlign(event.target.value as typeof textAlign)}><option value="left">Left</option><option value="center">Center</option><option value="right">Right</option></select></label>
              <label>Opacity <input type="number" min="0" max="255" value={watermarkOpacity} onChange={(event) => setWatermarkOpacity(Number(event.target.value))} /></label>
              <label>Rotate° <input type="number" min="-180" max="180" value={overlayRotation} onChange={(event) => setOverlayRotation(Number(event.target.value))} /></label>
              <label>X <input type="range" min="0" max="1" step="0.01" value={overlayX} onChange={(event) => setOverlayX(Number(event.target.value))} /></label>
              <label>Y <input type="range" min="0" max="1" step="0.01" value={overlayY} onChange={(event) => setOverlayY(Number(event.target.value))} /></label>
              <label className="image-tools-checkbox"><input type="checkbox" checked={textBalloon} onChange={(event) => {
                const enabled = event.target.checked;
                setTextBalloon(enabled);
                // White text on the default white balloon is unreadable; switch
                // the untouched default to dark text without an outline.
                if (enabled && textColor.toLowerCase() === "#ffffff") { setTextColor("#111111"); setOutlineWidth(0); }
              }} /> Speech balloon</label>
              <label className="image-tools-checkbox"><input type="checkbox" checked={watermarkTile && !textBalloon} disabled={textBalloon} onChange={(event) => setWatermarkTile(event.target.checked)} /> Tile</label>
            </>}
            {operation === "watermark_image" && <>
              <label>Overlay asset <select value={watermarkAssetId} onChange={(event) => setWatermarkAssetId(event.target.value)}><option value="">Select image asset</option>{imageAssets.map((asset) => <option key={asset.assetId} value={asset.assetId}>{asset.label}</option>)}</select></label>
              <label>Scale <input type="number" min="0.01" max="2" step="0.01" value={watermarkScale} onChange={(event) => setWatermarkScale(Number(event.target.value))} /></label>
              <label>Opacity <input type="number" min="0" max="255" value={watermarkOpacity} onChange={(event) => setWatermarkOpacity(Number(event.target.value))} /></label>
              <label>Rotate° <input type="number" min="-180" max="180" value={overlayRotation} onChange={(event) => setOverlayRotation(Number(event.target.value))} /></label>
              <label>X <input type="range" min="0" max="1" step="0.01" value={overlayX} onChange={(event) => setOverlayX(Number(event.target.value))} /></label>
              <label>Y <input type="range" min="0" max="1" step="0.01" value={overlayY} onChange={(event) => setOverlayY(Number(event.target.value))} /></label>
            </>}
          </div>

          {operation === "ai_edit" && <section className="image-tools-ai-edit panel-card">
            <div>
              <p className="eyebrow">AI EDIT</p>
              <h3>Existing Image Model registry</h3>
              <p className="heading-copy">OpenAI / Gemini / NovelAI / ComfyUIなど、現在のCatalogで利用可能な画像参照モデルをそのまま使います。</p>
            </div>
            <label>Image model<select value={aiSelectionId} onChange={(event) => { setAiSelectionId(event.target.value); setAiAcceptMetered(false); }}>
              <option value="" disabled>Select model</option>
              {(catalog?.selections ?? []).map((selection) => {
                const reason = aiSelectionUsable(selection) ? undefined : imageEditOperationReason("ai_edit", selection, "Image Tools");
                return <option key={selection.imageModelSelectionId} value={selection.imageModelSelectionId} disabled={Boolean(reason)} title={reason}>{selection.label}{reason ? " · Unavailable" : ""}</option>;
              })}
            </select></label>
            <label>Instruction<textarea rows={4} value={aiInstruction} onChange={(event) => setAiInstruction(event.target.value)} placeholder="Describe the edit…" /></label>
            <label className="image-tools-checkbox"><input type="checkbox" checked={aiUseMask} disabled={!aiCanInpaint && !aiUseMask} onChange={(event) => { setAiUseMask(event.target.checked); setAiAcceptMetered(false); }} /> Use mask / Inpaint</label>
            {selectedAiModel && aiGateReason && <p className="form-error">{aiGateReason}</p>}
            {aiSizeIssue && <p className="form-error">{aiSizeIssue}</p>}
            {aiMeteredRequired && <label className="image-tools-checkbox"><input type="checkbox" checked={aiAcceptMetered} onChange={(event) => setAiAcceptMetered(event.target.checked)} /> Confirm metered reference generation</label>}
          </section>}

          {showsMask
            ? <>
              <div className="image-tools-operation-row">
                <label>Auto Censor preset
                  <select
                    aria-label="Auto Censor preset"
                    value={autoCensorPresetId}
                    disabled={!autoCensorSelectorEnabled || autoCensorBusy || busy}
                    onChange={(event) => setAutoCensorPresetId(event.target.value)}
                  >
                    {(autoCensor?.presets.length ? autoCensor.presets : [{ id: "default", name: "Default", schemaVersion: 1 }]).map((preset) => (
                      <option
                        key={preset.id}
                        value={preset.id}
                        disabled={preset.available === false}
                        title={preset.available === false ? (autoCensorReasonHint(preset.reason ?? "") || "Unavailable") : undefined}
                      >
                        {preset.name}{preset.available === false ? " · Unavailable" : ""}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
              {autoCensor && !autoCensorListLoaded && <p className="form-hint" role="status">Manual Image Censor engine is unavailable. Manual mask and mosaic still work.</p>}
              {autoCensorListLoaded && selectedPresetUnavailable && (
                <p className="form-hint" role="status">
                  {autoCensorReasonHint(selectedAutoCensorPreset?.reason ?? "") || "Selected preset is unavailable."} Manual mask and mosaic still work.
                </p>
              )}
              <ImageMaskEditor
                key={operation}
                ref={maskRef}
                sourceURL={contentUrl}
                sourceWidth={maskWidth}
                sourceHeight={maskHeight}
                loadAssetMedia={loadAssetMedia}
                disabled={busy || autoCensorBusy}
                onChange={setMaskDirty}
                onAiSelectMask={apiClient.autoCensorMask ? runAutoCensor : undefined}
                aiActionLabel="Auto Censor"
                aiSelectDisabled={!autoCensorDetectEnabled || autoCensorBusy}
              />
            </>
            : <div className="image-tools-source-preview">{loadAssetMedia ? <ProtectedPreview contentUrl={contentUrl} loadAssetMedia={loadAssetMedia} /> : <img src={contentUrl} alt="Image tool source" />}</div>}

          {compareVisible && sourceObjectUrl && previewUrl && <BeforeAfterCompare beforeUrl={sourceObjectUrl} afterUrl={previewUrl} beforeLabel="Source" afterLabel="Preview (unsaved)" onClose={() => setCompareVisible(false)} />}
          {!compareVisible && sourceObjectUrl && lastOutputObjectUrl && <BeforeAfterCompare beforeUrl={sourceObjectUrl} afterUrl={lastOutputObjectUrl} beforeLabel="Source" afterLabel="Derived output" />}
          {metadata?.parent && !lastOutputObjectUrl && !compareVisible && <button type="button" className="secondary-button tiny" aria-pressed={parentCompareVisible} onClick={() => setParentCompareVisible((value) => !value)}>{parentCompareVisible ? "Hide parent compare" : "Compare with parent"}</button>}
          {parentCompareVisible && parentObjectUrl && sourceObjectUrl && <BeforeAfterCompare beforeUrl={parentObjectUrl} afterUrl={sourceObjectUrl} beforeLabel="Parent" afterLabel="This output" onClose={() => setParentCompareVisible(false)} />}
          {lastRun && <p className="form-hint" role="status">Last run: {lastRun.status}{lastRun.status === "succeeded" ? " · 新しいOutputVersionとしてGalleryに追加されました。" : ""}
            {onPlaceOutput && lastRun.status === "succeeded" && lastRun.outputVersionId && <button type="button" className="secondary-button tiny" disabled={placing} onClick={() => {
              const output = { outputVersionId: lastRun.outputVersionId!, assetId: lastRun.outputAssetId };
              setPlacing(true);
              void Promise.resolve(onPlaceOutput(output)).catch((reason: unknown) => setMessage(reason instanceof Error ? reason.message : "配置できませんでした。")).finally(() => setPlacing(false));
            }}>{placing ? "Placing…" : placeOutputLabel}</button>}
          </p>}
          {externalProfileSelected && <p className="form-hint">AI profileは実行前previewを行いません。完了したOutputとSourceをここで比較できます。</p>}
          {selectedProfileUnavailable && <p className="form-error">選択したprofileはこのruntimeでUnavailableです（model未配置など）。代替処理へは自動で切り替えません。</p>}
          {operation === "restore_parent" && metadataState === "ready" && !metadata?.parentAvailable && <p className="form-hint">このOutputには復元できる親Outputがありません。</p>}
          {localMaskedOperations.has(operation) && operation !== "restore_parent" && <p className="form-hint">Maskを描かなければ画像全体、描けばMask範囲だけを処理します。</p>}
          <footer className="image-tools-actions">
            <span role="status">{message}</span>
            <button type="button" className="secondary-button" onClick={onClose}>Close</button>
            {operation === "ai_edit"
              ? <button type="button" className="primary-button" onClick={() => void submitAiEdit()} disabled={busy || !selectedAiModel || !aiInstruction.trim() || Boolean(aiGateReason) || Boolean(aiSizeIssue) || (aiMeteredRequired && !aiAcceptMetered)}>{busy ? "Queueing…" : "Run AI Edit"}</button>
              : <>
                {canPreview && <button type="button" className="secondary-button" onClick={() => void runPreview()} disabled={!canSubmit || previewBusy}>{previewBusy ? "Previewing…" : "Preview"}</button>}
                <button type="button" className="primary-button" onClick={() => void submitLocal()} disabled={!canSubmit}>{busy ? "Queueing…" : "Create derived output"}</button>
              </>}
          </footer>
        </div>

        <aside className="image-tools-metadata" aria-label="Image metadata inspector">
          <div><p className="eyebrow">METADATA</p><h3>Inspector</h3></div>
          {metadataState === "loading" && <p>Reading metadata…</p>}
          {metadataState === "error" && <p className="form-error">Metadataを読み取れませんでした。</p>}
          {metadataState === "ready" && <>
            <dl>{metadataRows(metadata).map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>
            <div className="image-tools-metadata-actions">
              {typeof metadata?.metadata.prompt === "string" && <>
                <CopyFeedbackButton key={item.id} text={String(metadata.metadata.prompt)} label="Copy Prompt" />
                {onUsePrompt && <button type="button" className="secondary-button tiny" onClick={() => onUsePrompt(String(metadata.metadata.prompt))}>Use Prompt</button>}
                {onLoadSettings && <button type="button" className="secondary-button tiny" title="Prompt, negative, seed and supported settings; an available model may be restored, but raw ComfyUI graphs are never restored" onClick={() => onLoadSettings({ ...metadata.metadata })}>Load Settings</button>}
              </>}
              {onUseAsReference && <button type="button" className="secondary-button tiny" onClick={() => onUseAsReference(item, typeof metadata?.metadata.prompt === "string" ? String(metadata.metadata.prompt) : undefined)}>Use as Reference</button>}
              {onCreateVariation && <button type="button" className="secondary-button tiny" onClick={() => onCreateVariation(item, typeof metadata?.metadata.prompt === "string" ? String(metadata.metadata.prompt) : undefined)}>Create Variation</button>}
              <span>{metadata?.parentAvailable ? "Parent output available" : "No parent output"}</span>
            </div>
          </>}
        </aside>
      </div>}
    </section>
  </div>;
}

function ProtectedPreview({ contentUrl, loadAssetMedia }: { contentUrl: string; loadAssetMedia: ProtectedMediaLoader }) {
  const [url, setUrl] = useState<string>();
  useEffect(() => {
    let active = true;
    let objectUrl: string | undefined;
    void loadAssetMedia(contentUrl).then((blob) => {
      if (!active) return;
      objectUrl = URL.createObjectURL(blob);
      setUrl(objectUrl);
    }).catch(() => undefined);
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [contentUrl, loadAssetMedia]);
  return url ? <img src={url} alt="Image tool source" /> : <span>Loading preview…</span>;
}
