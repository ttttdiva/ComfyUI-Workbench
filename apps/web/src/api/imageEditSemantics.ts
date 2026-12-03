import type {
  ImageGenerationCatalog,
  ImageGenerationInput,
  ImageGenerationSemantics,
  ImageModelSelection,
  ImageRegionPlan,
} from "./imageGenerationTypes";

/**
 * Shared browser-side projection of the server-owned image edit contract.
 *
 * Canvas image branches build the same envelope on the server
 * (`CanvasStore._branch_image_semantics`): AI Edit is a generic reference
 * edit (source attached with the `reference` role, no invented
 * imageToImage strength), and Inpaint is a structured inpaint spec with the
 * source and mask as raw inputs. Library/Canvas Image Tools reuse these
 * helpers so both entry points submit identical semantics and gates.
 */
export type ImageEditOperation = "ai_edit" | "inpaint" | "variation" | "region_edit";

/** Local checkpoint inpaint must preserve the canonical source dimensions.
 * Keep this semantic check tied to the server executor kind; labels are only
 * presentation and must never decide whether a resize is allowed. */
export function isLocalImageSelection(selection: ImageModelSelection | undefined): boolean {
  const executor = selection?.executorKind?.trim().toLowerCase() ?? "";
  return executor === "comfy" || executor === "comfyui" || executor.includes("local") || executor.includes("checkpoint");
}

export function imageSelectionReason(selection: ImageModelSelection | undefined): string | undefined {
  if (!selection) return "Choose an available image model before generating.";
  if (!selection.available) return selection.issues.map((issue) => issue.message).filter(Boolean).join(" ") || "This image model is unavailable.";
  if (selection.issues.length > 0) return selection.issues.map((issue) => issue.message).filter(Boolean).join(" ") || "This image model needs attention.";
  return undefined;
}

export function imageEditOperationReason(
  operation: ImageEditOperation,
  selection: ImageModelSelection | undefined,
  surface = "Canvas",
): string | undefined {
  const unavailable = imageSelectionReason(selection);
  if (unavailable) return unavailable;
  if (operation === "region_edit") return selection?.structuredCapabilities?.regionEdit ? undefined : "The selected image model does not support region editing.";
  if (operation === "inpaint") {
    const mode = selection?.structuredCapabilities?.inpaintMode;
    if (mode !== "native" && mode !== "fallback") return surface === "Canvas" ? "The selected image model does not support Canvas inpainting." : `The selected image model does not support mask inpainting in ${surface}.`;
    return undefined;
  }
  // AI Edit and Variation use the generic reference lane. The structured
  // imageToImage flag describes diffusion semantics and is deliberately not a
  // gate for these operations.
  if (!(selection?.maxReferenceAssets && selection.maxReferenceAssets > 0)) return surface === "Canvas" ? "The selected image model does not accept a Canvas reference image." : `The selected image model does not accept a reference image in ${surface}.`;
  return undefined;
}

export function imageEditNeedsMeteredConfirmation(
  catalog: ImageGenerationCatalog,
  selection: ImageModelSelection | undefined,
  operation: ImageEditOperation,
): boolean {
  // Local selections own their billing policy. Some older local adapters use
  // `executorKind: remote_image` for an internal diffusion runtime; applying
  // the legacy cloud fallback to those rows would make an explicit local
  // `false` policy look paid. Keep local lanes behind their declared flags.
  if (selection?.transport === "local") {
    return operation !== "inpaint"
      && (selection.genericReferenceRequiresMeteredConfirmation === true || selection.requiresMeteredConfirmation === true);
  }
  // Native cloud selections in older catalogs omitted the newer flag while
  // still requiring a metered acknowledgement for reference edits. Keep the
  // compatibility fallback narrow to the server-declared remote executor and
  // a positive generic-reference capacity; local/Comfy selections remain
  // governed only by their explicit catalog policy.
  return (operation !== "inpaint" && selection?.genericReferenceRequiresMeteredConfirmation === true)
    || selection?.requiresMeteredConfirmation === true
    || catalog.requiresMeteredConfirmation === true
    || (selection?.executorKind === "remote_image" && selection.transport !== "browser" && (selection.maxReferenceAssets ?? 0) > 0);
}

/** Server-declared defaults for the selected control schema only. */
export function imageEditDefaultSettings(
  catalog: ImageGenerationCatalog,
  selection: ImageModelSelection | undefined,
): Record<string, string | number | boolean> {
  const controls = selection?.controls?.length ? selection.controls : catalog.controls;
  const declaredControlIds = new Set(controls.map((control) => control.id));
  // Catalog defaults also carry selection metadata (for example the active
  // selection id) and server-owned execution identity (the opaque checkpoint
  // model id). Those values are not editable controls and must not cross the
  // semantic generation_settings boundary. Keep only values declared by the
  // selected control schema; an empty schema retains legacy scalar defaults
  // except for the known metadata fields.
  const hasDeclaredControls = declaredControlIds.size > 0;
  const isControlDefault = (key: string) => hasDeclaredControls
    ? declaredControlIds.has(key)
    : key !== "image_model_selection_id" && key !== "checkpoint";
  const settings = [...Object.entries(catalog.defaults), ...Object.entries(selection?.defaults ?? {})]
    .reduce<Record<string, string | number | boolean>>((result, [key, value]) => {
      if (!isControlDefault(key)) return result;
      if (typeof value === "string" || typeof value === "boolean" || typeof value === "number" && Number.isFinite(value)) result[key] = value;
      return result;
    }, {});
  controls.forEach((control) => {
    if (settings[control.id] === undefined && control.defaultValue !== undefined) settings[control.id] = control.defaultValue;
  });
  // Billing acknowledgement is a first-class submit field, never a mutable
  // server control duplicated inside generation_settings.
  delete settings.accept_metered_generation;
  return settings;
}

/** Local inpaint keeps the canonical source size and needs 8 px alignment. */
export function localInpaintSizeIssue(width: number | undefined, height: number | undefined): string | undefined {
  if (width === undefined || height === undefined) return undefined;
  return width % 8 !== 0 || height % 8 !== 0
    ? "Local inpaint requires the canonical source dimensions to be aligned to 8 px. This source cannot be resized for inpaint."
    : undefined;
}

/** Mirror of the server `_branch_image_semantics` envelope. */
export function imageEditSemantics(
  operation: ImageEditOperation,
  sourceAssetId: string,
  maskAssetId?: string,
  regionPlan?: ImageRegionPlan,
): ImageGenerationSemantics {
  if (operation === "region_edit" && !regionPlan) throw new Error("A region edit plan is required.");
  if (operation === "inpaint" && !maskAssetId) throw new Error("An inpaint mask is required.");
  return {
    characters: [],
    preserveCharacterOrder: true,
    ...(operation === "inpaint" && maskAssetId
      ? { inpaint: { assetId: sourceAssetId, maskAssetId, addOriginalImage: true } }
      : {}),
    vibes: [],
    ...(operation === "region_edit" && regionPlan ? { regionPlan: { ...regionPlan, regions: regionPlan.regions.map((region) => region.operation === "create" ? region : { ...region, sourceAssetId: region.sourceAssetId ?? sourceAssetId }) } } : {}),
  };
}

export interface ImageEditRequestInput {
  operation: ImageEditOperation;
  instruction: string;
  selection: ImageModelSelection;
  sourceAssetId: string;
  maskAssetId?: string;
  regionPlan?: ImageRegionPlan;
  sourceWidth?: number;
  sourceHeight?: number;
  generationSettings: Record<string, string | number | boolean>;
  acceptMeteredGeneration: boolean;
  idempotencyKey: string;
}

/** Build the direct generation request equivalent to a Canvas image branch. */
export function buildImageEditRequest(input: ImageEditRequestInput): ImageGenerationInput {
  const { operation, sourceAssetId, maskAssetId } = input;
  const settings = { ...input.generationSettings };
  const localInpaint = operation === "inpaint" && isLocalImageSelection(input.selection);
  if (localInpaint && input.sourceWidth && input.sourceHeight) {
    settings.width = input.sourceWidth;
    settings.height = input.sourceHeight;
  }
  const request: ImageGenerationInput = {
    prompt: input.instruction.trim(),
    inputAssetIds: operation === "inpaint" && maskAssetId ? [sourceAssetId, maskAssetId] : [sourceAssetId],
    imageModelSelectionId: input.selection.imageModelSelectionId,
    generationSettings: settings,
    imageSemantics: imageEditSemantics(operation, sourceAssetId, maskAssetId, input.regionPlan),
    acceptMeteredGeneration: input.acceptMeteredGeneration,
    idempotencyKey: input.idempotencyKey,
  };
  // Cloud OpenAI/Gemini edit paths consume a generic reference asset.
  if (operation !== "inpaint") request.attachmentRoles = { [sourceAssetId]: "reference" };
  if (typeof settings.negative_prompt === "string") request.negativePrompt = settings.negative_prompt;
  if (typeof settings.seed === "number" && Number.isFinite(settings.seed)) request.seed = settings.seed;
  return request;
}

