import type { ImageEditRegion, ImageGenerationSemantics, ImageNormalizedBox, ImageRegionOperation, ImageRegionPlan, ImageStructuredCapabilities } from "./imageGenerationTypes";

export const IMAGE_REGION_OPERATIONS: readonly ImageRegionOperation[] = ["create", "keep", "move", "replace", "remove"];
/** Studio editing limit, not a provider-advertised limit. */
export const IMAGE_REGION_LIMIT = 64;
const object = (value: unknown): Record<string, unknown> => value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};

function mapBox(value: unknown): ImageNormalizedBox | undefined {
  if (value === undefined || value === null) return undefined;
  const box = object(value);
  if (![box.x, box.y, box.width, box.height].every((n) => typeof n === "number" && Number.isFinite(n))) throw new Error("Invalid region coordinates.");
  return { x: box.x as number, y: box.y as number, width: box.width as number, height: box.height as number };
}

/** Do not discard invalid rows silently: an incomplete plan must never become a different paid request. */
export function mapImageRegionPlan(value: unknown): ImageRegionPlan | undefined {
  if (value === undefined || value === null) return undefined;
  const plan = object(value);
  if ((plan.schema_version ?? plan.schemaVersion) !== 1 || !["layout", "edit"].includes(String(plan.kind)) || !Array.isArray(plan.regions)) throw new Error("Unsupported image region plan.");
  const targetAspectRatio = plan.target_aspect_ratio ?? plan.targetAspectRatio;
  if (typeof targetAspectRatio !== "string") throw new Error("Missing region frame aspect ratio.");
  return {
    schemaVersion: 1,
    kind: plan.kind as ImageRegionPlan["kind"],
    targetAspectRatio,
    regions: plan.regions.map((value): ImageEditRegion => {
      const row = object(value);
      const regionId = row.region_id ?? row.regionId;
      const sourceAssetId = row.source_asset_id ?? row.sourceAssetId;
      if (typeof regionId !== "string" || typeof row.description !== "string" || !IMAGE_REGION_OPERATIONS.includes(row.operation as ImageRegionOperation)) throw new Error("Invalid image region row.");
      if (sourceAssetId != null && typeof sourceAssetId !== "string") throw new Error("Invalid region source.");
      const sourceBox = mapBox(row.source_box ?? row.sourceBox);
      const targetBox = mapBox(row.target_box ?? row.targetBox);
      return { regionId, operation: row.operation as ImageRegionOperation, description: row.description, ...(sourceAssetId ? { sourceAssetId: sourceAssetId as string } : {}), ...(sourceBox ? { sourceBox } : {}), ...(targetBox ? { targetBox } : {}) };
    }),
  };
}

export function snakeImageRegionPlan(plan: ImageRegionPlan): Record<string, unknown> {
  return {
    schema_version: plan.schemaVersion,
    kind: plan.kind,
    target_aspect_ratio: plan.targetAspectRatio,
    regions: plan.regions.map((row) => ({ region_id: row.regionId, operation: row.operation, description: row.description,
      ...(row.sourceAssetId ? { source_asset_id: row.sourceAssetId } : {}),
      ...(row.sourceBox ? { source_box: { ...row.sourceBox } } : {}),
      ...(row.targetBox ? { target_box: { ...row.targetBox } } : {}),
    })),
  };
}

// Match the server's decimal half-up geometry checks, including exact frame
// bounds. Binary addition can otherwise turn a valid decimal edge into > 1.
function decimalCoordinateSum(...values: number[]): { numerator: bigint; denominator: bigint } {
  const parts = values.map((value) => {
    const [mantissa, exponent = "0"] = String(value).toLowerCase().split("e");
    const [whole, fraction = ""] = mantissa.split(".");
    const scale = fraction.length - Number(exponent);
    const digits = BigInt(whole + fraction);
    return { digits: scale < 0 ? digits * 10n ** BigInt(-scale) : digits, scale: Math.max(0, scale) };
  });
  const scale = Math.max(...parts.map((part) => part.scale));
  return { numerator: parts.reduce((sum, part) => sum + part.digits * 10n ** BigInt(scale - part.scale), 0n), denominator: 10n ** BigInt(scale) };
}
function quantizedCoordinate(...values: number[]): bigint {
  const { numerator, denominator } = decimalCoordinateSum(...values);
  return (numerator * 2000n + denominator) / (denominator * 2n);
}

export function regionBoxIssue(box: ImageNormalizedBox | undefined): string | undefined {
  if (!box) return "Draw the required box.";
  if (![box.x, box.y, box.width, box.height].every((n) => typeof n === "number" && Number.isFinite(n)) || box.x < 0 || box.y < 0 || box.width <= 0 || box.height <= 0) return "Keep a positive-size box inside the image frame.";
  if ([decimalCoordinateSum(box.x, box.width), decimalCoordinateSum(box.y, box.height)].some(({ numerator, denominator }) => numerator > denominator)) return "Keep a positive-size box inside the image frame.";
  if (quantizedCoordinate(box.x, box.width) <= quantizedCoordinate(box.x) || quantizedCoordinate(box.y, box.height) <= quantizedCoordinate(box.y)) return "This region is too small. Enlarge it before generating.";
  return undefined;
}

export function imageRegionPlanIssue(plan: ImageRegionPlan | undefined, options: { capabilities?: ImageStructuredCapabilities; aspectRatio?: string; allowUnboundSource?: boolean; semantics?: ImageGenerationSemantics } = {}): string | undefined {
  if (!plan) return undefined;
  if (options.capabilities && !(plan.kind === "layout" ? options.capabilities.regionLayout : options.capabilities.regionEdit)) return `The selected model does not support region ${plan.kind}. Choose a supported model or remove the region plan.`;
  if (plan.schemaVersion !== 1 || !/^[1-9]\d{0,2}:[1-9]\d{0,2}$/.test(plan.targetAspectRatio)) return "Choose an explicit region frame aspect ratio.";
  if (options.aspectRatio && plan.targetAspectRatio !== options.aspectRatio) return "The region frame and output aspect ratio differ. Apply the current output frame or restore its previous aspect ratio.";
  const semantics = options.semantics;
  if (semantics && (semantics.imageToImage || semantics.inpaint || semantics.characters.length || semantics.vibes.length)) return "Region plans cannot be combined with mask inpaint, image-to-image, characters or vibes. Clear the other structured inputs first.";
  if (!plan.regions.length) return "Add at least one region before generating.";
  if (plan.regions.length > IMAGE_REGION_LIMIT) return `Studio supports up to ${IMAGE_REGION_LIMIT} regions per plan.`;
  const ids = new Set<string>();
  for (const row of plan.regions) {
    if (!/^[A-Za-z][A-Za-z0-9_-]{0,63}$/.test(row.regionId) || ids.has(row.regionId)) return "Regions need unique stable IDs.";
    ids.add(row.regionId);
    if (row.description.length > 32000 || row.description.includes("\0")) return "Region descriptions must be at most 32,000 characters and contain no NUL characters.";
    if (!row.description.trim()) return `Describe region ${row.regionId} before generating.`;
    if (!IMAGE_REGION_OPERATIONS.includes(row.operation) || plan.kind === "layout" && row.operation !== "create") return "Layout plans only support Create regions.";
    if (options.capabilities && !options.capabilities.regionOperations?.includes(row.operation)) return `The selected model does not support ${row.operation} regions.`;
    if (row.operation === "create") {
      if (row.sourceAssetId || row.sourceBox) return "Create regions cannot bind a source.";
    } else {
      if (!row.sourceAssetId && !options.allowUnboundSource) return "Choose the source image for each edit region.";
      const issue = regionBoxIssue(row.sourceBox); if (issue) return issue;
    }
    if (row.operation === "remove") {
      if (row.targetBox) return "Remove regions cannot have a target box.";
    } else {
      const issue = regionBoxIssue(row.targetBox); if (issue) return issue;
    }
    if (row.operation === "keep" && row.sourceBox && row.targetBox && ["x", "y", "width", "height"].some((key) => row.sourceBox![key as keyof ImageNormalizedBox] !== row.targetBox![key as keyof ImageNormalizedBox])) return "Keep anchors must use the same source and target box.";
  }
  return undefined;
}

export function emptyImageRegionPlan(kind: ImageRegionPlan["kind"], targetAspectRatio: string): ImageRegionPlan {
  return { schemaVersion: 1, kind, targetAspectRatio, regions: [] };
}
