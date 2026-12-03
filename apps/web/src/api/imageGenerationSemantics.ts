import { mapImageRegionPlan, snakeImageRegionPlan } from "./imageRegionSemantics";
import type {
  ImageCharacterPosition,
  ImageCharacterRegion,
  ImageCharacterPrompt,
  ImageGenerationSemantics,
  ImageInpaintSpec,
  ImageStructuredCapabilities,
  ImageToImageSpec,
  ImageVibeReference,
  PreciseReferenceInput,
} from "./imageGenerationTypes";

type JsonRecord = Record<string, unknown>;

const record = (value: unknown): JsonRecord =>
  value && typeof value === "object" && !Array.isArray(value)
    ? (value as JsonRecord)
    : {};
const array = (value: unknown): unknown[] =>
  Array.isArray(value) ? value : [];
const stringValue = (value: unknown, fallback = ""): string =>
  typeof value === "string" ? value : fallback;
const numberValue = (value: unknown, fallback = 0): number =>
  typeof value === "number" && Number.isFinite(value) ? value : fallback;
const boolValue = (value: unknown, fallback = false): boolean =>
  typeof value === "boolean" ? value : fallback;

function mapPosition(value: unknown): ImageCharacterPosition | undefined {
  const source = record(value);
  if (typeof source.x !== "number" || typeof source.y !== "number") return undefined;
  return { x: source.x, y: source.y };
}

function mapRegion(value: unknown): ImageCharacterRegion | undefined {
  const source = record(value);
  const x = source.x;
  const y = source.y;
  const width = source.width;
  const height = source.height;
  if (typeof x !== "number" || typeof y !== "number" || typeof width !== "number" || typeof height !== "number"
    || !Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(width) || !Number.isFinite(height)) return undefined;
  return { x, y, width, height };
}

function mapCharacter(value: unknown): ImageCharacterPrompt | undefined {
  const source = record(value);
  const prompt = stringValue(source.prompt ?? source.char_caption ?? source.charCaption);
  if (!prompt) return undefined;
  const negative = stringValue(
    source.negative_prompt ?? source.negativePrompt ?? source.undesired_content,
  );
  const hasNegative = Object.prototype.hasOwnProperty.call(source, "negative_prompt")
    || Object.prototype.hasOwnProperty.call(source, "negativePrompt")
    || Object.prototype.hasOwnProperty.call(source, "undesired_content");
  const position = mapPosition(source.position ?? source.center);
  const actionTags = array(source.action_tags ?? source.actionTags)
    .filter((item): item is string => typeof item === "string");
  const label = stringValue(source.label).trim();
  const region = mapRegion(source.region ?? source.normalized_region);
  return {
    prompt,
    ...(label ? { label } : {}),
    ...(hasNegative ? { negativePrompt: negative } : {}),
    ...(actionTags.length ? { actionTags } : {}),
    ...(position ? { position } : {}),
    ...(region ? { region } : {}),
  };
}

function mapImageToImage(value: unknown): ImageToImageSpec | undefined {
  if (!value || typeof value !== "object") return undefined;
  const source = record(value);
  const assetId = stringValue(source.asset_id ?? source.assetId);
  if (!assetId) return undefined;
  return {
    assetId,
    strength: numberValue(source.strength, 0.7),
    noise: numberValue(source.noise, 0),
  };
}

function mapInpaint(value: unknown): ImageInpaintSpec | undefined {
  if (!value || typeof value !== "object") return undefined;
  const source = record(value);
  const assetId = stringValue(source.asset_id ?? source.assetId);
  const maskAssetId = stringValue(source.mask_asset_id ?? source.maskAssetId);
  if (!assetId || !maskAssetId) return undefined;
  return {
    assetId,
    maskAssetId,
    ...(typeof source.strength === "number" && Number.isFinite(source.strength) ? { strength: source.strength } : {}),
    addOriginalImage: boolValue(
      source.add_original_image ?? source.addOriginalImage,
      true,
    ),
  };
}

function mapVibe(value: unknown): ImageVibeReference | undefined {
  const source = record(value);
  const assetId = stringValue(source.asset_id ?? source.assetId);
  if (!assetId) return undefined;
  return {
    assetId,
    informationExtracted: numberValue(
      source.information_extracted ?? source.informationExtracted,
      1,
    ),
    strength: numberValue(source.strength, 0.6),
  };
}

/** Map the snake_case wire envelope (and tolerate already camelized values). */
export function mapImageSemantics(value: unknown): ImageGenerationSemantics {
  const source = record(value);
  const characters = array(source.characters)
    .map(mapCharacter)
    .filter((item): item is ImageCharacterPrompt => Boolean(item));
  const vibes = array(source.vibes)
    .map(mapVibe)
    .filter((item): item is ImageVibeReference => Boolean(item));
  const preciseRaw = source.precise_references ?? source.preciseReferences;
  const preciseReferences = array(preciseRaw).map((item): PreciseReferenceInput | undefined => {
    const row = record(item);
    const assetId = stringValue(row.asset_id ?? row.assetId);
    if (!assetId) return undefined;
    const mode = row.mode === "character" || row.mode === "style" || row.mode === "costume" ? row.mode : "character_and_style";
    const outfit = row.prefer_same_outfit ?? row.preferSameOutfit;
    return { assetId, mode, strength: numberValue(row.strength, 1), fidelity: numberValue(row.fidelity, 1), ...(typeof outfit === "boolean" ? { preferSameOutfit: outfit } : {}) };
  }).filter((item): item is PreciseReferenceInput => Boolean(item));
  const imageToImage = mapImageToImage(
    source.image_to_image ?? source.imageToImage,
  );
  const inpaint = mapInpaint(source.inpaint ?? source.inPaint);
  const regionPlan = mapImageRegionPlan(source.region_plan ?? source.regionPlan);
  return {
    characters,
    preserveCharacterOrder: boolValue(
      source.preserve_character_order ?? source.preserveCharacterOrder,
      true,
    ),
    ...(imageToImage ? { imageToImage } : {}),
    ...(inpaint ? { inpaint } : {}),
    ...(regionPlan ? { regionPlan } : {}),
    vibes,
    ...(preciseRaw !== undefined ? { preciseReferences } : {}),
  };
}

/** Return a user-visible capability error without changing the raw tags. */
export function imageSemanticsCapabilityIssue(
  value: ImageGenerationSemantics,
  capabilities?: Pick<ImageStructuredCapabilities, "characterActionTags">,
): string | undefined {
  if (!capabilities || !value.characters.some((character) => (character.actionTags?.length ?? 0) > 0)) {
    return undefined;
  }
  if (capabilities.characterActionTags !== true) {
    return "The selected image model does not support NovelAI action tags.";
  }
  return undefined;
}

export function assertImageSemanticsCapabilities(
  value: ImageGenerationSemantics,
  capabilities?: Pick<ImageStructuredCapabilities, "characterActionTags">,
): void {
  const issue = imageSemanticsCapabilityIssue(value, capabilities);
  if (issue) throw new Error(issue);
}

/** Normalize a restored semantic envelope and enforce an explicit capability gate. */
export function normalizeImageSemantics(
  value: unknown,
  capabilities?: Pick<ImageStructuredCapabilities, "characterActionTags">,
): ImageGenerationSemantics {
  const semantics = mapImageSemantics(value);
  assertImageSemanticsCapabilities(semantics, capabilities);
  return semantics;
}

/** History/metadata restore uses the same canonical normalization contract. */
export const restoreImageSemantics = normalizeImageSemantics;

/** Serialize the browser-facing camelCase envelope to the public wire shape. */
export function snakeImageSemantics(
  value: ImageGenerationSemantics | undefined,
  capabilities?: Pick<ImageStructuredCapabilities, "characterActionTags">,
): JsonRecord | undefined {
  if (!value) return undefined;
  assertImageSemanticsCapabilities(value, capabilities);
  const body: JsonRecord = {
    characters: value.characters.map((character) => ({
      ...(character.label?.trim() ? { label: character.label.trim() } : {}),
      prompt: character.prompt,
      negative_prompt: character.negativePrompt ?? "",
      ...(character.actionTags?.length ? { action_tags: [...character.actionTags] } : {}),
      ...(character.position
        ? {
            position: {
              x: character.position.x,
              y: character.position.y,
            },
          }
        : {}),
      ...(character.region
        ? {
            region: {
              x: character.region.x,
              y: character.region.y,
              width: character.region.width,
              height: character.region.height,
            },
          }
        : {}),
    })),
    preserve_character_order: value.preserveCharacterOrder,
    image_to_image: value.imageToImage
      ? {
          asset_id: value.imageToImage.assetId,
          strength: value.imageToImage.strength,
          noise: value.imageToImage.noise,
        }
      : null,
    inpaint: value.inpaint
      ? {
          asset_id: value.inpaint.assetId,
          mask_asset_id: value.inpaint.maskAssetId,
          add_original_image: value.inpaint.addOriginalImage,
          ...(value.inpaint.strength === undefined ? {} : { strength: value.inpaint.strength }),
        }
      : null,
    vibes: value.vibes.map((vibe) => ({
      asset_id: vibe.assetId,
      information_extracted: vibe.informationExtracted,
      strength: vibe.strength,
    })),
  };
  if (value.preciseReferences?.length) body.precise_references = value.preciseReferences.map((item) => ({ asset_id: item.assetId, mode: item.mode, strength: item.strength, fidelity: item.fidelity, ...(item.preferSameOutfit === undefined ? {} : { prefer_same_outfit: item.preferSameOutfit }) }));
  if (value.regionPlan) body.region_plan = snakeImageRegionPlan(value.regionPlan);
  return body;
}

export type { JsonRecord as ImageGenerationSemanticsJsonRecord };
