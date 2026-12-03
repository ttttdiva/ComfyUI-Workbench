import { IMAGE_REFERENCE_SETTING_IDS, RETIRED_ANIMA_INPAINT_REFERENCE_ID } from "./api/imageReferenceSettings";
import { mapImageGenerationHistorySemantics } from "./api/imageGenerationClient";
import { imageRegionPlanIssue } from "./api/imageRegionSemantics";
import { normalizeImageSaveSettings, type ImageCharacterPrompt, type ImageControlSpec, type ImageGenerationSemantics, type ImageLoraOption, type ImageRecommendationPresetRef, type ImageSaveSettings, type ImageSizePresetOption, type ImageStructuredCapabilities } from "./api/imageGenerationTypes";

export const TRUSTED_IMAGE_HISTORY = Symbol("trusted image history");

/** Allowlisted metadata projection (from the Image Tools inspector). */
export type ImageMetadataProjection = Record<string, unknown>;

export interface MetadataRestorePlan {
  prompt?: string;
  negativePrompt?: string;
  /** Explicit source/expanded prompt receipts, when provided by History. */
  originalPrompt?: string;
  expandedPrompt?: string;
  promptUpsamplingEnabled?: boolean;
  /** Distinguishes a recorded OFF value from a legacy row with no flag. */
  promptUpsamplingState?: "enabled" | "disabled" | "unknown";
  /** Patch for generation settings; only ids of controls the model exposes. */
  settings: Record<string, string | number | boolean>;
  sizePresetId?: string;
  /** Server-issued opaque model selection; the host may validate/apply it. */
  modelSelectionId?: string;
  imageSave?: ImageSaveSettings;
  /** Complete structured image inputs. Presence, including an empty envelope,
   * is meaningful and lets Create clear stale character/region state. */
  imageSemantics?: ImageGenerationSemantics;
  characters?: ImageCharacterPrompt[];
  loras?: Array<{ adapterId: string; strength: number; enabled?: boolean }>;
  recommendationSwitches?: { model: { settingsEnabled?: boolean; promptEnabled?: boolean }; loras: Record<string, { settingsEnabled?: boolean; promptEnabled?: boolean }> };
  recommendationPresetRefs?: ImageRecommendationPresetRef[];
  recommendationPresetRefResources?: Record<string, string[]>;
  /** Human-readable names of the values that were restored. */
  restored: string[];
  /** Values present in the image but not restored, with the reason. */
  skipped: string[];
}

// A1111 / Comfy / NovelAI sampler spellings of the same algorithm.
const SAMPLER_ALIASES: Array<string[]> = [
  ["euler a", "euler_ancestral", "k_euler_ancestral"],
  ["euler", "k_euler"],
  ["dpm++ 2m", "dpmpp_2m", "k_dpmpp_2m"],
  ["dpm++ 2s a", "dpmpp_2s_ancestral", "k_dpmpp_2s_ancestral"],
  ["dpm++ sde", "dpmpp_sde", "k_dpmpp_sde"],
  ["dpm++ 2m sde", "dpmpp_2m_sde", "k_dpmpp_2m_sde"],
  ["ddim", "ddim_v3", "ddim"],
];

const CONTROL_ALIASES: Record<"steps" | "cfg" | "sampler" | "scheduler" | "seed" | "width" | "height" | "denoise" | "resolution" | "grounding" | "safety_tolerance" | "version" | "quality" | "output_format" | "aspect_ratio", string[]> = {
  steps: ["steps"],
  cfg: ["scale", "cfg", "cfg_scale", "guidance"],
  sampler: ["sampler", "sampler_name"],
  scheduler: ["scheduler"],
  seed: ["seed"],
  width: ["width"],
  height: ["height"],
  denoise: ["denoise"],
  resolution: ["resolution"],
  grounding: ["grounding"],
  safety_tolerance: ["safety_tolerance", "safetyTolerance"],
  version: ["version"],
  quality: ["quality"],
  output_format: ["output_format", "outputFormat"],
  aspect_ratio: ["aspect_ratio", "aspectRatio"],
};

const QUALITY_CONTROL_IDS = new Set([
  "hires_enabled", "hires_scale_by", "hires_upscale_method", "hires_steps", "hires_cfg", "hires_sampler_name", "hires_scheduler", "hires_denoise",
  "regional_local_refine_enabled", "regional_local_refine_denoise",
  "face_detailer_enabled", "hand_detailer_enabled", "controlnet_enabled", "controlnet_model_id", "controlnet_preprocessor", "controlnet_strength", "controlnet_start_percent", "controlnet_end_percent", "auto_mosaic_enabled",
  "style_strength",
]);

function text(value: unknown): string | undefined {
  return typeof value === "string" && value.trim() ? value : undefined;
}

function number(value: unknown): number | undefined {
  const parsed = typeof value === "number" ? value : typeof value === "string" && value.trim() ? Number(value) : Number.NaN;
  return Number.isFinite(parsed) ? parsed : undefined;
}

function findControl(controls: readonly ImageControlSpec[], kind: keyof typeof CONTROL_ALIASES): ImageControlSpec | undefined {
  return controls.find((control) => control.enabled !== false && CONTROL_ALIASES[kind].includes(control.id));
}

function samplerOption(control: ImageControlSpec, raw: string): string | undefined {
  const wanted = raw.trim().toLocaleLowerCase();
  const options = (control.options ?? []).map((option) => ({ value: String(option.value), label: String(option.label ?? "") }));
  const direct = options.find((option) => option.value.toLocaleLowerCase() === wanted || option.label.trim().toLocaleLowerCase() === wanted);
  if (direct) return direct.value;
  const family = SAMPLER_ALIASES.find((group) => group.includes(wanted));
  return family ? options.find((option) => family.includes(option.value.toLocaleLowerCase()))?.value : undefined;
}

function withinBounds(control: ImageControlSpec, value: number): boolean {
  return (control.min === undefined || value >= control.min) && (control.max === undefined || value <= control.max);
}

function structuredSemanticsCapabilityIssue(
  value: ImageGenerationSemantics,
  capabilities?: ImageStructuredCapabilities,
): string | undefined {
  if (value.regionPlan) {
    if (!capabilities) return "Structured image semantics (region capability is unknown; existing structured inputs were preserved)";
    const issue = imageRegionPlanIssue(value.regionPlan, { capabilities });
    if (issue) return `Structured image semantics (${issue})`;
  }
  if (value.characters.length) {
    if (!capabilities?.multiCharacter) return "Structured image semantics (this model has no character prompts)";
    if (value.characters.length > capabilities.maxCharacterPrompts) return "Structured image semantics (character prompt count exceeds this model's limit)";
    const hasCharacterPosition = value.characters.some((character) => character.position);
    const hasCharacterRegion = value.characters.some((character) => character.region);
    if (hasCharacterPosition && !capabilities.characterPositioning && !(capabilities.characterRegionFallback && value.characters.every((character) => character.region))) return "Structured image semantics (character positioning is unsupported by this model)";
    if (hasCharacterRegion && !capabilities.characterPositioning && !capabilities.characterRegionFallback) return "Structured image semantics (character regions are unsupported by this model)";
    if (value.characters.some((character) => Boolean(character.negativePrompt)) && !capabilities.perCharacterNegativePrompt) return "Structured image semantics (per-character negative prompts are unsupported by this model)";
    if (value.characters.some((character) => (character.actionTags?.length ?? 0) > 0) && !capabilities.characterActionTags) return "Structured image semantics (NovelAI action tags are unsupported by this model)";
    if (value.inpaint && capabilities.characterRegionFallback && !capabilities.regionalCharacterInpaint && hasCharacterRegion) return "Structured image semantics (regional characters cannot be combined with inpaint for this model)";
  }
  if (value.imageToImage && !capabilities?.imageToImage) return "Structured image semantics (image-to-image is unsupported by this model)";
  if (value.inpaint && (!capabilities || capabilities.inpaintMode === "unsupported")) return "Structured image semantics (inpaint is unsupported by this model)";
  if (value.vibes.length) {
    if (!capabilities?.vibeTransfer) return "Structured image semantics (vibe transfer is unsupported by this model)";
    if (value.vibes.length > capabilities.maxVibes) return "Structured image semantics (vibe count exceeds this model's limit)";
  }
  return undefined;
}

/**
 * Plan what can be restored from image metadata into Create.  The plan never
 * restores model identity, raw Comfy graphs, paths or credentials, and it
 * reports every present value it could not map instead of pretending.
 */
export function planMetadataRestore(
  metadata: ImageMetadataProjection,
  options: { controls: readonly ImageControlSpec[]; capabilities?: ImageStructuredCapabilities; sizePresets?: readonly ImageSizePresetOption[]; loraOptions?: readonly ImageLoraOption[] },
): MetadataRestorePlan {
  const plan: MetadataRestorePlan = { settings: {}, restored: [], skipped: [] };
  const processing = metadata.processing && typeof metadata.processing === "object" && !Array.isArray(metadata.processing) ? metadata.processing as Record<string, unknown> : {};
  const nestedSettings = [metadata.settings, metadata.generation_settings, metadata.generationSettings]
    .find((value): value is Record<string, unknown> => Boolean(value && typeof value === "object" && !Array.isArray(value))) ?? {};
  const valueOf = (...keys: string[]) => keys.map((key) => metadata[key] ?? processing[key] ?? nestedSettings[key]).find((value) => value !== undefined);
  const originalPrompt = text(metadata.original_prompt ?? metadata.originalPrompt ?? metadata.source_prompt ?? metadata.sourcePrompt);
  const expandedPrompt = text(metadata.expanded_prompt ?? metadata.expandedPrompt ?? metadata.actual_prompt ?? metadata.actualPrompt);
  const prompt = originalPrompt ?? text(metadata.prompt);
  if (originalPrompt) {
    plan.originalPrompt = originalPrompt;
    plan.restored.push("Original prompt");
  }
  if (expandedPrompt) plan.expandedPrompt = expandedPrompt;
  if (prompt) { plan.prompt = prompt; plan.restored.push("Prompt"); }
  if (!prompt && text(metadata.actual_prompt)) plan.skipped.push("Actual prompt (raw draft is unavailable; existing Create draft was preserved)");
  // An explicitly empty negative prompt is meaningful: it clears the current
  // draft instead of silently retaining a mutable Project value.
  if (typeof metadata.negative_prompt === "string") { plan.negativePrompt = metadata.negative_prompt; plan.restored.push("Negative"); }
  if (metadata.negative_prompt === undefined && text(metadata.actual_negative_prompt)) plan.skipped.push("Actual negative prompt (raw draft is unavailable; existing Create draft was preserved)");
  const modelSelectionId = text(metadata.model_selection_id ?? metadata.modelSelectionId);
  if (modelSelectionId) plan.modelSelectionId = modelSelectionId;
  const rawImageSave = metadata.image_save ?? metadata.imageSave ?? processing.image_save ?? processing.imageSave;
  if (rawImageSave !== undefined) {
    const imageSave = normalizeImageSaveSettings(rawImageSave);
    if (imageSave) {
      plan.imageSave = imageSave;
      plan.restored.push("Image save");
    } else {
      plan.skipped.push("Image save (invalid value)");
    }
  }

  // FLUX3's normalized control names are intentionally restored only when the
  // current catalog declares them.  Legacy workflow widget names are accepted
  // as read-only aliases at this boundary; the request still uses the
  // canonical setting IDs.
  const flux3ControlAliases: Record<string, string[]> = {
    prompt_upsampling_enabled: ["prompt_upsampling_enabled", "enable_prompt_upsampler", "enable_prompt_upsampling", "promptUpsamplingEnabled"],
    prompt_upsampler_model: ["prompt_upsampler_model", "prompt_upsampler_model_id", "upsampler_model", "upsampler_model_id", "promptUpsamplerModel", "upsamplerModel"],
    face_refine_enabled: ["face_refine_enabled", "faceRefineEnabled"],
    hand_refine_enabled: ["hand_refine_enabled", "handRefineEnabled"],
  };
  const historyProjection = metadata.history_projection === true
    || metadata.historyProjection === true
    || metadata.source === "image_history"
    || metadata.source === "generation_history"
    || metadata.run_id !== undefined
    || metadata.runId !== undefined
    || metadata.workflow_version_id !== undefined
    || metadata.workflowVersionId !== undefined;
  for (const control of options.controls) {
    const aliases = flux3ControlAliases[control.id];
    if (!aliases || control.enabled === false) continue;
    const raw = aliases.map((key) => valueOf(key)).find((value) => value !== undefined);
    if (raw === undefined) {
      if (control.id === "prompt_upsampling_enabled" && historyProjection) {
        // A legacy History row has no attested ON/OFF value. Keep the source
        // prompt and disable the new default so a replay cannot expand it a
        // second time. The state remains visibly unknown to the caller.
        plan.settings[control.id] = false;
        plan.promptUpsamplingEnabled = false;
        plan.promptUpsamplingState = "unknown";
        plan.skipped.push("Prompt upsampling (History flag missing; disabled to avoid double expansion)");
      }
      continue;
    }
    if (control.id === "prompt_upsampling_enabled") {
      if (typeof raw === "boolean") {
        plan.settings[control.id] = raw;
        plan.promptUpsamplingEnabled = raw;
        plan.promptUpsamplingState = raw ? "enabled" : "disabled";
        plan.restored.push(control.label);
      } else plan.skipped.push(`${control.label} (invalid value)`);
      continue;
    }
    if (control.type === "boolean") {
      if (typeof raw === "boolean") { plan.settings[control.id] = raw; plan.restored.push(control.label); }
      else plan.skipped.push(`${control.label} (invalid value)`);
    } else if (control.type === "number" || control.type === "range") {
      const value = number(raw);
      if (value !== undefined && withinBounds(control, value)) { plan.settings[control.id] = value; plan.restored.push(control.label); }
      else plan.skipped.push(`${control.label} (outside this model's range)`);
    } else if (control.type === "select") {
      const option = control.options?.find((item) => item.enabled !== false && (item.value === raw || item.label === raw));
      if (option) { plan.settings[control.id] = option.value; plan.restored.push(control.label); }
      else plan.skipped.push(`${control.label} (not available for this model)`);
    } else if (typeof raw === "string" && raw.trim()) {
      plan.settings[control.id] = raw; plan.restored.push(control.label);
    } else plan.skipped.push(`${control.label} (invalid value)`);
  }

  const numeric: Array<["steps" | "cfg" | "seed", unknown, string]> = [["seed", valueOf("seed"), "Seed"], ["steps", valueOf("steps"), "Steps"], ["cfg", valueOf("cfg_scale", "cfg"), "CFG / Guidance"]];
  for (const [kind, raw, label] of numeric) {
    const value = number(raw);
    if (value === undefined) continue;
    if (kind === "seed" && value >= 0 && Number.isSafeInteger(value)) {
      // Seed is a generation setting even when the model has no explicit control.
      plan.settings[findControl(options.controls, "seed")?.id ?? "seed"] = value;
      plan.restored.push(label);
      continue;
    }
    const control = findControl(options.controls, kind);
    if (!control) plan.skipped.push(`${label} (not adjustable for this model)`);
    else if (!withinBounds(control, value)) plan.skipped.push(`${label} ${value} (outside this model's range)`);
    else { plan.settings[control.id] = kind === "steps" ? Math.round(value) : value; plan.restored.push(label); }
  }

  const sampler = text(valueOf("sampler", "sampler_name"));
  if (sampler) {
    const control = findControl(options.controls, "sampler");
    const option = control ? samplerOption(control, sampler) : undefined;
    if (control && option) { plan.settings[control.id] = option; plan.restored.push("Sampler"); }
    else plan.skipped.push(`Sampler “${sampler}” (not available for this model)`);
  }

  const scheduler = text(valueOf("scheduler"));
  if (scheduler) {
    const control = findControl(options.controls, "scheduler");
    const option = control ? samplerOption(control, scheduler) : undefined;
    if (control && option) { plan.settings[control.id] = option; plan.restored.push("Scheduler"); }
    else plan.skipped.push(`Scheduler “${scheduler}” (not available for this model)`);
  }

  const width = number(valueOf("width"));
  const height = number(valueOf("height"));
  if (width && height) {
    const preset = options.sizePresets?.find((item) => item.width === width && item.height === height);
    if (preset) { plan.sizePresetId = preset.id; plan.restored.push("Size"); }
    else {
      const widthControl = findControl(options.controls, "width");
      const heightControl = findControl(options.controls, "height");
      if (widthControl && heightControl && withinBounds(widthControl, width) && withinBounds(heightControl, height)) {
        plan.settings[widthControl.id] = Math.round(width);
        plan.settings[heightControl.id] = Math.round(height);
        plan.restored.push("Size");
      } else plan.skipped.push(`Size ${width}×${height} (no matching size preset; choose a size manually)`);
    }
  }

  // Restore additional provider controls only when the selected model's
  // catalog explicitly declares the matching control.  Unknown fields from a
  // manifest remain invisible and cannot become browser/provider authority.
  const directControls: Array<[keyof typeof CONTROL_ALIASES, string]> = [
    ["denoise", "Denoise"], ["resolution", "Resolution"], ["grounding", "Grounding"],
    ["safety_tolerance", "Safety tolerance"], ["version", "Version"], ["quality", "Quality"],
    ["output_format", "Output format"], ["aspect_ratio", "Aspect ratio"],
  ];
  for (const [kind, label] of directControls) {
    const control = findControl(options.controls, kind);
    if (!control) continue;
    const raw = CONTROL_ALIASES[kind].map(key => valueOf(key)).find(value => value !== undefined);
    if (raw === undefined) continue;
    if (control.type === "boolean") {
      if (typeof raw === "boolean") { plan.settings[control.id] = raw; plan.restored.push(label); }
      else plan.skipped.push(`${label} (invalid value)`);
    } else if (control.type === "number" || control.type === "range") {
      const value = number(raw);
      if (value !== undefined && withinBounds(control, value)) { plan.settings[control.id] = value; plan.restored.push(label); }
      else plan.skipped.push(`${label} (outside this model's range)`);
    } else if (control.type === "select") {
      const option = samplerOption(control, String(raw));
      if (option) { plan.settings[control.id] = option; plan.restored.push(label); }
      else plan.skipped.push(`${label} (not available for this model)`);
    } else if (typeof raw === "string" && raw.trim()) {
      plan.settings[control.id] = raw; plan.restored.push(label);
    }
  }

  // Quality controls use the same server-declared control contract as the
  // ordinary model fields. Restore only controls present in this catalog;
  // unknown graph settings never become browser authority.
  for (const control of options.controls) {
    if (!QUALITY_CONTROL_IDS.has(control.id) || control.enabled === false) continue;
    const raw = valueOf(control.id);
    if (raw === undefined) continue;
    if (control.type === "boolean") {
      if (typeof raw === "boolean") { plan.settings[control.id] = raw; plan.restored.push(control.label); }
      else plan.skipped.push(`${control.label} (invalid value)`);
    } else if (control.type === "number" || control.type === "range") {
      const value = number(raw);
      if (value !== undefined && withinBounds(control, value)) { plan.settings[control.id] = value; plan.restored.push(control.label); }
      else plan.skipped.push(`${control.label} (outside this model's range)`);
    } else if (control.type === "select") {
      const option = control.options?.find((item) => item.enabled !== false && item.value === raw);
      if (option) { plan.settings[control.id] = option.value; plan.restored.push(control.label); }
      else plan.skipped.push(`${control.label} (not available for this model)`);
    } else if (typeof raw === "string" && raw.trim()) {
      plan.settings[control.id] = raw; plan.restored.push(control.label);
    }
  }

  // 参照モデルの来歴は読み取り専用とし、編集設定や既定値へ復元しない。
  for (const id of IMAGE_REFERENCE_SETTING_IDS) {
    const raw = metadata[id];
    if (raw === undefined) continue;
    if (id === "reference_patch_id" && raw === RETIRED_ANIMA_INPAINT_REFERENCE_ID) {
      plan.settings[id] = raw;
      plan.restored.push("Reference adapter (retired; select a current adapter before generating)");
      continue;
    }
    const control = options.controls.find((item) => item.id === id && item.enabled !== false);
    if (!control) { plan.skipped.push(`${id} (not adjustable for this model)`); continue; }
    if (control.type === "number" || control.type === "range") {
      const value = number(raw);
      if (value !== undefined && withinBounds(control, value)) { plan.settings[id] = value; plan.restored.push(control.label); }
      else plan.skipped.push(`${control.label} (outside this model's range)`);
    } else if (control.type === "select") {
      const option = control.options?.find((item) => item.enabled !== false && item.value === raw);
      if (option) { plan.settings[id] = option.value; plan.restored.push(control.label); }
      else plan.skipped.push(`${control.label} (not available for this model)`);
    } else if (typeof raw === "string" || typeof raw === "boolean") {
      plan.settings[id] = raw; plan.restored.push(control.label);
    }
  }

  const hasStructuredSemantics = Object.prototype.hasOwnProperty.call(metadata, "image_semantics") || Object.prototype.hasOwnProperty.call(metadata, "imageSemantics");
  if (hasStructuredSemantics) {
    const rawSemantics = Object.prototype.hasOwnProperty.call(metadata, "image_semantics") ? metadata.image_semantics : metadata.imageSemantics;
    const imageSemantics = mapImageGenerationHistorySemantics(rawSemantics);
    if (!imageSemantics) plan.skipped.push("Structured image semantics (missing or malformed; existing structured inputs were preserved)");
    else {
      const issue = structuredSemanticsCapabilityIssue(imageSemantics, options.capabilities);
      if (issue) plan.skipped.push(issue);
      else {
        plan.imageSemantics = imageSemantics;
        plan.restored.push("Structured image semantics");
      }
    }
  } else {
    const characters = Array.isArray(metadata.characters) ? metadata.characters : [];
    const legacyCharacters = Array.isArray(metadata.character_prompts) ? metadata.character_prompts.filter((item): item is string => typeof item === "string" && Boolean(item.trim())) : [];
    const parsed: ImageCharacterPrompt[] = characters.length
      ? characters.flatMap((item) => {
        if (!item || typeof item !== "object") return [];
        const row = item as Record<string, unknown>;
        const characterPrompt = text(row.prompt);
        if (!characterPrompt) return [];
        const position = row.position && typeof row.position === "object" ? row.position as { x?: unknown; y?: unknown } : undefined;
        const x = number(position?.x);
        const y = number(position?.y);
        return [{ prompt: characterPrompt, negativePrompt: text(row.negative_prompt) ?? "", ...(x !== undefined && y !== undefined ? { position: { x, y } } : {}) }];
      })
      : legacyCharacters.map((item) => ({ prompt: item, negativePrompt: "" }));
    if (parsed.length) {
      const caps = options.capabilities;
      if (!caps?.multiCharacter) plan.skipped.push(`${parsed.length} character prompt(s) (this model has no character prompts)`);
      else {
        const limited = parsed.slice(0, caps.maxCharacterPrompts).map((item) => ({
          ...item,
          ...(!caps.characterPositioning ? { position: undefined } : {}),
          ...(!caps.perCharacterNegativePrompt ? { negativePrompt: "" } : {}),
        }));
        plan.characters = limited;
        plan.restored.push(`${limited.length} character prompt${limited.length === 1 ? "" : "s"}`);
        if (parsed.length > limited.length) plan.skipped.push(`${parsed.length - limited.length} extra character prompt(s) (model limit)`);
      }
    }
  }

  const rawLoras = valueOf("loras", "lora_stack");
  if (rawLoras !== undefined) {
    const rows = Array.isArray(rawLoras) ? rawLoras : [];
    const restoredLoras: Array<{ adapterId: string; strength: number; enabled?: boolean }> = [];
    rows.forEach((raw, index) => {
      const row = typeof raw === "string" ? { adapter_id: raw } : raw && typeof raw === "object" ? raw as Record<string, unknown> : {};
      const adapterId = text(row.adapter_id ?? row.adapterId ?? row.id ?? row.resource_id);
      if (!adapterId) { plan.skipped.push(`LoRA ${index + 1} (invalid metadata)`); return; }
      const option = options.loraOptions?.find((candidate) => candidate.adapterId === adapterId);
      if (!option) { plan.skipped.push(`LoRA ${adapterId} (not available in current catalog)`); return; }
      const strength = number(row.strength ?? row.weight) ?? 1;
      if (strength < -2 || strength > 2) { plan.skipped.push(`LoRA ${option.label} (strength outside the current range)`); return; }
      const enabled = typeof row.enabled === "boolean" ? row.enabled : undefined;
      restoredLoras.push({ adapterId, strength, ...(enabled === undefined ? {} : { enabled }) });
      plan.restored.push(`LoRA ${option.displayName ?? option.label}`);
    });
    plan.loras = restoredLoras;
  }

  const rawSwitches = valueOf("recommendation_switches", "recommendationSwitches");
  if (rawSwitches && typeof rawSwitches === "object" && !Array.isArray(rawSwitches)) {
    const source = rawSwitches as Record<string, unknown>;
    const model = source.model && typeof source.model === "object" && !Array.isArray(source.model) ? source.model as Record<string, unknown> : {};
    const loras = source.loras && typeof source.loras === "object" && !Array.isArray(source.loras) ? source.loras as Record<string, unknown> : {};
    const modelSwitch = {
      ...(typeof model.settingsEnabled === "boolean" ? { settingsEnabled: model.settingsEnabled } : {}),
      ...(typeof model.promptEnabled === "boolean" ? { promptEnabled: model.promptEnabled } : {}),
    };
    const loraSwitches = Object.fromEntries(Object.entries(loras).flatMap(([id, raw]) => {
      if (!raw || typeof raw !== "object" || Array.isArray(raw)) return [];
      const value = raw as Record<string, unknown>;
      if (options.loraOptions && !options.loraOptions.some((candidate) => candidate.adapterId === id)) {
        plan.skipped.push(`LoRA recommendation ${id} (not available in current catalog)`);
        return [];
      }
      return [[id, {
        ...(typeof value.settingsEnabled === "boolean" ? { settingsEnabled: value.settingsEnabled } : {}),
        ...(typeof value.promptEnabled === "boolean" ? { promptEnabled: value.promptEnabled } : {}),
      }]] as const;
    }));
    plan.recommendationSwitches = { model: modelSwitch, loras: loraSwitches };
    plan.restored.push("Recommendation switches");
  }

  const rawRecommendationRefs = valueOf("recommendation_preset_refs", "recommendationPresetRefs");
  if (Array.isArray(rawRecommendationRefs)) {
    const refs = rawRecommendationRefs.flatMap((raw) => {
      if (!raw || typeof raw !== "object" || Array.isArray(raw)) return [];
      const source = raw as Record<string, unknown>;
      const presetId = text(source.preset_id ?? source.presetId);
      const revisionId = text(source.preset_revision_id ?? source.presetRevisionId ?? source.revision_id ?? source.revisionId);
      const revision = number(source.preset_revision ?? source.presetRevision ?? source.revision);
      const checksum = text(source.checksum);
      if (!presetId || !/^pst_[A-Za-z0-9_-]{8,160}$/.test(presetId) || !revisionId || !/^psr_[A-Za-z0-9_-]{8,160}$/.test(revisionId) || revision === undefined || !Number.isInteger(revision) || revision < 1 || !checksum || !/^[0-9a-f]{64}$/.test(checksum)) return [];
      return [{ presetId, presetRevision: revision, presetRevisionId: revisionId, presetChecksum: checksum }];
    });
    plan.recommendationPresetRefs = refs;
    if (refs.length) plan.restored.push("Recommendation Preset pins");
  }

  const rawRecommendationResources = valueOf("recommendation_preset_ref_resources", "recommendationPresetRefResources");
  if (rawRecommendationResources && typeof rawRecommendationResources === "object" && !Array.isArray(rawRecommendationResources)) {
    const resources = Object.fromEntries(Object.entries(rawRecommendationResources as Record<string, unknown>).flatMap(([presetId, raw]) => {
      if (!/^pst_[A-Za-z0-9_-]{8,160}$/.test(presetId) || !Array.isArray(raw)) return [];
      const values = raw.filter((item): item is string => typeof item === "string" && /^(?:model|lora):[A-Za-z0-9_.:-]{8,199}$/.test(item));
      return values.length ? [[presetId, Array.from(new Set(values))] as const] : [];
    }));
    plan.recommendationPresetRefResources = resources;
  }

  if (text(metadata.model) || text(metadata.model_hash)) plan.skipped.push("Model (identity cannot be verified; keep the selected model)");
  if (metadata.has_comfy_prompt || metadata.has_comfy_workflow) plan.skipped.push("ComfyUI graph (never restored)");
  if (metadata.recommendations || metadata.catalog_recommendations) plan.skipped.push("Recommendation overlay (kept as draft; server catalog re-evaluation is required)");
  return plan;
}
