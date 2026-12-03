import type { ImageLoraOption, ImageModelSelection } from "./api/imageGenerationTypes";

export type RecommendationScalar = string | number | boolean;
export type RecommendationKind = "model" | "lora";

export interface ImageRecommendationProjection {
  available: boolean;
  resourceId?: string;
  sourceRef?: string;
  revision?: string;
  baseModelLabel?: string;
  settings: Record<string, unknown>;
  positivePrompt: string;
  negativePrompt: string;
  issues: string[];
  defaultSettingsEnabled?: boolean;
  defaultPromptEnabled?: boolean;
}

export interface RecommendationResource {
  kind: RecommendationKind;
  id: string;
  label: string;
  recommendation: ImageRecommendationProjection;
}

export interface RecommendationEditPatch {
  positivePrompt?: string;
  negativePrompt?: string;
  sourceRef?: string;
  settings?: Record<string, RecommendationScalar>;
}

export interface RecommendationSwitch {
  settingsEnabled?: boolean;
  promptEnabled?: boolean;
}

export interface ImageRecommendationSwitches {
  model: RecommendationSwitch;
  loras: Record<string, RecommendationSwitch>;
}

export interface RecommendationTrace {
  order: number;
  kind: RecommendationKind;
  resourceId: string;
  label: string;
  settingsEnabled: boolean;
  promptEnabled: boolean;
  settingsApplied: Record<string, RecommendationScalar>;
  positiveOverlay: string;
  negativeOverlay: string;
  ignoredReasons: string[];
  sourceRef?: string;
  revision?: string;
}

export interface RecommendationConflict {
  key: string;
  previous: { kind: RecommendationKind; resourceId: string; value: RecommendationScalar };
  winner: { kind: RecommendationKind; resourceId: string; value: RecommendationScalar };
  reason: string;
}

export interface ResolvedImageRecommendations {
  draftPositivePrompt: string;
  draftNegativePrompt: string;
  actualPositivePrompt: string;
  actualNegativePrompt: string;
  actualSettings: Record<string, RecommendationScalar>;
  trace: RecommendationTrace[];
  conflicts: RecommendationConflict[];
}

function record(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
}

function text(value: unknown): string | undefined {
  return typeof value === "string" && value.trim() ? value.trim() : undefined;
}

function scalar(value: unknown): value is RecommendationScalar {
  return typeof value === "string" || typeof value === "number" && Number.isFinite(value) || typeof value === "boolean";
}

function safeSourceRef(value: unknown): string | undefined {
  const raw = text(value);
  if (!raw) return undefined;
  try {
    const url = new URL(raw);
    return url.protocol === "http:" || url.protocol === "https:" ? url.href : undefined;
  } catch {
    return undefined;
  }
}

export function readImageRecommendation(value: unknown, fallbackId?: string): ImageRecommendationProjection {
  const source = record(value);
  const nested = record(source.recommendation ?? source.recommendationProjection);
  const settingsSource = nested.settings ?? source.recommendation_settings ?? source.recommendationSettings;
  const settings = Object.fromEntries(Object.entries(record(settingsSource)).filter(([, item]) => scalar(item)));
  const available = source.recommendation_available ?? source.recommendationAvailable ?? nested.available;
  const rawIssues = nested.issues ?? source.recommendation_issues ?? source.recommendationIssues;
  const issues = Array.isArray(rawIssues) ? rawIssues.map((item) => text(record(item).message ?? item)).filter((item): item is string => Boolean(item)) : [];
  return {
    available: available === true || (available === undefined && (Object.keys(settings).length > 0 || Boolean(text(nested.positive_prompt ?? nested.positivePrompt ?? source.positive_prompt ?? source.positivePrompt)))),
    resourceId: text(nested.resource_id ?? nested.resourceId ?? source.resource_id ?? source.resourceId) ?? fallbackId,
    sourceRef: safeSourceRef(nested.source_ref ?? nested.sourceRef ?? source.recommendation_source_ref ?? source.recommendationSourceRef),
    revision: text(nested.revision ?? nested.recommendation_revision ?? source.recommendation_revision ?? source.recommendationRevision),
    baseModelLabel: text(nested.base_model_label ?? nested.baseModelLabel ?? source.base_model_label ?? source.baseModelLabel),
    settings,
    positivePrompt: text(nested.positive_prompt ?? nested.positivePrompt ?? source.positive_prompt ?? source.positivePrompt) ?? "",
    negativePrompt: text(nested.negative_prompt ?? nested.negativePrompt ?? source.negative_prompt ?? source.negativePrompt) ?? "",
    issues,
    defaultSettingsEnabled: typeof nested.default_settings_enabled === "boolean" ? nested.default_settings_enabled : typeof nested.defaultSettingsEnabled === "boolean" ? nested.defaultSettingsEnabled : undefined,
    defaultPromptEnabled: typeof nested.default_prompt_enabled === "boolean" ? nested.default_prompt_enabled : typeof nested.defaultPromptEnabled === "boolean" ? nested.defaultPromptEnabled : undefined,
  };
}

export function modelRecommendation(selection: ImageModelSelection | undefined): RecommendationResource | undefined {
  if (!selection) return undefined;
  return { kind: "model", id: selection.imageModelSelectionId, label: selection.label, recommendation: readImageRecommendation(selection, selection.imageModelSelectionId) };
}

export function loraRecommendation(option: ImageLoraOption): RecommendationResource {
  return { kind: "lora", id: option.adapterId, label: option.displayName ?? option.label, recommendation: readImageRecommendation(option, option.adapterId) };
}

export function initialRecommendationSwitches(model: RecommendationResource | undefined, loras: readonly RecommendationResource[], persisted?: unknown): ImageRecommendationSwitches {
  const source = record(persisted);
  const modelSource = record(source.model);
  const persistedLoras = record(source.loras);
  return {
    model: {
      // New recommendation switches are opt-in for both model and LoRA. The
      // selected model's ordinary catalog defaults/negative prompt remain
      // unchanged and are not silently treated as author recommendations.
      settingsEnabled: typeof modelSource.settingsEnabled === "boolean" ? modelSource.settingsEnabled : false,
      promptEnabled: typeof modelSource.promptEnabled === "boolean" ? modelSource.promptEnabled : false,
    },
    loras: Object.fromEntries(loras.map((item) => {
      const value = record(persistedLoras[item.id]);
      return [item.id, {
        settingsEnabled: typeof value.settingsEnabled === "boolean" ? value.settingsEnabled : false,
        promptEnabled: typeof value.promptEnabled === "boolean" ? value.promptEnabled : false,
      }];
    })),
  };
}

function appendOverlay(draft: string, overlay: string): string {
  const left = draft.trim(); const right = overlay.trim();
  return left && right ? `${left}, ${right}` : left || right;
}

export function resolveImageRecommendations(draft: { positivePrompt: string; negativePrompt: string; settings: Record<string, RecommendationScalar> }, model: RecommendationResource | undefined, loras: readonly RecommendationResource[], switches: ImageRecommendationSwitches): ResolvedImageRecommendations {
  const actualSettings = { ...draft.settings };
  let actualPositivePrompt = draft.positivePrompt;
  let actualNegativePrompt = draft.negativePrompt;
  const trace: RecommendationTrace[] = [];
  const conflicts: RecommendationConflict[] = [];
  const previous = new Map<string, { kind: RecommendationKind; resourceId: string; value: RecommendationScalar }>();
  const resources = [model, ...loras].filter((item): item is RecommendationResource => Boolean(item));
  resources.forEach((resource, order) => {
    const recommendation = resource.recommendation;
    const switchState = resource.kind === "model" ? switches.model : switches.loras[resource.id] ?? {};
    const settingsEnabled = switchState.settingsEnabled === true;
    const promptEnabled = switchState.promptEnabled === true;
    const settingsApplied: Record<string, RecommendationScalar> = {};
    const ignoredReasons = recommendation.available ? [] : [recommendation.issues[0] ?? "recommendation_unavailable"];
    if (recommendation.available && settingsEnabled) Object.entries(recommendation.settings).forEach(([key, value]) => {
      if (!scalar(value)) return;
      const prior = previous.get(key);
      if (prior && prior.value !== value) conflicts.push({ key, previous: prior, winner: { kind: resource.kind, resourceId: resource.id, value }, reason: "later recommendation wins" });
      actualSettings[key] = value;
      settingsApplied[key] = value;
      previous.set(key, { kind: resource.kind, resourceId: resource.id, value });
    });
    if (recommendation.available && promptEnabled) {
      actualPositivePrompt = appendOverlay(actualPositivePrompt, recommendation.positivePrompt);
      actualNegativePrompt = appendOverlay(actualNegativePrompt, recommendation.negativePrompt);
    }
    trace.push({ order, kind: resource.kind, resourceId: resource.id, label: resource.label, settingsEnabled, promptEnabled, settingsApplied, positiveOverlay: recommendation.available && promptEnabled ? recommendation.positivePrompt : "", negativeOverlay: recommendation.available && promptEnabled ? recommendation.negativePrompt : "", ignoredReasons, sourceRef: recommendation.sourceRef, revision: recommendation.revision });
  });
  return { draftPositivePrompt: draft.positivePrompt, draftNegativePrompt: draft.negativePrompt, actualPositivePrompt, actualNegativePrompt, actualSettings, trace, conflicts };
}
