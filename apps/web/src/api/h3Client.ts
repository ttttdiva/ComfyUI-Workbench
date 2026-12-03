import { createH3ProductionClient } from "./h3ProductionClient";
import { StudioApiError } from "./client";
import type { AuthTransport } from "./auth";
import { defaultH3WorkflowControls } from "./h3Types";
import type { AssistantCapability, AssistantRuntime } from "./llmTypes";
import type {
  H3ApiClient,
  H3Application,
  H3AssetBinding,
  H3BaseContent,
  H3Content,
  H3CreateJobInput,
  H3ControlRegistry,
  H3WorkflowControlName,
  H3WorkflowControls,
  H3WorkflowStage,
  H3GuideRevision,
  H3JobStatus,
  H3Kind,
  H3Plan,
  H3PlanJob,
  H3Preview,
  H3ReferenceContent,
  H3Revision,
  H3PromptPair,
  H3Validation,
  H3ValidationIssue,
  H3DirectorDraftSnapshot,
} from "./h3Types";
import type { H3DirectorDraft } from "./h3Draft";

type JsonRecord = Record<string, unknown>;

export interface H3ApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
  workspaceId?: string;
  projectId?: string;
}

function now(): string { return new Date().toISOString(); }
function idempotency(prefix: string): string {
  const random = typeof crypto !== "undefined" && typeof crypto.randomUUID === "function" ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(36).slice(2)}`;
  return `${prefix}-${random}`;
}
/** UI action boundaries call this once and pass the same token on retries. */
export function createH3OperationToken(prefix: string): string { return idempotency(`h3-${prefix}`); }
function jsonRecord(value: unknown): JsonRecord { return value && typeof value === "object" ? value as JsonRecord : {}; }
function readString(value: unknown, fallback = ""): string { return typeof value === "string" ? value : fallback; }
function readNumber(value: unknown, fallback = 0): number { return typeof value === "number" ? value : fallback; }
function readArray(value: unknown): unknown[] { return Array.isArray(value) ? value : []; }

export type H3VerifiedSelectorOption = {
  workflowSelectorId: string;
  label?: string;
  supportedPurposes: string[];
  supportedModes?: string[];
  preferred?: boolean;
  preferredGenerationModelId?: string;
  controlRegistry?: H3ControlRegistry;
  providerId?: string;
  modelId?: string;
};

export function mapVerifiedH3Selectors(raw: unknown): H3VerifiedSelectorOption[] {
  return readArray(jsonRecord(raw).verified_selectors)
    .filter((item) => jsonRecord(item).enabled !== false && jsonRecord(item).verification !== "unverified" && jsonRecord(item).verification !== "fake")
    .map((item) => {
      const value = jsonRecord(item);
      return {
        workflowSelectorId: readString(value.workflow_selector_id),
        label: readString(value.label) || undefined,
        supportedPurposes: readArray(value.supported_purposes).map((purpose) => readString(purpose)).filter(Boolean),
        supportedModes: readArray(value.supported_modes).map((mode) => readString(mode)).filter(Boolean),
        preferred: value.preferred === true,
        preferredGenerationModelId: readString(value.preferred_generation_model_id) || undefined,
        controlRegistry: mapControlRegistry(value.control_registry),
        providerId: readString(value.provider_id) || undefined,
        modelId: readString(value.model_id) || undefined,
      };
    })
    .filter((item) => Boolean(item.workflowSelectorId));
}

export function pickH3WorkflowSelectorOption(selectors: H3VerifiedSelectorOption[], purpose: "h3_base" | "h3_reference"): H3VerifiedSelectorOption | undefined {
  const supported = selectors.filter((item) => item.supportedPurposes.includes(purpose));
  return supported.find((item) => item.preferred && item.preferredGenerationModelId && item.controlRegistry?.modelIds.includes(item.preferredGenerationModelId))
    ?? supported[0];
}

export function pickH3WorkflowSelector(selectors: H3VerifiedSelectorOption[], purpose: "h3_base" | "h3_reference"): string | undefined {
  return pickH3WorkflowSelectorOption(selectors, purpose)?.workflowSelectorId;
}

function asKind(value: unknown, fallback: H3Kind): H3Kind { return value === "reference" || value === "h3_reference" ? "reference" : value === "base" || value === "h3_base" ? "base" : fallback; }
function asStatus(value: unknown, fallback: H3JobStatus = "queued"): H3JobStatus {
  return value === "running" || value === "succeeded" || value === "failed" || value === "cancelled" ? value : fallback;
}
function displayHash(value: string): string { return value ? `${value.slice(0, 12)}…` : "hash pending"; }

/** Map persisted/server workflow controls without ever enabling new controls
 * from malformed or legacy payloads.  In particular, an absent or malformed
 * h3_upscale value is fail-open to the safe OFF state. */
export function mapWorkflowControls(raw: unknown): H3WorkflowControls {
  const value = jsonRecord(raw);
  const controls = defaultH3WorkflowControls();
  if (value.planner_external_egress_approved === true) controls.planner_external_egress_approved = true;
  const scalar = (key: keyof H3WorkflowControls): number | null => typeof value[key] === "number" ? value[key] as number : null;
  controls.variation = scalar("variation");
  controls.strength = scalar("strength");
  controls.denoise = scalar("denoise");
  controls.seed = scalar("seed");
  controls.reference_strength = scalar("reference_strength");
  controls.duration_seconds = scalar("duration_seconds");
  controls.adapter_strength = scalar("adapter_strength");
  controls.pipeline_preset_id = typeof value.pipeline_preset_id === "string" ? value.pipeline_preset_id : null;
  controls.generation_model_id = typeof value.generation_model_id === "string" ? value.generation_model_id : null;
  controls.adapter_id = typeof value.adapter_id === "string" ? value.adapter_id : null;
  const upscale = jsonRecord(value.h3_upscale);
  controls.h3_upscale = { enabled: upscale.enabled === true };
  controls.stage_settings = readArray(value.stage_settings).map((item) => {
    const stage = jsonRecord(item);
    const stageName = stage.stage === "identity_replace" || stage.stage === "repair" ? stage.stage : "composition";
    return {
      stage: stageName,
      enabled: stage.enabled !== false,
      strength: typeof stage.strength === "number" ? stage.strength : null,
      denoise: typeof stage.denoise === "number" ? stage.denoise : null,
      generation_model_id: typeof stage.generation_model_id === "string" ? stage.generation_model_id : null,
      adapter_id: typeof stage.adapter_id === "string" ? stage.adapter_id : null,
    };
  });
  return controls;
}

function mapControlRegistry(raw: unknown): H3ControlRegistry {
  const value = jsonRecord(raw);
  const supportedControls = readArray(value.supported_controls).filter((item): item is H3WorkflowControlName => typeof item === "string") as H3WorkflowControlName[];
  const mapIds = (candidate: unknown): string[] => readArray(candidate).filter((item): item is string => typeof item === "string");
  const adapterIds = mapIds(value.adapter_ids);
  const adapterOptions = readArray(value.adapter_options).map((item) => {
    const option = jsonRecord(item);
    const id = readString(option.id);
    const label = readString(option.label, id);
    return id ? { id, label } : undefined;
  }).filter((item): item is { id: string; label: string } => Boolean(item));
  const normalizedAdapterOptions = adapterOptions.length ? adapterOptions : adapterIds.map((id) => ({ id, label: id }));
  const adapterCandidates = readArray(value.adapter_candidates).map((raw) => {
    const item = jsonRecord(raw);
    const adapterId = readString(item.adapter_id);
    if (!adapterId) return undefined;
    return {
      adapterId, label: readString(item.label, adapterId),
      availability: item.availability === "available" ? "available" as const : item.availability === "comfy_unavailable" ? "comfy_unavailable" as const : "model_missing" as const,
      compatibilityStatus: "unverified" as const,
      publisherStrength: typeof item.publisher_strength === "number" && Number.isFinite(item.publisher_strength) ? item.publisher_strength : null,
      defaultStrength: readNumber(item.default_strength, 1),
      defaultStrengthSource: "application_default" as const,
      variantNote: readString(item.variant_note),
    };
  }).filter((item): item is NonNullable<typeof item> => Boolean(item));
  const modelIds = mapIds(value.model_ids);
  const modelOptions = readArray(value.model_options).map((item) => {
    const option = jsonRecord(item);
    const id = readString(option.id);
    const label = readString(option.label, id);
    return id ? { id, label } : undefined;
  }).filter((item): item is { id: string; label: string } => Boolean(item));
  const normalizedModelOptions = modelOptions.length ? modelOptions : modelIds.map((id) => ({ id, label: id }));
  const semanticPresets = readArray(value.semantic_presets).map((item) => {
    const preset = jsonRecord(item);
    const id = readString(preset.id);
    const kind = preset.kind === "character_swap" ? "character_swap" as const : undefined;
    const adapterId = readString(preset.adapter_id);
    const generationModelId = readString(preset.generation_model_id);
    if (!id || !kind || !adapterId || !generationModelId) return undefined;
    return {
      id,
      kind,
      label: readString(preset.label, "Character Swap"),
      adapterId,
      generationModelId,
      defaultStrength: readNumber(preset.default_strength, 1),
      recommendedDurationSeconds: readNumber(preset.recommended_duration_seconds, 5),
      sourceAudioPreserved: preset.source_audio_preserved === true,
    };
  }).filter((item): item is NonNullable<typeof item> => Boolean(item));
  const stageControls = readArray(value.stage_controls).map((item) => {
    const stage = jsonRecord(item);
    const stageName: H3WorkflowStage = stage.stage === "identity_replace" || stage.stage === "repair" ? stage.stage : "composition";
    return {
      stage: stageName,
      supportedControls: readArray(stage.supported_controls).filter((entry): entry is "enabled" | "strength" | "denoise" | "model" | "adapter" => typeof entry === "string") as Array<"enabled" | "strength" | "denoise" | "model" | "adapter">,
      modelIds: mapIds(stage.model_ids),
      adapterIds: mapIds(stage.adapter_ids),
    };
  });
  return { supportedControls, pipelinePresetIds: mapIds(value.pipeline_preset_ids), modelIds, adapterIds, adapterOptions: normalizedAdapterOptions, adapterCandidates, modelOptions: normalizedModelOptions, semanticPresets, stageControls };
}

/**
 * The fake adapter needs a deterministic optimistic-concurrency value too.
 * This is intentionally only a local fixture checksum (the server remains
 * authoritative in production); keeping the shape SHA-256-like lets the
 * typed client exercise the same stale-plan branch as the HTTP adapter.
 */
function fixtureChecksum(value: unknown): string {
  const text = JSON.stringify(value) ?? "";
  let a = 0x811c9dc5;
  let b = 0x9e3779b9;
  for (let index = 0; index < text.length; index += 1) {
    const code = text.charCodeAt(index);
    a = Math.imul(a ^ code, 0x01000193) >>> 0;
    b = Math.imul(b ^ (code + index), 0x85ebca6b) >>> 0;
  }
  const words = [a, b, a ^ b, (a + b) >>> 0, Math.imul(a, b) >>> 0, Math.imul(a ^ 0x27d4eb2d, b ^ 0x165667b1) >>> 0, (a ^ (b >>> 13)) >>> 0, (b ^ (a >>> 11)) >>> 0];
  return words.map((word) => word.toString(16).padStart(8, "0")).join("");
}

function mapGuide(raw: unknown): H3GuideRevision {
  const value = jsonRecord(raw);
  const kind = asKind(value.guide_type ?? value.kind, "base");
  return {
    id: readString(value.h3_guide_revision_id, readString(value.id, "h3g_unavailable")),
    kind,
    version: readNumber(value.version, 1),
    source: readString(value.source, kind === "base" ? "MiniMax H3 official Base" : "MiniMax H3 official Reference"),
    checksum: readString(value.source_checksum, readString(value.checksum)),
    status: value.status === "superseded" ? "superseded" : "active",
    retrievedAt: readString(value.retrieved_at, now()),
    createdAt: readString(value.created_at, now()),
  };
}

function mapBinding(raw: unknown): H3AssetBinding {
  const value = jsonRecord(raw);
  const mediaType = value.media_type === "video" || value.media_type === "audio" ? value.media_type : "picture";
  const label = readString(value.label, `<${mediaType === "video" ? "Video" : mediaType === "audio" ? "Audio" : "Picture"} 1>`);
  return {
    sourceType: value.source_type === "output_version" ? "output_version" : "asset",
    sourceId: readString(value.source_id, "asset_unavailable"),
    mediaType,
    label: label as H3AssetBinding["label"],
    role: value.role === "last_frame" || value.role === "reference" || value.role === "audio" ? value.role : "first_frame",
    sourceChecksum: readString(value.source_checksum) || undefined,
  };
}

function mapContent(raw: unknown, kind: H3Kind): H3Content {
  const value = jsonRecord(raw);
  if (kind === "reference") {
    const subjects = readArray(value.subject_definitions).map((item, index) => {
      const subject = jsonRecord(item);
      return { label: readString(subject.label, `<Subject ${index + 1}>`) as import("./h3Types").H3ReferenceLabel, description: readString(subject.description, "Describe this subject and its visible attributes.") };
    });
    return {
      kind: "h3_reference",
      section_order: ["subject_definitions", "summary", "retention_analysis", "detailed_description", "overall_soundscape", "non_diegetic_music"],
      subject_definitions: subjects.length ? subjects : [{ label: "<Subject 1>", description: "Describe this subject and its visible attributes." }],
      summary: readString(value.summary, "[reference generation] Summarize the reference and the requested motion."),
      retention_analysis: readString(value.retention_analysis, "Retention marker: fully_preserved. Preserve identity and defining attributes."),
      detailed_description: readString(value.detailed_description, "Describe the shot, timing, camera, and subject actions."),
      overall_soundscape: readString(value.overall_soundscape, "Natural room ambience."),
      non_diegetic_music: readString(value.non_diegetic_music, "No non-diegetic music."),
    };
  }
  return {
    kind: "h3_base",
    mode: value.mode === "I2VA" || value.mode === "FL2VA" || value.mode === "L2VA" ? value.mode : "T2VA",
    alignment_instruction: typeof value.alignment_instruction === "string" ? value.alignment_instruction : null,
    integrated_multimodal_description: readString(value.integrated_multimodal_description, "Describe the visual action, camera, timing, and atmosphere."),
    overall_soundscape: readString(value.overall_soundscape, "Natural room ambience."),
    non_diegetic_music: readString(value.non_diegetic_music, "No non-diegetic music."),
  };
}

function mapPromptPair(raw: unknown): H3PromptPair | undefined {
  const value = jsonRecord(raw);
  const japanesePrompt = readString(value.japanese_prompt);
  const englishPrompt = readString(value.english_prompt);
  if (!japanesePrompt && !englishPrompt) return undefined;
  return {
    japanesePrompt,
    englishPrompt,
    changesJa: readArray(value.changes_ja).filter((item): item is string => typeof item === "string"),
    editInstructionJa: readString(value.edit_instruction_ja) || undefined,
    checksum: readString(value.checksum) || undefined,
    syncState: value.sync_state === "needs_sync" ? "needs_sync" : "synced",
  };
}

function mapPlan(raw: unknown, fallbackKind: H3Kind = "base"): H3Plan {
  const value = jsonRecord(raw);
  const kind = asKind(value.kind, fallbackKind);
  const guideRevisionId = readString(value.h3_guide_revision_id, "h3g_unavailable");
  const providerId = readString(value.provider_id, "llp_unavailable");
  const modelId = readString(value.model_id, "lmd_unavailable");
  const refs = jsonRecord(value.version_refs);
  const fewShot = jsonRecord(value.few_shot_set ?? refs.few_shot_set);
  const output = jsonRecord(value.output_format ?? refs.output_format);
  const promptPair = mapPromptPair(value.prompt_pair) ?? mapPromptPair(value);
  return {
    id: readString(value.h3_plan_id, readString(value.id, "h3p_unavailable")),
    workspaceId: readString(value.workspace_id, "wsp_unavailable"),
    projectId: readString(value.project_id, "prj_unavailable"),
    providerId,
    modelId,
    guideRevisionId,
    kind,
    mode: kind === "base" ? (value.mode === "I2VA" || value.mode === "FL2VA" || value.mode === "L2VA" ? value.mode : "T2VA") : undefined,
    status: value.status === "previewed" || value.status === "validated" || value.status === "applied" ? value.status : "draft",
    naturalRequest: readString(value.natural_request, "Create a considered H3 video prompt."),
    assetBindings: readArray(value.asset_bindings).map(mapBinding),
    checksum: readString(value.plan_checksum, readString(value.checksum)),
    content: mapContent(value, kind),
    promptPair,
    japanesePrompt: readString(value.japanese_prompt) || promptPair?.japanesePrompt || undefined,
    englishPrompt: readString(value.english_prompt) || promptPair?.englishPrompt || undefined,
    changeSummaryJa: readArray(value.change_summary_ja).filter((item): item is string => typeof item === "string"),
    lastEditInstructionJa: readString(value.last_edit_instruction_ja) || undefined,
    promptSyncState: promptPair?.syncState ?? "synced",
    createdAt: readString(value.created_at, now()),
    updatedAt: readString(value.updated_at, now()),
    providerLabel: readString(value.provider_label, "Assistant provider"),
    modelLabel: readString(value.model_label, "Assistant model"),
    guideLabel: readString(value.guide_label, `H3 ${kind === "base" ? "Base" : "Reference"} guide · ${displayHash(guideRevisionId)}`),
    fewShotLabel: readString(fewShot.label, "H3 few-shot set"),
    fewShotChecksum: readString(fewShot.checksum),
    outputFormatLabel: readString(output.label, "H3 plain-text output"),
    outputFormatChecksum: readString(output.checksum),
    workflowControls: mapWorkflowControls(value.workflow_controls),
    promptDraftId: readString(value.prompt_draft_id) || undefined,
    promptDraftRevisionId: readString(value.prompt_draft_revision_id) || undefined,
    promptDraftRevisionChecksum: readString(value.prompt_draft_revision_checksum) || undefined,
  };
}

function mapJob(raw: unknown, fallbackKind: H3Kind = "base"): H3PlanJob {
  const value = jsonRecord(raw);
  const kind = asKind(value.kind, fallbackKind);
  return {
    id: readString(value.h3_job_id, readString(value.id, "h3j_unavailable")),
    workspaceId: readString(value.workspace_id, "wsp_unavailable"),
    projectId: readString(value.project_id, "prj_unavailable"),
    kind,
    providerId: readString(value.provider_id, "llp_unavailable"),
    modelId: readString(value.model_id, "lmd_unavailable"),
    status: asStatus(value.status),
    planId: readString(value.h3_plan_id) || undefined,
    errorCode: readString(value.error_code) || undefined,
    createdAt: readString(value.created_at, now()),
    updatedAt: readString(value.updated_at, now()),
    label: readString(value.label, `H3 ${kind === "base" ? "Base" : "Reference"} plan`),
    workflowControls: mapWorkflowControls(value.workflow_controls),
    editInstructionJa: readString(value.edit_instruction_ja) || undefined,
    baseRevisionId: readString(value.base_revision_id) || undefined,
    promptDraftId: readString(value.prompt_draft_id) || undefined,
    promptDraftRevisionId: readString(value.prompt_draft_revision_id) || undefined,
    promptDraftRevisionChecksum: readString(value.prompt_draft_revision_checksum) || undefined,
  };
}

function mapPreview(raw: unknown, fallbackPlanId = "h3p_unavailable"): H3Preview {
  const value = jsonRecord(raw);
  const kind = asKind(value.kind, "base");
  return {
    id: readString(value.h3_preview_id, readString(value.id, "h3v_unavailable")),
    planId: readString(value.h3_plan_id, fallbackPlanId),
    workspaceId: readString(value.workspace_id, "wsp_unavailable"),
    projectId: readString(value.project_id, "prj_unavailable"),
    kind,
    outputFormat: "plain_text",
    exactOutput: readString(value.exact_output, ""),
    internalPlanChecksum: readString(value.internal_plan_checksum),
    guideRevisionId: readString(value.h3_guide_revision_id),
    validationState: value.validation_state === "valid" || value.validation_state === "invalid" ? value.validation_state : "pending",
    createdAt: readString(value.created_at, now()),
  };
}

function mapValidation(raw: unknown, fallbackPreviewId = "h3v_unavailable"): H3Validation {
  const value = jsonRecord(raw);
  const toIssues = (items: unknown): H3ValidationIssue[] => readArray(items).map((item) => { const issue = jsonRecord(item); return { code: readString(issue.code, "validation_issue"), field: readString(issue.field, "prompt"), message: readString(issue.message, "Review this field.") }; });
  const validatedPlanChecksum = readString(value.validated_plan_checksum, readString(value.internal_plan_checksum)) || undefined;
  return {
    id: readString(value.h3_validation_id, readString(value.id, "h3c_unavailable")),
    previewId: readString(value.h3_preview_id, fallbackPreviewId),
    valid: value.valid === true,
    errors: toIssues(value.errors),
    warnings: toIssues(value.warnings),
    validatedPlanChecksum,
    internalPlanChecksum: validatedPlanChecksum,
    guideRevisionId: readString(value.h3_guide_revision_id),
    validatorVersion: readString(value.validator_version, "H3 validator"),
    validatedAt: readString(value.validated_at, now()),
  };
}

function mapRevision(raw: unknown): H3Revision {
  const value = jsonRecord(raw);
  const providerId = readString(value.provider_id, "llp_unavailable");
  const modelId = readString(value.model_id, "lmd_unavailable");
  const promptPair = mapPromptPair(value.prompt_pair) ?? mapPromptPair(value);
  return {
    id: readString(value.h3_revision_id, readString(value.id, "h3r_unavailable")),
    planId: readString(value.h3_plan_id),
    previewId: readString(value.h3_preview_id),
    workspaceId: readString(value.workspace_id, "wsp_unavailable"),
    projectId: readString(value.project_id, "prj_unavailable"),
    revision: readNumber(value.revision, 1),
    parentRevisionId: readString(value.parent_revision_id) || undefined,
    reuseSourceRevisionId: readString(value.reuse_source_revision_id) || undefined,
    kind: asKind(value.kind, "base"),
    outputFormat: "plain_text",
    exactOutput: readString(value.exact_output),
    outputChecksum: readString(value.output_checksum),
    internalPlanChecksum: readString(value.internal_plan_checksum),
    providerId,
    modelId,
    guideRevisionId: readString(value.h3_guide_revision_id),
    immutable: true,
    createdAt: readString(value.created_at, now()),
    providerLabel: readString(value.provider_label, "Assistant provider"),
    modelLabel: readString(value.model_label, "Assistant model"),
    assetBindings: readArray(value.asset_bindings).map(mapBinding),
    promptPair,
    japanesePrompt: readString(value.japanese_prompt) || promptPair?.japanesePrompt || undefined,
    englishPrompt: readString(value.english_prompt) || promptPair?.englishPrompt || undefined,
    changeSummaryJa: readArray(value.change_summary_ja).filter((item): item is string => typeof item === "string"),
    editInstructionJa: readString(value.edit_instruction_ja) || undefined,
    promptSyncState: promptPair?.syncState ?? "synced",
  };
}

function mapApplication(raw: unknown): H3Application {
  const value = jsonRecord(raw);
  const semantic = jsonRecord(value.semantic_diff);
  const toLabels = (candidate: unknown): string[] => readArray(candidate).filter((item): item is string => typeof item === "string");
  const looksOpaque = (candidate: string): boolean => /^(?:h3[gjpvarc]|wfp|wsl|ast|outv|run|wsp|prj|llp|lmd|ppl|gmd|wad)_[A-Za-z0-9_-]{8,160}$/.test(candidate);
  const namedInputs = jsonRecord(value.named_inputs);
  const referenceBindings = jsonRecord(value.reference_bindings);
  const safeNamedInputs: Record<string, string | number | boolean> = {};
  Object.entries(namedInputs).forEach(([key, item]) => { if (typeof item === "string" || typeof item === "number" || typeof item === "boolean") safeNamedInputs[key] = typeof item === "string" && looksOpaque(item) ? "Server-selected input" : item; });
  const safeReferenceBindings: Record<string, string> = {};
  Object.entries(referenceBindings).forEach(([key, item]) => {
    if (typeof item !== "string") return;
    const roleLabel = key.replace(/^(picture|video|audio)_(\d+)$/i, (_, media: string, index: string) => `<${media[0].toUpperCase()}${media.slice(1).toLowerCase()} ${index}>`);
    safeReferenceBindings[roleLabel] = looksOpaque(item) ? "Bound source asset" : item;
  });
  return {
    id: readString(value.h3_application_id, readString(value.id, "h3a_unavailable")),
    revisionId: readString(value.h3_revision_id),
    workspaceId: readString(value.workspace_id, "wsp_unavailable"),
    projectId: readString(value.project_id, "prj_unavailable"),
    workflowSelectorId: readString(value.workflow_selector_id),
    workflowProposalId: readString(value.workflow_proposal_id),
    status: value.status === "confirmed" || value.status === "rejected" ? value.status : "awaiting_confirmation",
    runId: readString(value.run_id) || undefined,
    createdAt: readString(value.created_at, now()),
    confirmedAt: readString(value.confirmed_at) || undefined,
    proposalChecksum: readString(value.proposal_checksum) || undefined,
    semanticDiff: (value.semantic_diff && typeof value.semantic_diff === "object") ? { keep: toLabels(semantic.keep), change: toLabels(semantic.change) } : undefined,
    namedInputs: safeNamedInputs,
    referenceBindings: safeReferenceBindings,
    workflowControls: mapWorkflowControls(value.workflow_controls),
    assetBindings: readArray(value.asset_bindings).map(mapBinding),
  };
}

function mapDirectorDraft(raw: unknown): H3DirectorDraftSnapshot | undefined {
  const value = jsonRecord(raw);
  const draftRaw = jsonRecord(value.draft);
  if (!Object.keys(draftRaw).length) return undefined;
  const mapSound = (candidate: unknown): { mode: "auto" | "custom" | "none"; value: string } => {
    const sound = jsonRecord(candidate);
    const mode = readString(sound.mode, "Auto").toLowerCase();
    return { mode: mode === "none" ? "none" : mode === "custom" ? "custom" : "auto", value: readString(sound.custom, readString(sound.value)) };
  };
  const speakers = readArray(draftRaw.speaker_registry).reduce<Record<string, string>>((result, item) => {
    const row = jsonRecord(item); const id = readString(row.stable_id); if (id) result[id] = readString(row.display_name, id); return result;
  }, {});
  const refs = readArray(draftRaw.references).map((item) => {
    const row = jsonRecord(item);
    const mediaType: "picture" | "video" | "audio" = row.media_type === "video" || row.media_type === "audio" ? row.media_type : "picture";
    return { referenceId: readString(row.reference_id), assetId: readString(row.source_id) || undefined, mediaType, label: readString(row.label), role: readString(row.role, "appearance") as import("./h3Draft").H3ReferenceRole, description: readString(row.description), use: readString(row.use), ignore: readString(row.ignore) };
  });
  const shots = readArray(draftRaw.shots).map((item) => {
    const row = jsonRecord(item); const camera = jsonRecord(row.camera);
    const dialogues = readArray(row.dialogues).map((entry) => { const d = jsonRecord(entry); return { dialogueId: readString(d.dialogue_id), speakerStableId: readString(d.speaker_stable_id), language: readString(d.language, "ja") === "English" ? "en" as const : readString(d.language, "ja") === "Japanese" ? "ja" as const : "other" as const, exactText: readString(d.exact_text), voiceover: d.voiceover === true, continuesAcrossCut: d.continues_across_cut === true, cutoffAtEnd: d.cutoff_at_end === true }; });
    return { shotId: readString(row.shot_id), startTimeMs: typeof row.start_time_ms === "number" ? row.start_time_ms : null, descriptionJa: readString(row.description_ja), camera: { preset: readString(camera.preset, "Static"), speed: readString(camera.speed), amplitude: readString(camera.amplitude), freeform: readString(camera.freeform) }, transition: readString(row.transition, "Cut"), dialogues };
  });
  const styleMap: Record<string, import("./h3Draft").H3DirectorDraft["style"]> = { Auto: "auto", "Motion graphics": "motion_graphics", motion_graphics: "motion_graphics", Cinematic: "cinematic", cinematic: "cinematic", "Live action": "live_action", live_action: "live_action", "2D animation": "2d_animation", "3D CG": "3d_cg", Claymation: "claymation", Watercolor: "watercolor", "Vintage film": "vintage_film", Custom: "custom" };
  const surface = draftRaw.mode === "directed" ? "directed" : "quick";
  const h3Mode = draftRaw.h3_mode === "I2VA" || draftRaw.h3_mode === "FL2VA" || draftRaw.h3_mode === "L2VA" || draftRaw.h3_mode === "RF2VA" ? draftRaw.h3_mode : "T2VA";
  const textValues = readArray(draftRaw.on_screen_texts).map((item) => typeof item === "string" ? item : readString(jsonRecord(item).exact_text));
  const referenceRegistry = readArray(draftRaw.reference_registry).reduce<Record<string, string>>((result, item) => { if (typeof item === "string") result[item] = item; return result; }, {});
  return { id: readString(value.h3_director_draft_id, "h3d_unavailable"), workspaceId: readString(value.workspace_id), projectId: readString(value.project_id), schemaVersion: readNumber(value.schema_version, 1), checksum: readString(value.checksum), draft: { schemaVersion: 1, kind: "h3_director_draft", draftId: readString(value.h3_director_draft_id, "h3d_unavailable"), mode: surface, h3Mode: h3Mode as H3DirectorDraft["h3Mode"], briefJa: readString(draftRaw.brief_ja), durationMs: readNumber(draftRaw.duration_ms, 5000), style: styleMap[readString(draftRaw.style)] ?? "auto", customStyle: readString(draftRaw.custom_style), shots, references: refs, onScreenTexts: textValues, ambience: mapSound(draftRaw.ambience), nonDiegeticMusic: mapSound(draftRaw.non_diegetic_music), speakerRegistry: speakers, referenceRegistry }, createdAt: readString(value.created_at, now()), updatedAt: readString(value.updated_at, now()), storage: value.storage === "memory_fixture" ? "memory_fixture" : "postgresql" };
}

function serializeDirectorDraft(draft: H3DirectorDraft): JsonRecord {
  return {
    schema_version: 1,
    kind: "h3_director_draft",
    mode: draft.mode,
    h3_mode: draft.h3Mode,
    brief_ja: draft.briefJa,
    duration_ms: draft.durationMs,
    style: draft.style === "motion_graphics" ? "Motion graphics" : draft.style,
    custom_style: draft.customStyle,
    shots: draft.shots.map((shot) => ({ shot_id: shot.shotId, start_time_ms: shot.startTimeMs, description_ja: shot.descriptionJa, camera: shot.camera, transition: shot.transition, dialogues: shot.dialogues.map((dialogue) => ({ dialogue_id: dialogue.dialogueId, speaker_stable_id: dialogue.speakerStableId, language: dialogue.language === "ja" ? "Japanese" : dialogue.language === "en" ? "English" : "Other", exact_text: dialogue.exactText, voiceover: dialogue.voiceover, continues_across_cut: dialogue.continuesAcrossCut, cutoff_at_end: dialogue.cutoffAtEnd })) })),
    references: draft.references.map((reference) => ({ reference_id: reference.referenceId, source_id: reference.assetId, source_type: reference.assetId ? "asset" : undefined, media_type: reference.mediaType, label: reference.label, role: reference.role, description: reference.description, use: reference.use, ignore: reference.ignore })),
    on_screen_texts: draft.onScreenTexts,
    ambience: { mode: draft.ambience.mode, value: draft.ambience.value },
    non_diegetic_music: { mode: draft.nonDiegeticMusic.mode, value: draft.nonDiegeticMusic.value },
    speaker_registry: Object.entries(draft.speakerRegistry).map(([stable_id, display_name]) => ({ stable_id, display_name })),
    reference_registry: Object.keys(draft.referenceRegistry),
  };
}

export function createHttpH3ApiClient(options: H3ApiClientOptions = {}): H3ApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  let workspaceId = options.workspaceId;
  let projectId = options.projectId;
  const jobs = new Map<string, H3PlanJob>();
  const plans = new Map<string, H3Plan>();
  const previews = new Map<string, H3Preview>();
  const applications = new Map<string, H3Application>();

  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    ["x-role", "x-scope", "scope", "x-scope-context", "x-tenant-id", "x-principal-id", "x-session-id", "x-workspace-id", "x-project-id"].forEach((name) => headers.delete(name));
    headers.set("Accept", "application/json");
    if (init?.body) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { ...init, headers });
    if (!response.ok) {
      let body: ErrorEnvelope | undefined;
      try { body = await response.json() as ErrorEnvelope; } catch { body = undefined; }
      const code = response.status === 401 ? "unauthorized" : response.status === 403 ? "forbidden" : response.status === 404 ? "not_found" : response.status === 409 ? "conflict" : response.status === 422 ? "invalid_request" : "request_error";
      const message = code === "unauthorized" ? "Authentication is required to use H3 Assistant." : code === "forbidden" ? "This Studio session cannot use H3 Assistant." : code === "not_found" ? "The H3 resource was not found." : code === "conflict" ? "The H3 plan changed; reload before continuing." : code === "invalid_request" ? "The H3 request could not be accepted." : "The H3 request could not be completed.";
      throw new StudioApiError(response.status, code, message, body?.error?.retryable ?? false, body?.error?.request_id);
    }
    if (response.status === 204) return undefined as T;
    return await response.json() as T;
  }
  async function ensureScope(): Promise<{ workspaceId: string; projectId: string }> {
    if (workspaceId && projectId) return { workspaceId, projectId };
    const session = await request<JsonRecord>("/api/v1/session");
    const scope = jsonRecord(session.scope);
    workspaceId = readString(scope.workspace_id, readString(session.workspace_id));
    projectId = readString(scope.project_id, readString(session.project_id));
    if (!workspaceId || !projectId) throw new Error("Studio session scope is unavailable");
    return { workspaceId, projectId };
  }
  return {
    production: createH3ProductionClient(options),
    async getRuntime() {
      const scope = await ensureScope();
      try {
        const raw = await request<unknown>("/api/v1/h3/capabilities");
        const selectors = mapVerifiedH3Selectors(raw);
        if (selectors.length) {
          const selected = pickH3WorkflowSelectorOption(selectors, "h3_base");
          return {
            ...scope,
            providerId: selected?.providerId ?? "",
            modelId: selected?.modelId ?? "",
            selectorId: selected?.workflowSelectorId ?? "",
            verifiedSelectors: selectors,
            verification: "verified" as const,
            controlRegistry: selected?.controlRegistry,
          } as AssistantRuntime & { controlRegistry?: H3ControlRegistry; verifiedSelectors: H3VerifiedSelectorOption[] };
        }
      } catch { /* fall back to the shared runtime capability client */ }
      return { ...scope, providerId: "", modelId: "", verification: "unverified" as const } as AssistantRuntime;
    },
    async listGuides() {
      const raw = await request<unknown>("/api/v1/h3/guides");
      const rows = Array.isArray(raw) ? raw : readArray(jsonRecord(raw).items);
      return rows.map(mapGuide);
    },
    async createJob(input) {
      const scope = await ensureScope();
      const raw = await request<unknown>("/api/v1/h3/jobs", { method: "POST", body: JSON.stringify({ workspace_id: scope.workspaceId, project_id: scope.projectId, kind: input.kind === "reference" ? "h3_reference" : "h3_base", ...(input.mode ? { mode: input.mode } : {}), natural_request: input.naturalRequest, ...(input.currentPlanId ? { current_plan_id: input.currentPlanId } : {}), ...(input.promptDraftId ? { prompt_draft_id: input.promptDraftId } : {}), ...(input.editInstructionJa ? { edit_instruction_ja: input.editInstructionJa } : {}), ...(input.expectedPlanChecksum ? { expected_plan_checksum: input.expectedPlanChecksum } : {}), asset_bindings: input.assetBindings.map((binding) => ({ source_type: binding.sourceType, source_id: binding.sourceId, media_type: binding.mediaType, label: binding.label, role: binding.role, ...(binding.sourceChecksum ? { source_checksum: binding.sourceChecksum } : {}) })), workflow_controls: input.workflowControls ?? defaultH3WorkflowControls(), provider_id: input.providerId, model_id: input.modelId, h3_guide_revision_id: input.guideRevisionId, idempotency_key: input.idempotencyKey ?? idempotency("h3-job") }) });
      const job = mapJob(raw, input.kind);
      jobs.set(job.id, job);
      return job;
    },
    async getJob(jobId) { const job = mapJob(await request<unknown>(`/api/v1/h3/jobs/${encodeURIComponent(jobId)}`), jobs.get(jobId)?.kind); jobs.set(job.id, job); return job; },
    async cancelJob(jobId, input) { const job = mapJob(await request<unknown>(`/api/v1/h3/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE", body: JSON.stringify({ idempotency_key: input?.idempotencyKey ?? idempotency("h3-cancel") }) }), jobs.get(jobId)?.kind); jobs.set(job.id, job); return job; },
    async getPlan(planId) { const plan = mapPlan(await request<unknown>(`/api/v1/h3/plans/${encodeURIComponent(planId)}`), plans.get(planId)?.kind); plans.set(plan.id, plan); return plan; },
    async listPlansForArtifact(promptDraftId) { const raw = await request<unknown>(`/api/v1/h3/plans?prompt_draft_id=${encodeURIComponent(promptDraftId)}`); const items = readArray(jsonRecord(raw).items ?? raw).map((item) => mapPlan(item)); items.forEach((item) => plans.set(item.id, item)); return items; },
    async previewPlan(planId, input) { const preview = mapPreview(await request<unknown>(`/api/v1/h3/plans/${encodeURIComponent(planId)}/preview`, { method: "POST", body: JSON.stringify({ idempotency_key: input?.idempotencyKey ?? idempotency("h3-preview") }) }), planId); previews.set(preview.id, preview); return preview; },
    async getLatestPreview(planId) {
      try {
        const preview = mapPreview(await request<unknown>(`/api/v1/h3/plans/${encodeURIComponent(planId)}/preview`), planId);
        previews.set(preview.id, preview);
        return preview;
      } catch (error: unknown) {
        if (error instanceof StudioApiError && error.status === 404) return undefined;
        throw error;
      }
    },
    async validatePreview(previewId, input) {
      const body = {
        ...(input?.content ? { content: input.content } : {}),
        ...(input?.expectedPlanChecksum ? { expected_plan_checksum: input.expectedPlanChecksum } : {}),
        idempotency_key: input?.idempotencyKey ?? idempotency("h3-validation"),
      };
      return mapValidation(await request<unknown>(`/api/v1/h3/previews/${encodeURIComponent(previewId)}/validate`, { method: "POST", body: JSON.stringify(body) }), previewId);
    },
    async createRevision(input) { const body = { exact_output: input.exactOutput, ...(input.content ? { content: input.content } : {}), ...(input.expectedPlanChecksum ? { expected_plan_checksum: input.expectedPlanChecksum } : {}), idempotency_key: input.idempotencyKey ?? idempotency("h3-revision") }; const revision = mapRevision(await request<unknown>(`/api/v1/h3/previews/${encodeURIComponent(input.previewId)}/revisions`, { method: "POST", body: JSON.stringify(body) })); return revision; },
    async applyRevision(input) { const application = mapApplication(await request<unknown>(`/api/v1/h3/revisions/${encodeURIComponent(input.revisionId)}/apply`, { method: "POST", body: JSON.stringify({ workflow_selector_id: input.workflowSelectorId, idempotency_key: input.idempotencyKey ?? idempotency("h3-application") }) })); applications.set(application.id, application); return application; },
    async getApplication(applicationId) { const application = mapApplication(await request<unknown>(`/api/v1/h3/applications/${encodeURIComponent(applicationId)}`)); applications.set(application.id, application); return application; },
    async getApplicationForRun(runId, planId) {
      const run = jsonRecord(await request<unknown>(`/api/v1/jobs/${encodeURIComponent(runId)}`));
      const applicationId = readString(run.h3_application_id);
      if (run.job_id !== runId || run.status !== "succeeded" || run.h3_plan_id !== planId || !/^h3a_[A-Za-z0-9_-]{8,160}$/.test(applicationId)) return undefined;
      const application = mapApplication(await request<unknown>(`/api/v1/h3/applications/${encodeURIComponent(applicationId)}`));
      if (application.id !== applicationId || application.runId !== runId || application.workspaceId !== run.workspace_id || application.projectId !== run.project_id || application.status !== "confirmed") return undefined;
      return application;
    },
    async confirmApplication(applicationId, proposalChecksum, input) { const current = applications.get(applicationId); const application = mapApplication(await request<unknown>(`/api/v1/h3/applications/${encodeURIComponent(applicationId)}/confirm`, { method: "POST", body: JSON.stringify({ proposal_checksum: current?.proposalChecksum ?? proposalChecksum, idempotency_key: input?.idempotencyKey ?? idempotency("h3-confirm") }) })); applications.set(application.id, application); return application; },
    async listHistory() { const raw = await request<unknown>("/api/v1/h3/history?limit=50"); return readArray(jsonRecord(raw).items ?? raw).map(mapRevision); },
    async reuseRevision(revisionId, input) { const raw = await request<unknown>(`/api/v1/h3/revisions/${encodeURIComponent(revisionId)}/reuse`, { method: "POST", body: JSON.stringify({ ...(input?.providerId ? { provider_id: input.providerId } : {}), ...(input?.modelId ? { model_id: input.modelId } : {}), idempotency_key: input?.idempotencyKey ?? idempotency("h3-reuse") }) }); const job = mapJob(raw); jobs.set(job.id, job); return job; },
    async extendRun(runId, input) {
      const application = mapApplication(await request<unknown>(`/api/v1/h3/runs/${encodeURIComponent(runId)}/extend`, {
        method: "POST",
        body: JSON.stringify({
          workflow_selector_id: input.workflowSelectorId,
          as_reference: input.asReference ?? false,
          ...(input.workflowControls ? { workflow_controls: input.workflowControls } : {}),
          idempotency_key: input.idempotencyKey ?? idempotency("h3-extend"),
        }),
      }));
      applications.set(application.id, application);
      return application;
    },
    async getContinuationChain(runId) {
      const raw = await request<unknown>(`/api/v1/h3/runs/${encodeURIComponent(runId)}/continuation-chain`);
      return readArray(jsonRecord(raw).items).map((item) => {
        const value = jsonRecord(item);
        return {
          runId: readString(value.run_id),
          outputVersionId: readString(value.output_version_id) || undefined,
          assetId: readString(value.asset_id) || undefined,
          continuationIndex: readNumber(value.continuation_index, 0),
          label: readString(value.label) || undefined,
          status: readString(value.status) || undefined,
        };
      });
    },
    async getDirectorDraft() {
      await ensureScope();
      return mapDirectorDraft(await request<unknown>("/api/v1/h3/director-draft"));
    },
    async saveDirectorDraft(draft, draftId) {
      const scope = await ensureScope();
      const raw = await request<unknown>("/api/v1/h3/director-draft", { method: "PUT", body: JSON.stringify({ workspace_id: scope.workspaceId, project_id: scope.projectId, ...(draftId ? { draft_id: draftId } : {}), draft: serializeDirectorDraft(draft) }) });
      const mapped = mapDirectorDraft(raw);
      if (!mapped) throw new Error("H3 Director draft response is unavailable");
      return mapped;
    },
    async resetDirectorDraft() { await ensureScope(); await request<void>("/api/v1/h3/director-draft", { method: "DELETE" }); },
  };
}

interface ErrorEnvelope { error?: { request_id?: string; retryable?: boolean } }

const baseContent = (mode: H3BaseContent["mode"], request: string): H3BaseContent => ({ kind: "h3_base", mode, alignment_instruction: mode === "T2VA" ? null : mode === "I2VA" ? "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced." : mode === "FL2VA" ? "How the reference pictures align with the target video - Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 2) aligns with the 3.00-second mark of the target video." : "How the reference pictures align with the target video - <Picture 1> (from [Shot 1]) aligns with the 3.00-second mark of the target video.", integrated_multimodal_description: `[Shot 1] Camera slowly pans across ${request || "the scene"}; (S1) remains clear while the composition holds.`, overall_soundscape: "[Shot 1] (S1) is clear with natural room ambience and restrained sound effects.", non_diegetic_music: "[Shot 1] (S1) has no non-diegetic music." });
const referenceContent = (request: string, bindings: H3AssetBinding[] = []): H3ReferenceContent => {
  const mediaLabels = bindings.map((binding) => binding.label);
  const labels = ["<Subject 1>", ...mediaLabels].filter((label, index, all) => all.indexOf(label) === index) as H3ReferenceContent["subject_definitions"][number]["label"][];
  const labelText = labels.join(" ");
  const retentionText = labels.map((label) => `${label} ${label.startsWith("<Audio ") ? "fully_copy" : "fully_preserved"}.`).join(" ");
  return { kind: "h3_reference", section_order: ["subject_definitions", "summary", "retention_analysis", "detailed_description", "overall_soundscape", "non_diegetic_music"], subject_definitions: labels.map((label) => ({ label, description: label === "<Subject 1>" ? "A single subject with identity and visible attributes preserved." : `${label} is a bound reference with its visible or audible attributes preserved.` })), summary: `[reference generation] ${labelText} ${request || "moves with the reference intent."}`, retention_analysis: `${retentionText} Retention marker: preserve identity and defining attributes.`, detailed_description: `Cinematic live-action style. [Shot 1] Camera slowly pans across the reference as ${labelText} move; preserve timing and visible attributes. ${request}`, overall_soundscape: `[Shot 1] ${labelText} are clear with natural room ambience and restrained sound effects.`, non_diegetic_music: `[Shot 1] ${labelText} have no non-diegetic music.` };
};

function japanesePromptForContent(content: H3Content, changesJa: string[] = [], editInstructionJa?: string): string {
  const lines = ["MiniMax H3 動画プロンプト（日本語確認用）"];
  if (content.kind === "h3_base") {
    lines.push(`モード: ${content.mode}`);
    if (content.alignment_instruction) lines.push(`参照フレームの対応: ${content.alignment_instruction}`);
    lines.push(`シーン・被写体・行動・時系列・カメラ・構図・照明・演出: ${content.integrated_multimodal_description}`);
    lines.push(`音（環境音・効果音・台詞）: ${content.overall_soundscape}`);
    lines.push(`BGM／非ダイエジェティック音楽: ${content.non_diegetic_music}`);
  } else {
    lines.push("参照対象（ラベルはH3へそのまま渡す）:");
    content.subject_definitions.forEach((subject) => lines.push(`${subject.label}: ${subject.description}`));
    lines.push(`概要・意図: ${content.summary}`, `維持／変更する要素: ${content.retention_analysis}`, `詳細（ショット・時間・カメラ・動作・台詞）: ${content.detailed_description}`, `音（環境音・効果音・台詞）: ${content.overall_soundscape}`, `BGM／非ダイエジェティック音楽: ${content.non_diegetic_music}`);
  }
  if (changesJa.length) lines.push(`今回の変更概要: ${changesJa.join("／")}`);
  if (editInstructionJa) lines.push(`直近の日本語指示: ${editInstructionJa}`);
  return lines.join("\n\n");
}

function editFakeContent(content: H3Content, instruction: string): { content: H3Content; changesJa: string[] } {
  const changes: string[] = [];
  if (content.kind === "h3_base") {
    let description = content.integrated_multimodal_description;
    let soundscape = content.overall_soundscape;
    let music = content.non_diegetic_music;
    if (instruction.includes("カメラ") && /寄|近|アップ/.test(instruction)) { description += " The camera moves closer to the subject while preserving the existing composition and timing."; changes.push("カメラを人物へ寄せる"); }
    if (/遅|後半/.test(instruction) && /爆発|到着|最後/.test(instruction)) { description += " The specified final event begins later in the sequence; all earlier shots remain unchanged."; changes.push("終盤イベントの開始を遅らせる"); }
    if (instruction.includes("雨音") && /強|大き|増/.test(instruction)) { soundscape += " Rain sound is foregrounded and more prominent."; changes.push("雨音を強める"); }
    if (instruction.includes("BGM") && /いらない|なし|無く|消/.test(instruction)) { music = "No non-diegetic music."; changes.push("BGMを削除する"); }
    if (/笑顔|笑って|振り返/.test(instruction)) { description += " At the end, the subject turns toward the camera and smiles."; changes.push("最後に人物が振り返って笑顔になる"); }
    if (!changes.length) { description += " The existing scene, timing, camera, soundscape, dialogue, music, and reference bindings remain unchanged while the requested director edit is applied."; changes.push("指定された部分だけを変更し、その他の要素を維持する"); }
    return { content: { ...content, integrated_multimodal_description: description, overall_soundscape: soundscape, non_diegetic_music: music }, changesJa: changes };
  }
  let detail = content.detailed_description;
  let soundscape = content.overall_soundscape;
  let music = content.non_diegetic_music;
  if (instruction.includes("カメラ") && /寄|近|アップ/.test(instruction)) { detail += " The camera pushes closer to the subject while preserving the established reference identity and timing."; changes.push("カメラを人物へ寄せる"); }
  if (/遅|後半/.test(instruction)) { detail += " The requested late action is delayed; all preceding shots remain unchanged."; changes.push("指定された終盤アクションを遅らせる"); }
  if (instruction.includes("雨音") && /強|大き|増/.test(instruction)) { soundscape += " Rain sound is foregrounded and more prominent."; changes.push("雨音を強める"); }
  if (instruction.includes("BGM") && /いらない|なし|無く|消/.test(instruction)) { music = "No non-diegetic music."; changes.push("BGMを削除する"); }
  if (/笑顔|笑って|振り返/.test(instruction)) { detail += " At the end, the subject turns toward the camera and smiles."; changes.push("最後に人物が振り返って笑顔になる"); }
  if (!changes.length) { detail += " The existing reference labels, identity, timing, camera, soundscape, dialogue, and music remain unchanged while the requested director edit is applied."; changes.push("指定された部分だけを変更し、その他の要素を維持する"); }
  return { content: { ...content, detailed_description: detail, overall_soundscape: soundscape, non_diegetic_music: music }, changesJa: changes };
}

function promptPairForContent(content: H3Content, changesJa: string[] = [], editInstructionJa?: string): import("./h3Types").H3PromptPair {
  const englishPrompt = renderH3Content(content);
  return { japanesePrompt: japanesePromptForContent(content, changesJa, editInstructionJa), englishPrompt, changesJa, editInstructionJa, syncState: "synced" };
}
export function renderH3Content(content: H3Content): string {
  if (content.kind === "h3_base") {
    const lines = content.alignment_instruction ? [content.alignment_instruction] : [];
    lines.push(`integrated_multimodal_description: ${content.integrated_multimodal_description}`);
    lines.push(`overall_soundscape: ${content.overall_soundscape}`);
    lines.push(`non_diegetic_music: ${content.non_diegetic_music}`);
    return lines.join("\n\n");
  }
  const lines = ["subject_definitions:", ...content.subject_definitions.map((subject) => `${subject.label}: ${subject.description}`)];
  lines.push(`summary: ${content.summary}`);
  lines.push(`retention_analysis: ${content.retention_analysis}`);
  lines.push(`detailed_description: ${content.detailed_description}`);
  lines.push(`overall_soundscape: ${content.overall_soundscape}`);
  lines.push(`non_diegetic_music: ${content.non_diegetic_music}`);
  return lines.join("\n\n");
}
export function validateH3Content(content: H3Content, exactOutput: string): { errors: H3ValidationIssue[]; warnings: H3ValidationIssue[] } {
  const errors: H3ValidationIssue[] = [];
  const warnings: H3ValidationIssue[] = [];
  if (!exactOutput.trim()) errors.push({ code: "empty_output", field: "exact_output", message: "Exact plain-text output is required." });
  if (content.kind === "h3_base") {
    if (content.mode === "T2VA" && content.alignment_instruction) errors.push({ code: "t2va_alignment", field: "alignment_instruction", message: "T2VA does not use an alignment instruction." });
    if (content.mode !== "T2VA" && !content.alignment_instruction?.trim()) errors.push({ code: "alignment_required", field: "alignment_instruction", message: "This mode needs a frame alignment instruction." });
    const fields: Array<keyof Pick<H3BaseContent, "integrated_multimodal_description" | "overall_soundscape" | "non_diegetic_music">> = ["integrated_multimodal_description", "overall_soundscape", "non_diegetic_music"];
    fields.forEach((field) => { if (!content[field].trim()) errors.push({ code: "required_field", field, message: "This H3 field is required." }); });
  } else {
    if (!content.summary.toLowerCase().startsWith("[reference generation]")) errors.push({ code: "reference_prefix", field: "summary", message: "Summary must start with [reference generation]." });
    if (!content.subject_definitions.length) errors.push({ code: "subject_required", field: "subject_definitions", message: "Add at least one Subject marker." });
    if (!content.retention_analysis.includes("fully_preserved") && !content.retention_analysis.includes("partially_preserved") && !content.retention_analysis.includes("attribute_transfer") && !content.retention_analysis.includes("weak_reference")) warnings.push({ code: "retention_marker", field: "retention_analysis", message: "Add a retention marker for review clarity." });
    const fields: Array<keyof Pick<H3ReferenceContent, "detailed_description" | "overall_soundscape" | "non_diegetic_music">> = ["detailed_description", "overall_soundscape", "non_diegetic_music"];
    fields.forEach((field) => { if (!content[field].trim()) errors.push({ code: "required_field", field, message: "This H3 field is required." }); });
  }
  if (exactOutput.trim() && exactOutput !== renderH3Content(content)) errors.push({ code: "exact_output_mismatch", field: "exact_output", message: "Exact output must match the typed H3 fields; raw prompt edits are not accepted." });
  return { errors, warnings };
}

/** Deterministic fake used by H3 component tests and explicitly enabled local rehearsal. */
export function createFakeH3ApiClient(): H3ApiClient {
  let jobCounter = 1; let planCounter = 1; let previewCounter = 1; let revisionCounter = 1; let applicationCounter = 1;
  let directorDraftSnapshot: H3DirectorDraftSnapshot | undefined;
  const jobs = new Map<string, H3PlanJob>(); const plans = new Map<string, H3Plan>(); const previews = new Map<string, H3Preview>(); const revisions = new Map<string, H3Revision>(); const applications = new Map<string, H3Application>();
  const jobOperations = new Map<string, { digest: string; id: string }>();
  const previewOperations = new Map<string, { digest: string; id: string }>();
  const validationOperations = new Map<string, { digest: string; value: H3Validation }>();
  const revisionOperations = new Map<string, { digest: string; value: H3Revision }>();
  const applicationOperations = new Map<string, { digest: string; id: string }>();
  const confirmationOperations = new Map<string, { digest: string; value: H3Application }>();
  const cancelOperations = new Map<string, { digest: string; id: string }>();
  const reuseOperations = new Map<string, { digest: string; id: string }>();
  const guides: H3GuideRevision[] = [{ id: "h3g_fake_base_0001", kind: "base", version: 3, source: "MiniMax H3 official Base", checksum: "b".repeat(64), status: "active", retrievedAt: now(), createdAt: now() }, { id: "h3g_fake_reference_001", kind: "reference", version: 2, source: "MiniMax H3 official Reference", checksum: "c".repeat(64), status: "active", retrievedAt: now(), createdAt: now() }];
  const capabilities: AssistantCapability[] = [{ key: "h3-fake-provider", label: "H3 local simulation", providerId: "fake-h3-provider", enabled: false, verification: "fake", models: [{ id: "h3-planner", label: "H3 Planner", enabled: false, verification: "fake", capabilities: ["h3_base", "h3_reference"] }, { id: "h3-planner-precise", label: "H3 Planner Precise", enabled: false, verification: "fake", capabilities: ["h3_base", "h3_reference"] }], versionRefs: { purpose: "h3_base", few_shot_set: { version: 2, checksum: "d".repeat(64), label: "H3 examples v2" }, output_format: { version: 4, checksum: "e".repeat(64), label: "H3 plain-text v4" } } }, { key: "h3-verified-workflow", label: "H3 workflow", providerId: "fake-h3-provider", modelId: "h3-planner", enabled: false, verification: "fake" }];
  const makePlan = (input: H3CreateJobInput): H3Plan => { const kind = input.kind; const guide = guides.find((item) => item.id === input.guideRevisionId) ?? guides.find((item) => item.kind === kind)!; const previous = input.currentPlanId ? plans.get(input.currentPlanId) : undefined; const edit = previous && input.editInstructionJa ? editFakeContent(previous.content, input.editInstructionJa) : undefined; const content = edit?.content ?? (kind === "base" ? baseContent(input.mode ?? "T2VA", input.naturalRequest) : referenceContent(input.naturalRequest, input.assetBindings)); const changesJa = edit?.changesJa ?? []; const promptPair = promptPairForContent(content, changesJa, input.editInstructionJa); const plan: H3Plan = { id: previous?.id ?? `h3p_fake_${String(planCounter++).padStart(4, "0")}`, workspaceId: "wsp_fake_h3", projectId: "prj_fake_h3", providerId: input.providerId, modelId: input.modelId, guideRevisionId: guide.id, kind, mode: kind === "base" && content.kind === "h3_base" ? content.mode : undefined, status: "draft", naturalRequest: previous?.naturalRequest ?? input.naturalRequest, assetBindings: previous?.assetBindings ?? input.assetBindings, checksum: fixtureChecksum({ content, editInstructionJa: input.editInstructionJa }), content, promptPair, japanesePrompt: promptPair.japanesePrompt, englishPrompt: promptPair.englishPrompt, changeSummaryJa: changesJa, lastEditInstructionJa: input.editInstructionJa, promptSyncState: "synced", createdAt: previous?.createdAt ?? now(), updatedAt: now(), providerLabel: "H3 local simulation", modelLabel: "H3 Planner", guideLabel: `${guide.source} · v${guide.version}`, fewShotLabel: "H3 examples v2", fewShotChecksum: "d".repeat(64), outputFormatLabel: "H3 plain-text v4", outputFormatChecksum: "e".repeat(64), workflowControls: input.workflowControls ?? previous?.workflowControls ?? defaultH3WorkflowControls() }; plans.set(plan.id, plan); return plan; };
  const makePreview = (plan: H3Plan): H3Preview => { const preview: H3Preview = { id: `h3v_fake_${String(previewCounter++).padStart(4, "0")}`, planId: plan.id, workspaceId: plan.workspaceId, projectId: plan.projectId, kind: plan.kind, outputFormat: "plain_text", exactOutput: renderH3Content(plan.content), internalPlanChecksum: plan.checksum, guideRevisionId: plan.guideRevisionId, validationState: "pending", createdAt: now() }; previews.set(preview.id, preview); return preview; };
  const previewsByPlan = (planId: string): H3Preview | undefined => Array.from(previews.values()).filter((item) => item.planId === planId).pop();
  const requests = new Map<string, H3CreateJobInput>();
  const makeJob = (input: H3CreateJobInput): H3PlanJob => { const job: H3PlanJob = { id: `h3j_fake_${String(jobCounter++).padStart(4, "0")}`, workspaceId: "wsp_fake_h3", projectId: "prj_fake_h3", kind: input.kind, providerId: input.providerId, modelId: input.modelId, status: "queued", createdAt: now(), updatedAt: now(), label: `H3 ${input.kind === "base" ? "Base" : "Reference"} plan`, workflowControls: input.workflowControls ?? defaultH3WorkflowControls(), editInstructionJa: input.editInstructionJa, baseRevisionId: undefined }; jobs.set(job.id, job); requests.set(job.id, input); return job; };
  return {
    async getRuntime() {
      const verifiedSelectors: H3VerifiedSelectorOption[] = [
        { workflowSelectorId: "wsl_fake_h3_base", supportedPurposes: ["h3_base"], controlRegistry: { supportedControls: ["variation", "strength", "denoise", "seed", "reference_strength", "stage_settings", "h3_upscale"], pipelinePresetIds: [], modelIds: [], adapterIds: [], adapterOptions: [], stageControls: [{ stage: "composition", supportedControls: ["enabled", "strength", "denoise", "model"], modelIds: ["gmd_fake_h3_composition"], adapterIds: [] }, { stage: "repair", supportedControls: ["enabled", "strength", "adapter"], modelIds: [], adapterIds: ["wad_fake_h3_repair"] }] } },
        { workflowSelectorId: "wsl_fake_h3_reference", supportedPurposes: ["h3_reference"], controlRegistry: { supportedControls: ["variation", "strength", "denoise", "seed", "reference_strength", "stage_settings", "h3_upscale"], pipelinePresetIds: [], modelIds: [], adapterIds: [], adapterOptions: [], stageControls: [] } },
      ];
      return {
        workspaceId: "wsp_fake_h3",
        projectId: "prj_fake_h3",
        providerId: "fake-h3-provider",
        modelId: "h3-planner",
        selectorId: "wsl_fake_h3_base",
        verifiedSelectors,
        verification: "fake" as const,
        controlRegistry: verifiedSelectors[0].controlRegistry!,
      };
    },
    async getAssistantCapabilities() { return capabilities; },
    async listGuides() { return guides; },
    async createJob(input) { const key = input.idempotencyKey ?? createH3OperationToken("job"); const digest = fixtureChecksum(input); const previous = jobOperations.get(key); if (previous) { if (previous.digest !== digest) throw new Error("H3 job idempotency key was reused with different content"); return jobs.get(previous.id)!; } const job = makeJob({ ...input, idempotencyKey: key }); jobOperations.set(key, { digest, id: job.id }); return job; },
    async getJob(jobId) { const current = jobs.get(jobId); if (!current) throw new Error("H3 job is unavailable"); if (current.status === "queued") { const next = { ...current, status: "running" as const, updatedAt: now() }; jobs.set(jobId, next); return next; } if (current.status === "running") { const input = requests.get(jobId); const plan = makePlan(input ?? { kind: current.kind, naturalRequest: current.label, assetBindings: [], providerId: current.providerId, modelId: current.modelId, guideRevisionId: guides.find((guide) => guide.kind === current.kind)!.id }); const next = { ...current, status: "succeeded" as const, planId: plan.id, updatedAt: now() }; jobs.set(jobId, next); return next; } return current; },
    async cancelJob(jobId, input) { const key = input?.idempotencyKey ?? createH3OperationToken("cancel"); const digest = fixtureChecksum({ jobId }); const previous = cancelOperations.get(key); if (previous) { if (previous.digest !== digest) throw new Error("H3 cancel idempotency key was reused with different job"); return jobs.get(previous.id)!; } const current = jobs.get(jobId); if (!current) throw new Error("H3 job is unavailable"); const next = { ...current, status: "cancelled" as const, updatedAt: now() }; jobs.set(jobId, next); cancelOperations.set(key, { digest, id: jobId }); return next; },
    async getPlan(planId) { const plan = plans.get(planId); if (!plan) throw new Error("H3 plan is unavailable"); return plan; },
    async previewPlan(planId, input) { const plan = plans.get(planId); if (!plan) throw new Error("H3 plan is unavailable"); const key = input?.idempotencyKey ?? createH3OperationToken("preview"); const digest = fixtureChecksum({ planId }); const previous = previewOperations.get(key); if (previous) { if (previous.digest !== digest) throw new Error("H3 preview idempotency key was reused with another plan"); return previews.get(previous.id)!; } const preview = makePreview(plan); previewOperations.set(key, { digest, id: preview.id }); return preview; },
    async getLatestPreview(planId) { const plan = plans.get(planId); if (!plan) throw new Error("H3 plan is unavailable"); return previewsByPlan(plan.id); },
    async validatePreview(previewId, input) {
      const preview = previews.get(previewId);
      if (!preview) throw new Error("H3 preview is unavailable");
      const key = input?.idempotencyKey ?? createH3OperationToken("validation");
      const digest = fixtureChecksum({ previewId, content: input?.content, expectedPlanChecksum: input?.expectedPlanChecksum });
      const previous = validationOperations.get(key);
      if (previous) { if (previous.digest !== digest) throw new Error("H3 validation idempotency key was reused with different content"); return previous.value; }
      const plan = plans.get(preview.planId)!;
      if (input?.expectedPlanChecksum && input.expectedPlanChecksum !== plan.checksum) throw new Error("H3 plan changed on the server; reload before continuing.");
      const content = input?.content ?? plan.content;
      const issues = validateH3Content(content, renderH3Content(content));
      const nextChecksum = input?.content ? fixtureChecksum(content) : plan.checksum;
      const next = { id: `h3c_fake_${previewId}`, previewId, valid: issues.errors.length === 0, errors: issues.errors, warnings: issues.warnings, validatedPlanChecksum: nextChecksum, internalPlanChecksum: nextChecksum, guideRevisionId: plan.guideRevisionId, validatorVersion: "fake-h3-validator", validatedAt: now() };
      validationOperations.set(key, { digest, value: next });
      previews.set(previewId, { ...preview, exactOutput: renderH3Content(content), internalPlanChecksum: nextChecksum, validationState: next.valid ? "valid" : "invalid" });
      if (next.valid && input?.content) plans.set(plan.id, { ...plan, content, checksum: nextChecksum, status: "validated", updatedAt: now() });
      return next;
    },
    async createRevision(input) {
      const preview = previews.get(input.previewId);
      if (!preview) throw new Error("H3 preview is unavailable");
      const key = input.idempotencyKey ?? createH3OperationToken("revision");
      const digest = fixtureChecksum({ previewId: input.previewId, exactOutput: input.exactOutput, content: input.content, expectedPlanChecksum: input.expectedPlanChecksum });
      const previous = revisionOperations.get(key);
      if (previous) { if (previous.digest !== digest) throw new Error("H3 revision idempotency key was reused with different content"); return previous.value; }
      const plan = plans.get(preview.planId)!;
      if (input.expectedPlanChecksum && input.expectedPlanChecksum !== plan.checksum) throw new Error("H3 plan changed on the server; reload before continuing.");
      const content = input.content ?? plan.content;
      const issues = validateH3Content(content, input.exactOutput);
      if (issues.errors.length) throw new Error(issues.errors[0].message);
      const revisionNumber = revisionCounter++;
      const checksum = input.content ? fixtureChecksum(content) : plan.checksum;
      const promptPair = promptPairForContent(content, plan.changeSummaryJa ?? [], plan.lastEditInstructionJa);
      const revision: H3Revision = { id: `h3r_fake_${String(revisionNumber).padStart(4, "0")}`, planId: plan.id, previewId: preview.id, workspaceId: plan.workspaceId, projectId: plan.projectId, revision: revisionNumber, kind: plan.kind, outputFormat: "plain_text", exactOutput: input.exactOutput, outputChecksum: fixtureChecksum(input.exactOutput), internalPlanChecksum: checksum, providerId: plan.providerId, modelId: plan.modelId, guideRevisionId: plan.guideRevisionId, immutable: true, createdAt: now(), providerLabel: plan.providerLabel, modelLabel: plan.modelLabel, promptPair, japanesePrompt: promptPair.japanesePrompt, englishPrompt: promptPair.englishPrompt, changeSummaryJa: plan.changeSummaryJa ?? [], editInstructionJa: plan.lastEditInstructionJa, promptSyncState: "synced" };
      revisions.set(revision.id, revision);
      plans.set(plan.id, { ...plan, content, checksum, status: "validated", promptPair, japanesePrompt: promptPair.japanesePrompt, englishPrompt: promptPair.englishPrompt, promptSyncState: "synced", updatedAt: now() });
      revisionOperations.set(key, { digest, value: revision });
      return revision;
    },
    async applyRevision(input) {
      const revision = revisions.get(input.revisionId);
      if (!revision) throw new Error("H3 revision is unavailable");
      const key = input.idempotencyKey ?? createH3OperationToken("application");
      const digest = fixtureChecksum({ revisionId: input.revisionId, workflowSelectorId: input.workflowSelectorId });
      const previous = applicationOperations.get(key);
      if (previous) { if (previous.digest !== digest) throw new Error("H3 application idempotency key was reused with another revision"); return applications.get(previous.id)!; }
      const sequence = applicationCounter++;
      const sourcePlan = plans.get(revision.planId);
      const referenceBindings = Object.fromEntries((sourcePlan?.assetBindings ?? []).map((binding) => [binding.label, "Bound source asset"]));
      const application: H3Application = { id: `h3a_fake_${String(sequence).padStart(4, "0")}`, revisionId: revision.id, workspaceId: revision.workspaceId, projectId: revision.projectId, workflowSelectorId: input.workflowSelectorId, workflowProposalId: `wfp_fake_h3_${String(sequence).padStart(4, "0")}`, status: "awaiting_confirmation", createdAt: now(), proposalChecksum: "9".repeat(64), semanticDiff: { keep: ["typed H3 guide", "reference roles"], change: ["motion", "camera"] }, namedInputs: { prompt: "typed H3 output" }, referenceBindings, workflowControls: sourcePlan?.workflowControls ?? defaultH3WorkflowControls() };
      applications.set(application.id, application);
      applicationOperations.set(key, { digest, id: application.id });
      return application;
    },
    async getApplication(applicationId) { const application = applications.get(applicationId); if (!application) throw new Error("H3 application is unavailable"); return application; },
    async confirmApplication(applicationId, _proposalChecksum, input) { const application = applications.get(applicationId); if (!application) throw new Error("H3 application is unavailable"); const key = input?.idempotencyKey ?? createH3OperationToken("confirm"); const digest = fixtureChecksum({ applicationId, proposalChecksum: _proposalChecksum }); const previous = confirmationOperations.get(key); if (previous) { if (previous.digest !== digest) throw new Error("H3 confirmation idempotency key was reused with different proposal"); return previous.value; } const next = { ...application, status: "confirmed" as const, runId: `run_fake_h3_${String(applicationCounter).padStart(4, "0")}`, confirmedAt: now() }; applications.set(applicationId, next); confirmationOperations.set(key, { digest, value: next }); return next; },
    async listHistory() { return Array.from(revisions.values()); },
    async reuseRevision(revisionId, input) { const source = revisions.get(revisionId); if (!source) throw new Error("H3 revision is unavailable"); const sourcePlan = plans.get(source.planId); const key = input?.idempotencyKey ?? createH3OperationToken("reuse"); const request = { revisionId, providerId: input?.providerId ?? source.providerId, modelId: input?.modelId ?? source.modelId }; const digest = fixtureChecksum(request); const previous = reuseOperations.get(key); if (previous) { if (previous.digest !== digest) throw new Error("H3 reuse idempotency key was reused with different revision"); return jobs.get(previous.id)!; } const job = makeJob({ kind: source.kind, mode: sourcePlan?.mode, naturalRequest: sourcePlan?.naturalRequest ?? source.exactOutput, assetBindings: sourcePlan?.assetBindings ?? [], providerId: request.providerId, modelId: request.modelId, guideRevisionId: source.guideRevisionId, idempotencyKey: key }); reuseOperations.set(key, { digest, id: job.id }); return job; },
    async extendRun(runId, input) {
      const sequence = applicationCounter++;
      const application: H3Application = {
        id: `h3a_fake_extend_${String(sequence).padStart(4, "0")}`,
        revisionId: `h3r_fake_extend_${String(sequence).padStart(4, "0")}`,
        workspaceId: "wsp_fake_h3",
        projectId: "prj_fake_h3",
        workflowSelectorId: input.workflowSelectorId,
        workflowProposalId: `wfp_fake_extend_${String(sequence).padStart(4, "0")}`,
        status: "awaiting_confirmation",
        createdAt: now(),
        proposalChecksum: "8".repeat(64),
        semanticDiff: { keep: ["reference roles"], change: input.asReference ? ["reference"] : ["continuation"] },
        namedInputs: { prompt: input.asReference ? "[reference generation] Continue with source video." : "[video continuation] Continue the scene." },
        referenceBindings: { video_1: runId },
        assetBindings: [{ sourceType: "output_version", sourceId: "outv_fake_extend_0001", mediaType: "video", label: "<Video 1>", role: "reference", sourceChecksum: "a".repeat(64) }],
        workflowControls: input.workflowControls ?? defaultH3WorkflowControls(),
      };
      applications.set(application.id, application);
      return application;
    },
    async getContinuationChain(runId) {
      return [
        { runId: "run_fake_original", continuationIndex: 0, label: "original", status: "succeeded" },
        { runId, continuationIndex: 1, label: "continuation_1", status: "succeeded" },
      ];
    },
    async getDirectorDraft() { return directorDraftSnapshot; },
    async saveDirectorDraft(draft, draftId) {
      const nowValue = now();
      const id = directorDraftSnapshot?.id ?? draftId ?? `h3d_fake_${String(Date.now())}`;
      directorDraftSnapshot = { id, workspaceId: "wsp_fake_h3", projectId: "prj_fake_h3", schemaVersion: 1, checksum: fixtureChecksum(draft), draft: { ...draft, draftId: id }, createdAt: directorDraftSnapshot?.createdAt ?? nowValue, updatedAt: nowValue, storage: "memory_fixture" };
      return directorDraftSnapshot;
    },
    async resetDirectorDraft() { directorDraftSnapshot = undefined; },
  };
}

export function h3DisplayHash(value: string): string { return displayHash(value); }
