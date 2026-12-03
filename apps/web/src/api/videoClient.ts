import { StudioApiError } from "./client";
import type { AuthTransport } from "./auth";
import { readSavedMaterialBindings } from "../materialBindings";
import type {
  VideoAdapterOption,
  VideoApiClient,
  VideoAssetBinding,
  VideoAssetUploadResult,
  VideoCapabilities,
  VideoCapability,
  VideoInputRole,
  VideoJob,
  VideoJobStatus,
  VideoH3LoraSelection,
  VideoModelOption,
  VideoOutput,
  VideoPlan,
  VideoPlanInput,
  VideoReusePlanInput,
  VideoPlanStatus,
  VideoPreview,
  VideoPresetOption,
  VideoProfile,
  VideoPromptContextRef,
  VideoPromptProvenance,
  VideoPromptRawOutputRef,
  VideoSettings,
  VideoStageSetting,
  VideoVerification,
  VideoWorkflowOption,
  VideoApplication,
  VideoLocalLoraSelection,
} from "./videoTypes";
import { parseVideoPostProcessSettings } from "./videoPostprocess";
import { createHttpH3LoraPresetClient } from "./h3LoraPresetClient";
import type { H3LoraPresetClient } from "./h3LoraPresetClient";

export interface VideoApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
  workspaceId?: string;
  projectId?: string;
  /** Optional test/host override; HTTP clients otherwise create one using the same auth transport. */
  h3LoraPresets?: H3LoraPresetClient;
}

type JsonRecord = Record<string, unknown>;

const now = () => new Date().toISOString();
const record = (value: unknown): JsonRecord => value && typeof value === "object" ? value as JsonRecord : {};
const array = (value: unknown): unknown[] => Array.isArray(value) ? value : [];
const stringValue = (value: unknown, fallback = "") => typeof value === "string" ? value : fallback;
const scalarRecord = (value: unknown): Record<string, string | number | boolean> => Object.fromEntries(Object.entries(record(value)).filter(([, item]) => (typeof item === "string" && item.length <= 1024) || (typeof item === "number" && Number.isFinite(item)) || typeof item === "boolean")) as Record<string, string | number | boolean>;
const opaqueTransportId = /^(?:wsp|prj|llp|lmd|wsl|wfv|rpf|gmd|wad|pip|vpf|vcap|vpl|vpv|vapp|vjob|vout)_[A-Za-z0-9_-]+$/;
const displayValue = (value: unknown, fallback = "") => { const text = stringValue(value); if (text && !opaqueTransportId.test(text)) return text; const defaultText = stringValue(fallback); return defaultText && !opaqueTransportId.test(defaultText) ? defaultText : ""; };
const numberValue = (value: unknown, fallback = 0) => typeof value === "number" && Number.isFinite(value) ? value : fallback;
const boolValue = (value: unknown, fallback = false) => typeof value === "boolean" ? value : fallback;
const nullableNumber = (value: unknown): number | null => typeof value === "number" && Number.isFinite(value) ? value : null;
const verification = (value: unknown): VideoVerification => value === "verified" || value === "configured" || value === "fake" || value === "blocked" || value === "unverified" ? value : "unverified";
const idValue = (value: unknown, keys: string[], fallback: string) => { const entry = record(value); for (const key of keys) { const result = stringValue(entry[key]); if (result) return result; } return fallback; };
const isMediaKind = (value: unknown): value is "picture" | "video" | "audio" => value === "picture" || value === "video" || value === "audio";

function extractVersionRefs(raw: unknown, purpose = "video_prompt"): VideoCapabilities["versionRefs"] | undefined {
  const entries = Array.isArray(raw) ? raw.map(record) : [record(raw)];
  const selected = entries.find((entry) => !entry.purpose || entry.purpose === purpose) ?? entries[0];
  const system = record(selected?.system_instruction); const few = record(selected?.few_shot_set); const output = record(selected?.output_format);
  if (!stringValue(system.system_instruction_version_id) || !stringValue(few.few_shot_set_version_id) || !stringValue(output.output_format_version_id)) return undefined;
  if (!/^[a-f0-9]{64}$/.test(stringValue(system.checksum)) || !/^[a-f0-9]{64}$/.test(stringValue(few.checksum)) || !/^[a-f0-9]{64}$/.test(stringValue(output.checksum))) return undefined;
  return { system_instruction: { system_instruction_version_id: stringValue(system.system_instruction_version_id), version: numberValue(system.version, 1), checksum: stringValue(system.checksum) }, few_shot_set: { few_shot_set_version_id: stringValue(few.few_shot_set_version_id), version: numberValue(few.version, 1), checksum: stringValue(few.checksum) }, output_format: { output_format_version_id: stringValue(output.output_format_version_id), version: numberValue(output.version, 1), checksum: stringValue(output.checksum), purpose: "video_prompt" } };
}

function mapSetting(raw: unknown, fallbackKey: string): VideoStageSetting {
  const value = record(raw);
  const kind = value.kind === "number" || value.type === "number" ? "number" : value.kind === "boolean" || value.type === "boolean" ? "boolean" : value.kind === "select" || value.type === "select" ? "select" : "text";
  const rawValue = value.value;
  const settingValue: string | number | boolean = kind === "number" ? numberValue(rawValue) : kind === "boolean" ? boolValue(rawValue) : stringValue(rawValue);
  return {
    key: stringValue(value.key ?? value.name, fallbackKey),
    label: stringValue(value.label, stringValue(value.key ?? value.name, fallbackKey)),
    value: settingValue,
    kind,
    options: array(value.options).map((item) => { const option = record(item); return { value: stringValue(option.value), label: stringValue(option.label, stringValue(option.value)) }; }).filter((item) => item.value),
    min: typeof value.min === "number" ? value.min : undefined,
    max: typeof value.max === "number" ? value.max : undefined,
    step: typeof value.step === "number" ? value.step : undefined,
  };
}

function mapStages(raw: unknown): Array<{ key: string; label: string; settings: VideoStageSetting[] }> {
  return array(raw).map((item, index) => {
    const stage = record(item);
    const nested = array(stage.settings ?? stage.parameters);
    const settings = nested.length ? nested.map((setting, settingIndex) => mapSetting(setting, `setting_${settingIndex + 1}`)) : [
      { key: "enabled", label: "Enabled", value: boolValue(stage.enabled, true), kind: "boolean" as const },
      { key: "strength", label: "Strength", value: numberValue(stage.strength, 0.65), kind: "number" as const, min: 0, max: 1, step: 0.05 },
      { key: "denoise", label: "Denoise", value: numberValue(stage.denoise, 0.35), kind: "number" as const, min: 0, max: 1, step: 0.05 },
      { key: "seed", label: "Seed", value: numberValue(stage.seed, 42), kind: "number" as const },
    ];
    return { key: stringValue(stage.key ?? stage.stage_id ?? stage.stageId ?? stage.stage, `stage_${index + 1}`), label: stringValue(stage.label, stringValue(stage.stage, `Stage ${index + 1}`)), settings };
  });
}

function mapLocalSamplingControls(raw: unknown): VideoProfile["localSamplingControls"] | undefined {
  const cfg = record(record(raw).cfg);
  const rawValues = cfg.values;
  if (!Array.isArray(rawValues)) return undefined;
  const values = rawValues.filter((item): item is number => typeof item === "number" && Number.isFinite(item));
  const defaultValue = cfg.default;
  if (values.length !== rawValues.length || values.length === 0 || typeof defaultValue !== "number" || !Number.isFinite(defaultValue)) return undefined;
  const uniqueValues = Array.from(new Set(values));
  if (!uniqueValues.includes(defaultValue)) return undefined;
  return { cfg: { default: defaultValue, values: uniqueValues } };
}

function mediaKind(value: unknown, mime = ""): "picture" | "video" | "audio" {
  if (value === "picture" || value === "image") return "picture";
  if (value === "video") return "video";
  if (value === "audio") return "audio";
  if (mime.toLowerCase().startsWith("video/")) return "video";
  if (mime.toLowerCase().startsWith("audio/")) return "audio";
  return "picture";
}

function mapInputRoles(raw: unknown): VideoInputRole[] {
  const roles: VideoInputRole[] = [];
  const rows: unknown[] = Array.isArray(raw)
    ? raw
    : raw && typeof raw === "object"
      ? Object.entries(raw as Record<string, unknown>).map(([role, value]) => value && typeof value === "object" && !Array.isArray(value) ? { ...(value as Record<string, unknown>), role } : { role, enabled: value !== false, verification: "verified" })
      : [];
  rows.forEach((item, index) => {
    const value = typeof item === "string" ? { role: item, enabled: true, verification: "verified" } : record(item);
    const role = stringValue(value.role ?? value.key ?? value.id);
    if (!role) return;
    // A role declaration already comes from the verified workflow catalog;
    // older responses omitted a per-role verification field. Treat that
    // legacy omission as verified while preserving explicit blocked/fake
    // evidence from newer registries.
    const base = optionBase({ ...value, verification: value.verification ?? "verified" }, `input_role_${index + 1}`);
    const knownMedia: Record<string, "picture" | "video" | "audio"> = { first_frame: "picture", last_frame: "picture", reference_picture: "picture", reference_video: "video", reference_audio: "audio" };
    const explicitMedia = value.media ?? value.media_kind ?? value.media_type ?? value.kind;
    const explicitMediaKind = explicitMedia === "picture" || explicitMedia === "image" ? "picture" : explicitMedia === "video" ? "video" : explicitMedia === "audio" ? "audio" : undefined;
    const numberedMedia = /^reference_(picture|video|audio)_\d+$/.exec(role)?.[1] as "picture" | "video" | "audio" | undefined;
    const inferredMedia = knownMedia[role] ?? numberedMedia;
    if (!explicitMediaKind && !inferredMedia) return;
    roles.push({
      role,
      label: displayValue(value.label, role.replaceAll("_", " ")),
      media: explicitMediaKind ?? inferredMedia,
      required: typeof value.required === "boolean" ? value.required : undefined,
      enabled: base.enabled,
      verification: base.verification,
      capability: stringValue(value.capability) || undefined,
    });
  });
  return roles;
}

function mapProfileRolesFromSupported(
  raw: unknown,
  requiredRoles: string[],
  mode: string | undefined,
  nativeH3: boolean,
  allowModeFallback: boolean,
): VideoInputRole[] {
  const modeRequired = requiredRoles.length ? requiredRoles : allowModeFallback && nativeH3 && mode === "FL2VA" ? ["first_frame", "last_frame"] : allowModeFallback && nativeH3 && mode === "L2VA" ? ["last_frame"] : allowModeFallback && nativeH3 && mode === "I2VA" ? ["first_frame"] : [];
  const required = new Set(modeRequired);
  const mediaByRole: Record<string, "picture" | "video" | "audio"> = {
    first_frame: "picture",
    last_frame: "picture",
    reference_picture: "picture",
    reference_video: "video",
    reference_audio: "audio",
  };
  const rows = array(raw).flatMap((item) => {
    const value = typeof item === "string" ? { role: item } : record(item);
    const role = stringValue(value.role ?? value.value ?? value.id);
    const media = stringValue(value.media ?? value.media_type ?? value.mediaType) || mediaByRole[role] || /^reference_(picture|video|audio)_\d+$/.exec(role)?.[1];
    if (!role || !media) return [];
    return [{ ...value, role, media, required: value.required === true || required.has(role) }];
  });
  return mapInputRoles(rows);
}

function mapCapability(raw: unknown, index: number): VideoCapability {
  const value = record(raw);
  const evidence = record(value.evidence);
  const state = verification(value.verification ?? value.verification_status ?? value.status ?? evidence.verification ?? (value.kind === "fake" ? "fake" : "unverified"));
  const supportedBindingRoles = array(value.supported_binding_roles ?? value.supportedBindingRoles ?? evidence.supported_binding_roles ?? evidence.supportedBindingRoles)
    .map((item) => {
      if (typeof item === "string") return item;
      const role = stringValue(record(item).role ?? record(item).value ?? record(item).id);
      return role ? { role, ...(stringValue(record(item).media ?? record(item).media_type ?? record(item).mediaType) ? { media: stringValue(record(item).media ?? record(item).media_type ?? record(item).mediaType) } : {}), ...(typeof record(item).enabled === "boolean" ? { enabled: Boolean(record(item).enabled) } : {}), ...(record(item).verification !== undefined ? { verification: verification(record(item).verification) } : {}) } : undefined;
    })
    .filter((item): item is NonNullable<typeof item> => Boolean(item));
  const inputRoles = mapInputRoles(value.input_roles ?? value.inputRoles ?? evidence.input_roles ?? evidence.inputRoles);
  const requiredBindingRoles = array(value.required_binding_roles ?? value.requiredBindingRoles ?? evidence.required_binding_roles ?? evidence.requiredBindingRoles)
    .filter((item): item is string => typeof item === "string" && Boolean(item));
  return {
    key: stringValue(value.video_capability_id ?? value.key ?? value.id ?? value.capability_id, `video_capability_${index + 1}`),
    name: stringValue(value.name ?? value.capability ?? value.kind) || undefined,
    label: displayValue(value.label, "Video capability"),
    enabled: value.server_issued === false ? false : boolValue(value.enabled, state === "verified"),
    verification: state,
    mode: stringValue(value.mode ?? value.video_mode ?? value.h3_mode ?? value.h3Mode ?? evidence.mode ?? evidence.video_mode ?? evidence.h3_mode) || undefined,
    ...(typeof value.native_h3 === "boolean" || typeof value.nativeH3 === "boolean" || typeof evidence.native_h3 === "boolean" ? { nativeH3: boolValue(value.native_h3 ?? value.nativeH3 ?? evidence.native_h3) } : {}),
    ...(supportedBindingRoles.length ? { supportedBindingRoles } : {}),
    ...(inputRoles.length ? { inputRoles } : {}),
    ...(requiredBindingRoles.length ? { requiredBindingRoles } : {}),
    evidence: stringValue(value.evidence_text ?? evidence.source ?? value.evidence),
    providerId: stringValue(value.provider_id ?? value.providerId) || undefined,
    modelId: stringValue(value.model_id ?? value.modelId) || undefined,
    adapterId: stringValue(value.adapter_id ?? value.adapterId) || undefined,
    capabilities: array(value.capabilities).filter((entry): entry is string => typeof entry === "string"),
  };
}

function optionBase(raw: unknown, fallback: string): { value: string; label: string; enabled: boolean; verification: VideoVerification } {
  const value = record(raw);
  const state = verification(value.verification ?? value.verification_status ?? value.status);
  return { value: stringValue(value.value ?? value.id ?? value.video_profile_id ?? value.video_capability_id ?? value.selector_id ?? value.workflow_selector_id, fallback), label: displayValue(value.label, fallback), enabled: value.server_issued === false ? false : boolValue(value.enabled, state === "verified"), verification: state };
}

function mapCapabilities(raw: unknown): VideoCapabilities {
  const value = record(raw);
  const source = array(value.capabilities ?? raw);
  const workflows: VideoWorkflowOption[] = array(value.workflows ?? value.workflow_selectors).map((item, index) => ({ ...optionBase(item, `workflow_${index + 1}`), capability: stringValue(record(item).capability), versionLabel: stringValue(record(item).version_label ?? record(item).version) || undefined, workflowVersionId: stringValue(record(item).workflow_version_id ?? record(item).workflowVersionId) || undefined, renderProfileId: stringValue(record(item).render_profile_id ?? record(item).renderProfileId) || undefined }));
  const models: VideoModelOption[] = array(value.models).map((item, index) => ({ ...optionBase(item, `model_${index + 1}`), provider: stringValue(record(item).provider ?? record(item).provider_id) || undefined }));
  const adapters: VideoAdapterOption[] = array(value.adapters).map((item, index) => optionBase(item, `adapter_${index + 1}`));
  const presets: VideoPresetOption[] = array(value.presets ?? value.pipeline_presets).map((item, index) => ({ ...optionBase(item, `preset_${index + 1}`), description: stringValue(record(item).description) || undefined }));
  const refs = extractVersionRefs(value.version_refs ?? value.versionRefs ?? record(source[0]).version_refs);
  // Older registry projections publish the accepted role list on each
  // capability as ``supported_binding_roles``. Promote that evidence into
  // the same typed role list used by newer ``input_roles`` responses so
  // drag/drop defaults remain capability-driven across a rolling deploy.
  const declaredRoles = value.input_roles ?? value.inputRoles ?? value.roles;
  const capabilityRoles = source.flatMap((item) => {
    const entry = record(item);
    const supported = entry.supported_binding_roles ?? entry.supportedBindingRoles;
    const state = verification(entry.verification ?? entry.verification_status ?? entry.status ?? (entry.kind === "fake" ? "fake" : "unverified"));
    const enabled = entry.server_issued === false ? false : boolValue(entry.enabled, state === "verified" || state === "fake");
    return array(supported).map((role) => typeof role === "string" ? { role, enabled, verification: state } : role);
  });
  const inputRolesDeclared = declaredRoles !== undefined || source.some((item) => {
    const entry = record(item);
    return Object.prototype.hasOwnProperty.call(entry, "supported_binding_roles") || Object.prototype.hasOwnProperty.call(entry, "supportedBindingRoles");
  });
  const inputRoles = mapInputRoles(declaredRoles !== undefined ? declaredRoles : capabilityRoles);
  return {
    capabilities: source.map(mapCapability),
    workflows,
    models,
    adapters,
    presets,
    stages: mapStages(value.stages ?? value.stage_settings),
    inputRoles,
    inputRolesDeclared,
    versionRefs: refs,
    refreshedAt: stringValue(value.refreshed_at ?? value.refreshedAt, now()),
  };
}

/**
 * The video registry owns workflow/profile evidence, while assistant provider
 * records own the provider/model picker and immutable prompt assets.  Keep
 * both sources separate at the transport boundary, then expose one typed
 * facade so the Video workspace can switch providers without showing opaque
 * ids or relying on a second execution path.
 */
function mergeAssistantCapabilities(video: VideoCapabilities, raw: unknown): VideoCapabilities {
  const root = record(raw);
  const providers = array(root.providers ?? root.capabilities).map(record);
  if (!providers.length) return video;
  const providerCapabilities: VideoCapability[] = [];
  const assistantModels: VideoModelOption[] = [];
  let versionRefs = video.versionRefs;
  providers.forEach((provider, providerIndex) => {
    const evidence = record(provider.evidence);
    const state = verification(provider.verification ?? evidence.verification ?? (provider.kind === "fake" ? "fake" : "unverified"));
    const providerId = stringValue(provider.provider_id ?? provider.providerId ?? provider.key);
    if (!providerId) return;
    const configured = typeof provider.configured === "boolean" ? provider.configured : undefined;
    const available = typeof provider.available === "boolean" ? provider.available : undefined;
    const status = stringValue(provider.status) || undefined;
    const requiresExternalEgress = provider.requires_external_egress === true || provider.requiresExternalEgress === true;
    const supportsCostBudget = provider.supports_cost_budget === true || provider.supportsCostBudget === true;
    const defaultMaxCostMicros = typeof provider.default_max_cost_micros === "number" ? provider.default_max_cost_micros : typeof provider.defaultMaxCostMicros === "number" ? provider.defaultMaxCostMicros : undefined;
    const rawLabel = stringValue(provider.label);
    const label = rawLabel && !/^ll[pmd]_/.test(rawLabel) ? rawLabel : "Assistant provider";
    const models = array(provider.models).map(record);
    providerCapabilities.push({
      key: `assistant-provider-${providerIndex + 1}`,
      label,
      enabled: provider.server_issued === false ? false : boolValue(provider.enabled, state === "verified" || state === "configured" || state === "fake"),
      verification: state,
      evidence: stringValue(evidence.source ?? provider.evidence),
      providerId,
      configured,
      available,
      status,
      requiresExternalEgress,
      supportsCostBudget,
      defaultMaxCostMicros,
      capabilities: models.flatMap((model) => array(model.capabilities).filter((entry): entry is string => typeof entry === "string")),
    });
    const providerRefs = extractVersionRefs(provider.version_refs ?? provider.versionRefs, "video_prompt");
    if (!versionRefs && providerRefs) versionRefs = providerRefs;
    models.forEach((model, modelIndex) => {
      const modelEvidence = record(model.evidence);
      const modelState = verification(model.verification ?? modelEvidence.verification ?? state);
      const modelId = stringValue(model.model_id ?? model.modelId ?? model.id);
      if (!modelId) return;
      const rawModelLabel = stringValue(model.label);
      const modelLabel = rawModelLabel && !/^lm[d]_/.test(rawModelLabel) ? rawModelLabel : `Video model ${modelIndex + 1}`;
      assistantModels.push({
        value: modelId,
        label: modelLabel,
        provider: providerId,
        verification: modelState,
        enabled: model.server_issued === false ? false : boolValue(model.enabled, modelState === "verified" || modelState === "configured" || modelState === "fake"),
        configured: typeof model.configured === "boolean" ? model.configured : configured,
        available: typeof model.available === "boolean" ? model.available : available,
        status: stringValue(model.status) || status,
        requiresExternalEgress,
        supportsCostBudget,
        defaultMaxCostMicros,
      });
    });
  });
  const providerIds = new Set(video.capabilities.map((item) => item.providerId).filter(Boolean));
  const modelIds = new Set(video.models.map((item) => item.value));
  return {
    ...video,
    capabilities: [...video.capabilities, ...providerCapabilities.filter((item) => !providerIds.has(item.providerId))],
    models: [...video.models, ...assistantModels.filter((item) => !modelIds.has(item.value))],
    versionRefs,
  };
}

function mapProfile(raw: unknown, index: number): VideoProfile {
  const value = record(raw);
  const base = optionBase(value, `profile_${index + 1}`);
  const evidence = record(value.evidence);
  const profileMode = stringValue(value.mode ?? value.video_mode ?? value.h3_mode ?? value.h3Mode ?? evidence.mode ?? evidence.video_mode ?? evidence.h3_mode) || undefined;
  const nativeH3 = boolValue(value.native_h3 ?? value.nativeH3 ?? value.native_h3_execution ?? evidence.native_h3);
  const supportedRolesRaw = value.supported_binding_roles ?? value.supportedBindingRoles ?? evidence.supported_binding_roles ?? evidence.supportedBindingRoles;
  const supportedBindingRoles = array(value.supported_binding_roles ?? value.supportedBindingRoles ?? evidence.supported_binding_roles ?? evidence.supportedBindingRoles)
    .map((item) => {
      if (typeof item === "string") return item;
      const role = stringValue(record(item).role ?? record(item).value ?? record(item).id);
      if (!role) return undefined;
      return {
        role,
        ...(stringValue(record(item).media ?? record(item).media_type ?? record(item).mediaType) ? { media: stringValue(record(item).media ?? record(item).media_type ?? record(item).mediaType) } : {}),
        ...(typeof record(item).enabled === "boolean" ? { enabled: Boolean(record(item).enabled) } : {}),
        ...(record(item).verification !== undefined ? { verification: verification(record(item).verification) } : {}),
      };
    })
    .filter((item): item is NonNullable<typeof item> => Boolean(item));
  const requiredRolesRaw = value.required_binding_roles ?? value.requiredBindingRoles ?? evidence.required_binding_roles ?? evidence.requiredBindingRoles;
  const requiredBindingRoles = array(requiredRolesRaw).filter((item): item is string => typeof item === "string" && Boolean(item));
  const inputRolesRaw = value.input_roles ?? value.inputRoles ?? evidence.input_roles ?? evidence.inputRoles;
  const modeFallbackAllowed = requiredRolesRaw === undefined && !(supportedRolesRaw !== undefined && array(supportedRolesRaw).length === 0);
  const inputRoles = inputRolesRaw !== undefined
    ? mapInputRoles(inputRolesRaw)
    : mapProfileRolesFromSupported(supportedRolesRaw, requiredBindingRoles, profileMode, nativeH3, modeFallbackAllowed);
  const projectedRequiredRoles = requiredRolesRaw !== undefined
    ? requiredBindingRoles
    : modeFallbackAllowed && inputRolesRaw === undefined && nativeH3 && profileMode === "FL2VA"
      ? ["first_frame", "last_frame"]
      : modeFallbackAllowed && inputRolesRaw === undefined && nativeH3 && profileMode === "L2VA"
        ? ["last_frame"]
        : modeFallbackAllowed && inputRolesRaw === undefined && nativeH3 && profileMode === "I2VA"
          ? ["first_frame"]
          : [];
  const generationModelIds = array(value.generation_model_ids ?? value.generationModelIds).filter((item): item is string => typeof item === "string");
  const modelLabels = new Map(array(value.generation_model_options ?? value.generationModelOptions).map((item) => {
    const option = record(item);
    return [stringValue(option.id), displayValue(option.label)] as const;
  }));
  // label付き候補が増えてもprofileの許可ID集合を広げない。
  const generationModelOptions = generationModelIds.map((id, modelIndex) => ({ id, label: modelLabels.get(id) || `${base.label || "Video profile"} · Model ${modelIndex + 1}` }));
  const h3LoraOptions = nativeH3 && base.verification === "verified" && base.enabled
    ? array(value.h3_lora_options ?? value.h3LoraOptions).flatMap((item, loraIndex) => {
      const option = record(item); const id = stringValue(option.id);
      return /^wad_[A-Za-z0-9_-]+$/.test(id) ? [{ id, label: displayValue(option.label, `H3 LoRA ${loraIndex + 1}`) }] : [];
    }) : [];
  const h3LoraDefaultStrength = numberValue(value.h3_lora_default_strength ?? value.h3LoraDefaultStrength, 1);
  const localVideoAdapterId = stringValue(value.local_video_adapter_id ?? value.localVideoAdapterId ?? evidence.local_video_adapter_id ?? evidence.localVideoAdapterId) || undefined;
  const localSamplingControls = localVideoAdapterId
    ? mapLocalSamplingControls(value.local_sampling_controls ?? value.localSamplingControls ?? evidence.local_sampling_controls ?? evidence.localSamplingControls)
    : undefined;
  const localLoraOptions = array(value.local_lora_options ?? value.localLoraOptions ?? evidence.local_lora_options ?? evidence.localLoraOptions).flatMap((item) => {
    const option = record(item);
    const id = stringValue(option.id ?? option.adapter_id);
    if (!/^wad_[A-Za-z0-9_-]{8,160}$/.test(id)) return [];
    const rawStages = option.stages ?? option.stage;
    const stages = (typeof rawStages === "string" ? [rawStages] : array(rawStages)).filter((stage): stage is "high" | "low" | "model" => stage === "high" || stage === "low" || stage === "model");
    return [{ id, label: displayValue(option.label, "Local Wan LoRA"), stages: stages.length ? stages : ["model" as const] }];
  });
  const adapterIds = array(value.adapter_ids ?? value.adapterIds).filter((item): item is string => typeof item === "string");
  const pipelinePresetIds = array(value.pipeline_preset_ids ?? value.pipelinePresetIds).filter((item): item is string => typeof item === "string");
  const supportedCodecs = array(value.supported_codecs ?? value.supportedCodecs).filter((item): item is string => typeof item === "string");
  const canvasRaw = value.verified_canvas;
  const canvasPresent = Object.prototype.hasOwnProperty.call(value, "verified_canvas");
  const canvasObject = record(canvasRaw);
  const canvasKeys = ["width", "height", "frame_count", "fps", "final_width", "final_height"];
  const validCanvas = canvasPresent && canvasRaw !== null && typeof canvasRaw === "object" && !Array.isArray(canvasRaw)
    && Object.keys(canvasObject).length === canvasKeys.length && canvasKeys.every((key) => Object.prototype.hasOwnProperty.call(canvasObject, key) && Number.isSafeInteger(canvasObject[key]))
    && canvasObject.width === 960 && canvasObject.height === 544 && canvasObject.frame_count === 124 && canvasObject.fps === 24
    && typeof value.relay_hires === "boolean"
    && canvasObject.final_width === (value.relay_hires ? 1920 : 960) && canvasObject.final_height === (value.relay_hires ? 1088 : 544);
  const vaeRaw = value.video_vae_id;
  const invalidVae = vaeRaw !== undefined && vaeRaw !== "official" && vaeRaw !== "seamless_anime";
  const methodRaw = value.generation_method;
  const relayRaw = value.relay_hires;
  const validMethod = methodRaw === "h3" || methodRaw === "h3_turbo" || methodRaw === "h3_fast_tail" || methodRaw === "pika_h3_flex";
  const invalidMetadata = (methodRaw !== undefined && !validMethod) || (relayRaw !== undefined && typeof relayRaw !== "boolean");
  return {
    value: base.value,
    label: base.label,
    purpose: stringValue(value.purpose ?? evidence.purpose) || undefined,
    mode: profileMode,
    ...(value.feihou === true || evidence.feihou === true ? { feihou: true, ...((value.feihou_model === "v0.6-int8-convrot-v2" || value.feihou_model === "v0.6-bf16") ? { feihouModel: value.feihou_model } : {}), feihouInlineRefmodAvailable: value.feihou_inline_refmod_available === true, feihouSavedRefmodAvailable: value.feihou_saved_refmod_available === true, feihouSamplerOptions: array(value.feihou_sampler_options).filter((item): item is string => typeof item === "string"), feihouSchedulerOptions: array(value.feihou_scheduler_options).filter((item): item is string => typeof item === "string") } : {}),
    ...(typeof value.native_h3 === "boolean" || typeof value.nativeH3 === "boolean" || typeof value.native_h3_execution === "boolean" || typeof evidence.native_h3 === "boolean" ? { nativeH3: boolValue(value.native_h3 ?? value.nativeH3 ?? value.native_h3_execution ?? evidence.native_h3) } : {}),
    ...(nativeH3 && vaeRaw !== undefined ? { videoVaeId: invalidVae ? "unsupported" as const : vaeRaw as "official" | "seamless_anime" } : {}),
    ...(nativeH3 && (invalidMetadata || validMethod) ? { generationMethod: invalidMetadata ? "unsupported" as const : methodRaw as NonNullable<VideoProfile["generationMethod"]> } : {}),
    ...(nativeH3 && typeof relayRaw === "boolean" ? { relayHires: relayRaw } : {}),
    ...(typeof value.unavailable_reason === "string" ? { unavailableReason: value.unavailable_reason } : {}),
    ...(nativeH3 && typeof value.sampling_notice === "string" ? { samplingNotice: value.sampling_notice } : {}),
    ...(nativeH3 && typeof value.variant_group === "string" && /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$/.test(value.variant_group) ? { variantGroup: value.variant_group } : {}),
    ...(canvasPresent && validCanvas && nativeH3 ? { verifiedCanvas: { width: 960, height: 544, frameCount: 124, fps: 24, finalWidth: value.relay_hires ? 1920 : 960, finalHeight: value.relay_hires ? 1088 : 544 } } : {}),
    ...(canvasPresent && (!validCanvas || !nativeH3) ? { verifiedCanvasInvalid: true } : {}),
    runtimeKind: stringValue(value.runtime_kind ?? value.runtimeKind ?? evidence.runtime_kind ?? evidence.runtimeKind) || undefined,
    verification: base.verification,
    enabled: base.enabled,
    workflowSelectorId: stringValue(value.workflow_selector_id ?? value.workflowSelectorId) || undefined,
    workflowVersionId: stringValue(value.workflow_version_id ?? value.workflowVersionId) || undefined,
    renderProfileId: stringValue(value.render_profile_id ?? value.renderProfileId) || undefined,
    modelId: stringValue(value.model_id ?? value.modelId ?? generationModelIds[0]) || undefined,
    adapterId: stringValue(value.adapter_id ?? value.adapterId ?? adapterIds[0]) || undefined,
    presetId: stringValue(value.preset_id ?? value.presetId ?? pipelinePresetIds[0]) || undefined,
    ...(supportedRolesRaw !== undefined ? { supportedBindingRoles } : {}),
    ...(inputRolesRaw !== undefined || supportedRolesRaw !== undefined || inputRoles.length ? { inputRoles } : {}),
    ...(requiredRolesRaw !== undefined || projectedRequiredRoles.length ? { requiredBindingRoles: projectedRequiredRoles } : {}),
    ...(array(value.capability_ids ?? value.capabilityIds ?? evidence.capability_ids ?? evidence.capabilityIds).filter((item): item is string => typeof item === "string").length ? { capabilityIds: array(value.capability_ids ?? value.capabilityIds ?? evidence.capability_ids ?? evidence.capabilityIds).filter((item): item is string => typeof item === "string") } : {}),
    ...(Array.isArray(value.generation_model_ids ?? value.generationModelIds) ? { generationModelIds, generationModelOptions } : {}),
    h3LoraOptions,
    h3LoraDefaultStrength: h3LoraDefaultStrength >= 0 && h3LoraDefaultStrength <= 2 ? h3LoraDefaultStrength : 1,
    ...(localVideoAdapterId ? { localVideoAdapterId } : {}),
    ...(localLoraOptions.length ? { localLoraOptions } : {}),
    ...(localSamplingControls ? { localSamplingControls } : {}),
    ...(typeof value.width_multiple === "number" ? { widthMultiple: value.width_multiple } : {}),
    ...(typeof value.height_multiple === "number" ? { heightMultiple: value.height_multiple } : {}),
    ...(typeof value.frame_multiple === "number" ? { frameMultiple: value.frame_multiple } : {}),
    ...(typeof value.frame_remainder === "number" ? { frameRemainder: value.frame_remainder } : {}),
    ...(nativeH3 && value.h3_denoise_fixed === 1 ? { h3DenoiseFixed: 1 as const } : {}),
    ...(adapterIds.length ? { adapterIds } : {}),
    ...(pipelinePresetIds.length ? { pipelinePresetIds } : {}),
    ...(supportedCodecs.length ? { supportedCodecs } : {}),
    ...(typeof value.supports_audio === "boolean" || typeof value.supportsAudio === "boolean" ? { supportsAudio: boolValue(value.supports_audio ?? value.supportsAudio) } : {}),
    ...(typeof value.supports_poster === "boolean" || typeof value.supportsPoster === "boolean" ? { supportsPoster: boolValue(value.supports_poster ?? value.supportsPoster) } : {}),
    ...(Object.keys(scalarRecord(value.defaults ?? value.verified_defaults ?? evidence.defaults ?? evidence.verified_defaults)).length ? { defaults: scalarRecord(value.defaults ?? value.verified_defaults ?? evidence.defaults ?? evidence.verified_defaults) } : {}),
    stages: mapStages(value.stages ?? value.stage_settings),
    durationMs: numberValue(value.duration_ms ?? value.durationMs, 0) || undefined,
    fps: numberValue(value.fps, 0) || undefined,
    codec: stringValue(value.codec) || undefined,
    audio: typeof value.audio === "boolean" ? value.audio : undefined,
    postprocessAvailable: typeof value.postprocess_available === "boolean" || typeof value.postprocessAvailable === "boolean"
      ? Boolean(value.postprocess_available ?? value.postprocessAvailable)
      : undefined,
  };
}

function mapBinding(raw: unknown, index: number): VideoAssetBinding {
  const value = record(raw);
  const media = value.media_kind ?? value.media_type ?? value.mediaKind;
  const mediaKind = isMediaKind(media) ? media : stringValue(value.mime_type ?? value.mimeType).startsWith("video/") ? "video" : stringValue(value.mime_type ?? value.mimeType).startsWith("audio/") ? "audio" : "picture";
  const rawRole = stringValue(value.role);
  const role = rawRole || "reference_picture";
  const sourceType = value.source_type === "output_version" || value.sourceType === "output_version" ? "output_version" : "asset";
  const sourceId = stringValue(value.source_id ?? value.sourceId ?? (sourceType === "output_version" ? value.output_version_id ?? value.outputVersionId : value.asset_id ?? value.assetId)) || undefined;
  return {
    role,
    label: stringValue(value.label, `${mediaKind === "video" ? "Video" : mediaKind === "audio" ? "Audio" : "Picture"} reference ${index + 1}`),
    mediaKind,
    mimeType: stringValue(value.mime_type ?? value.mimeType, mediaKind === "video" ? "video/mp4" : mediaKind === "audio" ? "audio/wav" : "image/png"),
    assetId: sourceType === "asset" ? sourceId : undefined,
    sourceId,
    outputVersionId: sourceType === "output_version" ? sourceId : undefined,
    sourceType,
    sourceChecksum: stringValue(value.source_checksum ?? value.checksum) || undefined,
    contentUrl: stringValue(value.content_url ?? value.contentUrl) || undefined,
    required: typeof value.required === "boolean" ? value.required : undefined,
  };
}

function mapSettings(raw: unknown): VideoSettings {
  const value = record(raw);
  const audio = record(value.audio);
  const poster = record(value.poster);
  const stageValues = Object.fromEntries(Object.entries(record(value.stage_values ?? value.stageValues)).filter(([, entry]) => typeof entry === "string" || typeof entry === "number" || typeof entry === "boolean")) as Record<string, string | number | boolean>;
  const cfg = nullableNumber(value.cfg ?? value.cfg_scale ?? value.guidance);
  return {
    ...(typeof (value.turbo_steps ?? value.turboSteps ?? value.steps) === "number" ? { turboSteps: Number(value.turbo_steps ?? value.turboSteps ?? value.steps) } : {}),
    durationMs: numberValue(value.duration_ms ?? value.durationMs, 5000),
    fps: numberValue(value.fps, 24),
    codec: stringValue(value.codec, "h264"),
    audio: boolValue(value.audio_enabled ?? value.has_audio ?? value.hasAudio, boolValue(value.audio, boolValue(audio.enabled))),
    audioCodec: stringValue(audio.codec ?? value.audioCodec) || undefined,
    sampleRateHz: typeof (audio.sample_rate_hz ?? value.sampleRateHz) === "number" ? Number(audio.sample_rate_hz ?? value.sampleRateHz) : null,
    channels: typeof (audio.channels ?? value.channels) === "number" ? Number(audio.channels ?? value.channels) : null,
    posterEnabled: typeof (poster.enabled ?? value.posterEnabled) === "boolean" ? Boolean(poster.enabled ?? value.posterEnabled) : undefined,
    posterMode: poster.mode === "timestamp" || poster.mode === "source_asset" || poster.mode === "first_frame" ? poster.mode : undefined,
    posterTimestampMs: typeof poster.timestamp_ms === "number" ? poster.timestamp_ms : null,
    posterAssetId: stringValue(poster.asset_id) || null,
    width: typeof value.width === "number" ? value.width : null,
    height: typeof value.height === "number" ? value.height : null,
    seed: nullableNumber(value.seed),
    ...(cfg !== null ? { cfg } : {}),
    variation: numberValue(value.variation, 0),
    strength: numberValue(value.strength, 0.65),
    denoise: numberValue(value.denoise, 0.35),
    stageValues,
    ...(parseVideoPostProcessSettings(value.postprocess ?? value.postProcess) ? { postprocess: parseVideoPostProcessSettings(value.postprocess ?? value.postProcess) } : {}),
  };
}

/** Project保存のcamelCase controlsも、VideoPlanのmedia DTOも同じ型へ戻す。 */
export function videoSettingsFromSaved(raw: unknown, fallback?: VideoSettings): VideoSettings {
  const inheritedKeys = new Set(["cfg", "cfg_scale", "guidance", "denoise", "strength", "variation", "duration_ms", "durationMs", "fps", "codec", "width", "height"]);
  const saved = Object.fromEntries(Object.entries(record(raw)).filter(([key, value]) => value !== null || !inheritedKeys.has(key)));
  return mapSettings({ ...fallback, ...saved });
}

function mapPromptProvenance(raw: unknown): VideoPromptProvenance | null {
  const value = record(raw);
  if (!Object.keys(value).length) return null;
  const source = value.source === "generated" || value.source === "edited" || value.source === "reused" ? value.source : null;
  const promptGenerationJobId = stringValue(value.prompt_generation_job_id ?? value.promptGenerationJobId);
  const promptDraftId = stringValue(value.prompt_draft_id ?? value.promptDraftId);
  const promptRevisionId = stringValue(value.prompt_revision_id ?? value.promptRevisionId);
  const inputChecksum = stringValue(value.input_checksum ?? value.input_sha256 ?? value.inputChecksum);
  const outputChecksum = stringValue(value.output_checksum ?? value.output_sha256 ?? value.outputChecksum);
  const providerId = stringValue(value.provider_id ?? value.providerId);
  const modelId = stringValue(value.model_id ?? value.modelId);
  // A malformed/legacy payload is not exposed as if it were a typed audit
  // record.  The server contract requires all of these immutable links.
  if (!source || !promptGenerationJobId || !promptDraftId || !promptRevisionId || !inputChecksum || !outputChecksum || !providerId || !modelId) return null;
  const rawOutputValue = record(value.raw_output_ref ?? value.rawOutputRef);
  const rawOutputSource = rawOutputValue.source_type ?? rawOutputValue.sourceType;
  const rawOutputRef: VideoPromptRawOutputRef | null = (rawOutputSource === "prompt_revision" || rawOutputSource === "asset" || rawOutputSource === "output_version") && stringValue(rawOutputValue.source_id ?? rawOutputValue.sourceId) && stringValue(rawOutputValue.checksum)
    ? { sourceType: rawOutputSource, sourceId: stringValue(rawOutputValue.source_id ?? rawOutputValue.sourceId), checksum: stringValue(rawOutputValue.checksum) }
    : null;
  const contextRefs: VideoPromptContextRef[] = array(value.context_refs ?? value.contextRefs).flatMap((item) => {
    const ref = record(item);
    const sourceType = ref.source_type ?? ref.sourceType;
    const role = ref.role;
    if ((sourceType !== "asset" && sourceType !== "output_version") || (role !== "reference" && role !== "control" && role !== "source")) return [];
    const sourceId = stringValue(ref.source_id ?? ref.sourceId);
    return sourceId ? [{ sourceType, sourceId, role }] : [];
  });
  return {
    source,
    promptGenerationJobId,
    promptDraftId,
    promptRevisionId,
    parentPromptRevisionId: stringValue(value.parent_prompt_revision_id ?? value.parentPromptRevisionId) || null,
    inputChecksum,
    outputChecksum,
    providerId,
    modelId,
    rawOutputRef,
    contextAssetIds: array(value.context_asset_ids ?? value.contextAssetIds).filter((item): item is string => typeof item === "string"),
    contextOutputVersionIds: array(value.context_output_version_ids ?? value.contextOutputVersionIds).filter((item): item is string => typeof item === "string"),
    contextRefs,
  };
}

function mapH3Loras(raw: unknown): VideoH3LoraSelection[] | null {
  if (raw == null) return null;
  if (!Array.isArray(raw)) {
    throw new StudioApiError(422, "invalid_request", "The saved video plan contains an invalid H3 LoRA list.");
  }
  if (raw.length === 0) return null;
  if (raw.length > 8) {
    throw new StudioApiError(422, "invalid_request", "The saved video plan contains too many H3 LoRAs.");
  }
  const ids = new Set<string>();
  return raw.map((item) => {
    const value = record(item);
    const adapterId = stringValue(value.adapter_id ?? value.adapterId);
    const strength = value.strength === undefined ? 1 : nullableNumber(value.strength);
    if (!/^wad_[A-Za-z0-9_-]+$/.test(adapterId) || strength === null || strength < 0 || strength > 2) {
      throw new StudioApiError(422, "invalid_request", "The saved video plan contains an invalid H3 LoRA selection.");
    }
    if (ids.has(adapterId)) {
      throw new StudioApiError(422, "invalid_request", "The saved video plan contains duplicate H3 LoRAs.");
    }
    ids.add(adapterId);
    return { adapterId, strength };
  });
}

function mapSingleH3Lora(raw: unknown): VideoH3LoraSelection {
  const value = record(raw);
  const adapterId = stringValue(value.adapter_id ?? value.adapterId);
  const strength = value.strength === undefined ? 1 : value.strength;
  if (!/^wad_[A-Za-z0-9_-]+$/.test(adapterId) || typeof strength !== "number" || !Number.isFinite(strength) || strength < 0 || strength > 2) {
    throw new StudioApiError(422, "invalid_request", "The saved video plan contains an invalid H3 LoRA selection.");
  }
  return { adapterId, strength };
}

function mapLocalLoras(raw: unknown): VideoLocalLoraSelection[] | null {
  if (raw == null) return null;
  if (!Array.isArray(raw) || raw.length === 0 || raw.length > 3) {
    throw new StudioApiError(422, "invalid_request", "The saved video plan contains an invalid local LoRA list.");
  }
  const ids = new Set<string>();
  const stages = new Set<string>();
  return raw.map((item) => {
    const value = record(item);
    const adapterId = stringValue(value.adapter_id ?? value.adapterId);
    const stage = value.stage;
    const strength = value.strength === undefined ? 1 : value.strength;
    if (!/^wad_[A-Za-z0-9_-]+$/.test(adapterId) || (stage !== "high" && stage !== "low" && stage !== "model") || typeof strength !== "number" || !Number.isFinite(strength) || strength < 0 || strength > 2) {
      throw new StudioApiError(422, "invalid_request", "The saved video plan contains an invalid local LoRA selection.");
    }
    if (ids.has(adapterId) || stages.has(stage)) {
      throw new StudioApiError(422, "invalid_request", "The saved video plan contains duplicate local LoRA selections.");
    }
    ids.add(adapterId); stages.add(stage);
    return { adapterId, strength, stage };
  });
}

function mapPlan(raw: unknown, fallbackInput?: VideoPlanInput): VideoPlan {
  const value = record(raw);
  const input = fallbackInput;
  const source = value.source === "manual" || value.kind === "manual" || value.mode === "manual" ? "manual" : "natural";
  const rawSettings = record(value.settings ?? value.media_settings ?? value.mediaSettings);
  const selection = record(value.workflow_selection ?? value.workflowSelection);
  const sampling = Object.fromEntries(array(selection.named_parameters ?? selection.namedParameters).flatMap((item) => {
    const parameter = record(item); const name = stringValue(parameter.name);
    return ["cfg", "seed", "denoise", "strength", "variation", "steps"].includes(name) ? [[name, parameter.value]] : [];
  }));
  const named = array(selection.named_parameters ?? selection.namedParameters).map(record);
  const isFeihouPlan = named.some(item => ["split_step", "upscale_by", "inline_refmod"].includes(stringValue(item.name)));
  const savedRefmod = record(selection.saved_refmod);
  const savedRefmodStageValues = stringValue(savedRefmod.refmod_id) ? { "feihou.saved_refmod_id": stringValue(savedRefmod.refmod_id), "feihou.saved_refmod_revision": numberValue(savedRefmod.revision), "feihou.saved_refmod_sha256": stringValue(savedRefmod.sha256), "feihou.saved_refmod_source_checksum": stringValue(savedRefmod.source_checksum) } : {};
  const feihouStageValues = isFeihouPlan ? Object.fromEntries(named.flatMap(item => {
    const name = stringValue(item.name);
    return ["steps", "split_step", "sampler", "scheduler", "upscale_by", "inline_refmod"].includes(name) && ["string", "number", "boolean"].includes(typeof item.value) ? [[`feihou.${name}`, item.value]] : [];
  })) : {};
  const settings = Object.keys(rawSettings).length || Object.keys(sampling).length || Object.keys(record(selection.h3_turbo_settings)).length
    ? mapSettings({ ...rawSettings, ...record(selection.h3_turbo_settings), ...sampling, ...(isFeihouPlan || savedRefmod.refmod_id ? { stageValues: { ...feihouStageValues, ...savedRefmodStageValues } } : {}) })
    : input?.settings ?? mapSettings(undefined);
  const prompt = stringValue(value.prompt ?? value.exact_prompt ?? value.rendered_prompt, input?.prompt ?? "");
  const rawSelection = record(value.workflow_selection ?? value.workflowSelection);
  const hasLegacyLora = Object.prototype.hasOwnProperty.call(rawSelection, "h3_lora") || Object.prototype.hasOwnProperty.call(value, "h3Lora");
  const hasManyLoras = Object.prototype.hasOwnProperty.call(rawSelection, "h3_loras") || Object.prototype.hasOwnProperty.call(rawSelection, "h3Loras") || Object.prototype.hasOwnProperty.call(value, "h3_loras") || Object.prototype.hasOwnProperty.call(value, "h3Loras");
  const rawLegacyLora = rawSelection.h3_lora ?? value.h3Lora;
  const rawManyLoras = rawSelection.h3_loras ?? rawSelection.h3Loras ?? value.h3_loras ?? value.h3Loras;
  const localLoras = mapLocalLoras(rawSelection.local_loras ?? rawSelection.localLoras ?? value.local_loras ?? value.localLoras);
  const recommendationRefs = array(value.recommendation_preset_refs ?? value.recommendationPresetRefs).flatMap((item) => {
    const ref = record(item); const presetId = stringValue(ref.preset_id ?? ref.presetId); const revisionId = stringValue(ref.preset_revision_id ?? ref.presetRevisionId) || undefined; const revision = typeof ref.preset_revision === "number" ? ref.preset_revision : typeof ref.presetRevision === "number" ? ref.presetRevision : undefined; const checksum = stringValue(ref.checksum) || undefined;
    if (checksum && !/^[a-f0-9]{64}$/.test(checksum)) throw new StudioApiError(422, "invalid_request", "The saved video plan contains an invalid recommendation Preset checksum.");
    return /^pst_[A-Za-z0-9_-]{8,160}$/.test(presetId) ? [{ presetId, ...(revision !== undefined ? { presetRevision: revision } : {}), ...(revisionId ? { presetRevisionId: revisionId } : {}), ...(checksum ? { checksum } : {}) }] : [];
  });
  const lora = rawLegacyLora == null ? null : mapSingleH3Lora(rawLegacyLora);
  const h3Loras = mapH3Loras(rawManyLoras);
  if (rawLegacyLora != null && rawManyLoras != null && h3Loras && h3Loras.length > 0) {
    throw new StudioApiError(422, "invalid_request", "The saved video plan contains conflicting H3 LoRA selections.");
  }
  if (localLoras && (lora || h3Loras)) {
    throw new StudioApiError(422, "invalid_request", "The saved video plan contains conflicting local and H3 LoRA selections.");
  }
  return {
    id: idValue(value, ["video_plan_id", "plan_id", "id"], "vpl_unavailable"),
    ...(stringValue(selection.workflow_selector_id) ? { selection: {
      workflowSelectorId: stringValue(selection.workflow_selector_id),
      workflowVersionId: stringValue(selection.workflow_version_id),
      renderProfileId: stringValue(selection.render_profile_id),
      generationModelId: stringValue(selection.generation_model_id),
      adapterId: stringValue(selection.adapter_id) || undefined,
      localVideoAdapterId: stringValue(selection.local_video_adapter_id) || undefined,
      presetId: stringValue(selection.pipeline_preset_id) || undefined,
    } } : {}),
    source,
    status: (value.status === "applied" || value.status === "preview" || value.status === "previewed" || value.status === "validated" || value.status === "awaiting_confirmation" || value.status === "queued" || value.status === "running" || value.status === "succeeded" || value.status === "failed" || value.status === "cancelled" || value.status === "quarantined" ? value.status : "draft") as VideoPlanStatus,
    label: stringValue(value.label, prompt.slice(0, 56) || "Video plan"),
    request: stringValue(value.request ?? value.natural_request, input?.request ?? prompt),
    prompt,
    preview: stringValue(value.preview ?? value.rendered_preview) || undefined,
    workflow: displayValue(value.workflow_label ?? value.workflow ?? value.workflow_selector_label, displayValue(input?.workflow, "Verified video workflow")),
    workflowVersion: displayValue(value.workflow_version_label ?? value.workflow_version, displayValue(input?.workflowVersion, "Selected workflow version")) || undefined,
    renderProfile: displayValue(value.render_profile_label ?? value.render_profile, displayValue(input?.renderProfile, "Verified render profile")) || undefined,
    generationModel: displayValue(value.generation_model_label ?? value.generation_model, displayValue(input?.generationModel ?? input?.model, "Verified video model")) || undefined,
    model: displayValue(value.model_label ?? value.model, displayValue(input?.model, "Verified video model")),
    adapter: displayValue(value.adapter_label ?? value.adapter, displayValue(input?.adapter, "Selected adapter")) || undefined,
    h3Lora: lora ? { adapterId: lora.adapterId, strength: lora.strength } : hasLegacyLora ? null : input?.h3Lora ?? null,
    h3Loras: h3Loras ?? (hasManyLoras ? null : input?.h3Loras ?? null),
    localVideoAdapterId: stringValue(rawSelection.local_video_adapter_id ?? rawSelection.localVideoAdapterId ?? value.local_video_adapter_id ?? value.localVideoAdapterId ?? input?.localVideoAdapterId) || undefined,
    localLoras: localLoras ?? input?.localLoras ?? null,
    recommendationPresetRefs: recommendationRefs,
    recommendationTrace: array(value.recommendation_trace ?? value.recommendationTrace).filter((item): item is Record<string, unknown> => Boolean(item && typeof item === "object" && !Array.isArray(item))).map((item) => item as Record<string, unknown>),
    recommendationAuditTrace: array(value.recommendation_audit_trace ?? value.recommendationAuditTrace).filter((item): item is Record<string, unknown> => Boolean(item && typeof item === "object" && !Array.isArray(item))).map((item) => item as Record<string, unknown>),
    recommendationControlsSnapshot: scalarRecord(value.recommendation_controls_snapshot ?? value.recommendationControlsSnapshot),
    recommendationDraftPrompt: stringValue(value.recommendation_draft_prompt ?? value.recommendationDraftPrompt) || undefined,
    recommendationSwitchesSnapshot: (value.recommendation_switches_snapshot ?? value.recommendationSwitchesSnapshot) && typeof (value.recommendation_switches_snapshot ?? value.recommendationSwitchesSnapshot) === "object" ? (value.recommendation_switches_snapshot ?? value.recommendationSwitchesSnapshot) as VideoPlan["recommendationSwitchesSnapshot"] : undefined,
    preset: displayValue(value.preset_label ?? value.preset, displayValue(input?.preset, "Selected pipeline preset")) || undefined,
    profile: displayValue(value.profile_label ?? value.profile, displayValue(input?.profile, "Selected render profile")) || undefined,
    settings,
    inheritsDenoise: sampling.denoise == null && rawSettings.denoise == null,
    bindings: array(value.bindings ?? value.asset_bindings).map(mapBinding),
    materialBindings: readSavedMaterialBindings(value.material_bindings ?? value.materialBindings ?? input?.materialBindings),
    verification: verification(value.verification ?? value.verification_status ?? (record(value.workflow_selection ?? value.workflowSelection).verified === true ? "verified" : undefined)),
    // Provider/model transport identifiers are for selection and audit only;
    // render a server label when present and otherwise fall back to a safe
    // human label rather than leaking an llp_/lmd_ id into the workspace.
    provider: displayValue(value.provider_label ?? value.provider, displayValue(input?.provider, "Assistant provider")) || undefined,
    fewShot: stringValue(value.few_shot ?? value.fewShot, input?.fewShot) || undefined,
    outputFormat: stringValue(value.output_format ?? value.outputFormat, input?.outputFormat) || undefined,
    createdAt: stringValue(value.created_at ?? value.createdAt, now()),
    updatedAt: stringValue(value.updated_at ?? value.updatedAt, now()),
    provenance: array(value.provenance).filter((entry): entry is string => typeof entry === "string"),
    planChecksum: stringValue(value.plan_checksum ?? value.planChecksum) || undefined,
    promptProvenance: mapPromptProvenance(value.prompt_provenance ?? value.promptProvenance),
    materialExpanded: array(value.material_expansion).length > 0,
  };
}

function mapPreview(raw: unknown, fallbackPlanId = "vpl_unavailable"): VideoPreview {
  const value = record(raw);
  const checks = array(value.checks ?? value.validation).map((item) => { const check = record(item); return { label: stringValue(check.label, "Validation"), ok: boolValue(check.ok ?? check.valid, false), detail: stringValue(check.detail ?? check.message, "No details") }; });
  const validationState = stringValue(value.validation_state ?? value.status);
  return { id: idValue(value, ["video_preview_id", "preview_id", "id"], "vpv_unavailable"), planId: idValue(value, ["video_plan_id", "plan_id"], fallbackPlanId), prompt: stringValue(value.prompt ?? value.exact_prompt), status: validationState === "valid" ? "valid" : validationState === "invalid" ? "invalid" : "preview", checks, createdAt: stringValue(value.created_at ?? value.createdAt, now()), planChecksum: stringValue(value.plan_checksum) || undefined, previewChecksum: stringValue(value.preview_checksum) || undefined };
}

function mapApplication(raw: unknown): VideoApplication {
  const value = record(raw);
  const diff = array(value.semantic_diff ?? value.semanticDiff).map((item) => { const entry = record(item); return { field: stringValue(entry.field, "workflow"), name: stringValue(entry.name) || undefined, before: (entry.before ?? null) as string | number | boolean | null | Array<string | number | boolean | null>, after: (entry.after ?? null) as string | number | boolean | null | Array<string | number | boolean | null> }; });
  return { id: idValue(value, ["video_application_id", "application_id", "id"], "vapp_unavailable"), planId: idValue(value, ["video_plan_id", "plan_id"], "vpl_unavailable"), previewId: idValue(value, ["video_preview_id", "preview_id"], "vpv_unavailable"), status: value.status === "confirmed" ? "confirmed" : value.status === "rejected" ? "rejected" : "awaiting_confirmation", workflow: displayValue(value.workflow_label ?? value.workflow, "Verified video workflow"), model: displayValue(value.model_label ?? value.model, "Verified video model"), adapter: displayValue(value.adapter_label ?? value.adapter, "Selected adapter") || undefined, preset: displayValue(value.preset_label ?? value.preset, "Selected pipeline preset") || undefined, runId: stringValue(value.run_id ?? value.runId) || undefined, createdAt: stringValue(value.created_at ?? value.createdAt, now()), proposalChecksum: stringValue(value.proposal_checksum) || undefined, semanticDiff: diff };
}

function mapOutput(raw: unknown): VideoOutput | undefined {
  const value = record(raw);
  const route = stringValue(value.asset_route ?? value.assetRoute ?? value.content_url ?? value.contentUrl);
  if (!route || !route.startsWith("/api/")) return undefined;
  const posterEntry = record(value.poster);
  const posterAssetId = stringValue(posterEntry.asset_id);
  const poster = stringValue(value.poster_route ?? value.posterRoute ?? value.poster_url ?? value.posterUrl ?? posterEntry.content_url ?? posterEntry.contentUrl) || (posterEntry.enabled !== false && /^ast_[A-Za-z0-9_-]+$/.test(posterAssetId) ? `/api/v1/assets/${posterAssetId}/content` : "");
  const audio = record(value.audio); const lineage = record(value.lineage);
  const sourceAssetIds = array(lineage.source_asset_ids ?? lineage.sourceAssetIds).filter((entry): entry is string => typeof entry === "string");
  const sourceOutputVersionIds = array(lineage.source_output_version_ids ?? lineage.sourceOutputVersionIds).filter((entry): entry is string => typeof entry === "string");
  const outputLineage = Object.keys(lineage).length ? {
    videoPlanId: stringValue(lineage.video_plan_id ?? lineage.videoPlanId) || undefined,
    videoApplicationId: stringValue(lineage.video_application_id ?? lineage.videoApplicationId) || undefined,
    sourceAssetIds,
    sourceOutputVersionIds,
    parentOutputVersionId: stringValue(lineage.parent_output_version_id ?? lineage.parentOutputVersionId) || null,
  } : undefined;
  return { assetRoute: route, posterRoute: poster.startsWith("/api/") ? poster : undefined, posterEnabled: typeof posterEntry.enabled === "boolean" ? posterEntry.enabled : undefined, posterMode: posterEntry.mode === "first_frame" || posterEntry.mode === "timestamp" || posterEntry.mode === "source_asset" ? posterEntry.mode : undefined, posterTimestampMs: typeof posterEntry.timestamp_ms === "number" ? posterEntry.timestamp_ms : null, durationMs: numberValue(value.duration_ms ?? value.durationMs, 0) || undefined, fps: numberValue(value.fps, 0) || undefined, codec: stringValue(value.codec) || undefined, hasAudio: typeof value.has_audio === "boolean" ? value.has_audio : typeof value.hasAudio === "boolean" ? value.hasAudio : typeof audio.enabled === "boolean" ? audio.enabled : undefined, width: numberValue(value.width, 0) || undefined, height: numberValue(value.height, 0) || undefined, label: stringValue(value.label, "Generated video"), assetId: stringValue(value.asset_id) || undefined, outputVersionId: stringValue(value.output_version_id) || undefined, runId: stringValue(value.run_id) || undefined, manifestId: stringValue(value.manifest_id) || undefined, checksum: stringValue(value.checksum) || undefined, mimeType: stringValue(value.mime_type) || undefined, immutable: value.immutable === true ? true : undefined, ...(outputLineage ? { lineage: outputLineage } : {}) };
}

function mapJob(raw: unknown): VideoJob {
  const value = record(raw);
  const statusValue = stringValue(value.status, "queued");
  const status: VideoJobStatus = ["draft", "queued", "claimed", "running", "output_pending", "succeeded", "failed", "cancel_requested", "cancelled", "quarantined"].includes(statusValue) ? statusValue as VideoJobStatus : "queued";
  const outputRaw = value.output ?? value.output_ref ?? (Array.isArray(value.outputs) ? value.outputs[0] : value);
  const output = record(outputRaw).role === "video_preview" ? undefined : mapOutput(outputRaw);
  const runId = stringValue(value.run_id ?? value.runId);
  const previews = array(value.outputs).filter((entry) => record(entry).role === "video_preview");
  const preview = previews.length === 1 ? mapOutput(previews[0]) : undefined;
  const previewOutput = status === "succeeded" && /^run_[A-Za-z0-9_-]+$/.test(runId) && output?.runId === runId && preview?.runId === runId
    && output.immutable === true && preview.immutable === true && /^outv_[A-Za-z0-9_-]+$/.test(output.outputVersionId ?? "")
    && /^ast_[A-Za-z0-9_-]+$/.test(output.assetId ?? "") && output.assetRoute === `/api/v1/assets/${output.assetId}/content`
    && /^[a-f0-9]{64}$/.test(output.checksum ?? "") && /^[a-f0-9]{64}$/.test(preview.checksum ?? "")
    && /^outv_[A-Za-z0-9_-]+$/.test(preview.outputVersionId ?? "")
    && /^ast_[A-Za-z0-9_-]+$/.test(preview.assetId ?? "") && preview.outputVersionId !== output.outputVersionId
    && preview.assetId !== output.assetId && preview.checksum !== output.checksum && preview.assetRoute === `/api/v1/assets/${preview.assetId}/content`
    && preview.mimeType?.startsWith("video/") ? preview : undefined;
  const rawProgress = numberValue(value.progress, status === "succeeded" ? 100 : status === "running" ? 55 : 0);
  const progress = rawProgress >= 0 && rawProgress <= 1 ? Number((rawProgress * 100).toFixed(2)) : rawProgress;
  const method = stringValue(value.generation_method);
  return { id: idValue(value, ["video_job_id", "job_id", "id"], "vjob_unavailable"), status, progress, label: displayValue(value.label, "Video generation"), planId: stringValue(value.video_plan_id ?? value.plan_id ?? value.planId) || undefined, applicationId: stringValue(value.video_application_id ?? value.application_id ?? value.applicationId) || undefined, prompt: stringValue(value.prompt) || undefined, workflow: displayValue(value.workflow_label ?? value.workflow, "Verified video workflow") || undefined, ...(method ? { generationMethod: method } : {}), ...(typeof value.relay_hires === "boolean" ? { relayHires: value.relay_hires } : {}), ...(typeof value.turbo_steps === "number" ? { turboSteps: value.turbo_steps } : {}), createdAt: stringValue(value.created_at ?? value.createdAt, now()), updatedAt: stringValue(value.updated_at ?? value.updatedAt, now()), message: stringValue(value.message ?? record(value.error).message) || undefined, output, ...(previewOutput ? { previewOutput } : {}), provenance: array(value.provenance).filter((entry): entry is string => typeof entry === "string"), attempt: typeof value.attempt === "number" ? value.attempt : undefined };
}

function wireBinding(binding: VideoAssetBinding, index = 0): JsonRecord {
  // The domain contract uses opaque positional labels for typed bindings. The
  // human Library label remains UI-only; preserving it in transport would
  // make an otherwise valid asset fail model validation.
  const kindLabel = binding.mediaKind === "picture" ? "Picture" : binding.mediaKind === "video" ? "Video" : "Audio";
  const sourceType = binding.sourceType ?? (binding.outputVersionId ? "output_version" : "asset");
  const sourceId = binding.sourceId ?? (sourceType === "output_version" ? binding.outputVersionId : binding.assetId);
  if (!sourceId) throw new StudioApiError(422, "invalid_request", "Video bindings require a canonical source identity.");
  if (sourceType === "asset" && !/^ast_[A-Za-z0-9_-]+$/.test(sourceId)) throw new StudioApiError(422, "invalid_request", "Video asset binding identity is invalid.");
  if (sourceType === "output_version" && !/^outv_[A-Za-z0-9_-]+$/.test(sourceId)) throw new StudioApiError(422, "invalid_request", "Video output-version binding identity is invalid.");
  return { source_type: sourceType, source_id: sourceId, source_checksum: binding.sourceChecksum, role: binding.role, label: `<${kindLabel} ${index + 1}>`, media_type: binding.mediaKind === "picture" ? "image" : binding.mediaKind };
}
function wireNamedParameters(input: VideoPlanInput): Array<{ name: string; value: string | number | boolean | null }> {
  const values = new Map<string, string | number | boolean | null>([
    ["seed", input.settings.seed],
    ["width", input.settings.width ?? null],
    ["height", input.settings.height ?? null],
    ["fps", input.settings.fps],
    ["duration_ms", input.settings.durationMs],
    ["strength", input.settings.strength],
    ["denoise", input.settings.denoise],
    ["audio", input.settings.audio],
  ]);
  if (!input.nativeH3 && input.settings.cfg !== undefined && input.settings.cfg !== null) values.set("cfg", input.settings.cfg);
  if (input.nativeH3) values.delete("strength");
  if (input.h3Turbo) {
    if (!input.nativeH3) throw new StudioApiError(422, "invalid_request", "Turbo requires native H3.");
    if (![4, 6, 8].includes(input.settings.turboSteps ?? 6)) throw new StudioApiError(422, "invalid_request", "Turbo steps must be 4, 6 or 8.");
    values.set("steps", input.settings.turboSteps ?? 6);
  }
  (input.namedParameters ?? []).forEach((item) => {
    if (!input.nativeH3 || (input.feihou && ["steps", "split_step", "sampler", "scheduler", "upscale_by", "inline_refmod"].includes(item.name))) { values.set(item.name, item.value); return; }
    if (["strength", "variation", "cfg"].includes(item.name)) return;
    if (!values.has(item.name) || values.get(item.name) !== item.value) {
      throw new StudioApiError(422, "invalid_request", "H3 named settings must match the selected video controls.");
    }
  });
  return Array.from(values, ([name, value]) => ({ name, value }));
}
function wireH3Lora(selection: VideoPlanInput["h3Lora"]): JsonRecord | null {
  if (selection == null) return null;
  if (!/^wad_[A-Za-z0-9_-]+$/.test(selection.adapterId) || !Number.isFinite(selection.strength) || selection.strength < 0 || selection.strength > 2) {
    throw new StudioApiError(422, "invalid_request", "Select an available H3 LoRA and a strength from 0 to 2.");
  }
  return { adapter_id: selection.adapterId, strength: selection.strength };
}
function wireH3Loras(selections: VideoPlanInput["h3Loras"]): JsonRecord[] | null {
  if (selections == null) return null;
  if (!Array.isArray(selections) || selections.length === 0 || selections.length > 8) {
    throw new StudioApiError(422, "invalid_request", "Select between 1 and 8 H3 LoRAs.");
  }
  const ids = new Set<string>();
  return selections.map((selection) => {
    const item = wireH3Lora(selection);
    if (!item) throw new StudioApiError(422, "invalid_request", "Select an available H3 LoRA and a strength from 0 to 2.");
    const adapterId = String(item.adapter_id);
    if (ids.has(adapterId)) throw new StudioApiError(422, "invalid_request", "H3 LoRA selections must not contain duplicates.");
    ids.add(adapterId);
    return item;
  });
}
function wireLocalLoras(selections: VideoPlanInput["localLoras"]): JsonRecord[] | null {
  if (selections == null) return null;
  if (!Array.isArray(selections) || selections.length === 0 || selections.length > 3) {
    throw new StudioApiError(422, "invalid_request", "Select between 1 and 3 local Wan LoRAs.");
  }
  const ids = new Set<string>();
  const stages = new Set<string>();
  return selections.map((selection) => {
    if (!/^wad_[A-Za-z0-9_-]{8,160}$/.test(selection.adapterId) || !Number.isFinite(selection.strength) || selection.strength < 0 || selection.strength > 2 || !["high", "low", "model"].includes(selection.stage)) {
      throw new StudioApiError(422, "invalid_request", "Select an available local Wan LoRA, stage, and strength from 0 to 2.");
    }
    if (ids.has(selection.adapterId) || stages.has(selection.stage)) throw new StudioApiError(422, "invalid_request", "Local LoRA selections must use unique adapters and stages.");
    ids.add(selection.adapterId); stages.add(selection.stage);
    return { adapter_id: selection.adapterId, strength: selection.strength, stage: selection.stage };
  });
}
function wireRecommendationRefs(refs: VideoPlanInput["recommendationPresetRefs"]): JsonRecord[] | undefined {
  if (!refs?.length) return undefined;
  return refs.map((ref) => {
    if (!/^pst_[A-Za-z0-9_-]{8,160}$/.test(ref.presetId) || (ref.presetRevision !== undefined && (!Number.isInteger(ref.presetRevision) || ref.presetRevision < 1)) || (ref.presetRevisionId !== undefined && !/^psr_[A-Za-z0-9_-]{8,160}$/.test(ref.presetRevisionId)) || (ref.checksum !== undefined && !/^[a-f0-9]{64}$/.test(ref.checksum))) {
      throw new StudioApiError(422, "invalid_request", "Video recommendation Preset pins are invalid.");
    }
    if (ref.presetRevision !== undefined && ref.presetRevisionId !== undefined) throw new StudioApiError(422, "invalid_request", "Video recommendation Preset pins must use one revision shape.");
    return { preset_id: ref.presetId, ...(ref.presetRevision !== undefined ? { preset_revision: ref.presetRevision } : {}), ...(ref.presetRevisionId !== undefined ? { preset_revision_id: ref.presetRevisionId } : {}), ...(ref.checksum !== undefined ? { checksum: ref.checksum } : {}) };
  });
}
export function wireRecommendationSwitches(switches: VideoPlanInput["recommendationSwitches"]): JsonRecord | undefined {
  if (!switches) return undefined;
  const model = switches.model ?? {};
  const loras = Object.fromEntries(Object.entries(switches.loras ?? {}).map(([id, value]) => {
    if (!/^wad_[A-Za-z0-9_-]+$/.test(id)) throw new StudioApiError(422, "invalid_request", "Video recommendation LoRA switch id is invalid.");
    return [id, { ...(value.settingsEnabled !== undefined ? { settings_enabled: value.settingsEnabled } : {}), ...(value.promptEnabled !== undefined ? { prompt_enabled: value.promptEnabled } : {}) }];
  }));
  return { model: { ...(model.settingsEnabled !== undefined ? { settings_enabled: model.settingsEnabled } : {}), ...(model.promptEnabled !== undefined ? { prompt_enabled: model.promptEnabled } : {}) }, loras };
}
function wireInput(input: VideoPlanInput, scope: { workspaceId: string; projectId: string }): JsonRecord {
  const provider = input.provider?.trim() || null;
  const model = input.model?.trim() || null;
  const workflow = input.workflow?.trim() || "";
  const workflowVersion = input.workflowVersion?.trim() || "";
  const renderProfile = (input.renderProfile ?? input.profile)?.trim() || "";
  const generationModel = (input.generationModel ?? input.model)?.trim() || null;
  const adapter = input.adapter?.trim() || null;
  const preset = input.preset?.trim() || null;
  if (input.h3Lora != null && input.h3Loras != null && input.h3Loras.length > 0) {
    throw new StudioApiError(422, "invalid_request", "h3Lora and h3Loras cannot be selected together.");
  }
  const h3Loras = wireH3Loras(input.h3Loras);
  const localLoras = wireLocalLoras(input.localLoras);
  const recommendationPresetRefs = wireRecommendationRefs(input.recommendationPresetRefs);
  const recommendationSwitches = wireRecommendationSwitches(input.recommendationSwitches);
  if (localLoras && (input.h3Lora != null || h3Loras)) throw new StudioApiError(422, "invalid_request", "Local and H3 LoRA selections cannot be combined.");
  return { ...(input.creationArtifactPin ? { creation_artifact_pin: { artifact_id: input.creationArtifactPin.artifactId, revision_id: input.creationArtifactPin.revisionId, revision_checksum: input.creationArtifactPin.revisionChecksum } } : {}), workspace_id: scope.workspaceId, project_id: scope.projectId, purpose: "video_prompt", mode: input.source, natural_request: input.source === "natural" ? input.request : undefined, ...(input.source === "manual" && input.prompt.trim() ? { prompt: input.prompt.trim() } : {}), provider_id: provider, model_id: model, ...(recommendationPresetRefs ? { recommendation_preset_refs: recommendationPresetRefs } : {}), ...(recommendationSwitches ? { recommendation_switches: recommendationSwitches } : {}), ...(input.source === "natural" ? { external_egress_approved: input.externalEgressApproved === true, ...(typeof input.maxCostMicros === "number" ? { max_cost_micros: input.maxCostMicros } : {}) } : {}), version_refs: input.source === "natural" ? input.versionRefs ?? null : null, workflow_selection: { ...(input.savedRefmod ? { saved_refmod: { refmod_id: input.savedRefmod.refmodId, revision: input.savedRefmod.revision, sha256: input.savedRefmod.sha256, source_checksum: input.savedRefmod.sourceChecksum } } : {}), ...(input.h3Turbo ? { generation_method: "h3_turbo", relay_hires: false } : {}), ...(input.h3VideoVae === "seamless_anime" ? { h3_video_vae: input.h3VideoVae } : {}), workflow_selector_id: workflow, workflow_version_id: workflowVersion, render_profile_id: renderProfile, generation_model_id: generationModel, adapter_id: adapter, ...(input.localVideoAdapterId ? { local_video_adapter_id: input.localVideoAdapterId } : {}), ...(localLoras ? { local_loras: localLoras } : {}), ...(h3Loras ? { h3_loras: h3Loras } : input.h3Lora == null ? {} : { h3_lora: wireH3Lora(input.h3Lora) }), pipeline_preset_id: preset, stage_settings: input.nativeH3 ? [] : input.stageSettings ?? [], named_parameters: wireNamedParameters(input), verified: true }, asset_bindings: input.bindings.map((binding, index) => wireBinding(binding, input.feihou ? Math.max(0, Number(binding.role.match(/_(\d+)$/)?.[1] ?? 1) - 1) : index)), ...(input.materialBindings?.length ? { material_bindings: input.materialBindings.map(({ handle, component_id, component_revision_id, checksum }) => ({ handle, component_id, component_revision_id, checksum })) } : {}), media_settings: { duration_ms: input.settings.durationMs, fps: input.settings.fps, width: input.settings.width ?? null, height: input.settings.height ?? null, codec: input.settings.codec, audio: { enabled: input.settings.audio, codec: input.nativeH3 ? (input.settings.audio ? "aac" : "none") : input.settings.audioCodec ?? (input.settings.audio ? "aac" : "none"), ...(!input.nativeH3 ? { sample_rate_hz: input.settings.sampleRateHz ?? null, channels: input.settings.channels ?? null } : {}) }, poster: { enabled: input.settings.posterEnabled ?? true, mode: input.settings.posterMode ?? "first_frame", timestamp_ms: input.settings.posterTimestampMs ?? null, asset_id: input.settings.posterAssetId ?? null, source_checksum: null }, ...(input.settings.postprocess ? { postprocess: input.settings.postprocess } : {}) }, idempotency_key: `video-${input.source}-${Date.now()}-${Math.random().toString(36).slice(2)}` };
}

function wireReuseInput(input: VideoReusePlanInput, scope: { workspaceId: string; projectId: string }): JsonRecord {
  const body = wireInput({
    creationArtifactPin: input.creationArtifactPin,
    savedRefmod: input.savedRefmod,
    h3VideoVae: input.h3VideoVae,
    h3Turbo: input.h3Turbo,
    feihou: input.feihou,
    source: "natural",
    nativeH3: input.nativeH3,
    request: input.naturalRequest,
    prompt: "",
    workflow: input.workflow,
    workflowVersion: input.workflowVersion,
    renderProfile: input.renderProfile,
    generationModel: input.generationModel ?? input.model,
    model: input.model,
    adapter: input.adapter,
    h3Lora: input.h3Lora,
    h3Loras: input.h3Loras,
    localVideoAdapterId: input.localVideoAdapterId,
    localLoras: input.localLoras,
    recommendationPresetRefs: input.recommendationPresetRefs,
    recommendationSwitches: input.recommendationSwitches,
    preset: input.preset,
    profile: input.profile,
    settings: input.settings,
    bindings: input.bindings,
    stageSettings: input.stageSettings,
    namedParameters: input.namedParameters,
    provider: input.provider,
    versionRefs: input.versionRefs,
  }, scope);
  // The source revision supplies prompt content; never send a copied provider
  // payload or a stale prompt string across the reuse boundary.
  delete body.mode;
  delete body.prompt;
  return {
    ...body,
    source_prompt_revision_id: input.sourcePromptRevisionId,
    expected_source_plan_checksum: input.expectedSourcePlanChecksum,
    expected_source_revision_checksum: input.expectedSourceRevisionChecksum,
    natural_request: input.naturalRequest,
    provider_id: input.provider,
    model_id: input.model,
    version_refs: input.versionRefs,
  };
}

function errorFor(status: number, payload: unknown): StudioApiError {
  const value = record(payload); const error = record(value.error);
  const code = stringValue(error.code ?? value.code);
  if (code === "video_settings_unsupported") return new StudioApiError(status, "invalid_request", "H3 settings are unsupported. Use the profile canvas, 24 fps, and 17k+5 frames; omit generic Strength, Variation, and audio sample-rate/channel overrides.");
  const normalized = code === "unauthorized" || code === "forbidden" || code === "not_found" || code === "invalid_request" || code === "conflict" ? code : status === 401 ? "unauthorized" : status === 403 ? "forbidden" : status === 404 ? "not_found" : status === 409 ? "conflict" : "request_error";
  return new StudioApiError(status, normalized, "Video operation is unavailable", status >= 500 || Boolean(error.retryable), stringValue(error.request_id ?? value.request_id) || undefined);
}

export function createHttpVideoApiClient(options: VideoApiClientOptions = {}): VideoApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, ""); const fetchImpl = options.fetchImpl ?? fetch;
  const h3LoraPresets = options.h3LoraPresets ?? createHttpH3LoraPresetClient(options);
  let workspaceId = options.workspaceId; let projectId = options.projectId;
  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers); ["x-role", "x-scope", "scope", "x-scope-context", "x-tenant-id", "x-principal-id", "x-session-id", "x-workspace-id", "x-project-id"].forEach((name) => headers.delete(name)); headers.set("Accept", "application/json"); if (init?.body) headers.set("Content-Type", "application/json"); const token = options.getToken?.(); if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { ...init, headers }); if (!response.ok) { let payload: unknown; try { payload = await response.json(); } catch { /* no body */ } throw errorFor(response.status, payload); } return response.status === 204 ? undefined as T : await response.json() as T;
  }
  async function ensureScope(): Promise<{ workspaceId: string; projectId: string }> {
    if (workspaceId && projectId) return { workspaceId, projectId };
    const session = await request<JsonRecord>("/api/v1/session"); const scope = record(session.scope);
    workspaceId = stringValue(scope.workspace_id, stringValue(session.workspace_id)); projectId = stringValue(scope.project_id, stringValue(session.project_id));
    if (!workspaceId || !projectId) throw new Error("Studio session scope is unavailable");
    return { workspaceId, projectId };
  }
  async function uploadAsset(file: File): Promise<VideoAssetUploadResult | string> {
    const headers = new Headers({ Accept: "application/json" });
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    headers.set("Content-Type", file.type || "application/octet-stream");
    if (file.name) headers.set("X-Asset-Label", file.name);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}/api/v1/assets/upload`, {
      method: "POST",
      body: file,
      headers,
    });
    let payload: unknown;
    try { payload = await response.json(); } catch { payload = undefined; }
    if (!response.ok) throw errorFor(response.status, payload);
    const value = record(payload);
    const id = stringValue(value.asset_id ?? value.assetId ?? value.id);
    if (!id) return value as VideoAssetUploadResult;
    return {
      assetId: id,
      label: stringValue(value.label ?? value.filename ?? value.name, file.name || "Uploaded media"),
      mediaKind: mediaKind(value.media_kind ?? value.media_type ?? value.kind, file.type),
      mimeType: stringValue(value.mime_type ?? value.mimeType, file.type || "application/octet-stream"),
      checksum: stringValue(value.checksum),
      contentUrl: stringValue(value.content_url ?? value.contentUrl) || `/api/v1/assets/${id}/content`,
      thumbnailUrl: stringValue(value.thumbnail_url ?? value.thumbnailUrl) || undefined,
      posterUrl: stringValue(value.poster_url ?? value.posterUrl) || undefined,
      state: value.state === "quarantined" || value.state === "uploading" || value.state === "trashed" ? value.state : "ready",
      width: typeof value.width === "number" ? value.width : undefined,
      height: typeof value.height === "number" ? value.height : undefined,
      durationMs: typeof value.duration_ms === "number" ? value.duration_ms : typeof value.durationMs === "number" ? value.durationMs : undefined,
    };
  }
  async function renameAsset(assetId: string, label: string): Promise<{ assetId: string; label: string; checksum?: string }> {
    const normalizedId = assetId.trim();
    const normalizedLabel = label.trim();
    if (!/^ast_[A-Za-z0-9_-]+$/.test(normalizedId) || !normalizedLabel) throw new StudioApiError(422, "invalid_request", "An asset id and name are required.");
    const value = record(await request<unknown>(`/api/v1/assets/${encodeURIComponent(normalizedId)}`, { method: "PATCH", body: JSON.stringify({ label: normalizedLabel }) }));
    const returnedId = stringValue(value.asset_id ?? value.assetId, normalizedId);
    const returnedLabel = stringValue(value.label, normalizedLabel);
    if (returnedId !== normalizedId || !returnedLabel) throw new StudioApiError(502, "request_error", "The renamed asset response was invalid.");
    return { assetId: returnedId, label: returnedLabel, checksum: stringValue(value.checksum) || undefined };
  }
  return {
    h3LoraPresets,
    async getCapabilities() { const mapped = mapCapabilities(await request<unknown>("/api/v1/video/capabilities")); try { return mergeAssistantCapabilities(mapped, await request<unknown>("/api/v1/assistant/capabilities")); } catch { return mapped; } },
    async getVideoCapabilities() { return mapCapabilities(await request<unknown>("/api/v1/video/capabilities")); },
    async getAssistantEnrichedCapabilities(video) { return mergeAssistantCapabilities(video, await request<unknown>("/api/v1/assistant/capabilities")); },
    async listProfiles() { const raw = await request<unknown>("/api/v1/video/profiles"); return array(record(raw).items ?? raw).map(mapProfile); },
    async listSavedRefmods() { const raw = record(await request<unknown>("/api/v1/video/refmods")); return array(raw.refmods).flatMap(item => { const v = record(item); const refmodId = stringValue(v.refmod_id), sha256 = stringValue(v.sha256), sourceChecksum = stringValue(v.source_checksum), sourceAssetId = stringValue(v.source_asset_id); const revision = numberValue(v.revision); return refmodId && revision > 0 && /^[a-f0-9]{64}$/.test(sha256) && /^[a-f0-9]{64}$/.test(sourceChecksum) && sourceAssetId ? [{ refmodId, revision, sha256, sourceChecksum, sourceAssetId, label: displayValue(v.label, "Saved RefMod"), variant: stringValue(v.variant) }] : []; }); },
    async listRefmodShareConnections() { const v = record(await request<unknown>("/api/v1/h3-productions/refmods/share-connections")); return array(v.connections).flatMap(item => { const entry = record(item), connectionId = stringValue(entry.connection_id), label = displayValue(entry.label, "CineGraph"); return /^cnx_[A-Za-z0-9_-]{8,60}$/.test(connectionId) ? [{ connectionId, label }] : []; }); },
    async shareSavedRefmod(connectionId, pin) { const v = record(await request<unknown>("/api/v1/h3-productions/refmods/share", { method: "POST", body: JSON.stringify({ ...(connectionId ? { connection_id: connectionId } : {}), saved_refmod: { refmod_id: pin.refmodId, revision: pin.revision, sha256: pin.sha256, source_checksum: pin.sourceChecksum } }) })); if (!/^cnx_[A-Za-z0-9_-]{8,60}$/.test(stringValue(v.connection_id)) || (connectionId && v.connection_id !== connectionId) || v.refmod_id !== pin.refmodId || v.revision !== pin.revision || v.sha256 !== pin.sha256 || v.source_checksum !== pin.sourceChecksum || !["full", "compressed"].includes(stringValue(v.variant)) || !stringValue(v.label)) throw new StudioApiError(502, "request_error", "Invalid RefMod handoff response."); return { connection_id: stringValue(v.connection_id), refmod_id: pin.refmodId, revision: pin.revision, sha256: pin.sha256, source_checksum: pin.sourceChecksum, variant: stringValue(v.variant), label: stringValue(v.label) }; },
    uploadAsset,
    uploadMedia: uploadAsset,
    renameAsset,
    async createNaturalPlan(input) { const scope = await ensureScope(); const value = record(await request<unknown>("/api/v1/video/plans/natural", { method: "POST", body: JSON.stringify(wireInput(input, scope)) })); return { jobId: idValue(value, ["video_job_id", "job_id", "id"], "vjob_unavailable"), status: mapJob(value).status, planId: stringValue(value.video_plan_id ?? value.plan_id) || undefined }; },
    async createManualPlan(input) { const scope = await ensureScope(); return mapPlan(await request<unknown>("/api/v1/video/plans/manual", { method: "POST", body: JSON.stringify(wireInput(input, scope)) }), input); },
    async reusePlan(planId, input) { const scope = await ensureScope(); return mapPlan(await request<unknown>(`/api/v1/video/plans/${encodeURIComponent(planId)}/reuse`, { method: "POST", body: JSON.stringify(wireReuseInput(input, scope)) })); },
    async getPlan(planId) { return mapPlan(await request<unknown>(`/api/v1/video/plans/${encodeURIComponent(planId)}`)); },
    async previewPlan(planId, input = {}) { return mapPreview(await request<unknown>(`/api/v1/video/plans/${encodeURIComponent(planId)}/preview`, { method: "POST", body: JSON.stringify({ idempotency_key: `video-preview-${Date.now()}`, expected_plan_checksum: input.expectedPlanChecksum ?? null }) }), planId); },
    async applyPreview(previewId, input = {}) { return mapApplication(await request<unknown>(`/api/v1/video/previews/${encodeURIComponent(previewId)}/apply`, { method: "POST", body: JSON.stringify({ idempotency_key: `video-apply-${Date.now()}`, expected_preview_checksum: input.expectedPreviewChecksum ?? "", confirmed: true }) })); },
    async confirmApplication(applicationId, input = {}) { return mapJob(await request<unknown>(`/api/v1/video/applications/${encodeURIComponent(applicationId)}/run`, { method: "POST", body: JSON.stringify({ proposal_checksum: input.proposalChecksum ?? "", idempotency_key: `video-run-${Date.now()}` }) })); },
    async getJob(jobId) { return mapJob(await request<unknown>(`/api/v1/video/jobs/${encodeURIComponent(jobId)}`)); },
    async getRelatedPreview(identity) {
      const { runId, outputVersionId, assetId, checksum } = identity;
      if (!/^run_[A-Za-z0-9_-]+$/.test(runId) || !/^outv_[A-Za-z0-9_-]+$/.test(outputVersionId)
          || !/^ast_[A-Za-z0-9_-]+$/.test(assetId) || !/^[a-f0-9]{64}$/.test(checksum)) return undefined;
      const scope = await ensureScope();
      const run = record(await request<unknown>(`/api/v1/jobs/${encodeURIComponent(runId)}`));
      const jobId = stringValue(run.video_job_id);
      const assets = array(run.output_asset_ids); const urls = array(run.output_asset_urls); const versions = array(run.output_version_ids);
      if (assets.length !== urls.length || !assets.every((id, index) => typeof id === "string" && /^ast_[A-Za-z0-9_-]+$/.test(id) && urls[index] === `/api/v1/assets/${id}/content`)) return undefined;
      if (run.job_id !== runId || run.workspace_id !== scope.workspaceId || run.project_id !== scope.projectId
          || run.status !== "succeeded" || run.purpose !== "video_prompt" || run.output_kind !== "video"
          || !/^vjob_[A-Za-z0-9_-]+$/.test(jobId) || assets[0] !== assetId || versions[0] !== outputVersionId) return undefined;
      const raw = record(await request<unknown>(`/api/v1/video/jobs/${encodeURIComponent(jobId)}`));
      if (raw.video_job_id !== jobId || raw.run_id !== runId || raw.workspace_id !== scope.workspaceId
          || raw.project_id !== scope.projectId || raw.status !== "succeeded") return undefined;
      const rows = array(raw.outputs); const primaryRow = record(rows[0]);
      const previewRows = rows.filter((item) => record(item).role === "video_preview");
      const previewRow = previewRows.length === 1 ? record(previewRows[0]) : {};
      if (primaryRow.workspace_id !== scope.workspaceId || primaryRow.project_id !== scope.projectId
          || previewRow.workspace_id !== scope.workspaceId || previewRow.project_id !== scope.projectId) return undefined;
      const job = mapJob(raw); const final = job.output; const preview = job.previewOutput;
      if (!final || !preview || final.runId !== runId || final.assetId !== assetId || final.outputVersionId !== outputVersionId
          || final.checksum !== checksum || !final.mimeType?.startsWith("video/") || !/^man_[A-Za-z0-9_-]+$/.test(final.manifestId ?? "") || preview.manifestId !== final.manifestId
          || !assets.includes(preview.assetId)) return undefined;
      return preview;
    },
    async listJobs() { const raw = await request<unknown>("/api/v1/video/jobs"); return array(record(raw).items ?? raw).map(mapJob); },
    async cancelJob(jobId) { return mapJob(await request<unknown>(`/api/v1/video/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST", body: JSON.stringify({ idempotency_key: `video-cancel-${Date.now()}` }) })); },
    async retryJob(jobId) { const current = await this.getJob(jobId); return mapJob(await request<unknown>(`/api/v1/video/jobs/${encodeURIComponent(jobId)}/retry`, { method: "POST", body: JSON.stringify({ idempotency_key: `video-retry-${Date.now()}`, expected_attempt: current.attempt ?? 0 }) })); },
    async listHistory(cursor) { const suffix = cursor ? `?cursor=${encodeURIComponent(cursor)}` : ""; const raw = record(await request<unknown>(`/api/v1/video/history${suffix}`)); return { items: array(raw.items).map((item) => { const value = record(item); return value.video_job_id || value.job_id || value.status === "running" ? mapJob(value) : mapPlan(value); }), nextCursor: stringValue(raw.next_cursor ?? raw.nextCursor) || undefined }; },
  };
}

/**
 * Deterministic local rehearsal.  Every capability is marked fake and the
 * workspace must display an explicit simulation-only banner; it is never
 * promoted to Ready or treated as production evidence.
 */
export function createFakeVideoApiClient(): VideoApiClient {
  let serial = 1; const plans = new Map<string, VideoPlan>(); const previews = new Map<string, VideoPreview>(); const applications = new Map<string, VideoApplication>(); const jobs = new Map<string, VideoJob>(); const uploadedLabels = new Map<string, string>();
  const fakeId = (prefix: string) => `${prefix}_fake_${serial++}`;
  const fakePromptProvenance = (input: VideoPlanInput, source: "generated" | "reused" = "generated", parentPromptRevisionId: string | null = null, inherited?: VideoPromptProvenance | null): VideoPromptProvenance => ({ source, promptGenerationJobId: fakeId("pgj"), promptDraftId: fakeId("pdr"), promptRevisionId: fakeId("prv"), parentPromptRevisionId, inputChecksum: inherited?.inputChecksum ?? "a".repeat(64), outputChecksum: inherited?.outputChecksum ?? "b".repeat(64), providerId: input.provider ?? inherited?.providerId ?? "llp_fake_video_00000001", modelId: input.model || inherited?.modelId || "lmd_fake_video_00000001", rawOutputRef: null, contextAssetIds: input.bindings.filter((binding) => (binding.sourceType ?? "asset") === "asset" && (binding.sourceId ?? binding.assetId)).map((binding) => (binding.sourceId ?? binding.assetId)!), contextOutputVersionIds: input.bindings.filter((binding) => binding.sourceType === "output_version" && (binding.sourceId ?? binding.outputVersionId ?? binding.assetId)).map((binding) => (binding.sourceId ?? binding.outputVersionId ?? binding.assetId)!), contextRefs: input.bindings.flatMap((binding) => { const sourceId = binding.sourceId ?? (binding.sourceType === "output_version" ? binding.outputVersionId : binding.assetId); return sourceId ? [{ sourceType: binding.sourceType === "output_version" ? "output_version" as const : "asset" as const, sourceId, role: "reference" as const }] : []; }) });
  const capabilities = (): VideoCapabilities => ({ capabilities: [{ key: "video_prompt", label: "Video prompt assistant", enabled: true, verification: "fake", evidence: "Local simulation" }, { key: "llp_fake_video_00000001", label: "Prompt LLM · simulation", enabled: true, verification: "fake", evidence: "Local simulation", providerId: "llp_fake_video_00000001", configured: true, available: true, status: "available" }, { key: "video_workflow", label: "Video workflow registry", enabled: true, verification: "fake", evidence: "Local simulation" }], workflows: [{ value: "workflow.video.general", label: "General Video · simulation", enabled: true, verification: "fake" }], models: [{ value: "model.video.simulation", label: "Video model · simulation", enabled: true, verification: "fake" }, { value: "lmd_fake_video_00000001", label: "Prompt model · simulation", enabled: true, verification: "fake", provider: "llp_fake_video_00000001", configured: true, available: true, status: "available" }], adapters: [{ value: "adapter.video.simulation", label: "Video adapter · simulation", enabled: true, verification: "fake" }], presets: [{ value: "preset.video.preview", label: "Preview · simulation", enabled: true, verification: "fake" }], stages: [{ key: "motion", label: "Motion", settings: [{ key: "variation", label: "Variation", value: 0.2, kind: "number", min: 0, max: 1, step: 0.05 }] }], versionRefs: { system_instruction: { system_instruction_version_id: "siv_video_fake01", version: 1, checksum: "a".repeat(64) }, few_shot_set: { few_shot_set_version_id: "fsv_video_fake01", version: 1, checksum: "b".repeat(64) }, output_format: { output_format_version_id: "ofv_video_fake01", version: 1, checksum: "c".repeat(64), purpose: "video_prompt" } }, refreshedAt: now() });
  const defaultSettings = (): VideoSettings => ({ durationMs: 5000, fps: 24, codec: "h264", audio: false, seed: 42, variation: 0.2, strength: 0.65, denoise: 0.35, stageValues: { variation: 0.2 } });
  return {
    async getCapabilities() { return capabilities(); },
    async listProfiles() { return [{ value: "profile.video.simulation", label: "General Video · simulation", enabled: true, verification: "fake", workflowSelectorId: "workflow.video.general", renderProfileId: "profile.video.simulation", modelId: "model.video.simulation", generationModelIds: ["model.video.simulation"], generationModelOptions: [{ id: "model.video.simulation", label: "Video model · simulation" }], stages: capabilities().stages, durationMs: 5000, fps: 24, codec: "h264", audio: false }]; },
    async uploadAsset(file: File) {
      const id = fakeId("ast");
      const mimeType = file.type || "application/octet-stream";
      const mediaKind = mimeType.startsWith("video/") ? "video" : mimeType.startsWith("audio/") ? "audio" : "picture";
      uploadedLabels.set(id, file.name || "Uploaded media");
      return { assetId: id, label: file.name || "Uploaded media", mediaKind, mimeType, checksum: "a".repeat(64), contentUrl: `/api/v1/assets/${id}/content`, state: "ready" as const };
    },
    async uploadMedia(file: File) {
      const id = fakeId("ast");
      const mimeType = file.type || "application/octet-stream";
      const mediaKind = mimeType.startsWith("video/") ? "video" : mimeType.startsWith("audio/") ? "audio" : "picture";
      uploadedLabels.set(id, file.name || "Uploaded media");
      return { assetId: id, label: file.name || "Uploaded media", mediaKind, mimeType, checksum: "a".repeat(64), contentUrl: `/api/v1/assets/${id}/content`, state: "ready" as const };
    },
    async renameAsset(assetId: string, label: string) {
      if (!uploadedLabels.has(assetId)) throw new StudioApiError(404, "not_found", "Asset is unavailable");
      const nextLabel = label.trim();
      if (!nextLabel) throw new StudioApiError(422, "invalid_request", "Asset name is required");
      uploadedLabels.set(assetId, nextLabel);
      return { assetId, label: nextLabel, checksum: "a".repeat(64) };
    },
    async createNaturalPlan(input) { const generatedPrompt = input.prompt.trim() || `Cinematic video: ${input.request ?? "a considered moving scene"}. Preserve the requested subject, camera motion, timing, and soundscape.`; const plan = await this.createManualPlan({ ...input, source: "natural", prompt: generatedPrompt }); const generated = { ...plan, promptProvenance: fakePromptProvenance(input) }; plans.set(generated.id, generated); const job: VideoJob = { id: fakeId("vjob"), status: "succeeded", progress: 100, label: "Video prompt plan · simulation", planId: generated.id, prompt: generated.prompt, workflow: generated.workflow, createdAt: now(), updatedAt: now() }; jobs.set(job.id, job); return { jobId: job.id, status: job.status, planId: generated.id }; },
    async createManualPlan(input) { const plan: VideoPlan = { id: fakeId("vpl"), source: input.source, status: "draft", label: input.prompt.slice(0, 56) || "Video plan · simulation", request: input.request ?? input.prompt, prompt: input.prompt, workflow: "General Video · simulation", model: "Video model · simulation", adapter: "Video adapter · simulation", preset: "Preview · simulation", profile: input.profile, h3Lora: input.h3Lora, settings: input.settings ?? defaultSettings(), bindings: input.bindings, materialBindings: input.materialBindings, verification: "fake", provider: displayValue(input.provider, "Video assistant · simulation"), fewShot: input.fewShot, outputFormat: input.outputFormat, createdAt: now(), updatedAt: now(), planChecksum: "c".repeat(64), provenance: ["Local simulation only", "No production Run evidence"], promptProvenance: null }; plans.set(plan.id, plan); return plan; },
    async reusePlan(planId, input) { const source = plans.get(planId); if (!source) throw new StudioApiError(404, "not_found", "Video plan is unavailable"); const provenance = source.promptProvenance; if (!provenance || provenance.promptRevisionId !== input.sourcePromptRevisionId || source.planChecksum !== input.expectedSourcePlanChecksum || provenance.outputChecksum !== input.expectedSourceRevisionChecksum) throw new StudioApiError(409, "conflict", "Video prompt revision lineage is stale"); const nextPrompt = input.naturalRequest.trim() && input.naturalRequest.trim() !== source.request?.trim() ? `${source.prompt} Requested change: ${input.naturalRequest.trim()}` : source.prompt; const nextInput: VideoPlanInput = { source: "natural", request: input.naturalRequest, prompt: nextPrompt, workflow: input.workflow, workflowVersion: input.workflowVersion, renderProfile: input.renderProfile, generationModel: input.generationModel ?? input.model, model: input.model, adapter: input.adapter, h3Lora: input.h3Lora, preset: input.preset, profile: input.profile, settings: input.settings, bindings: input.bindings, stageSettings: input.stageSettings, namedParameters: input.namedParameters, provider: input.provider, versionRefs: input.versionRefs }; const nextPlan: VideoPlan = { ...source, id: fakeId("vpl"), source: "natural", status: "draft", request: input.naturalRequest, prompt: nextPrompt, label: nextPrompt.slice(0, 56) || "Video plan · simulation", workflow: input.workflow || source.workflow, workflowVersion: input.workflowVersion, renderProfile: input.renderProfile, generationModel: input.generationModel ?? input.model, model: input.model, adapter: input.adapter, h3Lora: input.h3Lora, preset: input.preset, profile: input.profile, settings: input.settings, bindings: input.bindings, provider: displayValue(input.provider, "Video assistant · simulation"), updatedAt: now(), createdAt: now(), promptProvenance: fakePromptProvenance(nextInput, "reused", provenance.promptRevisionId, provenance) }; plans.set(nextPlan.id, nextPlan); return nextPlan; },
    async getPlan(planId) { const plan = plans.get(planId); if (!plan) throw new StudioApiError(404, "not_found", "Video plan is unavailable"); return plan; },
    async previewPlan(planId, input = {}) { const plan = await this.getPlan(planId); const preview: VideoPreview = { id: fakeId("vpv"), planId, prompt: input.prompt ?? plan.prompt, status: "valid", checks: [{ label: "Workflow capability", ok: true, detail: "Simulation only · no production evidence" }, { label: "Typed asset bindings", ok: plan.bindings.every((binding) => Boolean(binding.sourceId ?? (binding.sourceType === "output_version" ? binding.outputVersionId : binding.assetId))), detail: "Scoped Asset and immutable OutputVersion roles are preserved" }], createdAt: now() }; previews.set(preview.id, preview); return preview; },
    async applyPreview(previewId, _input = {}) { const preview = previews.get(previewId); if (!preview) throw new StudioApiError(404, "not_found", "Video preview is unavailable"); const plan = plans.get(preview.planId); const app: VideoApplication = { id: fakeId("vapp"), planId: preview.planId, previewId, status: "awaiting_confirmation", workflow: plan?.workflow ?? "General Video · simulation", model: plan?.model ?? "Video model · simulation", adapter: plan?.adapter, preset: plan?.preset, createdAt: now(), proposalChecksum: preview.previewChecksum ?? "fake-preview-checksum" }; applications.set(app.id, app); return app; },
    async confirmApplication(applicationId) { const app = applications.get(applicationId); if (!app) throw new StudioApiError(404, "not_found", "Video application is unavailable"); const job: VideoJob = { id: fakeId("vjob"), status: "succeeded", progress: 100, label: "Video output · simulation", planId: app.planId, applicationId: app.id, workflow: app.workflow, createdAt: now(), updatedAt: now(), output: { assetRoute: "/api/v1/assets/fake_video_output/content", posterRoute: "/api/v1/assets/fake_video_output/poster", durationMs: 5000, fps: 24, codec: "h264", hasAudio: false, width: 1280, height: 720, label: "Video output · simulation" }, provenance: ["Local simulation only", "No production Run evidence"] }; jobs.set(job.id, job); applications.set(applicationId, { ...app, status: "confirmed" as const, runId: job.id }); return job; },
    async getJob(jobId) { const job = jobs.get(jobId); if (!job) throw new StudioApiError(404, "not_found", "Video job is unavailable"); return job; },
    async listJobs() { return Array.from(jobs.values()).sort((a, b) => b.createdAt.localeCompare(a.createdAt)); },
    async cancelJob(jobId) { const job = await this.getJob(jobId); const next = { ...job, status: "cancelled" as const, updatedAt: now(), message: "Simulation cancelled" }; jobs.set(jobId, next); return next; },
    async retryJob(jobId) { const job = await this.getJob(jobId); const next = { ...job, status: "queued" as const, progress: 0, updatedAt: now(), message: undefined }; jobs.set(jobId, next); return next; },
    async listHistory() { return { items: [...Array.from(plans.values()), ...Array.from(jobs.values())].sort((a, b) => b.createdAt.localeCompare(a.createdAt)), nextCursor: undefined }; },
  };
}
