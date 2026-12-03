import { StudioApiError } from "./client";
import type { AuthTransport } from "./auth";
import type {
  AssistantCapability,
  AssistantProviderStatus,
  AssistantRuntime,
  LLMApiClient,
} from "./llmTypes";

export interface LLMApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
  workspaceId?: string;
  projectId?: string;
  workflowSelectorId?: string;
}

type JsonRecord = Record<string, unknown>;
interface ErrorEnvelope { error?: { code?: string; request_id?: string; retryable?: boolean } }

function jsonRecord(value: unknown): JsonRecord {
  return value && typeof value === "object" && !Array.isArray(value) ? value as JsonRecord : {};
}

function readString(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function readNumber(value: unknown, fallback = 0): number {
  return typeof value === "number" ? value : fallback;
}

function readOptionalNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function normalizeCatalog(raw: unknown): AssistantCapability["catalog"] {
  const value = jsonRecord(raw);
  const nested = jsonRecord(value.catalog ?? value.catalog_status ?? value.catalogState);
  const status = readString(nested.status, typeof value.catalog_status === "string" ? value.catalog_status : "");
  if (!status) return undefined;
  const source = readString(nested.source, readString(nested.catalog_source, readString(value.catalog_source))) || undefined;
  const fetchedAt = readString(nested.fetched_at, readString(nested.fetchedAt, readString(value.fetched_at, readString(value.fetchedAt)))) || undefined;
  const expiresAt = readString(nested.expires_at, readString(nested.expiresAt, readString(value.expires_at, readString(value.expiresAt)))) || undefined;
  const errorCode = readString(nested.error_code, readString(nested.errorCode, readString(value.error_code, readString(value.errorCode)))) || undefined;
  return { source, status, fetchedAt, expiresAt, errorCode };
}

export function capabilityRunnable(capability: Pick<AssistantCapability, "enabled" | "verification" | "configured" | "available" | "status" | "deprecated" | "catalog">): boolean {
  if (!capability.enabled) return false;
  if (capability.verification === "fake") return true;
  if (capability.deprecated === true || (typeof capability.deprecated === "string" && capability.deprecated.trim())) return false;
  if (capability.catalog?.status === "unavailable") return false;
  if (capability.status === "needs_api_key" || capability.status === "not_configured" || capability.status === "unavailable" || capability.status === "error") return false;
  if (capability.status === "blocked" && capability.available !== true) return false;
  return (
    capability.verification === "verified"
    || (capability.verification === "configured" && capability.configured === true && capability.available === true)
  ) && capability.available !== false;
}

export type ImagePromptProfileId = "sdxl" | "anima" | "novelai" | "flux" | "qwen" | "openai_image" | "moss_image" | "moss_serenity" | "generic_image";

export interface PromptProfileModelHint {
  baseModelLabel?: string;
  familyId?: string;
  familyLabel?: string;
  providerFamily?: string;
  engineLabel?: string;
  executorKind?: string;
}

/**
 * 画像モデル選択からPrompt Profile IDを解決する。サーバーの
 * `resolve_prompt_profile` と同じ優先順（base model → family → provider → executor）
 * で照合し、Prompt LLMへ出力先の記法ヒントとして渡す。ID欠落時は表示labelも補助的に使う。
 */
export function resolveImagePromptProfileId(model: PromptProfileModelHint): ImagePromptProfileId {
  const values = [model.baseModelLabel, model.familyId, model.familyLabel, model.providerFamily, model.engineLabel, model.executorKind]
    .map((value) => (value ?? "").trim().toLowerCase().replace(/[- ]/g, "_"));
  for (const value of values) {
    if (!value) continue;
    if (value.includes("anima")) return "anima";
    if (value.includes("novelai") || value === "nai" || value === "novel_ai") return "novelai";
    if (value.includes("illustrious") || value.includes("sdxl") || value.includes("stable_diffusion_xl")) return "sdxl";
    if (value.includes("serenity")) return "moss_serenity";
    if (value.includes("moss")) return "moss_image";
    if (value.includes("flux")) return "flux";
    if (value.includes("qwen")) return "qwen";
    if (value.includes("openai") || value === "chatgpt") return "openai_image";
  }
  return "generic_image";
}

/**
 * Choose one server-preferred capability for automatic initialization.
 *
 * A local provider can expose several profiles (for example the normal Qwen
 * profile and its Heretic compatibility profile). The catalog order and an
 * explicit server `default` decide which one may be selected automatically;
 * sibling local profiles remain available for explicit user selection only.
 * The readiness predicate is injected by callers because simulation hosts
 * have a narrower fake-capability policy than the production runtime.
 */
export function selectAutomaticAssistantCapability(
  capabilities: readonly AssistantCapability[],
  isRunnable: (capability: AssistantCapability) => boolean = capabilityRunnable,
): AssistantCapability | undefined {
  const modelRows = capabilities.filter((capability) => Boolean(capability.modelId));
  const preferredLocalByProvider = new Map<string, AssistantCapability>();
  for (const capability of modelRows) {
    if (capability.providerKind !== "local_openai" || !capability.providerId) continue;
    const current = preferredLocalByProvider.get(capability.providerId);
    if (!current || (capability.default === true && current.default !== true)) preferredLocalByProvider.set(capability.providerId, capability);
  }
  const automaticCandidates = modelRows.filter((capability) => (
    capability.providerKind !== "local_openai"
    || preferredLocalByProvider.get(capability.providerId ?? "") === capability
  ));
  return automaticCandidates.find((capability) => capability.default === true && isRunnable(capability))
    ?? automaticCandidates.find((capability) => isRunnable(capability));
}

function normalizeVersionRefs(raw: unknown, purpose = "image_prompt"): JsonRecord | undefined {
  const candidates: JsonRecord[] = Array.isArray(raw)
    ? raw.map(jsonRecord)
    : raw && typeof raw === "object" ? [jsonRecord(raw)] : [];
  const selected = candidates.find((entry) => !readString(entry.purpose) || readString(entry.purpose) === purpose);
  if (!selected) return undefined;
  const ref = (value: unknown, idKey: string): JsonRecord | undefined => {
    const entry = jsonRecord(value);
    const id = readString(entry[idKey]);
    const version = readNumber(entry.version);
    const checksum = readString(entry.checksum);
    if (!id || version < 1 || !/^[a-f0-9]{64}$/.test(checksum)) return undefined;
    return { [idKey]: id, version, checksum };
  };
  const systemInstruction = ref(selected.system_instruction, "system_instruction_version_id");
  const fewShotSet = ref(selected.few_shot_set, "few_shot_set_version_id");
  const outputFormat = ref(selected.output_format, "output_format_version_id");
  if (!systemInstruction || !fewShotSet || !outputFormat) return undefined;
  outputFormat.purpose = readString(jsonRecord(selected.output_format).purpose, purpose);
  return { system_instruction: systemInstruction, few_shot_set: fewShotSet, output_format: outputFormat };
}

export function mapAssistantCapabilities(raw: unknown): AssistantCapability[] {
  const record = jsonRecord(raw);
  const providers = Array.isArray(record.providers) ? record.providers : [];
  return providers.flatMap((item, index) => {
    const value = jsonRecord(item);
    const evidence = jsonRecord(value.evidence);
    const verification = readString(evidence.verification, readString(value.verification, value.kind === "fake" ? "fake" : "unverified")) as AssistantCapability["verification"];
    // Newer catalog projections may include both internal and public values
    // during a rolling restart. Prefer the server-issued public alias so a
    // selected profile (including normal/Heretic local profiles) is sent back
    // exactly as catalogued; never derive an ID from a label or path.
    const providerId = readString(value.public_provider_id, readString(value.provider_id, `provider-${index + 1}`));
    const providerLabel = readString(value.label, "Assistant provider");
    const providerConfigured = typeof value.configured === "boolean" ? value.configured : undefined;
    const providerAvailable = typeof value.available === "boolean" ? value.available : undefined;
    const providerStatus = readString(value.status) as AssistantCapability["status"];
    const providerKind = readString(value.provider_kind, readString(value.kind)) as AssistantCapability["providerKind"];
    const providerRequiresCredential = typeof value.requires_credential === "boolean" ? value.requires_credential : undefined;
    const providerRequiresExternalEgress = typeof value.requires_external_egress === "boolean" ? value.requires_external_egress : undefined;
    const providerManagedRuntime = typeof value.managed_runtime === "boolean" ? value.managed_runtime : undefined;
    const providerSupportsCostBudget = typeof value.supports_cost_budget === "boolean" ? value.supports_cost_budget : undefined;
    const providerDefaultMaxCostMicros = typeof value.default_max_cost_micros === "number" ? value.default_max_cost_micros : undefined;
    const providerReasoningEfforts = Array.isArray(value.reasoning_efforts) ? value.reasoning_efforts.filter((entry): entry is string => typeof entry === "string") : undefined;
    const providerDefaultReasoningEffort = readString(value.default_reasoning_effort) || undefined;
    const providerVersionRefs = normalizeVersionRefs(value.version_refs, "image_prompt");
    const providerCatalog = normalizeCatalog(value);
    const models = Array.isArray(value.models) ? value.models.map((model) => {
      const modelValue = jsonRecord(model);
      const modelEvidence = jsonRecord(modelValue.evidence);
      const modelVerification = readString(modelEvidence.verification, readString(modelValue.verification, verification)) as AssistantCapability["verification"];
      const modelConfigured = typeof modelValue.configured === "boolean" ? modelValue.configured : providerConfigured;
      const modelAvailable = typeof modelValue.available === "boolean" ? modelValue.available : providerAvailable;
      const modelStatus = readString(modelValue.status, providerStatus) as AssistantCapability["status"];
      const modelReasoningEfforts = Array.isArray(modelValue.reasoning_efforts) ? modelValue.reasoning_efforts.filter((entry): entry is string => typeof entry === "string") : providerReasoningEfforts;
      const modelDefaultReasoningEffort = readString(modelValue.default_reasoning_effort, providerDefaultReasoningEffort ?? "") || undefined;
      const modelCatalog = normalizeCatalog(modelValue) ?? providerCatalog;
      const modelMaxContextTokens = readOptionalNumber(modelValue.max_context_tokens ?? modelValue.maxContextTokens);
      const modelDeprecated = typeof modelValue.deprecated === "boolean" || typeof modelValue.deprecated === "string" ? modelValue.deprecated : undefined;
      const modelReplacedBy = readString(modelValue.replaced_by, readString(modelValue.replacedBy)) || undefined;
      const modelStale = typeof modelValue.stale === "boolean" ? modelValue.stale : modelCatalog?.status === "stale";
      return {
        id: readString(modelValue.public_model_id, readString(modelValue.model_id, readString(modelValue.public_id, readString(modelValue.id, `model-${index + 1}`)))),
        label: readString(modelValue.label, "Assistant model"),
        enabled: value.server_issued === true && modelValue.server_issued === true && modelValue.enabled === true,
        verification: modelVerification,
        capabilities: Array.isArray(modelValue.capabilities) ? modelValue.capabilities.filter((entry): entry is string => typeof entry === "string") : [],
        default: modelValue.default === true,
        configured: modelConfigured,
        available: modelAvailable,
        status: modelStatus,
        reason: readString(modelValue.reason) || undefined,
        maxContextTokens: modelMaxContextTokens,
        deprecated: modelDeprecated,
        replacedBy: modelReplacedBy,
        stale: modelStale,
        catalog: modelCatalog,
        reasoningEfforts: modelReasoningEfforts,
        defaultReasoningEffort: modelDefaultReasoningEffort,
      };
    }) : [];
    const base: AssistantCapability = {
      key: providerId,
      label: providerLabel,
      enabled: value.server_issued === true && value.enabled === true,
      verification,
      default: value.default === true,
      configured: providerConfigured,
      available: providerAvailable,
      status: providerStatus,
      reason: readString(value.reason) || undefined,
      evidence: readString(evidence.source),
      providerId,
      providerKind,
      requiresCredential: providerRequiresCredential,
      requiresExternalEgress: providerRequiresExternalEgress,
      managedRuntime: providerManagedRuntime,
      supportsCostBudget: providerSupportsCostBudget,
      defaultMaxCostMicros: providerDefaultMaxCostMicros,
      reasoningEfforts: providerReasoningEfforts,
      defaultReasoningEffort: providerDefaultReasoningEffort,
      catalog: providerCatalog,
      stale: typeof value.stale === "boolean" ? value.stale : providerCatalog?.status === "stale",
      models,
      versionRefs: providerVersionRefs,
    };
    return [base, ...models.map((model) => ({
      key: `${providerId}:${model.id}`,
      label: model.label,
      enabled: base.enabled && model.enabled,
      verification: model.verification,
      default: model.default,
      configured: model.configured,
      available: model.available,
      status: model.status,
      reason: model.reason,
      evidence: base.evidence,
      providerId,
      modelId: model.id,
      providerKind,
      requiresCredential: providerRequiresCredential,
      requiresExternalEgress: providerRequiresExternalEgress,
      managedRuntime: providerManagedRuntime,
      supportsCostBudget: providerSupportsCostBudget,
      defaultMaxCostMicros: providerDefaultMaxCostMicros,
      reasoningEfforts: model.reasoningEfforts,
      defaultReasoningEffort: model.defaultReasoningEffort,
      catalog: model.catalog ?? providerCatalog,
      maxContextTokens: model.maxContextTokens,
      deprecated: model.deprecated,
      replacedBy: model.replacedBy,
      stale: model.stale,
      models: [model],
      versionRefs: providerVersionRefs,
    } satisfies AssistantCapability))];
  });
}

/** Capability/runtime adapter only. Prompt artifacts and Assistant revisions
 * belong to the typed Creation Artifacts and Assistant Editing clients. */
export function createHttpLLMApiClient(options: LLMApiClientOptions = {}): LLMApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  let workspaceId = options.workspaceId;
  let projectId = options.projectId;
  let workflowSelectorId = options.workflowSelectorId;
  let runtimeProviderId: string | undefined;
  let runtimeModelId: string | undefined;
  let runtimeProfileId: string | undefined;
  let runtimeWorkflowVersionId: string | undefined;
  let runtimeVersionRefs: JsonRecord | undefined;
  let runtimeVerification: AssistantCapability["verification"] = "unverified";
  let runtimeConfigured: boolean | undefined;
  let runtimeAvailable: boolean | undefined;
  let runtimeStatus: AssistantProviderStatus | undefined;
  let runtimeReason: string | undefined;
  let runtimeProviderKind: AssistantCapability["providerKind"];
  let runtimeRequiresCredential: boolean | undefined;
  let runtimeRequiresExternalEgress: boolean | undefined;
  let runtimeManagedRuntime: boolean | undefined;
  let runtimeSupportsCostBudget: boolean | undefined;
  let runtimeDefaultMaxCostMicros: number | undefined;
  let runtimeReasoningEfforts: AssistantCapability["reasoningEfforts"];
  let runtimeDefaultReasoningEffort: AssistantCapability["defaultReasoningEffort"];
  let lastCapabilities: AssistantCapability[] = [];
  let lastCapabilitiesRaw: unknown;
  let capabilitiesLoaded = false;

  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    ["x-role", "x-scope", "scope", "x-scope-context", "x-tenant-id", "x-principal-id", "x-session-id", "x-workspace-id", "x-project-id"].forEach((name) => headers.delete(name));
    headers.set("Accept", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { ...init, headers });
    if (!response.ok) {
      let body: ErrorEnvelope | undefined;
      try { body = await response.json() as ErrorEnvelope; } catch { body = undefined; }
      const code = response.status === 401 ? "unauthorized" : response.status === 403 ? "forbidden" : response.status === 404 ? "not_found" : response.status === 422 ? "invalid_request" : response.status === 409 ? "conflict" : "request_error";
      const message = code === "unauthorized" ? "Authentication is required to use the Studio." : code === "forbidden" ? "This Studio session does not have access to that resource." : code === "not_found" ? "The requested Studio resource was not found." : code === "invalid_request" ? "The Studio request could not be accepted." : code === "conflict" ? "The Studio resource changed; reload before continuing." : "The Studio request could not be completed.";
      throw new StudioApiError(response.status, code, message, body?.error?.retryable ?? false, body?.error?.request_id);
    }
    if (response.status === 204) return undefined as T;
    return await response.json() as T;
  }

  const ensureRuntime = async (force = false): Promise<AssistantRuntime> => {
    if (!force && workspaceId && projectId && runtimeProviderId && runtimeModelId) {
      return { workspaceId, projectId, providerId: runtimeProviderId, modelId: runtimeModelId, selectorId: workflowSelectorId, profileId: runtimeProfileId, workflowVersionId: runtimeWorkflowVersionId, verification: runtimeVerification, configured: runtimeConfigured, available: runtimeAvailable, status: runtimeStatus, reason: runtimeReason, providerKind: runtimeProviderKind, requiresCredential: runtimeRequiresCredential, requiresExternalEgress: runtimeRequiresExternalEgress, managedRuntime: runtimeManagedRuntime, supportsCostBudget: runtimeSupportsCostBudget, defaultMaxCostMicros: runtimeDefaultMaxCostMicros, reasoningEfforts: runtimeReasoningEfforts, defaultReasoningEffort: runtimeDefaultReasoningEffort, versionRefs: runtimeVersionRefs };
    }
    const session = await request<{ scope?: { workspace_id?: string; project_id?: string | null }; workspace_id?: string; project_id?: string }>("/api/v1/session");
    workspaceId = readString(jsonRecord(session.scope).workspace_id, readString(session.workspace_id));
    projectId = readString(jsonRecord(session.scope).project_id, readString(session.project_id));
    if (!workspaceId || !projectId) throw new Error("Studio session scope is unavailable");
    const rawCapabilities = capabilitiesLoaded
      ? lastCapabilitiesRaw
      : await request<unknown>("/api/v1/assistant/capabilities");
    if (!capabilitiesLoaded) {
      lastCapabilitiesRaw = rawCapabilities;
      lastCapabilities = mapAssistantCapabilities(rawCapabilities);
      capabilitiesLoaded = true;
    }
    const modelCapabilities = lastCapabilities.filter((capability) => capability.modelId);
    const selected = selectAutomaticAssistantCapability(modelCapabilities)
      ?? modelCapabilities.find((capability) => capability.default === true)
      ?? modelCapabilities[0];
    if (!selected?.providerId || !selected.modelId) {
      // Do not pin an empty 200 catalog in this client. Canvas Agent turns
      // that failure into an empty selector; after a transient server-side
      // catalog/config change, the next normal read must be able to recover.
      lastCapabilities = [];
      lastCapabilitiesRaw = undefined;
      capabilitiesLoaded = false;
      throw new Error("No server-issued assistant provider is available");
    }
    runtimeProviderId = selected.providerId;
    runtimeModelId = selected.modelId;
    runtimeConfigured = selected.configured;
    runtimeAvailable = selected.available;
    runtimeStatus = selected.status;
    runtimeReason = selected.reason;
    runtimeProviderKind = selected.providerKind;
    runtimeRequiresCredential = selected.requiresCredential;
    runtimeRequiresExternalEgress = selected.requiresExternalEgress;
    runtimeManagedRuntime = selected.managedRuntime;
    runtimeSupportsCostBudget = selected.supportsCostBudget;
    runtimeDefaultMaxCostMicros = selected.defaultMaxCostMicros;
    runtimeReasoningEfforts = selected.reasoningEfforts;
    runtimeDefaultReasoningEffort = selected.defaultReasoningEffort;
    const rawRecord = jsonRecord(rawCapabilities);
    const firstProvider = jsonRecord(Array.isArray(rawRecord.providers) ? rawRecord.providers[0] : undefined);
    runtimeVersionRefs = selected.versionRefs ?? normalizeVersionRefs(rawRecord.version_refs ?? firstProvider.version_refs, "image_prompt");
    try {
      const profiles = await request<unknown>("/api/v1/render-profiles");
      const profileCandidate = jsonRecord(profiles).items;
      const profileRows: unknown[] = Array.isArray(profiles) ? profiles : Array.isArray(profileCandidate) ? profileCandidate : [];
      const ready = profileRows.map(jsonRecord).find((profile: JsonRecord) => profile.enabled === true && profile.available === true && readString(profile.verification) === "verified");
      if (ready) {
        runtimeProfileId = readString(ready.render_profile_id);
        runtimeWorkflowVersionId = readString(ready.workflow_version_id) || undefined;
        const resolved = await request<{ selector_id?: string; preflight?: "ready" | "warning" | "disabled"; workflow_version_id?: string }>("/api/v1/workflow-selectors/resolve", { method: "POST", body: JSON.stringify({ render_profile_id: runtimeProfileId, required_capability_ids: [] }) });
        if (!resolved.preflight || resolved.preflight === "ready") {
          workflowSelectorId = readString(resolved.selector_id) || workflowSelectorId;
          runtimeWorkflowVersionId = readString(resolved.workflow_version_id) || runtimeWorkflowVersionId;
        }
      }
    } catch {
      // Capability/runtime discovery remains usable when optional profile
      // discovery is temporarily unavailable; generation owners fail closed.
    }
    runtimeVerification = selected.verification;
    return { workspaceId, projectId, providerId: runtimeProviderId, modelId: runtimeModelId, selectorId: workflowSelectorId, profileId: runtimeProfileId, workflowVersionId: runtimeWorkflowVersionId, verification: runtimeVerification, configured: runtimeConfigured, available: runtimeAvailable, status: runtimeStatus, reason: runtimeReason, providerKind: runtimeProviderKind, requiresCredential: runtimeRequiresCredential, requiresExternalEgress: runtimeRequiresExternalEgress, managedRuntime: runtimeManagedRuntime, supportsCostBudget: runtimeSupportsCostBudget, defaultMaxCostMicros: runtimeDefaultMaxCostMicros, reasoningEfforts: runtimeReasoningEfforts, defaultReasoningEffort: runtimeDefaultReasoningEffort, versionRefs: runtimeVersionRefs };
  };

  const invalidateRuntime = () => {
    runtimeProviderId = undefined;
    runtimeModelId = undefined;
    runtimeProfileId = undefined;
    runtimeWorkflowVersionId = undefined;
    runtimeVersionRefs = undefined;
    runtimeVerification = "unverified";
    runtimeConfigured = undefined;
    runtimeAvailable = undefined;
    runtimeStatus = undefined;
    runtimeReason = undefined;
    runtimeProviderKind = undefined;
    runtimeRequiresCredential = undefined;
    runtimeRequiresExternalEgress = undefined;
    runtimeManagedRuntime = undefined;
    runtimeSupportsCostBudget = undefined;
    runtimeDefaultMaxCostMicros = undefined;
    runtimeReasoningEfforts = undefined;
    runtimeDefaultReasoningEffort = undefined;
    workflowSelectorId = undefined;
    lastCapabilities = [];
    lastCapabilitiesRaw = undefined;
    capabilitiesLoaded = false;
  };

  return {
    invalidateRuntime,
    async getRuntime() { return ensureRuntime(); },
    async getAssistantCapabilities() { await ensureRuntime(); return lastCapabilities; },
    async refreshAssistantCapabilities() {
      const rawCapabilities = await request<unknown>("/api/v1/assistant/capabilities?refresh=true");
      const mapped = mapAssistantCapabilities(rawCapabilities);
      lastCapabilitiesRaw = rawCapabilities;
      lastCapabilities = mapped;
      capabilitiesLoaded = true;
      return mapped;
    },
  };
}

/** Deterministic capability fixture for component tests and explicit local
 * simulation. Durable prompt editing is exercised by the canonical fake
 * AssistantEditingApiClient instead. */
export function createFakeLLMApiClient(): LLMApiClient {
  const capabilities: AssistantCapability[] = [
    {
      key: "assistant-editing",
      label: "Assistant editing",
      enabled: false,
      verification: "fake",
      evidence: "Simulation adapter",
      providerId: "fake-assistant-provider",
      models: [{ id: "fake-assistant-model", label: "Assistant simulation", enabled: false, verification: "fake", capabilities: ["assistant_editing"] }],
    },
  ];
  return {
    invalidateRuntime() { /* simulation capability state is immutable */ },
    async getRuntime() { return { workspaceId: "wsp_fake_scope", projectId: "prj_fake_scope", providerId: "fake-assistant-provider", modelId: "fake-assistant-model", verification: "fake" as const }; },
    async getAssistantCapabilities() { return capabilities; },
    async refreshAssistantCapabilities() { return capabilities; },
  };
}
