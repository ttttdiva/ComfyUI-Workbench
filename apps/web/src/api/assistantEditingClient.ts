import { StudioApiError } from "./client";
import type { ApiClientOptions } from "./client";
import type { AssistantCapability } from "./llmTypes";
import { mapAssistantCapabilities } from "./llmClient";
import type {
  AssistantArtifact,
  AssistantDiagnostic,
  AssistantDiagnosticKind,
  AssistantEditProposalView,
  AssistantRevision,
  AssistantSessionView,
  AssistantTurnView,
  CreativePrompt,
  GenerationReferencePin,
  ImageCreativePrompt,
  ReferencePlanItem,
  VideoCreativePrompt,
} from "./assistantEditingTypes";

export interface AssistantSessionWithTurns extends AssistantSessionView {
  turns: AssistantTurnView[];
  assistantSelection?: { providerId: string; modelId: string };
}

export interface AssistantSessionCreateInput {
  artifactId: string;
  sessionId?: string;
  media?: "image" | "video" | "h3";
  idempotencyKey?: string;
}

export interface AssistantProposalCreateInput {
  sessionId: string;
  instruction: string;
  baseRevisionId: string;
  baseRevisionChecksum: string;
  idempotencyKey: string;
  projectConstraints?: string[];
  providerId?: string;
  modelId?: string;
  externalEgressApproved?: boolean;
  maxCostMicros?: number;
  instructionProfile?: "general" | "nsfw";
  targetPromptProfileId?: string;
  materialBindings?: import("../MaterialMentionTextarea").MaterialBinding[];
  activeReferenceModes?: string[];
}

export interface AssistantProposalApplyInput {
  expectedBaseRevisionId?: string;
  expectedBaseRevisionChecksum?: string;
  idempotencyKey?: string;
}

export interface AssistantStartOverInput {
  canonicalPrompt: Record<string, unknown> | CreativePrompt;
  expectedRevisionId: string;
  expectedRevisionChecksum: string;
  references?: GenerationReferencePin[];
  settings?: Record<string, unknown>;
  idempotencyKey?: string;
}

export interface AssistantEditingApiClient {
  /** Server-owned Prompt LLM catalog for Assistant/Image/Video selection. */
  getCapabilities?(): Promise<AssistantCapability[]>;
  getArtifact(artifactId: string): Promise<AssistantArtifact>;
  createSession(input: AssistantSessionCreateInput): Promise<AssistantSessionView>;
  getSession(sessionId: string, options?: { limit?: number }): Promise<AssistantSessionWithTurns>;
  getLatestSession?(artifactId: string): Promise<AssistantSessionWithTurns | undefined>;
  createProposal(input: AssistantProposalCreateInput, options?: { signal?: AbortSignal }): Promise<AssistantEditProposalView>;
  getProposal(proposalId: string): Promise<AssistantEditProposalView>;
  applyProposal(proposalId: string, input?: AssistantProposalApplyInput): Promise<AssistantEditProposalView>;
  discardProposal(proposalId: string): Promise<AssistantEditProposalView>;
  startOver(artifactId: string, input: AssistantStartOverInput): Promise<AssistantArtifact>;
}

type WireRecord = Record<string, unknown>;

function valueOf(record: WireRecord | undefined, ...keys: string[]): unknown {
  if (!record) return undefined;
  for (const key of keys) if (record[key] !== undefined) return record[key];
  return undefined;
}

function stringValue(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function stringArray(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : [];
}

function recordValue(value: unknown): WireRecord {
  return value && typeof value === "object" && !Array.isArray(value) ? value as WireRecord : {};
}

function hasOwn(value: WireRecord, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(value, key);
}

function invalidCanonicalPrompt(media: string): Error {
  return new Error(`Assistant ${media} prompt is not canonical`);
}

function mapReference(value: unknown): GenerationReferencePin {
  const row = recordValue(value);
  return {
    reference_id: stringValue(valueOf(row, "reference_id", "referenceId", "source_id", "sourceId")),
    checksum: stringValue(valueOf(row, "checksum", "checksum_override")),
    role: stringValue(valueOf(row, "role"), "reference"),
    source_type: (stringValue(valueOf(row, "source_type", "sourceType"), "external") as GenerationReferencePin["source_type"]),
  };
}

function mapCreativePrompt(value: unknown, media?: string): CreativePrompt | Record<string, unknown> {
  const row = recordValue(value);
  const kind = stringValue(valueOf(row, "media"), media);
  if (kind === "image") {
    const legacyImageKeys = ["kind", "scene", "style", "negative_constraints", "reference_bindings", "notes", "suggestions"];
    if (legacyImageKeys.some((key) => hasOwn(row, key))) throw invalidCanonicalPrompt("image");
    if (row.media !== "image"
      || typeof row.positive !== "string"
      || typeof row.negative !== "string"
      || typeof row.subject !== "string"
      || typeof row.composition !== "string"
      || typeof row.lighting !== "string"
      || !Array.isArray(row.constraints)
      || row.constraints.some((item) => typeof item !== "string")) {
      throw invalidCanonicalPrompt("image");
    }
    return {
      media: "image",
      positive: row.positive,
      negative: row.negative,
      subject: row.subject,
      composition: row.composition,
      lighting: row.lighting,
      constraints: row.constraints,
    } satisfies ImageCreativePrompt;
  }
  if (kind === "video") {
    return {
      media: "video",
      scene: stringValue(valueOf(row, "scene")),
      subject_action: stringValue(valueOf(row, "subject_action", "subjectAction")),
      timeline: stringValue(valueOf(row, "timeline")),
      camera: stringValue(valueOf(row, "camera")),
      motion: stringValue(valueOf(row, "motion")),
      audio_dialogue: stringValue(valueOf(row, "audio_dialogue", "audioDialogue")),
      constraints: stringArray(valueOf(row, "constraints")),
      reference_alignment: stringValue(valueOf(row, "reference_alignment", "referenceAlignment")),
    } satisfies VideoCreativePrompt;
  }
  return { ...row };
}

type AssistantMedia = AssistantRevision["media"];

function mediaForArtifact(artifactId: string, requestedMedia?: string, canonicalPrompt?: unknown): AssistantMedia {
  // Canonical store ids are the strongest discriminator.  The Assistant
  // envelope may project H3 as video, while the browser must retain the
  // logical H3 surface for session/proposal routing.
  if (artifactId.startsWith("h3p_")) return "h3";
  if (artifactId.startsWith("vpl_")) return "video";
  const canonical = recordValue(canonicalPrompt);
  const explicit = requestedMedia ?? stringValue(valueOf(canonical, "media"));
  if (explicit === "video" || explicit === "h3") return explicit;
  if (artifactId.startsWith("pdr_")) return "image";
  return "image";
}

function mapReferencePlan(value: unknown): ReferencePlanItem[] {
  if (!Array.isArray(value)) return [];
  return value.map((item) => {
    const row = recordValue(item);
    const strength = valueOf(row, "strength");
    return {
      handle: stringValue(valueOf(row, "handle")),
      componentId: stringValue(valueOf(row, "component_id", "componentId")),
      componentRevisionId: stringValue(valueOf(row, "component_revision_id", "componentRevisionId")),
      assetId: stringValue(valueOf(row, "asset_id", "assetId")),
      mode: stringValue(valueOf(row, "mode")),
      strength: typeof strength === "number" ? strength : null,
    };
  });
}

function mapRevision(value: unknown, artifactIdHint = "", mediaHint?: AssistantMedia): AssistantRevision {
  const row = recordValue(value);
  const artifactId = stringValue(valueOf(row, "artifact_id", "artifactId"), artifactIdHint);
  const canonicalPrompt = valueOf(row, "canonical_prompt", "canonicalPrompt");
  const media = mediaForArtifact(artifactId, stringValue(valueOf(row, "media"), mediaHint), canonicalPrompt);
  return {
    referencePlan: mapReferencePlan(valueOf(row, "reference_plan", "referencePlan")),
    revisionId: stringValue(valueOf(row, "revision_id", "revisionId")),
    artifactId,
    workspaceId: stringValue(valueOf(row, "workspace_id", "workspaceId")),
    projectId: stringValue(valueOf(row, "project_id", "projectId")),
    media,
    canonicalPrompt: mapCreativePrompt(canonicalPrompt, media),
    references: Array.isArray(valueOf(row, "references")) ? (valueOf(row, "references") as unknown[]).map(mapReference) : [],
    settings: recordValue(valueOf(row, "settings")),
    revision: typeof valueOf(row, "revision") === "number" ? valueOf(row, "revision") as number : 1,
    parentRevisionId: (valueOf(row, "parent_revision_id", "parentRevisionId") as string | null | undefined) ?? null,
    source: stringValue(valueOf(row, "source"), "baseline"),
    checksum: stringValue(valueOf(row, "checksum", "checksum_override")),
    createdAt: stringValue(valueOf(row, "created_at", "createdAt")),
  };
}

function mapArtifact(value: unknown): AssistantArtifact {
  const row = recordValue(value);
  const artifactId = stringValue(valueOf(row, "artifact_id", "artifactId"));
  const currentRevisionRow = valueOf(row, "current_revision", "currentRevision");
  const media = mediaForArtifact(artifactId, stringValue(valueOf(row, "media")), valueOf(recordValue(currentRevisionRow), "canonical_prompt", "canonicalPrompt"));
  const currentRevision = mapRevision(currentRevisionRow, artifactId, media);
  const settings = recordValue(valueOf(row, "settings"));
  // 旧PromptDraft APIは正規設定をartifact側だけに投影していた。
  // 現在revisionへ補うが、履歴revisionやchecksum自体は書き換えない。
  if (!Object.keys(currentRevision.settings).length && Object.keys(settings).length) currentRevision.settings = settings;
  return {
    referencePlan: mapReferencePlan(valueOf(row, "reference_plan", "referencePlan")),
    artifactId,
    workspaceId: stringValue(valueOf(row, "workspace_id", "workspaceId")),
    projectId: stringValue(valueOf(row, "project_id", "projectId")),
    media,
    currentRevisionId: stringValue(valueOf(row, "current_revision_id", "currentRevisionId"), currentRevision.revisionId),
    currentRevisionChecksum: stringValue(valueOf(row, "current_revision_checksum", "currentRevisionChecksum"), currentRevision.checksum),
    currentRevision,
    revisions: Array.isArray(valueOf(row, "revisions")) ? (valueOf(row, "revisions") as unknown[]).map((item) => mapRevision(item, artifactId, media)) : [],
    references: Array.isArray(valueOf(row, "references")) ? (valueOf(row, "references") as unknown[]).map(mapReference) : [],
    settings,
    outputIds: stringArray(valueOf(row, "output_ids", "outputIds")),
    parentArtifactId: (valueOf(row, "parent_artifact_id", "parentArtifactId") as string | null | undefined) ?? null,
    createdAt: stringValue(valueOf(row, "created_at", "createdAt")),
  };
}

function mapTurn(value: unknown): AssistantTurnView {
  const row = recordValue(value);
  return {
    turnId: stringValue(valueOf(row, "turn_id", "turnId")),
    sessionId: stringValue(valueOf(row, "session_id", "sessionId")),
    role: stringValue(valueOf(row, "role"), "assistant") as AssistantTurnView["role"],
    content: stringValue(valueOf(row, "content")),
    changedFields: stringArray(valueOf(row, "changed_fields", "changedFields")),
    preservedFields: stringArray(valueOf(row, "preserved_fields", "preservedFields")),
    tokenCount: typeof valueOf(row, "token_count", "tokenCount") === "number" ? valueOf(row, "token_count", "tokenCount") as number : null,
    createdAt: stringValue(valueOf(row, "created_at", "createdAt")),
  };
}

function mapSession(value: unknown): AssistantSessionWithTurns {
  const row = recordValue(value);
  return {
    sessionId: stringValue(valueOf(row, "session_id", "sessionId")),
    workspaceId: stringValue(valueOf(row, "workspace_id", "workspaceId")),
    projectId: stringValue(valueOf(row, "project_id", "projectId")),
    principalId: stringValue(valueOf(row, "principal_id", "principalId")),
    artifactId: stringValue(valueOf(row, "artifact_id", "artifactId")),
    startedRevisionId: stringValue(valueOf(row, "started_revision_id", "startedRevisionId")),
    startedRevisionChecksum: stringValue(valueOf(row, "started_revision_checksum", "startedRevisionChecksum")),
    summary: stringValue(valueOf(row, "summary")),
    summaryRevision: typeof valueOf(row, "summary_revision", "summaryRevision") === "number" ? valueOf(row, "summary_revision", "summaryRevision") as number : 0,
    contextCompaction: recordValue(valueOf(row, "context_compaction", "contextCompaction")),
    status: stringValue(valueOf(row, "status"), "active") as AssistantSessionView["status"],
    createdAt: stringValue(valueOf(row, "created_at", "createdAt")),
    updatedAt: stringValue(valueOf(row, "updated_at", "updatedAt")),
    turns: Array.isArray(valueOf(row, "turns")) ? (valueOf(row, "turns") as unknown[]).map(mapTurn) : [],
    assistantSelection: (() => {
      const selection = recordValue(valueOf(row, "assistant_selection", "assistantSelection"));
      const providerId = stringValue(valueOf(selection, "provider_id", "providerId"));
      const modelId = stringValue(valueOf(selection, "model_id", "modelId"));
      return providerId && modelId ? { providerId, modelId } : undefined;
    })(),
  };
}

function mapProposal(value: unknown): AssistantEditProposalView {
  const row = recordValue(value);
  const proposed = valueOf(row, "proposed_revision", "proposedRevision");
  const wirePatch = recordValue(valueOf(row, "patch"));
  const patch: Record<string, unknown> = { ...wirePatch };
  const changedFields = valueOf(wirePatch, "changed_fields", "changedFields");
  const preservedFields = valueOf(wirePatch, "preserved_fields", "preservedFields");
  if (changedFields !== undefined) { patch.changedFields = stringArray(changedFields); delete patch.changed_fields; }
  if (preservedFields !== undefined) { patch.preservedFields = stringArray(preservedFields); delete patch.preserved_fields; }
  if (wirePatch.base_revision_id !== undefined) { patch.baseRevisionId = wirePatch.base_revision_id; delete patch.base_revision_id; }
  if (wirePatch.base_revision_checksum !== undefined) { patch.baseRevisionChecksum = wirePatch.base_revision_checksum; delete patch.base_revision_checksum; }
  if (wirePatch.reference_bindings !== undefined) { patch.referenceBindings = Array.isArray(wirePatch.reference_bindings) ? (wirePatch.reference_bindings as unknown[]).map(mapReference) : []; delete patch.reference_bindings; }
  if (wirePatch.typed_content !== undefined) { patch.typedContent = wirePatch.typed_content; delete patch.typed_content; }
  return {
    referencePlan: mapReferencePlan(valueOf(row, "reference_plan", "referencePlan")),
    proposalId: stringValue(valueOf(row, "proposal_id", "proposalId")),
    sessionId: stringValue(valueOf(row, "session_id", "sessionId")),
    artifactId: stringValue(valueOf(row, "artifact_id", "artifactId")),
    workspaceId: stringValue(valueOf(row, "workspace_id", "workspaceId")),
    projectId: stringValue(valueOf(row, "project_id", "projectId")),
    principalId: (valueOf(row, "principal_id", "principalId") as string | null | undefined) ?? null,
    baseRevisionId: stringValue(valueOf(row, "base_revision_id", "baseRevisionId")),
    baseRevisionChecksum: stringValue(valueOf(row, "base_revision_checksum", "baseRevisionChecksum")),
    baseRevisionNumber: typeof valueOf(row, "base_revision_number", "baseRevisionNumber") === "number" ? valueOf(row, "base_revision_number", "baseRevisionNumber") as number : null,
    proposedRevision: proposed ? mapRevision(proposed) : {},
    patch,
    status: stringValue(valueOf(row, "status"), "proposed") as AssistantEditProposalView["status"],
    proposalChecksum: stringValue(valueOf(row, "proposal_checksum", "proposalChecksum")),
    idempotencyKey: (valueOf(row, "idempotency_key", "idempotencyKey") as string | null | undefined) ?? null,
    requestDigest: (valueOf(row, "request_digest", "requestDigest") as string | null | undefined) ?? null,
    applyIdempotencyKey: (valueOf(row, "apply_idempotency_key", "applyIdempotencyKey") as string | null | undefined) ?? null,
    createdAt: stringValue(valueOf(row, "created_at", "createdAt")),
    appliedRevisionId: (valueOf(row, "applied_revision_id", "appliedRevisionId") as string | null | undefined) ?? null,
    appliedAt: (valueOf(row, "applied_at", "appliedAt") as string | null | undefined) ?? null,
  };
}

function errorCode(status: number): "unauthorized" | "forbidden" | "not_found" | "invalid_request" | "conflict" | "request_error" {
  if (status === 401) return "unauthorized";
  if (status === 403) return "forbidden";
  if (status === 404) return "not_found";
  if (status === 409) return "conflict";
  if (status === 422) return "invalid_request";
  return "request_error";
}

const ASSISTANT_DIAGNOSTIC_KINDS = new Set<AssistantDiagnosticKind>([
  "structured_refusal",
  "content_filter",
  "text_refusal",
  "http_error",
  "transport_timeout",
  "transport_unavailable",
  "json_parse",
  "typed_validation",
]);

function diagnosticKind(value: unknown): AssistantDiagnosticKind | undefined {
  return typeof value === "string" && ASSISTANT_DIAGNOSTIC_KINDS.has(value as AssistantDiagnosticKind)
    ? value as AssistantDiagnosticKind
    : undefined;
}

function safeHttpStatus(value: unknown): number | undefined {
  if (typeof value === "number" && Number.isInteger(value) && value >= 400 && value <= 599) return value;
  if (typeof value === "string" && /^[4-5][0-9]{2}$/.test(value)) return Number(value);
  return undefined;
}

/**
 * Read the additive diagnostic projection without retaining any provider
 * message, response body, URL, path, or credential-bearing detail.
 *
 * The API rollout accepts both the flattened ``error.kind`` shape and the
 * older/additive ``error.details.diagnostic`` shape so the browser remains
 * compatible while API and worker processes are restarted independently.
 */
export function readAssistantDiagnostic(error: WireRecord): AssistantDiagnostic | undefined {
  const details = recordValue(error.details);
  const nested = recordValue(details.diagnostic);
  const candidates = [recordValue(error.diagnostic), nested, details, error];
  const code = stringValue(valueOf(error, "code")).trim().toLowerCase();
  for (const candidate of candidates) {
    const kind = diagnosticKind(valueOf(candidate, "kind", "diagnostic_kind", "diagnosticKind"))
      ?? (code === "provider_refused" ? "text_refusal" : code === "content_filter" ? "content_filter" : undefined);
    if (!kind) continue;
    const httpStatus = safeHttpStatus(valueOf(candidate, "http_status", "httpStatus"));
    return { kind, ...(httpStatus === undefined ? {} : { httpStatus }) };
  }
  return undefined;
}

function diagnosticStatusSuffix(diagnostic: AssistantDiagnostic): string {
  return diagnostic.httpStatus === undefined ? "" : ` (HTTP ${diagnostic.httpStatus})`;
}

export function assistantDiagnosticMessage(diagnostic: AssistantDiagnostic): string {
  switch (diagnostic.kind) {
    case "structured_refusal":
      return `The selected Prompt LLM refused this instruction.${diagnosticStatusSuffix(diagnostic)}`;
    case "content_filter":
      return `The selected Prompt LLM blocked this instruction with a content filter.${diagnosticStatusSuffix(diagnostic)}`;
    case "text_refusal":
      return `The selected Prompt LLM returned a refusal.${diagnosticStatusSuffix(diagnostic)}`;
    case "http_error":
      return diagnostic.httpStatus === undefined
        ? "The Prompt LLM provider rejected the request."
        : `The Prompt LLM provider rejected the request (HTTP ${diagnostic.httpStatus}).`;
    case "transport_timeout":
      return "The Prompt LLM request timed out.";
    case "transport_unavailable":
      return "The Prompt LLM provider could not be reached or communication failed.";
    case "json_parse":
      return "The Prompt LLM returned invalid JSON.";
    case "typed_validation":
      return "The Prompt LLM response did not match the required typed format.";
  }
}

/** Error used by the normal Assistant surface when a safe diagnostic exists. */
export class AssistantProviderError extends StudioApiError {
  readonly diagnostic: AssistantDiagnostic;

  constructor(status: number, code: ConstructorParameters<typeof StudioApiError>[1], message: string, retryable: boolean, requestId: string | undefined, diagnostic: AssistantDiagnostic) {
    super(status, code, message, retryable, requestId);
    this.name = "AssistantProviderError";
    this.diagnostic = diagnostic;
  }
}

function publicError(status: number, requestId?: string, providerUnavailable = false, retryable = false, diagnostic?: AssistantDiagnostic): StudioApiError {
  const code = errorCode(status);
  const messages = {
    unauthorized: "Authentication is required to use the Studio.",
    forbidden: "This Studio session does not have access to that resource.",
    not_found: "The requested Studio resource was not found.",
    invalid_request: "The Studio request could not be accepted.",
    conflict: "The Studio resource changed; reload before continuing.",
    request_error: "The Studio request could not be completed.",
  } satisfies Record<ReturnType<typeof errorCode>, string>;
  const message = diagnostic
    ? assistantDiagnosticMessage(diagnostic)
    : providerUnavailable
    ? "Assistant provider is unavailable. Configure an Assistant provider in Settings and try again."
    : messages[code];
  return diagnostic
    ? new AssistantProviderError(status, code, message, retryable, requestId, diagnostic)
    : new StudioApiError(status, code, message, retryable, requestId);
}

function jsonBody(input: unknown): string {
  return JSON.stringify(input);
}

export function createHttpAssistantEditingApiClient(options: ApiClientOptions = {}): AssistantEditingApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    ["x-role", "x-scope", "scope", "x-scope-context", "x-tenant-id", "x-principal-id", "x-session-id", "x-workspace-id", "x-project-id"].forEach((name) => headers.delete(name));
    headers.set("Accept", "application/json");
    if (init?.body) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { ...init, headers });
    if (!response.ok) {
      let requestId: string | undefined;
      let providerUnavailable = false;
      let retryable = response.status >= 500;
      let diagnostic: AssistantDiagnostic | undefined;
      try {
        const body = await response.json() as unknown;
        const envelope = recordValue(body);
        const error = recordValue(envelope.error);
        requestId = stringValue(valueOf(error, "request_id", "requestId")) || undefined;
        const code = stringValue(valueOf(error, "code")).trim().toLowerCase();
        providerUnavailable = code === "provider_unavailable" || code === "provider_error" || code === "provider_refused";
        diagnostic = readAssistantDiagnostic(error);
        retryable = typeof error.retryable === "boolean" ? error.retryable : retryable;
      } catch { /* deliberately ignore transport detail */ }
      throw publicError(response.status, requestId, providerUnavailable, retryable, diagnostic);
    }
    return await response.json() as T;
  }
  return {
    async getCapabilities() {
      return mapAssistantCapabilities(await request<unknown>("/api/v1/assistant/capabilities"));
    },
    async getArtifact(artifactId) {
      return mapArtifact(await request<unknown>(`/api/v1/assistant/artifacts/${encodeURIComponent(artifactId)}`));
    },
    async createSession(input) {
      const body = { artifact_id: input.artifactId, ...(input.sessionId ? { session_id: input.sessionId } : {}), ...(input.media ? { media: input.media } : {}), ...(input.idempotencyKey ? { idempotency_key: input.idempotencyKey } : {}) };
      return mapSession(await request<unknown>("/api/v1/assistant/sessions", { method: "POST", body: jsonBody(body) }));
    },
    async getSession(sessionId, requestOptions) {
      const limit = Math.max(1, Math.min(500, Math.floor(requestOptions?.limit ?? 100)));
      return mapSession(await request<unknown>(`/api/v1/assistant/sessions/${encodeURIComponent(sessionId)}?limit=${limit}`));
    },
    async getLatestSession(artifactId) {
      const value = await request<unknown>(`/api/v1/assistant/sessions/latest?artifact_id=${encodeURIComponent(artifactId)}`);
      return value == null ? undefined : mapSession(value);
    },
    async createProposal(input, options) {
      const body = {
        ...(input.materialBindings?.length ? { material_bindings: input.materialBindings } : {}),
        ...(input.activeReferenceModes?.length ? { active_reference_modes: input.activeReferenceModes } : {}),
        session_id: input.sessionId,
        instruction: input.instruction,
        base_revision_id: input.baseRevisionId,
        base_revision_checksum: input.baseRevisionChecksum,
        idempotency_key: input.idempotencyKey,
        ...(input.projectConstraints?.length ? { project_constraints: input.projectConstraints } : {}),
        ...(input.providerId ? { provider_id: input.providerId } : {}),
        ...(input.modelId ? { model_id: input.modelId } : {}),
        external_egress_approved: input.externalEgressApproved === true,
        ...(typeof input.maxCostMicros === "number" ? { max_cost_micros: input.maxCostMicros } : {}),
        ...(input.instructionProfile === "nsfw" ? { instruction_profile: "nsfw" } : {}),
        ...(input.targetPromptProfileId ? { target_prompt_profile_id: input.targetPromptProfileId } : {}),
      };
      return mapProposal(await request<unknown>("/api/v1/assistant/proposals", { method: "POST", body: jsonBody(body), signal: options?.signal }));
    },
    async getProposal(proposalId) {
      return mapProposal(await request<unknown>(`/api/v1/assistant/proposals/${encodeURIComponent(proposalId)}`));
    },
    async applyProposal(proposalId, input = {}) {
      const body = {
        ...(input.expectedBaseRevisionId ? { expected_base_revision_id: input.expectedBaseRevisionId } : {}),
        ...(input.expectedBaseRevisionChecksum ? { expected_base_revision_checksum: input.expectedBaseRevisionChecksum } : {}),
        ...(input.idempotencyKey ? { idempotency_key: input.idempotencyKey } : {}),
      };
      return mapProposal(await request<unknown>(`/api/v1/assistant/proposals/${encodeURIComponent(proposalId)}/apply`, { method: "POST", body: jsonBody(body) }));
    },
    async discardProposal(proposalId) {
      return mapProposal(await request<unknown>(`/api/v1/assistant/proposals/${encodeURIComponent(proposalId)}/discard`, { method: "POST" }));
    },
    async startOver(artifactId, input) {
      const body = {
        canonical_prompt: input.canonicalPrompt,
        expected_revision_id: input.expectedRevisionId,
        expected_revision_checksum: input.expectedRevisionChecksum,
        ...(input.references ? { references: input.references.map((item) => ({ reference_id: item.reference_id, checksum: item.checksum, role: item.role, source_type: item.source_type })) } : {}),
        ...(input.settings ? { settings: input.settings } : {}),
        ...(input.idempotencyKey ? { idempotency_key: input.idempotencyKey } : {}),
      };
      return mapArtifact(await request<unknown>(`/api/v1/assistant/artifacts/${encodeURIComponent(artifactId)}/start-over`, { method: "POST", body: jsonBody(body) }));
    },
  } satisfies AssistantEditingApiClient;
}

/** Deterministic fake used only when the host explicitly opts into fake API. */
export function createFakeAssistantEditingApiClient(): AssistantEditingApiClient {
  const now = () => new Date().toISOString();
  const revisions = new Map<string, AssistantRevision>();
  const artifacts = new Map<string, AssistantArtifact>();
  const sessions = new Map<string, AssistantSessionWithTurns>();
  const sessionKeys = new Map<string, string>();
  const proposals = new Map<string, AssistantEditProposalView>();
  const proposalKeys = new Map<string, string>();
  let sequence = 1;
  const checksum = (value: unknown) => {
    const text = JSON.stringify(value);
    let hash = 2166136261;
    for (let index = 0; index < text.length; index += 1) hash = Math.imul(hash ^ text.charCodeAt(index), 16777619);
    return `${Math.abs(hash).toString(16).padStart(8, "0")}${"0".repeat(56)}`;
  };
  const revisionFor = (artifactId: string, prompt: Record<string, unknown>, revision = 1, parentRevisionId?: string, references: GenerationReferencePin[] = [], settings: Record<string, unknown> = {}, mediaHint?: AssistantMedia): AssistantRevision => {
    const media = mediaForArtifact(artifactId, mediaHint ?? stringValue(prompt.media), prompt);
    const canonicalPrompt = { ...prompt, ...(media === "h3" ? { media: "h3" } : {}) };
    const row: AssistantRevision = { revisionId: `crv_fake_${sequence++}`, artifactId, workspaceId: "wsp_fake", projectId: "prj_fake", media, canonicalPrompt: mapCreativePrompt(canonicalPrompt, media), references: [...references], settings: { ...settings }, revision, parentRevisionId: parentRevisionId ?? null, source: revision === 1 ? "baseline" : "assistant", checksum: "", createdAt: now() };
    row.checksum = checksum(row);
    revisions.set(row.revisionId, row);
    return row;
  };
  const artifactFor = (artifactId: string, requestedMedia?: "image" | "video" | "h3"): AssistantArtifact => {
    const existing = artifacts.get(artifactId);
    if (existing) return existing;
    const media = mediaForArtifact(artifactId, requestedMedia);
    const prompt = media === "video"
      ? { media, scene: "", subject_action: "", timeline: "", camera: "", motion: "", audio_dialogue: "", constraints: [], reference_alignment: "" }
      : media === "h3"
        ? { media, kind: "h3_base", mode: "T2VA", alignment_instruction: null, integrated_multimodal_description: "", overall_soundscape: "", non_diegetic_music: "" }
        : { media, positive: "", negative: "", subject: "", composition: "", lighting: "", constraints: [] };
    const revision = revisionFor(artifactId, prompt, 1, undefined, [], {}, media);
    const artifact: AssistantArtifact = { artifactId, workspaceId: "wsp_fake", projectId: "prj_fake", media, currentRevisionId: revision.revisionId, currentRevisionChecksum: revision.checksum, currentRevision: revision, revisions: [revision], references: [], settings: {}, outputIds: [], createdAt: now() };
    artifacts.set(artifactId, artifact);
    return artifact;
  };
  const clone = <T,>(value: T): T => JSON.parse(JSON.stringify(value)) as T;
  return {
    async getArtifact(artifactId) { return clone(artifactFor(artifactId)); },
    async createSession(input) {
      const artifact = artifactFor(input.artifactId, input.media);
      const idempotencyKey = input.idempotencyKey ? `${input.artifactId}\u0000${input.idempotencyKey}` : undefined;
      if (idempotencyKey) {
        const existingId = sessionKeys.get(idempotencyKey);
        if (existingId) {
          const existing = sessions.get(existingId);
          if (existing) return clone(existing);
        }
      }
      const id = input.sessionId ?? `ses_fake_${sequence++}`;
      const existing = sessions.get(id);
      if (existing) return clone(existing);
      const session: AssistantSessionWithTurns = { sessionId: id, workspaceId: artifact.workspaceId, projectId: artifact.projectId, principalId: "prn_fake", artifactId: artifact.artifactId, startedRevisionId: artifact.currentRevisionId, startedRevisionChecksum: artifact.currentRevisionChecksum, summary: "", summaryRevision: 0, contextCompaction: {}, status: "active", createdAt: now(), updatedAt: now(), turns: [] };
      sessions.set(id, session);
      if (idempotencyKey) sessionKeys.set(idempotencyKey, id);
      return clone(session);
    },
    async getSession(sessionId) {
      const session = sessions.get(sessionId);
      if (!session) throw new StudioApiError(404, "not_found", "The requested Studio resource was not found.");
      return clone(session);
    },
    async createProposal(input) {
      const session = sessions.get(input.sessionId);
      if (!session) throw new StudioApiError(404, "not_found", "The requested Studio resource was not found.");
      const idempotencyKey = `${input.sessionId}\u0000${input.idempotencyKey}`;
      const existingId = proposalKeys.get(idempotencyKey);
      if (existingId) {
        const existing = proposals.get(existingId);
        if (existing) return clone(existing);
      }
      const artifact = artifactFor(session.artifactId);
      if (artifact.currentRevisionId !== input.baseRevisionId || artifact.currentRevisionChecksum !== input.baseRevisionChecksum) throw new StudioApiError(409, "conflict", "The Studio resource changed; reload before continuing.");
      const id = `aps_fake_${sequence++}`;
      const base = artifact.currentRevision;
      const currentPrompt = recordValue(base.canonicalPrompt);
      const proposedPrompt = base.media === "image"
        ? { ...currentPrompt, positive: `${stringValue(currentPrompt.positive)} ${input.instruction}`.trim(), media: base.media }
        : base.media === "video"
          ? { ...currentPrompt, scene: `${stringValue(currentPrompt.scene)} ${input.instruction}`.trim(), media: base.media }
          : { ...currentPrompt, integrated_multimodal_description: `${stringValue(currentPrompt.integrated_multimodal_description)} ${input.instruction}`.trim(), media: base.media };
      const proposed = revisionFor(artifact.artifactId, proposedPrompt, base.revision + 1, base.revisionId, base.references, base.settings, base.media);
      const patch = base.media === "h3"
        ? { changedFields: ["h3_content"], typedContent: proposedPrompt, h3_content: proposedPrompt, preservedFields: ["references", "settings"], providerId: input.providerId, modelId: input.modelId }
        : { changedFields: [base.media === "image" ? "positive" : "scene"], preservedFields: [base.media === "image" ? "negative" : "camera"], providerId: input.providerId, modelId: input.modelId };
      const proposal: AssistantEditProposalView = { proposalId: id, sessionId: input.sessionId, artifactId: artifact.artifactId, workspaceId: artifact.workspaceId, projectId: artifact.projectId, principalId: "prn_fake", baseRevisionId: base.revisionId, baseRevisionChecksum: base.checksum, baseRevisionNumber: base.revision, proposedRevision: proposed, patch, status: "proposed", proposalChecksum: checksum({ id, proposed }), idempotencyKey: input.idempotencyKey, createdAt: now() };
      proposals.set(id, proposal);
      proposalKeys.set(idempotencyKey, id);
      session.turns.push({ turnId: `atu_fake_${sequence++}`, sessionId: input.sessionId, role: "user", content: input.instruction, changedFields: (proposal.patch.changedFields as string[]) ?? [], preservedFields: (proposal.patch.preservedFields as string[]) ?? [], tokenCount: input.instruction.length, createdAt: now() });
      if (input.providerId && input.modelId) session.assistantSelection = { providerId: input.providerId, modelId: input.modelId };
      return clone(proposal);
    },
    async getProposal(proposalId) {
      const proposal = proposals.get(proposalId);
      if (!proposal) throw new StudioApiError(404, "not_found", "The requested Studio resource was not found.");
      return clone(proposal);
    },
    async applyProposal(proposalId, input = {}) {
      const proposal = proposals.get(proposalId);
      if (!proposal) throw new StudioApiError(404, "not_found", "The requested Studio resource was not found.");
      if (proposal.status === "applied") return clone(proposal);
      const artifact = artifactFor(proposal.artifactId);
      if (artifact.currentRevisionId !== proposal.baseRevisionId
        || artifact.currentRevisionChecksum !== proposal.baseRevisionChecksum
        || (input.expectedBaseRevisionId !== undefined && input.expectedBaseRevisionId !== artifact.currentRevisionId)
        || (input.expectedBaseRevisionChecksum !== undefined && input.expectedBaseRevisionChecksum !== artifact.currentRevisionChecksum)) {
        throw new StudioApiError(409, "conflict", "The Studio resource changed; reload before continuing.");
      }
      const next = proposal.proposedRevision as AssistantRevision;
      artifact.currentRevision = next;
      artifact.currentRevisionId = next.revisionId;
      artifact.currentRevisionChecksum = next.checksum;
      artifact.revisions = [...artifact.revisions, next];
      artifact.references = [...next.references];
      artifact.settings = { ...next.settings };
      proposal.status = "applied";
      proposal.appliedRevisionId = next.revisionId;
      proposal.appliedAt = now();
      return clone(proposal);
    },
    async discardProposal(proposalId) {
      const proposal = proposals.get(proposalId);
      if (!proposal) throw new StudioApiError(404, "not_found", "The requested Studio resource was not found.");
      proposal.status = "discarded";
      return clone(proposal);
    },
    async startOver(artifactId, input) {
      const artifact = artifactFor(artifactId);
      if (artifact.currentRevisionId !== input.expectedRevisionId || artifact.currentRevisionChecksum !== input.expectedRevisionChecksum) throw new StudioApiError(409, "conflict", "The Studio resource changed; reload before continuing.");
      const next = revisionFor(artifactId, { ...(input.canonicalPrompt as Record<string, unknown>), media: artifact.media }, artifact.currentRevision.revision + 1, artifact.currentRevisionId, input.references ?? artifact.references, input.settings ?? artifact.settings, artifact.media);
      artifact.currentRevision = next;
      artifact.currentRevisionId = next.revisionId;
      artifact.currentRevisionChecksum = next.checksum;
      artifact.revisions = [...artifact.revisions, next];
      artifact.references = [...next.references];
      artifact.settings = { ...next.settings };
      return clone(artifact);
    },
  };
}

export { mapArtifact, mapProposal, mapSession, mapTurn, mapRevision };
export type { AssistantArtifact, AssistantEditProposalView, AssistantRevision, AssistantSessionView, AssistantTurnView, ReferencePlanItem } from "./assistantEditingTypes";
