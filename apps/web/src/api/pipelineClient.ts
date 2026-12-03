import { StudioApiError } from "./client";
import type { AuthTransport } from "./auth";
import type {
  PipelineApiClient,
  PipelineCasRef,
  PipelineCreatePlanInput,
  PipelineCreateRunInput,
  PipelineIdentityBackingAsset,
  PipelineIdentityBinding,
  PipelineIdentityMode,
  PipelineIdentitySourceInput,
  PipelineLineage,
  PipelineOutputRef,
  PipelinePlan,
  PipelineRef,
  PipelineRefType,
  PipelineRun,
  PipelineRunStatus,
  PipelineStageContract,
  PipelineStageIndex,
  PipelineStageRun,
  PipelineStageStatus,
  PipelineStageType,
  PipelineStyleBinding,
} from "./pipelineTypes";

type JsonRecord = Record<string, unknown>;

export interface PipelineApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
  workspaceId?: string;
  projectId?: string;
}

function record(value: unknown): JsonRecord {
  return value && typeof value === "object" ? value as JsonRecord : {};
}

function unknownArray(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

function stringValue(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

/**
 * Require a server-owned transport value in the production adapter.
 *
 * The in-memory adapter intentionally uses `_fake_` identifiers, but those
 * placeholders must never be manufactured while mapping an HTTP response.
 * Returning one would make an unavailable production pipeline look usable and
 * could associate a run with a non-existent stage.  Keep the error generic so
 * no upstream response detail can leak into the UI.
 */
export function requiredTransportString(value: unknown, field: string): string {
  const candidate = typeof value === "string" ? value.trim() : "";
  const synthetic = /^(?:stg|sgr|wfv)[_./:-](?:fake|sim(?:ulation)?)(?:[_./:-]|$)/i.test(candidate)
    || /^fake(?:[._:/-]|$)/i.test(candidate)
    || /^simulation(?:[._:/-]|$)/i.test(candidate)
    || candidate.toLowerCase() === "pipeline.adapter";
  if (!candidate || synthetic) {
    throw new StudioApiError(502, "request_error", `Pipeline response is missing valid ${field}.`, true);
  }
  return candidate;
}

function nullableString(value: unknown): string | null {
  return typeof value === "string" ? value : null;
}

function numberValue(value: unknown, fallback = 0): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function boolValue(value: unknown, fallback = false): boolean {
  return typeof value === "boolean" ? value : fallback;
}

function hash(value: unknown): string {
  // Deterministic browser-side fixture digest.  Production responses always
  // carry the server SHA-256; fake receipts only need stable identity.
  const text = JSON.stringify(value) ?? "";
  let a = 0x811c9dc5;
  let b = 0x9e3779b9;
  for (let index = 0; index < text.length; index += 1) {
    const code = text.charCodeAt(index);
    a = Math.imul(a ^ code, 0x01000193) >>> 0;
    b = Math.imul(b ^ (code + index), 0x85ebca6b) >>> 0;
  }
  const words = [a, b, a ^ b, (a + b) >>> 0, Math.imul(a, b) >>> 0, Math.imul(a ^ 0x27d4eb2d, b ^ 0x165667b1) >>> 0, (a ^ (b >>> 13)) >>> 0, (b ^ (a >>> 11)) >>> 0];
  return words.map((word) => (word >>> 0).toString(16).padStart(8, "0")).join("");
}

function id(prefix: string, serial: number): string {
  return `${prefix}_fake_${serial.toString(16).padStart(8, "0")}`;
}

function stageType(value: unknown, fallback: PipelineStageType): PipelineStageType {
  const allowed: PipelineStageType[] = ["composition", "identity_replace", "img2img", "inpaint", "repair", "upscale", "external_handoff", "custom"];
  return allowed.includes(value as PipelineStageType) ? value as PipelineStageType : fallback;
}

function stageIndex(value: unknown): PipelineStageIndex {
  return value === 2 ? 2 : value === 3 ? 3 : 1;
}

function stageStatus(value: unknown): PipelineStageStatus {
  const allowed: PipelineStageStatus[] = ["queued", "claimed", "running", "succeeded", "failed", "cancelled", "quarantined", "skipped", "invalidated"];
  return allowed.includes(value as PipelineStageStatus) ? value as PipelineStageStatus : "queued";
}

function runStatus(value: unknown): PipelineRunStatus {
  const allowed: PipelineRunStatus[] = ["draft", "queued", "running", "succeeded", "failed", "cancelled", "quarantined"];
  return allowed.includes(value as PipelineRunStatus) ? value as PipelineRunStatus : "queued";
}

function mapRef(raw: unknown): PipelineRef {
  const value = record(raw);
  const refType = (value.ref_type ?? value.refType ?? "asset") as PipelineRefType;
  const allowed: PipelineRefType[] = ["asset", "output", "pattern", "identity", "manifest"];
  return {
    refType: allowed.includes(refType) ? refType : "asset",
    refId: stringValue(value.ref_id ?? value.refId, "ref_unavailable"),
    checksum: stringValue(value.checksum, hash(value)),
    role: nullableString(value.role),
  };
}

const styleSourceTypes = ["asset", "output_version", "pattern_version"] as const;
const styleModes = ["keep", "change"] as const;
const identityModes = ["keep", "change"] as const;
const identityVersionIdPattern = /^idv_[A-Za-z0-9_-]{8,160}$/;
const identityAssetIdPattern = /^ast_[A-Za-z0-9_-]{8,160}$/;
const workspaceIdPattern = /^wsp_[A-Za-z0-9_-]{8,160}$/;
const projectIdPattern = /^prj_[A-Za-z0-9_-]{8,160}$/;

/**
 * Map only the server's resolved style binding.  Unlike ordinary reference
 * mapping this helper never hashes or invents a checksum when a field is
 * missing: a binding is either complete and typed, or absent in the UI.
 */
export function mapStyleBinding(raw: unknown): PipelineStyleBinding | null {
  if (!raw || typeof raw !== "object") return null;
  const value = raw as JsonRecord;
  const sourceType = value.style_source_type ?? value.styleSourceType;
  const sourceId = value.style_source_id ?? value.styleSourceId;
  const sourceChecksum = value.style_source_checksum ?? value.styleSourceChecksum;
  const weight = value.style_weight ?? value.styleWeight;
  const mode = value.style_mode ?? value.styleMode;
  if (!styleSourceTypes.includes(sourceType as (typeof styleSourceTypes)[number])) return null;
  if (typeof sourceId !== "string" || !sourceId.trim()) return null;
  const expectedPrefix = { asset: "ast_", output_version: "outv_", pattern_version: "ptv_" }[sourceType as (typeof styleSourceTypes)[number]];
  if (!sourceId.startsWith(expectedPrefix)) return null;
  if (typeof sourceChecksum !== "string" || !/^[0-9a-f]{64}$/.test(sourceChecksum)) return null;
  if (typeof weight !== "number" || !Number.isFinite(weight) || weight <= 0 || weight > 1) return null;
  if (!styleModes.includes(mode as (typeof styleModes)[number])) return null;

  const assetIdRaw = value.style_asset_id ?? value.styleAssetId;
  const assetChecksumRaw = value.style_asset_checksum ?? value.styleAssetChecksum;
  const hasAssetId = assetIdRaw !== undefined && assetIdRaw !== null;
  const hasAssetChecksum = assetChecksumRaw !== undefined && assetChecksumRaw !== null;
  if (hasAssetId !== hasAssetChecksum) return null;
  if (hasAssetId && (typeof assetIdRaw !== "string" || !assetIdRaw.startsWith("ast_"))) return null;
  if (hasAssetChecksum && (typeof assetChecksumRaw !== "string" || !/^[0-9a-f]{64}$/.test(assetChecksumRaw))) return null;

  return {
    styleSourceType: sourceType as PipelineStyleBinding["styleSourceType"],
    styleSourceId: sourceId,
    styleSourceChecksum: sourceChecksum,
    styleAssetId: hasAssetId ? assetIdRaw as string : null,
    styleAssetChecksum: hasAssetChecksum ? assetChecksumRaw as string : null,
    styleWeight: weight,
    styleMode: mode as PipelineStyleBinding["styleMode"],
  };
}

/**
 * Map a server-owned Identity Version binding without manufacturing any
 * authority fields.  The browser may render this receipt, but never sends it
 * back as a request.  Invalid/incomplete bindings are treated as absent so a
 * production response cannot silently become a client-owned identity.
 */
export function mapIdentityBinding(raw: unknown): PipelineIdentityBinding | null {
  if (!raw || typeof raw !== "object") return null;
  const value = raw as JsonRecord;
  const sourceType = value.source_type ?? value.sourceType;
  if (sourceType !== "identity_version") return null;
  const identityVersionId = value.identity_version_id ?? value.identityVersionId;
  const identityVersionChecksum = value.identity_version_checksum ?? value.identityVersionChecksum;
  const workspaceId = value.workspace_id ?? value.workspaceId;
  const projectId = value.project_id ?? value.projectId;
  const ready = value.ready;
  const bindingChecksum = value.binding_checksum ?? value.bindingChecksum;
  if (typeof identityVersionId !== "string" || !identityVersionIdPattern.test(identityVersionId)) return null;
  if (typeof identityVersionChecksum !== "string" || !/^[0-9a-f]{64}$/.test(identityVersionChecksum)) return null;
  if (typeof workspaceId !== "string" || !workspaceIdPattern.test(workspaceId)) return null;
  if (typeof projectId !== "string" || !projectIdPattern.test(projectId)) return null;
  // `ready` is a server-derived invariant, not a mutable status that the
  // browser may render as an accepted binding.  Reject anything other than
  // the canonical literal `true`; an incomplete/not-ready resolver result
  // must remain absent from the client projection.
  if (ready !== true) return null;
  if (typeof bindingChecksum !== "string" || !/^[0-9a-f]{64}$/.test(bindingChecksum)) return null;
  const backingRaw = value.backing_assets ?? value.backingAssets;
  if (!Array.isArray(backingRaw) || backingRaw.length === 0) return null;
  const backingAssets: PipelineIdentityBackingAsset[] = [];
  for (const rawAsset of backingRaw) {
    const asset = record(rawAsset);
    const assetId = asset.asset_id ?? asset.assetId;
    const checksum = asset.checksum;
    if (typeof assetId !== "string" || !identityAssetIdPattern.test(assetId)) return null;
    if (typeof checksum !== "string" || !/^[0-9a-f]{64}$/.test(checksum)) return null;
    const role = asset.role;
    const mediaType = asset.media_type ?? asset.mediaType;
    backingAssets.push({
      assetId,
      checksum,
      role: role === null || typeof role === "string" ? role : null,
      sourceRole: typeof asset.source_role === "string" ? asset.source_role : (typeof asset.sourceRole === "string" ? asset.sourceRole : null),
      mediaType: mediaType === null || typeof mediaType === "string" ? mediaType : null,
    });
  }
  return {
    sourceType: "identity_version",
    identityVersionId,
    identityVersionChecksum,
    backingAssets,
    workspaceId,
    projectId,
    ready,
    bindingChecksum,
  };
}

function identitySourceFromRef(ref: PipelineRef | undefined, mode: PipelineIdentityMode = "change"): PipelineIdentitySourceInput | undefined {
  if (!ref || ref.refType !== "identity" || !identityVersionIdPattern.test(ref.refId)) return undefined;
  return { sourceType: "identity_version", sourceId: ref.refId, mode };
}

function mapIdentitySource(raw: unknown): PipelineIdentitySourceInput | null {
  if (!raw || typeof raw !== "object") return null;
  const value = raw as JsonRecord;
  const sourceType = value.source_type ?? value.sourceType;
  const sourceId = value.source_id ?? value.sourceId;
  const mode = value.mode;
  if (sourceType !== "identity_version" || typeof sourceId !== "string" || !identityVersionIdPattern.test(sourceId) || !identityModes.includes(mode as PipelineIdentityMode)) return null;
  return { sourceType: "identity_version", sourceId, mode: mode as PipelineIdentityMode };
}

function wireIdentitySource(input: PipelineIdentitySourceInput | null | undefined, fallbackRef?: PipelineRef): JsonRecord {
  const source = input ?? identitySourceFromRef(fallbackRef);
  if (!source || source.sourceType !== "identity_version" || !identityVersionIdPattern.test(source.sourceId) || !identityModes.includes(source.mode)) {
    throw new StudioApiError(422, "request_error", "A valid Identity Version source is required.");
  }
  // Intentionally enumerate exactly the three typed intent fields.  Do not
  // spread `source`: callers may hold a casted object with authority fields.
  return { source_type: "identity_version", source_id: source.sourceId, mode: source.mode };
}

function mapCas(raw: unknown): PipelineCasRef {
  const value = record(raw);
  const kind = value.kind === "source" || value.kind === "final" || value.kind === "output" ? value.kind : "intermediate";
  return {
    assetId: stringValue(value.asset_id ?? value.assetId, "ast_unavailable"),
    checksum: stringValue(value.checksum, hash(value)),
    storageKey: stringValue(value.storage_key ?? value.storageKey, "cas/unavailable"),
    kind,
    stageRunId: nullableString(value.stage_run_id ?? value.stageRunId),
    pinned: boolValue(value.pinned),
    metadata: record(value.metadata),
  };
}

function mapOutput(raw: unknown): PipelineOutputRef {
  const value = record(raw);
  const cas = mapCas(value.cas_ref ?? value.casRef);
  const kind = value.kind === "final" ? "final" : "intermediate";
  return {
    outputId: stringValue(value.output_id ?? value.outputId, "out_unavailable"),
    assetId: stringValue(value.asset_id ?? value.assetId, cas.assetId),
    checksum: stringValue(value.checksum, cas.checksum),
    stageRunId: stringValue(value.stage_run_id ?? value.stageRunId, cas.stageRunId ?? "sgr_unavailable"),
    manifestId: stringValue(value.manifest_id ?? value.manifestId, "man_unavailable"),
    kind,
    sourceOutputId: nullableString(value.source_output_id ?? value.sourceOutputId),
    pinned: boolValue(value.pinned),
    casRef: cas,
  };
}

function mapContract(raw: unknown, fallbackIndex: PipelineStageIndex): PipelineStageContract {
  const value = record(raw);
  const index = stageIndex(value.stage_index ?? value.stageIndex ?? fallbackIndex);
  const fallbackType: PipelineStageType = index === 1 ? "composition" : index === 2 ? "identity_replace" : "repair";
  return {
    stageId: requiredTransportString(value.stage_id ?? value.stageId, "stage_id"),
    stageIndex: index,
    stageType: stageType(value.stage_type ?? value.stageType, fallbackType),
    adapter: requiredTransportString(value.adapter, "adapter"),
    workflowDefinitionVersion: requiredTransportString(value.workflow_definition_version ?? value.workflowDefinitionVersion, "workflow_definition_version"),
    inputs: Array.isArray(value.inputs) ? value.inputs.filter((item): item is string => typeof item === "string") : [],
    outputs: Array.isArray(value.outputs) ? value.outputs.filter((item): item is string => typeof item === "string") : [],
    bindings: record(value.bindings),
    constraints: record(value.constraints),
    capabilityRequirements: unknownArray(value.capability_requirements ?? value.capabilityRequirements).filter((item): item is string => typeof item === "string"),
    retryPolicy: record(value.retry_policy ?? value.retryPolicy),
    optional: boolValue(value.optional),
    required: value.required === undefined ? !boolValue(value.optional) : boolValue(value.required),
  };
}

function progressFor(status: PipelineStageStatus): number {
  if (status === "succeeded" || status === "skipped") return 100;
  if (status === "running") return 55;
  if (status === "claimed") return 35;
  if (status === "failed" || status === "quarantined") return 20;
  return 0;
}

function mapStage(raw: unknown, fallbackIndex: PipelineStageIndex, fallbackRunId: string): PipelineStageRun {
  const value = record(raw);
  const index = stageIndex(value.stage_index ?? value.stageIndex ?? fallbackIndex);
  const status = stageStatus(value.status);
  const outputs = unknownArray(value.output_refs ?? value.outputRefs).map(mapOutput);
  return {
    stageRunId: requiredTransportString(value.stage_run_id ?? value.stageRunId, "stage_run_id"),
    pipelineRunId: stringValue(value.pipeline_run_id ?? value.pipelineRunId, fallbackRunId),
    runId: stringValue(value.run_id ?? value.runId, "run_unavailable"),
    stageIndex: index,
    stageType: stageType(value.stage_type ?? value.stageType, index === 1 ? "composition" : index === 2 ? "identity_replace" : "repair"),
    contract: mapContract(value.contract, index),
    inputRefs: unknownArray(value.input_refs ?? value.inputRefs).map((item) => record(item).output_id || record(item).outputId ? mapOutput(item) : mapRef(item)),
    outputRefs: outputs,
    manifestId: nullableString(value.manifest_id ?? value.manifestId),
    status,
    progress: numberValue(value.progress, progressFor(status)),
    attempt: numberValue(value.attempt),
    fencingToken: numberValue(value.fencing_token ?? value.fencingToken),
    leaseOwner: nullableString(value.lease_owner ?? value.leaseOwner),
    leaseExpiresAt: nullableString(value.lease_expires_at ?? value.leaseExpiresAt),
    cancelRequested: boolValue(value.cancel_requested ?? value.cancelRequested),
    errorCode: nullableString(value.error_code ?? value.errorCode),
    errorDetail: nullableString(value.error_detail ?? value.errorDetail),
    skipped: boolValue(value.skipped),
    pinnedIntermediate: boolValue(value.pinned_intermediate ?? value.pinnedIntermediate),
    reusedFromStageRunId: nullableString(value.reused_from_stage_run_id ?? value.reusedFromStageRunId),
    invalidatedReason: nullableString(value.invalidated_reason ?? value.invalidatedReason),
  };
}

function mapRun(raw: unknown): PipelineRun {
  const value = record(raw);
  const runId = stringValue(value.pipeline_run_id ?? value.pipelineRunId, "prun_unavailable");
  const stagesRaw = unknownArray(value.stage_runs ?? value.stageRuns);
  const identityBinding = mapIdentityBinding(value.identity_binding ?? value.identityBinding);
  const identitySource = mapIdentitySource(value.identity_source ?? value.identitySource);
  // identity_ref is a derived compatibility projection once a binding is
  // present.  Never let a stale/raw ref override the server-owned binding.
  const identityRef = identityBinding
    ? { refType: "identity" as const, refId: identityBinding.identityVersionId, checksum: identityBinding.identityVersionChecksum, role: "identity" }
    : mapRef(value.identity_ref ?? value.identityRef);
  return {
    pipelineRunId: runId,
    runId: stringValue(value.run_id ?? value.runId, "run_unavailable"),
    pipelineId: stringValue(value.pipeline_id ?? value.pipelineId, "pip_unavailable"),
    workspaceId: stringValue(value.workspace_id ?? value.workspaceId, "wsp_unavailable"),
    projectId: stringValue(value.project_id ?? value.projectId, "prj_unavailable"),
    identityRef,
    identitySource,
    identityBinding,
    status: runStatus(value.status),
    stageRuns: stagesRaw.map((stage, index) => mapStage(stage, stageIndex(index + 1), runId)),
    parentRunId: nullableString(value.parent_run_id ?? value.parentRunId),
    invalidationFromStage: value.invalidation_from_stage === 2 || value.invalidationFromStage === 2 ? 2 : value.invalidation_from_stage === 3 || value.invalidationFromStage === 3 ? 3 : value.invalidation_from_stage === 1 || value.invalidationFromStage === 1 ? 1 : null,
    invalidatedStageIndices: unknownArray(value.invalidated_stage_indices ?? value.invalidatedStageIndices).filter((item): item is PipelineStageIndex => item === 1 || item === 2 || item === 3),
    idempotencyKey: stringValue(value.idempotency_key ?? value.idempotencyKey, "pipeline-run-default"),
    requestChecksum: stringValue(value.request_checksum ?? value.requestChecksum, hash(value)),
    seed: typeof value.seed === "number" ? value.seed : null,
    settings: record(value.settings),
    cancelRequested: boolValue(value.cancel_requested ?? value.cancelRequested),
    finalOutputRef: value.final_output_ref || value.finalOutputRef ? mapOutput(value.final_output_ref ?? value.finalOutputRef) : null,
    createdAt: stringValue(value.created_at ?? value.createdAt, new Date().toISOString()),
    styleBinding: mapStyleBinding(value.style_binding ?? value.styleBinding),
  };
}

function mapPlan(raw: unknown): PipelinePlan {
  const value = record(raw);
  return {
    pipelineId: stringValue(value.pipeline_id ?? value.pipelineId, "pip_unavailable"),
    workspaceId: stringValue(value.workspace_id ?? value.workspaceId, "wsp_unavailable"),
    projectId: stringValue(value.project_id ?? value.projectId, "prj_unavailable"),
    patternRef: mapRef(value.pattern_ref ?? value.patternRef),
    stageContracts: unknownArray(value.stage_contracts ?? value.stageContracts).map((item, index) => mapContract(item, stageIndex(index + 1))),
    idempotencyKey: stringValue(value.idempotency_key ?? value.idempotencyKey, "pipeline-plan-default"),
    planChecksum: stringValue(value.plan_checksum ?? value.planChecksum, hash(value)),
    createdAt: stringValue(value.created_at ?? value.createdAt, new Date().toISOString()),
    name: stringValue(value.name, "Three-stage Generation Pipeline"),
    styleBinding: mapStyleBinding(value.style_binding ?? value.styleBinding),
  };
}

function wireRef(input: PipelineRef): JsonRecord {
  return { ref_type: input.refType, ref_id: input.refId, checksum: input.checksum, role: input.role ?? null };
}

function wireContract(input: PipelineStageContract): JsonRecord {
  return {
    stage_id: input.stageId,
    stage_index: input.stageIndex,
    stage_type: input.stageType,
    adapter: input.adapter,
    workflow_definition_version: input.workflowDefinitionVersion,
    inputs: input.inputs,
    outputs: input.outputs,
    bindings: input.bindings,
    constraints: input.constraints,
    capability_requirements: input.capabilityRequirements,
    retry_policy: input.retryPolicy,
    optional: input.optional,
    required: input.required,
  };
}

function bodyForPlan(input: PipelineCreatePlanInput, workspaceId: string, projectId: string): JsonRecord {
  return {
    workspace_id: workspaceId,
    project_id: projectId,
    pattern_ref: wireRef(input.patternRef),
    ...(input.compositionSource ? {
      composition_source: {
        source_type: input.compositionSource.sourceType,
        source_id: input.compositionSource.sourceId,
        weight: input.compositionSource.weight,
        mode: input.compositionSource.mode,
      },
    } : {}),
    ...(input.styleSource ? {
      style_source: {
        source_type: input.styleSource.sourceType,
        source_id: input.styleSource.sourceId,
        weight: input.styleSource.weight,
        mode: input.styleSource.mode,
      },
    } : {}),
    stage_contracts: input.stageContracts.map(wireContract),
    name: input.name,
    idempotency_key: input.idempotencyKey,
  };
}

function bodyForRun(input: PipelineCreateRunInput, workspaceId: string, projectId: string): JsonRecord {
  return {
    workspace_id: workspaceId,
    project_id: projectId,
    identity_source: wireIdentitySource(input.identitySource, input.identityRef),
    ...(input.renderProfileId ? { render_profile_id: input.renderProfileId } : {}),
    seed: input.seed ?? null,
    settings: input.settings ?? {},
    skip_optional_stages: input.skipOptionalStages ?? [],
    pin_intermediate: input.pinIntermediate ?? [],
    idempotency_key: input.idempotencyKey,
    ...(input.crop ? { crop: input.crop } : {}),
  };
}

/** HTTP adapter to the canonical semantic pipeline routes in openapi.yaml. */
export function createHttpPipelineApiClient(options: PipelineApiClientOptions = {}): PipelineApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  let workspaceId = options.workspaceId;
  let projectId = options.projectId;

  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    ["x-role", "x-scope", "scope", "x-scope-context", "x-tenant-id", "x-principal-id", "x-session-id", "x-workspace-id", "x-project-id"].forEach((name) => headers.delete(name));
    headers.set("Accept", "application/json");
    if (init?.body) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { ...init, headers });
    if (!response.ok) {
      let message = "Pipeline request failed";
      try {
        const envelope = record(await response.json());
        message = stringValue(envelope.detail ?? envelope.message, message);
      } catch {
        // Preserve a safe generic message when a server emits non-JSON text.
      }
      throw new StudioApiError(response.status, response.status === 409 ? "conflict" : response.status === 404 ? "not_found" : "request_error", message, response.status >= 500);
    }
    return await response.json() as T;
  }

  async function resolveScope(): Promise<{ workspaceId: string; projectId: string }> {
    if (workspaceId && projectId) return { workspaceId, projectId };
    const session = record(await request<unknown>("/api/v1/session"));
    const scope = record(session.scope);
    workspaceId = stringValue(scope.workspace_id);
    projectId = stringValue(scope.project_id);
    if (!workspaceId || !projectId) throw new StudioApiError(422, "request_error", "Pipeline scope is unavailable");
    return { workspaceId, projectId };
  }

  async function scopeQuery(cursor?: string): Promise<string> {
    const scope = await resolveScope();
    const query = new URLSearchParams({ workspace_id: scope.workspaceId, project_id: scope.projectId, limit: "100" });
    if (cursor) query.set("cursor", cursor);
    return `?${query.toString()}`;
  }

  return {
    simulation: false,
    async createPlan(input) {
      const scope = await resolveScope();
      return mapPlan(await request<unknown>("/api/v1/pipelines", { method: "POST", body: JSON.stringify(bodyForPlan(input, scope.workspaceId, scope.projectId)), headers: { "Idempotency-Key": input.idempotencyKey } }));
    },
    async listPlans(cursor) {
      const value = record(await request<unknown>(`/api/v1/pipelines${await scopeQuery(cursor)}`));
      return { items: unknownArray(value.items).map(mapPlan), nextCursor: nullableString(value.next_cursor) ?? undefined };
    },
    async getPlan(pipelineId) { return mapPlan(await request<unknown>(`/api/v1/pipelines/${encodeURIComponent(pipelineId)}`)); },
    async listRuns(cursor) {
      const value = record(await request<unknown>(`/api/v1/pipeline-runs${await scopeQuery(cursor)}`));
      return { items: unknownArray(value.items).map(mapRun), nextCursor: nullableString(value.next_cursor) ?? undefined };
    },
    async createRun(input) {
      const scope = await resolveScope();
      const raw = await request<unknown>(`/api/v1/pipelines/${encodeURIComponent(input.pipelineId)}/runs`, { method: "POST", body: JSON.stringify(bodyForRun(input, scope.workspaceId, scope.projectId)), headers: { "Idempotency-Key": input.idempotencyKey } });
      return mapRun(raw);
    },
    async getRun(pipelineRunId) {
      return mapRun(await request<unknown>(`/api/v1/pipeline-runs/${encodeURIComponent(pipelineRunId)}`));
    },
    async cancelRun(pipelineRunId) {
      return mapRun(await request<unknown>(`/api/v1/pipeline-runs/${encodeURIComponent(pipelineRunId)}/cancel`, { method: "POST" }));
    },
    async retryRun(pipelineRunId) {
      return mapRun(await request<unknown>(`/api/v1/pipeline-runs/${encodeURIComponent(pipelineRunId)}/retry`, { method: "POST" }));
    },
    async rerunFromStage(input) {
      const body = {
        from_stage: input.stageIndex,
        mode: "from_stage",
        ...(input.identitySource || input.identityRef ? { identity_source: wireIdentitySource(input.identitySource, input.identityRef) } : {}),
        seed: input.seed ?? null,
        settings: input.settings ?? {},
        skip_optional_stages: input.skipOptionalStages ?? [],
        pin_intermediate: input.pinIntermediate ?? [],
        expected_stage_checksums: input.expectedStageChecksums,
        idempotency_key: input.idempotencyKey,
      };
      return mapRun(await request<unknown>(`/api/v1/pipeline-runs/${encodeURIComponent(input.pipelineRunId)}/rerun`, { method: "POST", body: JSON.stringify(body), headers: { "Idempotency-Key": input.idempotencyKey } }));
    },
    async previewInvalidation(input) {
      return {
        pipelineRunId: input.pipelineRunId,
        fromStage: input.fromStage,
        affectedStageRunIds: [],
        reason: input.reason ?? "upstream_changed",
        requiresConfirmation: true,
      };
    },
    async invalidateDownstream(input) {
      const body = {
        from_stage: input.fromStage,
        reason: input.reason ?? "upstream_changed",
        expected_run_checksum: input.expectedRunChecksum,
        idempotency_key: `pipeline-invalidate-${input.pipelineRunId}-${input.fromStage}`,
      };
      const value = record(await request<unknown>(`/api/v1/pipeline-runs/${encodeURIComponent(input.pipelineRunId)}/invalidate`, { method: "POST", body: JSON.stringify(body) }));
      return {
        pipelineRunId: stringValue(value.pipeline_run_id ?? value.pipelineRunId, input.pipelineRunId),
        fromStage: stageIndex(value.from_stage ?? value.fromStage ?? input.fromStage),
        affectedStageRunIds: unknownArray(value.affected_stage_run_ids ?? value.affectedStageRunIds).filter((item): item is string => typeof item === "string"),
        reason: stringValue(value.reason, input.reason ?? "upstream_changed"),
        requiresConfirmation: false,
      };
    },
    async getLineage(pipelineRunId) {
      const value = record(await request<unknown>(`/api/v1/pipeline-runs/${encodeURIComponent(pipelineRunId)}/lineage`));
      return {
        pipelineRunId: stringValue(value.pipeline_run_id ?? value.pipelineRunId, pipelineRunId),
        runId: stringValue(value.run_id ?? value.runId, "run_unavailable"),
        stages: Array.isArray(value.stages) ? (value.stages as unknown[]).map((stage, index) => {
          const mapped = mapStage(stage, stageIndex(index + 1), pipelineRunId);
          return { stageIndex: mapped.stageIndex, stageType: mapped.stageType, stageRunId: mapped.stageRunId, status: mapped.status, inputs: mapped.inputRefs, outputs: mapped.outputRefs, manifestId: mapped.manifestId, reusedFromStageRunId: mapped.reusedFromStageRunId };
        }) : [],
        finalOutput: value.final_output || value.finalOutput ? mapOutput(value.final_output ?? value.finalOutput) : null,
      } satisfies PipelineLineage;
    },
  };
}

export interface FakePipelineApiClientOptions {
  workspaceId?: string;
  projectId?: string;
}

/** Deterministic fake adapter used by UI/E2E tests; no network or filesystem. */
export function createFakePipelineApiClient(options: FakePipelineApiClientOptions = {}): PipelineApiClient {
  const workspaceId = options.workspaceId ?? "wsp_fake_web_0001";
  const projectId = options.projectId ?? "prj_fake_web_0001";
  const plans = new Map<string, PipelinePlan>();
  const runs = new Map<string, PipelineRun>();
  const idempotency = new Map<string, { checksum: string; runId: string }>();
  let serial = 0;
  const next = (prefix: string) => id(prefix, ++serial);
  const now = () => new Date().toISOString();

  const contracts = (): PipelineStageContract[] => [
    { stageId: "stg_fake_composition_0001", stageIndex: 1, stageType: "composition", adapter: "fake.composition.v1", workflowDefinitionVersion: "wfv_fake_comp_0001", inputs: ["pattern"], outputs: ["composition_draft"], bindings: {}, constraints: { identity_neutral: true }, capabilityRequirements: [], retryPolicy: {}, optional: false, required: true },
    { stageId: "stg_fake_identity_0001", stageIndex: 2, stageType: "identity_replace", adapter: "fake.identity_replace.v1", workflowDefinitionVersion: "wfv_fake_identity_0001", inputs: ["composition_draft", "identity"], outputs: ["character_replaced"], bindings: {}, constraints: { preserve: ["pose", "camera", "framing"] }, capabilityRequirements: [], retryPolicy: {}, optional: false, required: true },
    { stageId: "stg_fake_repair_0001", stageIndex: 3, stageType: "repair", adapter: "fake.anima_polish.v1", workflowDefinitionVersion: "wfv_fake_polish_0001", inputs: ["character_replaced"], outputs: ["final_output"], bindings: {}, constraints: { repair: true }, capabilityRequirements: [], retryPolicy: {}, optional: true, required: false },
  ];

  function makeOutput(stage: PipelineStageRun, input: PipelineCreateRunInput, identity: PipelineRef): PipelineOutputRef {
    const checksum = hash({ stage: stage.stageIndex, type: stage.stageType, pattern: "pattern", identity: stage.stageIndex === 1 ? undefined : identity.checksum, seed: input.seed ?? null, settings: input.settings ?? {} });
    const stageRunId = stage.stageRunId;
    const assetId = next("ast");
    const outputId = next("out");
    const manifestId = next("man");
    const casRef: PipelineCasRef = { assetId, checksum, storageKey: `cas/${checksum}`, kind: stage.stageIndex === 3 ? "final" : "intermediate", stageRunId, pinned: stage.pinnedIntermediate, metadata: { workspace_id: workspaceId, project_id: projectId, stage_index: stage.stageIndex, identity_neutral: stage.stageIndex === 1, composition_preserved: stage.stageIndex === 2 } };
    return { outputId, assetId, checksum, stageRunId, manifestId, kind: stage.stageIndex === 3 ? "final" : "intermediate", pinned: stage.pinnedIntermediate, casRef };
  }

  function makeStyleBinding(source: NonNullable<PipelineCreatePlanInput["styleSource"]>): PipelineStyleBinding {
    const styleChecksum = hash({ workspaceId, projectId, sourceType: source.sourceType, sourceId: source.sourceId });
    return {
      styleSourceType: source.sourceType,
      styleSourceId: source.sourceId,
      styleSourceChecksum: styleChecksum,
      // An Asset is its own canonical backing media.  Other source kinds are
      // intentionally left without a client-invented backing Asset.
      styleAssetId: source.sourceType === "asset" ? source.sourceId : null,
      styleAssetChecksum: source.sourceType === "asset" ? styleChecksum : null,
      styleWeight: source.weight,
      styleMode: source.mode,
    };
  }

  function makeIdentityBinding(input: PipelineCreateRunInput, identity: PipelineRef): PipelineIdentityBinding {
    const source = input.identitySource ?? identitySourceFromRef(identity) ?? {
      sourceType: "identity_version" as const,
      sourceId: identity.refId,
      mode: "change" as const,
    };
    const identityChecksum = identity.checksum || hash({ workspaceId, projectId, identityVersionId: source.sourceId });
    const backingAsset: PipelineIdentityBackingAsset = {
      assetId: next("ast"),
      checksum: hash({ workspaceId, projectId, identityVersionId: source.sourceId, backing: true }),
      role: "primary",
      mediaType: "image/*",
    };
    return {
      sourceType: "identity_version",
      identityVersionId: source.sourceId,
      identityVersionChecksum: /^[0-9a-f]{64}$/.test(identityChecksum) ? identityChecksum : hash(identityChecksum),
      backingAssets: [backingAsset],
      workspaceId,
      projectId,
      ready: true,
      bindingChecksum: hash({ source, identityChecksum, backingAsset }),
    };
  }

  function makeRun(input: PipelineCreateRunInput, pipelineRunId: string, parent: PipelineRun | null = null): PipelineRun {
    const source = input.identitySource ?? identitySourceFromRef(input.identityRef);
    const identity: PipelineRef = input.identityRef ?? (parent && source?.mode === "keep" ? parent.identityRef : {
      refType: "identity",
      refId: source?.sourceId ?? "idv_fake_web_unavailable",
      // Simulation-only compatibility projection; production never derives a
      // checksum in the browser request.
      checksum: hash({ workspaceId, projectId, identityVersionId: source?.sourceId ?? "unavailable" }),
    });
    const runId = next("run");
    const stages: PipelineStageRun[] = contracts().map((contract) => {
      const stageRunId = next("sgr");
      const skipped = input.skipOptionalStages?.includes(contract.stageIndex) ?? false;
      const status: PipelineStageStatus = skipped && contract.optional ? "skipped" : input.execute === false ? "queued" : "succeeded";
      const stage: PipelineStageRun = { stageRunId, pipelineRunId, runId, stageIndex: contract.stageIndex, stageType: contract.stageType, contract, inputRefs: [], outputRefs: [], manifestId: null, status, progress: progressFor(status), attempt: status === "succeeded" ? 1 : 0, fencingToken: status === "succeeded" ? 1 : 0, leaseOwner: null, leaseExpiresAt: null, cancelRequested: false, errorCode: null, errorDetail: null, skipped, pinnedIntermediate: input.pinIntermediate?.includes(contract.stageIndex) ?? false, reusedFromStageRunId: null, invalidatedReason: null };
      return stage;
    });
    stages[0].inputRefs = [{ refType: "pattern", refId: "ptv_fake_pattern_0001", checksum: hash("pattern") }];
    if (stages[0].status === "succeeded") stages[0].outputRefs = [makeOutput(stages[0], input, identity)];
    stages[1].inputRefs = stages[0].outputRefs.length ? [stages[0].outputRefs[0], identity] : [identity];
    if (stages[1].status === "succeeded") stages[1].outputRefs = [makeOutput(stages[1], input, identity)];
    stages[2].inputRefs = stages[1].outputRefs.length ? [stages[1].outputRefs[0]] : [];
    if (stages[2].status === "succeeded") stages[2].outputRefs = [makeOutput(stages[2], input, identity)];
    const plan = plans.get(input.pipelineId);
    const identityBinding = parent && source?.mode === "keep" ? parent.identityBinding ?? makeIdentityBinding(input, identity) : makeIdentityBinding(input, identity);
    const run: PipelineRun = { pipelineRunId, runId, pipelineId: input.pipelineId, workspaceId, projectId, identityRef: identity, identitySource: source ?? null, identityBinding, status: input.execute === false ? "queued" : stages.some((stage) => stage.status === "failed") ? "failed" : "succeeded", stageRuns: stages, parentRunId: parent?.runId ?? null, invalidationFromStage: null, invalidatedStageIndices: [], idempotencyKey: input.idempotencyKey, requestChecksum: hash(input), seed: input.seed ?? null, settings: input.settings ?? {}, cancelRequested: false, finalOutputRef: stages[2].outputRefs[0] ?? null, createdAt: now(), styleBinding: parent?.styleBinding ?? plan?.styleBinding ?? null };
    return run;
  }

  return {
    simulation: true,
    async createPlan(input) {
      const digest = hash(input);
      const existing = Array.from(plans.values()).find((item) => item.idempotencyKey === input.idempotencyKey);
      if (existing) {
        if (existing.planChecksum !== digest) throw new StudioApiError(409, "conflict", "Pipeline plan idempotency key conflict");
        return structuredClone(existing);
      }
      const plan: PipelinePlan = { pipelineId: next("pip"), workspaceId, projectId, patternRef: structuredClone(input.patternRef), stageContracts: structuredClone(input.stageContracts), idempotencyKey: input.idempotencyKey, planChecksum: digest, createdAt: now(), name: input.name, styleBinding: input.styleSource ? makeStyleBinding(input.styleSource) : null };
      plans.set(plan.pipelineId, plan);
      return structuredClone(plan);
    },
    async listPlans() { return { items: Array.from(plans.values()).map((item) => structuredClone(item)) }; },
    async getPlan(pipelineId) {
      const plan = plans.get(pipelineId);
      if (!plan) throw new StudioApiError(404, "not_found", "Pipeline plan not found");
      return structuredClone(plan);
    },
    async listRuns() { return { items: Array.from(runs.values()).map((item) => structuredClone(item)) }; },
    async createRun(input) {
      const normalizedInput = input.identitySource || input.identityRef
        ? input
        : { ...input, identitySource: { sourceType: "identity_version" as const, sourceId: "idv_fake_web_unavailable", mode: "change" as const } };
      const checksum = hash(normalizedInput);
      const existing = idempotency.get(`${normalizedInput.pipelineId}:${normalizedInput.idempotencyKey}`);
      if (existing) {
        if (existing.checksum !== checksum) throw new StudioApiError(409, "conflict", "Pipeline idempotency key conflict");
        return structuredClone(runs.get(existing.runId)!);
      }
      const run = makeRun(normalizedInput, next("prun"));
      idempotency.set(`${normalizedInput.pipelineId}:${normalizedInput.idempotencyKey}`, { checksum, runId: run.pipelineRunId });
      runs.set(run.pipelineRunId, run);
      return structuredClone(run);
    },
    async getRun(pipelineRunId) {
      const run = runs.get(pipelineRunId);
      if (!run) throw new StudioApiError(404, "not_found", "Pipeline run not found");
      return structuredClone(run);
    },
    async cancelRun(pipelineRunId) {
      const run = await this.getRun(pipelineRunId);
      run.cancelRequested = true;
      run.status = "cancelled";
      run.stageRuns.forEach((stage) => { if (stage.status === "queued" || stage.status === "running") stage.status = "cancelled"; });
      runs.set(pipelineRunId, run);
      return structuredClone(run);
    },
    async retryRun(pipelineRunId) {
      const run = await this.getRun(pipelineRunId);
      run.cancelRequested = false;
      run.status = "succeeded";
      run.stageRuns.forEach((stage) => { if (stage.status === "cancelled" || stage.status === "failed" || stage.status === "quarantined") { stage.status = "succeeded"; stage.progress = 100; stage.attempt += 1; } });
      runs.set(pipelineRunId, run);
      return structuredClone(run);
    },
    async rerunFromStage(input) {
      const parent = await this.getRun(input.pipelineRunId);
      const childSource = input.identitySource ?? parent.identitySource ?? identitySourceFromRef(input.identityRef ?? parent.identityRef);
      const childInput: PipelineCreateRunInput = {
        pipelineId: parent.pipelineId,
        identitySource: childSource,
        ...(childSource ? {} : { identityRef: input.identityRef ?? parent.identityRef }),
        idempotencyKey: input.idempotencyKey,
        seed: input.seed ?? parent.seed,
        settings: input.settings ?? parent.settings,
        skipOptionalStages: input.skipOptionalStages,
        pinIntermediate: input.pinIntermediate,
        execute: true,
      };
      const child = makeRun(childInput, next("prun"), parent);
      for (const stage of child.stageRuns) {
        if (stage.stageIndex < input.stageIndex) {
          const upstream = parent.stageRuns.find((candidate) => candidate.stageIndex === stage.stageIndex);
          if (upstream) child.stageRuns[stage.stageIndex - 1] = structuredClone(upstream);
        }
      }
      runs.set(child.pipelineRunId, child);
      return structuredClone(child);
    },
    async previewInvalidation(input) {
      const run = await this.getRun(input.pipelineRunId);
      return { pipelineRunId: run.pipelineRunId, fromStage: input.fromStage, affectedStageRunIds: run.stageRuns.filter((stage) => stage.stageIndex >= input.fromStage).map((stage) => stage.stageRunId), reason: input.reason ?? "upstream_changed", requiresConfirmation: true };
    },
    async invalidateDownstream(input) {
      const run = await this.getRun(input.pipelineRunId);
      const affected = run.stageRuns.filter((stage) => stage.stageIndex >= input.fromStage);
      affected.forEach((stage) => { stage.status = "queued"; stage.outputRefs = []; stage.manifestId = null; stage.invalidatedReason = input.reason ?? "upstream_changed"; });
      run.status = "queued";
      run.invalidationFromStage = input.fromStage;
      run.invalidatedStageIndices = affected.map((stage) => stage.stageIndex);
      runs.set(run.pipelineRunId, run);
      return { pipelineRunId: run.pipelineRunId, fromStage: input.fromStage, affectedStageRunIds: affected.map((stage) => stage.stageRunId), reason: input.reason ?? "upstream_changed", requiresConfirmation: false };
    },
    async getLineage(pipelineRunId) {
      const run = await this.getRun(pipelineRunId);
      return { pipelineRunId: run.pipelineRunId, runId: run.runId, stages: [...run.stageRuns].sort((a, b) => b.stageIndex - a.stageIndex).map((stage) => ({ stageIndex: stage.stageIndex, stageType: stage.stageType, stageRunId: stage.stageRunId, status: stage.status, inputs: stage.inputRefs, outputs: stage.outputRefs, manifestId: stage.manifestId, reusedFromStageRunId: stage.reusedFromStageRunId })), finalOutput: run.finalOutputRef };
    },
  };
}

export { mapContract, mapStage, mapRun, mapOutput, mapRef };
