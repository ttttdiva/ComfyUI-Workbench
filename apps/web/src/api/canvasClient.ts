import { mapImageRegionPlan, snakeImageRegionPlan } from "./imageRegionSemantics";
import { StudioApiError } from "./client";
import type { AuthTransport } from "./auth";
import type {
  CanvasAction,
  CanvasActionInput,
  CanvasActionResult,
  CanvasAgentProposal,
  CanvasAgentJob,
  CanvasAgentJobInput,
  CanvasAgentPlan,
  CanvasApiClient,
  CanvasDocument,
  CanvasEdge,
  CanvasGraph,
  CanvasGroup,
  CanvasGroupLayout,
  CanvasImageContextRequest,
  CanvasImageContextResult,
  CanvasHydration,
  CanvasLayout,
  CanvasLayoutInput,
  CanvasNode,
  CanvasNodeLayout,
  CanvasNodePayload,
  CanvasRevision,
  CanvasSourceBinding,
  CanvasStaleInput,
  CreateCanvasInput,
  DuplicateCanvasInput,
} from "./canvasTypes";

type JsonRecord = Record<string, unknown>;

export interface CanvasApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
}

function record(value: unknown): JsonRecord {
  return value && typeof value === "object" && !Array.isArray(value) ? value as JsonRecord : {};
}

function array(value: unknown): unknown[] { return Array.isArray(value) ? value : []; }
function stringValue(value: unknown, fallback = ""): string { return typeof value === "string" ? value : fallback; }
function nullableString(value: unknown): string | null { return typeof value === "string" ? value : null; }
function numberValue(value: unknown, fallback = 0): number { return typeof value === "number" && Number.isFinite(value) ? value : fallback; }
function boolValue(value: unknown, fallback = false): boolean { return typeof value === "boolean" ? value : fallback; }
function now(): string { return new Date().toISOString(); }
function clone<T>(value: T): T {
  if (typeof structuredClone === "function") return structuredClone(value);
  return JSON.parse(JSON.stringify(value)) as T;
}

function safeId(value: unknown, fallback: string): string {
  const text = typeof value === "string" ? value.trim() : "";
  return text && !/[\\/]/.test(text) && !/\.\./.test(text) ? text.slice(0, 192) : fallback;
}

function safeText(value: unknown, fallback: string, max = 240): string {
  const text = typeof value === "string" ? value.replace(/\s+/g, " ").trim() : "";
  if (!text || /(?:^[A-Za-z]:[\\/]|^[/\\]{1,2}|(?:^|[\\/])\.\.(?:[\\/]|$)|(?:token|secret|password|api[_-]?key|authorization)\s*[:=]|```|\b(?:graph|workflow)\s*[{[])/i.test(text)) return fallback;
  return text.slice(0, max);
}

function mapCanvasImageContextResult(value: unknown): CanvasImageContextResult {
  const raw = record(value);
  const vision = record(raw.vision);
  const tagger = record(raw.tagger);
  const requestedFamilies = Array.isArray(raw.requested_families)
    ? raw.requested_families.filter((item): item is string => typeof item === "string" && item.trim().length > 0).map((item) => item.trim())
    : undefined;
  const visionStatus = vision.status;
  const taggerStatus = tagger.status;
  const tags = Array.isArray(tagger.tags) ? tagger.tags.flatMap((value) => {
    const item = record(value);
    const confidence = item.confidence;
    const tag = safeText(item.tag, "");
    if (!tag || typeof confidence !== "number" || !Number.isFinite(confidence) || confidence < 0 || confidence > 1) return [];
    const group = typeof item.group === "string" ? safeText(item.group, "") : "";
    return [{ tag, confidence, ...(group ? { group } : {}) }];
  }).slice(0, 80) : undefined;
  if (!requestedFamilies
    || !["queued", "unavailable", "not_requested"].includes(String(visionStatus))
    || !["ok", "unavailable", "unauthorized", "not_requested"].includes(String(taggerStatus))
    || (taggerStatus === "ok" && !tags)) {
    throw new StudioApiError(502, "request_error", "The image context service returned an invalid response.");
  }
  const jobId = typeof vision.job_id === "string" && vision.job_id.trim() ? vision.job_id : undefined;
  if (visionStatus === "queued" && !jobId) {
    throw new StudioApiError(502, "request_error", "The image context service queued a vision job without an id.");
  }
  return {
    requestedFamilies,
    vision: {
      status: visionStatus as CanvasImageContextResult["vision"]["status"],
      ...(jobId ? { jobId } : {}),
      ...(typeof vision.reason === "string" && vision.reason.trim() ? { reason: safeText(vision.reason, "Vision is unavailable.") } : {}),
    },
    tagger: {
      status: taggerStatus as CanvasImageContextResult["tagger"]["status"],
      ...(typeof tagger.reason === "string" && tagger.reason.trim() ? { reason: safeText(tagger.reason, "Tagger is not connected.") } : {}),
      ...(typeof tagger.threshold === "number" && Number.isFinite(tagger.threshold) && tagger.threshold >= 0 && tagger.threshold <= 1 ? { threshold: tagger.threshold } : {}),
      ...(tags ? { tags } : {}),
      ...(tagger.model && typeof tagger.model === "object" ? { model: {
        ...(typeof record(tagger.model).tagger_id === "string" ? { tagger_id: safeText(record(tagger.model).tagger_id, "") } : {}),
        ...(typeof record(tagger.model).variant === "string" ? { variant: safeText(record(tagger.model).variant, "") } : {}),
        ...(typeof record(tagger.model).provider === "string" ? { provider: safeText(record(tagger.model).provider, "") } : {}),
      } } : {}),
    },
  };
}

function toWireCanvasImageContextRequest(input: CanvasImageContextRequest): JsonRecord {
  if (!(["asset", "output_version"] as const).includes(input.sourceType)
    || !input.sourceId.trim()
    || !/^[a-f0-9]{64}$/i.test(input.checksum)
    || !input.userInstruction.trim()
    || !input.idempotencyKey.trim()
    || input.userOptIn !== true
    || (input.imageContextEngine !== undefined && !(["auto", "tagger", "vision"] as const).includes(input.imageContextEngine))) {
    throw new StudioApiError(422, "invalid_request", "Choose a ready image and explicitly request tag and caption extraction.");
  }
  return {
    source_type: input.sourceType,
    source_id: input.sourceId,
    checksum: input.checksum.toLowerCase(),
    user_instruction: input.userInstruction.trim(),
    user_opt_in: true,
    tagger_license_acknowledged: input.taggerLicenseAcknowledged === true,
    idempotency_key: input.idempotencyKey,
    ...(input.imageContextEngine !== undefined ? { image_context_engine: input.imageContextEngine } : {}),
    ...(input.taggerModelId !== undefined ? { tagger_model_id: input.taggerModelId } : {}),
  };
}

function nodeKind(value: unknown): CanvasNode["kind"] {
  const kinds: CanvasNode["kind"][] = ["brief", "text", "script", "storyboard", "image", "video", "audio", "pipeline", "edit", "review", "export", "asset"];
  return kinds.includes(value as CanvasNode["kind"]) ? value as CanvasNode["kind"] : "text";
}

function nodeStatus(value: unknown): CanvasNode["status"] {
  const statuses: CanvasNode["status"][] = ["draft", "ready", "queued", "running", "review", "accepted", "stale", "failed", "blocked"];
  return statuses.includes(value as CanvasNode["status"]) ? value as CanvasNode["status"] : "draft";
}

function actionType(value: unknown): CanvasAction["actionType"] {
  const aliases: Record<string, CanvasAction["actionType"]> = { connect_nodes: "connect", disconnect_nodes: "disconnect", group_nodes: "group", ungroup_nodes: "ungroup", reorder_group: "reorder", bind_existing_output: "bind", generate_node: "generate", regenerate_node: "regenerate" };
  const values: CanvasAction["actionType"][] = ["add_node", "update_node", "remove_node", "connect", "disconnect", "group", "ungroup", "reorder", "bind", "adopt_output", "generate", "regenerate", "submit_review", "request_revision", "run_skill", "apply_agent_plan"];
  if (typeof value === "string" && aliases[value]) return aliases[value];
  return values.includes(value as CanvasAction["actionType"]) ? value as CanvasAction["actionType"] : "update_node";
}

function sourceType(value: unknown): CanvasSourceBinding["sourceType"] {
  const values: CanvasSourceBinding["sourceType"][] = ["asset", "output_version", "run", "prompt_revision", "h3_revision", "h3_application", "video_application", "pipeline_run"];
  return values.includes(value as CanvasSourceBinding["sourceType"]) ? value as CanvasSourceBinding["sourceType"] : "asset";
}

function nullableSourceType(value: unknown): CanvasSourceBinding["sourceType"] | null {
  if (typeof value !== "string") return null;
  const values: CanvasSourceBinding["sourceType"][] = ["asset", "output_version", "run", "prompt_revision", "h3_revision", "h3_application", "video_application", "pipeline_run"];
  return values.includes(value as CanvasSourceBinding["sourceType"]) ? value as CanvasSourceBinding["sourceType"] : null;
}

function mapSource(value: unknown, index = 0): CanvasSourceBinding {
  const raw = record(value);
  return {
    bindingId: safeId(raw.binding_id ?? raw.bindingId, `cvb_unavailable_${index}`),
    sourceType: sourceType(raw.source_type ?? raw.sourceType),
    sourceId: safeId(raw.source_id ?? raw.sourceId ?? raw.asset_id ?? raw.assetId ?? raw.output_version_id ?? raw.outputVersionId, "source_unavailable"),
    sourceChecksum: nullableString(raw.source_checksum ?? raw.sourceChecksum ?? raw.checksum),
    runId: nullableString(raw.run_id ?? raw.runId),
    assetId: nullableString(raw.asset_id ?? raw.assetId),
    outputVersionId: nullableString(raw.output_version_id ?? raw.outputVersionId),
    adoptedAt: stringValue(raw.adopted_at ?? raw.adoptedAt, now()),
    previewUrl: nullableString(raw.preview_url ?? raw.previewUrl ?? raw.asset_route ?? raw.assetRoute),
    thumbnailUrl: nullableString(raw.thumbnail_url ?? raw.thumbnailUrl ?? raw.poster_route ?? raw.posterRoute),
    label: typeof raw.label === "string" ? safeText(raw.label, "Canvas output") : null,
    mimeType: nullableString(raw.mime_type ?? raw.mimeType),
  };
}

function mapPayload(value: unknown): CanvasNodePayload | undefined {
  const raw = record(value);
  if (!Object.keys(raw).length) return undefined;
  const choices = array(raw.choices).flatMap((entry) => {
    const item = record(entry);
    const id = safeId(item.id, "choice");
    const label = safeText(item.label, "Choice");
    return [{ id, label, recommended: boolValue(item.recommended) }];
  });
  return { ...raw, question: typeof raw.question === "string" ? safeText(raw.question, "Review this output") : undefined, choices: choices.length ? choices : undefined, allowFreeText: boolValue(raw.allow_free_text ?? raw.allowFreeText) };
}

function mapExecution(value: unknown): CanvasNode["execution"] {
  const raw = record(value);
  if (!Object.keys(raw).length) return null;
  type ExecutionKind = NonNullable<CanvasNode["execution"]>["kind"];
  const kinds: ExecutionKind[] = ["prompt", "image", "h3", "video", "pipeline", "workflow", "manual"];
  const kind = kinds.includes(raw.kind as ExecutionKind) ? raw.kind as ExecutionKind : "manual";
  const modes = ["T2VA", "I2VA", "FL2VA", "L2VA", "RF2VA"] as const;
  const h3Mode = modes.includes(raw.h3_mode as typeof modes[number]) ? raw.h3_mode as typeof modes[number] : modes.includes(raw.h3Mode as typeof modes[number]) ? raw.h3Mode as typeof modes[number] : null;
  return {
    kind,
    workflowSelectorId: nullableString(raw.workflow_selector_id ?? raw.workflowSelectorId) ?? undefined,
    workflowVersionId: nullableString(raw.workflow_version_id ?? raw.workflowVersionId) ?? undefined,
    renderProfileId: nullableString(raw.render_profile_id ?? raw.renderProfileId) ?? undefined,
    providerId: nullableString(raw.provider_id ?? raw.providerId) ?? undefined,
    modelId: nullableString(raw.model_id ?? raw.modelId) ?? undefined,
    h3Mode,
    summary: typeof raw.summary === "string" ? safeText(raw.summary, "Registered execution") : null,
  };
}

function mapStale(value: unknown, index = 0): CanvasStaleInput {
  const raw = record(value);
  return {
    sourceNodeId: safeId(raw.source_node_id ?? raw.sourceNodeId, `node_unavailable_${index}`),
    sourceBindingId: nullableString(raw.source_binding_id ?? raw.sourceBindingId ?? raw.expected_source_id ?? raw.expectedSourceId),
    expectedChecksum: nullableString(raw.expected_checksum ?? raw.expectedChecksum),
    actualChecksum: nullableString(raw.actual_checksum ?? raw.actualChecksum ?? raw.current_checksum ?? raw.currentChecksum),
    reason: typeof raw.reason === "string" ? safeText(raw.reason, "Upstream output changed") : raw.expected_source_id || raw.current_source_id ? "The bound upstream output changed." : null,
  };
}

export function mapCanvasNode(value: unknown, index = 0): CanvasNode {
  const raw = record(value);
  return {
    nodeId: safeId(raw.node_id ?? raw.nodeId, `cvn_unavailable_${index}`),
    kind: nodeKind(raw.kind),
    title: safeText(raw.title ?? raw.name, "Canvas node"),
    instruction: typeof raw.instruction === "string" ? safeText(raw.instruction, "") : undefined,
    payload: mapPayload(raw.payload),
    execution: mapExecution(raw.execution),
    currentOutput: raw.current_output || raw.currentOutput ? mapSource(raw.current_output ?? raw.currentOutput) : null,
    candidates: array(raw.candidates).map((entry, itemIndex) => mapSource(entry, itemIndex)),
    status: nodeStatus(raw.status),
    staleInputs: array(raw.stale_inputs ?? raw.staleInputs).map(mapStale),
    groupId: nullableString(raw.group_id ?? raw.groupId),
    orderIndex: numberValue(raw.order_index ?? raw.orderIndex),
    progress: typeof (raw.progress) === "number" && Number.isFinite(raw.progress) ? Math.max(0, Math.min(100, raw.progress)) : null,
    errorMessage: typeof raw.error_message === "string" || typeof raw.errorMessage === "string" ? safeText(raw.error_message ?? raw.errorMessage, "Canvas node failed") : null,
  };
}

function mapEdge(value: unknown, index = 0): CanvasEdge {
  const raw = record(value);
  const relations: CanvasEdge["relation"][] = ["depends_on", "reference", "continuation", "audio", "edit_input"];
  return {
    edgeId: safeId(raw.edge_id ?? raw.edgeId, `cve2_unavailable_${index}`),
    sourceNodeId: safeId(raw.source_node_id ?? raw.sourceNodeId ?? raw.source, "node_unavailable"),
    targetNodeId: safeId(raw.target_node_id ?? raw.targetNodeId ?? raw.target, "node_unavailable"),
    sourceSlot: safeText(raw.source_slot ?? raw.sourceSlot, "output", 64),
    targetSlot: safeText(raw.target_slot ?? raw.targetSlot, "input", 64),
    relation: relations.includes(raw.relation as CanvasEdge["relation"]) ? raw.relation as CanvasEdge["relation"] : "depends_on",
    boundSourceType: nullableSourceType(raw.bound_source_type ?? raw.boundSourceType),
    boundSourceId: nullableString(raw.bound_source_id ?? raw.boundSourceId),
    boundSourceChecksum: nullableString(raw.bound_source_checksum ?? raw.boundSourceChecksum),
    boundRunId: nullableString(raw.bound_run_id ?? raw.boundRunId),
    boundAssetId: nullableString(raw.bound_asset_id ?? raw.boundAssetId),
    boundOutputVersionId: nullableString(raw.bound_output_version_id ?? raw.boundOutputVersionId),
    stale: boolValue(raw.stale),
  };
}

function mapGroup(value: unknown, index = 0): CanvasGroup {
  const raw = record(value);
  return {
    groupId: safeId(raw.group_id ?? raw.groupId, `cvg_unavailable_${index}`),
    title: safeText(raw.title, "Canvas group"),
    nodeIds: array(raw.node_ids ?? raw.nodeIds).filter((entry): entry is string => typeof entry === "string" && !/[\\/]/.test(entry)).slice(0, 100),
    orderIndex: numberValue(raw.order_index ?? raw.orderIndex, index),
  };
}

export function mapCanvasGraph(value: unknown): CanvasGraph {
  const raw = record(value);
  return {
    schemaVersion: 1,
    nodes: array(raw.nodes).map(mapCanvasNode),
    edges: array(raw.edges).map(mapEdge),
    groups: array(raw.groups).map(mapGroup),
  };
}

export function mapCanvasDocument(value: unknown): CanvasDocument {
  const raw = record(value);
  const status: CanvasDocument["status"] = raw.status === "draft" || raw.status === "completed" || raw.status === "archived" ? raw.status : "active";
  return {
    canvasId: safeId(raw.canvas_id ?? raw.canvasId ?? raw.id, "cvs_unavailable"),
    principalId: nullableString(raw.principal_id ?? raw.principalId) ?? undefined,
    workspaceId: nullableString(raw.workspace_id ?? raw.workspaceId) ?? undefined,
    projectId: nullableString(raw.project_id ?? raw.projectId) ?? undefined,
    title: safeText(raw.title, "Production Canvas"),
    brief: typeof raw.brief === "string" ? safeText(raw.brief, "", 2000) : "",
    currentRevisionId: nullableString(raw.current_revision_id ?? raw.currentRevisionId),
    currentRevisionChecksum: nullableString(raw.current_revision_checksum ?? raw.currentRevisionChecksum),
    status,
    createdAt: stringValue(raw.created_at ?? raw.createdAt, now()),
    updatedAt: stringValue(raw.updated_at ?? raw.updatedAt, now()),
  };
}

export function mapCanvasRevision(value: unknown, canvasId?: string): CanvasRevision {
  const raw = record(value);
  return {
    revisionId: safeId(raw.revision_id ?? raw.revisionId ?? raw.id, "cvr_unavailable"),
    canvasId: safeId(raw.canvas_id ?? raw.canvasId ?? canvasId, "cvs_unavailable"),
    principalId: nullableString(raw.principal_id ?? raw.principalId) ?? undefined,
    workspaceId: nullableString(raw.workspace_id ?? raw.workspaceId) ?? undefined,
    projectId: nullableString(raw.project_id ?? raw.projectId) ?? undefined,
    revision: Math.max(0, Math.trunc(numberValue(raw.revision))),
    parentRevisionId: nullableString(raw.parent_revision_id ?? raw.parentRevisionId),
    graph: mapCanvasGraph(raw.graph ?? raw.canvas_graph ?? {}),
    changeSummary: array(raw.change_summary ?? raw.changeSummary).filter((entry): entry is string => typeof entry === "string").map((entry) => safeText(entry, "Canvas update")),
    checksum: stringValue(raw.checksum, ""),
    createdBy: raw.created_by === "agent" || raw.createdBy === "agent" ? "agent" : raw.created_by === "system" || raw.createdBy === "system" ? "system" : "user",
    createdAt: stringValue(raw.created_at ?? raw.createdAt, now()),
  };
}

function mapNodeLayout(value: unknown): CanvasNodeLayout {
  const raw = record(value);
  return { x: numberValue(raw.x), y: numberValue(raw.y), width: typeof raw.width === "number" ? raw.width : null, height: typeof raw.height === "number" ? raw.height : null };
}

function mapGroupLayout(value: unknown): CanvasGroupLayout | undefined {
  const raw = record(value);
  const x = numberValue(raw.x, Number.NaN);
  const y = numberValue(raw.y, Number.NaN);
  const width = numberValue(raw.width, Number.NaN);
  const height = numberValue(raw.height, Number.NaN);
  if (![x, y, width, height].every(Number.isFinite) || width <= 0 || height <= 0) return undefined;
  return { x, y, width, height };
}

export function mapCanvasLayout(value: unknown, canvasId = "cvs_unavailable", revision = 0): CanvasLayout {
  const raw = record(value);
  const rawNodes = record(raw.nodes);
  const nodes: Record<string, CanvasNodeLayout> = {};
  Object.entries(rawNodes).forEach(([id, layout]) => { nodes[safeId(id, "node_unavailable")] = mapNodeLayout(layout); });
  const rawGroups = record(raw.groups);
  const groups: Record<string, CanvasGroupLayout> = {};
  Object.entries(rawGroups).forEach(([id, layout]) => {
    const mapped = mapGroupLayout(layout);
    if (mapped) groups[safeId(id, "group_unavailable")] = mapped;
  });
  const viewport = record(raw.viewport);
  return {
    canvasId: safeId(raw.canvas_id ?? raw.canvasId, canvasId),
    revision: Math.max(0, Math.trunc(numberValue(raw.revision, revision))),
    nodes,
    groups,
    viewport: { x: numberValue(viewport.x), y: numberValue(viewport.y), zoom: Math.max(0.1, Math.min(4, numberValue(viewport.zoom, 1))) },
    updatedAt: stringValue(raw.updated_at ?? raw.updatedAt, now()),
  };
}

export function mapCanvasHydration(value: unknown, canvasId?: string): CanvasHydration {
  const raw = record(value);
  const rawCanvas = record(raw.canvas ?? raw.document ?? raw);
  const canvas = mapCanvasDocument(rawCanvas);
  const resolvedCanvasId = canvasId ?? canvas.canvasId;
  const rawRevision = raw.revision ?? raw.current_revision ?? raw.currentRevision;
  const revision = mapCanvasRevision(rawRevision ?? { canvas_id: resolvedCanvasId, graph: raw.graph }, resolvedCanvasId);
  const layout = mapCanvasLayout(raw.layout ?? raw.canvas_layout ?? {}, resolvedCanvasId, revision.revision);
  return { canvas, revision, layout };
}

function mapAction(value: unknown): CanvasAction {
  const raw = record(value);
  const nested = record(raw.action);
  return {
    actionId: nullableString(raw.action_id ?? raw.actionId ?? nested.action_id ?? nested.actionId) ?? undefined,
    actionType: actionType(raw.action_type ?? raw.actionType ?? raw.type ?? nested.action_type ?? nested.actionType),
    nodeId: nullableString(raw.node_id ?? raw.nodeId ?? nested.node_id ?? nested.nodeId) ?? undefined,
    targetNodeId: nullableString(raw.target_node_id ?? raw.targetNodeId ?? nested.target_node_id ?? nested.targetNodeId) ?? undefined,
    payload: record(raw.payload ?? nested.payload),
  };
}

const reviewedAgentActionTypes: CanvasAgentPlan["actions"][number]["actionType"][] = [
  "add_node",
  "update_node",
  "remove_node",
  "connect",
  "disconnect",
  "group",
  "ungroup",
  "reorder",
  "bind",
  "adopt_output",
  "submit_review",
  "request_revision",
];

function mapReviewedAgentAction(value: unknown): CanvasAgentPlan["actions"][number] {
  const raw = record(value);
  const nested = record(raw.action);
  const wireType = raw.action_type ?? raw.actionType ?? raw.type ?? nested.action_type ?? nested.actionType;
  const reviewedAliases: Record<string, CanvasAgentPlan["actions"][number]["actionType"]> = {
    connect_nodes: "connect",
    disconnect_nodes: "disconnect",
    group_nodes: "group",
    ungroup_nodes: "ungroup",
    reorder_group: "reorder",
    bind_existing_output: "bind",
  };
  const reviewedType = typeof wireType === "string" ? (reviewedAliases[wireType] ?? wireType) : "";
  if (!reviewedAgentActionTypes.includes(reviewedType as CanvasAgentPlan["actions"][number]["actionType"])) {
    throw new Error("Canvas Agent reviewed plans cannot contain execution or unknown actions");
  }
  const action = mapAction(value);
  return {
    ...action,
    actionType: reviewedType as CanvasAgentPlan["actions"][number]["actionType"],
  };
}

export function mapCanvasActionResult(value: unknown, canvasId?: string): CanvasActionResult {
  const raw = record(value);
  const hydrationRaw = raw.hydration ?? (raw.canvas && (raw.revision || raw.current_revision) ? raw : undefined);
  const rawAction = record(raw.action);
  return {
    actionId: safeId(raw.action_id ?? raw.actionId ?? rawAction.action_id ?? rawAction.actionId, "cva_unavailable"),
    actionType: actionType(raw.action_type ?? raw.actionType ?? rawAction.action_type ?? rawAction.actionType ?? raw.action),
    status: raw.status === "rejected" ? "rejected" : raw.status === "completed" ? "completed" : raw.status === "queued" ? "queued" : "accepted",
    message: typeof raw.message === "string" ? safeText(raw.message, "Canvas action accepted") : undefined,
    revision: raw.revision ? mapCanvasRevision(raw.revision, canvasId) : undefined,
    canvas: raw.canvas ? mapCanvasDocument(raw.canvas) : undefined,
    hydration: hydrationRaw ? mapCanvasHydration(hydrationRaw, canvasId) : undefined,
    result: record(raw.result),
  };
}

function mapPlan(value: unknown, canvasId?: string): CanvasAgentPlan {
  const raw = record(value);
  return {
    planId: safeId(raw.plan_id ?? raw.planId ?? raw.id, "cap_unavailable"),
    canvasId: safeId(raw.canvas_id ?? raw.canvasId ?? canvasId, "cvs_unavailable"),
    baseRevisionId: safeId(raw.base_revision_id ?? raw.baseRevisionId ?? raw.base_canvas_revision_id ?? raw.baseCanvasRevisionId, "cvr_unavailable"),
    baseRevisionChecksum: stringValue(raw.base_revision_checksum ?? raw.baseRevisionChecksum ?? raw.base_canvas_checksum ?? raw.baseCanvasChecksum),
    summary: typeof raw.summary === "string"
      ? raw.summary.slice(0, 4000).split("\n").map((line) => safeText(line, "", 4000)).filter(Boolean).join("\n") || "Agent proposed Canvas changes"
      : "Agent proposed Canvas changes",
    actions: array(raw.actions).map(mapReviewedAgentAction),
    status: raw.status === "applied" || raw.status === "rejected" || raw.status === "stale" ? raw.status : "ready",
    createdAt: stringValue(raw.created_at ?? raw.createdAt, now()),
  };
}

function proposalStatus(value: unknown): CanvasAgentProposal["status"] | null {
  return value === "proposed" || value === "applying" || value === "applied" || value === "discarded" ? value : null;
}

/** Keep selection context opaque and bounded before crossing the HTTP boundary. */
function selectedNodeIds(value: readonly string[] | undefined): string[] {
  if (!Array.isArray(value)) return [];
  return Array.from(new Set(value
    .filter((entry): entry is string => typeof entry === "string")
    .map((entry) => entry.trim())
    .filter((entry) => entry.length > 0 && !/[\\/]/.test(entry) && !/\.\./.test(entry))))
    .slice(0, 32);
}

export function mapCanvasAgentProposal(value: unknown, canvasId?: string, planId?: string): CanvasAgentProposal {
  const raw = record(value);
  return {
    proposalId: safeId(raw.proposal_id ?? raw.proposalId ?? raw.id, "aps_unavailable"),
    canvasId: safeId(raw.canvas_id ?? raw.canvasId ?? raw.artifact_id ?? raw.artifactId ?? canvasId, "cvs_unavailable"),
    planId: nullableString(raw.plan_id ?? raw.planId ?? planId),
    sessionId: nullableString(raw.session_id ?? raw.sessionId),
    turnId: nullableString(raw.turn_id ?? raw.turnId ?? raw.assistant_turn_id ?? raw.assistantTurnId),
    promptRevisionId: nullableString(raw.prompt_revision_id ?? raw.promptRevisionId),
    status: proposalStatus(raw.status) ?? "proposed",
    createdAt: stringValue(raw.created_at ?? raw.createdAt, now()),
  };
}

export function mapCanvasAgentJob(value: unknown, canvasId?: string): CanvasAgentJob {
  const raw = record(value);
  const plan = raw.plan ? mapPlan(raw.plan, canvasId) : null;
  const promptJob = record(raw.prompt_job ?? raw.promptJob);
  return {
    jobId: safeId(raw.job_id ?? raw.jobId ?? raw.id, "cag_unavailable"),
    canvasId: safeId(raw.canvas_id ?? raw.canvasId ?? canvasId, "cvs_unavailable"),
    prompt: safeText(raw.prompt, "Canvas agent request"),
    status: raw.status === "running" || raw.status === "recovering" || raw.status === "succeeded" || raw.status === "failed" || raw.status === "cancelled" || raw.status === "stale" ? raw.status : "queued",
    promptJobId: nullableString(raw.prompt_job_id ?? raw.promptJobId ?? promptJob.job_id ?? promptJob.jobId),
    planId: nullableString(raw.plan_id ?? raw.planId ?? plan?.planId),
    plan,
    proposalId: nullableString(raw.proposal_id ?? raw.proposalId),
    proposalStatus: proposalStatus(raw.proposal_status ?? raw.proposalStatus),
    sessionId: nullableString(raw.session_id ?? raw.sessionId),
    turnId: nullableString(raw.turn_id ?? raw.turnId ?? raw.assistant_turn_id ?? raw.assistantTurnId),
    promptRevisionId: nullableString(raw.prompt_revision_id ?? raw.promptRevisionId),
    message: typeof raw.message === "string" ? safeText(raw.message, "Agent request unavailable") : null,
    createdAt: stringValue(raw.created_at ?? raw.createdAt, now()),
  };
}

function errorFor(status: number): StudioApiError {
  const code = status === 401 ? "unauthorized" : status === 403 ? "forbidden" : status === 404 ? "not_found" : status === 409 ? "conflict" : status === 422 ? "invalid_request" : "request_error";
  const message = code === "unauthorized" ? "Authentication is required to use Canvas." : code === "forbidden" ? "This Studio session cannot use Canvas." : code === "not_found" ? "The Canvas resource was not found." : code === "conflict" ? "The Canvas changed; reload before continuing." : code === "invalid_request" ? "The Canvas request could not be accepted." : "The Canvas request could not be completed.";
  return new StudioApiError(status, code, message, status >= 500);
}

function toWireAction(input: CanvasActionInput): JsonRecord {
  const action = input.action;
  const canonicalType: Record<string, string> = { connect: "connect_nodes", disconnect: "disconnect_nodes", group: "group_nodes", ungroup: "ungroup_nodes", reorder: "reorder_group", bind: "bind_existing_output", generate: "generate_node", regenerate: "regenerate_node" };
  const payload: JsonRecord = { ...record(action.payload) };
  if (action.nodeId) payload.node_id = action.nodeId;
  if (action.targetNodeId) payload.target_node_id = action.targetNodeId;
  const keyAliases: Record<string, string> = { sourceSlot: "source_slot", targetSlot: "target_slot", edgeId: "edge_id", groupId: "group_id", nodeIds: "node_ids", orderIndex: "order_index", skillId: "skill_id", freeText: "free_text", candidateIndex: "candidate_index", candidateId: "candidate_id" };
  Object.entries(keyAliases).forEach(([from, to]) => { if (payload[from] !== undefined && payload[to] === undefined) { payload[to] = payload[from]; delete payload[from]; } });
  // ``group_nodes`` uses a strict nested group envelope.  Normalize the
  // convenience camelCase names inside that envelope as well; otherwise the
  // server's Pydantic boundary would reject a browser-originated group.
  if (payload.group && typeof payload.group === "object" && !Array.isArray(payload.group)) {
    const group = { ...record(payload.group) };
    Object.entries(keyAliases).forEach(([from, to]) => { if (group[from] !== undefined && group[to] === undefined) { group[to] = group[from]; delete group[from]; } });
    payload.group = group;
  }
  // Image branch actions keep the resolver-backed source request alongside
  // the child node envelope.  Normalize only the known semantic aliases;
  // source bindings/checksums remain server-owned and are never accepted from
  // this browser boundary.
  const branchSource = record(payload.branch_source ?? payload.branchSource);
  if (Object.keys(branchSource).length > 0) {
    const normalizedBranchSource = { ...branchSource };
    const branchAliases: Record<string, string> = { sourceNodeId: "source_node_id", maskAssetId: "mask_asset_id" };
    Object.entries(branchAliases).forEach(([from, to]) => {
      if (normalizedBranchSource[from] !== undefined && normalizedBranchSource[to] === undefined) {
        normalizedBranchSource[to] = normalizedBranchSource[from];
        delete normalizedBranchSource[from];
      }
    });
    const regionPlan = mapImageRegionPlan(normalizedBranchSource.region_plan ?? normalizedBranchSource.regionPlan);
    if (regionPlan) normalizedBranchSource.region_plan = snakeImageRegionPlan(regionPlan);
    delete normalizedBranchSource.regionPlan;
    payload.branch_source = normalizedBranchSource;
    if (payload.branchSource !== undefined) delete payload.branchSource;
  }
  const connectAction = action.actionType === "connect";
  let wirePayload = payload;
  if (connectAction && (action.nodeId || action.targetNodeId)) {
    const edge: JsonRecord = { ...payload, source_node_id: action.nodeId, target_node_id: action.targetNodeId };
    delete edge.node_id;
    // The backend's connect_nodes authority accepts either a flat edge or an
    // envelope containing exactly `edge`; do not leave the convenience fields
    // beside that envelope or strict payload validation rejects the request.
    wirePayload = { edge };
  }
  const binding = record(wirePayload.binding ?? wirePayload.source ?? wirePayload.output);
  if (Object.keys(binding).length) {
    const wireBinding = { ...binding };
    if (wireBinding.bindingId !== undefined) { wireBinding.binding_id = wireBinding.bindingId; delete wireBinding.bindingId; }
    if (wireBinding.sourceType !== undefined) { wireBinding.source_type = wireBinding.sourceType; delete wireBinding.sourceType; }
    if (wireBinding.sourceId !== undefined) { wireBinding.source_id = wireBinding.sourceId; delete wireBinding.sourceId; }
    if (wireBinding.sourceChecksum !== undefined) { wireBinding.source_checksum = wireBinding.sourceChecksum; delete wireBinding.sourceChecksum; }
    if (wireBinding.runId !== undefined) { wireBinding.run_id = wireBinding.runId; delete wireBinding.runId; }
    if (wireBinding.assetId !== undefined) { wireBinding.asset_id = wireBinding.assetId; delete wireBinding.assetId; }
    if (wireBinding.outputVersionId !== undefined) { wireBinding.output_version_id = wireBinding.outputVersionId; delete wireBinding.outputVersionId; }
    if (wireBinding.adoptedAt !== undefined) { wireBinding.adopted_at = wireBinding.adoptedAt; delete wireBinding.adoptedAt; }
    wirePayload.binding = wireBinding;
  }
  return {
    action_id: action.actionId,
    action_type: canonicalType[action.actionType] ?? action.actionType,
    node_id: connectAction ? undefined : action.nodeId,
    target_node_id: connectAction ? undefined : action.targetNodeId,
    payload: wirePayload,
    expected_revision_id: input.expectedRevisionId,
    expected_revision_checksum: input.expectedRevisionChecksum,
    idempotency_key: input.idempotencyKey,
  };
}

function toWireLayout(input: CanvasLayoutInput): JsonRecord {
  return { revision: input.revision, nodes: input.nodes, ...(input.groups ? { groups: input.groups } : {}), viewport: input.viewport };
}

function sameLayoutGeometry(left: CanvasLayout, right: CanvasLayoutInput): boolean {
  if (left.viewport.x !== right.viewport.x || left.viewport.y !== right.viewport.y || left.viewport.zoom !== right.viewport.zoom) return false;
  const leftIds = Object.keys(left.nodes).sort();
  const rightIds = Object.keys(right.nodes).sort();
  if (leftIds.length !== rightIds.length || !leftIds.every((id, index) => {
    if (id !== rightIds[index]) return false;
    const a = left.nodes[id];
    const b = right.nodes[id];
    return a.x === b.x && a.y === b.y && (a.width ?? null) === (b.width ?? null) && (a.height ?? null) === (b.height ?? null);
  })) return false;
  const leftGroups = left.groups ?? {};
  const rightGroups = right.groups ?? {};
  const leftGroupIds = Object.keys(leftGroups).sort();
  const rightGroupIds = Object.keys(rightGroups).sort();
  return leftGroupIds.length === rightGroupIds.length && leftGroupIds.every((id, index) => {
    if (id !== rightGroupIds[index]) return false;
    const a = leftGroups[id];
    const b = rightGroups[id];
    return a.x === b.x && a.y === b.y && a.width === b.width && a.height === b.height;
  });
}

/** HTTP adapter for the semantic Canvas routes. */
export function createHttpCanvasApiClient(options: CanvasApiClientOptions = {}): CanvasApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const headers = new Headers(init.headers);
    ["x-role", "x-scope", "scope", "x-scope-context", "x-tenant-id", "x-principal-id", "x-session-id", "x-workspace-id", "x-project-id"].forEach((name) => headers.delete(name));
    headers.set("Accept", "application/json");
    if (init.body && !(init.body instanceof FormData)) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { ...init, headers });
    if (!response.ok) {
      // payload修復を許可する専用codeだけを読む。詳細・秘密値はUIへ戻さない。
      let envelope: unknown;
      try { envelope = await response.json(); } catch { /* 不明な応答は通常エラー */ }
      if (response.status === 422 && record(record(envelope).error).code === "canvas_video_legacy_settings_rejected") throw new StudioApiError(422, "canvas_video_legacy_settings_rejected", "Legacy video settings were rejected before a Run was created.");
      throw errorFor(response.status);
    }
    if (response.status === 204) return undefined as T;
    return await response.json() as T;
  }
  return {
    simulation: false,
    async listCanvases() { const raw = await request<unknown>("/api/v1/canvases"); const value = record(raw); return array(Array.isArray(raw) ? raw : value.items ?? value.canvases).map(mapCanvasDocument); },
    async createCanvas(input) { const raw = await request<unknown>("/api/v1/canvases", { method: "POST", body: JSON.stringify({ title: input.title, brief: input.brief ?? "", workspace_id: input.workspaceId, project_id: input.projectId, idempotency_key: input.idempotencyKey }) }); return raw && (record(raw).revision || record(raw).layout) ? mapCanvasHydration(raw) : mapCanvasDocument(raw); },
    async getCanvas(canvasId) {
      const raw = await request<unknown>(`/api/v1/canvases/${encodeURIComponent(canvasId)}`);
      const rawRecord = record(raw);
      const mapped = mapCanvasHydration(raw, canvasId);
      if (rawRecord.revision || rawRecord.current_revision || rawRecord.currentRevision || rawRecord.graph || rawRecord.layout) return mapped;
      const revisionId = mapped.canvas.currentRevisionId;
      if (!revisionId) return mapped;
      const [revisionRaw, layoutRaw] = await Promise.all([
        request<unknown>(`/api/v1/canvases/${encodeURIComponent(canvasId)}/revisions/${encodeURIComponent(revisionId)}`),
        request<unknown>(`/api/v1/canvases/${encodeURIComponent(canvasId)}/layout`),
      ]);
      const revision = mapCanvasRevision(revisionRaw, canvasId);
      const layout = mapCanvasLayout(layoutRaw, canvasId, revision.revision);
      return { ...mapped, revision, layout };
    },
    async updateCanvas(canvasId, input) { return mapCanvasDocument(await request<unknown>(`/api/v1/canvases/${encodeURIComponent(canvasId)}`, { method: "PATCH", body: JSON.stringify({ title: input.title, brief: input.brief, status: input.status, expected_revision_checksum: input.expectedRevisionChecksum }) })); },
    async duplicateCanvas(canvasId, input) { return mapCanvasHydration(await request<unknown>(`/api/v1/canvases/${encodeURIComponent(canvasId)}/duplicate`, { method: "POST", body: JSON.stringify({ expected_revision_id: input.expectedRevisionId, expected_revision_checksum: input.expectedRevisionChecksum, expected_layout_revision: input.expectedLayoutRevision, title: input.title, idempotency_key: input.idempotencyKey }) }), canvasId); },
    async listRevisions(canvasId) { const raw = await request<unknown>(`/api/v1/canvases/${encodeURIComponent(canvasId)}/revisions`); const value = record(raw); return array(Array.isArray(raw) ? raw : value.items ?? value.revisions).map((item) => mapCanvasRevision(item, canvasId)); },
    async getRevision(canvasId, revisionId) { return mapCanvasRevision(await request<unknown>(`/api/v1/canvases/${encodeURIComponent(canvasId)}/revisions/${encodeURIComponent(revisionId)}`), canvasId); },
    async getLayout(canvasId) { return mapCanvasLayout(await request<unknown>(`/api/v1/canvases/${encodeURIComponent(canvasId)}/layout`), canvasId); },
    async updateLayout(canvasId, input) { return mapCanvasLayout(await request<unknown>(`/api/v1/canvases/${encodeURIComponent(canvasId)}/layout`, { method: "PUT", body: JSON.stringify(toWireLayout(input)) }), canvasId, input.revision); },
    async createAction(canvasId, input) { const raw = await request<unknown>(`/api/v1/canvases/${encodeURIComponent(canvasId)}/actions`, { method: "POST", body: JSON.stringify(toWireAction(input)), headers: input.idempotencyKey ? { "Idempotency-Key": input.idempotencyKey } : undefined }); const value = record(raw); return value.canvas && (value.revision || value.current_revision || value.hydration) ? mapCanvasActionResult(raw, canvasId) : mapCanvasActionResult(raw, canvasId); },
    async getAction(canvasId, actionId) { return mapCanvasActionResult(await request<unknown>(`/api/v1/canvases/${encodeURIComponent(canvasId)}/actions/${encodeURIComponent(actionId)}`), canvasId); },
    async listEvents(canvasId) { const raw = await request<unknown>(`/api/v1/canvases/${encodeURIComponent(canvasId)}/events`); const value = record(raw); return array(Array.isArray(raw) ? raw : value.items ?? value.events).map((item, index) => { const entry = record(item); const actor = entry.actor ?? entry.actor_type ?? entry.actorType; return { eventId: safeId(entry.event_id ?? entry.eventId, `cve_unavailable_${index}`), canvasId, revisionId: nullableString(entry.revision_id ?? entry.revisionId), actionId: nullableString(entry.action_id ?? entry.actionId), eventType: safeText(entry.event_type ?? entry.eventType, "canvas_event"), actor: actor === "agent" || actor === "system" ? actor : "user", summary: safeText(entry.summary ?? entry.event_type ?? entry.eventType, "Canvas updated"), createdAt: stringValue(entry.created_at ?? entry.createdAt, now()) }; }); },
    async createAgentJob(canvasId, input) {
      const nodeIds = selectedNodeIds(input.selectedNodeIds);
      return mapCanvasAgentJob(await request<unknown>(`/api/v1/canvases/${encodeURIComponent(canvasId)}/agent/jobs`, {
        method: "POST",
        body: JSON.stringify({
          prompt: input.prompt,
          provider_id: input.providerId,
          model_id: input.modelId,
          external_egress_approved: input.externalEgressApproved,
          max_cost_micros: input.maxCostMicros,
          tagger_license_acknowledged: input.taggerLicenseAcknowledged === true,
          expected_revision_id: input.expectedRevisionId,
          expected_revision_checksum: input.expectedRevisionChecksum,
          ...(nodeIds.length ? { selected_node_ids: nodeIds } : {}),
          idempotency_key: input.idempotencyKey,
        }),
      }), canvasId);
    },
    async getAgentJob(canvasId, jobId) { return mapCanvasAgentJob(await request<unknown>(`/api/v1/canvases/${encodeURIComponent(canvasId)}/agent/jobs/${encodeURIComponent(jobId)}`), canvasId); },
    async getConversation(canvasId) { return await request<import("@studio/agent-chat").Conversation>(`/api/v1/canvases/${encodeURIComponent(canvasId)}/agent/conversation`); },
    async cancelAgentJob(canvasId, jobId) { return mapCanvasAgentJob(await request<unknown>(`/api/v1/canvases/${encodeURIComponent(canvasId)}/agent/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" }), canvasId); },
    async getAgentPlan(canvasId, planId) { return mapPlan(await request<unknown>(`/api/v1/canvases/${encodeURIComponent(canvasId)}/agent/plans/${encodeURIComponent(planId)}`), canvasId); },
    async applyAgentPlan(canvasId, planId, expectedRevisionChecksum) { return mapCanvasActionResult(await request<unknown>(`/api/v1/canvases/${encodeURIComponent(canvasId)}/agent/plans/${encodeURIComponent(planId)}/apply`, { method: "POST", body: JSON.stringify({ expected_revision_checksum: expectedRevisionChecksum }) }), canvasId); },
    async discardAgentPlan(canvasId, planId) { return mapCanvasAgentProposal(await request<unknown>(`/api/v1/canvases/${encodeURIComponent(canvasId)}/agent/plans/${encodeURIComponent(planId)}/discard`, { method: "POST" }), canvasId, planId); },
    async getAssetTags(assetId) { return await request<{ checksum: string; tags: string[]; revision: string }>(`/api/v1/assets/${encodeURIComponent(assetId)}/tags`); },
    async saveAssetTags(assetId, checksum, tags, revision) { return await request<{ revision: string }>(`/api/v1/assets/${encodeURIComponent(assetId)}/tags`, { method: "PUT", body: JSON.stringify({ expected_checksum: checksum, tags, expected_revision: revision }) }); },
    async analyzeAssetTags(assetId, input) {
      const result = record(await request<unknown>(`/api/v1/assets/${encodeURIComponent(assetId)}/tag-analysis`, {
        method: "POST",
        body: JSON.stringify({ expected_checksum: input.checksum, threshold: input.threshold, include_group_labels: true, model_id: input.modelId, license_acknowledged: input.licenseAcknowledged }),
      }));
      return { tags: array(result.tags).flatMap((value) => {
        const item = record(value);
        return typeof item.tag === "string" && typeof item.confidence === "number"
          ? [{ tag: item.tag, confidence: item.confidence, group: typeof item.group === "string" ? item.group : undefined }]
          : [];
      }) };
    },
    async requestImageContext(input) {
      return mapCanvasImageContextResult(await request<unknown>("/api/v1/canvas/agent/tools/image-context", {
        method: "POST",
        body: JSON.stringify(toWireCanvasImageContextRequest(input)),
        headers: { "Idempotency-Key": input.idempotencyKey },
      }));
    },
  };
}

function defaultLayout(canvasId: string, revision: number, nodes: CanvasNode[]): CanvasLayout {
  const layouts: Record<string, CanvasNodeLayout> = {};
  nodes.forEach((node, index) => { layouts[node.nodeId] = { x: (index % 3) * 280, y: Math.floor(index / 3) * 190, width: 240, height: 150 }; });
  return { canvasId, revision, nodes: layouts, groups: {}, viewport: { x: 0, y: 0, zoom: 1 }, updatedAt: now() };
}

function fakeHydration(canvas: CanvasDocument, revision: CanvasRevision, layout?: CanvasLayout): CanvasHydration {
  return { canvas: clone(canvas), revision: clone(revision), layout: clone(layout ?? defaultLayout(canvas.canvasId, revision.revision, revision.graph.nodes)) };
}

/** In-memory Canvas used by fake mode and browser tests. */
export function createFakeCanvasApiClient(initial?: Partial<CanvasHydration>): CanvasApiClient {
  const canvasId = initial?.canvas?.canvasId ?? "cvs_fake_studio";
  const timestamp = now();
  const seedNodes: CanvasNode[] = initial?.revision?.graph.nodes ?? [
    { nodeId: "cvn_brief", kind: "brief", title: "Production brief", instruction: "Describe the piece", payload: {}, execution: null, currentOutput: null, candidates: [], status: "ready", staleInputs: [], orderIndex: 0 },
    { nodeId: "cvn_image", kind: "image", title: "Key image", instruction: "Generate a visual direction", payload: {}, execution: { kind: "image", summary: "Image generation" }, currentOutput: null, candidates: [], status: "draft", staleInputs: [], orderIndex: 1 },
    { nodeId: "cvn_review", kind: "review", title: "Review direction", instruction: "Choose the direction to take forward", payload: { question: "Which direction should we take forward?", choices: [{ id: "recommended", label: "Use the recommended direction", recommended: true }, { id: "revise", label: "Request a revision" }], allowFreeText: true }, execution: { kind: "manual", summary: "Choice-card review gate" }, currentOutput: null, candidates: [], status: "review", staleInputs: [], orderIndex: 2 },
  ];
  const graph: CanvasGraph = initial?.revision?.graph ?? { schemaVersion: 1, nodes: seedNodes, edges: [{ edgeId: "cve2_brief_image", sourceNodeId: "cvn_brief", targetNodeId: "cvn_image", relation: "depends_on", sourceSlot: "output", targetSlot: "input" }], groups: [] };
  const canvas: CanvasDocument = initial?.canvas ?? { canvasId, title: "MiniMax production canvas", brief: "", status: "active", createdAt: timestamp, updatedAt: timestamp, currentRevisionId: "cvr_fake_studio_1", currentRevisionChecksum: "fake-checksum-1" };
  const revision: CanvasRevision = initial?.revision ?? { revisionId: "cvr_fake_studio_1", canvasId, revision: 1, parentRevisionId: null, graph, checksum: "fake-checksum-1", createdBy: "system", createdAt: timestamp };
  let current = fakeHydration(canvas, revision, initial?.layout);
  const canvases = new Map<string, CanvasHydration>([[canvas.canvasId, clone(current)]]);
  const createReceipts = new Map<string, CanvasHydration>();
  const duplicateReceipts = new Map<string, CanvasHydration>();
  const revisionsByCanvas = new Map<string, Map<string, CanvasRevision>>([[canvas.canvasId, new Map([[revision.revisionId, clone(revision)]])]]);
  const revisionBucket = (targetCanvasId: string) => {
    const existing = revisionsByCanvas.get(targetCanvasId);
    if (existing) return existing;
    const created = new Map<string, CanvasRevision>();
    revisionsByCanvas.set(targetCanvasId, created);
    return created;
  };
  const actions = new Map<string, CanvasActionResult>();
  const actionReceipts = new Map<string, { digest: string; result: CanvasActionResult }>();
  const jobs = new Map<string, CanvasAgentJob>();
  let serial = 1;
  const next = (prefix: string) => `${prefix}_fake_${serial++}`;
  const publishCurrent = (value: CanvasHydration) => {
    current = clone(value);
    canvases.set(value.canvas.canvasId, clone(value));
  };
  function updateGraph(action: CanvasAction, createdBy: CanvasRevision["createdBy"] = "user"): CanvasRevision {
    const oldGraph = current.revision.graph;
    let nodes = oldGraph.nodes.map(clone);
    let edges = oldGraph.edges.map(clone);
    let groups = oldGraph.groups.map(clone);
    const nodeId = action.nodeId;
    if (action.actionType === "add_node") {
      const payload = record(action.payload);
      const nodeParams = record(payload.node ?? payload);
      const branchSource = record(payload.branch_source ?? payload.branchSource);
      const branchOperation = branchSource.operation === "inpaint" || branchSource.operation === "ai_edit" || branchSource.operation === "variation" || branchSource.operation === "region_edit" || branchSource.operation === "video_i2va" ? branchSource.operation : undefined;
      const branchParentId = typeof branchSource.source_node_id === "string" ? branchSource.source_node_id : typeof branchSource.sourceNodeId === "string" ? branchSource.sourceNodeId : undefined;
      const branchParent = branchParentId ? nodes.find((node) => node.nodeId === branchParentId) : undefined;
      const branchBinding = branchParent?.currentOutput ?? null;
      const branchRegionPlan = mapImageRegionPlan(branchSource.region_plan ?? branchSource.regionPlan);
      const branchMaskAssetId = typeof branchSource.mask_asset_id === "string" ? branchSource.mask_asset_id : typeof branchSource.maskAssetId === "string" ? branchSource.maskAssetId : undefined;
      const storyboardSource = record(nodeParams.storyboard_source ?? nodeParams.storyboardSource);
      const semanticPayload = typeof storyboardSource.sequence_id === "string"
        ? {
          contract: typeof storyboardSource.item_id === "string" ? "storyboard-scene.v1" : "storyboard-reference.v1",
          sequence_id: storyboardSource.sequence_id,
          revision: storyboardSource.revision,
          ...(typeof storyboardSource.item_id === "string" ? { item_id: storyboardSource.item_id } : {}),
        }
        : undefined;
      const branchPayload = branchOperation && branchParentId
        ? {
          branch_operation: branchOperation,
          branch_source_node_id: branchParentId,
          ...(branchBinding ? { branch_source_binding: clone(branchBinding), branch_source_lineage: { bound_source_type: branchBinding.sourceType, bound_source_id: branchBinding.sourceId, bound_source_checksum: branchBinding.sourceChecksum ?? null, bound_asset_id: branchBinding.assetId ?? null, bound_output_version_id: branchBinding.outputVersionId ?? null } } : {}),
          ...(branchMaskAssetId ? { branch_mask_asset_id: branchMaskAssetId } : {}),
          ...(branchOperation === "video_i2va" ? { h3_mode: "I2VA" } : { image_semantics: branchOperation === "inpaint" && branchMaskAssetId && branchBinding ? { inpaint: { asset_id: branchBinding.assetId ?? branchBinding.sourceId, mask_asset_id: branchMaskAssetId, add_original_image: true }, image_to_image: null } : { image_to_image: null, inpaint: null, ...(branchOperation === "region_edit" && branchRegionPlan && branchBinding ? { region_plan: snakeImageRegionPlan({ ...branchRegionPlan, regions: branchRegionPlan.regions.map((region) => region.operation === "create" ? region : { ...region, sourceAssetId: branchBinding.assetId ?? branchBinding.sourceId }) }) } : {}) } }),
        }
        : undefined;
      const child = { nodeId: safeId(nodeParams.node_id ?? nodeParams.nodeId, next("cvn")), kind: nodeKind(nodeParams.kind), title: safeText(nodeParams.title, "New canvas node"), instruction: typeof nodeParams.instruction === "string" ? safeText(nodeParams.instruction, "") : undefined, payload: semanticPayload ?? branchPayload ?? mapPayload(nodeParams.payload) ?? {}, execution: mapExecution(nodeParams.execution), currentOutput: null, candidates: [], status: "draft" as const, staleInputs: [], orderIndex: nodes.length };
      nodes = [...nodes, child];
      if (branchOperation && branchParentId && branchParent) {
        edges = [...edges, { edgeId: next("cve2"), sourceNodeId: branchParentId, targetNodeId: child.nodeId, sourceSlot: "output", targetSlot: "input", relation: "edit_input" }];
      }
    } else if (action.actionType === "connect") {
      const payload = record(action.payload);
      const relations: CanvasEdge["relation"][] = ["depends_on", "reference", "continuation", "audio", "edit_input"];
      const relation = relations.includes(payload.relation as CanvasEdge["relation"]) ? payload.relation as CanvasEdge["relation"] : "depends_on";
      const sourceSlot = safeText(payload.source_slot ?? payload.sourceSlot, "output", 80);
      const targetSlot = safeText(payload.target_slot ?? payload.targetSlot, "input", 80);
      if (action.nodeId && action.targetNodeId && !edges.some((edge) => edge.sourceNodeId === action.nodeId && edge.targetNodeId === action.targetNodeId && edge.relation === relation && edge.sourceSlot === sourceSlot && edge.targetSlot === targetSlot)) {
        edges = [...edges, { edgeId: safeId(payload.edge_id ?? payload.edgeId, next("cve2")), sourceNodeId: action.nodeId, targetNodeId: action.targetNodeId, relation, sourceSlot, targetSlot }];
      }
    } else if (action.actionType === "disconnect") {
      const payload = record(action.payload);
      const edgeId = typeof payload.edge_id === "string" ? payload.edge_id : typeof payload.edgeId === "string" ? payload.edgeId : undefined;
      if (edgeId) edges = edges.filter((edge) => edge.edgeId !== edgeId);
    } else if (action.actionType === "group") {
      const payload = record(action.payload);
      const groupParams = record(payload.group ?? payload);
      const groupId = safeId(groupParams.group_id ?? groupParams.groupId, next("cvg"));
      const nodeIds = array(groupParams.node_ids ?? groupParams.nodeIds).map((value, index) => safeId(value, `cvn_unavailable_${index}`));
      const group: CanvasGroup = { groupId, title: safeText(groupParams.title, "Canvas group"), nodeIds, orderIndex: numberValue(groupParams.order_index ?? groupParams.orderIndex, groups.length) };
      groups = [...groups, group];
      const grouped = new Set(nodeIds);
      nodes = nodes.map((node) => grouped.has(node.nodeId) ? { ...node, groupId, orderIndex: nodeIds.indexOf(node.nodeId) } : node);
    } else if (action.actionType === "ungroup") {
      const payload = record(action.payload);
      const groupId = nullableString(payload.group_id ?? payload.groupId);
      groups = groups.filter((group) => group.groupId !== groupId);
      nodes = nodes.map((node) => node.groupId === groupId ? { ...node, groupId: null, orderIndex: 0 } : node);
    } else if (action.actionType === "reorder") {
      const payload = record(action.payload);
      const groupId = nullableString(payload.group_id ?? payload.groupId);
      const groupIndex = groups.findIndex((group) => group.groupId === groupId);
      if (groupIndex >= 0) {
        const previous = new Set(groups[groupIndex].nodeIds);
        const nodeIds = array(payload.node_ids ?? payload.nodeIds).length > 0 ? array(payload.node_ids ?? payload.nodeIds).map((value, index) => safeId(value, `cvn_unavailable_${index}`)) : groups[groupIndex].nodeIds;
        groups[groupIndex] = { ...groups[groupIndex], title: typeof payload.title === "string" ? safeText(payload.title, groups[groupIndex].title) : groups[groupIndex].title, nodeIds, orderIndex: numberValue(payload.order_index ?? payload.orderIndex, groups[groupIndex].orderIndex) };
        const order = new Map(nodeIds.map((id, index) => [id, index]));
        nodes = nodes.map((node) => order.has(node.nodeId)
          ? { ...node, groupId: groups[groupIndex].groupId, orderIndex: order.get(node.nodeId) }
          : previous.has(node.nodeId) ? { ...node, groupId: null, orderIndex: 0 } : node);
      }
    } else if (nodeId) {
      const index = nodes.findIndex((node) => node.nodeId === nodeId);
      if (index >= 0) {
        const node = nodes[index];
        const payload = record(action.payload);
        if (action.actionType === "remove_node") {
          nodes = nodes.filter((entry) => entry.nodeId !== nodeId);
          edges = edges.filter((edge) => edge.sourceNodeId !== nodeId && edge.targetNodeId !== nodeId);
        } else if (action.actionType === "bind" || action.actionType === "adopt_output") {
          const candidateIndex = typeof payload.candidate_index === "number" ? Math.trunc(payload.candidate_index) : typeof payload.candidateIndex === "number" ? Math.trunc(payload.candidateIndex) : 0;
          const candidateId = typeof payload.candidate_id === "string" ? payload.candidate_id : typeof payload.candidateId === "string" ? payload.candidateId : undefined;
          const candidate = candidateId ? node.candidates?.find((entry) => entry.bindingId === candidateId) : node.candidates?.[candidateIndex];
          const bindingRaw = record(payload.binding ?? payload.source ?? payload.output);
          const binding = Object.keys(bindingRaw).length > 0 ? mapSource(bindingRaw) : candidate;
          nodes[index] = binding ? { ...node, currentOutput: binding, candidates: node.candidates?.filter((entry) => entry.bindingId !== binding.bindingId && entry.sourceId !== binding.sourceId), status: action.actionType === "bind" ? "ready" : "accepted", staleInputs: [] } : { ...node, status: action.actionType === "bind" ? "ready" : "accepted", staleInputs: [] };
        } else if (action.actionType === "generate" || action.actionType === "regenerate") {
          const output: CanvasSourceBinding = { bindingId: next("cvb"), sourceType: "output_version", sourceId: next("outv"), sourceChecksum: next("sha"), adoptedAt: now(), label: `${node.title} candidate` };
          nodes[index] = { ...node, candidates: [...(node.candidates ?? []), output], status: "review", progress: 100 };
        } else if (action.actionType === "submit_review") {
          const decision = payload.decision;
          nodes[index] = { ...node, status: decision === "accepted" ? "accepted" : decision === "rejected" || decision === "needs_revision" ? decision === "needs_revision" ? "stale" : "failed" : "review" };
        } else if (action.actionType === "request_revision") {
          nodes[index] = { ...node, status: "stale" };
        } else if (action.actionType === "update_node") {
          nodes[index] = { ...node, ...(typeof payload.title === "string" ? { title: safeText(payload.title, node.title) } : {}), ...(typeof payload.instruction === "string" ? { instruction: safeText(payload.instruction, node.instruction ?? "") } : {}) };
        }
      }
    }
    const nextRevision: CanvasRevision = { revisionId: next("cvr"), canvasId: current.canvas.canvasId, revision: current.revision.revision + 1, parentRevisionId: current.revision.revisionId, graph: { schemaVersion: 1, nodes, edges, groups }, changeSummary: [action.actionType.replace(/_/g, " ")], checksum: next("checksum"), createdBy, createdAt: now() };
    revisionBucket(current.canvas.canvasId).set(nextRevision.revisionId, clone(nextRevision));
    // Semantic revisions never advance the independent CanvasLayout CAS
    // revision. Only an explicit layout write owns that counter.
    publishCurrent(fakeHydration({ ...current.canvas, currentRevisionId: nextRevision.revisionId, currentRevisionChecksum: nextRevision.checksum, updatedAt: nextRevision.createdAt }, nextRevision, current.layout));
    return nextRevision;
  }
  return {
    simulation: true,
    async listCanvases() { return Array.from(canvases.values(), (value) => clone(value.canvas)); },
    async createCanvas(input: CreateCanvasInput) {
      if (input.idempotencyKey && createReceipts.has(input.idempotencyKey)) return clone(createReceipts.get(input.idempotencyKey)!);
      const created: CanvasDocument = { canvasId: next("cvs"), title: input.title, brief: input.brief ?? "", workspaceId: input.workspaceId, projectId: input.projectId, status: "active", createdAt: now(), updatedAt: now() };
      const createdRevision: CanvasRevision = { revisionId: next("cvr"), canvasId: created.canvasId, revision: 1, parentRevisionId: null, graph: { schemaVersion: 1, nodes: [], edges: [], groups: [] }, checksum: next("checksum"), createdBy: "user", createdAt: now() };
      publishCurrent(fakeHydration({ ...created, currentRevisionId: createdRevision.revisionId, currentRevisionChecksum: createdRevision.checksum }, createdRevision));
      revisionBucket(created.canvasId).set(createdRevision.revisionId, clone(createdRevision));
      if (input.idempotencyKey) createReceipts.set(input.idempotencyKey, clone(current));
      return clone(current);
    },
    async getCanvas(requestedId) {
      const value = canvases.get(requestedId);
      if (!value) throw new StudioApiError(404, "not_found", "Canvas not found");
      current = clone(value);
      return clone(value);
    },
    async updateCanvas(requestedId, input) {
      const value = canvases.get(requestedId);
      if (!value) throw new StudioApiError(404, "not_found", "Canvas not found");
      if (input.expectedRevisionChecksum && input.expectedRevisionChecksum !== value.revision.checksum) throw new StudioApiError(409, "conflict", "Canvas changed; reload before continuing");
      const { expectedRevisionChecksum: _expectedRevisionChecksum, ...changes } = input;
      void _expectedRevisionChecksum;
      const updated = { ...value, canvas: { ...value.canvas, ...changes, updatedAt: now() } };
      publishCurrent(updated);
      return clone(updated.canvas);
    },
    async duplicateCanvas(sourceCanvasId, input: DuplicateCanvasInput) {
      const receiptKey = `${sourceCanvasId}:${input.idempotencyKey}`;
      const winner = duplicateReceipts.get(receiptKey);
      if (winner) return clone(winner);
      const source = canvases.get(sourceCanvasId);
      if (!source) throw new StudioApiError(404, "not_found", "Canvas not found");
      if (input.expectedRevisionId !== source.revision.revisionId || input.expectedRevisionChecksum !== source.revision.checksum || input.expectedLayoutRevision !== source.layout.revision) throw new StudioApiError(409, "conflict", "Canvas changed; reload before duplicating");
      const targetCanvasId = next("cvs");
      const nodeIds = new Map(source.revision.graph.nodes.map((node) => [node.nodeId, next("cvn")]));
      const groupIds = new Map(source.revision.graph.groups.map((group) => [group.groupId, next("cvg")]));
      const remapBinding = (binding: CanvasSourceBinding): CanvasSourceBinding => ({ ...clone(binding), bindingId: next("cvb") });
      const stripDispatch = (value: unknown): unknown => {
        if (Array.isArray(value)) return value.map(stripDispatch);
        if (!value || typeof value !== "object") return value;
        const blocked = new Set(["run_id", "runid", "job_id", "jobid", "dispatch_receipt", "dispatchreceipt", "dispatch_result", "dispatchresult", "result"]);
        return Object.fromEntries(Object.entries(value as Record<string, unknown>).flatMap(([key, child]) => blocked.has(key.toLowerCase()) ? [] : [[key, stripDispatch(child)]]));
      };
      const duplicateNodes = source.revision.graph.nodes.map((node) => {
        const payload = stripDispatch(node.payload ?? {}) as CanvasNodePayload;
        const candidates = (node.candidates ?? []).map(remapBinding);
        const currentOutput = node.currentOutput ? remapBinding(node.currentOutput) : null;
        const wasActive = node.status === "queued" || node.status === "running";
        const reviewGate = node.kind === "review" || Boolean(payload.reviewGate ?? payload.review_gate ?? payload.requiresReview ?? payload.requires_review ?? payload.reviewRequired ?? payload.review_required ?? payload.review);
        const status = wasActive ? currentOutput ? "accepted" : candidates.length && reviewGate ? "review" : candidates.length ? "ready" : "draft" : node.status;
        return { ...clone(node), nodeId: nodeIds.get(node.nodeId)!, groupId: node.groupId ? groupIds.get(node.groupId) ?? null : null, payload, currentOutput, candidates, status } satisfies CanvasNode;
      });
      const duplicateGraph: CanvasGraph = {
        schemaVersion: 1,
        nodes: duplicateNodes,
        edges: source.revision.graph.edges.map((edge) => ({ ...clone(edge), edgeId: next("cve2"), sourceNodeId: nodeIds.get(edge.sourceNodeId)!, targetNodeId: nodeIds.get(edge.targetNodeId)! })),
        groups: source.revision.graph.groups.map((group) => ({ ...clone(group), groupId: groupIds.get(group.groupId)!, nodeIds: group.nodeIds.map((id) => nodeIds.get(id)!) })),
      };
      const createdAt = now();
      const targetRevision: CanvasRevision = { ...clone(source.revision), revisionId: next("cvr"), canvasId: targetCanvasId, revision: 1, parentRevisionId: null, graph: duplicateGraph, checksum: next("checksum"), changeSummary: ["Duplicated Canvas"], createdBy: "user", createdAt };
      const targetDocument: CanvasDocument = { ...clone(source.canvas), canvasId: targetCanvasId, title: input.title, status: "active", currentRevisionId: targetRevision.revisionId, currentRevisionChecksum: targetRevision.checksum, createdAt, updatedAt: createdAt };
      const targetLayout: CanvasLayout = { ...clone(source.layout), canvasId: targetCanvasId, revision: 1, nodes: Object.fromEntries(Object.entries(source.layout.nodes).flatMap(([id, layout]) => { const mapped = nodeIds.get(id); return mapped ? [[mapped, clone(layout)] as const] : []; })), groups: Object.fromEntries(Object.entries(source.layout.groups ?? {}).flatMap(([id, layout]) => { const mapped = groupIds.get(id); return mapped ? [[mapped, clone(layout)] as const] : []; })), updatedAt: createdAt };
      const duplicated = fakeHydration(targetDocument, targetRevision, targetLayout);
      publishCurrent(duplicated);
      revisionBucket(targetCanvasId).set(targetRevision.revisionId, clone(targetRevision));
      duplicateReceipts.set(receiptKey, clone(duplicated));
      return clone(duplicated);
    },
    async listRevisions(requestedId) { return Array.from(revisionsByCanvas.get(requestedId)?.values() ?? [], clone); },
    async getRevision(requestedId, revisionId) { const value = revisionsByCanvas.get(requestedId)?.get(revisionId); if (!value) throw new StudioApiError(404, "not_found", "Canvas revision not found"); return clone(value); },
    async getLayout() { return clone(current.layout); },
    async updateLayout(_canvasId, input) {
      if (input.revision !== current.layout.revision) throw new StudioApiError(409, "conflict", "Canvas layout changed; reload before continuing");
      if (sameLayoutGeometry(current.layout, input)) return clone(current.layout);
      publishCurrent({ ...current, layout: { ...current.layout, revision: current.layout.revision + 1, nodes: clone(input.nodes), groups: clone(input.groups ?? {}), viewport: input.viewport, updatedAt: now() } });
      return clone(current.layout);
    },
    async createAction(_canvasId, input) {
      const receiptKey = input.idempotencyKey;
      const digest = JSON.stringify({ action: input.action, expectedRevisionId: input.expectedRevisionId, expectedRevisionChecksum: input.expectedRevisionChecksum });
      const winner = receiptKey ? actionReceipts.get(receiptKey) : undefined;
      if (winner) {
        if (winner.result.hydration?.canvas.canvasId !== _canvasId) throw new StudioApiError(409, "conflict", "Canvas action idempotency key was used by another Canvas");
        if (winner.digest !== digest) throw new StudioApiError(409, "conflict", "Canvas action idempotency key was reused with different content");
        return clone(winner.result);
      }
      const requestedCanvas = canvases.get(_canvasId);
      if (!requestedCanvas) throw new StudioApiError(404, "not_found", "Canvas not found");
      current = clone(requestedCanvas);
      if (input.expectedRevisionId !== current.revision.revisionId || input.expectedRevisionChecksum !== current.revision.checksum) throw new StudioApiError(409, "conflict", "Canvas changed; reload before continuing");
      const revision = updateGraph(input.action);
      const result: CanvasActionResult = { actionId: input.action.actionId ?? next("cva"), actionType: input.action.actionType, status: "completed", revision: clone(revision), hydration: clone(current) };
      actions.set(result.actionId, result);
      if (receiptKey) actionReceipts.set(receiptKey, { digest, result: clone(result) });
      return clone(result);
    },
    async getAction(_canvasId, actionId) { const value = actions.get(actionId); if (!value) throw new StudioApiError(404, "not_found", "Canvas action not found"); return clone(value); },
    async listEvents() { return []; },
    async createAgentJob(_canvasId, input: CanvasAgentJobInput) {
      const availableNodeIds = new Set(current.revision.graph.nodes.map((node) => node.nodeId));
      const requestedNodeIds = selectedNodeIds(input.selectedNodeIds);
      const hasExplicitSelection = input.selectedNodeIds !== undefined;
      if (hasExplicitSelection && (requestedNodeIds.length !== input.selectedNodeIds!.length || requestedNodeIds.some((nodeId) => !availableNodeIds.has(nodeId)))) {
        throw new StudioApiError(409, "conflict", "Canvas agent selection is stale or invalid");
      }
      const targetNodeIds = hasExplicitSelection
        ? requestedNodeIds
        : current.revision.graph.nodes[0]?.nodeId ? [current.revision.graph.nodes[0].nodeId] : [];
      const instruction = safeText(input.prompt, "Canvas request");
      const actions: CanvasAgentPlan["actions"] = targetNodeIds.map((nodeId) => ({ actionType: "update_node", nodeId, payload: { instruction } }));
      const plan: CanvasAgentPlan = { planId: next("cap"), canvasId: current.canvas.canvasId, baseRevisionId: current.revision.revisionId, baseRevisionChecksum: current.revision.checksum, summary: `Agent plan for: ${instruction}`, actions, status: "ready", createdAt: now() };
      const proposalId = next("aps");
      const sessionId = next("ses");
      const job: CanvasAgentJob = { jobId: next("cag"), canvasId: current.canvas.canvasId, prompt: input.prompt, status: "succeeded", promptJobId: next("pgj"), planId: plan.planId, plan, proposalId, proposalStatus: "proposed", sessionId, turnId: next("atu"), promptRevisionId: next("prv"), createdAt: now() };
      jobs.set(job.jobId, clone(job)); return clone(job);
    },
    async getAgentJob(_canvasId, jobId) { const value = jobs.get(jobId); if (!value) throw new StudioApiError(404, "not_found", "Canvas agent job not found"); return clone(value); },
    async getConversation(canvasId) {
      const history = Array.from(jobs.values()).filter((job) => job.canvasId === canvasId);
      return { version: 1, id: canvasId, sessionId: history[0]?.sessionId ?? `ses_${canvasId}`, context: [{ kind: "canvas", id: canvasId, revision: current.revision.revisionId, checksum: current.revision.checksum }], messages: history.flatMap((job) => [{ id: `${job.jobId}-user`, role: "user" as const, text: job.prompt, createdAt: job.createdAt }, { id: `${job.jobId}-assistant`, role: "assistant" as const, text: job.plan?.summary ?? job.status, createdAt: job.createdAt, run: { id: job.jobId, status: job.status } }]) };
    },
    async cancelAgentJob(_canvasId, jobId) { const value = jobs.get(jobId); if (!value) throw new StudioApiError(404, "not_found", "Canvas agent job not found"); if (["queued", "running", "recovering"].includes(value.status)) value.status = "cancelled"; return clone(value); },
    async getAgentPlan(_canvasId, planId) { const value = Array.from(jobs.values()).find((job) => job.planId === planId)?.plan; if (!value) throw new StudioApiError(404, "not_found", "Canvas agent plan not found"); return clone(value); },
    async applyAgentPlan(_canvasId, planId, expectedRevisionChecksum) {
      const job = Array.from(jobs.values()).find((entry) => entry.planId === planId);
      const value = job?.plan;
      if (!value) throw new StudioApiError(404, "not_found", "Canvas agent plan not found");
      if (expectedRevisionChecksum && expectedRevisionChecksum !== current.revision.checksum) throw new StudioApiError(409, "conflict", "Canvas changed; reload before continuing");
      if (job?.proposalStatus === "discarded") throw new StudioApiError(409, "conflict", "Canvas agent plan was discarded");
      if (job?.proposalStatus === "applied") throw new StudioApiError(409, "conflict", "Canvas agent plan is already applied");
      let revision = current.revision;
      value.actions.forEach((action) => { revision = updateGraph(action, "agent"); });
      if (job) {
        const appliedPlan = { ...value, status: "applied" as const };
        jobs.set(job.jobId, { ...job, proposalStatus: "applied", plan: appliedPlan });
      }
      return { actionId: next("cva"), actionType: "apply_agent_plan", status: "completed", revision: clone(revision), hydration: clone(current) };
    },
    async discardAgentPlan(_canvasId, planId) {
      const job = Array.from(jobs.values()).find((entry) => entry.planId === planId);
      if (!job?.proposalId) throw new StudioApiError(404, "not_found", "Canvas agent plan not found");
      if (job.proposalStatus === "applied") throw new StudioApiError(409, "conflict", "Canvas agent plan is already applied");
      const discarded = { ...job, proposalStatus: "discarded" as const, plan: job.plan ? { ...job.plan, status: "rejected" as const } : job.plan };
      jobs.set(job.jobId, discarded);
      return { proposalId: job.proposalId, canvasId: job.canvasId, planId: job.planId, sessionId: job.sessionId, turnId: job.turnId, promptRevisionId: job.promptRevisionId, status: "discarded", createdAt: job.createdAt };
    },
  };
}

export const createHttpCanvasClient = createHttpCanvasApiClient;
export const createFakeCanvasClient = createFakeCanvasApiClient;
