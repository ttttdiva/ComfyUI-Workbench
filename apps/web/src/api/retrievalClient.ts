import type {
  RetrievalAnalyticsReport,
  RetrievalAnalyticsRollup,
  RetrievalApiClient,
  RetrievalCaseSummary,
  RetrievalFilters,
  RetrievalRebuildReceipt,
  RetrievalScope,
  RetrievalSearchPage,
} from "./retrievalTypes";
import type { AuthTransport } from "./auth";

type JsonRecord = Record<string, unknown>;

export interface RetrievalApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
}

export class RetrievalApiError extends Error {
  readonly status: number;
  readonly code: "unauthorized" | "forbidden" | "not_found" | "invalid_request" | "conflict" | "stale_cursor" | "request_error";
  readonly retryable: boolean;

  constructor(status: number, code: RetrievalApiError["code"], message: string, retryable = false) {
    super(message);
    this.name = "RetrievalApiError";
    this.status = status;
    this.code = code;
    this.retryable = retryable;
  }
}

function record(value: unknown): JsonRecord { return value && typeof value === "object" ? value as JsonRecord : {}; }
function readString(value: unknown, fallback = ""): string { return typeof value === "string" ? value : fallback; }
function readNumber(value: unknown, fallback = 0): number { return typeof value === "number" && Number.isFinite(value) ? value : fallback; }
function readArray(value: unknown): unknown[] { return Array.isArray(value) ? value : []; }
function now(): string { return new Date().toISOString(); }

/** The UI never displays arbitrary server detail, local paths, or secrets. */
function safeText(value: unknown, fallback = "Not recorded"): string {
  const text = typeof value === "string" ? value.replace(/\s+/g, " ").trim() : "";
  if (!text || /(?:^[A-Za-z]:[\\/]|^[/\\]{1,2}|(?:^|[\\/])\.\.(?:[\\/]|$)|(?:token|secret|password|api[_-]?key|authorization)\s*[:=]|\b(?:sk|tok|sec|key)_[A-Za-z0-9_-]{12,}\b)/i.test(text)) return fallback;
  return text.slice(0, 240);
}

function safeId(value: unknown): string | null {
  const text = typeof value === "string" ? value : "";
  return text && !/[\\/]/.test(text) && !/\.\./.test(text) ? text.slice(0, 192) : null;
}

function mapProvenance(raw: JsonRecord, workflowKey: string | null, workflowVersion: string | null, stage: string | null, patternId: string | null, identityId: string | null): RetrievalCaseSummary["provenance"] {
  const source = record(raw.provenance);
  return {
    workflowLabel: safeText(source.workflow_label ?? source.workflowLabel ?? raw.workflow_label ?? raw.workflowLabel ?? workflowKey, "Workflow not recorded"),
    workflowVersionLabel: safeText(source.workflow_version_label ?? source.workflowVersionLabel ?? raw.workflow_version_label ?? raw.workflowVersionLabel ?? workflowVersion, "Version not recorded"),
    modelLabel: safeText(source.model_label ?? source.modelLabel ?? raw.model_label ?? raw.modelLabel ?? (readArray(raw.model_checksums).length ? "Registered model" : "Model not recorded"), "Model not recorded"),
    stageLabel: safeText(source.stage_label ?? source.stageLabel ?? raw.stage_label ?? raw.stageLabel ?? stage, "Stage not recorded"),
    patternLabel: safeText(source.pattern_label ?? source.patternLabel ?? raw.pattern_label ?? raw.patternLabel ?? patternId, "Pattern not recorded"),
    identityLabel: safeText(source.identity_label ?? source.identityLabel ?? raw.identity_label ?? raw.identityLabel ?? identityId, "Character identity not recorded"),
  };
}

function mapCase(rawValue: unknown): RetrievalCaseSummary {
  const raw = record(rawValue);
  const workflowKey = safeText(raw.workflow_key ?? raw.workflowKey, "") || null;
  const workflowVersion = safeText(raw.workflow_version ?? raw.workflowVersion, "") || null;
  const stage = safeText(raw.stage, "") || null;
  const patternId = safeId(raw.pattern_id ?? raw.patternId);
  const identityId = safeId(raw.identity_id ?? raw.identityId);
  const dimensions: Record<string, number> = {};
  Object.entries(record(raw.dimensions)).forEach(([key, value]) => { if (typeof value === "number" && Number.isFinite(value)) dimensions[safeText(key, "dimension")] = value; });
  const parameters: RetrievalCaseSummary["parameters"] = {};
  Object.entries(record(raw.parameters)).forEach(([key, value]) => { if (typeof value === "string" || typeof value === "number" || typeof value === "boolean" || value === null) parameters[safeText(key, "parameter")] = typeof value === "string" ? safeText(value, "Not recorded") : value; });
  const modelChecksums = readArray(raw.model_checksums).filter((value): value is string => typeof value === "string" && !/[\\/]/.test(value)).slice(0, 32);
  return {
    caseId: safeId(raw.case_id ?? raw.caseId) ?? "case_unavailable",
    workspaceId: safeId(raw.workspace_id ?? raw.workspaceId) ?? "wsp_unavailable",
    projectId: safeId(raw.project_id ?? raw.projectId) ?? "prj_unavailable",
    evaluationId: safeId(raw.evaluation_id ?? raw.evaluationId),
    outputVersionId: safeId(raw.output_version_id ?? raw.outputVersionId),
    outputId: safeId(raw.output_id ?? raw.outputId),
    assetId: safeId(raw.asset_id ?? raw.assetId),
    runId: safeId(raw.run_id ?? raw.runId),
    manifestId: safeId(raw.manifest_id ?? raw.manifestId),
    decision: typeof raw.decision === "string" ? safeText(raw.decision, "Not recorded") : null,
    score: typeof raw.score === "number" && Number.isFinite(raw.score) ? raw.score : null,
    reason: typeof raw.reason === "string" ? safeText(raw.reason, "Not recorded") : null,
    dimensions,
    tags: readArray(raw.tags).filter((value): value is string => typeof value === "string").map((value) => safeText(value, "tag")).slice(0, 64),
    workflowKey,
    workflowVersion,
    modelChecksums,
    seed: typeof raw.seed === "number" && Number.isInteger(raw.seed) ? raw.seed : null,
    stage,
    patternId,
    identityId,
    parameters,
    status: typeof raw.status === "string" ? raw.status : "unknown",
    createdAt: readString(raw.created_at ?? raw.createdAt, now()),
    provenance: mapProvenance(raw, workflowKey, workflowVersion, stage, patternId, identityId),
  };
}

function mapSearch(rawValue: unknown): RetrievalSearchPage {
  const raw = record(rawValue);
  return {
    items: readArray(raw.items).map(mapCase),
    nextCursor: typeof raw.next_cursor === "string" ? raw.next_cursor : typeof raw.nextCursor === "string" ? raw.nextCursor : null,
    queryDigest: readString(raw.query_digest ?? raw.queryDigest),
    total: readNumber(raw.total, readArray(raw.items).length),
    asOf: readString(raw.as_of ?? raw.asOf, now()),
  };
}

function mapAnalytics(rawValue: unknown): RetrievalAnalyticsReport {
  const raw = record(rawValue);
  const rollups: RetrievalAnalyticsRollup[] = readArray(raw.rollups).map((entry) => {
    const item = record(entry);
    return {
      groupBy: readString(item.group_by ?? item.groupBy, "overall"),
      key: safeText(item.key, "all"),
      caseCount: readNumber(item.case_count ?? item.caseCount),
      successCount: readNumber(item.success_count ?? item.successCount),
      failureCount: readNumber(item.failure_count ?? item.failureCount),
      cancelledCount: readNumber(item.cancelled_count ?? item.cancelledCount),
      quarantinedCount: readNumber(item.quarantined_count ?? item.quarantinedCount),
      acceptedCount: readNumber(item.accepted_count ?? item.acceptedCount),
      acceptedDenominator: readNumber(item.accepted_denominator ?? item.acceptedDenominator),
      acceptanceRate: typeof (item.acceptance_rate ?? item.acceptanceRate) === "number" ? Number(item.acceptance_rate ?? item.acceptanceRate) : null,
      decisionCounts: Object.fromEntries(Object.entries(record(item.decision_counts ?? item.decisionCounts)).flatMap(([key, value]) => typeof value === "number" ? [[key, value]] : [])) as Record<string, number>,
    };
  });
  return {
    definitionVersion: readString(raw.definition_version ?? raw.definitionVersion, "analytics.v1"),
    acceptedDenominatorDefinition: safeText(raw.accepted_denominator_definition ?? raw.acceptedDenominatorDefinition, "Accepted reviewed cases"),
    queryDigest: readString(raw.query_digest ?? raw.queryDigest),
    asOf: readString(raw.as_of ?? raw.asOf, now()),
    sampleCount: readNumber(raw.sample_count ?? raw.sampleCount),
    rollups,
  };
}

function errorFor(status: number): RetrievalApiError {
  const code: RetrievalApiError["code"] = status === 401 ? "unauthorized" : status === 403 ? "forbidden" : status === 404 ? "not_found" : status === 409 ? "conflict" : status === 412 ? "stale_cursor" : status === 422 ? "invalid_request" : "request_error";
  const message = code === "stale_cursor" ? "The retrieval result changed; reload the search." : code === "unauthorized" ? "Authentication is required to use Retrieval." : code === "forbidden" ? "This Studio session cannot use Retrieval." : code === "not_found" ? "The retrieval projection is unavailable." : code === "conflict" ? "The retrieval projection changed; reload before continuing." : code === "invalid_request" ? "The retrieval query could not be accepted." : "The retrieval request could not be completed.";
  return new RetrievalApiError(status, code, message, status >= 500 || code === "stale_cursor");
}

function toWireFilters(filters: RetrievalFilters = {}): JsonRecord {
  return {
    text: filters.text,
    decision: filters.decision,
    score_min: filters.scoreMin,
    score_max: filters.scoreMax,
    reason: filters.reason,
    tags: filters.tags,
    tag_mode: filters.tagMode,
    dimensions: filters.dimensions,
    workflow_key: filters.workflowKey,
    workflow_version: filters.workflowVersion,
    model_checksums: filters.modelChecksums,
    seed: filters.seed,
    created_after: filters.dateFrom,
    created_before: filters.dateTo,
    stage: filters.stage,
    pattern_id: filters.patternId,
    identity_id: filters.identityId,
    parameters: filters.parameters,
    include_quarantined: filters.includeQuarantined,
    limit: filters.limit,
    cursor: filters.cursor,
    order: filters.order,
  };
}

export function createHttpRetrievalApiClient(options: RetrievalApiClientOptions = {}): RetrievalApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;

  async function request<T>(path: string, body?: JsonRecord): Promise<T> {
    const headers = new Headers({ Accept: "application/json" });
    if (body) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { method: "POST", headers, body: body ? JSON.stringify(body) : undefined });
    if (!response.ok) {
      throw errorFor(response.status);
    }
    return await response.json() as T;
  }

  return {
    async search(scope, filters = {}) {
      const raw = await request<unknown>("/api/v1/retrieval/search", { workspace_id: scope.workspaceId, project_id: scope.projectId, filters: toWireFilters(filters) });
      return mapSearch(raw);
    },
    async analytics(scope, filters = {}, groupBy = ["workflow", "model", "tag", "dimension", "parameter"]) {
      const raw = await request<unknown>("/api/v1/retrieval/analytics", { workspace_id: scope.workspaceId, project_id: scope.projectId, filters: toWireFilters(filters), group_by: groupBy });
      return mapAnalytics(raw);
    },
    async rebuild() {
      const raw = await request<unknown>("/api/v1/retrieval/rebuild", {});
      const value = record(raw);
      return {
        schemaVersion: readString(value.schema_version, "1.0"), projectionVersion: readString(value.projection_version, "retrieval-projection.v1"), projectionHash: readString(value.projection_hash), recordCount: readNumber(value.record_count), ignoredStaleOrDeleted: readNumber(value.ignored_stale_or_deleted), rebuilt: value.rebuilt === true,
      } satisfies RetrievalRebuildReceipt;
    },
  };
}

function stableHash(value: unknown): string {
  function canonical(candidate: unknown): unknown {
    if (Array.isArray(candidate)) return candidate.map(canonical);
    if (candidate && typeof candidate === "object") {
      return Object.fromEntries(Object.entries(candidate as JsonRecord).sort(([left], [right]) => left.localeCompare(right)).map(([key, child]) => [key, canonical(child)]));
    }
    return candidate;
  }
  const text = JSON.stringify(canonical(value)) ?? "";
  let a = 0x811c9dc5;
  let b = 0x9e3779b9;
  for (let index = 0; index < text.length; index += 1) {
    const code = text.charCodeAt(index);
    a = Math.imul(a ^ code, 0x01000193) >>> 0;
    b = Math.imul(b ^ (code + index), 0x85ebca6b) >>> 0;
  }
  return [a, b, a ^ b, (a + b) >>> 0, Math.imul(a, b) >>> 0, Math.imul(a ^ 0x27d4eb2d, b ^ 0x165667b1) >>> 0, a ^ (b >>> 13), b ^ (a >>> 11)].map((word) => word.toString(16).padStart(8, "0")).join("");
}

function fakeCase(partial: Partial<RetrievalCaseSummary> & Pick<RetrievalCaseSummary, "caseId" | "createdAt">): RetrievalCaseSummary {
  const workflowKey = partial.workflowKey ?? "portrait";
  const workflowVersion = partial.workflowVersion ?? "v1";
  const stage = partial.stage ?? "composition";
  const patternId = partial.patternId ?? "pattern_quiet_studio";
  const identityId = partial.identityId ?? "identity_primary";
  return {
    workspaceId: "wsp_demo",
    projectId: "prj_demo",
    evaluationId: `${partial.caseId}_evaluation`, outputVersionId: `${partial.caseId}_output`, outputId: `${partial.caseId}_output`, assetId: `${partial.caseId}_asset`, runId: `${partial.caseId}_run`, manifestId: `${partial.caseId}_manifest`, decision: "Good", score: .9, reason: "Consistent composition and identity", dimensions: { identity: .9, composition: .85 }, tags: ["portrait"], workflowKey, workflowVersion, modelChecksums: ["model-demo"], seed: 42, stage, patternId, identityId, parameters: { denoise: .5 }, status: "succeeded", provenance: { workflowLabel: "Portrait composition", workflowVersionLabel: `Portrait ${workflowVersion}`, modelLabel: "Registered generation model", stageLabel: stage === "composition" ? "Composition" : stage, patternLabel: "Quiet studio composition", identityLabel: "Primary character identity" }, ...partial,
  };
}

export interface FakeRetrievalApiOptions { cases?: RetrievalCaseSummary[]; asOf?: string; }

export function createFakeRetrievalApiClient(options: FakeRetrievalApiOptions = {}): RetrievalApiClient {
  let cases = (options.cases ?? [
    fakeCase({ caseId: "case_demo_001", createdAt: "2026-08-08T00:00:01.000Z", decision: "Good", tags: ["portrait", "winner"] }),
    fakeCase({ caseId: "case_demo_002", createdAt: "2026-08-08T00:00:02.000Z", decision: "Reject", score: .2, reason: "Needs composition revision", status: "failed", tags: ["portrait", "revision"] }),
    fakeCase({ caseId: "case_demo_003", createdAt: "2026-08-08T00:00:03.000Z", decision: "Maybe", score: .5, status: "cancelled", tags: ["video"] }),
    fakeCase({ caseId: "case_demo_004", createdAt: "2026-08-08T00:00:04.000Z", decision: "Reject", score: .1, status: "quarantined", tags: ["portrait"] }),
  ]).map((item) => mapCase({ ...item, dimensions: { ...item.dimensions }, tags: [...item.tags], model_checksums: [...item.modelChecksums], parameters: { ...item.parameters }, provenance: { ...item.provenance } }));
  const asOf = options.asOf ?? "2026-08-08T00:00:10.000Z";
  let projectionHash = stableHash(cases);
  let rebuilt = false;

  function digest(scope: RetrievalScope, filters: RetrievalFilters): string {
    const query = { ...filters };
    delete query.cursor;
    return stableHash({ scope, query });
  }
  function matches(item: RetrievalCaseSummary, filters: RetrievalFilters): boolean {
    if (!filters.includeQuarantined && item.status === "quarantined") return false;
    const words = (filters.text ?? "").toLocaleLowerCase().split(/\s+/).filter(Boolean);
    const haystack = [item.reason, ...item.tags, ...Object.keys(item.dimensions), item.workflowKey, item.workflowVersion, item.stage, ...Object.keys(item.parameters)].filter(Boolean).join(" ").toLocaleLowerCase();
    if (words.some((word) => !haystack.includes(word))) return false;
    const decisions = filters.decision ? (Array.isArray(filters.decision) ? filters.decision : [filters.decision]) : [];
    if (decisions.length && !decisions.includes(item.decision ?? "")) return false;
    if (filters.scoreMin !== undefined && (item.score === null || item.score === undefined || item.score < filters.scoreMin)) return false;
    if (filters.scoreMax !== undefined && (item.score === null || item.score === undefined || item.score > filters.scoreMax)) return false;
    if (filters.reason && !item.reason?.toLocaleLowerCase().includes(filters.reason.toLocaleLowerCase())) return false;
    if (filters.tags?.length) {
      const has = new Set(item.tags.map((tag) => tag.toLocaleLowerCase()));
      const wanted = filters.tags.map((tag) => tag.toLocaleLowerCase());
      if (filters.tagMode === "all" ? wanted.some((tag) => !has.has(tag)) : wanted.every((tag) => !has.has(tag))) return false;
    }
    if (filters.workflowKey && item.workflowKey !== filters.workflowKey) return false;
    if (filters.workflowVersion && item.workflowVersion !== filters.workflowVersion) return false;
    if (filters.modelChecksums?.length && filters.modelChecksums.some((model) => !item.modelChecksums.includes(model))) return false;
    if (filters.seed !== undefined && item.seed !== filters.seed) return false;
    if (filters.stage && item.stage !== filters.stage) return false;
    if (filters.patternId && item.patternId !== filters.patternId) return false;
    if (filters.identityId && item.identityId !== filters.identityId) return false;
    if (filters.dateFrom && item.createdAt <= filters.dateFrom) return false;
    if (filters.dateTo && item.createdAt >= filters.dateTo) return false;
    return true;
  }

  function cursor(createdAt: string, caseId: string, queryDigest: string): string { return btoa(JSON.stringify({ createdAt, caseId, queryDigest })); }
  function decodeCursor(value: string, queryDigest: string): { createdAt: string; caseId: string } {
    try {
      const decoded = JSON.parse(atob(value)) as { createdAt: string; caseId: string; queryDigest: string };
      if (decoded.queryDigest !== queryDigest || !decoded.createdAt || !decoded.caseId) throw new Error("stale");
      return decoded;
    } catch { throw new RetrievalApiError(412, "stale_cursor", "The retrieval result changed; reload the search.", true); }
  }
  function page(scope: RetrievalScope, filters: RetrievalFilters): RetrievalSearchPage {
    const queryDigest = digest(scope, filters);
    const sorted = cases.filter((item) => item.workspaceId === scope.workspaceId && item.projectId === scope.projectId && matches(item, filters)).sort((a, b) => filters.order === "asc" ? `${a.createdAt}${a.caseId}`.localeCompare(`${b.createdAt}${b.caseId}`) : `${b.createdAt}${b.caseId}`.localeCompare(`${a.createdAt}${a.caseId}`));
    const total = sorted.length;
    const cursorValue = filters.cursor ? decodeCursor(filters.cursor, queryDigest) : null;
    const after = cursorValue ? sorted.filter((item) => filters.order === "asc" ? `${item.createdAt}${item.caseId}` > `${cursorValue.createdAt}${cursorValue.caseId}` : `${item.createdAt}${item.caseId}` < `${cursorValue.createdAt}${cursorValue.caseId}`) : sorted;
    const limit = Math.max(1, Math.min(500, filters.limit ?? 50));
    const items = after.slice(0, limit);
    const tail = items.at(-1);
    return { items, nextCursor: after.length > limit && tail ? cursor(tail.createdAt, tail.caseId, queryDigest) : null, queryDigest, total, asOf };
  }
  function report(scope: RetrievalScope, filters: RetrievalFilters, groupBy: string[]): RetrievalAnalyticsReport {
    const queryDigest = digest(scope, filters);
    const rows = cases.filter((item) => item.workspaceId === scope.workspaceId && item.projectId === scope.projectId && matches(item, { ...filters, includeQuarantined: true }));
    const groups = new Map<string, RetrievalCaseSummary[]>();
    groups.set("overall:all", rows);
    groupBy.forEach((group) => rows.forEach((item) => {
      const keys = group === "workflow" ? [item.workflowKey ?? "unknown"] : group === "model" ? (item.modelChecksums.length ? item.modelChecksums : ["unknown"]) : group === "tag" ? (item.tags.length ? item.tags : ["untagged"]) : group === "dimension" ? Object.keys(item.dimensions) : group === "parameter" ? Object.keys(item.parameters) : [item.stage ?? "unknown"];
      keys.forEach((key) => groups.set(`${group}:${key}`, [...(groups.get(`${group}:${key}`) ?? []), item]));
    }));
    const rollups: RetrievalAnalyticsRollup[] = Array.from(groups.entries()).sort(([a], [b]) => a.localeCompare(b)).map(([groupKey, groupRows]) => {
      const [groupByValue, key] = groupKey.split(":", 2);
      const distinct = Array.from(new Map(groupRows.map((row) => [row.outputVersionId ?? row.caseId, row])).values());
      const failureCount = distinct.filter((row) => row.status === "failed").length;
      const cancelledCount = distinct.filter((row) => row.status === "cancelled").length;
      const quarantinedCount = distinct.filter((row) => row.status === "quarantined").length;
      const acceptedDenominator = distinct.filter((row) => !["failed", "cancelled", "quarantined"].includes(row.status)).length;
      const acceptedCount = distinct.filter((row) => acceptedDenominator > 0 && ["Good", "Favorite", "Winner"].includes(row.decision ?? "") && !["failed", "cancelled", "quarantined"].includes(row.status)).length;
      const decisionCounts: Record<string, number> = {};
      distinct.forEach((row) => { if (row.decision) decisionCounts[row.decision] = (decisionCounts[row.decision] ?? 0) + 1; });
      return { groupBy: groupByValue, key, caseCount: distinct.length, successCount: distinct.filter((row) => ["succeeded", "success", "completed"].includes(row.status)).length, failureCount, cancelledCount, quarantinedCount, acceptedCount, acceptedDenominator, acceptanceRate: acceptedDenominator ? acceptedCount / acceptedDenominator : null, decisionCounts };
    });
    return { definitionVersion: "analytics.v1", acceptedDenominatorDefinition: "Distinct reviewed cases excluding failed, cancelled, or quarantined", queryDigest, asOf, sampleCount: rows.length, rollups };
  }

  return {
    async search(scope, filters = {}) { return page(scope, filters); },
    async analytics(scope, filters = {}, groupBy = ["workflow", "model", "tag", "dimension", "parameter"]) { return report(scope, filters, groupBy); },
    async rebuild() { const next = stableHash(cases); const changed = next !== projectionHash; projectionHash = next; const receipt: RetrievalRebuildReceipt = { schemaVersion: "1.0", projectionVersion: "retrieval-projection.v1", projectionHash, recordCount: cases.length, ignoredStaleOrDeleted: 0, rebuilt: !rebuilt || changed }; rebuilt = true; return receipt; },
    async exportState() { return { schemaVersion: "1.0", projectionVersion: "retrieval-projection.v1", projectionHash, ignoredStaleOrDeleted: 0, cases: cases.map((item) => ({ ...item, dimensions: { ...item.dimensions }, tags: [...item.tags], modelChecksums: [...item.modelChecksums], parameters: { ...item.parameters }, provenance: { ...item.provenance } })) }; },
    async restoreState(state) { if (state.schemaVersion !== "1.0" || state.projectionVersion !== "retrieval-projection.v1" || stableHash(state.cases) !== state.projectionHash) throw new RetrievalApiError(422, "invalid_request", "The retrieval snapshot is invalid."); cases = state.cases.map((item) => ({ ...item })); projectionHash = state.projectionHash; rebuilt = true; },
  };
}
