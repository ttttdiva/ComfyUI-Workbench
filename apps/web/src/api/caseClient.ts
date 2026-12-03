import { StudioApiError } from "./client";
import type { AuthTransport } from "./auth";
import type {
  CaseApiClient,
  CaseBundle,
  CaseBundleEntry,
  CaseBundleLimits,
  CaseBundlePolicy,
  CaseClientState,
  CaseImportPreview,
  CaseImportPreviewEntry,
  CaseReceipt,
  CaseScope,
  CaseScopeRemap,
  CaseSourceRef,
  ImportedCaseRecord,
} from "./caseTypes";

type JsonRecord = Record<string, unknown>;
function record(value: unknown): JsonRecord { return value && typeof value === "object" ? value as JsonRecord : {}; }
function array(value: unknown): unknown[] { return Array.isArray(value) ? value : []; }
function stringValue(value: unknown, fallback = ""): string { return typeof value === "string" ? value : fallback; }
function nullableString(value: unknown): string | null { return typeof value === "string" ? value : null; }
function numberValue(value: unknown, fallback = 0): number { return typeof value === "number" && Number.isFinite(value) ? value : fallback; }
function now(): string { return new Date().toISOString(); }
function clone<T>(value: T): T { return structuredClone(value); }

export interface CaseApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
  workspaceId?: string;
  projectId?: string;
  principalId?: string;
}

export function caseDigest(value: unknown): string {
  const text = JSON.stringify(value) ?? "";
  let a = 0x811c9dc5;
  let b = 0x9e3779b9;
  for (let index = 0; index < text.length; index += 1) {
    const code = text.charCodeAt(index);
    a = Math.imul(a ^ code, 0x01000193) >>> 0;
    b = Math.imul(b ^ (code + index), 0x85ebca6b) >>> 0;
  }
  return [a, b, a ^ b, (a + b) >>> 0, Math.imul(a, b) >>> 0, Math.imul(a ^ 0x27d4eb2d, b ^ 0x165667b1) >>> 0, a ^ (b >>> 13), b ^ (a >>> 11)]
    .map((word) => (word >>> 0).toString(16).padStart(8, "0")).join("");
}

function safeText(value: unknown, fallback = "Not recorded"): string {
  const text = typeof value === "string" ? value.replace(/\s+/g, " ").trim() : "";
  if (!text || /(?:^[A-Za-z]:[\\/]|^[/\\]{1,2}|(?:^|[\\/])\.\.(?:[\\/]|$)|(?:token|secret|password|api[_-]?key|authorization)\s*[:=]|```|\b(?:graph|workflow)\s*[{[])/i.test(text)) return fallback;
  return text.slice(0, 240);
}
function safeId(value: unknown, fallback = "opaque_unavailable"): string {
  const text = typeof value === "string" ? value : "";
  return text && !/[\\/]/.test(text) && !/\.\./.test(text) ? text.slice(0, 192) : fallback;
}
function policy(value: unknown): CaseBundlePolicy { return value === "cas_bytes" ? "cas_bytes" : "metadata_only"; }
function limits(rawValue: unknown): CaseBundleLimits {
  const raw = record(rawValue);
  return { maxEntries: Math.max(1, numberValue(raw.max_entries ?? raw.maxEntries, 64)), maxTotalBytes: Math.max(0, numberValue(raw.max_total_bytes ?? raw.maxTotalBytes, 64 * 1024 * 1024)), maxMetadataBytes: Math.max(0, numberValue(raw.max_metadata_bytes ?? raw.maxMetadataBytes, 4 * 1024 * 1024)), maxDepth: Math.max(1, numberValue(raw.max_depth ?? raw.maxDepth, 8)) };
}
function sourceType(value: unknown): CaseSourceRef["sourceType"] { return value === "output_version" ? "output_version" : value === "identity_version" ? "identity_version" : value === "pattern_version" ? "pattern_version" : "asset"; }
function mapSource(rawValue: unknown): CaseSourceRef {
  const raw = record(rawValue);
  return { sourceType: sourceType(raw.source_type ?? raw.sourceType), sourceId: safeId(raw.source_ref_version_id ?? raw.source_id ?? raw.sourceId), checksum: stringValue(raw.checksum, caseDigest(raw)), label: safeText(raw.label ?? raw.name ?? raw.display_name, "Selected source"), role: nullableString(raw.role), mediaType: nullableString(raw.mime_type ?? raw.media_type ?? raw.mediaType), byteSize: raw.byte_size === undefined && raw.byteSize === undefined ? null : Math.max(0, numberValue(raw.byte_size ?? raw.byteSize)) };
}
function mapEntry(rawValue: unknown): CaseBundleEntry {
  const raw = record(rawValue);
  const source = mapSource(raw.source_ref ?? raw.sourceRef);
  const metadata = record(raw.metadata);
  const rawSize = raw.byte_size ?? raw.byteSize ?? source.byteSize;
  return { entryId: safeId(raw.entry_id ?? raw.entryId, "cbe_unavailable"), sourceRef: source, label: safeText(raw.label ?? raw.display_name ?? metadata.label ?? source.label, "Case entry"), byteSize: rawSize == null ? null : Math.max(0, numberValue(rawSize)), hasContent: typeof raw.content_base64 === "string" || raw.has_content === true || raw.hasContent === true, metadataSummary: typeof raw.metadata_summary === "string" ? safeText(raw.metadata_summary, "Metadata") : undefined, metadata, contentBase64: typeof raw.content_base64 === "string" ? raw.content_base64 : null };
}
function mapBundle(rawValue: unknown): CaseBundle {
  const raw = record(rawValue);
  const entries = array(raw.entries).map(mapEntry);
  return { schemaVersion: stringValue(raw.schema_version ?? raw.schemaVersion, "1.0"), compatibility: stringValue(raw.compatibility, "generation-studio/case-bundle/1"), bundleId: safeId(raw.bundle_id ?? raw.bundleId, "bun_unavailable"), workspaceId: safeId(raw.workspace_id ?? raw.workspaceId, "workspace_unavailable"), projectId: safeId(raw.project_id ?? raw.projectId, "project_unavailable"), principalId: safeId(raw.principal_id ?? raw.principalId, "principal_unavailable"), policy: policy(raw.policy), idempotencyKey: safeText(raw.idempotency_key ?? raw.idempotencyKey, "case-export"), entries, bundleDigest: stringValue(raw.canonical_digest ?? raw.bundle_digest ?? raw.bundleDigest, caseDigest(raw)), limits: limits(raw.limits), createdAt: stringValue(raw.created_at ?? raw.createdAt, now()), expiresAt: nullableString(raw.expires_at ?? raw.expiresAt) };
}
function mapRemap(rawValue: unknown): CaseScopeRemap {
  const raw = record(rawValue);
  const idMap: Record<string, string> = {};
  Object.entries(record(raw.id_map ?? raw.idMap)).forEach(([key, value]) => { if (typeof value === "string" && !/[\\/]/.test(value) && !/\.\./.test(value)) idMap[safeId(key)] = safeId(value); });
  return { sourceWorkspaceId: safeId(raw.source_workspace_id ?? raw.sourceWorkspaceId, "source_workspace"), sourceProjectId: safeId(raw.source_project_id ?? raw.sourceProjectId, "source_project"), sourcePrincipalId: safeId(raw.source_principal_id ?? raw.sourcePrincipalId, "source_principal"), targetWorkspaceId: safeId(raw.target_workspace_id ?? raw.targetWorkspaceId, "target_workspace"), targetProjectId: safeId(raw.target_project_id ?? raw.targetProjectId, "target_project"), targetPrincipalId: safeId(raw.target_principal_id ?? raw.targetPrincipalId, "target_principal"), idMap };
}
function mapPreviewEntry(rawValue: unknown): CaseImportPreviewEntry {
  const raw = record(rawValue);
  const source = mapSource(raw.source_ref ?? raw.sourceRef);
  const metadata = record(raw.metadata);
  const rawSize = raw.byte_size ?? raw.byteSize ?? source.byteSize;
  return { sourceEntryId: safeId(raw.source_entry_id ?? raw.sourceEntryId, "cbe_unavailable"), sourceRef: source, label: safeText(raw.label ?? metadata.label ?? source.label, "Case entry"), byteSize: rawSize == null ? null : Math.max(0, numberValue(rawSize)), targetWorkspaceId: safeId(raw.target_workspace_id ?? raw.targetWorkspaceId, "target_workspace"), targetProjectId: safeId(raw.target_project_id ?? raw.targetProjectId, "target_project"), hasContent: typeof raw.content_base64 === "string" || raw.has_content === true || raw.hasContent === true, metadata, contentBase64: typeof raw.content_base64 === "string" ? raw.content_base64 : null };
}
function mapPreview(rawValue: unknown): CaseImportPreview {
  const raw = record(rawValue);
  return { previewId: safeId(raw.preview_id ?? raw.previewId, "cip_unavailable"), bundleId: safeId(raw.bundle_id ?? raw.bundleId, "bun_unavailable"), bundleDigest: stringValue(raw.bundle_digest ?? raw.bundleDigest, caseDigest(raw)), operationDigest: stringValue(raw.operation_digest ?? raw.operationDigest, caseDigest(raw)), targetWorkspaceId: safeId(raw.target_workspace_id ?? raw.targetWorkspaceId, "target_workspace"), targetProjectId: safeId(raw.target_project_id ?? raw.targetProjectId, "target_project"), targetPrincipalId: safeId(raw.target_principal_id ?? raw.targetPrincipalId, "target_principal"), remap: mapRemap(raw.remap), entries: array(raw.entries).map(mapPreviewEntry), limits: limits(raw.limits), createdAt: stringValue(raw.created_at ?? raw.createdAt, now()), expiresAt: nullableString(raw.expires_at ?? raw.expiresAt) };
}
function mapReceipt(rawValue: unknown): CaseReceipt {
  const raw = record(rawValue);
  return { receiptId: safeId(raw.receipt_id ?? raw.receiptId, "crec_unavailable"), action: raw.action === "rollback" ? "rollback" : "confirm", status: raw.status === "rolled_back" ? "rolled_back" : "confirmed", bundleId: safeId(raw.bundle_id ?? raw.bundleId, "bun_unavailable"), bundleDigest: stringValue(raw.bundle_digest ?? raw.bundleDigest, caseDigest(raw)), operationDigest: stringValue(raw.operation_digest ?? raw.operationDigest, caseDigest(raw)), idempotencyKey: safeText(raw.idempotency_key ?? raw.idempotencyKey, "case-import"), workspaceId: safeId(raw.workspace_id ?? raw.workspaceId, "workspace_unavailable"), projectId: safeId(raw.project_id ?? raw.projectId, "project_unavailable"), principalId: safeId(raw.principal_id ?? raw.principalId, "principal_unavailable"), importedCount: Math.max(0, numberValue(raw.imported_count ?? raw.importedCount, array(raw.imported_record_ids ?? raw.importedRecordIds).length)), importedRecordIds: array(raw.imported_record_ids ?? raw.importedRecordIds).filter((item): item is string => typeof item === "string").map((item) => safeId(item)), parentReceiptId: nullableString(raw.parent_receipt_id ?? raw.parentReceiptId), createdAt: stringValue(raw.created_at ?? raw.createdAt, now()) };
}
function mapImport(rawValue: unknown): ImportedCaseRecord {
  const raw = record(rawValue);
  const rawSize = raw.byte_size ?? raw.byteSize;
  return { importId: safeId(raw.import_id ?? raw.importId, "cimp_unavailable"), receiptId: safeId(raw.receipt_id ?? raw.receiptId, "crec_unavailable"), bundleId: safeId(raw.bundle_id ?? raw.bundleId, "bun_unavailable"), sourceEntryId: safeId(raw.source_entry_id ?? raw.sourceEntryId, "cbe_unavailable"), assetId: safeId(raw.asset_id ?? raw.assetId, "asset_unavailable"), checksum: stringValue(raw.checksum, caseDigest(raw)), workspaceId: safeId(raw.workspace_id ?? raw.workspaceId, "workspace_unavailable"), projectId: safeId(raw.project_id ?? raw.projectId, "project_unavailable"), principalId: safeId(raw.principal_id ?? raw.principalId, "principal_unavailable"), label: safeText(raw.label ?? raw.display_name, "Imported case asset"), byteSize: rawSize == null ? null : Math.max(0, numberValue(rawSize)), status: raw.status === "rolled_back" ? "rolled_back" : "imported", createdAt: stringValue(raw.created_at ?? raw.createdAt, now()), rolledBackAt: nullableString(raw.rolled_back_at ?? raw.rolledBackAt) };
}
function toWireSource(source: CaseSourceRef): JsonRecord { return { source_type: source.sourceType, source_ref_version_id: source.sourceId, checksum: source.checksum, role: source.role ?? null }; }
function toWireBundle(bundle: CaseBundle): JsonRecord { return { schema_version: bundle.schemaVersion, compatibility: bundle.compatibility, bundle_id: bundle.bundleId, workspace_id: bundle.workspaceId, project_id: bundle.projectId, principal_id: bundle.principalId, policy: bundle.policy, idempotency_key: bundle.idempotencyKey, entries: bundle.entries.map((entry) => ({ entry_id: entry.entryId, source_ref: toWireSource(entry.sourceRef), metadata: entry.metadata ?? { label: entry.label }, byte_size: entry.byteSize, content_base64: entry.contentBase64 ?? null })), created_at: bundle.createdAt, canonical_digest: bundle.bundleDigest, expires_at: bundle.expiresAt ?? null }; }
function toWireRemap(remap?: CaseScopeRemap): JsonRecord | undefined {
  if (!remap) return undefined;
  return { source_workspace_id: remap.sourceWorkspaceId, source_project_id: remap.sourceProjectId, source_principal_id: remap.sourcePrincipalId, target_workspace_id: remap.targetWorkspaceId, target_project_id: remap.targetProjectId, target_principal_id: remap.targetPrincipalId, id_map: remap.idMap ?? {} };
}
function toWireImportPreview(preview: CaseImportPreview): JsonRecord {
  return {
    preview_id: preview.previewId,
    bundle_id: preview.bundleId,
    bundle_digest: preview.bundleDigest,
    operation_digest: preview.operationDigest,
    target_workspace_id: preview.targetWorkspaceId,
    target_project_id: preview.targetProjectId,
    target_principal_id: preview.targetPrincipalId,
    remap: toWireRemap(preview.remap),
    entries: preview.entries.map((entry) => ({
      source_entry_id: entry.sourceEntryId,
      source_ref: toWireSource(entry.sourceRef),
      metadata: entry.metadata ?? { label: entry.label },
      byte_size: entry.byteSize,
      target_workspace_id: entry.targetWorkspaceId,
      target_project_id: entry.targetProjectId,
      content_base64: entry.contentBase64 ?? null,
    })),
    created_at: preview.createdAt,
    expires_at: preview.expiresAt ?? null,
  };
}
function errorFor(status: number): StudioApiError {
  const code = status === 401 ? "unauthorized" : status === 403 ? "forbidden" : status === 404 ? "not_found" : status === 409 ? "conflict" : status === 422 ? "invalid_request" : "request_error";
  const message = code === "unauthorized" ? "Authentication is required to use Case Bundles." : code === "forbidden" ? "This Studio session cannot use Case Bundles." : code === "not_found" ? "The case bundle record is no longer available." : code === "conflict" ? "The case bundle changed; reload before continuing." : code === "invalid_request" ? "The case bundle request could not be accepted." : "The case bundle request could not be completed.";
  return new StudioApiError(status, code, message, status >= 500);
}

export function createHttpCaseApiClient(options: CaseApiClientOptions = {}): CaseApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const headers = new Headers(init.headers);
    ["x-role", "x-scope", "scope", "x-scope-context", "x-tenant-id", "x-principal-id", "x-session-id", "x-workspace-id", "x-project-id"].forEach((name) => headers.delete(name));
    headers.set("Accept", "application/json");
    if (init.body) headers.set("Content-Type", "application/json");
    const token = options.getToken?.(); if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { ...init, headers });
    if (!response.ok) throw errorFor(response.status);
    if (response.status === 204) return undefined as T;
    try { return await response.json() as T; } catch { return undefined as T; }
  }
  const defaults = { workspaceId: options.workspaceId ?? "wsp_browser", projectId: options.projectId ?? "prj_browser", principalId: options.principalId };
  return {
    simulation: false,
    async exportBundle(input) {
      const raw = await request<unknown>("/api/v1/cases/export", { method: "POST", body: JSON.stringify({ workspace_id: input.scope.workspaceId || defaults.workspaceId, project_id: input.scope.projectId || defaults.projectId, principal_id: input.scope.principalId ?? defaults.principalId, source_refs: input.sources.map(toWireSource), policy: input.policy, idempotency_key: input.idempotencyKey, expires_at: input.expiresAt ?? null }), headers: { "Idempotency-Key": input.idempotencyKey } });
      return mapBundle(raw);
    },
    async previewImport(input) {
      const raw = await request<unknown>("/api/v1/cases/import/preview", { method: "POST", body: JSON.stringify({ workspace_id: input.scope.workspaceId || defaults.workspaceId, project_id: input.scope.projectId || defaults.projectId, principal_id: input.scope.principalId ?? defaults.principalId, bundle: toWireBundle(input.bundle), remap: toWireRemap(input.remap) }) });
      return mapPreview(raw);
    },
    async confirmImport(preview, idempotencyKey = `case-confirm-${preview.operationDigest.slice(0, 16)}`) {
      const raw = await request<unknown>(`/api/v1/cases/import/previews/${encodeURIComponent(preview.previewId)}/confirm`, { method: "POST", body: JSON.stringify({ preview: toWireImportPreview(preview), confirmed: true, idempotency_key: idempotencyKey }), headers: { "Idempotency-Key": idempotencyKey } });
      return mapReceipt(raw);
    },
    async rollback(receiptId) { const idempotencyKey = `case-rollback-${receiptId}`; return mapReceipt(await request<unknown>(`/api/v1/cases/receipts/${encodeURIComponent(receiptId)}/rollback`, { method: "POST", body: JSON.stringify({ receipt_id: receiptId, idempotency_key: idempotencyKey }), headers: { "Idempotency-Key": idempotencyKey } })); },
    async getReceipt(receiptId) { return mapReceipt(await request<unknown>(`/api/v1/cases/receipts/${encodeURIComponent(receiptId)}`)); },
    async getImport(importId) { return mapImport(await request<unknown>(`/api/v1/cases/imports/${encodeURIComponent(importId)}`)); },
  };
}

export interface FakeCaseApiClientOptions { scope?: CaseScope; sources?: CaseSourceRef[]; limits?: Partial<CaseBundleLimits>; }

export function createFakeCaseApiClient(options: FakeCaseApiClientOptions = {}): CaseApiClient {
  const sourceMap = new Map((options.sources ?? []).map((source) => [source.sourceId, clone(source)]));
  const defaultLimits: CaseBundleLimits = { maxEntries: options.limits?.maxEntries ?? 64, maxTotalBytes: options.limits?.maxTotalBytes ?? 64 * 1024 * 1024, maxMetadataBytes: options.limits?.maxMetadataBytes ?? 4 * 1024 * 1024, maxDepth: options.limits?.maxDepth ?? 8 };
  const bundles = new Map<string, CaseBundle>(); const previews = new Map<string, CaseImportPreview>(); const receipts = new Map<string, CaseReceipt>(); const imports = new Map<string, ImportedCaseRecord>();
  const idem = new Map<string, { digest: string; id: string }>(); let serial = 0; const next = (prefix: string) => `${prefix}_fake_${(++serial).toString(16).padStart(8, "0")}`;
  const safePayload = (value: unknown) => { if (/(?:[A-Za-z]:[\\/]|^[/\\]{1,2}|\.\.[\\/]|(?:token|secret|password|api[_-]?key|authorization)\s*[:=]|```|"(?:graph|workflow|prompt_graph|storage_key|path|absolute_path|token|secret|password|api_key|authorization)"\s*:)/i.test(JSON.stringify(value) ?? "")) throw new StudioApiError(422, "invalid_request", "Case bundle content is not a safe semantic payload."); };
  const checkSources = (sources: CaseSourceRef[]) => { if (!sources.length) throw new StudioApiError(422, "invalid_request", "Select at least one case source."); if (sources.length > defaultLimits.maxEntries) throw new StudioApiError(422, "invalid_request", "The case bundle exceeds the entry limit."); const seen = new Set<string>(); let total = 0; sources.forEach((source) => { if (seen.has(source.sourceId)) throw new StudioApiError(422, "invalid_request", "A case source was selected more than once."); seen.add(source.sourceId); if (sourceMap.size && !sourceMap.has(source.sourceId)) throw new StudioApiError(404, "not_found", "A selected case source is unavailable."); total += Math.max(0, source.byteSize ?? 0); }); if (total > defaultLimits.maxTotalBytes) throw new StudioApiError(422, "invalid_request", "The case bundle exceeds the byte limit."); };
  return {
    simulation: true,
    async exportBundle(input) {
      safePayload(input); checkSources(input.sources);
      const digest = caseDigest({ scope: input.scope, sources: input.sources, policy: input.policy, expiresAt: input.expiresAt }); const key = `${input.scope.workspaceId}:${input.idempotencyKey}`; const previous = idem.get(`export:${key}`); if (previous) { if (previous.digest !== digest) throw new StudioApiError(409, "conflict", "Case export idempotency key conflict"); return clone(bundles.get(previous.id)!); }
      const entries: CaseBundleEntry[] = input.sources.map((source) => {
        const rawContent = `fake-case:${source.checksum}`;
        const contentBase64 = input.policy === "cas_bytes" ? btoa(rawContent) : null;
        return { entryId: next("cbe"), sourceRef: clone(source), label: source.label, byteSize: input.policy === "cas_bytes" ? rawContent.length : source.byteSize ?? null, hasContent: contentBase64 !== null, metadata: { label: source.label, mime_type: source.mediaType ?? null }, contentBase64 };
      });
      const bundle: CaseBundle = { schemaVersion: "1.0", compatibility: "generation-studio/case-bundle/1", bundleId: next("bun"), workspaceId: input.scope.workspaceId, projectId: input.scope.projectId, principalId: input.scope.principalId, policy: input.policy, idempotencyKey: input.idempotencyKey, entries, bundleDigest: digest, limits: defaultLimits, createdAt: now(), expiresAt: input.expiresAt ?? null };
      bundles.set(bundle.bundleId, bundle); idem.set(`export:${key}`, { digest, id: bundle.bundleId }); return clone(bundle);
    },
    async previewImport(input) {
      safePayload(input.bundle); if (!input.bundle.entries.length || input.bundle.entries.length > defaultLimits.maxEntries) throw new StudioApiError(422, "invalid_request", "The case bundle exceeds the entry limit.");
      const remap = input.remap ?? { sourceWorkspaceId: input.bundle.workspaceId, sourceProjectId: input.bundle.projectId, sourcePrincipalId: input.bundle.principalId, targetWorkspaceId: input.scope.workspaceId, targetProjectId: input.scope.projectId, targetPrincipalId: input.scope.principalId, idMap: {} };
      const operationDigest = caseDigest({ bundle: input.bundle.bundleDigest, remap: { ...remap, idMap: {} } }); const preview: CaseImportPreview = { previewId: next("cip"), bundleId: input.bundle.bundleId, bundleDigest: input.bundle.bundleDigest, operationDigest, targetWorkspaceId: input.scope.workspaceId, targetProjectId: input.scope.projectId, targetPrincipalId: input.scope.principalId, remap: clone(remap), entries: input.bundle.entries.map((entry) => ({ sourceEntryId: entry.entryId, sourceRef: clone(entry.sourceRef), label: entry.label, byteSize: entry.byteSize, targetWorkspaceId: input.scope.workspaceId, targetProjectId: input.scope.projectId, hasContent: entry.hasContent, metadata: clone(entry.metadata ?? {}), contentBase64: entry.contentBase64 ?? null })), limits: defaultLimits, createdAt: now(), expiresAt: input.bundle.expiresAt ?? null };
      previews.set(preview.previewId, preview); return clone(preview);
    },
    async confirmImport(preview, idempotencyKey = `case-confirm-${preview.operationDigest.slice(0, 16)}`) {
      const existing = Array.from(receipts.values()).find((receipt) => receipt.idempotencyKey === idempotencyKey && receipt.action === "confirm"); if (existing) { if (existing.operationDigest !== preview.operationDigest) throw new StudioApiError(409, "conflict", "Case import idempotency key conflict"); return clone(existing); }
      if (!previews.has(preview.previewId)) throw new StudioApiError(404, "not_found", "Case import preview not found");
      const recordIds: string[] = []; preview.entries.forEach((entry) => { const item: ImportedCaseRecord = { importId: next("cimp"), receiptId: "pending", bundleId: preview.bundleId, sourceEntryId: entry.sourceEntryId, assetId: next("ast"), checksum: entry.sourceRef.checksum, workspaceId: preview.targetWorkspaceId, projectId: preview.targetProjectId, principalId: preview.targetPrincipalId, label: entry.label, byteSize: entry.byteSize, status: "imported", createdAt: now(), rolledBackAt: null }; imports.set(item.importId, item); recordIds.push(item.importId); });
      const receipt: CaseReceipt = { receiptId: next("crec"), action: "confirm", status: "confirmed", bundleId: preview.bundleId, bundleDigest: preview.bundleDigest, operationDigest: preview.operationDigest, idempotencyKey, workspaceId: preview.targetWorkspaceId, projectId: preview.targetProjectId, principalId: preview.targetPrincipalId, importedCount: recordIds.length, importedRecordIds: recordIds, parentReceiptId: null, createdAt: now() }; receipts.set(receipt.receiptId, receipt); recordIds.forEach((id) => { const item = imports.get(id); if (item) imports.set(id, { ...item, receiptId: receipt.receiptId }); }); return clone(receipt);
    },
    async rollback(receiptId) { const receipt = receipts.get(receiptId); if (!receipt) throw new StudioApiError(404, "not_found", "Case receipt not found"); if (receipt.status === "rolled_back") return clone(receipt); const prior = Array.from(receipts.values()).find((item) => item.action === "rollback" && item.parentReceiptId === receiptId); if (prior) return clone(prior); (receipt.importedRecordIds ?? []).forEach((id) => { const item = imports.get(id); if (item) imports.set(id, { ...item, status: "rolled_back", rolledBackAt: now() }); }); const rollback: CaseReceipt = { ...receipt, receiptId: next("crec"), action: "rollback", status: "rolled_back", parentReceiptId: receipt.receiptId, idempotencyKey: `${receipt.idempotencyKey}:rollback`, createdAt: now() }; receipts.set(rollback.receiptId, rollback); return clone(rollback); },
    async getReceipt(receiptId) { const value = receipts.get(receiptId); if (!value) throw new StudioApiError(404, "not_found", "Case receipt not found"); return clone(value); },
    async getImport(importId) { const value = imports.get(importId); if (!value) throw new StudioApiError(404, "not_found", "Case import not found"); return clone(value); },
    exportState() { return { schemaVersion: "case-client.v1", bundles: Array.from(bundles.values()).map(clone), previews: Array.from(previews.values()).map(clone), receipts: Array.from(receipts.values()).map(clone), imports: Array.from(imports.values()).map(clone) }; },
    restoreState(state: CaseClientState) { if (state.schemaVersion !== "case-client.v1") throw new StudioApiError(422, "invalid_request", "The case bundle snapshot is invalid."); bundles.clear(); previews.clear(); receipts.clear(); imports.clear(); idem.clear(); state.bundles.forEach((item) => { bundles.set(item.bundleId, clone(item)); idem.set(`export:${item.workspaceId}:${item.idempotencyKey}`, { digest: item.bundleDigest, id: item.bundleId }); }); state.previews.forEach((item) => previews.set(item.previewId, clone(item))); state.receipts.forEach((item) => receipts.set(item.receiptId, clone(item))); state.imports.forEach((item) => imports.set(item.importId, clone(item))); serial = state.bundles.length + state.previews.length + state.receipts.length + state.imports.length; },
  };
}

export const createHttpCaseBundleApiClient = createHttpCaseApiClient;
export const createFakeCaseBundleApiClient = createFakeCaseApiClient;
export { mapBundle, mapPreview, mapReceipt, mapImport, toWireBundle };
