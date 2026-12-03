import { StudioApiError } from "./client";
import type { AuthTransport } from "./auth";
import type {
  HandoffApiClient,
  HandoffClientState,
  HandoffCommand,
  HandoffConstraints,
  HandoffImportRecord,
  HandoffPreview,
  HandoffPreviewInput,
  HandoffReceipt,
  HandoffReturnUpload,
  HandoffScope,
  HandoffSource,
} from "./handoffTypes";

type JsonRecord = Record<string, unknown>;

export interface HandoffApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
  workspaceId?: string;
  projectId?: string;
  principalId?: string;
}

function record(value: unknown): JsonRecord { return value && typeof value === "object" ? value as JsonRecord : {}; }
function array(value: unknown): unknown[] { return Array.isArray(value) ? value : []; }
function stringValue(value: unknown, fallback = ""): string { return typeof value === "string" ? value : fallback; }
function nullableString(value: unknown): string | null { return typeof value === "string" ? value : null; }
function numberValue(value: unknown, fallback = 0): number { return typeof value === "number" && Number.isFinite(value) ? value : fallback; }
function now(): string { return new Date().toISOString(); }
function clone<T>(value: T): T { return structuredClone(value); }

/** Stable non-cryptographic digest for the browser fake. The server remains the
 * authority for SHA-256 command/checksum values. */
export function handoffDigest(value: unknown): string {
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

function sourceType(value: unknown): HandoffSource["sourceType"] {
  if (value === "output_version" || value === "output") return "output_version";
  if (value === "identity_version") return "identity_version";
  if (value === "pattern_version") return "pattern_version";
  return "asset";
}

function mapSource(rawValue: unknown): HandoffSource {
  const raw = record(rawValue);
  return {
    sourceType: sourceType(raw.source_type ?? raw.sourceType),
    sourceId: safeId(raw.source_ref_version_id ?? raw.source_id ?? raw.sourceId),
    checksum: stringValue(raw.checksum, handoffDigest(raw)),
    label: safeText(raw.label ?? raw.name ?? raw.display_name, "Selected source"),
    role: nullableString(raw.role),
    kind: raw.kind === "video" || raw.kind === "audio" || raw.kind === "document" || raw.kind === "output" || raw.kind === "other" ? raw.kind : "image",
    mediaType: nullableString(raw.mime_type ?? raw.media_type ?? raw.mediaType),
  };
}

function mapConstraints(rawValue: unknown): HandoffConstraints {
  const raw = record(rawValue);
  const words = (value: unknown): string[] => array(value).filter((item): item is string => typeof item === "string").map((item) => safeText(item, "Constraint")).slice(0, 64);
  const weights: Record<string, number> = {};
  Object.entries(record(raw.weights)).forEach(([key, value]) => { if (typeof value === "number" && Number.isFinite(value)) weights[safeText(key, "weight")] = Math.min(1, Math.max(0, value)); });
  return { keep: words(raw.keep), change: words(raw.change), weights };
}

function mapCommand(rawValue: unknown): HandoffCommand {
  const raw = record(rawValue);
  const returnMode = raw.return_mode ?? raw.returnMode;
  return {
    commandId: safeId(raw.command_id ?? raw.commandId, "cmd_unavailable"),
    workspaceId: safeId(raw.workspace_id ?? raw.workspaceId, "workspace_unavailable"),
    projectId: safeId(raw.project_id ?? raw.projectId, "project_unavailable"),
    principalId: safeId(raw.principal_id ?? raw.principalId, "principal_unavailable"),
    commandType: "handoff",
    sourceRefs: array(raw.source_refs ?? raw.sourceRefs).map(mapSource),
    constraints: mapConstraints(raw.constraints),
    idempotencyKey: safeText(raw.idempotency_key ?? raw.idempotencyKey, "handoff-request"),
    returnMode: returnMode === "redirect" || returnMode === "sse" ? returnMode : "json",
    schemaVersion: stringValue(raw.schema_version ?? raw.schemaVersion, "1.0"),
    inputChecksum: stringValue(raw.input_checksum ?? raw.inputChecksum, handoffDigest(raw)),
    status: typeof raw.status === "string" ? raw.status as HandoffCommand["status"] : undefined,
    expiresAt: nullableString(raw.expires_at ?? raw.expiresAt),
  };
}

function mapPreview(rawValue: unknown): HandoffPreview {
  const raw = record(rawValue);
  const command = mapCommand(raw.command);
  const bundle = record(raw.bundle ?? raw.redacted_bundle ?? raw.redactedBundle);
  const bundleConstraints = record(bundle.constraints);
  const sourceLabels = array(bundle.source_labels ?? bundle.sourceLabels).filter((item): item is string => typeof item === "string").map((item) => safeText(item, "Selected source"));
  return {
    previewId: safeId(raw.preview_id ?? raw.previewId, "hpr_unavailable"),
    command,
    commandDigest: stringValue(raw.command_digest ?? raw.commandDigest, handoffDigest(command)),
    sourceChecksums: array(raw.source_checksums ?? raw.sourceChecksums).filter((item): item is string => typeof item === "string").slice(0, 64),
    redactedBundle: {
      commandType: "handoff",
      sourceLabels,
      keep: array(bundle.keep ?? bundleConstraints.keep ?? command.constraints.keep).filter((item): item is string => typeof item === "string").map((item) => safeText(item, "Constraint")),
      change: array(bundle.change ?? bundleConstraints.change ?? command.constraints.change).filter((item): item is string => typeof item === "string").map((item) => safeText(item, "Constraint")),
      returnMode: bundle.return_mode === "redirect" || bundle.returnMode === "redirect" ? "redirect" : bundle.return_mode === "sse" || bundle.returnMode === "sse" ? "sse" : command.returnMode,
      expiresAt: nullableString(bundle.expires_at ?? bundle.expiresAt),
    },
    transportBundle: clone(bundle),
    expiresAt: nullableString(raw.expires_at ?? raw.expiresAt),
    createdAt: stringValue(raw.created_at ?? raw.createdAt, now()),
  };
}

function mapReceipt(rawValue: unknown): HandoffReceipt {
  const raw = record(rawValue);
  const status = raw.status === "rejected" ? "rejected" : raw.status === "rolled_back" ? "rolled_back" : "confirmed";
  const action = raw.action === "reject" ? "reject" : raw.action === "rollback" ? "rollback" : "confirm";
  return {
    receiptId: safeId(raw.receipt_id ?? raw.receiptId, "hrec_unavailable"),
    commandId: safeId(raw.command_id ?? raw.commandId, "cmd_unavailable"),
    workspaceId: safeId(raw.workspace_id ?? raw.workspaceId, "workspace_unavailable"),
    projectId: safeId(raw.project_id ?? raw.projectId, "project_unavailable"),
    principalId: safeId(raw.principal_id ?? raw.principalId, "principal_unavailable"),
    action,
    status,
    commandDigest: stringValue(raw.command_digest ?? raw.commandDigest, handoffDigest(raw)),
    idempotencyKey: safeText(raw.idempotency_key ?? raw.idempotencyKey, "handoff-receipt"),
    sourceChecksums: array(raw.source_checksums ?? raw.sourceChecksums).filter((item): item is string => typeof item === "string").slice(0, 64),
    reason: nullableString(raw.reason),
    importedAssetId: nullableString(raw.imported_asset_id ?? raw.importedAssetId),
    parentReceiptId: nullableString(raw.parent_receipt_id ?? raw.parentReceiptId),
    createdAt: stringValue(raw.created_at ?? raw.createdAt, now()),
  };
}

function mapImport(rawValue: unknown): HandoffImportRecord {
  const raw = record(rawValue);
  return {
    importId: safeId(raw.import_id ?? raw.importId, "imp_unavailable"),
    receiptId: safeId(raw.receipt_id ?? raw.receiptId, "hrec_unavailable"),
    commandId: safeId(raw.command_id ?? raw.commandId, "cmd_unavailable"),
    workspaceId: safeId(raw.workspace_id ?? raw.workspaceId, "workspace_unavailable"),
    projectId: safeId(raw.project_id ?? raw.projectId, "project_unavailable"),
    assetId: safeId(raw.asset_id ?? raw.assetId, "asset_unavailable"),
    checksum: stringValue(raw.checksum, handoffDigest(raw)),
    mimeType: safeText(raw.mime_type ?? raw.mimeType, "application/octet-stream"),
    byteSize: Math.max(0, numberValue(raw.byte_size ?? raw.byteSize)),
    status: raw.status === "rolled_back" ? "rolled_back" : "imported",
    label: safeText(raw.label ?? raw.display_name, "Returned asset"),
    createdAt: stringValue(raw.created_at ?? raw.createdAt, now()),
    rolledBackAt: nullableString(raw.rolled_back_at ?? raw.rolledBackAt),
  };
}

function toWireSource(source: HandoffSource): JsonRecord {
  return { source_type: source.sourceType, source_ref_version_id: source.sourceId, checksum: source.checksum, role: source.role ?? null };
}
function toWireCommand(command: HandoffCommand): JsonRecord {
  return {
    command_id: command.commandId,
    workspace_id: command.workspaceId,
    project_id: command.projectId,
    principal_id: command.principalId,
    command_type: "handoff",
    source_refs: command.sourceRefs.map(toWireSource),
    constraints: { keep: command.constraints.keep, change: command.constraints.change, weights: command.constraints.weights },
    idempotency_key: command.idempotencyKey,
    return_mode: command.returnMode,
    schema_version: command.schemaVersion ?? "1.0",
    input_checksum: command.inputChecksum,
    status: command.status,
    expires_at: command.expiresAt ?? null,
  };
}

function toWirePreview(preview: HandoffPreview): JsonRecord {
  return {
    preview_id: preview.previewId,
    command: toWireCommand(preview.command),
    command_digest: preview.commandDigest,
    source_checksums: preview.sourceChecksums,
    bundle: preview.transportBundle,
    expires_at: preview.expiresAt ?? null,
    created_at: preview.createdAt,
  };
}

function errorFor(status: number): StudioApiError {
  const code = status === 401 ? "unauthorized" : status === 403 ? "forbidden" : status === 404 ? "not_found" : status === 409 ? "conflict" : status === 422 ? "invalid_request" : "request_error";
  const message = code === "unauthorized" ? "Authentication is required to use Handoff." : code === "forbidden" ? "This Studio session cannot use Handoff." : code === "not_found" ? "The handoff record is no longer available." : code === "conflict" ? "The handoff changed; reload before continuing." : code === "invalid_request" ? "The handoff request could not be accepted." : "The handoff request could not be completed.";
  return new StudioApiError(status, code, message, status >= 500);
}

/** HTTP adapter for the canonical semantic handoff routes. */
export function createHttpHandoffApiClient(options: HandoffApiClientOptions = {}): HandoffApiClient {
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
    if (!response.ok) throw errorFor(response.status);
    if (response.status === 204) return undefined as T;
    try { return await response.json() as T; } catch { return undefined as T; }
  }
  return {
    simulation: false,
    async preview(input) {
      const raw = await request<unknown>("/api/v1/handoffs/preview", { method: "POST", body: JSON.stringify(toWireCommand(input.command)), headers: { "Idempotency-Key": input.command.idempotencyKey } });
      const mapped = mapPreview(raw);
      mapped.command.sourceRefs = mapped.command.sourceRefs.map((source, index) => ({ ...source, label: input.command.sourceRefs[index]?.label ?? source.label }));
      if (!mapped.redactedBundle.sourceLabels.length) mapped.redactedBundle.sourceLabels = input.command.sourceRefs.map((source) => source.label);
      return mapped;
    },
    async confirm(preview, idempotencyKey = preview.command.idempotencyKey) {
      const raw = await request<unknown>(`/api/v1/handoffs/previews/${encodeURIComponent(preview.previewId)}/confirm`, { method: "POST", body: JSON.stringify({ preview: toWirePreview(preview), confirmed: true, idempotency_key: idempotencyKey }), headers: { "Idempotency-Key": idempotencyKey } });
      return mapReceipt(raw);
    },
    async reject(preview, reason = "rejected", idempotencyKey = preview.command.idempotencyKey) {
      const raw = await request<unknown>(`/api/v1/handoffs/previews/${encodeURIComponent(preview.previewId)}/reject`, { method: "POST", body: JSON.stringify({ preview: toWirePreview(preview), reason: safeText(reason, "rejected"), idempotency_key: idempotencyKey }), headers: { "Idempotency-Key": idempotencyKey } });
      return mapReceipt(raw);
    },
    async uploadReturn(input) {
      const mimeType = input.mimeType ?? input.file.type ?? "application/octet-stream";
      if (!/^(?:image|video)\/[A-Za-z0-9.+-]{1,64}$/.test(mimeType)) throw new StudioApiError(422, "invalid_request", "Only image or video returns can be imported.");
      const bytes = new Uint8Array(await input.file.arrayBuffer());
      let binary = "";
      bytes.forEach((byte) => { binary += String.fromCharCode(byte); });
      const contentBase64 = typeof btoa === "function" ? btoa(binary) : "";
      const idempotencyKey = input.idempotencyKey ?? `handoff-return-${input.receiptId}`;
      const raw = await request<unknown>(`/api/v1/handoffs/receipts/${encodeURIComponent(input.receiptId)}/return`, { method: "POST", body: JSON.stringify({ mime_type: mimeType, content_base64: contentBase64, metadata: input.metadata ?? {}, idempotency_key: idempotencyKey }), headers: { "Idempotency-Key": idempotencyKey } });
      return mapImport(raw);
    },
    async rollback(receiptId) { const idempotencyKey = `handoff-rollback-${receiptId}`; return mapReceipt(await request<unknown>(`/api/v1/handoffs/receipts/${encodeURIComponent(receiptId)}/rollback`, { method: "POST", body: JSON.stringify({ receipt_id: receiptId, idempotency_key: idempotencyKey }), headers: { "Idempotency-Key": idempotencyKey } })); },
    async getReceipt(receiptId) { return mapReceipt(await request<unknown>(`/api/v1/handoffs/receipts/${encodeURIComponent(receiptId)}`)); },
    async getImport(importId) { return mapImport(await request<unknown>(`/api/v1/handoffs/imports/${encodeURIComponent(importId)}`)); },
  };
}

export interface FakeHandoffApiClientOptions { scope?: HandoffScope; sources?: HandoffSource[]; }

/** Deterministic protocol fake. State can be exported and restored to model a browser restart. */
export function createFakeHandoffApiClient(options: FakeHandoffApiClientOptions = {}): HandoffApiClient {
  const sourceMap = new Map((options.sources ?? []).map((source) => [source.sourceId, clone(source)]));
  const previews = new Map<string, HandoffPreview>();
  const receipts = new Map<string, HandoffReceipt>();
  const imports = new Map<string, HandoffImportRecord>();
  const idempotency = new Map<string, { digest: string; resultId: string; kind: "preview" | "receipt" | "import" }>();
  let serial = 0;
  const next = (prefix: string) => `${prefix}_fake_${(++serial).toString(16).padStart(8, "0")}`;
  const digestCommand = (command: HandoffCommand) => handoffDigest({ ...command, commandId: undefined });
  const forbidden = (value: unknown): boolean => /(?:[A-Za-z]:[\\/]|^[/\\]{1,2}|\.\.[\\/]|(?:token|secret|password|api[_-]?key|authorization)\s*[:=]|"(?:graph|workflow|prompt_graph|storage_key|path|absolute_path|token|secret|password|api_key|authorization)"\s*:)/i.test(JSON.stringify(value) ?? "");
  const requireSafe = (value: unknown) => { if (forbidden(value)) throw new StudioApiError(422, "invalid_request", "Handoff content is not a safe semantic payload."); };
  const keyCheck = (key: string, digest: string, kind: "preview" | "receipt" | "import", resultId: string) => {
    const existing = idempotency.get(`${kind}:${key}`);
    if (existing) { if (existing.digest !== digest) throw new StudioApiError(409, "conflict", "Handoff idempotency key conflict"); return existing.resultId; }
    idempotency.set(`${kind}:${key}`, { digest, resultId, kind });
    return resultId;
  };
  const clonePreview = (value: HandoffPreview) => clone(value);
  const fakePreview = (input: HandoffPreviewInput): HandoffPreview => {
    requireSafe(input.command);
    if (!input.command.sourceRefs.length) throw new StudioApiError(422, "invalid_request", "Select at least one handoff source.");
    input.command.sourceRefs.forEach((source) => {
      if (!source.sourceId || !source.checksum) throw new StudioApiError(422, "invalid_request", "Selected source metadata is incomplete.");
      if (sourceMap.size > 0 && !sourceMap.has(source.sourceId)) throw new StudioApiError(404, "not_found", "The selected handoff source is unavailable.");
    });
    const digest = digestCommand(input.command);
    const key = keyCheck(input.command.idempotencyKey, digest, "preview", next("hpr"));
    const previous = previews.get(key);
    if (previous) return clonePreview(previous);
    const preview: HandoffPreview = {
      previewId: key,
      command: clone({ ...input.command, status: "accepted", schemaVersion: input.command.schemaVersion ?? "1.0" }),
      commandDigest: digest,
      sourceChecksums: input.command.sourceRefs.map((source) => source.checksum),
      redactedBundle: { commandType: "handoff", sourceLabels: input.command.sourceRefs.map((source) => safeText(source.label, "Selected source")), keep: input.command.constraints.keep.map((item) => safeText(item, "Keep")), change: input.command.constraints.change.map((item) => safeText(item, "Change")), returnMode: input.command.returnMode, expiresAt: input.command.expiresAt ?? null },
      transportBundle: { command_type: "handoff", source_labels: input.command.sourceRefs.map((source) => safeText(source.label, "Selected source")), keep: input.command.constraints.keep, change: input.command.constraints.change, return_mode: input.command.returnMode },
      expiresAt: input.command.expiresAt ?? null,
      createdAt: now(),
    };
    previews.set(preview.previewId, preview);
    return clonePreview(preview);
  };
  return {
    simulation: true,
    async preview(input) { return fakePreview(input); },
    async confirm(preview, idempotencyKey = preview.command.idempotencyKey) {
      requireSafe(preview);
      const existing = Array.from(receipts.values()).find((receipt) => receipt.idempotencyKey === idempotencyKey && receipt.action === "confirm");
      if (existing) { if (existing.commandDigest !== preview.commandDigest) throw new StudioApiError(409, "conflict", "Handoff idempotency key conflict"); return clone(existing); }
      if (!previews.has(preview.previewId)) throw new StudioApiError(404, "not_found", "Handoff preview not found");
      const receipt: HandoffReceipt = { receiptId: next("hrec"), commandId: preview.command.commandId, workspaceId: preview.command.workspaceId, projectId: preview.command.projectId, principalId: preview.command.principalId, action: "confirm", status: "confirmed", commandDigest: preview.commandDigest, idempotencyKey, sourceChecksums: [...preview.sourceChecksums], reason: null, importedAssetId: null, parentReceiptId: null, createdAt: now() };
      receipts.set(receipt.receiptId, receipt);
      return clone(receipt);
    },
    async reject(preview, reason = "rejected", idempotencyKey = `${preview.command.idempotencyKey}:reject`) {
      if (!previews.has(preview.previewId)) throw new StudioApiError(404, "not_found", "Handoff preview not found");
      const existing = Array.from(receipts.values()).find((receipt) => receipt.idempotencyKey === idempotencyKey && receipt.action === "reject");
      if (existing) return clone(existing);
      const receipt: HandoffReceipt = { receiptId: next("hrec"), commandId: preview.command.commandId, workspaceId: preview.command.workspaceId, projectId: preview.command.projectId, principalId: preview.command.principalId, action: "reject", status: "rejected", commandDigest: preview.commandDigest, idempotencyKey, sourceChecksums: [...preview.sourceChecksums], reason: safeText(reason, "rejected"), importedAssetId: null, parentReceiptId: null, createdAt: now() };
      receipts.set(receipt.receiptId, receipt);
      return clone(receipt);
    },
    async uploadReturn(input: HandoffReturnUpload) {
      const receipt = receipts.get(input.receiptId);
      if (!receipt || receipt.status !== "confirmed") throw new StudioApiError(409, "conflict", "Confirm the handoff before uploading a return.");
      const mimeType = input.mimeType ?? input.file.type ?? "application/octet-stream";
      if (!/^(?:image|video)\/[A-Za-z0-9.+-]{1,64}$/.test(mimeType)) throw new StudioApiError(422, "invalid_request", "Only image or video returns can be imported.");
      const bytes = await input.file.arrayBuffer();
      if (bytes.byteLength > 64 * 1024 * 1024) throw new StudioApiError(422, "invalid_request", "The return file exceeds the safe size limit.");
      const key = input.idempotencyKey ?? `${receipt.receiptId}:return`;
      const digest = handoffDigest({ receipt: receipt.commandDigest, size: bytes.byteLength, mimeType });
      const existing = Array.from(imports.values()).find((item) => item.receiptId === receipt.receiptId && item.status === "imported");
      if (existing) { if (existing.checksum !== digest) throw new StudioApiError(409, "conflict", "Handoff return idempotency key conflict"); return clone(existing); }
      const imported: HandoffImportRecord = { importId: next("imp"), receiptId: receipt.receiptId, commandId: receipt.commandId, workspaceId: receipt.workspaceId, projectId: receipt.projectId, assetId: next("ast"), checksum: digest, mimeType, byteSize: bytes.byteLength, status: "imported", label: "Manual return", createdAt: now(), rolledBackAt: null };
      imports.set(imported.importId, imported);
      receipts.set(receipt.receiptId, { ...receipt, importedAssetId: imported.assetId });
      idempotency.set(`import:${key}`, { digest, resultId: imported.importId, kind: "import" });
      return clone(imported);
    },
    async rollback(receiptId) {
      const receipt = receipts.get(receiptId);
      if (!receipt) throw new StudioApiError(404, "not_found", "Handoff receipt not found");
      if (receipt.status === "rolled_back") return clone(receipt);
      const priorRollback = Array.from(receipts.values()).find((item) => item.action === "rollback" && item.parentReceiptId === receiptId);
      if (priorRollback) return clone(priorRollback);
      imports.forEach((item, id) => { if (item.receiptId === receiptId) imports.set(id, { ...item, status: "rolled_back", rolledBackAt: now() }); });
      const rollback: HandoffReceipt = { ...receipt, receiptId: next("hrec"), action: "rollback", status: "rolled_back", parentReceiptId: receipt.receiptId, idempotencyKey: `${receipt.idempotencyKey}:rollback`, createdAt: now() };
      receipts.set(rollback.receiptId, rollback);
      return clone(rollback);
    },
    async getReceipt(receiptId) { const value = receipts.get(receiptId); if (!value) throw new StudioApiError(404, "not_found", "Handoff receipt not found"); return clone(value); },
    async getImport(importId) { const value = imports.get(importId); if (!value) throw new StudioApiError(404, "not_found", "Handoff import not found"); return clone(value); },
    exportState() { return { schemaVersion: "handoff-client.v1", previews: Array.from(previews.values()).map(clone), receipts: Array.from(receipts.values()).map(clone), imports: Array.from(imports.values()).map(clone) }; },
    restoreState(state: HandoffClientState) { if (state.schemaVersion !== "handoff-client.v1") throw new StudioApiError(422, "invalid_request", "The handoff snapshot is invalid."); previews.clear(); receipts.clear(); imports.clear(); idempotency.clear(); state.previews.forEach((item) => { previews.set(item.previewId, clone(item)); idempotency.set(`preview:${item.command.idempotencyKey}`, { digest: item.commandDigest, resultId: item.previewId, kind: "preview" }); }); state.receipts.forEach((item) => receipts.set(item.receiptId, clone(item))); state.imports.forEach((item) => imports.set(item.importId, clone(item))); serial = state.previews.length + state.receipts.length + state.imports.length; },
  };
}

export const createHttpHandoffClient = createHttpHandoffApiClient;
export const createFakeHandoffClient = createFakeHandoffApiClient;
export { mapPreview, mapReceipt, mapImport, mapCommand };
