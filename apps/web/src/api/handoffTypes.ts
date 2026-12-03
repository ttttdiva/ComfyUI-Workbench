/**
 * Typed browser boundary for the human handoff protocol.
 *
 * The transport contains opaque identifiers, but the UI is intentionally
 * given labels and checksums separately so it never needs to render an id,
 * path, graph, or secret.  HTTP adapters own snake_case conversion.
 */

export type HandoffSourceType = "asset" | "output_version" | "identity_version" | "pattern_version";
/** Canonical StructuredCommand return modes. Manual return upload is a
 * follow-up action on a confirmed receipt, not a command return mode. */
export type HandoffReturnMode = "json" | "redirect" | "sse";
export type HandoffStatus = "draft" | "accepted" | "rejected" | "executing" | "completed" | "expired";
export type HandoffReceiptAction = "confirm" | "reject" | "rollback";
export type HandoffReceiptStatus = "confirmed" | "rejected" | "rolled_back";
export type HandoffImportStatus = "imported" | "rolled_back";

export interface HandoffScope {
  workspaceId: string;
  projectId: string;
  principalId: string;
}

export interface HandoffSource {
  sourceType: HandoffSourceType;
  /** Opaque server id. Keep it in the adapter only; never render it. */
  sourceId: string;
  checksum: string;
  label: string;
  role?: string | null;
  kind?: "image" | "video" | "audio" | "document" | "output" | "other";
  mediaType?: string | null;
}

export interface HandoffConstraints {
  keep: string[];
  change: string[];
  weights: Record<string, number>;
}

export interface HandoffCommand {
  commandId: string;
  workspaceId: string;
  projectId: string;
  principalId: string;
  commandType: "handoff";
  sourceRefs: HandoffSource[];
  constraints: HandoffConstraints;
  idempotencyKey: string;
  returnMode: HandoffReturnMode;
  schemaVersion?: "1.0" | string;
  inputChecksum: string;
  status?: HandoffStatus;
  expiresAt?: string | null;
}

export interface HandoffRedactedBundle {
  commandType: "handoff";
  sourceLabels: string[];
  keep: string[];
  change: string[];
  returnMode: HandoffReturnMode;
  expiresAt?: string | null;
}

export interface HandoffPreview {
  previewId: string;
  command: HandoffCommand;
  commandDigest: string;
  sourceChecksums: string[];
  /** A safe projection of the command. It must not contain graph/path/secret data. */
  redactedBundle: HandoffRedactedBundle;
  /** Full immutable server preview bundle for confirmation; never rendered. */
  transportBundle: Record<string, unknown>;
  expiresAt: string | null;
  createdAt: string;
}

export interface HandoffReceipt {
  receiptId: string;
  commandId: string;
  workspaceId: string;
  projectId: string;
  principalId: string;
  action: HandoffReceiptAction;
  status: HandoffReceiptStatus;
  commandDigest: string;
  idempotencyKey: string;
  sourceChecksums: string[];
  reason: string | null;
  importedAssetId: string | null;
  parentReceiptId: string | null;
  createdAt: string;
}

export interface HandoffImportRecord {
  importId: string;
  receiptId: string;
  commandId: string;
  workspaceId: string;
  projectId: string;
  assetId: string;
  checksum: string;
  mimeType: string;
  byteSize: number;
  status: HandoffImportStatus;
  label?: string;
  createdAt: string;
  rolledBackAt: string | null;
}

export interface HandoffPreviewInput {
  scope: HandoffScope;
  command: HandoffCommand;
}

export interface HandoffReturnUpload {
  receiptId: string;
  file: Blob;
  mimeType?: string;
  metadata?: Record<string, string | number | boolean | null>;
  idempotencyKey?: string;
}

export interface HandoffApiClient {
  readonly simulation?: boolean;
  preview(input: HandoffPreviewInput): Promise<HandoffPreview>;
  confirm(preview: HandoffPreview, idempotencyKey?: string): Promise<HandoffReceipt>;
  reject(preview: HandoffPreview, reason?: string, idempotencyKey?: string): Promise<HandoffReceipt>;
  uploadReturn(input: HandoffReturnUpload): Promise<HandoffImportRecord>;
  rollback(receiptId: string): Promise<HandoffReceipt>;
  getReceipt?(receiptId: string): Promise<HandoffReceipt>;
  getImport?(importId: string): Promise<HandoffImportRecord>;
  exportState?(): HandoffClientState;
  restoreState?(state: HandoffClientState): void;
}

export interface HandoffClientState {
  schemaVersion: "handoff-client.v1";
  previews: HandoffPreview[];
  receipts: HandoffReceipt[];
  imports: HandoffImportRecord[];
}
