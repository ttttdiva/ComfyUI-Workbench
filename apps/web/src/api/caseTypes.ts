/** Typed browser boundary for portable Case Bundles. */

export type CaseBundlePolicy = "metadata_only" | "cas_bytes";
export type CaseReceiptAction = "confirm" | "rollback";
export type CaseReceiptStatus = "confirmed" | "rolled_back";
export type CaseImportStatus = "imported" | "rolled_back";

export interface CaseScope {
  workspaceId: string;
  projectId: string;
  principalId: string;
}

export interface CaseSourceRef {
  sourceType: "asset" | "output_version" | "identity_version" | "pattern_version";
  sourceId: string;
  checksum: string;
  label: string;
  role?: string | null;
  mediaType?: string | null;
  byteSize?: number | null;
}

export interface CaseBundleLimits {
  maxEntries: number;
  maxTotalBytes: number;
  maxMetadataBytes: number;
  maxDepth: number;
}

export interface CaseBundleEntry {
  entryId: string;
  sourceRef: CaseSourceRef;
  label: string;
  byteSize: number | null;
  hasContent: boolean;
  metadataSummary?: string;
  /** Transport-owned metadata. Components render only metadataSummary. */
  metadata: Record<string, unknown>;
  /** Present only for a CAS-bytes bundle and never rendered by the UI. */
  contentBase64: string | null;
}

export interface CaseBundle {
  schemaVersion: string;
  compatibility: string;
  bundleId: string;
  workspaceId: string;
  projectId: string;
  principalId: string;
  policy: CaseBundlePolicy;
  idempotencyKey: string;
  entries: CaseBundleEntry[];
  bundleDigest: string;
  limits: CaseBundleLimits;
  createdAt: string;
  expiresAt: string | null;
}

export interface CaseScopeRemap {
  sourceWorkspaceId: string;
  sourceProjectId: string;
  sourcePrincipalId: string;
  targetWorkspaceId: string;
  targetProjectId: string;
  targetPrincipalId: string;
  /** Opaque source→target mapping retained by the adapter, not rendered. */
  idMap?: Record<string, string>;
}

export interface CaseImportPreviewEntry {
  sourceEntryId: string;
  sourceRef: CaseSourceRef;
  label: string;
  byteSize: number | null;
  targetWorkspaceId: string;
  targetProjectId: string;
  hasContent: boolean;
  metadata: Record<string, unknown>;
  contentBase64: string | null;
}

export interface CaseImportPreview {
  previewId: string;
  bundleId: string;
  bundleDigest: string;
  operationDigest: string;
  targetWorkspaceId: string;
  targetProjectId: string;
  targetPrincipalId: string;
  remap: CaseScopeRemap;
  entries: CaseImportPreviewEntry[];
  limits: CaseBundleLimits;
  createdAt: string;
  expiresAt: string | null;
}

export interface CaseReceipt {
  receiptId: string;
  action: CaseReceiptAction;
  status: CaseReceiptStatus;
  bundleId: string;
  bundleDigest: string;
  operationDigest: string;
  idempotencyKey: string;
  workspaceId: string;
  projectId: string;
  principalId: string;
  importedCount: number;
  importedRecordIds: string[];
  parentReceiptId: string | null;
  createdAt: string;
}

export interface ImportedCaseRecord {
  importId: string;
  receiptId: string;
  bundleId: string;
  sourceEntryId: string;
  assetId: string;
  checksum: string;
  workspaceId: string;
  projectId: string;
  principalId: string;
  label: string;
  byteSize: number | null;
  status: CaseImportStatus;
  createdAt: string;
  rolledBackAt: string | null;
}

export interface CaseExportInput {
  scope: CaseScope;
  sources: CaseSourceRef[];
  policy: CaseBundlePolicy;
  idempotencyKey: string;
  expiresAt?: string | null;
}

export interface CaseImportInput {
  scope: CaseScope;
  bundle: CaseBundle;
  remap?: CaseScopeRemap;
}

export interface CaseApiClient {
  readonly simulation?: boolean;
  exportBundle(input: CaseExportInput): Promise<CaseBundle>;
  previewImport(input: CaseImportInput): Promise<CaseImportPreview>;
  confirmImport(preview: CaseImportPreview, idempotencyKey?: string): Promise<CaseReceipt>;
  rollback(receiptId: string): Promise<CaseReceipt>;
  getReceipt?(receiptId: string): Promise<CaseReceipt>;
  getImport?(importId: string): Promise<ImportedCaseRecord>;
  exportState?(): CaseClientState;
  restoreState?(state: CaseClientState): void;
}

export interface CaseClientState {
  schemaVersion: "case-client.v1";
  bundles: CaseBundle[];
  previews: CaseImportPreview[];
  receipts: CaseReceipt[];
  imports: ImportedCaseRecord[];
}
