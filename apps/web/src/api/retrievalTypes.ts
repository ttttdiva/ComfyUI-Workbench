/** Shared DTOs for the Retrieval / Learning workspace.
 *
 * Transport identifiers are intentionally not user-facing labels.  The
 * client receives immutable provenance and turns it into human-readable
 * metadata before rendering; raw prompts, graphs, storage keys, and paths are
 * not part of these DTOs.
 */

export type RetrievalDecision = "Good" | "Maybe" | "Needs Revision" | "Reject" | "Favorite" | "Winner" | string;
export type RetrievalStatus = "succeeded" | "failed" | "cancelled" | "quarantined" | "running" | "queued" | "unknown" | string;

export interface RetrievalScope {
  workspaceId: string;
  projectId: string;
}

export interface RetrievalFilters {
  text?: string;
  decision?: RetrievalDecision | RetrievalDecision[];
  scoreMin?: number;
  scoreMax?: number;
  reason?: string;
  tags?: string[];
  tagMode?: "any" | "all";
  dimensions?: Record<string, number | { min?: number; max?: number } | [number, number]>;
  workflowKey?: string;
  workflowVersion?: string;
  modelChecksums?: string[];
  seed?: number;
  dateFrom?: string;
  dateTo?: string;
  stage?: string;
  patternId?: string;
  identityId?: string;
  parameters?: Record<string, string | number | boolean | null>;
  includeQuarantined?: boolean;
  limit?: number;
  cursor?: string | null;
  order?: "asc" | "desc";
}

export interface RetrievalResultProvenance {
  workflowLabel: string;
  workflowVersionLabel: string;
  modelLabel: string;
  stageLabel: string;
  patternLabel: string;
  identityLabel: string;
}

export interface RetrievalCaseSummary {
  caseId: string;
  workspaceId: string;
  projectId: string;
  evaluationId?: string | null;
  outputVersionId?: string | null;
  outputId?: string | null;
  assetId?: string | null;
  runId?: string | null;
  manifestId?: string | null;
  decision?: RetrievalDecision | null;
  score?: number | null;
  reason?: string | null;
  dimensions: Record<string, number>;
  tags: string[];
  workflowKey?: string | null;
  workflowVersion?: string | null;
  modelChecksums: string[];
  seed?: number | null;
  stage?: string | null;
  patternId?: string | null;
  identityId?: string | null;
  parameters: Record<string, string | number | boolean | null>;
  status: RetrievalStatus;
  createdAt: string;
  provenance: RetrievalResultProvenance;
}

export interface RetrievalSearchPage {
  items: RetrievalCaseSummary[];
  nextCursor: string | null;
  queryDigest: string;
  total: number;
  asOf: string;
}

export interface RetrievalAnalyticsRollup {
  groupBy: string;
  key: string;
  caseCount: number;
  successCount: number;
  failureCount: number;
  cancelledCount: number;
  quarantinedCount: number;
  acceptedCount: number;
  acceptedDenominator: number;
  acceptanceRate: number | null;
  decisionCounts: Record<string, number>;
}

export interface RetrievalAnalyticsReport {
  definitionVersion: string;
  acceptedDenominatorDefinition: string;
  queryDigest: string;
  asOf: string;
  sampleCount: number;
  rollups: RetrievalAnalyticsRollup[];
}

export interface RetrievalRebuildReceipt {
  schemaVersion: string;
  projectionVersion: string;
  projectionHash: string;
  recordCount: number;
  ignoredStaleOrDeleted: number;
  rebuilt: boolean;
}

export interface RetrievalState {
  schemaVersion: string;
  projectionVersion: string;
  projectionHash: string;
  ignoredStaleOrDeleted: number;
  cases: RetrievalCaseSummary[];
}

export type RetrievalQueryResult = RetrievalSearchPage | RetrievalAnalyticsReport;

export interface RetrievalApiClient {
  search(scope: RetrievalScope, filters?: RetrievalFilters): Promise<RetrievalSearchPage>;
  analytics(scope: RetrievalScope, filters?: RetrievalFilters, groupBy?: string[]): Promise<RetrievalAnalyticsReport>;
  rebuild?(): Promise<RetrievalRebuildReceipt>;
  exportState?(): Promise<RetrievalState>;
  restoreState?(state: RetrievalState): Promise<void>;
}
