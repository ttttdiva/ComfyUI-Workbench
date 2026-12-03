export type AssistantVerification = "verified" | "configured" | "fake" | "unverified" | "blocked";

export type AssistantProviderStatus = "available" | "configured" | "needs_api_key" | "unavailable" | "blocked" | "not_configured" | "error";

/** Server-owned catalog freshness.  This is separate from provider readiness:
 * a configured provider can still be backed by a stale or unavailable model
 * catalog. */
export type AssistantCatalogStatus = "fresh" | "stale" | "unavailable" | string;

export interface AssistantCatalogState {
  source?: string;
  status: AssistantCatalogStatus;
  fetchedAt?: string;
  expiresAt?: string;
  errorCode?: string;
}

/** Provider implementation family returned by the server capability catalog. */
export type AssistantProviderKind = "remote_api" | "local_openai" | "cli" | "fake" | string;

/** Reasoning efforts are server-owned capabilities, not model-id conditionals. */
export type AssistantReasoningEffort = "none" | "low" | "medium" | "high" | "xhigh" | "max" | string;

export interface AssistantModelCapability {
  id: string;
  label: string;
  enabled: boolean;
  verification: AssistantVerification;
  capabilities: string[];
  /** Server-owned context budget for this public model profile. */
  maxContextTokens?: number;
  /** Deprecated profiles remain visible so saved selections can be audited. */
  deprecated?: boolean | string;
  /** Public model ID that the server recommends for a deprecated profile. */
  replacedBy?: string;
  /** Optional per-model freshness marker from a dynamic catalog. */
  stale?: boolean;
  catalog?: AssistantCatalogState;
  default?: boolean;
  configured?: boolean;
  available?: boolean;
  status?: AssistantProviderStatus;
  reason?: string;
  reasoningEfforts?: AssistantReasoningEffort[];
  defaultReasoningEffort?: AssistantReasoningEffort;
}

export interface AssistantCapability {
  key: string;
  label: string;
  enabled: boolean;
  verification: AssistantVerification;
  /** Server-selected provider/model for new assistant jobs. */
  default?: boolean;
  /** Whether the provider secret/configuration is present (never the secret itself). */
  configured?: boolean;
  available?: boolean;
  status?: AssistantProviderStatus;
  reason?: string;
  evidence?: string;
  providerId?: string;
  modelId?: string;
  /** Server-owned provider policy metadata.  The UI must not infer this from IDs. */
  providerKind?: AssistantProviderKind;
  requiresCredential?: boolean;
  requiresExternalEgress?: boolean;
  managedRuntime?: boolean;
  supportsCostBudget?: boolean;
  /** Server-owned suggested ceiling for one explicitly approved Assistant request. */
  defaultMaxCostMicros?: number;
  reasoningEfforts?: AssistantReasoningEffort[];
  defaultReasoningEffort?: AssistantReasoningEffort;
  /** Dynamic provider catalog state, if the provider exposes one. */
  catalog?: AssistantCatalogState;
  maxContextTokens?: number;
  deprecated?: boolean | string;
  replacedBy?: string;
  stale?: boolean;
  models?: AssistantModelCapability[];
  /** Server-issued, purpose-specific immutable assistant asset refs. */
  versionRefs?: Record<string, unknown>;
  selectorId?: string;
  profileId?: string;
  workflowVersionId?: string;
}

export interface AssistantRuntime {
  workspaceId: string;
  projectId: string;
  providerId: string;
  modelId: string;
  selectorId?: string;
  profileId?: string;
  workflowVersionId?: string;
  verification: AssistantVerification;
  configured?: boolean;
  available?: boolean;
  status?: AssistantProviderStatus;
  reason?: string;
  providerKind?: AssistantProviderKind;
  requiresCredential?: boolean;
  requiresExternalEgress?: boolean;
  managedRuntime?: boolean;
  supportsCostBudget?: boolean;
  /** Server-owned suggested ceiling for one explicitly approved Assistant request. */
  defaultMaxCostMicros?: number;
  reasoningEfforts?: AssistantReasoningEffort[];
  defaultReasoningEffort?: AssistantReasoningEffort;
  versionRefs?: Record<string, unknown>;
}

export interface LLMApiClient {
  /** Drop cached capability/runtime selection after provider settings change. */
  invalidateRuntime?(): void;
  getRuntime?(): Promise<AssistantRuntime>;
  getAssistantCapabilities(): Promise<AssistantCapability[]>;
  /** Force a server-owned catalog refresh without changing the selected ID. */
  refreshAssistantCapabilities?(): Promise<AssistantCapability[]>;
}
