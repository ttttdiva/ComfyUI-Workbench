/** Secret-free provider readiness plus a write-only credential mutation. */
export interface LLMProviderSettingStatus {
  providerId: string;
  configured: boolean;
  label?: string;
  status?: string;
  available?: boolean;
  reason?: string;
  requiresCredential?: boolean;
  requiresExternalEgress?: boolean;
  managedRuntime?: boolean;
}

export interface LLMProviderCredentialUpdate {
  providerId: string;
  credential: string;
}

export interface LLMRefusalFallbackSettings {
  enabled: boolean;
  order: string[];
  availableOrder: string[];
}

export interface LLMRefusalFallbackUpdate {
  enabled: boolean;
  order: string[];
}

export interface LLMProviderSettingsApiClient {
  getProviderStatuses: () => Promise<LLMProviderSettingStatus[]>;
  saveProviderCredential: (update: LLMProviderCredentialUpdate) => Promise<LLMProviderSettingStatus[]>;
  getRefusalFallback: () => Promise<LLMRefusalFallbackSettings>;
  saveRefusalFallback: (update: LLMRefusalFallbackUpdate) => Promise<LLMRefusalFallbackSettings>;
}
