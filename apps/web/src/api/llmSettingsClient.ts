import { StudioApiError } from "./client";
import type { AuthTransport } from "./auth";
import type {
  LLMProviderCredentialUpdate,
  LLMProviderSettingStatus,
  LLMProviderSettingsApiClient,
  LLMRefusalFallbackSettings,
  LLMRefusalFallbackUpdate,
} from "./llmSettingsTypes";

export interface LLMSettingsApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
}

type ErrorEnvelope = { error?: { retryable?: boolean; request_id?: string } };
type ProviderStatusEnvelope = { provider_id?: unknown; configured?: unknown; label?: unknown; status?: unknown; available?: unknown; reason?: unknown; requires_credential?: unknown; requires_external_egress?: unknown; managed_runtime?: unknown };

const DEFAULT_REFUSAL_ORDER = ["llp_grok_gateway", "llp_deepinfra_cloud", "llp_local_openai"];

function readStatus(value: unknown): LLMProviderSettingStatus {
  const envelope = value && typeof value === "object" ? value as ProviderStatusEnvelope : {};
  const providerId = typeof envelope.provider_id === "string" ? envelope.provider_id : "";
  if (!providerId || typeof envelope.configured !== "boolean") {
    throw new StudioApiError(502, "request_error", "The provider settings response was invalid.");
  }
  return {
    providerId,
    configured: envelope.configured,
    label: typeof envelope.label === "string" ? envelope.label : undefined,
    status: typeof envelope.status === "string" ? envelope.status : undefined,
    available: typeof envelope.available === "boolean" ? envelope.available : undefined,
    reason: typeof envelope.reason === "string" ? envelope.reason : undefined,
    requiresCredential: typeof envelope.requires_credential === "boolean" ? envelope.requires_credential : undefined,
    requiresExternalEgress: typeof envelope.requires_external_egress === "boolean" ? envelope.requires_external_egress : undefined,
    managedRuntime: typeof envelope.managed_runtime === "boolean" ? envelope.managed_runtime : undefined,
  };
}

function readStatuses(value: unknown): LLMProviderSettingStatus[] {
  const record = value && typeof value === "object" ? value as Record<string, unknown> : {};
  const rows = Array.isArray(value) ? value : Array.isArray(record.providers) ? record.providers : [];
  return rows.map(readStatus);
}

function readStringList(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === "string" && item.trim().length > 0) : [];
}

function readRefusalFallback(value: unknown): LLMRefusalFallbackSettings {
  const record = value && typeof value === "object" ? value as Record<string, unknown> : {};
  const raw = record.refusal_fallback && typeof record.refusal_fallback === "object" ? record.refusal_fallback as Record<string, unknown> : {};
  const availableOrder = readStringList(raw.available_order);
  const order = readStringList(raw.order);
  return {
    enabled: typeof raw.enabled === "boolean" ? raw.enabled : true,
    order: order.length ? order : DEFAULT_REFUSAL_ORDER,
    availableOrder: availableOrder.length ? availableOrder : DEFAULT_REFUSAL_ORDER,
  };
}

/** Provider status stays secret-free; credential writes are sent only to the authenticated server endpoint. */
export function createHttpLLMSettingsApiClient(options: LLMSettingsApiClientOptions = {}): LLMProviderSettingsApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    headers.set("Accept", "application/json");
    if (init?.body) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { ...init, headers });
    if (!response.ok) {
      let body: ErrorEnvelope | undefined;
      try { body = await response.json() as ErrorEnvelope; } catch { body = undefined; }
      const code = response.status === 401 ? "unauthorized" : response.status === 403 ? "forbidden" : response.status === 404 ? "not_found" : response.status === 422 ? "invalid_request" : response.status === 400 ? "invalid_request" : "request_error";
      const message = code === "unauthorized" ? "Authentication is required to read provider status." : code === "forbidden" ? "This Studio session cannot read provider status." : code === "not_found" ? "The provider settings resource was not found." : code === "invalid_request" ? "The provider setting could not be accepted." : "Provider status could not be read.";
      throw new StudioApiError(response.status, code, message, body?.error?.retryable ?? false, body?.error?.request_id);
    }
    return await response.json() as T;
  }
  return {
    async getProviderStatuses() {
      return readStatuses(await request<unknown>("/api/v1/settings/llm/providers", { method: "GET" }));
    },
    async saveProviderCredential(update: LLMProviderCredentialUpdate) {
      const providerId = update.providerId.trim();
      const credential = update.credential.trim();
      if (!providerId || !credential) {
        throw new StudioApiError(422, "invalid_request", "A provider and credential are required.");
      }
      return readStatuses(await request<unknown>(
        `/api/v1/settings/llm/providers/${encodeURIComponent(providerId)}/credential`,
        { method: "PUT", body: JSON.stringify({ credential }) },
      ));
    },
    async getRefusalFallback() {
      return readRefusalFallback(await request<unknown>("/api/v1/settings/llm/providers", { method: "GET" }));
    },
    async saveRefusalFallback(update: LLMRefusalFallbackUpdate) {
      return readRefusalFallback(await request<unknown>(
        "/api/v1/settings/llm/refusal-fallback",
        { method: "PUT", body: JSON.stringify({ enabled: update.enabled, order: update.order }) },
      ));
    },
  };
}

function defaultRefusalFallback(): LLMRefusalFallbackSettings {
  return {
    enabled: true,
    order: [...DEFAULT_REFUSAL_ORDER],
    availableOrder: [...DEFAULT_REFUSAL_ORDER],
  };
}

/** Simulation fixture, eliminated from the production bundle. */
export function createFakeLLMSettingsApiClient(): LLMProviderSettingsApiClient {
  const labels: Record<string, string> = {
    novelai: "NovelAI", llp_openai_cloud: "OpenAI API", openai: "OpenAI image API",
    google: "Google Gemini image API", llp_deepinfra_cloud: "DeepInfra",
    minimax_h3_v2: "API MiniMax H3", vercel_ai_gateway: "Vercel AI Gateway",
  };
  const statuses = () => Object.entries(labels).map(([providerId, label]) => ({
    providerId, label, configured: false, requiresCredential: true,
    requiresExternalEgress: true,
  }));
  return {
    async getProviderStatuses() {
      return statuses();
    },
    async saveProviderCredential() {
      return statuses();
    },
    async getRefusalFallback() {
      return defaultRefusalFallback();
    },
    async saveRefusalFallback(update: LLMRefusalFallbackUpdate) {
      return {
        enabled: update.enabled,
        order: update.order.length ? update.order : DEFAULT_REFUSAL_ORDER,
        availableOrder: [...DEFAULT_REFUSAL_ORDER],
      };
    },
  };
}
