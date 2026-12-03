import { StudioApiError } from "./client";
import type { AuthTransport } from "./auth";

export interface IibSession {
  enabled: boolean;
  available: boolean;
  path?: string;
}

export interface IibApiClient {
  status(): Promise<IibSession>;
  openSession(): Promise<IibSession>;
}

export interface IibApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
}

function record(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
}

function parseSession(value: unknown): IibSession {
  const source = record(value);
  return {
    enabled: source.enabled === true,
    available: source.available === true,
    path: typeof source.path === "string" && source.path.startsWith("/") && !source.path.includes("..")
      ? source.path
      : undefined,
  };
}

export function createHttpIibApiClient(options: IibApiClientOptions = {}): IibApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;

  async function request(path: string, method: "GET" | "POST"): Promise<IibSession> {
    const headers = new Headers({ Accept: "application/json" });
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, {
      method,
      headers,
      credentials: "same-origin",
    });
    if (!response.ok) {
      try { await response.arrayBuffer(); } catch { /* response body is optional */ }
      throw new StudioApiError(
        response.status,
        response.status === 401 ? "unauthorized" : "request_error",
        "Image browser is unavailable",
        response.status >= 500,
      );
    }
    let body: unknown;
    try { body = await response.json(); } catch { throw new StudioApiError(response.status, "request_error", "Image browser returned an invalid response", false); }
    return parseSession(body);
  }

  return {
    status: () => request("/api/v1/integrations/iib/status", "GET"),
    openSession: () => request("/api/v1/integrations/iib/session", "POST"),
  };
}
