import type { AuthTransport } from "./auth";

/** Soft hide/restore of generated Outputs in Library/History. Bytes, Assets,
 * OutputVersions, Runs and lineage are never deleted by this API. */
export interface OutputVisibilityApiClient {
  listHidden(): Promise<string[]>;
  setHidden(outputVersionIds: string[], hidden: boolean): Promise<string[]>;
}

export interface OutputVisibilityClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
}

export function createHttpOutputVisibilityApiClient(options: OutputVisibilityClientOptions = {}): OutputVisibilityApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  async function send<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    headers.set("Accept", "application/json");
    if (init?.body) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}/api/v1/output-versions${path}`, { ...init, headers });
    if (!response.ok) throw new Error(`Output visibility request failed (${response.status})`);
    return await response.json() as T;
  }
  return {
    async listHidden() {
      return (await send<{ output_version_ids: string[] }>("/hidden")).output_version_ids;
    },
    async setHidden(outputVersionIds, hidden) {
      return (await send<{ output_version_ids: string[] }>("/visibility", { method: "POST", body: JSON.stringify({ output_version_ids: outputVersionIds, hidden }) })).output_version_ids;
    },
  };
}

export function createFakeOutputVisibilityApiClient(): OutputVisibilityApiClient {
  const hidden = new Set<string>();
  return {
    async listHidden() { return [...hidden].sort(); },
    async setHidden(outputVersionIds, value) {
      outputVersionIds.forEach((id) => (value ? hidden.add(id) : hidden.delete(id)));
      return [...outputVersionIds].sort();
    },
  };
}
