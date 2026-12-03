import type { AuthTransport } from "./auth";
import type { PrevisVideoApiClient } from "./previsVideoTypes";

export interface PrevisVideoApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
}

/** エラーの生本文にはpathやprovider応答が含まれ得るため表示しない。 */
export class PrevisVideoApiError extends Error {
  constructor(readonly status: number, readonly code: string) {
    super("プレビズ制作の操作を完了できませんでした。");
    this.name = "PrevisVideoApiError";
  }
}

const record = (value: unknown): Record<string, unknown> => value && typeof value === "object" ? value as Record<string, unknown> : {};
const segment = (value: string) => encodeURIComponent(value);

/** 通常の認証transportを共有。POSTは自動再送せず、同じ操作keyを呼出側で保持する。 */
export function createHttpPrevisVideoApiClient(options: PrevisVideoApiClientOptions = {}): PrevisVideoApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const transport = options.auth?.fetch ?? options.fetchImpl ?? fetch;
  const prefix = "/api/v1/video/previs";
  async function request<T>(path: string, method = "GET", body?: unknown, signal?: AbortSignal): Promise<T> {
    const headers = new Headers({ Accept: "application/json" });
    if (body !== undefined) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const controller = new AbortController();
    const abort = () => controller.abort();
    if (signal?.aborted) controller.abort(); else signal?.addEventListener("abort", abort, { once: true });
    const timer = setTimeout(abort, method === "GET" ? 30_000 : path.endsWith("/approve-egress") ? 190_000 : 120_000);
    try {
      const response = await transport(`${baseUrl}${prefix}${path}`, { method, headers, signal: controller.signal, ...(body === undefined ? {} : { body: JSON.stringify(body) }) });
      if (!response.ok) {
        let payload: unknown;
        try { payload = await response.json(); } catch { /* 生のHTTP本文を保持しない */ }
        const envelope = record(payload);
        const detail = record(envelope.error ?? envelope.detail ?? envelope);
        const fallback = response.status === 401 ? "unauthorized" : response.status === 403 ? "forbidden" : response.status === 404 ? "not_found" : response.status === 409 ? "conflict" : response.status === 422 ? "previs_request_invalid" : "request_error";
        const code = typeof detail.code === "string" && /^[a-z0-9_]{1,96}$/.test(detail.code) ? detail.code : fallback;
        throw new PrevisVideoApiError(response.status, code);
      }
      return await response.json() as T;
    } finally { clearTimeout(timer); signal?.removeEventListener("abort", abort); }
  }
  const sessionPath = (sessionId: string) => `/sessions/${segment(sessionId)}`;
  const stagePath = (sessionId: string, stageId: string) => `${sessionPath(sessionId)}/stages/${segment(stageId)}`;
  return {
    getCapabilities: signal => request("/capabilities", "GET", undefined, signal),
    async listSessions(signal) { return (await request<{ items: Awaited<ReturnType<PrevisVideoApiClient["listSessions"]>> }>("/sessions", "GET", undefined, signal)).items; },
    createSession: input => request("/sessions", "POST", input),
    getSession: (id, signal) => request(sessionPath(id), "GET", undefined, signal),
    updateSession: (id, input) => {
      // 表示用のモデル/重みpinをユーザー入力として送り返さない。
      const allowedDepthKeys = new Set(["input_size", "fp32", "invert", "normalization", "timing_policy", "reference_fit", "start_ms", "end_ms"]);
      const body = input.depth_settings ? { ...input, depth_settings: Object.fromEntries(Object.entries(input.depth_settings).filter(([key]) => allowedDepthKeys.has(key))) } : input;
      return request(sessionPath(id), "PATCH", body);
    },
    preparePrevis: (id, input) => request(`${sessionPath(id)}/previews`, "POST", input),
    exportAgentWorkOrder: (id, input) => request(`${sessionPath(id)}/agent-work-orders`, "POST", input),
    importAgentCandidate: (id, input) => request(`${sessionPath(id)}/agent-candidates`, "POST", input),
    prepareDepth: (id, input) => request(`${sessionPath(id)}/depth`, "POST", input),
    prepareFinal: (id, input) => request(`${sessionPath(id)}/finals`, "POST", input),
    approveEgress: (id, stageId, input) => request(`${stagePath(id, stageId)}/approve-egress`, "POST", input),
    approveStage: (id, stageId, input) => request(`${stagePath(id, stageId)}/approve`, "POST", input),
    adoptStage: (id, input) => request(`${sessionPath(id)}/adopt`, "POST", input),
    cancelStage: (id, stageId, input) => request(`${stagePath(id, stageId)}/cancel`, "POST", input),
    resumeResult: (id, stageId, input) => request(`${stagePath(id, stageId)}/resume-result`, "POST", input),
  };
}
