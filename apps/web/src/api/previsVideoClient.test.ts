import { describe, expect, it, vi } from "vitest";
import { createHttpPrevisVideoApiClient, PrevisVideoApiError } from "./previsVideoClient";

describe("プレビズ動画の認証済みtransport", () => {
  it("既存認証transportを使いscopeやprovider credentialを送らない", async () => {
    const transport = vi.fn(async () => new Response(JSON.stringify({ items: [] }), { status: 200 }));
    const fallback = vi.fn();
    const api = createHttpPrevisVideoApiClient({ baseUrl: "https://studio.example/", fetchImpl: fallback, auth: { fetch: transport, getAccessToken: () => "session-only", canRefresh: () => true } });
    expect(await api.listSessions()).toEqual([]);
    expect(transport).toHaveBeenCalledOnce(); expect(fallback).not.toHaveBeenCalled();
    const [url, init] = transport.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("https://studio.example/api/v1/video/previs/sessions");
    expect([...new Headers(init.headers).keys()]).toEqual(["accept"]);
  });

  it("Depth、本生成準備、egress同意、課金同意を別の操作に保つ", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({ stage_id: "pvs_1" }), { status: 200 }));
    const api = createHttpPrevisVideoApiClient({ fetchImpl });
    const prepared = { expected_revision: 3, idempotency_key: "prepare-once" };
    await api.prepareDepth("pvs_session", prepared);
    await api.prepareFinal("pvs_session", prepared);
    await api.approveEgress("pvs_session", "pvs_stage", { idempotency_key: "egress-once", expected_request_digest: "a".repeat(64), external_egress_approved: true });
    await api.approveStage("pvs_session", "pvs_stage", { idempotency_key: "approve-once", expected_request_digest: "a".repeat(64), external_egress_approved: true, billing_approved: true, quote_id: "quote_1", currency: "USD", max_cost_micros: 100_000 });
    const calls = fetchImpl.mock.calls as unknown as Array<[string, RequestInit]>;
    expect(calls.map(([url]) => url.split("/").at(-1))).toEqual(["depth", "finals", "approve-egress", "approve"]);
    expect(JSON.parse(String(calls[2][1].body))).not.toHaveProperty("billing_approved");
    expect(JSON.parse(String(calls[3][1].body))).toMatchObject({ max_cost_micros: 100_000, expected_request_digest: "a".repeat(64), quote_id: "quote_1" });
  });

  it("送信失敗を自動再送せず、providerの生エラーを表示へ漏らさない", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({ error: { code: "budget_exceeded", message: "secret-provider-url/token" } }), { status: 409 }));
    const api = createHttpPrevisVideoApiClient({ fetchImpl });
    const error = await api.preparePrevis("session", { expected_revision: 1, idempotency_key: "once" }).catch(reason => reason);
    expect(error).toBeInstanceOf(PrevisVideoApiError); expect(error.code).toBe("budget_exceeded"); expect(error.message).not.toContain("secret-provider"); expect(fetchImpl).toHaveBeenCalledOnce();
  });

  it("結果再取得と取消で生成endpointを再送しない", async () => {
    const fetchImpl = vi.fn(async () => new Response("{}", { status: 200 }));
    const api = createHttpPrevisVideoApiClient({ fetchImpl });
    await api.resumeResult("session", "stage", { idempotency_key: "resume-once" });
    await api.cancelStage("session", "stage", { idempotency_key: "cancel-once" });
    const calls = fetchImpl.mock.calls as unknown as Array<[string, RequestInit]>;
    expect(calls.map(([url]) => url.split("/").at(-1))).toEqual(["resume-result", "cancel"]);
  });

  it("agent作業指示とAsset候補取込をdata-onlyの別endpointに保つ", async () => {
    const fetchImpl = vi.fn(async () => new Response("{}", { status: 200 }));
    const api = createHttpPrevisVideoApiClient({ fetchImpl });
    await api.exportAgentWorkOrder("session", { expected_revision: 4, agent: "claude_code", parent_stage_id: null });
    await api.importAgentCandidate("session", { expected_revision: 4, idempotency_key: "agent-import-once", agent: "claude_code", source_revision: 4, work_order_digest: "a".repeat(64), output: { source_type: "asset", source_id: "ast_agent_video", asset_id: "ast_agent_video", checksum: "b".repeat(64), mime_type: "video/mp4" }, duration_ms: 5000, duration_basis: "browser_media_metadata", fps: 24, camera_timing: [{ start_ms: 0, end_ms: 5000, description: "tracking" }], action_timing: [{ start_ms: 0, end_ms: 5000, description: "walk" }] });
    const calls = fetchImpl.mock.calls as unknown as Array<[string, RequestInit]>;
    expect(calls.map(([url]) => url.split("/").at(-1))).toEqual(["agent-work-orders", "agent-candidates"]);
    const workOrder = JSON.parse(String(calls[0][1].body));
    expect(workOrder).toEqual({ expected_revision: 4, agent: "claude_code", parent_stage_id: null });
    expect(workOrder).not.toHaveProperty("cwd"); expect(workOrder).not.toHaveProperty("command");
    const imported = JSON.parse(String(calls[1][1].body));
    expect(imported).toMatchObject({ source_revision: 4, output: { source_type: "asset", checksum: "b".repeat(64) }, fps: 24 });
    expect(imported).not.toHaveProperty("external_egress_approved"); expect(imported).not.toHaveProperty("billing_approved");
  });

  it("Depthのserver所有model/重みpinをPATCHへ送り返さない", async () => {
    const fetchImpl = vi.fn(async () => new Response("{}", { status: 200 }));
    const api = createHttpPrevisVideoApiClient({ fetchImpl });
    await api.updateSession("session", { expected_revision: 2, depth_settings: { input_size: 518, invert: true, reference_fit: "seedance_reference", model_id: "server_model", weights_sha256: "a".repeat(64), source_revision: "server_revision" } });
    const calls = fetchImpl.mock.calls as unknown as Array<[string, RequestInit]>;
    expect(JSON.parse(String(calls[0][1].body))).toEqual({ expected_revision: 2, depth_settings: { input_size: 518, invert: true, reference_fit: "seedance_reference" } });
  });

  it("親のAbortSignalを認証transportまで伝える", async () => {
    const controller = new AbortController();
    const fetchImpl = vi.fn((_url: RequestInfo | URL, init?: RequestInit) => new Promise<Response>((_resolve, reject) => { init?.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError"))); }));
    const api = createHttpPrevisVideoApiClient({ fetchImpl });
    const pending = api.getSession("session", controller.signal);
    controller.abort();
    await expect(pending).rejects.toMatchObject({ name: "AbortError" }); expect(fetchImpl).toHaveBeenCalledOnce();
  });
});
