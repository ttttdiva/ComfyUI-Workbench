import { describe, expect, it, vi } from "vitest";
import { createFakeRetrievalApiClient, createHttpRetrievalApiClient, RetrievalApiError } from "./retrievalClient";
import type { RetrievalCaseSummary } from "./retrievalTypes";

const scope = { workspaceId: "wsp_demo", projectId: "prj_demo" };

describe("retrieval API adapters", () => {
  it("supports stable cursor paging, scoped filters, and analytics status counts", async () => {
    const api = createFakeRetrievalApiClient();
    const first = await api.search(scope, { text: "portrait", limit: 1 });
    expect(first.items).toHaveLength(1);
    expect(first.nextCursor).toBeTruthy();
    const second = await api.search(scope, { text: "portrait", limit: 1, cursor: first.nextCursor });
    expect(second.items).toHaveLength(1);
    expect(second.items[0]?.caseId).not.toBe(first.items[0]?.caseId);
    expect(second.total).toBe(first.total);
    const report = await api.analytics(scope);
    const overall = report.rollups.find((item) => item.groupBy === "overall");
    expect(overall).toMatchObject({ failureCount: 1, cancelledCount: 1, quarantinedCount: 1 });
    expect(report.definitionVersion).toBe("analytics.v1");
    expect(report.acceptedDenominatorDefinition).toMatch(/excluding/);
  });

  it("rejects a stale cursor and preserves idempotent rebuild semantics", async () => {
    const api = createFakeRetrievalApiClient();
    const first = await api.search(scope, { text: "portrait", limit: 1 });
    await expect(api.search(scope, { text: "video", limit: 1, cursor: first.nextCursor })).rejects.toMatchObject({ code: "stale_cursor" });
    const rebuild1 = await api.rebuild?.();
    const rebuild2 = await api.rebuild?.();
    expect(rebuild1?.rebuilt).toBe(true);
    expect(rebuild2?.rebuilt).toBe(false);
  });

  it("exports and restores the same query projection after restart", async () => {
    const source = createFakeRetrievalApiClient();
    const state = await source.exportState?.();
    expect(state).toBeTruthy();
    const restored = createFakeRetrievalApiClient({ cases: [] });
    await restored.restoreState?.(state!);
    expect(await restored.search(scope, { text: "portrait" })).toEqual(await source.search(scope, { text: "portrait" }));
    await expect(restored.restoreState?.({ ...state!, projectionHash: "0".repeat(64) })).rejects.toBeInstanceOf(RetrievalApiError);
  });

  it("HTTP facade uses canonical draft routes, snake_case filters, and safe errors", async () => {
    const requests: Array<{ url: string; init?: RequestInit }> = [];
    const fetchImpl = vi.fn(async (url: string, init?: RequestInit) => {
      requests.push({ url, init });
      return new Response(JSON.stringify({ items: [], next_cursor: null, query_digest: "digest", total: 0, as_of: "2026-08-08T00:00:00Z" }), { status: 200, headers: { "Content-Type": "application/json" } });
    });
    const api = createHttpRetrievalApiClient({ baseUrl: "http://studio.test", fetchImpl: fetchImpl as typeof fetch, getToken: () => "token-is-never-rendered" });
    await api.search(scope, { decision: "Good", scoreMin: .5, workflowKey: "portrait", dateFrom: "2026-08-01T00:00:00Z" });
    expect(requests[0]?.url).toBe("http://studio.test/api/v1/retrieval/search");
    const body = JSON.parse(String(requests[0]?.init?.body)) as Record<string, unknown>;
    expect(body.workspace_id).toBe(scope.workspaceId);
    expect((body.filters as Record<string, unknown>).score_min).toBe(.5);
    expect((requests[0]?.init?.headers as Headers).get("Authorization")).toContain("Bearer");
    const errorApi = createHttpRetrievalApiClient({ fetchImpl: vi.fn(async () => new Response(JSON.stringify({ detail: "C:\\private\\secret" }), { status: 412 })) as typeof fetch });
    await expect(errorApi.search(scope)).rejects.toMatchObject({ code: "stale_cursor", message: "The retrieval result changed; reload the search." });
  });

  it("keeps result provenance human-labelled and excludes raw path-like text", async () => {
    const custom: RetrievalCaseSummary = {
      caseId: "case_safe_001", workspaceId: scope.workspaceId, projectId: scope.projectId, reason: "C:\\private\\raw path", dimensions: {}, tags: ["safe"], modelChecksums: [], parameters: {}, status: "succeeded", createdAt: "2026-08-08T00:00:00Z", provenance: { workflowLabel: "Workflow not recorded", workflowVersionLabel: "Version not recorded", modelLabel: "Model not recorded", stageLabel: "Stage not recorded", patternLabel: "Pattern not recorded", identityLabel: "Character identity not recorded" },
    };
    const api = createFakeRetrievalApiClient({ cases: [custom] });
    const result = await api.search(scope);
    expect(result.items[0]?.provenance.workflowLabel).toBe("Workflow not recorded");
    expect(result.items[0]?.reason).toBe("Not recorded");
  });
});
