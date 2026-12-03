import { describe, expect, it, vi } from "vitest";
import { createHttpApiClient, createSessionTokenStore, StudioApiError } from "./client";

describe("Studio API adapter", () => {
  it.each([null, 0, 73031003])("retains a supplied seed and leaves an unreported seed unknown: %s", async (seed) => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ job_id: "run_seed_receipt", status: "succeeded", progress: 1, created_at: "2026-08-08T00:00:00Z" }), { status: 200 }));
    const client = createHttpApiClient({ fetchImpl });
    expect((await client.createJob({ prompt: "A room", profile: "Verified", seed })).seed).toBe(seed ?? undefined);
    expect((await client.getJob("run_seed_receipt")).seed).toBe(seed ?? undefined);
    expect((await createHttpApiClient({ fetchImpl }).getJob("run_seed_receipt")).seed).toBeUndefined();
  });

  it("uses semantic job routes and an in-memory token provider", async () => {
    const token = createSessionTokenStore("test-token");
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      expect(String(input)).toBe("/api/v1/jobs");
      expect(new Headers(init?.headers).get("Authorization")).toBe("Bearer test-token");
      const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
      expect(body.idempotency_key).toEqual(expect.any(String));
      return new Response(JSON.stringify({ job_id: "opaque-job", workspace_id: "opaque-workspace", project_id: "opaque-project", status: "queued", progress: 0, created_at: "2026-08-08T00:00:00Z", updated_at: "2026-08-08T00:00:00Z", attempt: 0, cancel_requested: false, output_asset_ids: [] }), { status: 200 });
    });
    const client = createHttpApiClient({ getToken: token.get, fetchImpl });
    await client.createJob({ prompt: "a room", profile: "soft-editorial", seed: null });
    expect(fetchImpl).toHaveBeenCalledTimes(1);
    token.clear();
    expect(token.get()).toBeUndefined();
  });

  it.each([
    [401, "unauthorized", "Authentication is required"],
    [403, "forbidden", "does not have access"],
  ] as const)("converts %s auth failures to a safe error envelope", async (status, code, safeMessage) => {
    const fetchImpl = vi.fn<typeof fetch>(async (_input, init) => {
      expect(new Headers(init?.headers).get("Authorization")).toBeNull();
      expect(new Headers(init?.headers).get("X-Role")).toBeNull();
      expect(new Headers(init?.headers).get("X-Workspace-Id")).toBeNull();
      return new Response(JSON.stringify({ error: { code, message: "do not echo this secret", request_id: "opaque-request", retryable: false } }), { status });
    });
    const client = createHttpApiClient({ fetchImpl });
    const error = await client.health().catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(StudioApiError);
    expect(error).toMatchObject({ status, code });
    expect((error as Error).message).toContain(safeMessage);
    expect((error as Error).message).not.toContain("secret");
  });

  it("normalizes the transport cancelled status without exposing the opaque id", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ job_id: "opaque-job", workspace_id: "opaque-workspace", project_id: "opaque-project", status: "canceled", progress: 0, created_at: "2026-08-08T00:00:00Z", updated_at: "2026-08-08T00:00:00Z", attempt: 0, cancel_requested: true, output_asset_ids: [] }), { status: 200 }));
    const client = createHttpApiClient({ fetchImpl });
    const job = await client.getJob("server-issued-id");
    expect(job.status).toBe("cancelled");
    expect(job.id).toBe("opaque-job");
  });

  it("never promotes an enabled fake capability to Ready", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({
      capabilities: [{ id: "opaque-capability", label: "runtime", kind: "feature", enabled: true, evidence: { source: "fake", observed_at: "2026-08-08T00:00:00Z" } }],
      server_time: "2026-08-08T00:00:00Z",
    }), { status: 200 }));
    const client = createHttpApiClient({ fetchImpl });
    const result = await client.capabilities();
    expect(result.capabilities.every((capability) => capability.enabled === false)).toBe(true);
    expect(result.capabilities.every((capability) => capability.verification === "fake" || capability.verification === "blocked")).toBe(true);
  });
});
