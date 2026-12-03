import { describe, expect, it, vi } from "vitest";
import { createFakeMossCaptionApiClient, createHttpMossCaptionApiClient, mapMossCaptionJob, MossCaptionApiError, parseMossCaptionTriplet } from "./mossCaptionClient";
import { isMossCaptionJobFullySuccessful } from "./mossCaptionTypes";

const checksum = "a".repeat(64);
const captions = { long: "A portrait in a bright room.\nSoft window light.", medium: "Portrait in soft window light.", short: "Bright portrait" };

function jobWire(overrides: Record<string, unknown> = {}) {
  return {
    job_id: "mcp_job_0123456789",
    status: "succeeded",
    profile_id: "server_profile_01",
    prompt_revision: "caption-prompt-3",
    model_revision: "server-model-rev-7",
    created_at: "2026-10-20T00:00:00Z",
    updated_at: "2026-10-20T00:00:02Z",
    counts: { total: 1, queued: 0, running: 0, succeeded: 1, failed: 0, cancelled: 0 },
    items: [{
      item_id: "mci_item_0123456789",
      source_type: "asset",
      source_id: "ast_source_0123456789",
      asset_id: "ast_source_0123456789",
      output_version_id: null,
      checksum,
      status: "succeeded",
      result: captions,
      error_code: null,
      created_at: "2026-10-20T00:00:00Z",
      updated_at: "2026-10-20T00:00:02Z",
    }],
    ...overrides,
  };
}

describe("MOSS caption HTTP client", () => {
  it("uses the authenticated scoped route and maps server-owned capabilities", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response(JSON.stringify({
      enabled: true,
      profiles: [{ profile_id: "caption_default", label: "Verified caption profile", model_revision: "model-rev-2" }],
      reason: null,
      prompt_revision: "prompt-rev-5",
      max_sources: 8,
    }), { status: 200, headers: { "Content-Type": "application/json" } }));
    const client = createHttpMossCaptionApiClient({ fetchImpl, getToken: () => "test-session-token" });
    const result = await client.capabilities();
    expect(result).toEqual({
      enabled: true,
      profiles: [{ profileId: "caption_default", label: "Verified caption profile", modelRevision: "model-rev-2" }],
      reason: null,
      promptRevision: "prompt-rev-5",
      maxSources: 8,
    });
    const [, init] = fetchImpl.mock.calls[0] as [string, RequestInit];
    const headers = new Headers(init.headers);
    expect(headers.get("Authorization")).toBe("Bearer test-session-token");
    expect(headers.get("x-project-id")).toBeNull();
    expect(fetchImpl.mock.calls[0]?.[0]).toBe("/api/v1/moss-captions/capabilities");
  });

  it("fails closed when no server profile is configured", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response(JSON.stringify({ enabled: true, profiles: [], reason: null, prompt_revision: "prompt-r1", max_sources: 4 }), { status: 200 }));
    const client = createHttpMossCaptionApiClient({ fetchImpl });
    const capabilities = await client.capabilities();
    expect(capabilities.enabled).toBe(false);
    expect(capabilities.reason).toMatch(/no verified image caption profile/i);
    await expect(createFakeMossCaptionApiClient().capabilities()).resolves.toMatchObject({ enabled: false, profiles: [] });
  });

  it("pins explicit source checksums in create and exports only persisted results", async () => {
    const fetchImpl = vi.fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ job_id: "mcp_job_0123456789" }), { status: 201 }))
      .mockResolvedValueOnce(new Response("zip-bytes", { status: 200, headers: { "Content-Type": "application/zip" } }));
    const client = createHttpMossCaptionApiClient({ fetchImpl });
    await expect(client.createJob({
      profileId: "caption_profile_01",
      idempotencyKey: "moss-caption-test-1",
      sources: [{ sourceType: "output_version", sourceId: "outv_source_0123456789", checksum }],
    })).resolves.toEqual({ jobId: "mcp_job_0123456789" });
    const createInit = fetchImpl.mock.calls[0]?.[1] as RequestInit;
    expect(JSON.parse(String(createInit.body))).toEqual({
      profile_id: "caption_profile_01",
      idempotency_key: "moss-caption-test-1",
      sources: [{ source_type: "output_version", source_id: "outv_source_0123456789", checksum }],
    });
    const zip = await client.exportJob("mcp_job_0123456789", "sd_scripts");
    expect(zip.size).toBe("zip-bytes".length);
    const [url, exportInit] = fetchImpl.mock.calls[1] as [string, RequestInit];
    expect(url).toBe("/api/v1/moss-captions/jobs/mcp_job_0123456789/export");
    expect(exportInit.method).toBe("POST");
    expect(JSON.parse(String(exportInit.body))).toEqual({ format: "sd_scripts" });
    expect(new Headers(exportInit.headers).get("Accept")).toBe("application/zip");
  });

  it("lists, polls, resumes, and cancels scoped saved jobs through dedicated routes", async () => {
    const summary = jobWire();
    const fetchImpl = vi.fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ jobs: [summary] }), { status: 200 }))
      .mockResolvedValueOnce(new Response(JSON.stringify(jobWire({ status: "partial_failed" })), { status: 200 }))
      .mockResolvedValueOnce(new Response(JSON.stringify(jobWire({ status: "running" })), { status: 200 }))
      .mockResolvedValueOnce(new Response(JSON.stringify(jobWire({ status: "cancel_requested" })), { status: 200 }));
    const client = createHttpMossCaptionApiClient({ fetchImpl });
    expect(await client.listJobs(10)).toHaveLength(1);
    expect((await client.getJob("mcp_job_0123456789")).jobId).toBe("mcp_job_0123456789");
    expect((await client.resumeJob("mcp_job_0123456789")).status).toBe("running");
    expect((await client.cancelJob("mcp_job_0123456789")).status).toBe("cancel_requested");
    expect(fetchImpl.mock.calls.map(([url, init]) => [url, (init as RequestInit | undefined)?.method])).toEqual([
      ["/api/v1/moss-captions/jobs?limit=10", undefined],
      ["/api/v1/moss-captions/jobs/mcp_job_0123456789", undefined],
      ["/api/v1/moss-captions/jobs/mcp_job_0123456789/resume", "POST"],
      ["/api/v1/moss-captions/jobs/mcp_job_0123456789/cancel", "POST"],
    ]);
  });

  it("does not present partial or inconsistent detail as fully successful", () => {
    const partial = mapMossCaptionJob(jobWire({
      status: "partial_failed",
      counts: { total: 2, queued: 0, running: 0, succeeded: 1, failed: 1, cancelled: 0 },
      items: [
        jobWire().items[0],
        { ...jobWire().items[0], item_id: "mci_item_failed_012345", source_id: "ast_failed_0123456789", status: "failed", result: null, error_code: "provider_unavailable" },
      ],
    }));
    expect(partial.status).toBe("partial_failed");
    expect(partial.items.map((item) => item.status)).toEqual(["succeeded", "failed"]);
    expect(isMossCaptionJobFullySuccessful(partial)).toBe(false);

    const inconsistent = mapMossCaptionJob(jobWire({ items: [{ ...jobWire().items[0], result: null }] }));
    expect(inconsistent.status).toBe("partial_failed");
    expect(inconsistent.items[0]?.status).toBe("failed");
    expect(isMossCaptionJobFullySuccessful(inconsistent)).toBe(false);
  });

  it("rejects empty captions and delimiter collisions", () => {
    expect(parseMossCaptionTriplet({ long: "", medium: "middle", short: "small" })).toBeNull();
    expect(parseMossCaptionTriplet({ long: "long", medium: "---===--- # short\nwrong", short: "small" })).toBeNull();
  });

  it("redacts disabled-profile conflict details", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response("{\"detail\":\"internal model path secret\"}", { status: 409 }));
    const client = createHttpMossCaptionApiClient({ fetchImpl });
    await expect(client.createJob({ profileId: "server-profile", idempotencyKey: "moss-caption-test", sources: [{ sourceType: "asset", sourceId: "ast_source_123456", checksum }] }))
      .rejects.toMatchObject({ status: 409, code: "conflict", message: "Image captioning is unavailable or the selected sources changed." } satisfies Partial<MossCaptionApiError>);
  });
});
