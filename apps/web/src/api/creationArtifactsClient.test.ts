import { describe, expect, it, vi } from "vitest";
import { createHttpCreationArtifactsApiClient } from "./creationArtifactsClient";

describe("creation artifact client", () => {
  it("preserves verified output dimensions and seed zero separately from requested settings", async () => {
    const payload = { artifact_id: "pdr_facts_output", media: "image", label: "Synthetic", settings: { seed: 999 }, latest_output: { asset_id: "ast_facts_output", width: 768, height: 768, actual_seed: 0, seed_provenance: "provider_reported", seed_evidence: "comfy_output_png_graph" } };
    const client = createHttpCreationArtifactsApiClient({ fetchImpl: vi.fn(async () => new Response(JSON.stringify({ items: [payload] }), { headers: { "content-type": "application/json" } })) });
    expect((await client.list())[0].latestOutput).toMatchObject({ width: 768, height: 768, actualSeed: 0, seedProvenance: "provider_reported", seedEvidence: "comfy_output_png_graph" });
  });
  it("uses the server-owned list/create/rename/save lifecycle without scope headers", async () => {
    const calls: Array<{ url: string; method: string; body?: string; headers: Headers }> = [];
    const response = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
    const fetchImpl = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const headers = new Headers(init?.headers);
      calls.push({ url: String(input), method: init?.method ?? "GET", body: typeof init?.body === "string" ? init.body : undefined, headers });
      const payload = { artifact_id: "pdr_server_00000001", media: "image", label: "Portrait", prompt: "Canonical portrait", negative: "blur", status: "edited", current_revision_id: "prv_server_00000001", current_revision_checksum: "a".repeat(64), revision: 1, references: [], settings: {}, output_ids: ["outv_latest"], output_count: 1, latest_output: { run_id: "run_latest", output_version_id: "outv_latest", asset_id: "ast_latest", media: "image", status: "succeeded", asset_route: "/api/v1/assets/ast_latest/content", checksum: "b".repeat(64), created_at: "2026-01-01T00:00:00Z", updated_at: "2026-01-01T00:00:01Z" }, created_at: "2026-01-01T00:00:00Z", updated_at: "2026-01-01T00:00:00Z" };
      if (String(input).endsWith("/assistant/artifacts")) return response({ items: [payload] });
      return response(payload);
    });
    const client = createHttpCreationArtifactsApiClient({ baseUrl: "https://studio.test", getToken: () => "token", fetchImpl });
    const listed = await client.list();
    expect(listed[0]).toMatchObject({ id: "pdr_server_00000001", media: "image", label: "Portrait", prompt: "Canonical portrait", negative: "blur", revision: 1, outputCount: 1, latestOutput: { runId: "run_latest", outputVersionId: "outv_latest", assetId: "ast_latest", checksum: "b".repeat(64) } });
    expect(await client.get!("pdr_server_00000001")).toEqual(listed[0]);
    await client.create({ media: "image", prompt: "A portrait", idempotencyKey: "artifact-create-123456" });
    await client.rename("pdr_server_00000001", "Renamed");
    await client.save("pdr_server_00000001", { prompt: "A brighter portrait", expectedRevisionId: "prv_server_00000001", expectedRevisionChecksum: "a".repeat(64), idempotencyKey: "artifact-save-123456" });
    expect(calls.map((call) => call.method)).toEqual(["GET", "GET", "POST", "PATCH", "POST"]);
    calls.forEach((call) => expect(call.headers.get("x-project-id")).toBeNull());
    expect(JSON.parse(calls[2].body ?? "{}")).toMatchObject({ media: "image", prompt: "A portrait", idempotency_key: "artifact-create-123456" });
  });
  it("keeps wire workspace_id/project_id on list and get, and omits them when absent", async () => {
    const base = { artifact_id: "pdr_scoped", media: "image", label: "Scoped", status: "edited", current_revision_id: "prv_scoped", current_revision_checksum: "a".repeat(64), revision: 1, references: [], settings: {}, output_ids: [], output_count: 0, created_at: "2026-01-01T00:00:00Z", updated_at: "2026-01-01T00:00:00Z" };
    const scoped = { ...base, workspace_id: "workspace", project_id: "project-A" };
    const legacy = { ...base, artifact_id: "pdr_legacy" };
    const response = (body: unknown) => new Response(JSON.stringify(body), { headers: { "content-type": "application/json" } });
    const fetchImpl = vi.fn(async (input: RequestInfo | URL) => String(input).endsWith("/assistant/artifacts") ? response({ items: [scoped, legacy] }) : response(scoped));
    const client = createHttpCreationArtifactsApiClient({ fetchImpl });
    const listed = await client.list();
    expect(listed[0]).toMatchObject({ workspaceId: "workspace", projectId: "project-A" });
    expect(listed[1]).not.toHaveProperty("workspaceId");
    expect(listed[1]).not.toHaveProperty("projectId");
    expect(await client.get!("pdr_scoped")).toMatchObject({ workspaceId: "workspace", projectId: "project-A" });
  });

});
