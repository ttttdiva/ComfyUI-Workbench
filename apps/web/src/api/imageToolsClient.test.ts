import { describe, expect, it, vi } from "vitest";
import { createHttpImageToolsApiClient } from "./imageToolsClient";

describe("Image Tools HTTP client", () => {
  it("maps metadata without exposing storage paths", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response(JSON.stringify({
      source_type: "output_version",
      source_id: "outv_test12345",
      asset_id: "ast_test123456",
      checksum: "a".repeat(64),
      parent_available: true,
      metadata: { format: "PNG", prompt: "portrait" },
    }), { status: 200, headers: { "Content-Type": "application/json" } }));
    const client = createHttpImageToolsApiClient({ fetchImpl });
    const result = await client.inspect({ sourceType: "output_version", sourceId: "outv_test12345" });
    expect(result.parentAvailable).toBe(true);
    expect(result.metadata.prompt).toBe("portrait");
    expect(fetchImpl).toHaveBeenCalledWith(
      "/api/v1/image-tools/metadata/output_version/outv_test12345",
      expect.objectContaining({ headers: expect.any(Headers) }),
    );
  });

  it("posts semantic run input and keeps provider details out of the browser contract", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response(JSON.stringify({
      run_id: "run_test123456",
      status: "queued",
      purpose: "image_tool",
      output_kind: "image",
    }), { status: 202, headers: { "Content-Type": "application/json" } }));
    const client = createHttpImageToolsApiClient({ fetchImpl });
    const run = await client.createRun({
      sourceType: "asset",
      sourceId: "ast_test123456",
      operation: "mosaic",
      parameters: { block_size: 16 },
      idempotencyKey: "image-tool:test:1",
    });
    expect(run.purpose).toBe("image_tool");
    const init = fetchImpl.mock.calls[0]?.[1] as RequestInit;
    const body = JSON.parse(String(init.body));
    expect(body).toMatchObject({
      source_type: "asset",
      source_id: "ast_test123456",
      operation: "mosaic",
      parameters: { block_size: 16 },
    });
    expect(body.provider_id).toBeUndefined();
    expect(body.workflow_version_id).toBeUndefined();
  });

  it("previews a multi-selection before Phase 2 batch execution", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response(JSON.stringify({
      count: 2,
      operation: "mosaic",
      execution_available: true,
      message: "Phase 2 available",
    }), { status: 200, headers: { "Content-Type": "application/json" } }));
    const client = createHttpImageToolsApiClient({ fetchImpl });
    const result = await client.previewBatch([
      { sourceType: "asset", sourceId: "ast_one123456" },
      { sourceType: "output_version", sourceId: "outv_two123456" },
    ], "mosaic");
    expect(result).toMatchObject({ count: 2, executionAvailable: true });
  });

  it("maps capabilities and durable batch DTOs", async () => {
    const responses = [
      new Response(JSON.stringify({
        operations: {
          upscale: [{ profile_id: "local_lanczos", operation: "upscale", label: "Lanczos", available: true, verification: "verified", builtin: true }],
        },
        external_profiles_configured: false,
      }), { status: 200, headers: { "Content-Type": "application/json" } }),
      new Response(JSON.stringify({
        batch_id: "itb_test123456",
        status: "queued",
        total: 2,
        counts: { queued: 2, running: 0, succeeded: 0, failed: 0, cancelled: 0, quarantined: 0 },
        items: [
          { index: 0, run_id: "run_a12345678", status: "queued", source_type: "asset", source_id: "ast_a12345678", operation: "resize", output_asset_ids: [] },
          { index: 1, run_id: "run_b12345678", status: "queued", source_type: "asset", source_id: "ast_b12345678", operation: "resize", output_asset_ids: [] },
        ],
      }), { status: 202, headers: { "Content-Type": "application/json" } }),
    ];
    const fetchImpl = vi.fn().mockImplementation(() => Promise.resolve(responses.shift()!));
    const client = createHttpImageToolsApiClient({ fetchImpl });
    const capabilities = await client.capabilities();
    expect(capabilities.operations.upscale?.[0]).toMatchObject({ profileId: "local_lanczos", builtin: true });

    const batch = await client.createBatch({
      sources: [
        { sourceType: "asset", sourceId: "ast_a12345678" },
        { sourceType: "asset", sourceId: "ast_b12345678" },
      ],
      operation: "resize",
      parameters: { width: 512, height: 512 },
      idempotencyKey: "batch:test:1",
    });
    expect(batch.batchId).toBe("itb_test123456");
    expect(batch.items.map((item) => item.runId)).toEqual(["run_a12345678", "run_b12345678"]);
  });

  it("maps auto-censor status without filesystem paths", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response(JSON.stringify({
      available: false,
      reason: "engine_unavailable",
      presets: [],
    }), { status: 200, headers: { "Content-Type": "application/json" } }));
    const client = createHttpImageToolsApiClient({ fetchImpl });
    const status = await client.autoCensorStatus?.();
    expect(status).toEqual({ available: false, reason: "engine_unavailable", presets: [] });
    expect(fetchImpl).toHaveBeenCalledWith(
      "/api/v1/image-tools/auto-censor",
      expect.objectContaining({ headers: expect.any(Headers) }),
    );
  });

  it("requests an auto-censor mask PNG for a source and preset", async () => {
    const png = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
    const fetchImpl = vi.fn().mockResolvedValue(new Response(png, { status: 200, headers: { "Content-Type": "image/png" } }));
    const client = createHttpImageToolsApiClient({ fetchImpl });
    const blob = await client.autoCensorMask?.({ sourceType: "asset", sourceId: "ast_test123456" }, "default");
    expect(blob?.type).toBe("image/png");
    const init = fetchImpl.mock.calls[0]?.[1] as RequestInit;
    expect(JSON.parse(String(init.body))).toEqual({
      source_type: "asset",
      source_id: "ast_test123456",
      preset_id: "default",
    });
    expect(fetchImpl.mock.calls[0]?.[0]).toBe("/api/v1/image-tools/auto-censor");
  });
});
