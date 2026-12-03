import { describe, expect, it, vi } from "vitest";

import { createHttpImageTransformApiClient } from "./imageTransformClient";
import { DEFAULT_IMAGE_TRANSFORM_SPEC } from "./imageTransformTypes";

describe("Image Transform HTTP contract", () => {
  it("capability/preview/submitを認証付きで扱う", async () => {
    const capability = {
      schema_version: "1.0",
      preview_available: true,
      submit_available: true,
      executor_kind: "local_media",
      supported_input_mime_types: ["image/png", "image/jpeg", "image/webp"],
      supported_output_formats: ["same", "png", "webp", "jpeg"],
      min_resize_percent: 10,
      max_resize_percent: 100,
      metadata_policies: ["preserve", "drop"],
    };
    const preview = {
      capability,
      request: {
        schema_version: "1.0",
        purpose: "image_transform",
        executor_kind: "local_media",
        output_kind: "image",
        input_asset_ids: ["ast_12345678"],
        source: {
          asset_id: "ast_12345678",
          checksum: "a".repeat(64),
          mime_type: "image/png",
          width: 1024,
          height: 1024,
          label: "source.png",
        },
        spec: {
          output_format: "same",
          resize_percent: 100,
          quality: 90,
          webp_lossless: false,
          optimize_file_size: false,
          metadata_policy: "preserve",
          jpeg_background: "#ffffff",
        },
        resolved_output_format: "png",
        output_mime_type: "image/png",
        spec_digest: "b".repeat(64),
      },
      warnings: [],
    };
    const submission = {
      run_id: "run_12345678",
      status: "queued",
      request_digest: "c".repeat(64),
      source_asset_id: "ast_12345678",
      spec_digest: "b".repeat(64),
    };
    const fetchImpl = vi.fn(async (url: RequestInfo | URL, init?: RequestInit) => {
      const href = String(url);
      const value = href.endsWith("/capability")
        ? capability
        : href.endsWith("/preview")
          ? preview
          : submission;
      expect(new Headers(init?.headers).get("Authorization")).toBe("Bearer token");
      return new Response(JSON.stringify(value), {
        status: href.endsWith("/api/v1/image-transforms") ? 202 : 200,
        headers: { "Content-Type": "application/json" },
      });
    });
    const client = createHttpImageTransformApiClient({
      baseUrl: "https://studio.example/",
      getToken: () => "token",
      fetchImpl,
    });

    const observedCapability = await client.capability();
    const observedPreview = await client.preview(
      "ast_12345678",
      DEFAULT_IMAGE_TRANSFORM_SPEC,
    );
    const observedSubmission = await client.submit(
      "ast_12345678",
      DEFAULT_IMAGE_TRANSFORM_SPEC,
      "transform-web-001",
    );

    expect(observedCapability.submitAvailable).toBe(true);
    expect(observedPreview.request.executorKind).toBe("local_media");
    expect(observedPreview.request.inputAssetIds).toEqual(["ast_12345678"]);
    expect(observedSubmission.status).toBe("queued");
    expect(observedSubmission.sourceAssetId).toBe("ast_12345678");
    const submitCall = fetchImpl.mock.calls[2];
    expect(JSON.parse(String(submitCall?.[1]?.body))).toMatchObject({
      source_asset_id: "ast_12345678",
      idempotency_key: "transform-web-001",
    });
    expect(fetchImpl).toHaveBeenCalledTimes(3);
  });
});
