import { describe, expect, it, vi } from "vitest";
import { createHttpImageToolsApiClient } from "./imageToolsClient";

describe("Focus prepare HTTP contract", () => {
  it.each([2, undefined])("sends the optional scale factor exactly (%s)", async (scaleFactor) => {
    const asset = { asset_id: "ast_crop", checksum: "a".repeat(64), width: 640, height: 480 };
    const fetchImpl = vi.fn().mockResolvedValue(new Response(JSON.stringify({ source_type: "output_version", source_id: "outv_source", source_asset_id: "ast_source", source_checksum: "b".repeat(64), mask_asset_id: "ast_mask", box: { x: 5, y: 6, width: 320, height: 240 }, target_width: 640, target_height: 480, crop_asset: asset, crop_mask_asset: asset }), { status: 200, headers: { "Content-Type": "application/json" } }));
    const client = createHttpImageToolsApiClient({ fetchImpl });
    const result = await client.prepareFocusInpaint!({ sourceType: "output_version", sourceId: "outv_source", maskAssetId: "ast_mask", contextMargin: 0.25, targetMegapixels: 1, maskExpand: 8, scaleFactor });
    const body = JSON.parse(String((fetchImpl.mock.calls[0][1] as RequestInit).body));
    expect(body).toMatchObject({ source_type: "output_version", source_id: "outv_source", mask_asset_id: "ast_mask", target_megapixels: 1, context_margin: 0.25, mask_expand: 8 });
    if (scaleFactor === undefined) expect(body).not.toHaveProperty("scale_factor"); else expect(body.scale_factor).toBe(2);
    expect(result).toMatchObject({ sourceAssetId: "ast_source", sourceChecksum: "b".repeat(64), box: { x: 5, y: 6, width: 320, height: 240 }, targetWidth: 640, targetHeight: 480 });
  });
});
