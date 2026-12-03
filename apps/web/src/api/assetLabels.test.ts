import { describe, expect, it, vi } from "vitest";

import { createHttpCoreApiClient } from "./coreClient";

describe("asset label transport", () => {
  it("carries the browser filename as management metadata on upload", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (_input, init) => {
      const headers = new Headers(init?.headers);
      expect(headers.get("X-Asset-Label")).toBe("character-a.png");
      return new Response(JSON.stringify({
        asset_id: "ast_character_1",
        label: "character-a.png",
        kind: "image",
        mime_type: "image/png",
        checksum: "a".repeat(64),
        state: "ready",
        content_url: "/api/v1/assets/ast_character_1/content",
      }), { status: 201 });
    });
    const client = createHttpCoreApiClient({ workspaceId: "wsp_test_scope", projectId: "prj_test_scope", fetchImpl });
    const uploaded = await client.uploadAssetWithMetadata!(new File(["image"], "character-a.png", { type: "image/png" }));
    expect(uploaded).toMatchObject({ assetId: "ast_character_1", label: "character-a.png", mediaType: "picture" });
  });

  it("renames through the scoped Asset route without changing its checksum", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      expect(String(input)).toBe("/api/v1/assets/ast_character_1");
      expect(init?.method).toBe("PATCH");
      expect(JSON.parse(String(init?.body))).toEqual({ label: "Character A 正面" });
      return new Response(JSON.stringify({
        asset_id: "ast_character_1",
        label: "Character A 正面",
        kind: "image",
        mime_type: "image/png",
        checksum: "a".repeat(64),
        state: "ready",
        content_url: "/api/v1/assets/ast_character_1/content",
      }), { status: 200 });
    });
    const client = createHttpCoreApiClient({ workspaceId: "wsp_test_scope", projectId: "prj_test_scope", fetchImpl });
    const renamed = await client.renameAsset!("ast_character_1", "Character A 正面");
    expect(renamed).toMatchObject({ assetId: "ast_character_1", label: "Character A 正面", checksum: "a".repeat(64) });
  });
});
