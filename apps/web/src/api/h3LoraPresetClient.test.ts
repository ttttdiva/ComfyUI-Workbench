import { describe, expect, it, vi } from "vitest";
import {
  createHttpH3LoraPresetClient,
  H3LoraPresetError,
} from "./h3LoraPresetClient";

describe("H3 LoRA preset client", () => {
  it("uses the scoped semantic route and sends only opaque adapter IDs", async () => {
    const fetchImpl = vi.fn(async (url: RequestInfo | URL, _init?: RequestInit) => {
      if (String(url).endsWith("/apply")) return new Response(JSON.stringify({
        preset_id: "pst_h3_combo01",
        revision_id: "psr_h3_combo01",
        revision: 1,
        name: "Motion",
        loras: [{ adapter_id: "wad_h3_lora0001", strength: 0.4 }],
        stale: false,
        missing_adapter_ids: [],
        inventory_available: true,
        recipe_kind: "user_h3_lora_combo",
        recipe_notice: "User recipe",
      }), { status: 200 });
      return new Response(JSON.stringify({
        preset_id: "pst_h3_combo01",
        revision_id: "psr_h3_combo01",
        revision: 1,
        name: "Motion",
        description: "",
        loras: [{ adapter_id: "wad_h3_lora0001", strength: 0.4 }],
        stale: false,
        missing_adapter_ids: [],
        inventory_available: true,
        recipe_kind: "user_h3_lora_combo",
        recipe_notice: "User recipe",
      }), { status: 201 });
    });
    const client = createHttpH3LoraPresetClient({ fetchImpl, getToken: () => "memory-only-token" });
    const saved = await client.save({ name: "Motion", loras: [{ adapterId: "wad_h3_lora0001", strength: 0.4 }] });
    expect(saved.loras).toEqual([{ adapterId: "wad_h3_lora0001", strength: 0.4 }]);
    expect(fetchImpl).toHaveBeenCalledTimes(1);
    const [url, init] = fetchImpl.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/v1/h3/lora-presets");
    expect(JSON.parse(String(init.body))).toEqual({ name: "Motion", description: "", loras: [{ adapter_id: "wad_h3_lora0001", strength: 0.4 }] });
    expect(new Headers(init.headers).get("Authorization")).toBe("Bearer memory-only-token");

    await client.apply(saved.presetId);
    expect(fetchImpl.mock.calls[1][0]).toBe("/api/v1/h3/lora-presets/pst_h3_combo01/apply");
    expect(fetchImpl.mock.calls[1][1]?.method).toBe("POST");
  });

  it("exposes a live-inventory conflict without hiding the missing IDs", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({ detail: {
      code: "h3_lora_inventory_stale",
      message: "One or more saved H3 LoRAs are missing from the live H3 inventory.",
      missing_adapter_ids: ["wad_h3_lora0002"],
    } }), { status: 409 }));
    const client = createHttpH3LoraPresetClient({ fetchImpl });
    await expect(client.apply("pst_h3_combo01")).rejects.toMatchObject({
      status: 409,
      code: "conflict",
      missingAdapterIds: ["wad_h3_lora0002"],
    } satisfies Partial<H3LoraPresetError>);
  });

  it("accepts an explicit empty combo as a clear-selection layer", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({
      preset_id: "pst_h3_empty01",
      revision_id: "psr_h3_empty01",
      revision: 1,
      name: "Clear LoRAs",
      loras: [],
      recipe_kind: "user_h3_lora_combo",
      inventory_available: true,
    }), { status: 201 }));
    const saved = await createHttpH3LoraPresetClient({ fetchImpl }).save({ name: "Clear LoRAs", loras: [] });
    expect(saved.loras).toEqual([]);
  });

  it("loads configured candidates and imports only opaque candidate IDs", async () => {
    const candidateId = "h3c_catalog0000000000000000000001";
    const fetchImpl = vi.fn(async (url: RequestInfo | URL, _init?: RequestInit) => {
      if (String(url).endsWith("/catalog") && !String(url).includes("import")) return new Response(JSON.stringify({
        schema: "h3-nsfw-lora-notes/v1",
        available: true,
        inventory_available: true,
        revision: "a".repeat(64),
        origin: "配置済み設定・未検証",
        loras: [{ candidate_id: candidateId, label: "Neutral", adapter_id: "wad_h3_lora0001", strength: 0.7, trigger: "neutral trigger", notes: "", status: "available", origin: "配置済み設定・未検証" }],
        combinations: [],
        templates: [],
      }), { status: 200 });
      if (String(url).includes("import-recommendation")) return new Response(JSON.stringify({ preset_id: "pst_imported01", revision_id: "psr_imported01", revision: 1, checksum: "b".repeat(64), candidate_id: candidateId, resource_id: "wad_h3_lora0001", origin: "配置済み設定・未検証", recommendation: { kind: "catalog_recommendation", resource_kind: "lora", resource_id: "wad_h3_lora0001" } }), { status: 201 });
      return new Response(JSON.stringify({ preset_id: "pst_combo01", revision_id: "psr_combo01", revision: 1, name: "Neutral", loras: [{ adapter_id: "wad_h3_lora0001", strength: 0.7 }], recipe_kind: "user_h3_lora_combo", inventory_available: true }), { status: 201 });
    });
    const client = createHttpH3LoraPresetClient({ fetchImpl });
    const catalog = await client.listCatalog?.();
    expect(catalog?.loras[0]).toMatchObject({ candidateId, adapterId: "wad_h3_lora0001", status: "available" });
    const importedRecommendation = await client.importCatalogRecommendation?.(candidateId);
    expect(importedRecommendation).toMatchObject({ resourceId: "wad_h3_lora0001", checksum: "b".repeat(64) });
    const importedCombo = await client.importCatalogCombination?.(candidateId);
    expect(importedCombo?.loras).toEqual([{ adapterId: "wad_h3_lora0001", strength: 0.7 }]);
    const recommendationCall = fetchImpl.mock.calls[1] as unknown as [string, RequestInit];
    expect(recommendationCall[0]).toContain("import-recommendation");
    expect(JSON.parse(String(recommendationCall[1].body))).toEqual({ candidate_id: candidateId });
  });
});
