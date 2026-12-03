import { describe, expect, it, vi } from "vitest";
import { createHttpCharacterCatalogApiClient } from "./characterCatalogClient";

const work = { work_id: "work-a", name: "作品A", canonical_tag: "work_a", category: "game", character_count: 1 };
const character = { character_id: "char-a", name: "キャラA", canonical_tag: "alice_(work_a)", ja_aliases: ["アリス"], post_count: 100, favorite: true, works: [work] };
const response = (body: unknown) => new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
describe("Character Catalog HTTP client", () => {
  it("認証transportと検索条件を共有し、workspace一覧を変換する", async () => {
    const fetchImpl = vi.fn().mockResolvedValueOnce(response({ items: [work] })).mockResolvedValueOnce(response({ items: [character], total: 1 }));
    const fallback = vi.fn();
    const client = createHttpCharacterCatalogApiClient({ baseUrl: "https://studio.test/", auth: { fetch: fetchImpl, getAccessToken: () => "", canRefresh: () => true }, fetchImpl: fallback });
    expect((await client.listWorks())[0]).toMatchObject({ workId: "work-a", name: "作品A", characterCount: 1 });
    const controller = new AbortController();
    expect((await client.listCharacters({ query: "アリス", workId: "work-a", favorite: true, offset: 50, signal: controller.signal })).items[0]).toMatchObject({ characterId: "char-a", jaAliases: ["アリス"], canonicalTag: "alice_(work_a)" });
    const url = new URL(fetchImpl.mock.calls[1][0]);
    expect(url.searchParams.get("q")).toBe("アリス");
    expect(url.searchParams.get("favorite")).toBe("true");
    expect(url.searchParams.get("work_id")).toBe("work-a");
    expect(url.searchParams.get("offset")).toBe("50");
    expect(fetchImpl.mock.calls[1][1].signal).toBe(controller.signal);
    expect(fallback).not.toHaveBeenCalled();
  });
  it("未取得の投稿数をnullのまま保持し、実際の0件も区別する", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(response({
      items: [
        { ...character, post_count: null },
        { ...character, character_id: "char-zero", post_count: 0 },
      ],
      total: 2,
    }));
    const client = createHttpCharacterCatalogApiClient({ fetchImpl });
    const items = (await client.listCharacters()).items;
    expect(items.map(item => item.postCount)).toEqual([null, 0]);
  });
  it("作品とidempotencyを指定して既存Componentをmapする", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(response({ component_id: "c1", role_id: "character", latest_revision_id: "r1", latest_revision: { component_revision_id: "r1", label: "アリス" } }));
    const client = createHttpCharacterCatalogApiClient({ fetchImpl });
    expect(await client.componentize("id/a", "work-a", "retry-key", "project-a")).toMatchObject({ componentId: "c1", latestRevisionId: "r1", latestRevision: { label: "アリス" } });
    expect(fetchImpl.mock.calls[0][0]).toBe("/api/v1/character-catalog/characters/id%2Fa/componentize");
    expect(JSON.parse(fetchImpl.mock.calls[0][1].body)).toEqual({ work_id: "work-a", idempotency_key: "retry-key", expected_project_id: "project-a" });
  });
  it("previewとcommitを分離しchecksumと採用候補を送る", async () => {
    const fetchImpl = vi.fn().mockImplementation(async () => response({}));
    const client = createHttpCharacterCatalogApiClient({ fetchImpl });
    await client.previewImport("legacy_export", "{}");
    await client.commitImport("preview/a", "checksum", ["candidate-1"], "receipt");
    expect(JSON.parse(fetchImpl.mock.calls[0][1].body)).toEqual({ format: "legacy_export", content: "{}" });
    expect(fetchImpl.mock.calls[1][0]).toContain("preview%2Fa/commit");
    expect(JSON.parse(fetchImpl.mock.calls[1][1].body)).toEqual({ checksum: "checksum", selected_candidate_ids: ["candidate-1"], idempotency_key: "receipt" });
  });
  it("Project未確定ではComponent化を送信しない", async () => {
    const fetchImpl = vi.fn(); const client = createHttpCharacterCatalogApiClient({ fetchImpl });
    await expect(client.componentize("c1", "w1", "receipt", "")).rejects.toThrow("Project");
    expect(fetchImpl).not.toHaveBeenCalled();
  });
  it("project変更409の理由を表示し、自動再送しない", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: { code: "project_changed", message: "Projectが変更されました" } }), { status: 409 }));
    const client = createHttpCharacterCatalogApiClient({ fetchImpl });
    await expect(client.componentize("c1", "w1", "receipt", "prj_old")).rejects.toThrow("Projectが変更されました");
    expect(fetchImpl).toHaveBeenCalledTimes(1);
  });
  it("APIエラーを空一覧として扱わない", async () => {
    const client = createHttpCharacterCatalogApiClient({ fetchImpl: vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: "scope denied" }), { status: 403 })) });
    await expect(client.listWorks()).rejects.toThrow("403");
  });
});
