import { describe, expect, it, vi } from "vitest";
import { asDraft, createH3ProductionClient, H3ProductionError, newScene, sameDraft } from "./h3ProductionClient";
import type { Production, ProductionDraft } from "./h3ProductionClient";

describe("H3 production HTTP contract", () => {
  it("未保存判定はキー順に依存せず、内容の差だけを検出する", () => {
    const scene = { ...newScene(), references: [{ reference_id: "h3ref_source", revision: 1, strength: 1, refmod_id: "h3mod_full", refmod_revision: 2 }] };
    const draft: ProductionDraft = { title: "制作", brief: "", profile_id: "profile", scenes: [scene] };
    const reorderedScene = { ...Object.fromEntries(Object.entries(scene).reverse()), references: [{ refmod_revision: 2, refmod_id: "h3mod_full", strength: 1, revision: 1, reference_id: "h3ref_source" }] } as typeof scene;
    const reordered: typeof draft = { scenes: [reorderedScene], profile_id: "profile", brief: "", title: "制作" };
    expect(sameDraft(draft, reordered)).toBe(true);
    expect(sameDraft(draft, { ...reordered, scenes: [{ ...reordered.scenes[0], seed: "1" }] })).toBe(false);
    expect(sameDraft(draft, { ...draft, scenes: [...draft.scenes].reverse().concat(newScene()) })).toBe(false);
  });
  it("認証付きRefMod APIへsource revision・variant・作成intentを渡し、公開metadataを読む", async () => {
    const artifact = { refmod_id: "h3refmod_full", revision: 1, status: "pending", profile_id: "profile-validation", profile_checksum: "a".repeat(64) };
    const fetchImpl = vi.fn(async (url: RequestInfo | URL, init?: RequestInit) => new Response(JSON.stringify(String(url).endsWith("/refmods") && init?.method === "GET" ? { refmods: [artifact] } : artifact), { status: 200 }));
    const client = createH3ProductionClient({ fetchImpl, getToken: () => "test-session" });
    expect(await client.refmods()).toEqual([artifact]);
    const input = { source_reference_id: "h3ref_source", source_reference_revision: 2, variant: "compressed" as const, profile_id: "profile-validation", idempotency_key: "refmod-intent-0001" };
    expect(await client.createRefMod(input)).toEqual(artifact);
    expect(await client.refmod(artifact.refmod_id)).toEqual(artifact);
    expect(await client.dispatchRefMod(artifact.refmod_id)).toEqual(artifact);
    expect(fetchImpl.mock.calls.map(([url]) => url)).toEqual(["/api/v1/h3-productions/refmods", "/api/v1/h3-productions/refmods", "/api/v1/h3-productions/refmods/h3refmod_full", "/api/v1/h3-productions/refmods/h3refmod_full/dispatch"]);
    expect(JSON.parse(String(fetchImpl.mock.calls[1][1]?.body))).toEqual(input);
    expect(fetchImpl.mock.calls[3][1]?.method).toBe("POST");
    expect(fetchImpl.mock.calls[3][1]?.body).toBeUndefined();
    for (const [, init] of fetchImpl.mock.calls) expect(new Headers(init?.headers).get("Authorization")).toBe("Bearer test-session");
  });
  it("RefMod作成の受付応答消失でもPOSTを自動再送しない", async () => {
    const fetchImpl = vi.fn(async () => { throw new TypeError("network lost"); });
    const client = createH3ProductionClient({ fetchImpl });
    await expect(client.createRefMod({ source_reference_id: "h3ref_source", source_reference_revision: 1, variant: "full", profile_id: "profile", idempotency_key: "refmod-intent-0002" })).rejects.toThrow();
    expect(fetchImpl).toHaveBeenCalledTimes(1);
  });
  it("Sceneへ選択済みRefModのidentityとrevisionを保存する", async () => {
    const fetchImpl = vi.fn(async () => new Response("{}"));
    const client = createH3ProductionClient({ fetchImpl });
    const reference = { reference_id: "h3ref_source", revision: 2, strength: 0.8, refmod_id: "h3refmod_full", refmod_revision: 3 };
    await client.save(undefined, { title: "Production", brief: "", profile_id: "profile", scenes: [{ ...newScene(), references: [reference] }] }, 0, "refmod-save-0001");
    const [, init] = fetchImpl.mock.calls[0] as unknown as [string, RequestInit];
    expect(JSON.parse(String(init.body)).scenes[0].references[0]).toEqual(reference);
  });
  it("loads scoped Asset thumbnails through the authenticated media transport", async () => {
    const fetchImpl = vi.fn(async () => new Response(new Blob(["preview"], { type: "image/png" })));
    const client = createH3ProductionClient({ fetchImpl, getToken: () => "test-session" });
    await client.media("/api/v1/assets/ast_existing/thumbnail");
    const [url, init] = fetchImpl.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/v1/assets/ast_existing/thumbnail");
    expect(new Headers(init.headers).get("Authorization")).toBe("Bearer test-session");
  });
  it("preserves uint64 seed, revision, intent key and server-resolved scope", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({ id: "h3prod_test" }), { status: 201 }));
    const client = createH3ProductionClient({ fetchImpl, getToken: () => "fake-test-token" });
    const scene = { ...newScene(), seed: "18446744073709551615" };
    await client.save(undefined, { title: "Production", brief: "Sound", profile_id: "profile", scenes: [scene] }, 0, "intent-test-0001");
    const [url, init] = fetchImpl.mock.calls[0] as unknown as [string, RequestInit];
    const body = JSON.parse(String(init.body));
    expect(url).toBe("/api/v1/h3-productions");
    expect(body.scenes[0].seed).toBe("18446744073709551615");
    expect(body.expected_revision).toBe(0);
    expect(body.idempotency_key).toBe("intent-test-0001");
    expect(body).not.toHaveProperty("workspace_id");
    expect(new Headers(init.headers).get("Authorization")).toBe("Bearer fake-test-token");
  });
  it("never retries an uncertain review POST", async () => {
    const fetchImpl = vi.fn(async () => { throw new TypeError("network lost"); });
    const client = createH3ProductionClient({ fetchImpl });
    await expect(client.review("h3prod_test", "review", "retry", "same", "0", "intent-test-0002")).rejects.toThrow();
    expect(fetchImpl).toHaveBeenCalledTimes(1);
  });
  it("displays the canonical Studio error envelope", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({ error: { code: "asset_kind_mismatch", message: "Reference分類とAssetの種類が一致しません。" } }), { status: 422 }));
    await expect(createH3ProductionClient({ fetchImpl }).list()).rejects.toMatchObject({ code: "asset_kind_mismatch", message: "Reference分類とAssetの種類が一致しません。" });
  });
  it("accepts FastAPI detail error envelopes and keeps the bounded validation message", async () => {
    const message = "現在のRuntime ProfileではTemplateのScene長を使用できません。";
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({ detail: { code: "duration_unsupported", message } }), { status: 422 }));
    await expect(createH3ProductionClient({ fetchImpl }).list()).rejects.toMatchObject({ code: "duration_unsupported", message });
  });
  it("keeps the source error code while hiding an unsafe source message", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({ detail: { code: "scene_template_source_invalid", message: "C:\\private\\token.json" } }), { status: 422 }));
    const error = await createH3ProductionClient({ fetchImpl }).list().catch((reason: unknown) => reason);
    expect(error).toMatchObject({ code: "scene_template_source_invalid", message: "bundled H3 Scene Templateの形式が不正です。" });
    expect((error as Error).message).not.toContain("private");
  });
  it("rejects arbitrary media URLs before authentication or fetch", async () => {
    const fetchImpl = vi.fn(); const client = createH3ProductionClient({ fetchImpl });
    for (const path of ["https://elsewhere.invalid/view", "//elsewhere/view", "/api/v1/assets/../../secret", "/view?filename=x"]) {
      await expect(client.media(path)).rejects.toThrow();
    }
    expect(fetchImpl).not.toHaveBeenCalled();
  });
  it("does not display HTML error bodies", async () => {
    const fetchImpl = vi.fn(async () => new Response("<script>private html</script>", { status: 502 }));
    await expect(createH3ProductionClient({ fetchImpl }).list()).rejects.toBeInstanceOf(H3ProductionError);
    await expect(createH3ProductionClient({ fetchImpl }).list()).rejects.not.toThrow("private html");
  });
  it("clones scene references rather than editing saved revisions", () => {
    const scene = newScene();
    const saved = { id: "h3prod_test", revision: 1, published: true, created_at: "", updated_at: "", title: "test", brief: "", profile_id: "", scenes: [scene] };
    const draft = asDraft(saved); draft.scenes[0].prompt = "edited";
    expect(saved.scenes[0].prompt).toBe("");
  });
  it("APIから取得したscene.context_length:0が通常編集・SaveProductionで失われない（22へ化けない）", async () => {
    const scene1 = { ...newScene(1), context_length: undefined };
    const scene2 = { ...newScene(2), context_length: 0 };
    const savedProduction: Production = {
      id: "h3prod_test_ctx0",
      revision: 2,
      published: false,
      created_at: "2026-11-01T00:00:00Z",
      updated_at: "2026-11-01T00:00:00Z",
      title: "Context Length Test",
      brief: "Shared brief",
      profile_id: "h3_v07_production",
      scenes: [scene1, scene2],
    };

    const fetchImpl = vi.fn(async (url: RequestInfo | URL, init?: RequestInit) => {
      if (String(url).endsWith("/h3-productions/h3prod_test_ctx0") && (!init?.method || init.method === "GET")) {
        return new Response(JSON.stringify(savedProduction), { status: 200 });
      }
      return new Response(JSON.stringify({ ...savedProduction, revision: 3 }), { status: 200 });
    });

    const client = createH3ProductionClient({ fetchImpl });

    const loaded = await client.get("h3prod_test_ctx0");
    expect(loaded.scenes[0].context_length).toBeUndefined();
    expect(loaded.scenes[1].context_length).toBe(0);

    const draft = asDraft(loaded);
    expect(draft.scenes[0].context_length).toBeUndefined();
    expect(draft.scenes[1].context_length).toBe(0);

    expect(sameDraft(draft, asDraft(savedProduction))).toBe(true);
    const modifiedContext = {
      ...draft,
      scenes: [draft.scenes[0], { ...draft.scenes[1], context_length: 22 }],
    };
    expect(sameDraft(draft, modifiedContext)).toBe(false);

    const editedDraft: ProductionDraft = {
      ...draft,
      scenes: draft.scenes.map((s, idx) => idx === 1 ? { ...s, prompt: "edited prompt for scene 2" } : s),
    };
    expect(editedDraft.scenes[1].context_length).toBe(0);
    expect(editedDraft.scenes[1].prompt).toBe("edited prompt for scene 2");

    await client.save("h3prod_test_ctx0", editedDraft, 2, "intent-ctx0-001");
    expect(fetchImpl).toHaveBeenCalledTimes(2);

    const [saveUrl, saveInit] = fetchImpl.mock.calls[1] as unknown as [string, RequestInit];
    expect(saveUrl).toBe("/api/v1/h3-productions/h3prod_test_ctx0");
    expect(saveInit.method).toBe("PUT");

    const sentBody = JSON.parse(String(saveInit.body));
    expect(sentBody.scenes[0].context_length).toBeUndefined();
    expect(sentBody.scenes[1].context_length).toBe(0);
    expect(sentBody.scenes[1].prompt).toBe("edited prompt for scene 2");
    expect(sentBody.expected_revision).toBe(2);
    expect(sentBody.idempotency_key).toBe("intent-ctx0-001");
  });
});
