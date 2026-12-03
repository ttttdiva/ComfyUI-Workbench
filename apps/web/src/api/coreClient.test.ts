import { describe, expect, it, vi } from "vitest";
import { createFakeCoreApiClient, createHttpCoreApiClient } from "./coreClient";
import { StudioApiError } from "./client";

const scope = { workspaceId: "wsp_test_scope", projectId: "prj_test_scope" };

describe("Core Image API adapter", () => {
  it("jobsに明示されたsnapshotだけを共有mapperで保持し追加の取得をしない", async () => {
    const raw = { job_id: "run_reference", status: "succeeded", progress: 1, created_at: "2026-10-09T00:00:00Z", generation_snapshot: { settings: { reference_patch_id: "anima_kawai_inpaint_lllite", reference_strength: 0.7, raw_path: "private" }, reference_patch_identity: { patch_id: "anima_kawai_inpaint_lllite", sha256: "a".repeat(64), revision: "b".repeat(40), filename: "reference-fixture.safetensors", byte_size: 1234, cond_in_channels: 4, inpaint_masked_input: true } } };
    const fetchImpl = vi.fn<typeof fetch>(async (input) => new Response(JSON.stringify(String(input).includes("/jobs?") ? { items: [raw] } : raw), { status: 200 }));
    const client = createHttpCoreApiClient({ ...scope, fetchImpl });
    const listed = (await client.listJobsPage()).items[0];
    const fetched = await client.getJob(raw.job_id);
    expect(listed.generationSnapshot).toEqual(fetched.generationSnapshot);
    expect(fetched.generationSnapshot).toMatchObject({ settings: { reference_patch_id: "anima_kawai_inpaint_lllite", reference_strength: 0.7 }, referencePatchIdentity: { patchId: "anima_kawai_inpaint_lllite", sha256: "a".repeat(64) } });
    expect(fetched.generationSnapshot?.settings).not.toHaveProperty("raw_path");
    expect(fetchImpl).toHaveBeenCalledTimes(2);
    expect(fetchImpl.mock.calls.every(([url]) => String(url).includes("/api/v1/jobs"))).toBe(true);
  });

  it.each([undefined, null, {}])("snapshot不在のJobにはプロパティも補完しない: %j", async (generation_snapshot) => {
    const raw = { job_id: "run_unrecorded", status: "succeeded", progress: 1, created_at: "2026-10-09T00:00:00Z", generation_snapshot };
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify(raw), { status: 200 }));
    expect(await createHttpCoreApiClient({ ...scope, fetchImpl }).getJob(raw.job_id)).not.toHaveProperty("generationSnapshot");
    expect(fetchImpl).toHaveBeenCalledTimes(1);
  });

  it.each([undefined, null, 0, 73031003])("keeps the reported Run seed without inventing one: %s", async (seed) => {
    const raw = { job_id: "run_seed_receipt", status: "succeeded", progress: 1, created_at: "2026-08-08T00:00:00Z", seed, output_kind: "video" };
    const fetchImpl = vi.fn<typeof fetch>(async (input) => new Response(JSON.stringify(String(input).includes("/jobs?") ? { items: [raw] } : raw), { status: 200 }));
    const client = createHttpCoreApiClient({ ...scope, fetchImpl });
    expect((await client.listJobsPage()).items[0].seed).toBe(seed ?? undefined);
    expect((await client.getJob(raw.job_id)).seed).toBe(seed ?? undefined);
  });

  it("uses the canonical versioned identity routes and strips scope headers", async () => {
    const paths: string[] = [];
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      const path = String(input);
      paths.push(path);
      const headers = new Headers(init?.headers);
      expect(headers.get("X-Role")).toBeNull();
      expect(headers.get("X-Workspace-Id")).toBeNull();
      if (path.endsWith("/assets/upload")) return new Response(JSON.stringify({ asset_id: "ast_reference_1" }), { status: 201 });
      if (path.endsWith("/identity-packs")) return new Response(JSON.stringify({ identity_pack_id: "idp_pack_1", label: "Studio subject", promptless: true, references: [{ asset_id: "ast_reference_1", role: "face", weight: 0.5, decision: "approved" }], created_at: "2026-08-08T00:00:00Z" }), { status: 201 });
      if (path.endsWith("/identity-packs/idp_pack_1/versions")) return new Response(JSON.stringify({ identity_version_id: "idv_pack_1", identity_pack_id: "idp_pack_1", version: 1, references: [{ asset_id: "ast_reference_1", role: "face", weight: 0.5, decision: "approved" }], status: "draft", created_at: "2026-08-08T00:00:00Z" }), { status: 201 });
      if (path.endsWith("/identity-packs/idp_pack_1/versions/idv_pack_1/publish")) return new Response(JSON.stringify({ identity_version_id: "idv_pack_1", identity_pack_id: "idp_pack_1", version: 1, references: [{ asset_id: "ast_reference_1", role: "face", weight: 0.5, decision: "approved" }], status: "published", created_at: "2026-08-08T00:00:00Z" }), { status: 200 });
      throw new Error(`unexpected route ${path}`);
    });
    const client = createHttpCoreApiClient({ ...scope, getToken: () => "memory-token", fetchImpl });
    const assetId = await client.uploadAsset(new File(["image"], "front.png", { type: "image/png" }));
    const draft = await client.createIdentityPack({ name: "Studio subject", assets: [{ assetId, label: "front.png", role: "front", weight: 1, approved: true, traits: [] }] });
    await client.publishIdentityPack(draft.id);
    expect(paths).toEqual([
      "/api/v1/assets/upload",
      "/api/v1/identity-packs",
      "/api/v1/identity-packs/idp_pack_1/versions",
      "/api/v1/identity-packs/idp_pack_1/versions/idv_pack_1/publish",
    ]);
  });

  it("submits one compose preview and one batch, not six job requests", async () => {
    const paths: string[] = [];
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = String(input);
      paths.push(path);
      if (path.endsWith("/compose/preview")) return new Response(JSON.stringify({ compose_plan_id: "cmp_plan_1", pattern_version_ids: ["ptv_a", "ptv_b", "ptv_c"], matrix: [{ pattern_version_id: "ptv_a", seed: 1 }, { pattern_version_id: "ptv_b", seed: 1 }, { pattern_version_id: "ptv_c", seed: 1 }] }), { status: 200 });
      if (path.endsWith("/batches")) return new Response(JSON.stringify({ batch_id: "bat_1", compose_plan_id: "cmp_plan_1", status: "queued", items: [{ batch_item_id: "bti_1", prompt_id: "pmt_1", run_id: "run_1", pattern_version_id: "ptv_a", identity_version_id: "idv_1", seed: 1, status: "queued" }], created_at: "2026-08-08T00:00:00Z", updated_at: "2026-08-08T00:00:00Z" }), { status: 202 });
      throw new Error(`unexpected route ${path}`);
    });
    const client = createHttpCoreApiClient({ ...scope, fetchImpl });
    const preview = await client.createComposePreview({ identityVersionId: "idv_1", patternVersionIds: ["ptv_a", "ptv_b", "ptv_c"], renderProfileId: "rpf_verified", seeds: [1, 2] });
    const batch = await client.createBatch({ composePlanId: preview.composePlanId, patternVersionIds: preview.patternVersionIds, seeds: preview.seeds, profile: "verified", patternNames: {} });
    expect(batch.jobs).toHaveLength(1);
    expect(paths).toEqual(["/api/v1/compose/preview", "/api/v1/batches"]);
    expect(paths.some((path) => /\/jobs$/.test(path))).toBe(false);
  });

  it("freezes a semantic Pattern version through the canonical routes", async () => {
    const paths: string[] = [];
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = String(input);
      paths.push(path);
      if (path.endsWith("/patterns")) return new Response(JSON.stringify({ pattern_id: "pat_pattern_1", label: "Window profile", created_at: "2026-08-08T00:00:00Z" }), { status: 201 });
      if (path.endsWith("/patterns/pat_pattern_1/versions")) return new Response(JSON.stringify({ pattern_version_id: "ptv_pattern_1", version: 1 }), { status: 201 });
      throw new Error(`unexpected route ${path}`);
    });
    const client = createHttpCoreApiClient({ ...scope, fetchImpl });
    const saved = await client.createPattern({ name: "Window profile", pose: "Seated profile", composition: "Light shape", camera: "Eye level", framing: "Waist-up", crop: "Leave headroom", gaze: "Past camera", background: "Light wall", take: ["natural posture"], doNotTake: ["tight crop"] });
    expect(saved.patternVersionId).toBe("ptv_pattern_1");
    expect(paths).toEqual(["/api/v1/patterns", "/api/v1/patterns/pat_pattern_1/versions"]);
  });

  it("converts auth failures to a safe error without echoing server details", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ error: { code: "unauthorized", message: "secret token detail", request_id: "req_opaque", retryable: false } }), { status: 401 }));
    const client = createHttpCoreApiClient({ ...scope, fetchImpl });
    const error = await client.createComposePreview({ identityVersionId: "idv_1", patternVersionIds: ["ptv_1"], renderProfileId: "rpf_1", seeds: [1] }).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(StudioApiError);
    expect((error as Error).message).toContain("Authentication is required");
    expect((error as Error).message).not.toContain("secret token detail");
  });

  it("hydrates scoped pages and sends exactly one evaluation source with seed-only reroll", async () => {
    const paths: string[] = [];
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      const path = String(input);
      paths.push(path);
      if (path.includes("/jobs?")) return new Response(JSON.stringify({ scope: { workspace_id: "wsp_test_scope", project_id: "prj_test_scope" }, items: [], next_cursor: null }), { status: 200 });
      if (path.endsWith("/evaluations")) {
        const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
        expect(body.source_snapshot).toEqual(expect.objectContaining({ source_type: "output_version", source_id: "outv_output_1" }));
        expect(body.output_version_id).toBeUndefined();
        expect(body.asset_id).toBeUndefined();
        expect(body.pattern_version_id).toBeUndefined();
        const snapshot = { gallery_id: "gal_output_1", source_type: "output_version", source_id: "outv_output_1", checksum: "a".repeat(64), output_version_id: "outv_output_1", backing_asset_id: "ast_output_1" };
        return new Response(JSON.stringify({ evaluation_id: "eva_eval_1", source_type: "output_version", source_id: "outv_output_1", source_snapshot: snapshot, source_snapshots: [snapshot], decision: "Good" }), { status: 201 });
      }
      if (path.endsWith("/jobs/run_parent/reroll")) {
        const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
        expect(body.seed).toBe(77);
        expect(body.seed_only).toBe(true);
        return new Response(JSON.stringify({ child_run_id: "run_child_1", created_at: "2026-08-08T00:00:00Z" }), { status: 201 });
      }
      throw new Error(`unexpected route ${path}`);
    });
    const client = createHttpCoreApiClient({ ...scope, fetchImpl });
    await client.listJobsPage();
    await client.saveEvaluation({ jobId: "run_parent", decision: "good", notes: "clean", dimensions: { identity: 1, composition: 1, lighting: 1 }, favorite: false, winner: true, sourceSnapshot: { galleryId: "gal_output_1", sourceType: "output_version", sourceId: "outv_output_1", checksum: "a".repeat(64), outputVersionId: "outv_output_1", backingAssetId: "ast_output_1" } });
    await client.rerollJob("run_parent", 77);
    expect(paths[0]).toContain("/api/v1/jobs?workspace_id=wsp_test_scope&project_id=prj_test_scope");
  });

  it("omits a non-Gallery fallback id when evaluating a direct video output projection", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      if (String(input).endsWith("/evaluations")) {
        const body = JSON.parse(String(init?.body)) as { source_snapshot?: Record<string, unknown> };
        expect(body.source_snapshot).toMatchObject({ source_type: "output_version", source_id: "outv_video_eval_1", output_version_id: "outv_video_eval_1", backing_asset_id: "ast_video_eval_1" });
        expect(body.source_snapshot?.gallery_id).toBeUndefined();
        return new Response(JSON.stringify({ evaluation_id: "eva_video_eval_1", source_type: "output_version", source_id: "outv_video_eval_1", source_snapshot: { source_type: "output_version", source_id: "outv_video_eval_1", checksum: "a".repeat(64), output_version_id: "outv_video_eval_1", backing_asset_id: "ast_video_eval_1" }, decision: "Good" }), { status: 201 });
      }
      throw new Error(`unexpected route ${String(input)}`);
    });
    const client = createHttpCoreApiClient({ ...scope, fetchImpl });
    await client.saveEvaluation({ jobId: "vjob_video_eval_1", decision: "good", notes: "clean video", dimensions: { identity: 1, composition: 1, lighting: 1 }, favorite: false, winner: false, sourceSnapshot: { galleryId: "outv_video_eval_1", sourceType: "output_version", sourceId: "outv_video_eval_1", checksum: "a".repeat(64), outputVersionId: "outv_video_eval_1", backingAssetId: "ast_video_eval_1", mediaType: "video" } });
  });

  it("sends decision-only evaluation with empty dimensions and empty reason without invented scores", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (_input, init) => {
      const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
      expect(body.decision).toBe("Good");
      expect(body.reason).toBe("");
      expect(body.dimension).toEqual({});
      return new Response(JSON.stringify({ evaluation_id: "eva_decision_only", source_type: "output_version", source_id: "outv_decision_only", source_snapshot: { source_type: "output_version", source_id: "outv_decision_only", checksum: "a".repeat(64) }, decision: "Good" }), { status: 201 });
    });
    const client = createHttpCoreApiClient({ ...scope, fetchImpl });
    const saved = await client.saveEvaluation({ jobId: "run_decision_only", decision: "good", notes: "", dimensions: {}, favorite: false, winner: false, sourceSnapshot: { galleryId: "gal_decision_only", sourceType: "output_version", sourceId: "outv_decision_only", checksum: "a".repeat(64) } });
    expect(saved.dimensions).toEqual({});
  });

  it("hydrates current-scope Library assets with semantic media labels", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = String(input);
      if (path.includes("/api/v1/assets?")) return new Response(JSON.stringify({ items: [
        { asset_id: "ast_picture_1", content_url: "/api/v1/assets/ast_picture_1/content", kind: "image", mime_type: "image/png", state: "ready", filename: "portrait.png" },
        { asset_id: "ast_video_1", content_url: "/api/v1/assets/ast_video_1/content", kind: "video", mime_type: "video/mp4", state: "ready", filename: "motion.mp4", duration_ms: 1200 },
        { asset_id: "ast_audio_1", content_url: "/api/v1/assets/ast_audio_1/content", kind: "audio", mime_type: "audio/wav", state: "quarantined", filename: "room.wav" },
      ], next_cursor: null }), { status: 200 });
      throw new Error(`unexpected route ${path}`);
    });
    const client = createHttpCoreApiClient({ ...scope, fetchImpl });
    const assets = (await client.listAssetsPage()).items;
    expect(assets).toEqual(expect.arrayContaining([
      expect.objectContaining({ assetId: "ast_picture_1", mediaType: "picture", contentUrl: "/api/v1/assets/ast_picture_1/content" }),
      expect.objectContaining({ assetId: "ast_video_1", mediaType: "video", durationMs: 1200, contentUrl: "/api/v1/assets/ast_video_1/content" }),
    ]));
    expect(assets.some((asset) => asset.assetId === "ast_audio_1")).toBe(false);
  });

  it("maps only canonical same-origin output media routes from Job metadata", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ items: [
      { job_id: "run_video_safe", status: "succeeded", progress: 1, created_at: "2026-08-08T00:00:00Z", output_asset_ids: ["ast_video_safe"], output_asset_urls: ["/api/v1/assets/ast_video_safe/content"], output_kind: "video" },
      { job_id: "run_video_foreign", status: "succeeded", progress: 1, created_at: "2026-08-08T00:00:00Z", output_asset_ids: ["ast_video_foreign"], output_asset_urls: ["https://foreign.invalid/api/v1/assets/ast_video_foreign/content"], output_kind: "video" },
    ], next_cursor: null }), { status: 200 }));
    const client = createHttpCoreApiClient({ ...scope, fetchImpl });
    const jobs = (await client.listJobsPage()).items;
    expect(jobs[0].output?.assetRoute).toBe("/api/v1/assets/ast_video_safe/content");
    expect(jobs[1].output?.assetRoute).toBe("");
  });

  it("retains image-generation purpose on the shared Job projection", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ items: [
      { job_id: "run_image_purpose", status: "failed", progress: 0, created_at: "2026-08-10T00:00:00Z", purpose: "image_generation", output_kind: "image", error_code: "auto_mosaic_apply_failed" },
    ], next_cursor: null }), { status: 200 }));
    const client = createHttpCoreApiClient({ ...scope, fetchImpl });
    const jobs = (await client.listJobsPage()).items;
    expect(jobs[0]).toMatchObject({ id: "run_image_purpose", purpose: "image_generation", outputKind: "image", errorCode: "auto_mosaic_apply_failed" });
  });

  it("fails closed for verified render profiles without an immutable image binding", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify([
      { render_profile_id: "rpf_bound_profile", label: "Bound profile", workflow_version_id: "wfv_bound_profile", capability_ids: [], available: true, enabled: true, verification: "verified", image_model_selection_id: "ims_bound_profile", binding_checksum: "a".repeat(64) },
      { render_profile_id: "rpf_unbound_profile", label: "Unbound profile", workflow_version_id: "wfv_unbound_profile", capability_ids: [], available: true, enabled: true, verification: "verified", image_model_selection_id: null, binding_checksum: null },
    ]), { status: 200 }));
    const client = createHttpCoreApiClient({ ...scope, fetchImpl });
    const profiles = await client.listRenderProfiles!();
    expect(profiles[0]).toMatchObject({ value: "rpf_bound_profile", enabled: true, available: true, bound: true, imageModelSelectionId: "ims_bound_profile", bindingChecksum: "a".repeat(64) });
    expect(profiles[1]).toMatchObject({ value: "rpf_unbound_profile", enabled: false, available: false, bound: false, hint: "Unavailable until an immutable image execution binding is attached" });
  });

  it("一覧の大量mediaは同時6件までに抑え、一時的な502だけを再試行する", async () => {
    let active = 0; let peak = 0; const attempts = new Map<string, number>();
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const url = String(input); const count = (attempts.get(url) ?? 0) + 1; attempts.set(url, count);
      active += 1; peak = Math.max(peak, active);
      await new Promise((resolve) => setTimeout(resolve, 5));
      active -= 1;
      if (url.includes("ast_flaky") && count === 1) return new Response("", { status: 502 });
      if (url.includes("ast_missing")) return new Response("", { status: 404 });
      return new Response(new Uint8Array([1]), { status: 200, headers: { "Content-Type": "image/png" } });
    });
    const client = createHttpCoreApiClient({ ...scope, fetchImpl });
    const blobs = await Promise.all(Array.from({ length: 30 }, (_, index) => client.getAssetMedia!(`/api/v1/assets/ast_bulk_${index}/content`)));
    expect(blobs).toHaveLength(30);
    expect(peak).toBeLessThanOrEqual(6);
    expect((await client.getAssetMedia!("/api/v1/assets/ast_flaky/content")).size).toBe(1);
    await expect(client.getAssetMedia!("/api/v1/assets/ast_missing/content")).rejects.toMatchObject({ status: 404 });
    expect([...attempts.entries()].filter(([url]) => url.includes("ast_missing")).map(([, count]) => count)).toEqual([1]);
  });

  it("fetches protected video bytes with the memory token and rejects foreign routes", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (_input, init) => {
      expect(new Headers(init?.headers).get("Authorization")).toBe("Bearer memory-video-token");
      expect(init?.redirect).toBe("error");
      return new Response(new Uint8Array([0, 1, 2]), { status: 206, headers: { "Content-Type": "video/mp4", "Content-Range": "bytes 0-2/3" } });
    });
    const client = createHttpCoreApiClient({ ...scope, fetchImpl, getToken: () => "memory-video-token" });
    expect((await client.getAssetMedia!("/api/v1/assets/ast_video_safe/content")).size).toBe(3);
    await expect(client.getAssetMedia!("https://foreign.invalid/api/v1/assets/ast_video_safe/content")).rejects.toMatchObject({ status: 422 });
    expect(fetchImpl).toHaveBeenCalledTimes(1);
  });

  it("maps gallery derivatives and exposes cursor-aware job/asset pages", async () => {
    const paths: string[] = [];
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = String(input);
      paths.push(path);
      if (path.includes("/api/v1/jobs?")) return new Response(JSON.stringify({ items: [{ job_id: "run_page_1", status: "succeeded", progress: 1, created_at: "2026-08-08T00:00:00Z" }], next_cursor: "cur_jobs_1", has_more: true }), { status: 200 });
      if (path.includes("/api/v1/assets?")) return new Response(JSON.stringify({ items: [{ asset_id: "ast_page_1", content_url: "/api/v1/assets/ast_page_1/content", thumbnail_url: "/api/v1/assets/ast_page_1/thumbnail", poster_url: "/api/v1/assets/ast_page_1/poster", mime_type: "video/mp4", kind: "video", state: "ready", checksum: "a".repeat(64) }], next_cursor: "cur_assets_1", has_more: true }), { status: 200 });
      if (path.includes("/api/v1/gallery?")) return new Response(JSON.stringify({ items: [{ gallery_id: "gal_page_1", asset_id: "ast_page_1", content_url: "/api/v1/assets/ast_page_1/content", thumbnail_url: "/api/v1/assets/ast_page_1/thumbnail", poster_url: "/api/v1/assets/ast_page_1/poster", mime_type: "video/mp4", favorite: true, stage: "final", created_at: "2026-08-08T00:00:00Z" }], next_cursor: null, has_more: false }), { status: 200 });
      throw new Error(`unexpected route ${path}`);
    });
    const client = createHttpCoreApiClient({ ...scope, fetchImpl });
    const jobs = await client.listJobsPage!("cur_jobs_0");
    const assets = await client.listAssetsPage!("cur_assets_0");
    const gallery = await client.listGallery!("cur_gallery_0");
    expect(paths[0]).toContain("cursor=cur_jobs_0");
    expect(paths[1]).toContain("cursor=cur_assets_0");
    expect(paths[2]).toContain("cursor=cur_gallery_0");
    expect(jobs.nextCursor).toBe("cur_jobs_1");
    expect(assets.items[0]).toMatchObject({ mediaType: "video", thumbnailUrl: "/api/v1/assets/ast_page_1/thumbnail", posterUrl: "/api/v1/assets/ast_page_1/poster" });
    expect(gallery.items[0]).toMatchObject({ workspaceId: "wsp_test_scope", projectId: "prj_test_scope", contentUrl: "/api/v1/assets/ast_page_1/content", thumbnailUrl: "/api/v1/assets/ast_page_1/thumbnail", posterUrl: "/api/v1/assets/ast_page_1/poster", mediaType: "video" });
  });

  it("sends typed winner metadata and maps the full Evaluation projection losslessly", async () => {
    const comparisonChecksum = "d".repeat(64);
    const winnerSnapshot = { gallery_id: "gal_winner_1", source_type: "output_version", source_id: "outv_winner_1", checksum: "e".repeat(64), backing_asset_id: "ast_winner_1", stage: "final", stage_id: "stg_winner_1" };
    const fetchImpl = vi.fn<typeof fetch>(async (_input, init) => {
      const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
      expect(body.gallery_id).toBe("gal_winner_1");
      expect(body.winner).toEqual({ source_type: "gallery", source_id: "gal_winner_1" });
      expect(body.decision).toBe("Good");
      expect(body.notes).toBe("clean silhouette");
      expect(body.reason).toBe("clear subject");
      expect(body.score).toBe(0.91);
      expect(body.dimensions).toEqual({ identity: 0.9, composition: 0.8, lighting: 0.7 });
      expect(body.tags).toEqual(["portrait", "clean"]);
      return new Response(JSON.stringify({
        compare_id: "cmpr_winner_1",
        gallery_ids: ["gal_winner_1", "gal_winner_2"],
        source_snapshots: [winnerSnapshot, { ...winnerSnapshot, gallery_id: "gal_winner_2", source_id: "outv_winner_2" }],
        comparison_checksum: comparisonChecksum,
        winner_gallery_id: "gal_winner_1",
        winner_source_snapshot: winnerSnapshot,
        receipt_id: "cwr_winner_1",
        decision_sequence: 2,
        evaluation: {
          evaluation_id: "eva_winner_1",
          source_type: "output_version",
          source_id: "outv_winner_1",
          source_checksum: "e".repeat(64),
          source_snapshot: winnerSnapshot,
          source_snapshots: [winnerSnapshot, { ...winnerSnapshot, gallery_id: "gal_winner_2", source_id: "outv_winner_2" }],
          compare_id: "cmpr_winner_1",
          comparison_checksum: comparisonChecksum,
          expected_comparison_checksum: comparisonChecksum,
          winner_gallery_id: "gal_winner_1",
          receipt_id: "cwr_winner_1",
          stage: "final",
          stage_id: "stg_winner_1",
          decision: "Good",
          score: 0.91,
          reason: "clear subject",
          notes: "clean silhouette",
          dimensions: { identity: 0.9, composition: 0.8, lighting: 0.7 },
          dimension: { identity: 0.9, composition: 0.8, lighting: 0.7 },
          tags: ["portrait", "clean"],
          evaluator: "usr_evaluator_1",
          winner: true,
          immutable: true,
          created_at: "2026-09-02T00:00:00Z",
        },
        created_at: "2026-09-02T00:00:00Z",
      }), { status: 200 });
    });
    const client = createHttpCoreApiClient({ ...scope, fetchImpl });
    const result = await client.saveCompareWinner!("cmpr_winner_1", {
      galleryId: "gal_winner_1",
      winner: { sourceType: "gallery", sourceId: "gal_winner_1" },
      expectedComparisonChecksum: comparisonChecksum,
      idempotencyKey: "winner-idempotency-1",
      decision: "good",
      score: 0.91,
      reason: "clear subject",
      notes: "clean silhouette",
      dimensions: { identity: 0.9, composition: 0.8, lighting: 0.7 },
      tags: ["portrait", "clean"],
    });
    expect(result.evaluation).toMatchObject({
      evaluationId: "eva_winner_1",
      decision: "good",
      transportDecision: "Good",
      notes: "clean silhouette",
      reason: "clear subject",
      score: 0.91,
      sourceType: "output_version",
      sourceId: "outv_winner_1",
      compareId: "cmpr_winner_1",
      receiptId: "cwr_winner_1",
      evaluator: "usr_evaluator_1",
      winner: true,
    });
    expect(result.evaluation?.sourceSnapshots).toHaveLength(2);
    expect(result.decisionSequence).toBe(2);
  });
});

describe("Fake Core Compare idempotency", () => {
  it("replays Compare creates by key and rejects reordered membership", async () => {
    const client = createFakeCoreApiClient();
    const payload = { galleryIds: ["gal_fake_a", "gal_fake_b"], groupBy: "pattern" as const, idempotencyKey: "compare-create-key-1" };
    const first = await client.createCompare!(payload);
    const replay = await client.createCompare!(payload);
    expect(replay.compareId).toBe(first.compareId);
    await expect(client.createCompare!({ ...payload, galleryIds: ["gal_fake_b", "gal_fake_a"] })).rejects.toThrow(/idempotency/i);
  });

  it("replays winner metadata by key and allocates a new receipt for a new key", async () => {
    const client = createFakeCoreApiClient();
    const compare = await client.createCompare!({ galleryIds: ["gal_fake_a", "gal_fake_b"], idempotencyKey: "compare-create-key-2" });
    const base = {
      galleryId: "gal_fake_a",
      expectedComparisonChecksum: compare.comparisonChecksum,
      decision: "good" as const,
      notes: "stable silhouette",
      reason: "clear subject",
      dimensions: { identity: 0.9, composition: 0.8, lighting: 0.7 },
    };
    const first = await client.saveCompareWinner!(compare.compareId, { ...base, idempotencyKey: "winner-key-1" });
    const replay = await client.saveCompareWinner!(compare.compareId, { ...base, idempotencyKey: "winner-key-1" });
    expect(replay.receiptId).toBe(first.receiptId);
    expect(replay.evaluationId).toBe(first.evaluationId);
    expect(replay.decisionSequence).toBe(first.decisionSequence);
    const second = await client.saveCompareWinner!(compare.compareId, { ...base, notes: "second review", idempotencyKey: "winner-key-2" });
    expect(second.receiptId).not.toBe(first.receiptId);
    expect(second.evaluationId).not.toBe(first.evaluationId);
    expect(second.decisionSequence).toBe((first.decisionSequence ?? 0) + 1);
    await expect(client.saveCompareWinner!(compare.compareId, { ...base, notes: "changed", idempotencyKey: "winner-key-1" })).rejects.toThrow(/idempotency/i);
  });
});
