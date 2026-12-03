import { describe, expect, it, vi } from "vitest";
import { createFakeVideoApiClient, createHttpVideoApiClient } from "./videoClient";
import type { VideoPlanInput, VideoReusePlanInput } from "./videoTypes";

const input: VideoPlanInput = {
  source: "manual",
  prompt: "A slow dolly through a quiet room",
  workflow: "wfs_general",
  workflowVersion: "wfv_general_1",
  renderProfile: "profile_general",
  model: "model_general",
  generationModel: "model_general",
  settings: { durationMs: 5000, fps: 24, width: 1280, height: 720, codec: "h264", audio: false, seed: 7, variation: .2, strength: .6, denoise: .3, stageValues: {} },
  bindings: [{ role: "reference_picture", label: "Room reference", mediaKind: "picture", mimeType: "image/png", assetId: "ast_scoped", sourceType: "asset", sourceChecksum: "a".repeat(64) }],
};

describe("video HTTP adapter", () => {
  it("resolves the server-owned poster Asset and video identity from a completed receipt", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({ video_job_id: "vjob_complete", status: "succeeded", outputs: [{ asset_id: "ast_video", output_version_id: "outv_video", content_url: "/api/v1/assets/ast_video/content", poster: { enabled: true, asset_id: "ast_poster" }, checksum: "a".repeat(64) }] })));
    const client = createHttpVideoApiClient({ fetchImpl: fetchImpl as unknown as typeof fetch });
    const job = await client.getJob("vjob_complete");
    expect(job.output).toMatchObject({ assetId: "ast_video", outputVersionId: "outv_video", posterRoute: "/api/v1/assets/ast_poster/content" });
  });

  it("uses canonical typed video routes and keeps workflow selection nested", async () => {
    const calls: Array<{ path: string; init?: RequestInit }> = [];
    const fetchImpl = vi.fn(async (url: string, init?: RequestInit) => {
      calls.push({ path: url, init });
      if (url.endsWith("/session")) return new Response(JSON.stringify({ scope: { workspace_id: "wsp_scope_12345678", project_id: "prj_scope_12345678" } }), { status: 200 });
      if (url.endsWith("/capabilities")) return new Response(JSON.stringify({ capabilities: [{ video_capability_id: "vcap_1", name: "text_to_video", label: "General video", kind: "workflow", enabled: true, verification: "verified" }], server_time: "2026-08-08T00:00:00Z" }), { status: 200 });
      if (url.endsWith("/profiles")) return new Response(JSON.stringify({ items: [] }), { status: 200 });
      if (url.endsWith("/plans/manual")) return new Response(JSON.stringify({ video_plan_id: "vpl_1", mode: "manual", status: "draft", purpose: "video_prompt", prompt: input.prompt, workflow_selection: { workflow_selector_id: "wfs_general", workflow_version_id: "wfv_general_1", render_profile_id: "profile_general", generation_model_id: "model_general", stage_settings: [], named_parameters: [] }, asset_bindings: [], media_settings: { duration_ms: 5000, fps: 24, codec: "h264", audio: { enabled: false }, poster: { enabled: true, mode: "first_frame" } }, created_at: "2026-08-08T00:00:00Z", updated_at: "2026-08-08T00:00:00Z" }), { status: 201 });
      throw new Error(`unexpected ${url}`);
    });
    const client = createHttpVideoApiClient({ baseUrl: "http://studio.test", fetchImpl: fetchImpl as unknown as typeof fetch });
    const capabilities = await client.getCapabilities();
    expect(capabilities.capabilities[0]?.key).toBe("vcap_1");
    expect(capabilities.capabilities[0]?.verification).toBe("verified");
    const manualPlan = await client.createManualPlan(input);
    const body = JSON.parse(String(calls.at(-1)?.init?.body));
    expect(body.purpose).toBe("video_prompt");
    expect(body.mode).toBe("manual");
    expect(body.workflow_selection).toMatchObject({ workflow_selector_id: "wfs_general", workflow_version_id: "wfv_general_1", render_profile_id: "profile_general", generation_model_id: "model_general", verified: true });
    expect(body.workflow_selection.named_parameters).toEqual(expect.arrayContaining([{ name: "seed", value: 7 }, { name: "strength", value: .6 }, { name: "denoise", value: .3 }, { name: "duration_ms", value: 5000 }]));
    expect(body.version_refs).toBeNull();
    expect(manualPlan.promptProvenance).toBeNull();
    expect(body.asset_bindings[0]).toMatchObject({ source_type: "asset", source_id: "ast_scoped", source_checksum: "a".repeat(64), media_type: "image", role: "reference_picture" });
    expect(body).not.toHaveProperty("graph");
    expect(body).not.toHaveProperty("path");
  });

  it("manual と natural の両方で素材 binding を送信する", async () => {
    const payloads: Record<string, unknown>[] = [];
    const fetchImpl = vi.fn(async (_url: string, init?: RequestInit) => {
      payloads.push(JSON.parse(String(init?.body)));
      return new Response(JSON.stringify({ video_plan_id: "vpl_material", video_job_id: "vjob_material", status: "queued" }), { status: 201 });
    });
    const client = createHttpVideoApiClient({ workspaceId: "wsp_scope_12345678", projectId: "prj_scope_12345678", fetchImpl: fetchImpl as unknown as typeof fetch });
    const binding = { handle: "ミナ", component_id: "vpc_mina", component_revision_id: "vpcr_mina", checksum: "a".repeat(64) };
    await client.createManualPlan({ ...input, prompt: "@ミナ", materialBindings: [binding] });
    await client.createNaturalPlan({ ...input, source: "natural", request: "@ミナ が歩く", materialBindings: [binding] });
    expect(payloads.map((payload) => payload.material_bindings)).toEqual([[binding], [binding]]);
    expect(payloads[0].prompt).toBe("@ミナ");
    expect(payloads[1].natural_request).toBe("@ミナ が歩く");
  });

  it("keeps an immutable OutputVersion binding canonical through create and reuse", async () => {
    const checksum = "f".repeat(64);
    const response = { video_plan_id: "vpl_output_pin", mode: "manual", status: "draft", prompt: input.prompt, asset_bindings: [{ source_type: "output_version", source_id: "outv_video_source", source_checksum: checksum, role: "first_frame", label: "<Picture 1>", media_type: "image" }], workflow_selection: { workflow_selector_id: "wfs_general", workflow_version_id: "wfv_general_1", render_profile_id: "profile_general", generation_model_id: "model_general", stage_settings: [], named_parameters: [] }, media_settings: { duration_ms: 5000, fps: 24, codec: "h264", audio: { enabled: false }, poster: { enabled: true, mode: "first_frame" } }, created_at: "2026-08-08T00:00:00Z", updated_at: "2026-08-08T00:00:00Z" };
    let payloads: Record<string, unknown>[] = [];
    const fetchImpl = vi.fn(async (url: string, init?: RequestInit) => {
      if (url.endsWith("/plans/manual") || url.endsWith("/plans/vpl_output_pin/reuse")) {
        payloads.push(JSON.parse(String(init?.body)));
        return new Response(JSON.stringify(response), { status: 201 });
      }
      throw new Error(`unexpected ${url}`);
    });
    const client = createHttpVideoApiClient({ workspaceId: "wsp_scope_12345678", projectId: "prj_scope_12345678", fetchImpl: fetchImpl as unknown as typeof fetch });
    const outputBinding = { role: "first_frame" as const, label: "Immutable source", mediaKind: "picture" as const, mimeType: "image/png", sourceType: "output_version" as const, sourceId: "outv_video_source", outputVersionId: "outv_video_source", sourceChecksum: checksum };
    const created = await client.createManualPlan({ ...input, bindings: [outputBinding] });
    expect(payloads[0]?.asset_bindings).toEqual([expect.objectContaining({ source_type: "output_version", source_id: "outv_video_source", source_checksum: checksum, role: "first_frame" })]);
    expect(created.bindings[0]).toMatchObject({ sourceType: "output_version", sourceId: "outv_video_source", outputVersionId: "outv_video_source" });
    const reused = await client.reusePlan("vpl_output_pin", { sourcePromptRevisionId: "prv_video_00000001", expectedSourcePlanChecksum: "d".repeat(64), expectedSourceRevisionChecksum: "e".repeat(64), naturalRequest: "Reuse source", provider: "llp_video_00000001", model: "lmd_video_00000001", workflow: input.workflow, settings: input.settings, bindings: [outputBinding], versionRefs: { system_instruction: { system_instruction_version_id: "siv_video01", version: 1, checksum: "a".repeat(64) }, few_shot_set: { few_shot_set_version_id: "fsv_video01", version: 1, checksum: "b".repeat(64) }, output_format: { output_format_version_id: "ofv_video01", version: 1, checksum: "c".repeat(64), purpose: "video_prompt" } } });
    expect(payloads[1]?.asset_bindings).toEqual([expect.objectContaining({ source_type: "output_version", source_id: "outv_video_source", source_checksum: checksum, role: "first_frame" })]);
    expect(reused.bindings[0]).toMatchObject({ sourceType: "output_version", sourceId: "outv_video_source", outputVersionId: "outv_video_source" });
  });

  it("maps typed natural prompt provenance without exposing opaque lineage ids", async () => {
    const fetchImpl = vi.fn(async (url: string) => {
      if (url.endsWith("/plans/vpl_provenance")) return new Response(JSON.stringify({ video_plan_id: "vpl_provenance", mode: "natural", status: "draft", natural_request: "A calm tracking shot", prompt: "A calm tracking shot with stable temporal composition", prompt_provenance: { source: "generated", prompt_generation_job_id: "pgj_provenance", prompt_draft_id: "pdr_provenance", prompt_revision_id: "prv_provenance", parent_prompt_revision_id: null, input_checksum: "a".repeat(64), output_checksum: "b".repeat(64), provider_id: "llp_provenance", model_id: "lmd_provenance", raw_output_ref: { source_type: "prompt_revision", source_id: "prv_provenance", checksum: "b".repeat(64) }, context_asset_ids: ["ast_provenance"], context_output_version_ids: ["outv_provenance"], context_refs: [{ source_type: "asset", source_id: "ast_provenance", role: "reference" }] }, workflow_selection: { workflow_selector_id: "wfs_general", workflow_version_id: "wfv_general_1", render_profile_id: "profile_general", generation_model_id: "model_general", stage_settings: [], named_parameters: [] }, asset_bindings: [], media_settings: { duration_ms: 5000, fps: 24, codec: "h264", audio: { enabled: false }, poster: { enabled: true, mode: "first_frame" } }, created_at: "2026-08-08T00:00:00Z", updated_at: "2026-08-08T00:00:00Z" }), { status: 200 });
      throw new Error(`unexpected ${url}`);
    });
    const client = createHttpVideoApiClient({ workspaceId: "wsp_scope_12345678", projectId: "prj_scope_12345678", fetchImpl: fetchImpl as unknown as typeof fetch });
    const plan = await client.getPlan("vpl_provenance");
    expect(plan.promptProvenance).toMatchObject({ source: "generated", inputChecksum: "a".repeat(64), outputChecksum: "b".repeat(64), contextAssetIds: ["ast_provenance"], contextOutputVersionIds: ["outv_provenance"], contextRefs: [{ sourceType: "asset", role: "reference" }] });
  });

  it("projects FeiHou numbered media roles and sends cinematic controls", async () => {
    let payload: { workflow_selection: { named_parameters: unknown[] }; asset_bindings: Array<{ label: string }> } = { workflow_selection: { named_parameters: [] }, asset_bindings: [] };
    const fetchImpl = vi.fn(async (url: string, init?: RequestInit) => {
      if (url.endsWith("/profiles")) return new Response(JSON.stringify({ items: [{ video_profile_id: "vpf_feihou", label: "FeiHou", feihou: true, feihou_model: "v0.6-int8-convrot-v2", feihou_inline_refmod_available: true, feihou_sampler_options: ["euler", "res_multistep"], feihou_scheduler_options: ["beta", "simple"], verification: "verified", enabled: true, supported_binding_roles: ["reference_picture_1", "reference_picture_2", "reference_video_1"] }] }));
      if (url.endsWith("/plans/manual")) { payload = JSON.parse(String(init?.body)); return new Response(JSON.stringify({ video_plan_id: "vpl_feihou", prompt: input.prompt, workflow_selection: {}, asset_bindings: [], media_settings: {} })); }
      throw new Error(`unexpected ${url}`);
    });
    const client = createHttpVideoApiClient({ workspaceId: "wsp_scope_12345678", projectId: "prj_scope_12345678", fetchImpl: fetchImpl as unknown as typeof fetch });
    const [profile] = await client.listProfiles();
    expect(profile.feihou).toBe(true);
    expect(profile.feihouModel).toBe("v0.6-int8-convrot-v2");
    expect(profile.feihouInlineRefmodAvailable).toBe(true);
    expect(profile.feihouSamplerOptions).toEqual(["euler", "res_multistep"]);
    expect(profile.feihouSchedulerOptions).toEqual(["beta", "simple"]);
    expect(profile.inputRoles).toEqual(expect.arrayContaining([expect.objectContaining({ role: "reference_picture_2", media: "picture" }), expect.objectContaining({ role: "reference_video_1", media: "video" })]));
    await client.createManualPlan({ ...input, feihou: true, namedParameters: [{ name: "steps", value: 8 }, { name: "split_step", value: 4 }, { name: "upscale_by", value: 2 }, { name: "inline_refmod", value: true }], bindings: [{ ...input.bindings[0], role: "reference_picture_2" }, { ...input.bindings[0], role: "reference_video_1", mediaKind: "video", mimeType: "video/mp4" }] });
    expect(payload.workflow_selection.named_parameters).toEqual(expect.arrayContaining([{ name: "steps", value: 8 }, { name: "split_step", value: 4 }, { name: "upscale_by", value: 2 }, { name: "inline_refmod", value: true }]));
    expect(payload.asset_bindings.map((item: { label: string }) => item.label)).toEqual(["<Picture 2>", "<Video 1>"]);
  });

  it("maps and pins the safe saved RefMod catalog", async () => {
    let payload: any;
    const pin = { refmod_id: "h3refmod_saved", revision: 2, sha256: "e".repeat(64), source_checksum: "a".repeat(64) };
    const fetchImpl = vi.fn(async (url: RequestInfo | URL, init?: RequestInit) => {
      if (String(url).endsWith("/refmods")) return new Response(JSON.stringify({ refmods: [{ ...pin, source_asset_id: "ast_source", label: "Character", variant: "compressed" }] }));
      payload = JSON.parse(String(init?.body)); return new Response(JSON.stringify({ video_plan_id: "vpl_saved", mode: "manual", workflow_selection: payload.workflow_selection, media_settings: { duration_ms: 12000, fps: 24 }, asset_bindings: [] }));
    });
    const client = createHttpVideoApiClient({ fetchImpl, workspaceId: "wsp_test", projectId: "prj_test" });
    const [item] = await client.listSavedRefmods!();
    expect(item).toMatchObject({ refmodId: pin.refmod_id, sourceAssetId: "ast_source", label: "Character" });
    const plan = await client.createManualPlan({ ...input, feihou: true, savedRefmod: item });
    expect(payload.workflow_selection.saved_refmod).toEqual(pin);
    expect(plan.settings.stageValues).toMatchObject({ "feihou.saved_refmod_id": pin.refmod_id, "feihou.saved_refmod_revision": 2, "feihou.saved_refmod_sha256": pin.sha256, "feihou.saved_refmod_source_checksum": pin.source_checksum });
  });
  it("sends the exact immutable pin when sharing with CineGraph", async () => {
    const connection = "cnx_connection_123", pin = { refmodId: "h3refmod_saved", revision: 2, sha256: "e".repeat(64), sourceChecksum: "a".repeat(64) };
    const wire = { refmod_id: pin.refmodId, revision: pin.revision, sha256: pin.sha256, source_checksum: pin.sourceChecksum };
    const fetchImpl = vi.fn(async (_url: RequestInfo | URL, init?: RequestInit) => { expect(JSON.parse(String(init?.body))).toEqual({ connection_id: connection, saved_refmod: wire }); return new Response(JSON.stringify({ connection_id: connection, ...wire, variant: "full", label: "Character" })); });
    const client = createHttpVideoApiClient({ fetchImpl, workspaceId: "wsp_test", projectId: "prj_test" });
    expect(await client.shareSavedRefmod!(connection, pin)).toEqual({ connection_id: connection, ...wire, variant: "full", label: "Character" });
  });
  it("rejects malformed share connection identifiers", async () => {
    const pin = { refmodId: "h3refmod_saved", revision: 2, sha256: "e".repeat(64), sourceChecksum: "a".repeat(64) };
    const fetchImpl = vi.fn(async (url: RequestInfo | URL) => String(url).endsWith("share-connections")
      ? new Response(JSON.stringify({ connections: [{ connection_id: "cnx_valid_123", label: "Valid" }, { connection_id: "bad", label: "Invalid" }] }))
      : new Response(JSON.stringify({ connection_id: "bad", refmod_id: pin.refmodId, revision: pin.revision, sha256: pin.sha256, source_checksum: pin.sourceChecksum, variant: "full", label: "Character" })));
    const client = createHttpVideoApiClient({ fetchImpl, workspaceId: "wsp_test", projectId: "prj_test" });
    expect(await client.listRefmodShareConnections!()).toEqual([{ connectionId: "cnx_valid_123", label: "Valid" }]);
    await expect(client.shareSavedRefmod!(undefined, pin)).rejects.toThrow("Invalid RefMod handoff response");
  });
  it("restores FeiHou sampling and inline RefMod from a saved plan", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({ video_plan_id: "vpl_feihou", mode: "manual", status: "draft", prompt: "shot", workflow_selection: { named_parameters: [{ name: "steps", value: 12 }, { name: "split_step", value: 5 }, { name: "sampler", value: "euler" }, { name: "scheduler", value: "beta" }, { name: "upscale_by", value: 2 }, { name: "inline_refmod", value: true }] }, asset_bindings: [], media_settings: { duration_ms: 12000, fps: 24 } })));
    const plan = await createHttpVideoApiClient({ fetchImpl: fetchImpl as unknown as typeof fetch }).getPlan("vpl_feihou");
    expect(plan.settings.stageValues).toMatchObject({ "feihou.steps": 12, "feihou.split_step": 5, "feihou.sampler": "euler", "feihou.scheduler": "beta", "feihou.upscale_by": 2, "feihou.inline_refmod": true });
  });

  it("maps exact native H3 I2VA profile evidence and defaults", async () => {
    const fetchImpl = vi.fn(async (url: string) => {
      if (url.endsWith("/profiles")) return new Response(JSON.stringify({ items: [{ video_profile_id: "vpf_h3_i2va_20260906", label: "MiniMax H3 I2VA", purpose: "video_prompt", workflow_selector_id: "wsl_h3_i2va_20260906", workflow_version_id: "wfv_FZo_Q14eFtbCXL8K9qwy8aYv", render_profile_id: "rpf_Q-eMGRuoDDhTMGWj7jyglO2_", generation_model_ids: ["gmd_h3_t2va_20260906"], adapter_ids: ["wad_h3_native_20260906"], supported_binding_roles: ["first_frame"], native_h3: true, mode: "I2VA", capability_ids: ["vcap_h3_i2va_20260906_01"], defaults: { frame_count: 121, width: 1024, height: 1024, fps: 24, duration_ms: 5000, codec: "h264", audio: true }, verification: "verified", enabled: true }] }), { status: 200 });
      throw new Error(`unexpected ${url}`);
    });
    const client = createHttpVideoApiClient({ baseUrl: "http://studio.test", fetchImpl: fetchImpl as unknown as typeof fetch });
    const profiles = await client.listProfiles();
    expect(profiles[0]).toMatchObject({ value: "vpf_h3_i2va_20260906", mode: "I2VA", nativeH3: true, capabilityIds: ["vcap_h3_i2va_20260906_01"], supportedBindingRoles: ["first_frame"], defaults: { frame_count: 121, width: 1024, height: 1024, duration_ms: 5000 } });
  });

  it("sends immutable system/few-shot/output refs for natural plans", async () => {
    let payload: Record<string, unknown> | undefined;
    const fetchImpl = vi.fn(async (url: string, init?: RequestInit) => {
      if (url.endsWith("/plans/natural")) { payload = JSON.parse(String(init?.body)); return new Response(JSON.stringify({ video_job_id: "vjob_1", status: "queued", video_plan_id: null }), { status: 202 }); }
      return new Response(JSON.stringify({}), { status: 200 });
    });
    const client = createHttpVideoApiClient({ workspaceId: "wsp_scope_12345678", projectId: "prj_scope_12345678", fetchImpl: fetchImpl as unknown as typeof fetch });
    await client.createNaturalPlan({ ...input, source: "natural", request: "A slow dolly", prompt: "Existing current typed prompt", versionRefs: { system_instruction: { system_instruction_version_id: "siv_video01", version: 1, checksum: "a".repeat(64) }, few_shot_set: { few_shot_set_version_id: "fsv_video01", version: 1, checksum: "b".repeat(64) }, output_format: { output_format_version_id: "ofv_video01", version: 1, checksum: "c".repeat(64), purpose: "video_prompt" } } });
    expect(payload?.version_refs).toMatchObject({ system_instruction: { system_instruction_version_id: "siv_video01" }, few_shot_set: { few_shot_set_version_id: "fsv_video01" }, output_format: { purpose: "video_prompt" } });
    expect(payload).not.toHaveProperty("prompt");
  });

  it("reuses a prompt revision through the dedicated video route with optimistic checksums", async () => {
    let payload: Record<string, unknown> | undefined;
    const fetchImpl = vi.fn(async (url: string, init?: RequestInit) => {
      if (url.endsWith("/plans/vpl_source/reuse")) {
        payload = JSON.parse(String(init?.body));
        return new Response(JSON.stringify({ video_plan_id: "vpl_reused", mode: "natural", status: "draft", natural_request: "Reuse this camera movement", prompt: "Reused typed prompt", provider_id: "llp_video_00000001", model_id: "lmd_video_00000001", plan_checksum: "c".repeat(64), prompt_provenance: { source: "reused", prompt_generation_job_id: "pgj_video_00000001", prompt_draft_id: "pdr_video_00000001", prompt_revision_id: "prv_video_00000002", parent_prompt_revision_id: "prv_video_00000001", input_checksum: "a".repeat(64), output_checksum: "b".repeat(64), provider_id: "llp_video_00000001", model_id: "lmd_video_00000001", raw_output_ref: null, context_asset_ids: [], context_output_version_ids: [], context_refs: [] }, workflow_selection: { workflow_selector_id: "wfs_general", workflow_version_id: "wfv_general_1", render_profile_id: "profile_general", generation_model_id: "gmd_video_00000001", stage_settings: [], named_parameters: [] }, asset_bindings: [], media_settings: { duration_ms: 5000, fps: 24, codec: "h264", audio: { enabled: false }, poster: { enabled: true, mode: "first_frame" } }, created_at: "2026-08-08T00:00:00Z", updated_at: "2026-08-08T00:00:00Z" }), { status: 201 });
      }
      throw new Error(`unexpected ${url}`);
    });
    const client = createHttpVideoApiClient({ workspaceId: "wsp_scope_12345678", projectId: "prj_scope_12345678", fetchImpl: fetchImpl as unknown as typeof fetch });
    const reuse: VideoReusePlanInput = {
      sourcePromptRevisionId: "prv_video_00000001",
      expectedSourcePlanChecksum: "d".repeat(64),
      expectedSourceRevisionChecksum: "e".repeat(64),
      naturalRequest: "Reuse this camera movement",
      provider: "llp_video_00000001",
      model: "lmd_video_00000001",
      generationModel: "gmd_video_00000001",
      workflow: "wfs_general",
      workflowVersion: "wfv_general_1",
      renderProfile: "profile_general",
      settings: input.settings,
      bindings: input.bindings,
      versionRefs: { system_instruction: { system_instruction_version_id: "siv_video01", version: 1, checksum: "a".repeat(64) }, few_shot_set: { few_shot_set_version_id: "fsv_video01", version: 1, checksum: "b".repeat(64) }, output_format: { output_format_version_id: "ofv_video01", version: 1, checksum: "c".repeat(64), purpose: "video_prompt" } },
    };
    const reused = await client.reusePlan("vpl_source", reuse);
    expect(reused.promptProvenance?.source).toBe("reused");
    expect(reused.promptProvenance?.parentPromptRevisionId).toBe("prv_video_00000001");
    expect(payload).toMatchObject({ purpose: "video_prompt", source_prompt_revision_id: "prv_video_00000001", expected_source_plan_checksum: "d".repeat(64), expected_source_revision_checksum: "e".repeat(64), natural_request: "Reuse this camera movement", provider_id: "llp_video_00000001", model_id: "lmd_video_00000001", workflow_selection: { generation_model_id: "gmd_video_00000001", verified: true } });
    expect(payload).not.toHaveProperty("mode");
    expect(payload).not.toHaveProperty("prompt");
  });

  it("merges purpose-specific assistant capability evidence and normalizes durable progress", async () => {
    const fetchImpl = vi.fn(async (url: string) => {
      if (url.endsWith("/video/capabilities")) return new Response(JSON.stringify({ capabilities: [], server_time: "2026-08-08T00:00:00Z" }), { status: 200 });
      if (url.endsWith("/assistant/capabilities")) return new Response(JSON.stringify({ providers: [{ provider_id: "llp_fake_local", label: "Fake local provider", kind: "fake", enabled: true, server_issued: true, evidence: { verification: "fake", source: "test" }, version_refs: [{ purpose: "video_prompt", system_instruction: { system_instruction_version_id: "siv_video01", version: 1, checksum: "a".repeat(64) }, few_shot_set: { few_shot_set_version_id: "fsv_video01", version: 2, checksum: "b".repeat(64) }, output_format: { output_format_version_id: "ofv_video01", version: 3, checksum: "c".repeat(64), purpose: "video_prompt" } }], models: [{ model_id: "lmd_fake_local", label: "Fake local video model", enabled: true, server_issued: true, verification: "fake" }] }] }), { status: 200 });
      if (url.includes("/video/jobs/")) return new Response(JSON.stringify({ video_job_id: "vjob_progress", status: "running", progress: 0.55, attempt: 1, outputs: [{ video_output_id: "vout_12345678", asset_id: "ast_video", output_version_id: "outv_12345678", run_id: "run_12345678", manifest_id: "mft_12345678", checksum: "d".repeat(64), mime_type: "video/mp4", content_url: "/api/v1/assets/ast_video/content", duration_ms: 4200, fps: 30, codec: "h264", audio: { enabled: true }, poster: { enabled: true, mode: "timestamp", timestamp_ms: 900, asset_id: null, source_checksum: null }, lineage: { video_plan_id: "vpl_12345678", video_application_id: "vapp_12345678", source_asset_ids: ["ast_source"], source_output_version_ids: ["outv_source"], parent_output_version_id: null }, immutable: true }] }), { status: 200 });
      throw new Error(`unexpected ${url}`);
    });
    const client = createHttpVideoApiClient({ baseUrl: "http://studio.test", fetchImpl: fetchImpl as unknown as typeof fetch });
    const capabilities = await client.getCapabilities();
    expect(capabilities.capabilities.some((item) => item.providerId === "llp_fake_local" && item.verification === "fake")).toBe(true);
    expect(capabilities.models[0]).toMatchObject({ value: "lmd_fake_local", label: "Fake local video model", verification: "fake" });
    expect(capabilities.versionRefs?.output_format.version).toBe(3);
    const job = await client.getJob("vjob_progress");
    expect(job.progress).toBe(55);
    expect(job.output).toMatchObject({ posterEnabled: true, posterMode: "timestamp", posterTimestampMs: 900, durationMs: 4200, fps: 30, hasAudio: true });
    expect(job.output?.lineage).toEqual(expect.objectContaining({ sourceAssetIds: ["ast_source"], sourceOutputVersionIds: ["outv_source"], parentOutputVersionId: null }));
  });
});

describe("fake video adapter", () => {
  it("keeps fake evidence explicit through plan, preview, application, and output", async () => {
    const api = createFakeVideoApiClient();
    const capabilities = await api.getCapabilities();
    expect(capabilities.capabilities.every((item) => item.verification === "fake")).toBe(true);
    const plan = await api.createManualPlan(input);
    expect(plan.verification).toBe("fake");
    const preview = await api.previewPlan(plan.id);
    const application = await api.applyPreview(preview.id, { expectedPreviewChecksum: preview.previewChecksum });
    expect(application.status).toBe("awaiting_confirmation");
    const confirmed = await api.confirmApplication(application.id, { proposalChecksum: application.proposalChecksum });
    expect(confirmed.status).toBe("succeeded");
    const jobs = await api.listJobs();
    expect(jobs[0]?.provenance).toContain("Local simulation only");
  });

  it("reuses fake natural prompt history while retaining parent lineage", async () => {
    const api = createFakeVideoApiClient();
    const generated = await api.createNaturalPlan({ ...input, source: "natural", request: "A slow orbit", prompt: "", provider: "llp_fake_video_00000001", model: "lmd_fake_video_00000001", generationModel: "gmd_fake_video_00000001" });
    const source = await api.getPlan(generated.planId!);
    expect(source.promptProvenance?.source).toBe("generated");
    const reused = await api.reusePlan(source.id, { sourcePromptRevisionId: source.promptProvenance!.promptRevisionId, expectedSourcePlanChecksum: source.planChecksum!, expectedSourceRevisionChecksum: source.promptProvenance!.outputChecksum, naturalRequest: "Reuse the orbit", provider: "llp_fake_video_00000001", model: "lmd_fake_video_00000001", generationModel: "gmd_fake_video_00000001", workflow: source.workflow, settings: source.settings, bindings: source.bindings, versionRefs: { system_instruction: { system_instruction_version_id: "siv_video_fake01", version: 1, checksum: "a".repeat(64) }, few_shot_set: { few_shot_set_version_id: "fsv_video_fake01", version: 1, checksum: "b".repeat(64) }, output_format: { output_format_version_id: "ofv_video_fake01", version: 1, checksum: "c".repeat(64), purpose: "video_prompt" } } });
    expect(reused.promptProvenance?.source).toBe("reused");
    expect(reused.promptProvenance?.parentPromptRevisionId).toBe(source.promptProvenance?.promptRevisionId);
  });
});
