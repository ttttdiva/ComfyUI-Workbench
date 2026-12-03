import { describe, expect, it, vi } from "vitest";
import { createFakeH3ApiClient, createHttpH3ApiClient, mapVerifiedH3Selectors, mapWorkflowControls, pickH3WorkflowSelector, pickH3WorkflowSelectorOption, renderH3Content } from "./h3Client";
import { defaultH3WorkflowControls } from "./h3Types";
import type { H3AssetBinding, H3BaseContent, H3ControlRegistry } from "./h3Types";

describe("H3 HTTP adapter", () => {
  it("retains verified workflow labels for the Reference selector", () => {
    const rows = mapVerifiedH3Selectors({ verified_selectors: [{ workflow_selector_id: "wsl_author", label: "DaSiWa C-MMH3-33", enabled: true, verification: "verified", supported_purposes: ["h3_reference"] }] });
    expect(rows).toEqual([expect.objectContaining({ workflowSelectorId: "wsl_author", label: "DaSiWa C-MMH3-33" })]);
  });
  it("pickH3WorkflowSelector does not fall back to base selector for reference purpose", () => {
    const selectors = [
      { workflowSelectorId: "wsl_base_only", supportedPurposes: ["h3_base"] },
    ];
    expect(pickH3WorkflowSelector(selectors, "h3_reference")).toBeUndefined();
    expect(pickH3WorkflowSelector(selectors, "h3_base")).toBe("wsl_base_only");
  });

  it("pickH3WorkflowSelectorOption returns the full verified selector option", () => {
    const baseRegistry: H3ControlRegistry = { supportedControls: ["variation"], pipelinePresetIds: [], modelIds: [], adapterIds: [], adapterOptions: [], stageControls: [{ stage: "composition", supportedControls: ["enabled"], modelIds: [], adapterIds: [] }] };
    const referenceRegistry: H3ControlRegistry = { supportedControls: ["variation"], pipelinePresetIds: [], modelIds: [], adapterIds: [], adapterOptions: [], stageControls: [] };
    const selectors = [
      { workflowSelectorId: "wsl_base_only", supportedPurposes: ["h3_base"], controlRegistry: baseRegistry },
      { workflowSelectorId: "wsl_reference_only", supportedPurposes: ["h3_reference"], controlRegistry: referenceRegistry },
    ];
    expect(pickH3WorkflowSelectorOption(selectors, "h3_reference")).toEqual(expect.objectContaining({ workflowSelectorId: "wsl_reference_only", controlRegistry: referenceRegistry }));
    expect(pickH3WorkflowSelectorOption(selectors, "h3_base")).toEqual(expect.objectContaining({ workflowSelectorId: "wsl_base_only", controlRegistry: baseRegistry }));
    expect(pickH3WorkflowSelectorOption([selectors[0]], "h3_reference")).toBeUndefined();
    expect(pickH3WorkflowSelectorOption([selectors[1]], "h3_base")).toBeUndefined();
    expect(pickH3WorkflowSelector([{ workflowSelectorId: "wsl_without_purpose", supportedPurposes: [] }], "h3_base")).toBeUndefined();
    expect(pickH3WorkflowSelectorOption([], "h3_base")).toBeUndefined();
  });

  it("prefers the certified Eros default over an older verified H3 selector", () => {
    const registered = mapVerifiedH3Selectors({ verified_selectors: [
      { workflow_selector_id: "wsl_old", verification: "verified", enabled: true, supported_purposes: ["h3_base"], control_registry: { model_ids: ["gmd_old"] } },
      { workflow_selector_id: "wsl_eros", verification: "verified", enabled: true, preferred: true,
        preferred_generation_model_id: "gmd_eros", supported_purposes: ["h3_base"],
        control_registry: { model_ids: ["gmd_eros", "gmd_old"] } },
    ] });
    expect(pickH3WorkflowSelectorOption(registered, "h3_base")).toEqual(
      expect.objectContaining({ workflowSelectorId: "wsl_eros", preferredGenerationModelId: "gmd_eros" }),
    );
    expect(pickH3WorkflowSelectorOption(registered, "h3_reference")).toBeUndefined();
    const absent = registered.map((item) => item.workflowSelectorId === "wsl_eros"
      ? { ...item, controlRegistry: { ...item.controlRegistry!, modelIds: ["gmd_old"] } } : item);
    expect(pickH3WorkflowSelectorOption(absent, "h3_base")?.workflowSelectorId).toBe("wsl_old");
  });

  it("getRuntime keeps verifiedSelectors when only a Reference selector exists", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      if (String(input).endsWith("/h3/capabilities")) {
        return new Response(JSON.stringify({
          verified_selectors: [{
            workflow_selector_id: "wsl_ref_only",
            supported_purposes: ["h3_reference"],
            verification: "verified",
            enabled: true,
            control_registry: { supported_controls: ["variation"], pipeline_preset_ids: [], model_ids: [], adapter_ids: [], adapter_options: [], stage_controls: [] },
          }],
        }), { status: 200 });
      }
      return new Response(JSON.stringify({}), { status: 200 });
    });
    const client = createHttpH3ApiClient({ workspaceId: "wsp_server_0001", projectId: "prj_server_0001", getToken: () => "memory-token", fetchImpl });
    const runtime = await client.getRuntime!() as { verification?: string; selectorId?: string; verifiedSelectors?: { workflowSelectorId: string }[] };
    expect(runtime.verification).toBe("verified");
    expect(runtime.selectorId).toBeFalsy();
    expect(runtime.verifiedSelectors).toEqual([expect.objectContaining({ workflowSelectorId: "wsl_ref_only" })]);
  });

  it("uses canonical H3 routes and posts typed content for a revision", async () => {
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    const content: H3BaseContent = {
      kind: "h3_base",
      mode: "T2VA",
      alignment_instruction: null,
      integrated_multimodal_description: "[Shot 1] Camera slowly pans across a quiet room; (S1) remains clear.",
      overall_soundscape: "[Shot 1] (S1) has natural room ambience.",
      non_diegetic_music: "[Shot 1] (S1) has no non-diegetic music.",
    };
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      const url = String(input);
      calls.push({ url, init });
      if (url.endsWith("/h3/guides")) return new Response(JSON.stringify([{ h3_guide_revision_id: "h3g_server_0001", guide_type: "base", version: 1, source: "Official H3", source_checksum: "b".repeat(64), status: "active" }]), { status: 200 });
      if (url.endsWith("/h3/jobs")) return new Response(JSON.stringify({ h3_job_id: "h3j_server_0001", workspace_id: "wsp_server_0001", project_id: "prj_server_0001", kind: "h3_base", provider_id: "llp_server_0001", model_id: "lmd_server_0001", status: "queued", prompt_draft_revision_id: "prv_server_0001", prompt_draft_revision_checksum: "d".repeat(64) }), { status: 200 });
      if (url.includes("/h3/plans/") && !url.endsWith("/preview")) return new Response(JSON.stringify({ h3_plan_id: "h3p_server_0001", workspace_id: "wsp_server_0001", project_id: "prj_server_0001", provider_id: "llp_server_0001", model_id: "lmd_server_0001", h3_guide_revision_id: "h3g_server_0001", status: "draft", natural_request: "quiet room", asset_bindings: [], plan_checksum: "f".repeat(64), prompt_draft_id: "pdr_server_0001", prompt_draft_revision_id: "prv_server_0001", prompt_draft_revision_checksum: "d".repeat(64), ...content }), { status: 200 });
      if (url.endsWith("/preview")) return new Response(JSON.stringify({ h3_preview_id: "h3v_server_0001", h3_plan_id: "h3p_server_0001", workspace_id: "wsp_server_0001", project_id: "prj_server_0001", kind: "h3_base", output_format: "plain_text", exact_output: renderH3Content(content), internal_plan_checksum: "f".repeat(64), h3_guide_revision_id: "h3g_server_0001", validation_state: "pending" }), { status: 200 });
      if (url.endsWith("/validate")) return new Response(JSON.stringify({ h3_validation_id: "h3c_server_0001", h3_preview_id: "h3v_server_0001", valid: true, errors: [], validated_plan_checksum: "f".repeat(64), h3_guide_revision_id: "h3g_server_0001", validator_version: "h3-test", validated_at: new Date().toISOString() }), { status: 200 });
      if (url.includes("/h3/previews/") && url.endsWith("/revisions")) return new Response(JSON.stringify({ h3_revision_id: "h3r_server_0001", h3_plan_id: "h3p_server_0001", h3_preview_id: "h3v_server_0001", workspace_id: "wsp_server_0001", project_id: "prj_server_0001", revision: 1, kind: "h3_base", exact_output: renderH3Content(content), output_checksum: "a".repeat(64), internal_plan_checksum: "f".repeat(64), provider_id: "llp_server_0001", model_id: "lmd_server_0001", h3_guide_revision_id: "h3g_server_0001", immutable: true }), { status: 200 });
      if (url.endsWith("/h3/applications/h3a_server_0001")) return new Response(JSON.stringify({ h3_application_id: "h3a_server_0001", h3_revision_id: "h3r_server_0001", workspace_id: "wsp_server_0001", project_id: "prj_server_0001", workflow_selector_id: "wsl_server_0001", workflow_proposal_id: "wfp_server_0001", status: "confirmed", run_id: "run_server_0001", proposal_checksum: "9".repeat(64), semantic_diff: { keep: ["typed H3 guide"], change: ["motion"] }, named_inputs: { prompt: "typed H3 output" }, reference_bindings: {}, created_at: new Date().toISOString(), confirmed_at: new Date().toISOString() }), { status: 200 });
      return new Response(JSON.stringify({}), { status: 200 });
    });
    const client = createHttpH3ApiClient({ workspaceId: "wsp_server_0001", projectId: "prj_server_0001", getToken: () => "memory-token", fetchImpl });
    const guide = (await client.listGuides())[0];
    const job = await client.createJob({ kind: "base", mode: "T2VA", naturalRequest: "quiet room", assetBindings: [], providerId: "llp_server_0001", modelId: "lmd_server_0001", guideRevisionId: guide.id });
    const plan = await client.getPlan("h3p_server_0001");
    const preview = await client.previewPlan(plan.id);
    await client.validatePreview(preview.id, { content, expectedPlanChecksum: plan.checksum });
    await client.createRevision({ previewId: preview.id, exactOutput: renderH3Content(content), content, expectedPlanChecksum: plan.checksum });
    const application = await client.getApplication("h3a_server_0001");
    expect(job.status).toBe("queued");
    expect(job).toMatchObject({ promptDraftRevisionId: "prv_server_0001", promptDraftRevisionChecksum: "d".repeat(64) });
    expect(plan).toMatchObject({ promptDraftId: "pdr_server_0001", promptDraftRevisionId: "prv_server_0001", promptDraftRevisionChecksum: "d".repeat(64) });
    const jobCall = calls.find((call) => call.url.endsWith("/h3/jobs"));
    expect(JSON.parse(String(jobCall?.init?.body)).workflow_controls).toEqual(expect.objectContaining({ variation: null, duration_seconds: null, adapter_strength: null, stage_settings: [] }));
    expect(application.status).toBe("confirmed");
    expect(application.runId).toBe("run_server_0001");
    expect(calls.some((call) => call.url.endsWith("/h3/applications/h3a_server_0001"))).toBe(true);
    const revisionCall = calls.find((call) => call.url.endsWith("/h3/previews/h3v_server_0001/revisions"));
    expect(revisionCall).toBeDefined();
    const body = JSON.parse(String(revisionCall?.init?.body));
    expect(body.content).toEqual(content);
    expect(body.expected_plan_checksum).toBe("f".repeat(64));
    expect(body.exact_output).toContain("integrated_multimodal_description:");
    const validationCall = calls.find((call) => call.url.endsWith("/h3/previews/h3v_server_0001/validate"));
    expect(validationCall).toBeDefined();
    const validationBody = JSON.parse(String(validationCall?.init?.body));
    expect(validationBody.content).toEqual(content);
    expect(validationBody.expected_plan_checksum).toBe("f".repeat(64));
    calls.forEach((call) => {
      const headers = new Headers(call.init?.headers);
      expect(headers.get("Authorization")).toBe("Bearer memory-token");
      expect(headers.get("X-Role")).toBeNull();
      expect(headers.get("X-Scope")).toBeNull();
    });
  });

  it("fake Reference output keeps official Picture/Audio labels in every required section", async () => {
    const client = createFakeH3ApiClient();
    const bindings: H3AssetBinding[] = [
      { sourceType: "asset", sourceId: "ast_fake_h3_0001", mediaType: "picture", label: "<Picture 1>", role: "reference" },
      { sourceType: "asset", sourceId: "ast_fake_h3_0002", mediaType: "audio", label: "<Audio 1>", role: "audio" },
    ];
    const guides = await client.listGuides();
    const job = await client.createJob({ kind: "reference", naturalRequest: "A careful reference motion", assetBindings: bindings, providerId: "fake-h3-provider", modelId: "h3-planner", guideRevisionId: guides.find((guide) => guide.kind === "reference")!.id });
    await client.getJob(job.id);
    const done = await client.getJob(job.id);
    const plan = await client.getPlan(done.planId!);
    const preview = await client.previewPlan(plan.id);
    const validation = await client.validatePreview(preview.id, { content: plan.content, expectedPlanChecksum: plan.checksum });
    expect(validation.valid).toBe(true);
    expect(renderH3Content(plan.content)).toContain("<Audio 1>");
    expect(renderH3Content(plan.content)).toContain("<Picture 1>");
  });

  it("replays every H3 fake mutation for the same operation token", async () => {
    const client = createFakeH3ApiClient();
    const guide = (await client.listGuides()).find((item) => item.kind === "base")!;
    const input = {
      kind: "base" as const,
      mode: "T2VA" as const,
      naturalRequest: "A token-stable room",
      assetBindings: [],
      providerId: "fake-h3-provider",
      modelId: "h3-planner",
      guideRevisionId: guide.id,
      idempotencyKey: "h3-test-job-token-01",
    };
    const firstJob = await client.createJob(input);
    const replayedJob = await client.createJob(input);
    expect(replayedJob.id).toBe(firstJob.id);
    await client.getJob(firstJob.id);
    const completed = await client.getJob(firstJob.id);
    const plan = await client.getPlan(completed.planId!);
    const previewInput = { idempotencyKey: "h3-test-preview-token-01" };
    const firstPreview = await client.previewPlan(plan.id, previewInput);
    const replayedPreview = await client.previewPlan(plan.id, previewInput);
    expect(replayedPreview.id).toBe(firstPreview.id);
    const validationInput = { content: plan.content, expectedPlanChecksum: plan.checksum, idempotencyKey: "h3-test-validation-token-01" };
    const firstValidation = await client.validatePreview(firstPreview.id, validationInput);
    const replayedValidation = await client.validatePreview(firstPreview.id, validationInput);
    expect(replayedValidation.id).toBe(firstValidation.id);
    const revisionInput = { previewId: firstPreview.id, exactOutput: renderH3Content(plan.content), content: plan.content, expectedPlanChecksum: firstValidation.validatedPlanChecksum, idempotencyKey: "h3-test-revision-token-01" };
    const firstRevision = await client.createRevision(revisionInput);
    const replayedRevision = await client.createRevision(revisionInput);
    expect(replayedRevision.id).toBe(firstRevision.id);
    const applicationInput = { revisionId: firstRevision.id, workflowSelectorId: "wsl_fake_h3", idempotencyKey: "h3-test-application-token-01" };
    const firstApplication = await client.applyRevision(applicationInput);
    const replayedApplication = await client.applyRevision(applicationInput);
    expect(replayedApplication.id).toBe(firstApplication.id);
    const confirmationInput = { idempotencyKey: "h3-test-confirm-token-01" };
    const firstConfirmation = await client.confirmApplication(firstApplication.id, firstApplication.proposalChecksum, confirmationInput);
    const replayedConfirmation = await client.confirmApplication(firstApplication.id, firstApplication.proposalChecksum, confirmationInput);
    expect(replayedConfirmation.id).toBe(firstConfirmation.id);
  });

  it("defaultH3WorkflowControls includes duration_seconds and adapter_strength as null", () => {
    expect(defaultH3WorkflowControls()).toEqual(expect.objectContaining({ duration_seconds: null, adapter_strength: null }));
  });

  it("maps missing or malformed upscale controls to safe OFF and preserves true", () => {
    expect(mapWorkflowControls({}).h3_upscale).toEqual({ enabled: false });
    expect(mapWorkflowControls({ h3_upscale: null }).h3_upscale).toEqual({ enabled: false });
    expect(mapWorkflowControls({ h3_upscale: { enabled: "true", model_name: "internal" } }).h3_upscale).toEqual({ enabled: false });
    expect(mapWorkflowControls({ h3_upscale: { enabled: true } }).h3_upscale).toEqual({ enabled: true });
  });
});

it.each(["available", "model_missing"])("keeps Age Slider availability separate from unverified publisher details: %s", async (availability) => {
  const fetchImpl = vi.fn<typeof fetch>(async (input) => new Response(JSON.stringify(String(input).endsWith("/h3/capabilities") ? {
    verified_selectors: [{ workflow_selector_id: "wsl_h3", supported_purposes: ["h3_base"], verification: "verified", enabled: true, control_registry: {
      supported_controls: ["adapter"], model_ids: [], adapter_ids: availability === "available" ? ["wad_age"] : [],
      adapter_options: availability === "available" ? [{ id: "wad_age", label: "Age Slider" }] : [],
      adapter_candidates: [{ adapter_id: "wad_age", label: "Age Slider", availability, compatibility_status: "unverified", publisher_strength: null, default_strength: 1, default_strength_source: "application_default", variant_note: "FL2VA/Ref2VA and full/pruned compatibility unverified" }],
    } }],
  } : {}), { status: 200 }));
  const runtime = await createHttpH3ApiClient({ fetchImpl, workspaceId: "wsp_fixture", projectId: "prj_fixture" }).getRuntime!() as unknown as { verifiedSelectors: Array<{ controlRegistry: H3ControlRegistry }> };
  const registry = runtime.verifiedSelectors[0].controlRegistry;
  expect(registry.adapterIds).toEqual(availability === "available" ? ["wad_age"] : []);
  expect(registry.adapterCandidates![0]).toMatchObject({ adapterId: "wad_age", availability, compatibilityStatus: "unverified", publisherStrength: null, defaultStrength: 1, defaultStrengthSource: "application_default" });
});
