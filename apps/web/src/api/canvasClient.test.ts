import { describe, expect, it, vi } from "vitest";

import { createFakeCanvasApiClient, createHttpCanvasApiClient, mapCanvasAgentJob, mapCanvasAgentProposal, mapCanvasGraph } from "./canvasClient";

const job = (actionType: string) => ({
  job_id: "pgj_canvas_agent_job_0001",
  canvas_id: "cvs_canvas_agent_0001",
  prompt: "Update the instruction",
  status: "succeeded",
  plan: {
    plan_id: "cap_canvas_agent_plan_0001",
    canvas_id: "cvs_canvas_agent_0001",
    base_canvas_revision_id: "cvr_canvas_agent_base_0001",
    base_canvas_checksum: "a".repeat(64),
    summary: "Semantic edit",
    actions: [{ action_type: actionType, payload: { node_id: "cvn_canvas_agent_node_0001", changes: { instruction: "Keep identity" } } }],
    status: "ready",
  },
});

describe("Canvas Agent reviewed action mapping", () => {
  it.each([422, 409, 500])("keeps the legacy repair confirmation only on a definite 422 (%s)", async (status) => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ error: { code: "canvas_video_legacy_settings_rejected", message: "private detail must not escape" } }), { status, headers: { "Content-Type": "application/json" } }));
    const client = createHttpCanvasApiClient({ fetchImpl });
    const input = { action: { actionType: "generate" as const, nodeId: "cvn_video_child" }, expectedRevisionId: "cvr_video_branch", expectedRevisionChecksum: "a".repeat(64), idempotencyKey: "legacy-video-generate" };
    await expect(client.createAction("cvs_video_branch", input)).rejects.toMatchObject({ status, code: status === 422 ? "canvas_video_legacy_settings_rejected" : status === 409 ? "conflict" : "request_error" });
    await expect(client.createAction("cvs_video_branch", input)).rejects.not.toThrow("private detail");
  });

  it("keeps semantic actions", () => {
    expect(mapCanvasAgentJob(job("update_node")).plan?.actions[0]?.actionType).toBe("update_node");
  });

  it("preserves complete material receipt lines in the plan summary", () => {
    const source = job("update_node");
    source.plan.actions = [];
    source.plan.summary = `${"A".repeat(300)}\nSynthetic: vpc_12345678 / vpcr_12345678`;
    expect(mapCanvasAgentJob(source).plan?.summary).toBe(source.plan.summary);
  });

  it.each(["generate_node", "regenerate_node", "run_skill", "apply_agent_plan"])(
    "rejects execution action %s",
    (actionType) => {
      expect(() => mapCanvasAgentJob(job(actionType))).toThrow("cannot contain execution or unknown actions");
    },
  );

  it("rejects unknown reviewed actions instead of coercing them to update_node", () => {
    expect(() => mapCanvasAgentJob(job("future_execution_action"))).toThrow("cannot contain execution or unknown actions");
  });

  it("reads only canonical payload from flat and nested action envelopes", () => {
    const flat = mapCanvasAgentJob({
      ...job("update_node"),
      plan: {
        ...job("update_node").plan,
        actions: [{ action_type: "update_node", params: { instruction: "legacy flat" }, payload: { instruction: "canonical flat" } }],
      },
    });
    expect(flat.plan?.actions[0]?.payload).toEqual({ instruction: "canonical flat" });
    expect(flat.plan?.actions[0]).not.toHaveProperty("params");

    const nested = mapCanvasAgentJob({
      ...job("update_node"),
      plan: {
        ...job("update_node").plan,
        actions: [{ action: { action_type: "update_node", params: { instruction: "legacy nested" }, payload: { instruction: "canonical nested" } } }],
      },
    });
    expect(nested.plan?.actions[0]?.payload).toEqual({ instruction: "canonical nested" });
    expect(nested.plan?.actions[0]).not.toHaveProperty("params");
  });

  it("keeps durable proposal/session metadata from the job envelope", () => {
    const mapped = mapCanvasAgentJob({
      ...job("update_node"),
      prompt_job_id: "pgj_canvas_agent_job_0001",
      proposal_id: "aps_canvas_agent_proposal_0001",
      proposal_status: "proposed",
      session_id: "ses_canvas_agent_session_0001",
      turn_id: "atu_canvas_agent_turn_0001",
      prompt_revision_id: "prv_canvas_agent_revision_0001",
    });
    expect(mapped).toMatchObject({ promptJobId: "pgj_canvas_agent_job_0001", proposalId: "aps_canvas_agent_proposal_0001", proposalStatus: "proposed", sessionId: "ses_canvas_agent_session_0001", turnId: "atu_canvas_agent_turn_0001", promptRevisionId: "prv_canvas_agent_revision_0001" });
    expect(mapCanvasAgentProposal({ proposal_id: "aps_canvas_agent_proposal_0001", artifact_id: "cvs_canvas_agent_0001", status: "discarded" }, "cvs_canvas_agent_0001", "cap_canvas_agent_plan_0001")).toMatchObject({ proposalId: "aps_canvas_agent_proposal_0001", canvasId: "cvs_canvas_agent_0001", planId: "cap_canvas_agent_plan_0001", status: "discarded" });
  });

  it.each(["recovering", "cancelled"] as const)("preserves terminal/intermediate job status %s", (status) => {
    expect(mapCanvasAgentJob({ ...job("update_node"), status }).status).toBe(status);
  });
});

describe("Canvas document lifecycle transport", () => {
  const hydration = {
    canvas: { canvas_id: "cvs_copy", title: "Copy", brief: "", status: "active", current_revision_id: "cvr_copy_1", current_revision_checksum: "b".repeat(64), created_at: "2026-08-31T00:00:00Z", updated_at: "2026-08-31T00:00:00Z" },
    revision: { revision_id: "cvr_copy_1", canvas_id: "cvs_copy", revision: 1, parent_revision_id: null, checksum: "b".repeat(64), created_by: "user", created_at: "2026-08-31T00:00:00Z", graph: { schema_version: 1, nodes: [], edges: [], groups: [] } },
    layout: { canvas_id: "cvs_copy", revision: 1, nodes: {}, viewport: { x: 0, y: 0, zoom: 1 }, updated_at: "2026-08-31T00:00:00Z" },
  };

  it("sends metadata CAS on PATCH", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify(hydration.canvas), { status: 200, headers: { "Content-Type": "application/json" } }));
    const client = createHttpCanvasApiClient({ fetchImpl });
    await client.updateCanvas("cvs_source", { title: "Renamed", expectedRevisionChecksum: "a".repeat(64) });
    const [, init] = fetchImpl.mock.calls[0];
    expect(init?.method).toBe("PATCH");
    expect(JSON.parse(String(init?.body))).toEqual({ title: "Renamed", expected_revision_checksum: "a".repeat(64) });
  });

  it("opts into image-context extraction with only a pinned source identity", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({
      requested_families: ["character"],
      vision: { status: "queued", job_id: "moss_job_image_context_1" },
      tagger: { status: "unauthorized", reason: "model_license_acknowledgement_required" },
    }), { status: 202, headers: { "Content-Type": "application/json" } }));
    const client = createHttpCanvasApiClient({ fetchImpl });
    const result = await client.requestImageContext!({
      sourceType: "asset",
      sourceId: "ast_reference_image_1",
      checksum: "a".repeat(64),
      userInstruction: "このキャラを再現",
      userOptIn: true,
      taggerLicenseAcknowledged: false,
      idempotencyKey: "canvas-image-context-test-1",
    });
    const [url, init] = fetchImpl.mock.calls[0];
    expect(url).toContain("/api/v1/canvas/agent/tools/image-context");
    expect(init?.method).toBe("POST");
    expect(JSON.parse(String(init?.body))).toEqual({
      source_type: "asset",
      source_id: "ast_reference_image_1",
      checksum: "a".repeat(64),
      user_instruction: "このキャラを再現",
      user_opt_in: true,
      tagger_license_acknowledged: false,
      idempotency_key: "canvas-image-context-test-1",
    });
    const sentBody = String(init?.body);
    expect(sentBody).not.toContain("contentUrl");
    expect(sentBody).not.toContain("File");
    expect(result).toEqual({
      requestedFamilies: ["character"],
      vision: { status: "queued", jobId: "moss_job_image_context_1" },
      tagger: { status: "unauthorized", reason: "model_license_acknowledgement_required" },
    });
  });

  it.each([
    { checksum: "a".repeat(64), userOptIn: false as true },
    { checksum: "invalid", userOptIn: true as true },
  ])("rejects an image-context request without opt-in and valid checksum", async ({ checksum, userOptIn }) => {
    const fetchImpl = vi.fn<typeof fetch>();
    const client = createHttpCanvasApiClient({ fetchImpl });
    await expect(client.requestImageContext!({
      sourceType: "asset",
      sourceId: "ast_reference_image_1",
      checksum,
      userInstruction: "この衣装だけ",
      userOptIn,
      idempotencyKey: "canvas-image-context-test-invalid",
    })).rejects.toMatchObject({ status: 422, code: "invalid_request" });
    expect(fetchImpl).not.toHaveBeenCalled();
  });

  it.each([
    "auto" as const,
    "tagger" as const,
    "vision" as const,
  ])("serializes explicit imageContextEngine %s to wire image_context_engine", async (engine) => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({
      requested_families: ["character"],
      vision: { status: engine === "tagger" ? "not_requested" : "queued", ...(engine === "tagger" ? {} : { job_id: "moss_job_1" }) },
      tagger: { status: engine === "vision" ? "not_requested" : "unauthorized", reason: "model_license_acknowledgement_required" },
    }), { status: 200, headers: { "Content-Type": "application/json" } }));
    const client = createHttpCanvasApiClient({ fetchImpl });
    await client.requestImageContext!({
      sourceType: "asset",
      sourceId: "ast_reference_image_1",
      checksum: "a".repeat(64),
      userInstruction: "このキャラを再現",
      userOptIn: true,
      taggerLicenseAcknowledged: false,
      idempotencyKey: `canvas-image-context-${engine}`,
      imageContextEngine: engine,
    });
    const [, init] = fetchImpl.mock.calls[0];
    const body = JSON.parse(String(init?.body));
    expect(body.image_context_engine).toBe(engine);
  });

  it("rejects an invalid imageContextEngine before network call", async () => {
    const fetchImpl = vi.fn<typeof fetch>();
    const client = createHttpCanvasApiClient({ fetchImpl });
    await expect(client.requestImageContext!({
      sourceType: "asset",
      sourceId: "ast_reference_image_1",
      checksum: "a".repeat(64),
      userInstruction: "このキャラを再現",
      userOptIn: true,
      taggerLicenseAcknowledged: false,
      idempotencyKey: "canvas-image-context-invalid-engine",
      imageContextEngine: "unsupported" as any,
    })).rejects.toMatchObject({ status: 422, code: "invalid_request" });
    expect(fetchImpl).not.toHaveBeenCalled();
  });

  it("sends selected Canvas node IDs and maps the discard proposal response", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const url = String(input);
      if (url.includes("/agent/jobs")) return new Response(JSON.stringify({ ...job("update_node"), proposal_id: "aps_canvas_agent_proposal_0001", proposal_status: "proposed", session_id: "ses_canvas_agent_session_0001", prompt_revision_id: "prv_canvas_agent_revision_0001" }), { status: 202, headers: { "Content-Type": "application/json" } });
      return new Response(JSON.stringify({ proposal_id: "aps_canvas_agent_proposal_0001", artifact_id: "cvs_canvas_agent_0001", status: "discarded" }), { status: 200, headers: { "Content-Type": "application/json" } });
    });
    const client = createHttpCanvasApiClient({ fetchImpl });
    await client.createAgentJob!("cvs_canvas_agent_0001", { prompt: "Update", selectedNodeIds: ["cvn_selected_12345678", "cvn_selected_12345678", "../unsafe"], idempotencyKey: "canvas-agent-request-1" });
    const [, init] = fetchImpl.mock.calls[0];
    expect(JSON.parse(String(init?.body))).toMatchObject({ selected_node_ids: ["cvn_selected_12345678"] });
    const discarded = await client.discardAgentPlan!("cvs_canvas_agent_0001", "cap_canvas_agent_plan_0001");
    expect(discarded).toMatchObject({ proposalId: "aps_canvas_agent_proposal_0001", canvasId: "cvs_canvas_agent_0001", status: "discarded" });
    expect(String(fetchImpl.mock.calls[1][0])).toContain("/agent/plans/cap_canvas_agent_plan_0001/discard");
  });

  it("sends every required duplicate pin and hydrates the 201 winner", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify(hydration), { status: 201, headers: { "Content-Type": "application/json" } }));
    const client = createHttpCanvasApiClient({ fetchImpl });
    const result = await client.duplicateCanvas("cvs_source", { expectedRevisionId: "cvr_source_3", expectedRevisionChecksum: "a".repeat(64), expectedLayoutRevision: 7, title: "Copy", idempotencyKey: "canvas-duplicate-intent-1" });
    const [url, init] = fetchImpl.mock.calls[0];
    expect(url).toContain("/api/v1/canvases/cvs_source/duplicate");
    expect(init?.method).toBe("POST");
    expect(JSON.parse(String(init?.body))).toEqual({ expected_revision_id: "cvr_source_3", expected_revision_checksum: "a".repeat(64), expected_layout_revision: 7, title: "Copy", idempotency_key: "canvas-duplicate-intent-1" });
    expect(result.canvas.canvasId).toBe("cvs_copy");
    expect(result.revision.revision).toBe(1);
  });

  it("serializes connect actions as the strict edge envelope only", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({
      action_id: "cva_connect_1234",
      action_type: "connect_nodes",
      status: "completed",
      canvas: hydration.canvas,
      revision: hydration.revision,
      layout: hydration.layout,
      hydration,
    }), { status: 201, headers: { "Content-Type": "application/json" } }));
    const client = createHttpCanvasApiClient({ fetchImpl });
    await client.createAction("cvs_copy", {
      action: { actionType: "connect", nodeId: "cvn_source_12345678", targetNodeId: "cvn_target_12345678", payload: { relation: "edit_input", sourceSlot: "output", targetSlot: "input" } },
      expectedRevisionId: "cvr_copy_1",
      expectedRevisionChecksum: "a".repeat(64),
      idempotencyKey: "canvas-connect-intent-1",
    });
    const [, init] = fetchImpl.mock.calls[0];
    const body = JSON.parse(String(init?.body));
    expect(body.action_type).toBe("connect_nodes");
    expect(body.payload).toEqual({ edge: { relation: "edit_input", source_slot: "output", target_slot: "input", source_node_id: "cvn_source_12345678", target_node_id: "cvn_target_12345678" } });
    expect(body).not.toHaveProperty("params");
    expect(body).not.toHaveProperty("trigger_by");
  });

  it("maps the complete server-pinned lineage on reference edges", () => {
    const graph = mapCanvasGraph({
      nodes: [],
      groups: [],
      edges: [{
        edge_id: "cve2_reference_lineage",
        source_node_id: "cvn_reference_source",
        target_node_id: "cvn_reference_target",
        source_slot: "output",
        target_slot: "reference",
        relation: "reference",
        bound_source_type: "output_version",
        bound_source_id: "outv_reference_12345678",
        bound_source_checksum: "a".repeat(64),
        bound_run_id: "run_reference_12345678",
        bound_asset_id: "ast_reference_12345678",
        bound_output_version_id: "outv_reference_12345678",
      }],
    });
    expect(graph.edges[0]).toMatchObject({
      edgeId: "cve2_reference_lineage",
      relation: "reference",
      sourceSlot: "output",
      targetSlot: "reference",
      boundSourceType: "output_version",
      boundSourceId: "outv_reference_12345678",
      boundSourceChecksum: "a".repeat(64),
      boundRunId: "run_reference_12345678",
      boundAssetId: "ast_reference_12345678",
      boundOutputVersionId: "outv_reference_12345678",
    });
  });

  it("serializes candidate adoption by opaque candidate ID without presentation fields", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({
      action_id: "cva_adopt_1234",
      action_type: "adopt_output",
      status: "completed",
      canvas: hydration.canvas,
      revision: hydration.revision,
      layout: hydration.layout,
      hydration,
    }), { status: 201, headers: { "Content-Type": "application/json" } }));
    const client = createHttpCanvasApiClient({ fetchImpl });
    await client.createAction("cvs_copy", {
      action: { actionType: "adopt_output", nodeId: "cvn_target_12345678", payload: { candidateId: "cvb_candidate_12345678" } },
      expectedRevisionId: "cvr_copy_1",
      expectedRevisionChecksum: "a".repeat(64),
      idempotencyKey: "canvas-adopt-intent-1",
    });
    const [, init] = fetchImpl.mock.calls[0];
    const body = JSON.parse(String(init?.body));
    expect(body.payload).toEqual({ node_id: "cvn_target_12345678", candidate_id: "cvb_candidate_12345678" });
    expect(body.payload).not.toHaveProperty("binding");
    expect(body).not.toHaveProperty("params");
  });

  it("sends layout as a complete geometry snapshot including viewport", async () => {
    const layout = { canvas_id: "cvs_source", revision: 5, nodes: { cvn_geometry_12345678: { x: 10, y: 20, width: 512, height: 320 } }, viewport: { x: -40, y: 12, zoom: 1.2 }, updated_at: "2026-08-31T00:00:00Z" };
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify(layout), { status: 200, headers: { "Content-Type": "application/json" } }));
    const client = createHttpCanvasApiClient({ fetchImpl });
    await client.updateLayout("cvs_source", { revision: 4, nodes: { cvn_geometry_12345678: { x: 10, y: 20, width: 512, height: 320 } }, viewport: { x: -40, y: 12, zoom: 1.2 } });
    const [url, init] = fetchImpl.mock.calls[0];
    expect(url).toContain("/api/v1/canvases/cvs_source/layout");
    expect(init?.method).toBe("PUT");
    expect(JSON.parse(String(init?.body))).toEqual({ revision: 4, nodes: { cvn_geometry_12345678: { x: 10, y: 20, width: 512, height: 320 } }, viewport: { x: -40, y: 12, zoom: 1.2 } });
  });

  it("maps server-enriched protected Canvas media without changing semantic ids", async () => {
    const enriched = JSON.parse(JSON.stringify(hydration));
    enriched.revision.graph.nodes = [{ node_id: "cvn_media_12345678", kind: "image", title: "Key image", instruction: "", status: "ready", candidates: [], stale_inputs: [], current_output: { binding_id: "cvb_media_12345678", source_type: "asset", source_id: "ast_media_12345678", source_checksum: "a".repeat(64), asset_id: "ast_media_12345678", mime_type: "image/png", preview_url: "/api/v1/assets/ast_media_12345678/content" } }];
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify(enriched), { status: 200, headers: { "Content-Type": "application/json" } }));
    const client = createHttpCanvasApiClient({ fetchImpl });
    const result = await client.getCanvas("cvs_copy");
    expect(result.revision.graph.nodes[0].currentOutput).toMatchObject({ bindingId: "cvb_media_12345678", sourceId: "ast_media_12345678", assetId: "ast_media_12345678", mimeType: "image/png", previewUrl: "/api/v1/assets/ast_media_12345678/content" });
  });

  it("keeps an identical fake layout PUT a no-op like the production CAS store", async () => {
    const client = createFakeCanvasApiClient();
    const before = await client.getLayout!("cvs_fake_studio");
    const after = await client.updateLayout("cvs_fake_studio", { revision: before.revision, nodes: before.nodes, viewport: before.viewport });
    expect(after).toEqual(before);
  });

  it("rejects reusing an action idempotency key on a different fake Canvas", async () => {
    const client = createFakeCanvasApiClient();
    const first = await client.getCanvas("cvs_fake_studio");
    const input = {
      action: { actionType: "add_node" as const, payload: { node: { kind: "text" as const, title: "Scoped action", instruction: "Keep this Canvas" } } },
      expectedRevisionId: first.revision.revisionId,
      expectedRevisionChecksum: first.revision.checksum,
      idempotencyKey: "canvas-scope-idempotency-1",
    };
    await client.createAction(first.canvas.canvasId, input);
    const second = await client.createCanvas({ title: "Second Canvas", brief: "" });
    const secondCanvasId = "canvas" in second ? second.canvas.canvasId : second.canvasId;
    await expect(client.createAction(secondCanvasId, input)).rejects.toMatchObject({ status: 409 });
  });
});


describe("Canvas region plan serialization", () => {
  it("serializes camelCase branch drafts without inventing a source Asset identity", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ action_id: "cva_region", status: "accepted" }), { status: 200 }));
    const client = createHttpCanvasApiClient({ fetchImpl });
    await client.createAction("cvs_region", { action: { actionType: "add_node", payload: { node: { kind: "image", title: "Region" }, branchSource: { sourceNodeId: "cvn_source", operation: "region_edit", regionPlan: { schemaVersion: 1, kind: "edit", targetAspectRatio: "1:1", regions: [{ regionId: "keep", operation: "keep", description: "Keep face", sourceBox: { x: 0, y: 0, width: 1, height: 1 }, targetBox: { x: 0, y: 0, width: 1, height: 1 } }] } } } }, expectedRevisionId: "cvr_region", expectedRevisionChecksum: "a".repeat(64) });
    const body = JSON.parse(String(fetchImpl.mock.calls[0][1]?.body));
    expect(body.payload.branch_source).toMatchObject({ source_node_id: "cvn_source", region_plan: { schema_version: 1, target_aspect_ratio: "1:1", regions: [{ region_id: "keep", source_box: { x: 0, y: 0, width: 1, height: 1 } }] } });
    expect(body.payload.branch_source).not.toHaveProperty("regionPlan");
    expect(body.payload.branch_source.region_plan.regions[0]).not.toHaveProperty("source_asset_id");
  });
});

describe("asset tag analysis", () => {
  it("sends the model, license and threshold to the asset endpoint", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ tags: [{ tag: "alice", confidence: 0.9, group: "character" }] }), { status: 200 }));
    const client = createHttpCanvasApiClient({ fetchImpl });
    const result = await client.analyzeAssetTags!("ast_test", { checksum: "a".repeat(64), threshold: 0.42, modelId: "wd-eva02-tagger-2026-canary", licenseAcknowledged: false });
    expect(fetchImpl).toHaveBeenCalledWith("/api/v1/assets/ast_test/tag-analysis", expect.objectContaining({ method: "POST", body: JSON.stringify({ expected_checksum: "a".repeat(64), threshold: 0.42, include_group_labels: true, model_id: "wd-eva02-tagger-2026-canary", license_acknowledged: false }) }));
    expect(result.tags).toEqual([{ tag: "alice", confidence: 0.9, group: "character" }]);
  });
});
