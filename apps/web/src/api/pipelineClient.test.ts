import { describe, expect, it, vi } from "vitest";
import { StudioApiError } from "./client";
import { createFakePipelineApiClient, createHttpPipelineApiClient, mapContract, mapIdentityBinding, mapStage, mapRun } from "./pipelineClient";
import type { PipelineCreatePlanInput, PipelineCreateRunInput, PipelineRef } from "./pipelineTypes";

const identity: PipelineRef = { refType: "identity", refId: "idv_fake_web_0001", checksum: "a".repeat(64), role: "primary" };
const input = { pipelineId: "pip_fake_web_0001", identitySource: { sourceType: "identity_version" as const, sourceId: identity.refId, mode: "change" as const }, identityRef: identity, idempotencyKey: "pipeline-test-0001", renderProfileId: "rpf_fake_web_0001", seed: 42, settings: { strength: .8 } } as const;
const planInput: PipelineCreatePlanInput = {
  patternRef: { refType: "pattern", refId: "ptv_fake_web_0001", checksum: "c".repeat(64), role: "composition" },
  name: "Editorial replacement pipeline",
  idempotencyKey: "pipeline-plan-test-0001",
  stageContracts: ([1, 2, 3] as const).map((stageIndex) => ({ stageId: `stg_fixture_${stageIndex}`, stageIndex, stageType: stageIndex === 1 ? "composition" : stageIndex === 2 ? "identity_replace" : "repair", adapter: `fixture.stage.${stageIndex}`, workflowDefinitionVersion: `wfv_fixture_${stageIndex}`, inputs: stageIndex === 1 ? ["pattern"] : ["upstream"], outputs: ["output"], bindings: {}, constraints: {}, capabilityRequirements: [], retryPolicy: {}, optional: stageIndex === 3, required: stageIndex !== 3 })),
};

describe("pipeline API adapters", () => {
  it("fake client covers E2E-PIPE-01..12 with typed stage receipts", async () => {
    const api = createFakePipelineApiClient();
    const pinnedInput: PipelineCreateRunInput = { ...input, pinIntermediate: [1] };
    const first = await api.createRun(pinnedInput);
    expect(first.stageRuns).toHaveLength(3);
    expect(first.stageRuns.map((stage) => stage.stageType)).toEqual(["composition", "identity_replace", "repair"]);
    expect(first.stageRuns[0].outputRefs[0].casRef.kind).toBe("intermediate");
    expect(first.stageRuns[2].outputRefs[0].kind).toBe("final");
    expect(first.stageRuns[0].outputRefs[0].checksum).toHaveLength(64);
    const same = await api.createRun(pinnedInput);
    expect(same.pipelineRunId).toBe(first.pipelineRunId);
    const rerun = await api.rerunFromStage({ pipelineRunId: first.pipelineRunId, stageIndex: 2, expectedStageChecksums: { "1": first.stageRuns[0].outputRefs[0].checksum }, pinIntermediate: [1], idempotencyKey: "pipeline-rerun-test-0001" });
    expect(rerun.parentRunId).toBe(first.runId);
    expect(rerun.stageRuns[0].outputRefs[0].checksum).toBe(first.stageRuns[0].outputRefs[0].checksum);
    const preview = await api.previewInvalidation({ pipelineRunId: first.pipelineRunId, fromStage: 2, reason: "identity" });
    expect(preview.requiresConfirmation).toBe(true);
    const receipt = await api.invalidateDownstream({ pipelineRunId: first.pipelineRunId, fromStage: 2, reason: "identity", expectedRunChecksum: first.requestChecksum });
    expect(receipt.affectedStageRunIds).toHaveLength(2);
    expect(rerun.stageRuns[0].pinnedIntermediate).toBe(true);
  });

  it("fake client rejects conflicting idempotency bodies", async () => {
    const api = createFakePipelineApiClient();
    await api.createRun(input);
    await expect(api.createRun({ ...input, seed: 99 })).rejects.toMatchObject({ status: 409 });
  });

  it("persists immutable plans and scoped run history through canonical list/get methods", async () => {
    const api = createFakePipelineApiClient();
    const plan = await api.createPlan(planInput);
    expect((await api.listPlans()).items).toEqual([plan]);
    expect((await api.getPlan(plan.pipelineId)).planChecksum).toBe(plan.planChecksum);
    const run = await api.createRun({ ...input, pipelineId: plan.pipelineId, idempotencyKey: "pipeline-plan-run-0001" });
    expect((await api.listRuns()).items.map((item) => item.pipelineRunId)).toContain(run.pipelineRunId);
  });

  it("HTTP adapter sends canonical semantic routes and snake_case request DTOs", async () => {
    const requests: Array<{ url: string; init?: RequestInit }> = [];
    const fetchImpl = vi.fn(async (url: string, init?: RequestInit) => {
      requests.push({ url, init });
      return new Response(JSON.stringify({
        pipeline_run_id: "prun_fake_web_0001",
        run_id: "run_fake_web_0001",
        pipeline_id: "pip_fake_web_0001",
        workspace_id: "wsp_fake_web_0001",
        project_id: "prj_fake_web_0001",
        identity_ref: { ref_type: "identity", ref_id: identity.refId, checksum: identity.checksum, role: "primary" },
        status: "queued",
        stage_runs: [],
        parent_run_id: null,
        invalidation_from_stage: null,
        invalidated_stage_indices: [],
        idempotency_key: input.idempotencyKey,
        request_checksum: "b".repeat(64),
        seed: 42,
        settings: {},
        cancel_requested: false,
        final_output_ref: null,
        created_at: new Date().toISOString(),
      }), { status: 202, headers: { "Content-Type": "application/json" } });
    });
    const api = createHttpPipelineApiClient({ baseUrl: "http://studio.test", fetchImpl: fetchImpl as typeof fetch, workspaceId: "wsp_fake_web_0001", projectId: "prj_fake_web_0001", getToken: () => "token-is-not-logged" });
    const run = await api.createRun(input);
    expect(run.pipelineRunId).toBe("prun_fake_web_0001");
    expect(requests[0]?.url).toBe("http://studio.test/api/v1/pipelines/pip_fake_web_0001/runs");
    const body = JSON.parse(String(requests[0]?.init?.body));
    expect(body.identity_source).toEqual({ source_type: "identity_version", source_id: identity.refId, mode: "change" });
    expect(body.render_profile_id).toBe("rpf_fake_web_0001");
    expect(body).not.toHaveProperty("identity_ref");
    expect(body.skip_optional_stages).toEqual([]);
    expect((requests[0]?.init?.headers as Headers).get("Idempotency-Key")).toBe(input.idempotencyKey);
    expect((requests[0]?.init?.headers as Headers).get("x-workspace-id")).toBeNull();

    await api.rerunFromStage({
      pipelineRunId: run.pipelineRunId,
      stageIndex: 2,
      identitySource: input.identitySource,
      expectedStageChecksums: { "1": "d".repeat(64) },
      pinIntermediate: [1],
      idempotencyKey: "pipeline-http-rerun-0001",
    });
    expect(requests[1]?.url).toBe("http://studio.test/api/v1/pipeline-runs/prun_fake_web_0001/rerun");
    const rerunBody = JSON.parse(String(requests[1]?.init?.body));
    expect(rerunBody).toMatchObject({
      from_stage: 2,
      mode: "from_stage",
      identity_source: { source_type: "identity_version", source_id: identity.refId, mode: "change" },
      pin_intermediate: [1],
      expected_stage_checksums: { "1": "d".repeat(64) },
      idempotency_key: "pipeline-http-rerun-0001",
    });
    expect(rerunBody).not.toHaveProperty("workspace_id");
    expect(rerunBody).not.toHaveProperty("project_id");

    await api.invalidateDownstream({
      pipelineRunId: run.pipelineRunId,
      fromStage: 2,
      reason: "identity",
      expectedRunChecksum: run.requestChecksum,
    });
    expect(requests[2]?.url).toBe("http://studio.test/api/v1/pipeline-runs/prun_fake_web_0001/invalidate");
    expect(JSON.parse(String(requests[2]?.init?.body))).toEqual({
      from_stage: 2,
      reason: "identity",
      expected_run_checksum: "b".repeat(64),
      idempotency_key: "pipeline-invalidate-prun_fake_web_0001-2",
    });
  });

  it("HTTP adapter sends style intent without server-owned checksum/version and maps style binding", async () => {
    const requests: Array<{ url: string; init?: RequestInit }> = [];
    const styleChecksum = "e".repeat(64);
    const fetchImpl = vi.fn(async (url: string, init?: RequestInit) => {
      requests.push({ url, init });
      return new Response(JSON.stringify({
        pipeline_id: "pip_prod_style_0001",
        workspace_id: "wsp_prod_style_0001",
        project_id: "prj_prod_style_0001",
        pattern_ref: { ref_type: "pattern", ref_id: "ptv_style_pattern", checksum: "p".repeat(64) },
        style_binding: {
          style_source_type: "output_version",
          style_source_id: "outv_style_reference",
          style_source_checksum: styleChecksum,
          style_asset_id: "ast_style_asset",
          style_asset_checksum: "a".repeat(64),
          style_weight: 0.7,
          style_mode: "change",
        },
        stage_contracts: planInput.stageContracts,
        idempotency_key: "pipeline-style-plan-0001",
        plan_checksum: "f".repeat(64),
        created_at: new Date().toISOString(),
        name: "Style reuse pipeline",
      }), { status: 201, headers: { "Content-Type": "application/json" } });
    });
    const api = createHttpPipelineApiClient({ baseUrl: "http://studio.test", fetchImpl: fetchImpl as typeof fetch, workspaceId: "wsp_prod_style_0001", projectId: "prj_prod_style_0001" });
    const plan = await api.createPlan({
      ...planInput,
      styleSource: { sourceType: "output_version", sourceId: "outv_style_reference", weight: 0.7, mode: "change" },
    });

    const body = JSON.parse(String(requests[0]?.init?.body));
    expect(body.style_source).toEqual({ source_type: "output_version", source_id: "outv_style_reference", weight: 0.7, mode: "change" });
    expect(body.style_source).not.toHaveProperty("checksum");
    expect(body.style_source).not.toHaveProperty("version");
    expect(plan.styleBinding).toMatchObject({ styleSourceId: "outv_style_reference", styleSourceChecksum: styleChecksum, styleWeight: 0.7, styleMode: "change" });
  });

  it("maps the server-owned Identity Version binding and derives the compatibility ref", () => {
    const identityChecksum = "1".repeat(64);
    const bindingChecksum = "2".repeat(64);
    const assetChecksum = "3".repeat(64);
    const binding = mapIdentityBinding({
      source_type: "identity_version",
      identity_version_id: "idv_server_identity_0001",
      identity_version_checksum: identityChecksum,
      backing_assets: [{ asset_id: "ast_server_identity_ref_0001", checksum: assetChecksum, role: "primary", media_type: "image/png" }],
      workspace_id: "wsp_server_0001",
      project_id: "prj_server_0001",
      ready: true,
      binding_checksum: bindingChecksum,
    });
    expect(binding).toMatchObject({ sourceType: "identity_version", identityVersionId: "idv_server_identity_0001", identityVersionChecksum: identityChecksum, ready: true, bindingChecksum });
    expect(binding?.backingAssets[0]).toMatchObject({ assetId: "ast_server_identity_ref_0001", checksum: assetChecksum });
    const run = mapRun({
      pipeline_run_id: "prun_server_0001",
      run_id: "run_server_0001",
      pipeline_id: "pip_server_0001",
      workspace_id: "wsp_server_0001",
      project_id: "prj_server_0001",
      identity_binding: binding ? {
        source_type: "identity_version",
        identity_version_id: binding.identityVersionId,
        identity_version_checksum: binding.identityVersionChecksum,
        backing_assets: [{ asset_id: "ast_server_identity_ref_0001", checksum: assetChecksum }],
        workspace_id: binding.workspaceId,
        project_id: binding.projectId,
        ready: true,
        binding_checksum: binding.bindingChecksum,
      } : null,
      stage_runs: [],
      status: "queued",
      idempotency_key: "pipeline-server-identity-0001",
      request_checksum: "4".repeat(64),
    });
    expect(run.identityRef).toEqual({ refType: "identity", refId: "idv_server_identity_0001", checksum: identityChecksum, role: "identity" });
    expect(run.identityBinding?.backingAssets[0].assetId).toBe("ast_server_identity_ref_0001");
    expect(mapIdentityBinding({ ...binding, ready: "true" })).toBeNull();
    expect(mapIdentityBinding({ ...binding, ready: false })).toBeNull();
  });

  it("HTTP adapter surfaces safe conflict and retryable errors", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({ detail: "idempotency conflict" }), { status: 409 }));
    const api = createHttpPipelineApiClient({ fetchImpl: fetchImpl as typeof fetch });
    await expect(api.createRun(input)).rejects.toEqual(expect.objectContaining({ status: 409, code: "conflict" }));
    const server = vi.fn(async () => new Response("offline", { status: 503 }));
    const serverApi = createHttpPipelineApiClient({ fetchImpl: server as typeof fetch });
    await expect(serverApi.getRun("prun_fake_web_0001")).rejects.toEqual(expect.objectContaining({ retryable: true }));
  });

  it("fake lifecycle supports reload, cancel, and retry state transitions", async () => {
    const api = createFakePipelineApiClient();
    const queued = await api.createRun({ ...input, idempotencyKey: "pipeline-test-queued-0001", execute: false });
    expect((await api.getRun(queued.pipelineRunId)).status).toBe("queued");
    expect((await api.cancelRun(queued.pipelineRunId)).status).toBe("cancelled");
    expect((await api.retryRun(queued.pipelineRunId)).status).toBe("succeeded");
  });

  it("fake rerun keeps the parent binding only for Keep and resolves Change", async () => {
    const api = createFakePipelineApiClient();
    const parent = await api.createRun({ ...input, idempotencyKey: "pipeline-identity-parent-0001" });
    const kept = await api.rerunFromStage({ pipelineRunId: parent.pipelineRunId, stageIndex: 2, identitySource: { sourceType: "identity_version", sourceId: identity.refId, mode: "keep" }, expectedStageChecksums: { "1": "d".repeat(64) }, idempotencyKey: "pipeline-identity-keep-0001" });
    expect(kept.identityBinding).toEqual(parent.identityBinding);
    const changedIdentity = "idv_fake_web_0002";
    const changed = await api.rerunFromStage({ pipelineRunId: parent.pipelineRunId, stageIndex: 2, identitySource: { sourceType: "identity_version", sourceId: changedIdentity, mode: "change" }, expectedStageChecksums: { "1": "d".repeat(64) }, idempotencyKey: "pipeline-identity-change-0001" });
    expect(changed.identityBinding?.identityVersionId).toBe(changedIdentity);
    expect(changed.identityBinding).not.toEqual(parent.identityBinding);
    expect(changed.identityRef.refId).toBe(changedIdentity);
  });

  it("exposes StudioApiError as the typed boundary", () => {
    const error = new StudioApiError(409, "conflict", "duplicate request");
    expect(error).toBeInstanceOf(Error);
    expect(error.retryable).toBe(false);
  });

  it("fails closed instead of inventing synthetic production stage transport values", () => {
    const validContract = {
      stage_id: "stg_prod_0001",
      stage_index: 1,
      stage_type: "composition",
      adapter: "pipeline.composition.v1",
      workflow_definition_version: "wfv_prod_0001",
    };

    const invalidContracts = [
      ["stage_id", "stg_fake_0001"],
      ["stage_id", "stg_sim_0001"],
      ["stage_id", "stg_simulation_0001"],
      ["workflow_definition_version", "wfv_fake_0001"],
      ["workflow_definition_version", "wfv_sim_0001"],
      ["workflow_definition_version", "wfv_simulation_0001"],
      ["adapter", "fake/composition.v1"],
      ["adapter", "simulation.composition.v1"],
      ["adapter", "fake/simulation.composition.v1"],
      ["adapter", "pipeline.adapter"],
    ] as const;

    for (const [field, value] of invalidContracts) {
      const response = { ...validContract, [field]: value };
      let error: unknown;
      try {
        mapContract(response, 1);
      } catch (cause: unknown) {
        error = cause;
      }
      expect(error).toBeInstanceOf(StudioApiError);
      expect(error).toMatchObject({ status: 502, code: "request_error", retryable: true });
    }

    let stageError: unknown;
    for (const stageRunId of ["sgr_fake_0001", "sgr_sim_0001", "sgr_simulation_0001"]) {
      try {
        mapStage({ ...validContract, stage_run_id: stageRunId, contract: validContract }, 1, "prun_prod_0001");
      } catch (cause: unknown) {
        stageError = cause;
      }
      expect(stageError).toBeInstanceOf(StudioApiError);
      expect(stageError).toMatchObject({ status: 502, code: "request_error", retryable: true });
      stageError = undefined;
    }
  });

  it("keeps server-owned production transport namespaces valid", () => {
    const contract = mapContract({
      stage_id: "stg_composition_0001",
      stage_index: 1,
      stage_type: "composition",
      adapter: "comfy.composition.v1",
      workflow_definition_version: "wfv_composition_0001",
    }, 1);
    expect(contract).toMatchObject({
      stageId: "stg_composition_0001",
      adapter: "comfy.composition.v1",
      workflowDefinitionVersion: "wfv_composition_0001",
    });

    const stage = mapStage({
      stage_run_id: "sgr_composition_0001",
      pipeline_run_id: "prun_production_0001",
      run_id: "run_production_0001",
      stage_index: 1,
      stage_type: "composition",
      contract: {
        stage_id: "stg_composition_0001",
        stage_index: 1,
        stage_type: "composition",
        adapter: "comfy.composition.v1",
        workflow_definition_version: "wfv_composition_0001",
      },
    }, 1, "prun_production_0001");
    expect(stage.stageRunId).toBe("sgr_composition_0001");
  });
});
