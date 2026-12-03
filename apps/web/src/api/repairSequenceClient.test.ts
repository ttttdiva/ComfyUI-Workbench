import { describe, expect, it, vi } from "vitest";
import {
  autoStartBodyRepair,
  createHttpRepairSequenceApiClient,
  createRepairSequenceContinuation,
} from "./repairSequenceClient";
import type { ImageToolRunResult } from "./imageToolsClient";
import type { BodyRepairPlan } from "./imageGenerationTypes";

const plan = {
  plan_id: "brp_plan12345",
  status: "detect_queued",
  revision: 1,
  source_output_version_id: "outv_focus12345",
  source_output_id: "out_focus12345",
  source_asset_id: "ast_focus12345",
  source_checksum: "c".repeat(64),
  source_content_url: "/api/v1/assets/ast_focus12345/content",
  source_width: 640,
  source_height: 832,
  persons: [],
  warnings: [],
};

const sequence = {
  schema_version: "1.0",
  status: "body_repair",
  source_output_version_id: "outv_source12345",
  source_output_id: "out_sourcelegacy",
  source_run_id: "run_source12345",
  source_asset_id: "ast_source12345",
  source_checksum: "a".repeat(64),
  mask_asset_id: "ast_mask12345",
  mask_checksum: "b".repeat(64),
  focus_output_version_id: "outv_focus12345",
  body_repair_plan_id: "brp_plan12345",
  body_repair_status: "detect_queued",
};

describe("Repair sequence client", () => {
  it("posts the immutable source/focus identity and maps the response", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response(JSON.stringify({ sequence, plan }), { status: 202 }));
    const client = createHttpRepairSequenceApiClient({ fetchImpl });
    const response = await client.continueSequence({
      sourceOutputVersionId: "outv_source12345",
      focusOutputVersionId: "outv_focus12345",
      maskAssetId: "ast_mask12345",
      maskChecksum: "b".repeat(64),
      sourceChecksum: "a".repeat(64),
      idempotencyKey: "repair-sequence-test-001",
      focusCompositeRunId: "run_composite12345",
    });
    expect(response.sequence.status).toBe("body_repair");
    expect(response.plan.planId).toBe("brp_plan12345");
    expect(response.sequence).toEqual(expect.objectContaining({ sourceOutputId: "out_sourcelegacy", sourceRunId: "run_source12345" }));
    const body = JSON.parse(String((fetchImpl.mock.calls[0]?.[1] as RequestInit).body));
    expect(body).toMatchObject({
      source_output_version_id: "outv_source12345",
      focus_output_version_id: "outv_focus12345",
      mask_asset_id: "ast_mask12345",
      focus_composite_run_id: "run_composite12345",
    });
    expect(body.source_run_id).toBeUndefined();
  });

  it("rejects a non-Run source_run_id instead of using it for Run attestation", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response(JSON.stringify({
      sequence: { ...sequence, source_run_id: "out_not_a_run" },
      plan,
    }), { status: 202 }));
    const client = createHttpRepairSequenceApiClient({ fetchImpl });

    await expect(client.continueSequence({
      sourceOutputVersionId: "outv_source12345",
      focusOutputVersionId: "outv_focus12345",
      maskAssetId: "ast_mask12345",
      maskChecksum: "b".repeat(64),
      sourceChecksum: "a".repeat(64),
      idempotencyKey: "repair-sequence-invalid-source-run",
      focusCompositeRunId: "run_composite12345",
    })).rejects.toThrow("invalid source Run");
  });

  it("reads the bounded mask phrase catalog without inventing fallback data", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response(JSON.stringify({
      schema: "repair-mask-presets/v1",
      available: true,
      reason: "ok",
      presets: [{ id: "neutral-area", label: "Neutral area", phrase: "a neutral repair area" }],
    }), { status: 200 }));
    const client = createHttpRepairSequenceApiClient({ fetchImpl });
    const result = await client.listMaskPresets?.();
    expect(result).toEqual({
      schema: "repair-mask-presets/v1",
      available: true,
      reason: "ok",
      presets: [{ id: "neutral-area", label: "Neutral area", phrase: "a neutral repair area" }],
    });
  });

  it("keeps the manual-selection requirement visible for ambiguous targets", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response(JSON.stringify({
      detail: {
        code: "repair_target_ambiguous",
        message: "Choose a person manually.",
        manual_selection_required: true,
      },
    }), { status: 409 }));
    const client = createHttpRepairSequenceApiClient({ fetchImpl });

    await expect(client.autoSelectTarget({
      planId: "brp_plan12345",
      maskAssetId: "ast_mask12345",
      expectedRevision: 2,
    })).rejects.toThrow("manual_selection_required");
  });

  it("cancels by the durable plan key before a child Run id exists", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response(JSON.stringify(plan), { status: 200 }));
    const client = createHttpRepairSequenceApiClient({ fetchImpl });
    await client.cancelSequence?.({
      idempotencyKey: "repair-sequence-cancel-001",
      expectedRevision: 2,
    });
    expect(fetchImpl.mock.calls[0]?.[0]).toBe("/api/v1/body-repairs/sequence/cancel");
    expect(JSON.parse(String((fetchImpl.mock.calls[0]?.[1] as RequestInit).body))).toEqual({
      idempotency_key: "repair-sequence-cancel-001",
      expected_revision: 2,
    });
  });

  it.each([404, 409, 503])("preserves HTTP %i for cancellation lifecycle decisions", async (status) => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response(
      status === 503 ? "Unavailable" : JSON.stringify({ detail: "Body Repair plan not found" }),
      { status },
    ));
    const client = createHttpRepairSequenceApiClient({ fetchImpl });
    const failure = await client.cancelSequence!({ idempotencyKey: "repair-sequence-not-created" }).catch((error: unknown) => error);

    expect(failure).toBeInstanceOf(Error);
    expect(failure).toMatchObject({ status, code: status === 404 ? "not_found" : "request_error" });
    expect((failure as Error).message).toContain(`(${status})`);
  });

  it("continues one composite only once while duplicate callbacks overlap", async () => {
    let resolveRun: ((value: ImageToolRunResult) => void) | undefined;
    const api = {
      continueSequence: vi.fn().mockResolvedValue({ sequence, plan }),
      getBodyRepairPlan: vi.fn(),
      autoSelectTarget: vi.fn(),
    };
    const continueSequence = createRepairSequenceContinuation();
    const dependencies = {
      api,
      getCompositeRun: vi.fn<() => Promise<ImageToolRunResult>>(() => new Promise((resolve) => { resolveRun = resolve; })),
      sourceOutputVersionId: "outv_source12345",
      sourceChecksum: "a".repeat(64),
      maskAssetId: "ast_mask12345",
      maskChecksum: "b".repeat(64),
      idempotencyKey: "repair-sequence-overlap-001",
      focusCompositeRunId: "run_composite12345",
    };
    const first = continueSequence(dependencies);
    const second = continueSequence(dependencies);
    expect(api.continueSequence).not.toHaveBeenCalled();
    resolveRun?.({ runId: "run_composite12345", status: "succeeded", outputAssetIds: ["ast_focus12345"], outputAssetUrls: [], outputVersionIds: ["outv_focus12345"] });
    await Promise.all([first, second]);
    expect(api.continueSequence).toHaveBeenCalledTimes(1);
  });

  it("automatically selects the unique person and waits for the final output", async () => {
    const awaiting = { planId: "brp_plan12345", status: "awaiting_target", revision: 2 } as unknown as BodyRepairPlan;
    const analyzing = { planId: "brp_plan12345", status: "analyzing", revision: 3 } as unknown as BodyRepairPlan;
    const ready = { planId: "brp_plan12345", status: "ready", revision: 4, finalMaskAssetId: "ast_finalmask12345" } as unknown as BodyRepairPlan;
    const generating = { planId: "brp_plan12345", status: "generating", revision: 5 } as unknown as BodyRepairPlan;
    const completed = { planId: "brp_plan12345", status: "completed", revision: 6, resultOutputVersionId: "outv_result12345" } as unknown as BodyRepairPlan;
    const api = {
      continueSequence: vi.fn(),
      autoSelectTarget: vi.fn().mockResolvedValue(analyzing),
      getBodyRepairPlan: vi.fn()
        .mockResolvedValueOnce(ready)
        .mockResolvedValueOnce(completed),
    };
    const observed: BodyRepairPlan[] = [];
    const generated = { plan: generating, job: {} } as never;
    const result = await autoStartBodyRepair({
      api,
      plan: awaiting,
      maskAssetId: "ast_mask12345",
      generation: {} as never,
      generateBodyRepair: vi.fn().mockResolvedValue(generated),
      onPlan: (next) => observed.push(next),
      pollIntervalMs: 0,
      maxPolls: 5,
    });
    expect(api.autoSelectTarget).toHaveBeenCalledWith({ planId: "brp_plan12345", maskAssetId: "ast_mask12345", expectedRevision: 2 });
    expect(result).toBe(generated);
    expect(observed.at(-1)?.resultOutputVersionId).toBe("outv_result12345");
  });

  it("stops before generation when the ready plan requires a manual repair mask", async () => {
    const ready = {
      planId: "brp_plan_manual_mask",
      status: "ready",
      revision: 4,
      finalMaskAssetId: undefined,
      warnings: ["No safe automatic missing-body region was found. Add a repair mask manually."],
    } as unknown as BodyRepairPlan;
    const generateBodyRepair = vi.fn();

    await expect(autoStartBodyRepair({
      api: {
        continueSequence: vi.fn(),
        getBodyRepairPlan: vi.fn(),
        autoSelectTarget: vi.fn(),
      },
      plan: ready,
      maskAssetId: "ast_mask12345",
      generation: {} as never,
      generateBodyRepair,
    })).rejects.toThrow("Add a repair mask manually.");
    expect(generateBodyRepair).not.toHaveBeenCalled();
  });

  it("does not enqueue Body Repair again when a reload starts from a completed plan", async () => {
    const completed = {
      planId: "brp_plan12345",
      status: "completed",
      revision: 9,
      resultOutputVersionId: "outv_result12345",
    } as unknown as BodyRepairPlan;
    const api = {
      continueSequence: vi.fn(),
      autoSelectTarget: vi.fn(),
      getBodyRepairPlan: vi.fn(),
    };
    const generateBodyRepair = vi.fn();

    const result = await autoStartBodyRepair({
      api,
      plan: completed,
      maskAssetId: "ast_mask12345",
      generation: {} as never,
      generateBodyRepair,
    });

    expect(result).toBeUndefined();
    expect(generateBodyRepair).not.toHaveBeenCalled();
    expect(api.autoSelectTarget).not.toHaveBeenCalled();
  });

  it("keeps a cancelled plan terminal and visible without treating it as a new failure", async () => {
    const cancelled = {
      planId: "brp_plan12345",
      status: "failed",
      revision: 4,
      errorCode: "cancelled",
      errorMessage: "Body Repair cancelled by user",
    } as unknown as BodyRepairPlan;
    const generateBodyRepair = vi.fn();
    const result = await autoStartBodyRepair({
      api: {
        continueSequence: vi.fn(),
        autoSelectTarget: vi.fn(),
        getBodyRepairPlan: vi.fn(),
      },
      plan: cancelled,
      maskAssetId: "ast_mask12345",
      generation: {} as never,
      generateBodyRepair,
    });

    expect(result).toBeUndefined();
    expect(generateBodyRepair).not.toHaveBeenCalled();
  });
});
