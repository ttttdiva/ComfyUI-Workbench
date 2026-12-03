import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { DrawingPlanWorkspace } from "./DrawingPlanWorkspace";
import type { DrawingPlanApiClient } from "./api/drawingPlanClient";
import type { SavedDrawingPlan } from "./api/drawingPlanTypes";

// jsdom に Web Crypto subtle が無い環境向けの保険 (Node の実装を使う)。
if (typeof crypto === "undefined" || !crypto.subtle) {
  const { webcrypto } = await import("node:crypto");
  Object.defineProperty(globalThis, "crypto", { value: webcrypto, configurable: true });
}

const savedPlan: SavedDrawingPlan = {
  sequence_id: "seq-1",
  sequence_revision: 4,
  plan_revision: 2,
  plan_sha256: "plan-sha-1",
  plan: {
    schema: "drawing_plan.v1",
    plan_id: "dp1",
    revision: 2,
    sha256: "plan-sha-1",
    title: "保存済み計画",
    mode: "manga",
    render_method: "page_direct",
    dialogue_policy: "faithful",
    source_ranges: [],
    characters: [{ id: "ch1", name: "旅人" }],
    utterances: [],
    pages: [
      {
        id: "pg1",
        ordinal: 1,
        reading_direction: "rtl",
        panels: [{ id: "pn1", reading_order: 1, instant: "旅人が振り返る", appearances: [], dialogues: [] }],
      },
    ],
    adaptation_decisions: [],
    utterance_inventory_status: "partial",
    unconfirmed_utterances: [],
  },
};

function createFakeClient(overrides: Partial<DrawingPlanApiClient> = {}): DrawingPlanApiClient {
  return {
    probeAvailability: vi.fn(async () => ({
      planning: "unregistered" as const,
      prepare: "unregistered" as const,
      execute: "unregistered" as const,
      jobs: "unregistered" as const,
      checkedAt: "2026-11-07T00:00:00Z",
    })),
    getDrawingPlan: vi.fn(async () => savedPlan),
    saveDrawingPlan: vi.fn(async () => savedPlan),
    validateDrawingPlan: vi.fn(async () => ({ valid: true, errors: [], needs_confirmation: [] })),
    planDrawingPlan: vi.fn(async () => {
      throw new Error("plan not expected in this test");
    }),
    getDrawingPlanJob: vi.fn(async () => ({ job_id: "job-1", status: "succeeded" })),
    prepareDrawingPlanExecution: vi.fn(async () => {
      throw new Error("prepare not expected in this test");
    }),
    executeDrawingPlan: vi.fn(async () => {
      throw new Error("execute not expected in this test");
    }),
    ...overrides,
  };
}


describe("DrawingPlanWorkspace durable execution review", () => {
  it("keeps an unknown execution operation identity across unmount and recovery", async () => {
    localStorage.clear();
    const executeDrawingPlan = vi.fn(async (_id: string, _input: Parameters<DrawingPlanApiClient["executeDrawingPlan"]>[1]) => ({
      sequence_id: "seq-1", sequence_revision: 4, plan_revision: 2,
      plan_sha256: "plan-sha-1", status: "unknown", pages: [{page_id: "pg1", status: "unknown"}],
    }));
    const client = createFakeClient({
      probeAvailability: vi.fn(async () => ({planning:"registered",prepare:"registered",execute:"registered",jobs:"registered",checkedAt:"2026-11-07T00:00:00Z"} as const)),
      prepareDrawingPlanExecution: vi.fn(async () => ({sequence_id:"seq-1",sequence_revision:4,plan_revision:2,plan_sha256:"plan-sha-1",status:"prepared",pages:[{page_id:"pg1",status:"prepared"}]})),
      executeDrawingPlan,
    });
    async function ready() {
      const view = render(<DrawingPlanWorkspace client={client} sequenceId="seq-1" sequenceRevision={4} />);
      await screen.findByText(/保存済み rev 2/);
      fireEvent.click(screen.getByRole("button", {name:/生成準備を確認/}));
      await screen.findByText(/準備結果: prepared/);
      fireEvent.click(screen.getByRole("button", {name:"この計画で生成を確認する"}));
      await waitFor(() => expect(screen.getByRole("button",{name:"生成を実行"})).not.toBeDisabled());
      return view;
    }
    const first = await ready();
    fireEvent.click(screen.getByRole("button",{name:"生成を実行"}));
    await waitFor(() => expect(executeDrawingPlan).toHaveBeenCalledTimes(1));
    await screen.findByText(/生成の結果が不明です/);
    const firstKey = executeDrawingPlan.mock.calls[0][1].operation_idempotency_key;
    first.unmount();
    const second = await ready();
    fireEvent.click(screen.getByRole("button",{name:"生成を実行"}));
    await waitFor(() => expect(executeDrawingPlan).toHaveBeenCalledTimes(2));
    expect(executeDrawingPlan.mock.calls[1][1].operation_idempotency_key).toBe(firstKey);
    second.unmount();
    localStorage.clear();
  });
});
