import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { DrawingPlanWorkspace, type DrawingPlanWorkspaceProps } from "./DrawingPlanWorkspace";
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

import { DrawingPlanApiError } from "./api/drawingPlanClient";
const available = {planning:"registered" as const,prepare:"registered" as const,execute:"registered" as const,jobs:"registered" as const,checkedAt:"2026-11-07T00:00:00Z"};
beforeEach(()=>localStorage.clear());
async function startPlan(client: DrawingPlanApiClient) {
 render(<DrawingPlanWorkspace client={client} sequenceId="seq-1" sequenceRevision={4}/>);
 await screen.findByText("未保存");
 fireEvent.change(screen.getByLabelText("原稿の全文"),{target:{value:"朝日が昇る。"}});
 fireEvent.click(screen.getByRole("button",{name:"原稿を取り込む"}));
 await screen.findByText(/選択 6 \/ 全 6 文字/);
 fireEvent.click(screen.getByRole("button",{name:"計画を生成"}));
}
it("C201 saved source revision is carried into candidate save",async()=>{
 const client=createFakeClient({probeAvailability:vi.fn(async()=>available),getDrawingPlan:vi.fn(async()=>null),planDrawingPlan:vi.fn(async(_id,input)=>({plan:{...savedPlan.plan,source_document:input.source_document},plan_id:"dp1",sequence_id:"seq-1",sequence_revision:5}))});
 await startPlan(client);await screen.findByText(/計画候補 \(未保存\) です/);
 fireEvent.click(screen.getByRole("button",{name:"保存する"}));
 await waitFor(()=>expect(client.saveDrawingPlan).toHaveBeenCalledTimes(1));
 expect(vi.mocked(client.saveDrawingPlan).mock.calls[0][1].sequence_revision).toBe(5);
});
it("C202 saved handle is carried into the same job recovery",async()=>{
 const plan=vi.fn().mockRejectedValueOnce(new DrawingPlanApiError(202,"drawing_plan_planning_pending","pending",true,{job_id:"job-1",sequence_revision:5,source_snapshot_sha256:"source-sha"},"job-1")).mockResolvedValueOnce({plan:savedPlan.plan,plan_id:"dp1",sequence_id:"seq-1",sequence_revision:5});
 const client=createFakeClient({probeAvailability:vi.fn(async()=>available),getDrawingPlan:vi.fn(async()=>null),planDrawingPlan:plan});
 await startPlan(client);await screen.findByText(/ジョブの状態を確認してから復旧/);
 const buttons=screen.getAllByRole("button"); const check=buttons.find(b=>/ジョブ/.test(b.textContent??"")&&/確認/.test(b.textContent??"")); expect(check).toBeTruthy(); fireEvent.click(check!);
 await waitFor(()=>expect(plan).toHaveBeenCalledTimes(2));
 expect(plan.mock.calls[1][1].recovery_job_id).toBe("job-1");expect(plan.mock.calls[1][1].sequence_revision).toBe(5);
});
