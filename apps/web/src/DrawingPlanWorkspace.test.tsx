import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { DrawingPlanWorkspace, type DrawingPlanWorkspaceProps } from "./DrawingPlanWorkspace";
import { DrawingPlanApiError, type DrawingPlanApiClient } from "./api/drawingPlanClient";
import type { DrawingPlanExecuteInput, SavedDrawingPlan } from "./api/drawingPlanTypes";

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

beforeEach(() => {
  localStorage.clear();
});

describe("DrawingPlanWorkspace", () => {
  it("loads the saved plan and shows unregistered planning as unavailable instead of faking success", async () => {
    const client = createFakeClient();
    render(<DrawingPlanWorkspace client={client} sequenceId="seq-1" sequenceRevision={4} />);

    expect(await screen.findByText(/保存済み rev 2/)).toBeInTheDocument();
    expect(screen.getByLabelText("コマ pn1 の描く一瞬")).toHaveValue("旅人が振り返る");
    const planButton = screen.getByRole("button", { name: "計画を生成" });
    expect(planButton).toBeDisabled();
    expect(screen.getByText(/計画生成 API は未対応/)).toBeInTheDocument();
  });

  it("builds a manuscript from pasted text and keeps a generated plan as an unsaved candidate", async () => {
    const candidatePlan = { ...savedPlan.plan, plan_id: "dp-candidate", sha256: undefined, revision: undefined };
    const client = createFakeClient({
      probeAvailability: vi.fn(async () => ({
        planning: "registered" as const,
        prepare: "unregistered" as const,
        execute: "unregistered" as const,
        jobs: "registered" as const,
        checkedAt: "2026-11-07T00:00:00Z",
      })),
      getDrawingPlan: vi.fn(async () => null),
      planDrawingPlan: vi.fn(async () => ({
        plan: candidatePlan,
        plan_id: "dp-candidate",
        sequence_id: "seq-1",
        sequence_revision: 4,
        source: { provider_id: "provider-1", model_id: "model-1" },
      })),
    });
    render(<DrawingPlanWorkspace client={client} sequenceId="seq-1" sequenceRevision={4} />);

    expect(await screen.findByText("未保存")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("原稿の全文"), { target: { value: "朝日が昇る。" } });
    fireEvent.click(screen.getByRole("button", { name: "原稿を取り込む" }));
    expect(await screen.findByText(/選択 6 \/ 全 6 文字/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "計画を生成" }));
    expect(await screen.findByText(/計画候補 \(未保存\) です/)).toBeInTheDocument();
    expect(client.planDrawingPlan).toHaveBeenCalledTimes(1);
    const planInput = (client.planDrawingPlan as ReturnType<typeof vi.fn>).mock.calls[0][1] as {
      source_ranges: Array<{ start: number; end: number }>;
      operation_idempotency_key?: string;
    };
    expect(planInput.source_ranges).toEqual([expect.objectContaining({ start: 0, end: 6 })]);
    expect(planInput.operation_idempotency_key).toEqual(expect.any(String));
  });

  it("marks edits as unsaved and saves against the loaded sequence revision", async () => {
    const client = createFakeClient();
    render(<DrawingPlanWorkspace client={client} sequenceId="seq-1" sequenceRevision={4} />);
    expect(await screen.findByText(/保存済み rev 2/)).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("計画タイトル"), { target: { value: "新しい題" } });
    expect(await screen.findByText(/未保存の変更があります/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "保存する" }));
    await waitFor(() => expect(client.saveDrawingPlan).toHaveBeenCalledTimes(1));
    const saveInput = (client.saveDrawingPlan as ReturnType<typeof vi.fn>).mock.calls[0][1] as { sequence_revision: number };
    expect(saveInput.sequence_revision).toBe(4);
    expect(await screen.findByText(/計画を保存しました/)).toBeInTheDocument();
  });

  it("requires fresh approval and a matching prepare before execute", async () => {
    const client = createFakeClient({
      probeAvailability: vi.fn(async () => ({
        planning: "registered" as const,
        prepare: "registered" as const,
        execute: "registered" as const,
        jobs: "registered" as const,
        checkedAt: "2026-11-07T00:00:00Z",
      })),
      prepareDrawingPlanExecution: vi.fn(async () => ({
        sequence_id: "seq-1",
        sequence_revision: 4,
        plan_revision: 2,
        plan_sha256: "plan-sha-1",
        status: "prepared",
        pages: [{ page_id: "pg1", status: "prepared" }],
      })),
      executeDrawingPlan: vi.fn(async () => ({
        sequence_id: "seq-1",
        sequence_revision: 4,
        plan_revision: 2,
        plan_sha256: "plan-sha-1",
        status: "queued",
        pages: [{ page_id: "pg1", status: "queued", run_id: "run-1" }],
      })),
    });
    render(<DrawingPlanWorkspace client={client} sequenceId="seq-1" sequenceRevision={4} />);
    expect(await screen.findByText(/保存済み rev 2/)).toBeInTheDocument();

    const executeButton = screen.getByRole("button", { name: "生成を実行" });
    expect(executeButton).toBeDisabled();
    expect(screen.getByText(/初回計画確認が古くなっています/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /生成準備を確認/ }));
    expect(await screen.findByText(/準備結果: prepared/)).toBeInTheDocument();
    expect(executeButton).toBeDisabled();

    fireEvent.click(screen.getByRole("button", { name: "この計画で生成を確認する" }));
    await waitFor(() => expect(executeButton).not.toBeDisabled());

    fireEvent.click(executeButton);
    await waitFor(() => expect(client.executeDrawingPlan).toHaveBeenCalledTimes(1));
    expect(await screen.findByText(/実行結果: queued/)).toBeInTheDocument();
  });

  it("distinguishes adopted outputs from candidates", async () => {
    const client = createFakeClient();
    render(
      <DrawingPlanWorkspace
        client={client}
        sequenceId="seq-1"
        sequenceRevision={4}
        adoptionItems={[
          {
            itemId: "item1",
            adoptedOutputVersionId: "ov-adopted",
            runs: [{ runId: "run1", status: "succeeded", outputs: [{ outputVersionId: "ov-adopted" }, { outputVersionId: "ov-candidate" }] }],
          },
        ]}
      />,
    );
    expect(await screen.findByText(/保存済み rev 2/)).toBeInTheDocument();
    expect(screen.getByText("採用済み")).toBeInTheDocument();
    expect(screen.getByText(/item1: ov-adopted/)).toBeInTheDocument();
    expect(screen.getByText(/item1: ov-candidate/)).toBeInTheDocument();
  });
});

describe("DrawingPlanWorkspace execute flow (review fixes)", () => {
  const registeredAvailability = {
    planning: "registered" as const,
    prepare: "registered" as const,
    execute: "registered" as const,
    jobs: "registered" as const,
    checkedAt: "2026-11-07T00:00:00Z",
  };
  const prepareResult = {
    sequence_id: "seq-1",
    sequence_revision: 4,
    plan_revision: 2,
    plan_sha256: "plan-sha-1",
    status: "prepared",
    pages: [{ page_id: "pg1", status: "prepared" }],
  };

  async function renderPreparedAndApproved(overrides: Partial<DrawingPlanApiClient>) {
    const client = createFakeClient({
      probeAvailability: vi.fn(async () => registeredAvailability),
      prepareDrawingPlanExecution: vi.fn(async () => prepareResult),
      ...overrides,
    });
    render(<DrawingPlanWorkspace client={client} sequenceId="seq-1" sequenceRevision={4} />);
    expect(await screen.findByText(/保存済み rev 2/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /生成準備を確認/ }));
    expect(await screen.findByText(/準備結果: prepared/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "この計画で生成を確認する" }));
    const executeButton = screen.getByRole("button", { name: "生成を実行" });
    await waitFor(() => expect(executeButton).not.toBeDisabled());
    return { client, executeButton };
  }

  it("sends the first-plan approval as confirm=true and reuses the same operation key after an unknown result", async () => {
    const executeDrawingPlan = vi
      .fn()
      .mockResolvedValueOnce({
        sequence_id: "seq-1",
        sequence_revision: 4,
        plan_revision: 2,
        plan_sha256: "plan-sha-1",
        status: "unknown",
        pages: [{ page_id: "pg1", status: "unknown" }],
      })
      .mockResolvedValueOnce({
        sequence_id: "seq-1",
        sequence_revision: 4,
        plan_revision: 2,
        plan_sha256: "plan-sha-1",
        status: "done",
        pages: [{ page_id: "pg1", status: "reused", run_id: "run-1" }],
      });
    const { executeButton } = await renderPreparedAndApproved({ executeDrawingPlan });

    fireEvent.click(executeButton);
    await waitFor(() => expect(executeDrawingPlan).toHaveBeenCalledTimes(1));
    const firstInput = executeDrawingPlan.mock.calls[0][1] as { confirm?: boolean; operation_idempotency_key?: string };
    // 警告 0 件でも初回承認が confirm として送られる (needs_confirmation へ戻らない)。
    expect(firstInput.confirm).toBe(true);
    expect(firstInput.operation_idempotency_key).toEqual(expect.any(String));
    expect(await screen.findByText(/生成の結果が不明です/)).toBeInTheDocument();
    expect(screen.queryByText(/生成を実行キューへ入れました/)).not.toBeInTheDocument();

    // 結果不明のまま同じ条件で再実行すると、同じ操作キーで照会する。
    fireEvent.click(executeButton);
    await waitFor(() => expect(executeDrawingPlan).toHaveBeenCalledTimes(2));
    const secondInput = executeDrawingPlan.mock.calls[1][1] as { operation_idempotency_key?: string };
    expect(secondInput.operation_idempotency_key).toBe(firstInput.operation_idempotency_key);
    expect(await screen.findByText(/生成をキューへ入れました/)).toBeInTheDocument();
  });

  it("does not claim queued when execute returns needs_confirmation", async () => {
    const executeDrawingPlan = vi.fn(async () => ({
      sequence_id: "seq-1",
      sequence_revision: 4,
      plan_revision: 2,
      plan_sha256: "plan-sha-1",
      status: "needs_confirmation",
      needs_confirmation: [{ message: "発話一覧の確認が必要です" }],
      pages: [],
    }));
    const { executeButton } = await renderPreparedAndApproved({ executeDrawingPlan });

    fireEvent.click(executeButton);
    await waitFor(() => expect(executeDrawingPlan).toHaveBeenCalledTimes(1));
    expect(await screen.findByText(/確認が必要なため、生成はキューへ入れていません/)).toBeInTheDocument();
    expect(screen.getByText(/要確認: 発話一覧の確認が必要です/)).toBeInTheDocument();
    expect(screen.queryByText(/生成を実行キューへ入れました/)).not.toBeInTheDocument();
  });

  it("blocks execute with stale prepare pins after the image model changes", async () => {
    const executeDrawingPlan = vi.fn(async () => {
      throw new Error("execute must not be called with stale pins");
    });
    const { executeButton } = await renderPreparedAndApproved({ executeDrawingPlan });

    fireEvent.change(screen.getByLabelText("画像モデル選択 ID"), { target: { value: "sel-x" } });
    // モデル変更で承認も失効するので、先に再承認する。
    fireEvent.click(await screen.findByRole("button", { name: "この計画で生成を確認する" }));
    await waitFor(() =>
      expect(screen.getByText(/生成準備 \(prepare\) が現在の計画・対象ページ・画像モデルと一致しません/)).toBeInTheDocument(),
    );
    expect(executeButton).toBeDisabled();
    expect(executeDrawingPlan).not.toHaveBeenCalled();
  });
});
describe("DrawingPlanWorkspace durable execution record and page-item connection (H)", () => {
  const registeredAvailability = {
    planning: "registered" as const,
    prepare: "registered" as const,
    execute: "registered" as const,
    jobs: "registered" as const,
    checkedAt: "2026-11-07T00:00:00Z",
  };
  const prepareResult = {
    sequence_id: "seq-1",
    sequence_revision: 4,
    plan_revision: 2,
    plan_sha256: "plan-sha-1",
    status: "prepared",
    pages: [{ page_id: "pg1", status: "prepared" }],
  };

  async function renderPreparedAndApproved(
    overrides: Partial<DrawingPlanApiClient> = {},
    props: Partial<DrawingPlanWorkspaceProps> = {},
  ) {
    const client = createFakeClient({
      probeAvailability: vi.fn(async () => registeredAvailability),
      prepareDrawingPlanExecution: vi.fn(async () => prepareResult),
      ...overrides,
    });
    const view = render(<DrawingPlanWorkspace client={client} sequenceId="seq-1" sequenceRevision={4} {...props} />);
    expect(await screen.findByText(/保存済み rev 2/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /生成準備を確認/ }));
    expect(await screen.findByText(/準備結果: prepared/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "この計画で生成を確認する" }));
    const executeButton = screen.getByRole("button", { name: "生成を実行" });
    await waitFor(() => expect(executeButton).not.toBeDisabled());
    return { client, executeButton, view };
  }

  const unknownExecute = () =>
    vi.fn(async (_sequenceId: string, _input: DrawingPlanExecuteInput) => ({
      sequence_id: "seq-1",
      sequence_revision: 4,
      plan_revision: 2,
      plan_sha256: "plan-sha-1",
      status: "unknown",
      pages: [{ page_id: "pg1", status: "unknown" }],
    }));

  it("reuses the same operation key across unmount and remount for the same scope", async () => {
    const scope = { workspaceId: "ws-1", projectId: "pj-1", principalId: "pr-1" };
    const executeDrawingPlan = unknownExecute();
    const first = await renderPreparedAndApproved({ executeDrawingPlan }, { executionScope: scope });
    fireEvent.click(first.executeButton);
    await waitFor(() => expect(executeDrawingPlan).toHaveBeenCalledTimes(1));
    const firstKey = executeDrawingPlan.mock.calls[0][1].operation_idempotency_key;
    expect(await screen.findByText(/生成の結果が不明です/)).toBeInTheDocument();
    first.view.unmount();

    const second = await renderPreparedAndApproved({ executeDrawingPlan }, { executionScope: scope });
    fireEvent.click(second.executeButton);
    await waitFor(() => expect(executeDrawingPlan).toHaveBeenCalledTimes(2));
    expect(executeDrawingPlan.mock.calls[1][1].operation_idempotency_key).toBe(firstKey);
    second.view.unmount();
  });

  it("does not reuse the operation key when the execution scope differs", async () => {
    const scopeA = { workspaceId: "ws-1", projectId: "pj-1", principalId: "pr-1" };
    const scopeB = { workspaceId: "ws-1", projectId: "pj-1", principalId: "pr-2" };
    const executeDrawingPlan = unknownExecute();
    const first = await renderPreparedAndApproved({ executeDrawingPlan }, { executionScope: scopeA });
    fireEvent.click(first.executeButton);
    await waitFor(() => expect(executeDrawingPlan).toHaveBeenCalledTimes(1));
    const firstKey = executeDrawingPlan.mock.calls[0][1].operation_idempotency_key;
    first.view.unmount();

    const second = await renderPreparedAndApproved({ executeDrawingPlan }, { executionScope: scopeB });
    fireEvent.click(second.executeButton);
    await waitFor(() => expect(executeDrawingPlan).toHaveBeenCalledTimes(2));
    expect(executeDrawingPlan.mock.calls[1][1].operation_idempotency_key).not.toBe(firstKey);
    second.view.unmount();
  });

  it("does not send when the durable record cannot be saved", async () => {
    const executeDrawingPlan = unknownExecute();
    // jsdom では localStorage インスタンスへの spy は攔截されないため prototype を spy する。
    const setItemSpy = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("denied");
    });
    try {
      const { executeButton } = await renderPreparedAndApproved({ executeDrawingPlan });
      fireEvent.click(executeButton);
      expect(await screen.findByText(/実行要求の記録を保存できませんでした/)).toBeInTheDocument();
      expect(executeDrawingPlan).not.toHaveBeenCalled();
    } finally {
      setItemSpy.mockRestore();
    }
  });

  it("ensures page items before saving and uses the advanced sequence revision", async () => {
    const onEnsurePlanPageItems = vi.fn(async () => ({ addedItemIds: ["sqi_pg1"], sequenceRevision: 5 }));
    const client = createFakeClient();
    render(
      <DrawingPlanWorkspace client={client} sequenceId="seq-1" sequenceRevision={4} onEnsurePlanPageItems={onEnsurePlanPageItems} />,
    );
    expect(await screen.findByText(/保存済み rev 2/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("計画タイトル"), { target: { value: "新しい題" } });
    fireEvent.click(screen.getByRole("button", { name: "保存する" }));
    await waitFor(() => expect(client.saveDrawingPlan).toHaveBeenCalledTimes(1));
    expect(onEnsurePlanPageItems).toHaveBeenCalledTimes(1);
    expect(onEnsurePlanPageItems).toHaveBeenCalledWith([{ id: "pg1", ordinal: 1 }]);
    const saveInput = (client.saveDrawingPlan as ReturnType<typeof vi.fn>).mock.calls[0][1] as { sequence_revision: number };
    expect(saveInput.sequence_revision).toBe(5);
    expect(await screen.findByText(/ページ項目 sqi_pg1 を Sequence へ対応付けました/)).toBeInTheDocument();
  });

  it("still saves when page-item ensure fails and reports it as a remaining item", async () => {
    const onEnsurePlanPageItems = vi.fn(async () => {
      throw new Error("Sequence が変更されています");
    });
    const client = createFakeClient();
    render(
      <DrawingPlanWorkspace client={client} sequenceId="seq-1" sequenceRevision={4} onEnsurePlanPageItems={onEnsurePlanPageItems} />,
    );
    expect(await screen.findByText(/保存済み rev 2/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("計画タイトル"), { target: { value: "新しい題" } });
    fireEvent.click(screen.getByRole("button", { name: "保存する" }));
    await waitFor(() => expect(client.saveDrawingPlan).toHaveBeenCalledTimes(1));
    const saveInput = (client.saveDrawingPlan as ReturnType<typeof vi.fn>).mock.calls[0][1] as { sequence_revision: number };
    expect(saveInput.sequence_revision).toBe(4);
    expect(await screen.findByText(/ページ項目の対応付けに失敗しました/)).toBeInTheDocument();
    expect(await screen.findByText(/計画を保存しました/)).toBeInTheDocument();
  });
});

describe("DrawingPlanWorkspace unknown endpoint state (H successor)", () => {
  const unknownAvailability = {
    planning: "unknown" as const,
    prepare: "unknown" as const,
    execute: "unknown" as const,
    jobs: "unknown" as const,
    checkedAt: "2026-11-07T00:00:00Z",
  };

  it("shows 未確定 for unknown endpoints, keeps operation buttons enabled, and marks planning registered after a formal 201 response", async () => {
    const candidatePlan = { ...savedPlan.plan, plan_id: "dp-candidate", sha256: undefined, revision: undefined };
    const client = createFakeClient({
      probeAvailability: vi.fn(async () => unknownAvailability),
      getDrawingPlan: vi.fn(async () => null),
      planDrawingPlan: vi.fn(async () => ({
        plan: candidatePlan,
        plan_id: "dp-candidate",
        sequence_id: "seq-1",
        sequence_revision: 4,
        source: { provider_id: "provider-1", model_id: "model-1" },
      })),
    });
    render(<DrawingPlanWorkspace client={client} sequenceId="seq-1" sequenceRevision={4} />);

    expect(await screen.findByText("未保存")).toBeInTheDocument();
    expect(screen.getByText("計画生成: 未確定")).toBeInTheDocument();
    expect(screen.getByText("生成準備: 未確定")).toBeInTheDocument();
    expect(screen.getByText(/計画生成 API の登録状態は未確定です/)).toBeInTheDocument();
    // 計画ボタンは原稿が無いと無効 (endpoint とは無関係)。原稿を取り込んでから有効を確認する。
    // 生成準備ボタンは保存済み計画がある場合だけ表示されるため、ここでは assert しない。

    fireEvent.change(screen.getByLabelText("原稿の全文"), { target: { value: "朝日が昇る。" } });
    fireEvent.click(screen.getByRole("button", { name: "原稿を取り込む" }));
    expect(await screen.findByText(/選択 6 \/ 全 6 文字/)).toBeInTheDocument();

    const planButton = screen.getByRole("button", { name: "計画を生成" });
    expect(planButton).not.toBeDisabled();

    fireEvent.click(planButton);
    expect(await screen.findByText(/計画候補 \(未保存\) です/)).toBeInTheDocument();
    expect(screen.getByText("計画生成: 利用可")).toBeInTheDocument();
    expect(screen.queryByText(/計画生成 API の登録状態は未確定です/)).not.toBeInTheDocument();
  });

  it("marks planning unregistered when the explicit plan operation answers with the unregistered error", async () => {
    const client = createFakeClient({
      probeAvailability: vi.fn(async () => unknownAvailability),
      planDrawingPlan: vi.fn(async () => {
        throw new DrawingPlanApiError(405, "drawing_plan_endpoint_unregistered", "endpoint not registered", false);
      }),
    });
    render(<DrawingPlanWorkspace client={client} sequenceId="seq-1" sequenceRevision={4} />);
    expect(await screen.findByText(/保存済み rev 2/)).toBeInTheDocument();
    expect(screen.getByText("計画生成: 未確定")).toBeInTheDocument();
    // 保存済み計画がある場合、生成準備ボタンは未確定でも有効である。
    expect(screen.getByRole("button", { name: /生成準備を確認/ })).not.toBeDisabled();

    fireEvent.change(screen.getByLabelText("原稿の全文"), { target: { value: "朝日が昇る。" } });
    fireEvent.click(screen.getByRole("button", { name: "原稿を取り込む" }));
    expect(await screen.findByText(/選択 6 \/ 全 6 文字/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "計画を生成" }));
    expect(await screen.findByText("計画生成: 未対応")).toBeInTheDocument();
    expect(screen.getByText(/計画生成 API は未対応/)).toBeInTheDocument();
  });

  it("keeps planning unknown when the explicit plan operation answers 404 not_found", async () => {
    // 実環境では Sequence 欠落とルート欠落が同じ 404 envelope になるため、
    // 404 not_found は登録の有無を確定しない (未確定のまま)。
    const client = createFakeClient({
      probeAvailability: vi.fn(async () => unknownAvailability),
      planDrawingPlan: vi.fn(async () => {
        throw new DrawingPlanApiError(404, "not_found", "request rejected", false);
      }),
    });
    render(<DrawingPlanWorkspace client={client} sequenceId="seq-1" sequenceRevision={4} />);
    expect(await screen.findByText(/保存済み rev 2/)).toBeInTheDocument();
    expect(screen.getByText("計画生成: 未確定")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("原稿の全文"), { target: { value: "朝日が昇る。" } });
    fireEvent.click(screen.getByRole("button", { name: "原稿を取り込む" }));
    expect(await screen.findByText(/選択 6 \/ 全 6 文字/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "計画を生成" }));
    expect(await screen.findByText(/request rejected/)).toBeInTheDocument();
    expect(screen.getByText("計画生成: 未確定")).toBeInTheDocument();
    expect(screen.getByText(/計画生成 API の登録状態は未確定です/)).toBeInTheDocument();
  });
});
