import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { StoryboardAutomationPanel } from "./StoryboardAutomationPanel";
import { createStoryboardAutomationClient, type StoryboardAutomationClient } from "./api/storyboardAutomationClient";
import type { SequenceSnapshot } from "./api/sequenceTypes";

const snapshot = (id: string) => ({ id, revision: 1, imageModelSelectionId: "model", variables: {}, items: [], character: {}, title: "", summary: "", status: "draft", commonPresets: {}, commonOverrides: {} } as SequenceSnapshot);
const deferred = <T,>() => { let resolve!: (value: T) => void; const promise = new Promise<T>((r) => { resolve = r; }); return { promise, resolve }; };
const api = (): StoryboardAutomationClient => ({ get: vi.fn(async () => null), start: vi.fn(async (id) => ({ sequence_id: id, stage: "generating" })), resume: vi.fn(async (id) => ({ sequence_id: id, stage: "generating" })), schedule: vi.fn(async (id) => ({ sequence_id: id, stage: "scheduled" })) });
const capability = { key: "llm", label: "既存モデル", enabled: true, verification: "configured" as const, providerId: "provider", modelId: "model", configured: true, available: true, providerKind: "local_openai" as const, requiresExternalEgress: false };
const capabilityClient = { getCapabilities: async () => [capability] };
const props = (client: StoryboardAutomationClient, id = "seq_a") => ({ client, assistantCapabilitiesClient: capabilityClient, storyboard: snapshot(id), saveDraft: async () => snapshot(id), refresh: async () => {}, canStart: true });
const startButton = () => screen.getByRole("button", { name: "生成を開始" });

describe("Storyboard自動実行", () => {
  it("生成枚数は6を既定とし、1〜128の入力を送信する", async () => {
    const a = api();
    render(<StoryboardAutomationPanel {...props(a)} />);
    const count = screen.getByLabelText("生成枚数");
    expect(count).toHaveValue(6);
    await waitFor(() => expect(startButton()).not.toBeDisabled());
    for (const value of [0, 129]) {
      fireEvent.change(count, { target: { value: String(value) } });
      expect(startButton()).toBeDisabled();
    }
    for (const value of [1, 128]) {
      fireEvent.change(count, { target: { value: String(value) } });
      expect(startButton()).not.toBeDisabled();
    }
    fireEvent.click(startButton());
    await waitFor(() => expect(a.start).toHaveBeenCalledWith("seq_a", expect.objectContaining({ planner_scene_count: 128 })));
  });
  it("古いscopeの応答を表示せず、定期設定は明示保存まで送信しない", async () => {
    const old = deferred<{ sequence_id: string; stage: string }>(); const a = api(); const b = api();
    vi.mocked(a.get).mockReturnValue(old.promise);
    const view = render(<StoryboardAutomationPanel {...props(a)} />);
    view.rerender(<StoryboardAutomationPanel {...props(b, "seq_b")} />);
    old.resolve({ sequence_id: "seq_a", stage: "completed" });
    await waitFor(() => expect(b.get).toHaveBeenCalledWith("seq_b"));
    expect(b.schedule).not.toHaveBeenCalled();
    expect(screen.queryByText(/状態:/)).toBeNull();
  });
  it("重複操作を防ぎ、失敗を表示して再操作を可能にする", async () => {
    const a = api(); const pending = deferred<never>(); vi.mocked(a.start).mockReturnValueOnce(pending.promise).mockRejectedValueOnce(new Error("接続失敗"));
    render(<StoryboardAutomationPanel {...props(a)} />);
    const button = startButton();
    await waitFor(() => expect(button).not.toBeDisabled());
    fireEvent.click(button); fireEvent.click(button);
    await waitFor(() => expect(a.start).toHaveBeenCalledTimes(1));
    pending.resolve({ sequence_id: "seq_a", stage: "generating" } as never);
    await waitFor(() => expect(button).not.toBeDisabled());
    fireEvent.click(button);
    await screen.findByRole("alert");
    expect(screen.getByRole("alert")).toHaveTextContent("接続失敗");
    expect(button).not.toBeDisabled();
  });
  it("認証とAPIエラーを維持し、不正な成功応答を拒否する", async () => {
    const fetchImpl = vi.fn().mockResolvedValueOnce(new Response(JSON.stringify({ detail: { code: "busy", message: "使用中" } }), { status: 409 })).mockResolvedValueOnce(new Response("{}", { status: 200 }));
    const client = createStoryboardAutomationClient({ getToken: () => "test-token", fetchImpl });
    await expect(client.resume("seq_a")).rejects.toThrow("使用中");
    expect(new Headers(fetchImpl.mock.calls[0][1].headers).get("Authorization")).toBe("Bearer test-token");
    await expect(client.get("seq_a")).rejects.toThrow("応答が不正");
  });
  it("シナリオ先行の新stageと場面割当てを表示する", async () => {
    const a = api();
    vi.mocked(a.get).mockResolvedValue({ sequence_id: "seq_a", stage: "waiting_dependency", dependency: "storyboard_scenario", scene_selection: [{ ordinal: 1, pose: "抱き合う", pose_slug: "hug", pose_template_applied: false, outfit_state: { state: "着衣" }, party_size: 2 }] });
    render(<StoryboardAutomationPanel {...props(a)} />);
    expect(await screen.findByText(/待機: storyboard_scenario（シナリオ\/場面選定のLLM応答）/)).toBeInTheDocument();
    expect(screen.getByText(/場面 1: 体位 抱き合う \(hug\) \/ 衣装状態 着衣 \/ 2人 \/ pose template: 未適用/)).toBeInTheDocument();
    vi.mocked(a.resume).mockResolvedValueOnce({ sequence_id: "seq_a", stage: "scene_selecting" });
    fireEvent.click(screen.getByRole("button", { name: "途中から再開" }));
    await waitFor(() => expect(screen.getByText(/状態: scene_selecting（場面選定中）/)).toBeInTheDocument());
  });
  it("失敗後に再開し、定期設定は保存だけを送る", async () => {
    const a = api();
    vi.mocked(a.get).mockResolvedValue({ sequence_id: "seq_a", stage: "failed", last_error: { code: "review_failed" } });
    vi.mocked(a.resume).mockRejectedValueOnce(new Error("一時エラー")).mockResolvedValueOnce({ sequence_id: "seq_a", stage: "generating" });
    render(<StoryboardAutomationPanel {...props(a)} />);
    await screen.findByText(/review_failed/);
    fireEvent.click(screen.getByRole("button", { name: "途中から再開" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("一時エラー");
    fireEvent.click(screen.getByRole("button", { name: "途中から再開" }));
    await waitFor(() => expect(screen.getByText(/状態: generating/)).toBeInTheDocument());
    fireEvent.click(screen.getByLabelText("有効"));
    expect(a.schedule).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "定期設定を保存" }));
    await waitFor(() => expect(a.schedule).toHaveBeenCalledWith("seq_a", expect.objectContaining({ enabled: true, interval_seconds: 3600 })));
    expect(a.start).not.toHaveBeenCalled();
  });
  it("既存LLM一覧の選択を企画と評価へ渡し、空の企画は再企画しない", async () => {
    const a = api();
    render(<StoryboardAutomationPanel {...props(a)} assistantCapabilitiesClient={{ getCapabilities: async () => [capability] }} />);
    fireEvent.change(screen.getByLabelText("指示"), { target: { value: "成人の風景画" } });
    await screen.findByRole("option", { name: "既存モデル" });
    fireEvent.change(screen.getByLabelText("企画LLM"), { target: { value: "llm" } });
    fireEvent.click(screen.getByLabelText("画像評価を使用"));
    fireEvent.change(screen.getByLabelText("評価LLM"), { target: { value: "llm" } });
    fireEvent.click(startButton());
    await waitFor(() => expect(a.start).toHaveBeenCalledWith("seq_a", expect.objectContaining({ planner_provider_id: "provider", planner_model_id: "model", review_provider_id: "provider", review_model_id: "model" })));
  });
  it("86 previewのSHAを認証付きimportへ渡す", async () => {
    const sha = "a".repeat(64);
    const fetchImpl = vi.fn().mockResolvedValueOnce(new Response(JSON.stringify({ provenance: { novel_graph: { sha256: sha } }, planner_material_metadata: { episodes: [] } }), { status: 200 })).mockResolvedValueOnce(new Response("{}", { status: 201 }));
    const client = createStoryboardAutomationClient({ getToken: () => "test-token", fetchImpl });
    const preview = await client.preview86!("work", ["ep"]);
    await client.import86!("work", ["ep"], preview.provenance.novel_graph.sha256, "model", "operation-key");
    expect(JSON.parse(fetchImpl.mock.calls[1][1].body)).toEqual({ work_id: "work", episode_ids: ["ep"], expected_sha256: sha, image_model_selection_id: "model", operation_idempotency_key: "operation-key" });
    expect(new Headers(fetchImpl.mock.calls[1][1].headers).get("Authorization")).toBe("Bearer test-token");
  });

  it("開始一回で既定企画を送り、5素材のserver結果を表示する", async () => {
    const a = api();
    const material = (role: string) => ({ component_id: `id_${role}`, component_revision_id: `rev_${role}`, revision: 1, label: `素材_${role}` });
    vi.mocked(a.start).mockResolvedValue({ sequence_id: "seq_a", stage: "generating", materials: { provenance: { materials: { background: material("background"), character: material("character"), outfit: material("outfit"), expression: material("expression"), pose: material("pose") } } } });
    render(<StoryboardAutomationPanel {...props(a)} />);
    const button = startButton();
    await waitFor(() => expect(button).not.toBeDisabled());
    fireEvent.click(button);
    await screen.findByText(/場所: 素材_background/);
    expect(a.start).toHaveBeenCalledTimes(1);
    expect(a.start).toHaveBeenCalledWith("seq_a", expect.objectContaining({ planner_scene_count: 6, planner_provider_id: "provider" }));
    expect(screen.getByText(/感情: 素材_expression/)).toBeInTheDocument();
    expect(screen.getByText(/ポーズ: 素材_pose/)).toBeInTheDocument();
  });

  const startAndBody = async (client: StoryboardAutomationClient, enablePostprocess: boolean) => {
    render(<StoryboardAutomationPanel {...props(client)} />);
    const button = startButton();
    await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(false));
    if (enablePostprocess) fireEvent.click(screen.getByRole("checkbox", { name: "ローカル拡大（既存の既定設定）" }));
    fireEvent.click(button);
    await waitFor(() => expect(client.start).toHaveBeenCalledTimes(1));
    return (client.start as unknown as { mock: { calls: [string, Record<string, unknown>][] } }).mock.calls[0][1];
  };

  it("初期OFFではpostprocess_stagesを送らない", async () => {
    const body = await startAndBody(api(), false);
    expect(body.postprocess_enabled).toBe(false);
    expect(body).not.toHaveProperty("postprocess_stages");
  });

  it("checkbox ONでは既定のローカル拡大stageだけを送る", async () => {
    const body = await startAndBody(api(), true);
    expect(body.postprocess_enabled).toBe(true);
    expect(body.postprocess_stages).toEqual([{ operation: "upscale", parameters: {} }]);
  });

  const startBodyWithPlanner = async (plannerCapability: typeof capability & { requiresExternalEgress?: boolean; providerKind?: string }) => {
    const client = api();
    render(<StoryboardAutomationPanel {...props(client)} assistantCapabilitiesClient={{ getCapabilities: async () => [plannerCapability] }} />);
    const button = startButton();
    await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(false));
    await screen.findByRole("option", { name: "既存モデル" });
    fireEvent.change(screen.getByLabelText("企画LLM"), { target: { value: plannerCapability.key } });
    fireEvent.click(button);
    await waitFor(() => expect(client.start).toHaveBeenCalledTimes(1));
    return vi.mocked(client.start).mock.calls[0][1];
  };

  it("remote企画LLM選択時はplanner_external_egress_approved:trueを送り、provider/modelもpinされる", async () => {
    const body = await startBodyWithPlanner({ ...capability, requiresExternalEgress: true });
    expect(body.planner_external_egress_approved).toBe(true);
    expect(body.planner_provider_id).toBe("provider");
    expect(body.planner_model_id).toBe("model");
  });

  it("local企画LLMではplanner_external_egress_approved:falseを送る", async () => {
    const body = await startBodyWithPlanner({ ...capability, requiresExternalEgress: false });
    expect(body.planner_external_egress_approved).toBe(false);
    expect(body.planner_provider_id).toBe("provider");
    expect(body.planner_model_id).toBe("model");
  });

  it("未指定の素材抽選を外しても開始でき、既定では企画を送る", async () => {
    const a = api();
    render(<StoryboardAutomationPanel {...props(a)} />);
    const button = startButton();
    await waitFor(() => expect(button).not.toBeDisabled());
    expect(screen.getByLabelText("未指定の素材を抽選")).toBeChecked();
    fireEvent.click(screen.getByLabelText("未指定の素材を抽選"));
    expect(button).not.toBeDisabled();
    fireEvent.click(screen.getByLabelText("未指定の素材を抽選"));
    fireEvent.click(button);
    await waitFor(() => expect(a.start).toHaveBeenCalledWith("seq_a", expect.objectContaining({ planner_scene_count: 6, planner_provider_id: "provider" })));
  });

  it("ローカルComfyだけを自動選択し、課金モデルは確認なしで開始しない", async () => {
    const a = api();
    const onImageModelChange = vi.fn();
    const selections = [
      { imageModelSelectionId: "paid", label: "Paid Cloud", available: true, issues: [], controls: [], defaults: {}, executorKind: "comfy", transport: "api" as const, requiresMeteredConfirmation: true },
      { imageModelSelectionId: "local", label: "Local Comfy", available: true, issues: [], controls: [], defaults: {}, executorKind: "comfy", transport: "local" as const, requiresMeteredConfirmation: false },
    ];
    render(<StoryboardAutomationPanel {...props(a)} storyboard={{ ...snapshot("seq_a"), imageModelSelectionId: undefined }} saveDraft={async () => ({ ...snapshot("seq_a"), imageModelSelectionId: "local" })} modelSelections={selections} onImageModelChange={onImageModelChange} />);
    const button = startButton();
    await waitFor(() => expect(button).not.toBeDisabled());
    fireEvent.click(button);
    await waitFor(() => expect(a.start).toHaveBeenCalledWith("seq_a", expect.objectContaining({ image_model_selection_id: "local" })));
    expect(onImageModelChange).toHaveBeenCalledWith("local");
  });

  it("課金Comfyしか無いときは開始せず案内する", async () => {
    const a = api();
    render(<StoryboardAutomationPanel {...props(a)} storyboard={{ ...snapshot("seq_a"), imageModelSelectionId: undefined }} modelSelections={[{ imageModelSelectionId: "paid", label: "Paid Comfy", available: true, issues: [], controls: [], defaults: {}, executorKind: "comfy", transport: "local" as const, requiresMeteredConfirmation: true }]} />);
    const button = startButton();
    await waitFor(() => expect(button).not.toBeDisabled());
    fireEvent.click(button);
    expect(await screen.findByRole("alert")).toHaveTextContent("ローカル Comfy");
    expect(a.start).not.toHaveBeenCalled();
  });

  it("ユーザーが詳細で選んだ課金モデルは確認なしで開始しない", async () => {
    const a = api();
    render(<StoryboardAutomationPanel {...props(a)} storyboard={{ ...snapshot("seq_a"), imageModelSelectionId: undefined }} modelSelections={[{ imageModelSelectionId: "paid", label: "Paid Comfy", available: true, issues: [], controls: [], defaults: {}, executorKind: "comfy", transport: "local" as const, requiresMeteredConfirmation: true }]} />);
    await screen.findByRole("option", { name: /Paid Comfy/ });
    fireEvent.change(screen.getByLabelText("画像モデル"), { target: { value: "paid" } });
    fireEvent.click(startButton());
    expect(await screen.findByRole("alert")).toHaveTextContent("課金");
    expect(a.start).not.toHaveBeenCalled();
  });

  it("egress LLMは自動選択せず開始しない", async () => {
    const a = api();
    render(<StoryboardAutomationPanel {...props(a)} assistantCapabilitiesClient={{ getCapabilities: async () => [{ ...capability, providerKind: "remote_api", requiresExternalEgress: true }] }} />);
    await waitFor(() => expect(startButton()).not.toBeDisabled());
    fireEvent.click(startButton());
    expect(await screen.findByRole("alert")).toHaveTextContent("ローカル LLM");
    expect(a.start).not.toHaveBeenCalled();
  });

  it("Storyboard未作成なら指示の先頭40文字で作成してから開始する", async () => {
    const a = api();
    const created = { ...snapshot("seq_created"), imageModelSelectionId: "local" };
    const ensureStoryboard = vi.fn(async () => created);
    const onReady = vi.fn();
    render(<StoryboardAutomationPanel client={a} assistantCapabilitiesClient={capabilityClient} saveDraft={async () => undefined} refresh={async () => {}} canStart ensureStoryboard={ensureStoryboard} onReady={onReady} modelSelections={[{ imageModelSelectionId: "local", label: "Local Comfy", available: true, issues: [], controls: [], defaults: {}, executorKind: "comfy", transport: "local", requiresMeteredConfirmation: false }]} />);
    fireEvent.change(screen.getByLabelText("指示"), { target: { value: "あ".repeat(50) } });
    await waitFor(() => expect(startButton()).not.toBeDisabled());
    fireEvent.click(startButton());
    await waitFor(() => expect(ensureStoryboard).toHaveBeenCalledWith({ title: "あ".repeat(40), imageModelSelectionId: "local" }));
    await waitFor(() => expect(a.start).toHaveBeenCalledWith("seq_created", expect.objectContaining({ planner_scene_count: 6, planner_direction: "あ".repeat(50), image_model_selection_id: "local" })));
    expect(onReady).toHaveBeenCalled();
  });

  it("空の指示ではタイトルをストーリーにする", async () => {
    const a = api();
    const ensureStoryboard = vi.fn(async () => ({ ...snapshot("seq_created"), imageModelSelectionId: "local" }));
    render(<StoryboardAutomationPanel client={a} assistantCapabilitiesClient={capabilityClient} saveDraft={async () => undefined} refresh={async () => {}} canStart ensureStoryboard={ensureStoryboard} modelSelections={[{ imageModelSelectionId: "local", label: "Local Comfy", available: true, issues: [], controls: [], defaults: {}, executorKind: "comfy", transport: "local", requiresMeteredConfirmation: false }]} />);
    await waitFor(() => expect(startButton()).not.toBeDisabled());
    fireEvent.click(startButton());
    await waitFor(() => expect(ensureStoryboard).toHaveBeenCalledWith({ title: "ストーリー", imageModelSelectionId: "local" }));
  });
});
