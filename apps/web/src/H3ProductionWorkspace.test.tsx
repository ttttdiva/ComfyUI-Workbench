import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { H3ProductionWorkspace } from "./H3ProductionWorkspace";
import { newScene } from "./api/h3ProductionClient";
import type { H3ProductionClient, Production, ProductionProfile, ProductionReference, RefModArtifact } from "./api/h3ProductionClient";
import { buildPrevisH3ProductionDraft, previsH3ReferenceInput, type PrevisH3ProductionHandoff } from "./api/previsH3ProductionHandoff";

function client(): H3ProductionClient {
  return { list: vi.fn(async () => []), get: vi.fn(), save: vi.fn(), fork: vi.fn(), references: vi.fn(async () => []),
    createReference: vi.fn(), refmods: vi.fn(async () => []), createRefMod: vi.fn(), refmod: vi.fn(), dispatchRefMod: vi.fn(),
    readiness: vi.fn(async () => ({ ready: false, profiles: [], issues: [{ code: "unconfigured", message: "Runtime Profile未設定" }] })),
    runtime: vi.fn(async () => ({ authority: "context_loop" as const, reviews: [], checkpoints: [] })),
    command: vi.fn(), cancel: vi.fn(), dispatch: vi.fn(), review: vi.fn(), media: vi.fn() };
}
afterEach(() => { cleanup(); vi.useRealTimers(); });
beforeEach(() => { window.history.replaceState(null, "", "/"); });

const imageReference: ProductionReference = { id: "h3ref_" + "b".repeat(32), revision: 2, title: "主人公", category: "character", asset_id: "ast_source", checksum: "c".repeat(64), mime_type: "image/png", content_url: "/api/v1/assets/ast_source/content", tags: [], notes: "" };
const refmodProfile: ProductionProfile = { profile_id: "refmod_validation", title: "H3検証", fps: 24, frame_lengths: [56,124], max_frames: 124, reference_slots: ["refmod"], assembly: true, repositories: {}, artifacts: {}, lora_artifact_ids: [], generation_workflow_hash: "d".repeat(64), evidence_id: "evidence", checksum: "e".repeat(64), adapter_revision: "context-loop/0.7", purpose: "validation", refmod_creation: true };
function artifact(patch: Partial<RefModArtifact> = {}): RefModArtifact {
  return { refmod_id: "h3refmod_" + "a".repeat(32), revision: 1, source_reference_id: imageReference.id, source_reference_revision: imageReference.revision, source_asset_id: imageReference.asset_id, source_checksum: imageReference.checksum, profile_id: refmodProfile.profile_id, profile_checksum: refmodProfile.checksum, variant: "full", status: "succeeded", run_id: "run_refmod", sha256: "f".repeat(64), byte_size: 20000, created_at: "2026-09-26T00:00:00Z", error_code: null, ...patch };
}
function refmodClient(): H3ProductionClient {
  const api = client();
  api.references = vi.fn(async () => [imageReference]);
  api.media = vi.fn(async () => { throw new Error("Preview unavailable"); });
  api.readiness = vi.fn(async () => ({ ready: false, profiles: [refmodProfile], issues: [] }));
  return api;
}

const previsProfile: ProductionProfile = {
  ...refmodProfile, profile_id: "fixture_live_video_profile", title: "Fixture live video profile", fps: 24,
  frame_lengths: [175, 192], max_frames: 3592, reference_slots: ["video"],
  generation_workflow_hash: "3".repeat(64), checksum: "4".repeat(64), purpose: "production", refmod_creation: false,
};
function previsHandoff(patch: Partial<PrevisH3ProductionHandoff> = {}): PrevisH3ProductionHandoff {
  const sourceStageId = "pvs_h3_handoff_candidate_0002";
  const assetId = "ast_h3_previs_video_0001";
  return {
    source_session_id: "pvp_h3_handoff_0001", source_stage_id: sourceStageId, parent_stage_id: "pvs_h3_handoff_parent_0001",
    source_revision: 5, candidate_revision: 2, asset_id: assetId, asset_checksum: "1".repeat(64), asset_mime_type: "video/mp4", asset_label: "previz-task.mp4",
    agent: "codex", agent_label: "Codex", work_order_digest: "2".repeat(64), source_prompt: "人物が左から入り、右を指す。",
    duration_ms: 7500, duration_basis: "browser_media_metadata", fps: 30, fps_basis: "agent_declared",
    camera_timing: [{ start_ms: 0, end_ms: 7500, description: "wide to close" }],
    action_timing: [{ start_ms: 0, end_ms: 7500, description: "enter and point" }], ...patch,
  };
}
function previsReference(handoff: PrevisH3ProductionHandoff, profile = previsProfile): ProductionReference {
  const input = previsH3ReferenceInput(handoff, profile);
  return {
    id: `h3ref_${"c".repeat(32)}`, revision: 1, title: input.title, category: "video", asset_id: handoff.asset_id,
    checksum: handoff.asset_checksum, mime_type: handoff.asset_mime_type, content_url: `/api/v1/assets/${handoff.asset_id}/content`, tags: input.tags, notes: input.notes,
  };
}

describe("H3 production first-class workspace", () => {
  it.each(["succeeded", "pending", "running", "submission_uncertain"] as const)("別Profileの%s artifactは選択Profileでの同variant作成を妨げない", async status => {
    const api = refmodClient();
    const productionProfile: ProductionProfile = { ...refmodProfile, profile_id: "refmod_production", title: "H3制作", purpose: "production", checksum: "7".repeat(64) };
    api.readiness = vi.fn(async () => ({ ready: false, profiles: [refmodProfile, productionProfile], issues: [] }));
    const rows = [artifact({ refmod_id: "h3refmod_production", profile_id: productionProfile.profile_id, profile_checksum: productionProfile.checksum, status })];
    api.refmods = vi.fn(async () => [...rows]);
    api.createRefMod = vi.fn(async input => { const next = artifact({ status: "pending", profile_id: input.profile_id }); rows.push(next); return next; });
    render(<H3ProductionWorkspace api={api} />);
    await screen.findByRole("button", { name: "Runtime確認" });
    fireEvent.click(screen.getByRole("tab", { name: /Reference Library/ }));
    await screen.findByLabelText(`RefMod · Full · ${productionProfile.profile_id}`);
    fireEvent.change(screen.getByLabelText("RefMod作成Profile"), { target: { value: productionProfile.profile_id } });
    expect(screen.getByRole("button", { name: "Fullを作成" })).toBeDisabled();
    fireEvent.change(screen.getByLabelText("RefMod作成Profile"), { target: { value: refmodProfile.profile_id } });
    expect(screen.getByRole("button", { name: "Fullを作成" })).toBeEnabled();
    fireEvent.click(screen.getByRole("button", { name: "Fullを作成" }));
    await waitFor(() => expect(api.createRefMod).toHaveBeenCalledWith(expect.objectContaining({ variant: "full", profile_id: refmodProfile.profile_id })));
    await screen.findByLabelText(`RefMod · Full · ${refmodProfile.profile_id}`);
    expect(screen.getByRole("button", { name: "Fullを作成" })).toBeDisabled();
  });

  it("SceneのRefMod選択はProductionの実行Profileへ限定し、Profile変更で既存選択を勝手に置換しない", async () => {
    const api = refmodClient();
    const productionProfile: ProductionProfile = { ...refmodProfile, profile_id: "refmod_production", title: "H3制作", purpose: "production", checksum: "7".repeat(64) };
    const validation = artifact(), production = artifact({ refmod_id: "h3refmod_production", profile_id: productionProfile.profile_id, profile_checksum: productionProfile.checksum });
    api.readiness = vi.fn(async () => ({ ready: false, profiles: [refmodProfile, productionProfile], issues: [] }));
    api.refmods = vi.fn(async () => [validation, production]);
    const scene = { ...newScene(), references: [{ reference_id: imageReference.id, revision: imageReference.revision, strength: 1, refmod_id: validation.refmod_id, refmod_revision: validation.revision }] };
    const record: Production = { id: "h3prod_" + "a".repeat(32), revision: 1, title: "Profile別選択", profile_id: refmodProfile.profile_id, brief: "", scenes: [scene], published: false, created_at: "", updated_at: "" };
    api.list = vi.fn(async () => [record]); api.get = vi.fn(async () => record);
    window.history.replaceState(null, "", `/?h3Production=${record.id}`);
    render(<H3ProductionWorkspace api={api} />);
    await waitFor(() => expect(screen.getByLabelText("参照 1 の形式").querySelector(`option[value="${validation.refmod_id}"]`)).toBeEnabled());
    expect([...screen.getByLabelText("参照 1 の形式").querySelectorAll("option")].map(option => option.value)).toEqual(["", validation.refmod_id]);
    fireEvent.change(screen.getByLabelText("Runtime Profile"), { target: { value: productionProfile.profile_id } });
    const select = screen.getByLabelText("参照 1 の形式");
    expect(select).toHaveValue(validation.refmod_id);
    expect(select.querySelector(`option[value="${validation.refmod_id}"]`)).toBeDisabled();
    expect(select.querySelector(`option[value="${production.refmod_id}"]`)).toBeEnabled();
    fireEvent.click(screen.getByRole("tab", { name: /Reference Library/ }));
    const otherProfile = screen.getByLabelText(`RefMod · Full · ${refmodProfile.profile_id}`);
    expect(within(otherProfile).getByRole("button", { name: "FullをSceneで使用" })).toBeDisabled();
    const matchingProfile = screen.getByLabelText(`RefMod · Full · ${productionProfile.profile_id}`);
    fireEvent.click(within(matchingProfile).getByRole("button", { name: "FullをSceneで使用" }));
    fireEvent.click(screen.getByRole("tab", { name: "Storyboard" }));
    expect(screen.getByLabelText("参照 1 の形式")).toHaveValue(production.refmod_id);
  });

  it.each(["context-loop/0.6", "context-loop/0.7"])("%sのReview prompt編集契約を守り、seedの再試行操作を維持する", async adapter => {
    const api = refmodClient(), scene = newScene();
    const record: Production = { id: "h3prod_" + "a".repeat(32), revision: 1, title: "Review", profile_id: refmodProfile.profile_id, brief: "", scenes: [scene], published: true, created_at: "", updated_at: "" };
    api.list = vi.fn(async () => [record]); api.get = vi.fn(async () => record);
    api.readiness = vi.fn(async () => ({ ready: false, profiles: [{ ...refmodProfile, adapter_revision: adapter }], issues: [] }));
    api.runtime = vi.fn(async () => ({ authority: "context_loop" as const, checkpoints: [], reviews: [{ review_id: "review", scene_id: scene.scene_id, scene_index: 1, prompt: "固定されたScene Prompt", seed: "17", actionable: true, has_preview: false, durable: true, candidate_batch: false }] }));
    api.review = vi.fn(async () => ({ acknowledged: true }));
    window.history.replaceState(null, "", `/?h3Production=${record.id}`);
    render(<H3ProductionWorkspace api={api} />);
    await screen.findByLabelText("Production title");
    fireEvent.click(screen.getByRole("tab", { name: /Review \/ Takes/ }));
    const prompt = await screen.findByLabelText("Retry prompt");
    expect(prompt).toHaveProperty("readOnly", adapter === "context-loop/0.7");
    fireEvent.change(prompt, { target: { value: "編集されたPrompt" } });
    fireEvent.click(screen.getByRole("button", { name: "Retry same seed" }));
    await waitFor(() => expect(api.review).toHaveBeenCalledWith(record.id, "review", "retry", adapter === "context-loop/0.7" ? "固定されたScene Prompt" : "編集されたPrompt", "17", expect.any(String)));
  });

  it("Generate応答のキー順が保存応答と違っても未保存扱いにせず、Resumeへ進める", async () => {
    const api = refmodClient(), first = newScene(1), second = newScene(2);
    const record: Production = { id: "h3prod_" + "a".repeat(32), revision: 1, title: "キー順", profile_id: refmodProfile.profile_id, brief: "", scenes: [first, second], published: false, created_at: "", updated_at: "" };
    let current = record;
    api.list = vi.fn(async () => [record]); api.get = vi.fn(async () => current);
    api.readiness = vi.fn(async () => ({ ready: true, profiles: [refmodProfile], issues: [] }));
    // PostgreSQL jsonbは保存時と異なるキー順でSceneを返す。内容は同一。
    const reordered = (scene: typeof first) => Object.fromEntries(Object.entries(scene).reverse()) as typeof first;
    api.command = vi.fn(async () => (current = { ...record, published: true, scenes: record.scenes.map(reordered),
      runs: [{ operation_key: "generate", action: "generate", scene_id: first.scene_id, run_id: "run_scene1", status: "succeeded", output_asset_ids: [], created_at: "" }] }));
    window.history.replaceState(null, "", `/?h3Production=${record.id}`);
    render(<H3ProductionWorkspace api={api} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate selected scene" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Generate selected scene" }));
    await waitFor(() => expect(api.command).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(screen.getByText("All changes saved")).toBeInTheDocument());
    expect(screen.queryByText("未保存の変更")).not.toBeInTheDocument();
    fireEvent.click(within(screen.getByLabelText("Scenes")).getAllByText(second.title)[0]);
    await waitFor(() => expect(screen.getByRole("button", { name: "Resume selected scene" })).toBeEnabled());
  });

  it("Historyは実行時に固定したRefMod variantとchecksumを表示する", async () => {
    const api = refmodClient(), scene = newScene();
    const record: Production = { id: "h3prod_" + "a".repeat(32), revision: 1, title: "History", profile_id: refmodProfile.profile_id, brief: "", scenes: [scene], published: false, created_at: "", updated_at: "", runs: [{ operation_key: "history", action: "generate", scene_id: scene.scene_id, run_id: "run_scene", output_version_id: "ov_scene", status: "succeeded", output_asset_ids: [], created_at: "2026-09-26", references: [{ reference_id: imageReference.id, revision: 1, asset_id: "ast_original", checksum: "1".repeat(64), strength: 1, refmod: { refmod_id: "h3refmod_pinned", revision: 1, variant: "compressed", sha256: "2".repeat(64) } }] }] };
    api.list = vi.fn(async () => [record]); api.get = vi.fn(async () => record);
    window.history.replaceState(null, "", `/?h3Production=${record.id}`);
    render(<H3ProductionWorkspace api={api} />);
    await waitFor(() => expect(screen.getByLabelText("Production title")).toHaveValue("History"));
    fireEvent.click(screen.getByRole("tab", { name: "History" }));
    expect(screen.getByText("参照 1 · Compressed RefMod")).toBeInTheDocument();
    expect(screen.getByText("1".repeat(64))).toBeInTheDocument();
    expect(screen.getByText("2".repeat(64))).toBeInTheDocument();
    expect(screen.queryByText(imageReference.checksum)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: /Review \/ Takes/ }));
    expect(screen.getByText("run_scene")).toBeInTheDocument();
    expect(screen.getByText("参照 1 · Compressed RefMod")).toBeInTheDocument();
  });

  it("画像Referenceだけに作成操作を表示し、選択ProfileでFullとCompressedを作成する", async () => {
    const api = refmodClient(), started = vi.fn();
    const sound: ProductionReference = { ...imageReference, id: "h3ref_" + "c".repeat(32), title: "環境音", category: "audio", mime_type: "audio/wav" };
    const video: ProductionReference = { ...imageReference, id: "h3ref_" + "d".repeat(32), title: "参考動画", category: "video", mime_type: "video/mp4" };
    api.references = vi.fn(async () => [imageReference, sound, video]);
    const rows: RefModArtifact[] = [];
    api.refmods = vi.fn(async () => [...rows]);
    api.createRefMod = vi.fn(async input => {
      const result = artifact({ refmod_id: `h3refmod_${input.variant}`, variant: input.variant, status: "pending", sha256: null, byte_size: null });
      rows.push(result); return result;
    });
    render(<H3ProductionWorkspace api={api} onRunStarted={started} />);
    await screen.findByRole("button", { name: "Runtime確認" });
    fireEvent.click(screen.getByRole("tab", { name: /Reference Library/ }));
    const card = screen.getByLabelText("Reference · 主人公");
    expect(within(card).getByRole("button", { name: "Fullを作成" })).toBeDisabled();
    expect(within(screen.getByLabelText("Reference · 環境音")).queryByText("Fullを作成")).not.toBeInTheDocument();
    expect(within(screen.getByLabelText("Reference · 参考動画")).queryByText("Compressedを作成")).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("RefMod作成Profile"), { target: { value: refmodProfile.profile_id } });
    await waitFor(() => expect(within(card).getByRole("button", { name: "Fullを作成" })).toBeEnabled());
    fireEvent.click(within(card).getByRole("button", { name: "Fullを作成" }));
    fireEvent.click(within(card).getByRole("button", { name: "Fullを作成" }));
    await waitFor(() => expect(started).toHaveBeenCalledWith("run_refmod"));
    expect(api.createRefMod).toHaveBeenNthCalledWith(1, { source_reference_id: imageReference.id, source_reference_revision: 2, variant: "full", profile_id: refmodProfile.profile_id, idempotency_key: expect.any(String) });
    await waitFor(() => expect(within(card).getByRole("button", { name: "Compressedを作成" })).toBeEnabled());
    fireEvent.click(within(card).getByRole("button", { name: "Compressedを作成" }));
    await waitFor(() => expect(api.createRefMod).toHaveBeenCalledTimes(2));
    expect(vi.mocked(api.createRefMod).mock.calls[1][0].variant).toBe("compressed");
    expect(await within(card).findAllByText("作成待ち")).toHaveLength(2);
    expect(within(card).queryByRole("button", { name: /をSceneで使用/ })).not.toBeInTheDocument();
    expect(api.command).not.toHaveBeenCalled();
  });

  it("completed artifactを複数Sceneへ同一ID/revisionで保存し、未完了と古いsourceを選択させない", async () => {
    const api = refmodClient(), full = artifact(), compressed = artifact({ refmod_id: "h3refmod_compressed", variant: "compressed" });
    api.refmods = vi.fn(async () => [full, compressed, artifact({ refmod_id: "h3refmod_pending", status: "pending" }), artifact({ refmod_id: "h3refmod_stale", source_reference_revision: 1 })]);
    const first = newScene(1), second = newScene(2);
    const record: Production = { id: "h3prod_" + "a".repeat(32), revision: 1, title: "再利用", profile_id: refmodProfile.profile_id, brief: "", scenes: [first, second], published: false, created_at: "", updated_at: "" };
    api.list = vi.fn(async () => [record]); api.get = vi.fn(async () => record);
    api.save = vi.fn(async (_id, draft, revision) => ({ ...record, ...draft, revision: revision + 1 }));
    window.history.replaceState(null, "", `/?h3Production=${record.id}`);
    render(<H3ProductionWorkspace api={api} />);
    await screen.findByRole("button", { name: /Scene 2.*02.*Scene 2/ });
    fireEvent.click(screen.getByRole("tab", { name: /Reference Library/ }));
    fireEvent.click(await screen.findByRole("button", { name: "FullをSceneで使用" }));
    expect(screen.getByRole("button", { name: "Fullを作成" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: /Scene 2.*02.*Scene 2/ }));
    fireEvent.click(screen.getByRole("button", { name: "FullをSceneで使用" }));
    fireEvent.click(screen.getByRole("button", { name: "Save production" }));
    await waitFor(() => expect(api.save).toHaveBeenCalledTimes(1));
    expect(vi.mocked(api.save).mock.calls[0][1].scenes.map(scene => scene.references[0])).toEqual([1,2].map(() => ({ reference_id: imageReference.id, revision: 2, strength: 1, refmod_id: full.refmod_id, refmod_revision: 1 })));
    await screen.findByText("制作計画を保存しました。");
    fireEvent.click(screen.getByRole("tab", { name: "Storyboard" }));
    const select = screen.getByLabelText("参照 1 の形式");
    expect([...select.querySelectorAll("option")].map(option => option.value)).toEqual(["", full.refmod_id, compressed.refmod_id]);
    fireEvent.change(select, { target: { value: compressed.refmod_id } });
    fireEvent.click(screen.getByRole("button", { name: "Save production" }));
    await waitFor(() => expect(api.save).toHaveBeenCalledTimes(2));
    expect(vi.mocked(api.save).mock.calls[1][1].scenes[0].references[0]).toMatchObject({ refmod_id: compressed.refmod_id, refmod_revision: compressed.revision });
    expect(api.createRefMod).not.toHaveBeenCalled();
  });

  it("未保存ProductionでもRefMod作成をpollし、失敗・受付不明と作成履歴を区別する", async () => {
    const api = refmodClient();
    let current = artifact({ status: "running", sha256: null, byte_size: null });
    api.refmods = vi.fn(async () => [current]);
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
    render(<H3ProductionWorkspace api={api} />);
    await screen.findByRole("button", { name: "Runtime確認" });
    fireEvent.click(screen.getByRole("tab", { name: /Reference Library/ }));
    await screen.findByText("作成中");
    current = artifact({ status: "failed", error_code: "runtime_checksum_mismatch" });
    await act(async () => { await vi.advanceTimersByTimeAsync(2000); });
    expect(screen.getByText("作成失敗")).toBeInTheDocument();
    expect(screen.getByText("runtime_checksum_mismatch")).toBeInTheDocument();
    expect(api.runtime).not.toHaveBeenCalled();
    vi.useRealTimers();
    current = artifact({ status: "submission_uncertain" });
    api.dispatchRefMod = vi.fn(async () => { current = artifact(); return current; });
    fireEvent.click(screen.getByRole("tab", { name: "Storyboard" }));
    fireEvent.click(screen.getByRole("tab", { name: /Reference Library/ }));
    fireEvent.click(await screen.findByRole("button", { name: "受付を確認" }));
    await waitFor(() => expect(api.dispatchRefMod).toHaveBeenCalledWith(current.refmod_id));
    await screen.findByText("作成済み");
    expect(screen.getByText("run_refmod")).toBeInTheDocument();
    expect(screen.getByText(imageReference.checksum)).toBeInTheDocument();
    expect(api.createRefMod).not.toHaveBeenCalled();
  });

  it("RefMod作成の遅延応答をProject切替後に反映しない", async () => {
    const old = refmodClient(), next = client(), started = vi.fn();
    let resolve!: (value: RefModArtifact) => void;
    old.createRefMod = vi.fn(() => new Promise<RefModArtifact>(done => { resolve = done; }));
    const { rerender } = render(<H3ProductionWorkspace api={old} onRunStarted={started} />);
    await screen.findByRole("button", { name: "Runtime確認" });
    fireEvent.click(screen.getByRole("tab", { name: /Reference Library/ }));
    fireEvent.change(screen.getByLabelText("RefMod作成Profile"), { target: { value: refmodProfile.profile_id } });
    await waitFor(() => expect(screen.getByRole("button", { name: "Fullを作成" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Fullを作成" }));
    rerender(<H3ProductionWorkspace api={next} onRunStarted={started} />);
    await act(async () => resolve(artifact()));
    expect(started).not.toHaveBeenCalled();
    expect(screen.queryByText("Full RefModの作成状態を登録しました。作成済みになるとSceneで選択できます。")).not.toBeInTheDocument();
  });

  it("previews real scene takes and clears the comparison when the selected scene changes", async () => {
    const api = client();
    Object.defineProperty(URL, "createObjectURL", { configurable: true, value: vi.fn(() => "blob:take") });
    Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: vi.fn() });
    const first = newScene(1), second = newScene(2);
    const record: Production = { id: "h3prod_" + "a".repeat(32), revision: 1, title: "Scene takes", profile_id: "", brief: "", scenes: [first, second], published: false, created_at: "", updated_at: "", runs: [
      { operation_key: "take1", action: "generate", scene_id: first.scene_id, status: "succeeded", output_asset_ids: ["ast_take_first"], created_at: "2026-09-20" },
      { operation_key: "take2", action: "generate", scene_id: first.scene_id, status: "succeeded", output_asset_ids: ["ast_take_second"], created_at: "2026-09-20" },
    ] };
    api.list = vi.fn(async () => [record]); api.get = vi.fn(async () => record); api.media = vi.fn(async () => new Blob(["media"], { type: "video/mp4" }));
    window.history.replaceState(null, "", `/?h3Production=${record.id}`);
    render(<H3ProductionWorkspace api={api} />);
    await screen.findByRole("button", { name: "Preview Take 1" });
    fireEvent.click(screen.getByRole("button", { name: "Preview Take 1" }));
    await waitFor(() => expect(api.media).toHaveBeenCalledWith("/api/v1/assets/ast_take_first/content"));
    expect(screen.getByLabelText("Current take", { selector: "select" })).toHaveValue("ast_take_first");
    fireEvent.click(screen.getByRole("tab", { name: "Takes" }));
    expect(screen.getAllByRole("button", { name: "Compare B" })).toHaveLength(2);
    fireEvent.click(screen.getByRole("button", { name: /Scene 2.*02.*Scene 2/ }));
    expect(screen.queryByRole("button", { name: "Preview Take 1" })).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Current take", { selector: "select" })).not.toBeInTheDocument();
  });
  it("allows scene authoring while an unconfigured runtime cannot Generate", async () => {
    render(<H3ProductionWorkspace api={client()} />);
    await screen.findByRole("button", { name: "Runtime確認" });
    expect(screen.getByRole("button", { name: "Generate selected scene" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Add scene" }));
    expect(screen.getByLabelText("Scene timeline").children).toHaveLength(2);
    fireEvent.change(screen.getByLabelText("Scene prompt"), { target: { value: "Camera tracks the subject; ambient rain." } });
    expect(screen.getByRole("button", { name: "Save production" })).toBeEnabled();
  });
  it("exposes six persistent reference categories and no graph editor", async () => {
    render(<H3ProductionWorkspace api={client()} />);
    await screen.findByRole("button", { name: "Runtime確認" });
    fireEvent.click(screen.getByRole("tab", { name: /Reference Library/ }));
    expect([...screen.getByLabelText("Category").querySelectorAll("option")].map(e => e.value)).toEqual(["character","outfit","style","image","video","audio"]);
    expect(screen.queryByText("workflow JSON editor")).not.toBeInTheDocument();
  });
  it("saves one coherent revision and keeps uint64 seed as a string", async () => {
    const api = client();
    vi.mocked(api.save).mockImplementation(async (_id, draft) => ({ ...draft, id: "h3prod_"+"a".repeat(32), revision: 1, published: false, created_at: "", updated_at: "" }));
    render(<H3ProductionWorkspace api={api} />);
    await screen.findByRole("button", { name: "Runtime確認" });
    fireEvent.change(screen.getByLabelText("Seed"), { target: { value: "18446744073709551615" } });
    fireEvent.click(screen.getByRole("button", { name: "Save production" }));
    await screen.findByText("制作計画を保存しました。");
    expect(api.save).toHaveBeenCalledTimes(1);
    expect(vi.mocked(api.save).mock.calls[0][1].scenes[0].seed).toBe("18446744073709551615");
    expect(screen.getByRole("button", { name: "Save production" })).toBeDisabled();
  });
  it("does not apply an old Project save response after switching client scope", async () => {
    let resolve!: (p: Production) => void;
    const old = client(), next = client();
    vi.mocked(old.save).mockImplementation(() => new Promise(r => { resolve = r; }));
    const { rerender } = render(<H3ProductionWorkspace api={old} />);
    await screen.findByRole("button", { name: "Runtime確認" });
    fireEvent.click(screen.getByRole("button", { name: "Save production" }));
    rerender(<H3ProductionWorkspace api={next} />);
    await act(async () => resolve({ id: "h3prod_"+"b".repeat(32), title: "PRIVATE OLD PROJECT", revision: 1, profile_id: "", brief: "", scenes: [newScene()], published: false, created_at: "", updated_at: "" }));
    await waitFor(() => expect(next.list).toHaveBeenCalledTimes(1));
    expect(screen.getByLabelText("Production title")).not.toHaveValue("PRIVATE OLD PROJECT");
  });

  it("blocks without a video Production profile and does not create a pin or draft", async () => {
    const api = client();
    const handoff = previsHandoff();
    vi.mocked(api.readiness).mockResolvedValue({ ready: false, profiles: [], issues: [{ code: "profile_unavailable", message: "profile_unavailable" }] });
    render(<H3ProductionWorkspace api={api} previsHandoff={handoff} />);
    await screen.findByRole("button", { name: "Save video Reference + draft (no generation)" });
    expect(screen.getByText(/このProject scopeのlive catalogにvideo Referenceを受ける制作用Production profileがありません/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Save video Reference + draft (no generation)" })).toBeDisabled();
    expect(api.createReference).not.toHaveBeenCalled();
    expect(api.save).not.toHaveBeenCalled();
    expect(api.command).not.toHaveBeenCalled();
    expect(api.dispatch).not.toHaveBeenCalled();
  });

  it("pins the live profile and full video to a saved one-scene draft while schema readiness stays blocked", async () => {
    const api = client();
    vi.mocked(api.media).mockImplementation(async () => new Blob(["video"], { type: "video/mp4" }));
    const handoff = previsHandoff();
    const gate = { ready: false, profiles: [previsProfile], issues: [{ code: "workflow_schema_mismatch", message: "schema digest mismatch" }] };
    const reference = previsReference(handoff);
    let refs: ProductionReference[] = [];
    let saved: Production | undefined;
    vi.mocked(api.readiness).mockResolvedValue(gate);
    vi.mocked(api.references).mockImplementation(async () => refs);
    vi.mocked(api.createReference).mockImplementation(async input => {
      const created = { ...reference, title: input.title, notes: input.notes, tags: input.tags };
      refs = [created]; return created;
    });
    vi.mocked(api.list).mockImplementation(async () => saved ? [saved] : []);
    vi.mocked(api.save).mockImplementation(async (_id, draft) => {
      saved = { ...structuredClone(draft), id: `h3prod_${"f".repeat(32)}`, revision: 1, published: false, created_at: "", updated_at: "" };
      return saved;
    });
    vi.mocked(api.get).mockImplementation(async () => saved!);
    render(<H3ProductionWorkspace api={api} previsHandoff={handoff} />);
    await screen.findByRole("button", { name: "Save video Reference + draft (no generation)" });
    fireEvent.change(screen.getByLabelText("Previs H3 Production profile"), { target: { value: previsProfile.profile_id } });
    fireEvent.change(screen.getByLabelText("H3 target output length"), { target: { value: "175" } });
    expect(screen.getByText(/Source input: 7500 ms at 30 fps · selected output: 7292 ms at 24 fps/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Save video Reference + draft (no generation)" }));
    await screen.findByText(/Saved production/);
    await waitFor(() => expect(screen.getAllByText(/schema digest mismatch/).length).toBeGreaterThan(0));
    const input = vi.mocked(api.createReference).mock.calls[0][0];
    expect(input).toMatchObject({ category: "video", asset_id: handoff.asset_id });
    expect(input.notes).toContain(`workflow_graph_sha256=${previsProfile.generation_workflow_hash}`);
    expect(input.notes).toContain(`source_checksum=${handoff.asset_checksum}`);
    expect(input.notes).toContain("Structured timing consumption remains informational");
    expect(vi.mocked(api.save).mock.calls[0][1]).toMatchObject({
      profile_id: previsProfile.profile_id,
      brief: handoff.source_prompt,
      scenes: [{ frame_count: 175, references: [{ reference_id: reference.id, revision: 1, strength: 1 }] }],
    });
    const draft = vi.mocked(api.save).mock.calls[0][1];
    expect(draft.scenes).toHaveLength(1);
    expect(draft.scenes[0].prompt).toContain("7.500-second source clip (7500 ms at input 30 fps)");
    expect(draft.scenes[0].prompt).toContain("175 frames (7.292 seconds at 24 fps)");
    expect(draft.scenes[0].prompt).not.toContain(handoff.work_order_digest);
    expect(draft.scenes[0].prompt).not.toContain(previsProfile.checksum);
    expect(api.readiness).toHaveBeenCalledWith(`h3prod_${"f".repeat(32)}`);
    expect(screen.getByText(/Readiness: Not ready/)).toBeInTheDocument();
    expect(api.command).not.toHaveBeenCalled();
    expect(api.dispatch).not.toHaveBeenCalled();
  });

  it("stops before Reference creation if the selected live profile changes before save", async () => {
    const api = client();
    const handoff = previsHandoff();
    const changed = { ...previsProfile, checksum: "5".repeat(64) };
    vi.mocked(api.readiness)
      .mockResolvedValueOnce({ ready: false, profiles: [previsProfile], issues: [] })
      .mockResolvedValue({ ready: false, profiles: [changed], issues: [] });
    render(<H3ProductionWorkspace api={api} previsHandoff={handoff} />);
    await screen.findByRole("button", { name: "Save video Reference + draft (no generation)" });
    fireEvent.change(screen.getByLabelText("Previs H3 Production profile"), { target: { value: previsProfile.profile_id } });
    fireEvent.change(screen.getByLabelText("H3 target output length"), { target: { value: "175" } });
    fireEvent.click(screen.getByRole("button", { name: "Save video Reference + draft (no generation)" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("live public readbackで変わりました");
    expect(api.references).toHaveBeenCalledTimes(1);
    expect(api.createReference).not.toHaveBeenCalled();
    expect(api.save).not.toHaveBeenCalled();
  });

  it("reuses the exact same-candidate Reference and draft on a replay", async () => {
    const api = client();
    vi.mocked(api.media).mockImplementation(async () => new Blob(["video"], { type: "video/mp4" }));
    const handoff = previsHandoff();
    const reference = previsReference(handoff);
    const draft = buildPrevisH3ProductionDraft(handoff, reference, 175, previsProfile);
    const saved: Production = { ...draft, id: `h3prod_${"8".repeat(32)}`, revision: 1, published: false, created_at: "", updated_at: "" };
    vi.mocked(api.readiness).mockResolvedValue({ ready: false, profiles: [previsProfile], issues: [{ code: "workflow_schema_mismatch", message: "schema digest mismatch" }] });
    vi.mocked(api.references).mockResolvedValue([reference]);
    vi.mocked(api.list).mockResolvedValue([saved]);
    vi.mocked(api.get).mockResolvedValue(saved);
    render(<H3ProductionWorkspace api={api} previsHandoff={handoff} />);
    await screen.findByRole("button", { name: "Save video Reference + draft (no generation)" });
    fireEvent.change(screen.getByLabelText("Previs H3 Production profile"), { target: { value: previsProfile.profile_id } });
    fireEvent.change(screen.getByLabelText("H3 target output length"), { target: { value: "175" } });
    fireEvent.click(screen.getByRole("button", { name: "Save video Reference + draft (no generation)" }));
    await screen.findByText(/Saved production/);
    expect(api.createReference).not.toHaveBeenCalled();
    expect(api.save).not.toHaveBeenCalled();
    expect(api.command).not.toHaveBeenCalled();
    expect(api.dispatch).not.toHaveBeenCalled();
  });

  it("stops when the same Asset has an existing Reference with a different checksum", async () => {
    const api = client();
    vi.mocked(api.media).mockImplementation(async () => new Blob(["video"], { type: "video/mp4" }));
    const handoff = previsHandoff();
    vi.mocked(api.readiness).mockResolvedValue({ ready: false, profiles: [previsProfile], issues: [] });
    vi.mocked(api.references).mockResolvedValue([{ ...previsReference(handoff), checksum: "f".repeat(64), notes: "stale pin" }]);
    render(<H3ProductionWorkspace api={api} previsHandoff={handoff} />);
    await screen.findByRole("button", { name: "Save video Reference + draft (no generation)" });
    fireEvent.change(screen.getByLabelText("Previs H3 Production profile"), { target: { value: previsProfile.profile_id } });
    fireEvent.change(screen.getByLabelText("H3 target output length"), { target: { value: "175" } });
    fireEvent.click(screen.getByRole("button", { name: "Save video Reference + draft (no generation)" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("別media/checksum");
    expect(api.createReference).not.toHaveBeenCalled();
    expect(api.save).not.toHaveBeenCalled();
    expect(api.command).not.toHaveBeenCalled();
    expect(api.dispatch).not.toHaveBeenCalled();
  });
});
