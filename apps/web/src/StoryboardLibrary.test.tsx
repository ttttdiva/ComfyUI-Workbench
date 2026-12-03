import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { StoryboardLibrary } from "./StoryboardLibrary";
import type { SequenceApiClient, SequenceSnapshot } from "./api/sequenceTypes";

vi.mock("./Gallery", () => ({ GalleryMediaCard: ({ item }: { item: { title: string; contentUrl?: string; outputVersionId?: string } }) => <div data-testid="media" data-route={item.contentUrl} data-output={item.outputVersionId}>{item.title}</div> }));
const story = { id: "seq_story", title: "小さな旅", summary: "朝、二人は旅に出た。", revision: 1, character: {}, variables: {}, status: "completed", commonPresets: {}, commonOverrides: {}, provenance: { storyboard_planner: { story_text: "朝から夜まで続く物語。" }, storyboard_automation: { scenes: [{ item_id: "scene_1", attempts: [{ run_id: "run_1", prompt: "旅の絵", postprocess: { receipt: { final: { output_version_id: "out_edit" } } } }] }] } }, items: [{ itemId: "scene_1", ordinal: 1, title: "出発", description: "駅へ向かう", dialogue: "行こう", visualPrompt: "", negativePrompt: "", speaker: "", placement: "bottom", presets: {}, overrides: {}, runs: [{ runId: "run_1", itemId: "scene_1", ordinal: 1, status: "completed", outputs: [{ outputVersionId: "out_original", runId: "run_1" }] }] }] } as SequenceSnapshot;
const client = () => ({ listSequences: vi.fn(async () => [story]), getSequence: vi.fn(async () => story) } as unknown as SequenceApiClient);

describe("物語ライブラリ", () => {
  it("Runがなくても失敗を示し本文とScene意図を保持する", async () => {
    const selected = { ...story, provenance: { ...story.provenance, storyboard_automation: { stage: "failed", last_error: { detail: "非表示の詳細" }, scenes: [] } }, items: [{ ...story.items[0], runs: [] }] } as SequenceSnapshot;
    const api = { listSequences: vi.fn(async () => [selected]), getSequence: vi.fn(async () => selected) } as unknown as SequenceApiClient;
    render(<StoryboardLibrary client={api} outputs={[]} />);
    fireEvent.click(screen.getByText("ストーリー"));
    await screen.findByRole("option", { name: "小さな旅" });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: story.id } });
    expect(await screen.findByRole("alert")).toHaveTextContent("処理に失敗しました。");
    expect(screen.getByText("朝から夜まで続く物語。")).toBeInTheDocument();
    expect(screen.getByText(/駅へ向かう/)).toBeInTheDocument();
    expect(screen.queryByText("非表示の詳細")).not.toBeInTheDocument();
  });
  it("完了済みなら古いエラーが残っていても失敗を示さない", async () => {
    const selected = { ...story, provenance: { ...story.provenance, storyboard_automation: { stage: "completed", last_error: { detail: "古いエラー" }, scenes: [] } } } as SequenceSnapshot;
    const api = { listSequences: vi.fn(async () => [selected]), getSequence: vi.fn(async () => selected) } as unknown as SequenceApiClient;
    render(<StoryboardLibrary client={api} outputs={[]} />);
    fireEvent.click(screen.getByText("ストーリー"));
    await screen.findByRole("option", { name: "小さな旅" });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: story.id } });
    await screen.findByText("朝から夜まで続く物語。");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
  it("親OutputVersionが一致する加工版を原画の隣に表示する", async () => {
    render(<StoryboardLibrary client={client()} outputs={[
      { id: "a", outputVersionId: "out_original", title: "原画" },
      { id: "b", outputVersionId: "out_upscale", parentOutputVersionId: "out_original", title: "拡大版" },
      { id: "c", outputVersionId: "out_mosaic", parentOutputVersionId: "out_original", title: "モザイク版" },
      { id: "d", outputVersionId: "out_other", parentOutputVersionId: "out_unrelated", title: "別原画の加工" },
    ]} />);
    fireEvent.click(screen.getByText("ストーリー"));
    await screen.findByRole("option", { name: "小さな旅" });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: story.id } });
    expect(await screen.findByText("拡大版")).toBeInTheDocument();
    expect(screen.getByText("モザイク版")).toBeInTheDocument();
    expect(screen.queryByText("別原画の加工")).not.toBeInTheDocument();
  });
  it("採用した過去Runと実送信promptを表示する", async () => {
    const selected = { ...story, items: [{ ...story.items[0], overrides: { adopted_output_version_id: "out_original" },
      runs: [{ ...story.items[0].runs[0], canonicalPrompt: "canonical scene prompt" },
        { runId: "run_2", itemId: "scene_1", ordinal: 1, status: "succeeded", outputs: [{ outputVersionId: "out_new", runId: "run_2" }] }] }] };
    const api = { listSequences: vi.fn(async () => [selected]), getSequence: vi.fn(async () => selected) } as unknown as SequenceApiClient;
    render(<StoryboardLibrary client={api} outputs={[{ id: "a", outputVersionId: "out_original", title: "採用画像" }, { id: "b", outputVersionId: "out_new", title: "別画像" }]} />);
    fireEvent.click(screen.getByText("ストーリー"));
    await screen.findByRole("option", { name: "小さな旅" });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: story.id } });
    expect(await screen.findByText("採用画像")).toBeInTheDocument();
    expect(screen.queryByText("別画像")).not.toBeInTheDocument();
    expect(screen.getByText(/canonical scene prompt/)).toBeInTheDocument();
  });
  it("本文とScene意図、同じOutputVersionの原画・加工版を並べる", async () => {
    const selected = { ...story, provenance: { ...story.provenance, storyboard_automation: { ...(story.provenance?.storyboard_automation as Record<string, unknown>), stage: "failed" } } } as SequenceSnapshot;
    const api = { listSequences: vi.fn(async () => [selected]), getSequence: vi.fn(async () => selected) } as unknown as SequenceApiClient;
    render(<StoryboardLibrary client={api} outputs={[{ id: "a", outputVersionId: "out_original", title: "原画プレビュー" }, { id: "b", outputVersionId: "out_edit", title: "加工プレビュー" }]} />);
    fireEvent.click(screen.getByText("ストーリー"));
    await screen.findByRole("option", { name: "小さな旅" });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: story.id } });
    expect(await screen.findByText("朝、二人は旅に出た。")).toBeInTheDocument();
    expect(screen.getByText("朝から夜まで続く物語。")).toBeInTheDocument();
    expect(screen.getByText("駅へ向かう")).toBeInTheDocument();
    expect(screen.getByText("原画プレビュー")).toBeInTheDocument();
    expect(screen.getByText("加工プレビュー")).toBeInTheDocument();
    expect(screen.getByText(/原画 out_original に関連付け/)).toBeInTheDocument();
  });
  it("投影されていない画像を生成済みプレビューとして扱わない", async () => {
    render(<StoryboardLibrary client={client()} outputs={[]} />);
    fireEvent.click(screen.getByText("ストーリー"));
    await screen.findByRole("option", { name: "小さな旅" });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: story.id } });
    await waitFor(() => expect(screen.getByText("原画: 画像は一覧にまだありません。")).toBeInTheDocument());
    expect(screen.getByText("加工版: 画像は一覧にまだありません。")).toBeInTheDocument();
  });
  it("Gallery先頭ページにない3 Sceneの原画と加工版をSequence参照から表示する", async () => {
    const items = [1, 2, 3].map((n) => ({ ...story.items[0], itemId: `scene_${n}`, ordinal: n, description: `場面の文章${n}`, runs: [{ ...story.items[0].runs[0], runId: `run_${n}`, outputs: [{ outputVersionId: `out_${n}`, runId: `run_${n}`, assetId: `ast_original_${n}` }] }] }));
    const selected = { ...story, items, provenance: { ...story.provenance, storyboard_automation: { scenes: items.map((item, i) => ({ item_id: item.itemId, attempts: [{ run_id: `run_${i + 1}`, postprocess: { receipt: { final: { output_version_id: `edit_${i + 1}`, asset_id: `ast_edit_${i + 1}` } } } }] })) } } } as SequenceSnapshot;
    const api = { listSequences: vi.fn(async () => [selected]), getSequence: vi.fn(async () => selected) } as unknown as SequenceApiClient;
    render(<StoryboardLibrary client={api} outputs={[{ id: "unrelated", outputVersionId: "other", title: "無関係" }]} />);
    fireEvent.click(screen.getByText("ストーリー"));
    await screen.findByRole("option", { name: "小さな旅" });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: story.id } });
    expect(await screen.findByText("朝から夜まで続く物語。")).toBeInTheDocument();
    for (const n of [1, 2, 3]) {
      const section = screen.getByRole("region", { name: `Scene ${n}` });
      expect(section).toHaveTextContent(`場面の文章${n}`);
      const cards = Array.from(section.querySelectorAll('[data-testid="media"]'));
      expect(cards.map(card => [card.getAttribute("data-output"), card.getAttribute("data-route")])).toEqual([
        [`out_${n}`, `/api/v1/assets/ast_original_${n}/content`],
        [`edit_${n}`, `/api/v1/assets/ast_edit_${n}/content`],
      ]);
    }
  });
  it("scope切替時は以前の物語を表示しない", async () => {
    const first = client(); const second = client();
    const view = render(<StoryboardLibrary client={first} outputs={[]} />);
    fireEvent.click(screen.getByText("ストーリー"));
    await screen.findByRole("option", { name: "小さな旅" });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: story.id } });
    await screen.findByText("朝、二人は旅に出た。");
    view.rerender(<StoryboardLibrary client={second} outputs={[]} />);
    expect(screen.queryByText("朝、二人は旅に出た。")).not.toBeInTheDocument();
  });

  it("選択変更後に旧Sequenceの遅い応答を表示しない", async () => {
    let resolveOld!: (value: SequenceSnapshot) => void;
    const oldResponse = new Promise<SequenceSnapshot>((resolve) => { resolveOld = resolve; });
    const newer = { ...story, id: "seq_new", title: "新しい物語", summary: "新しい本文" };
    const api = { listSequences: vi.fn(async () => [story, newer]), getSequence: vi.fn((id: string) => id === story.id ? oldResponse : Promise.resolve(newer)) } as unknown as SequenceApiClient;
    render(<StoryboardLibrary client={api} outputs={[]} />);
    fireEvent.click(screen.getByText("ストーリー"));
    await screen.findByRole("option", { name: "新しい物語" });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: story.id } });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: newer.id } });
    await screen.findByText("新しい本文");
    resolveOld(story);
    await waitFor(() => expect(screen.queryByText("朝、二人は旅に出た。")).not.toBeInTheDocument());
  });

  it("新Run処理中に旧画像を最新画像として表示しない", async () => {
    const pending = { ...story, items: [{ ...story.items[0], runs: [...story.items[0].runs, { runId: "run_2", itemId: "scene_1", ordinal: 1, status: "running", outputs: [] }] }] };
    const api = { listSequences: vi.fn(async () => [pending]), getSequence: vi.fn(async () => pending) } as unknown as SequenceApiClient;
    render(<StoryboardLibrary client={api} outputs={[{ id: "a", outputVersionId: "out_original", title: "旧画像" }]} />);
    fireEvent.click(screen.getByText("ストーリー"));
    await screen.findByRole("option", { name: "小さな旅" });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: story.id } });
    expect(await screen.findByText(/最新Run: running/)).toBeInTheDocument();
    expect(screen.queryByText("旧画像")).not.toBeInTheDocument();
  });

  it("採用済み旧版があるとき新Run処理中も採用版を表示し続ける", async () => {
    const selected = { ...story, items: [{ ...story.items[0], overrides: { adopted_output_version_id: "out_original" },
      runs: [{ ...story.items[0].runs[0], canonicalPrompt: "canonical scene prompt" },
        { runId: "run_2", itemId: "scene_1", ordinal: 1, status: "running", outputs: [] }] }] };
    const api = { listSequences: vi.fn(async () => [selected]), getSequence: vi.fn(async () => selected) } as unknown as SequenceApiClient;
    render(<StoryboardLibrary client={api} outputs={[{ id: "a", outputVersionId: "out_original", title: "採用画像" }, { id: "b", outputVersionId: "out_new", title: "別画像" }]} />);
    fireEvent.click(screen.getByText("ストーリー"));
    await screen.findByRole("option", { name: "小さな旅" });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: story.id } });
    expect(await screen.findByText("採用画像")).toBeInTheDocument();
    expect(screen.getByText("採用版を表示しています。")).toBeInTheDocument();
    expect(screen.getByText(/新しい生成は処理中です（Run run_2: running）/)).toBeInTheDocument();
    expect(screen.queryByText("別画像")).not.toBeInTheDocument();
    expect(screen.queryByText(/最新Run:/)).not.toBeInTheDocument();
    expect(screen.getByText(/canonical scene prompt/)).toBeInTheDocument();
  });

  it("採用済み旧版があるとき新Run失敗でも採用版を表示し続ける", async () => {
    const selected = { ...story, items: [{ ...story.items[0], overrides: { adopted_output_version_id: "out_original" },
      runs: [{ ...story.items[0].runs[0] },
        { runId: "run_2", itemId: "scene_1", ordinal: 1, status: "failed", outputs: [] }] }] };
    const api = { listSequences: vi.fn(async () => [selected]), getSequence: vi.fn(async () => selected) } as unknown as SequenceApiClient;
    render(<StoryboardLibrary client={api} outputs={[{ id: "a", outputVersionId: "out_original", title: "採用画像" }, { id: "b", outputVersionId: "out_new", title: "別画像" }]} />);
    fireEvent.click(screen.getByText("ストーリー"));
    await screen.findByRole("option", { name: "小さな旅" });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: story.id } });
    expect(await screen.findByText("採用画像")).toBeInTheDocument();
    expect(screen.getByText(/新しい生成に失敗しました（Run run_2: failed）/)).toBeInTheDocument();
    expect(screen.queryByText("別画像")).not.toBeInTheDocument();
    expect(screen.queryByText(/最新Run:/)).not.toBeInTheDocument();
  });

  it("正規化された採用IDだけでも採用版を表示する", async () => {
    const selected = { ...story, items: [{ ...story.items[0], adoptedOutputVersionId: "out_original",
      runs: [{ ...story.items[0].runs[0] },
        { runId: "run_2", itemId: "scene_1", ordinal: 1, status: "queued", outputs: [] }] }] };
    const api = { listSequences: vi.fn(async () => [selected]), getSequence: vi.fn(async () => selected) } as unknown as SequenceApiClient;
    render(<StoryboardLibrary client={api} outputs={[{ id: "a", outputVersionId: "out_original", title: "採用画像" }, { id: "b", outputVersionId: "out_new", title: "別画像" }]} />);
    fireEvent.click(screen.getByText("ストーリー"));
    await screen.findByRole("option", { name: "小さな旅" });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: story.id } });
    expect(await screen.findByText("採用画像")).toBeInTheDocument();
    expect(screen.getByText("採用版を表示しています。")).toBeInTheDocument();
    expect(screen.getByText(/新しい生成は処理中です（Run run_2: queued）/)).toBeInTheDocument();
    expect(screen.queryByText("別画像")).not.toBeInTheDocument();
  });

  it("採用IDがRun履歴に無い場合は採用版が無いと明示する", async () => {
    const selected = { ...story, items: [{ ...story.items[0], overrides: { adopted_output_version_id: "out_gone" },
      runs: [{ ...story.items[0].runs[0] },
        { runId: "run_2", itemId: "scene_1", ordinal: 1, status: "running", outputs: [] }] }] };
    const api = { listSequences: vi.fn(async () => [selected]), getSequence: vi.fn(async () => selected) } as unknown as SequenceApiClient;
    render(<StoryboardLibrary client={api} outputs={[{ id: "a", outputVersionId: "out_original", title: "採用画像" }, { id: "b", outputVersionId: "out_new", title: "別画像" }]} />);
    fireEvent.click(screen.getByText("ストーリー"));
    await screen.findByRole("option", { name: "小さな旅" });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: story.id } });
    expect(await screen.findByText("採用した版が見つかりません。")).toBeInTheDocument();
    expect(screen.queryByText("採用画像")).not.toBeInTheDocument();
    expect(screen.queryByText("別画像")).not.toBeInTheDocument();
    expect(screen.getByText(/新しい生成は処理中です（Run run_2: running）/)).toBeInTheDocument();
    expect(screen.queryByText(/最新Run:/)).not.toBeInTheDocument();
  });

  it("再表示後も同じ採用版を表示する", async () => {
    const selected = { ...story, items: [{ ...story.items[0], overrides: { adopted_output_version_id: "out_original" },
      runs: [{ ...story.items[0].runs[0] },
        { runId: "run_2", itemId: "scene_1", ordinal: 1, status: "running", outputs: [] }] }] };
    const api = { listSequences: vi.fn(async () => [selected]), getSequence: vi.fn(async () => selected) } as unknown as SequenceApiClient;
    render(<StoryboardLibrary client={api} outputs={[{ id: "a", outputVersionId: "out_original", title: "採用画像" }, { id: "b", outputVersionId: "out_new", title: "別画像" }]} />);
    fireEvent.click(screen.getByText("ストーリー"));
    await screen.findByRole("option", { name: "小さな旅" });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: story.id } });
    expect(await screen.findByText("採用画像")).toBeInTheDocument();
    fireEvent.click(screen.getByText("ストーリー"));
    await waitFor(() => expect(screen.queryByLabelText("ライブラリの物語")).not.toBeInTheDocument());
    fireEvent.click(screen.getByText("ストーリー"));
    await screen.findByRole("option", { name: "小さな旅" });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: story.id } });
    expect(await screen.findByText("採用画像")).toBeInTheDocument();
    expect(screen.queryByText("別画像")).not.toBeInTheDocument();
  });

  it("別Runのpromptが採用版の詳細に混ざらない", async () => {
    const selected = { ...story, items: [{ ...story.items[0], overrides: { adopted_output_version_id: "out_original" },
      runs: [{ ...story.items[0].runs[0], canonicalPrompt: "canonical scene prompt" },
        { runId: "run_2", itemId: "scene_1", ordinal: 1, status: "succeeded", canonicalPrompt: "new run prompt", outputs: [{ outputVersionId: "out_new", runId: "run_2" }] }] }] };
    const api = { listSequences: vi.fn(async () => [selected]), getSequence: vi.fn(async () => selected) } as unknown as SequenceApiClient;
    render(<StoryboardLibrary client={api} outputs={[{ id: "a", outputVersionId: "out_original", title: "採用画像" }, { id: "b", outputVersionId: "out_new", title: "別画像" }]} />);
    fireEvent.click(screen.getByText("ストーリー"));
    await screen.findByRole("option", { name: "小さな旅" });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: story.id } });
    expect(await screen.findByText("採用画像")).toBeInTheDocument();
    expect(screen.getByText(/canonical scene prompt/)).toBeInTheDocument();
    expect(screen.queryByText(/new run prompt/)).not.toBeInTheDocument();
    expect(screen.queryByText("別画像")).not.toBeInTheDocument();
  });

  it("画像一覧の取得失敗とStoryboard移動を区別する", async () => {
    const navigate = vi.fn();
    render(<StoryboardLibrary client={client()} outputs={[]} galleryStatus="error" onOpenStoryboard={navigate} />);
    fireEvent.click(screen.getByText("ストーリー"));
    await screen.findByRole("option", { name: "小さな旅" });
    fireEvent.change(screen.getByLabelText("ライブラリの物語"), { target: { value: story.id } });
    await screen.findByText("原画: 画像一覧を取得できませんでした。");
    fireEvent.click(screen.getByRole("button", { name: "Storyboardを開く" }));
    expect(navigate).toHaveBeenCalledWith(story.id);
  });

});
