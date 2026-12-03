import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { VideoComponentPicker } from "./VideoComponentPicker";
import { createFakeVariationProgramApiClient } from "./api/variationProgramClient";
import { videoPromptToText } from "./api/videoPromptComponents";
import type { VideoComponentResult } from "./api/videoPromptComponents";

const result: VideoComponentResult = {
  prompt: { media: "video", scene: "scene", subject_action: "action", motion: "motion", camera: "camera", timeline: "", audio_dialogue: "sound", reference_alignment: "ref", constraints: ["one", "two"] },
  provenance: { profile_id: "minimax_h3", profile_version: "1", components: [] },
  h3_composer: { draft: { shots: [{ shot_id: "shot_1", start_time_ms: null, description_ja: "scene", camera: { preset: "Static", speed: "", amplitude: "", freeform: "pan" }, transition: "Cut" }] }, unmapped_fields: { timeline: "later", camera_preset: "choose" }, guide: {} },
};

function client() {
  const api = createFakeVariationProgramApiClient();
  vi.spyOn(api, "listComponents").mockResolvedValue([{ componentId: "one", componentKind: "selectable", roleId: "situation", namespacePath: "test", status: "active", latestRevisionId: "rev1", latestRevision: { label: "Scene" } }, { componentId: "two", componentKind: "selectable", roleId: "camera", namespacePath: "camera", status: "active", latestRevisionId: "rev2", latestRevision: { label: "Pan" } }] as Awaited<ReturnType<typeof api.listComponents>>);
  api.promptFromVideoComponents = vi.fn().mockResolvedValue(result);
  return api;
}

describe("動画部品の組み立て", () => {
  it("部品一覧の取得中は空表示ではなく読み込み中を示す", async () => {
    const api = createFakeVariationProgramApiClient(); const user = userEvent.setup();
    let resolve: (items: Awaited<ReturnType<typeof api.listComponents>>) => void = () => undefined;
    vi.spyOn(api, "listComponents").mockReturnValue(new Promise(done => { resolve = done; }));
    render(<VideoComponentPicker client={api} mode="video" context={{ provider: "wan" }} />);
    await user.click(screen.getByRole("button", { name: "部品から組み立て" }));
    expect(screen.getByRole("status")).toHaveTextContent("部品を読み込み中…");
    expect(screen.queryByText("選択できる部品はありません。")).not.toBeInTheDocument();
    resolve([]);
    expect(await screen.findByText("選択できる部品はありません。")).toBeInTheDocument();
  });

  it("欄を指定順に変換し、既存入力への反映を確認する", async () => {
    expect(videoPromptToText(result.prompt)).toBe("scene\naction\nmotion\ncamera\nsound\nref\none; two");
    const api = client(); const apply = vi.fn(); const user = userEvent.setup();
    render(<VideoComponentPicker client={api} mode="video" context={{ provider: "wan", workflow: "workflow", family: "family" }} currentPrompt="existing" onApplyText={apply} />);
    await user.click(screen.getByRole("button", { name: "部品から組み立て" }));
    await user.click(await screen.findByRole("checkbox", { name: "Scene" }));
    await user.click(screen.getByRole("combobox", { name: "部品の役割" }));
    await user.click(screen.getByRole("option", { name: "camera" }));
    await user.click(screen.getByRole("checkbox", { name: "Pan" }));
    await user.click(screen.getByRole("button", { name: "プレビュー" }));
    expect(api.promptFromVideoComponents).toHaveBeenCalledWith({ selections: { situation: ["rev1"], camera: ["rev2"] }, provider: "wan", workflow: "workflow", family: "family" });
    expect(await screen.findByText("Profile: minimax_h3")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "反映" }));
    expect(apply).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: "取消" }));
    expect(apply).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: "反映" }));
    await user.click(screen.getByRole("button", { name: "末尾に追加" }));
    expect(apply).toHaveBeenCalledWith(`existing\n${videoPromptToText(result.prompt)}`);
  });
  it.each([[404, "選択した部品が見つかりません。部品一覧を更新してください。"], [422, "選択した部品の内容が正しくありません。"]])("HTTP %i を表示する", async (status, message) => {
    const api = client(); vi.mocked(api.promptFromVideoComponents!).mockRejectedValue({ status }); const user = userEvent.setup();
    render(<VideoComponentPicker client={api} mode="video" context={{}} />);
    await user.click(screen.getByRole("button", { name: "部品から組み立て" }));
    await user.click(await screen.findByRole("checkbox", { name: "Scene" }));
    await user.click(screen.getByRole("button", { name: "プレビュー" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(message);
  });
  it("H3 の未対応項目を表示して Shot を渡す", async () => {
    const api = client(); const add = vi.fn(); const user = userEvent.setup();
    render(<VideoComponentPicker client={api} mode="h3" context={{ provider: "minimax_h3" }} onAddShots={add} />);
    await user.click(screen.getByRole("button", { name: "部品から Shot を追加" }));
    await user.click(await screen.findByRole("checkbox", { name: "Scene" }));
    await user.click(screen.getByRole("button", { name: "プレビュー" }));
    expect(await screen.findByText(/追加した Shot の camera preset/)).toBeInTheDocument();
    expect(screen.getByText(/later/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Shot を追加" }));
    expect(add).toHaveBeenCalledWith(result.h3_composer);
  });
  it("H3 draft が無い応答はエラーとして表示する", async () => {
    const api = client(); vi.mocked(api.promptFromVideoComponents!).mockResolvedValue({ ...result, h3_composer: null }); const user = userEvent.setup();
    render(<VideoComponentPicker client={api} mode="h3" context={{ provider: "minimax_h3" }} />);
    await user.click(screen.getByRole("button", { name: "部品から Shot を追加" }));
    await user.click(await screen.findByRole("checkbox", { name: "Scene" }));
    await user.click(screen.getByRole("button", { name: "プレビュー" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("H3 Composer の draft を取得できませんでした。");
  });
});
