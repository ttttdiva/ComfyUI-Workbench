import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { CharacterCatalogImport } from "./CharacterCatalogImport";
import type { CatalogImportPreview, CharacterCatalogApiClient } from "./api/characterCatalogClient";

const preview: CatalogImportPreview = { preview_id: "p1", checksum: "hash", works: [{ work_key: "w1", name: "作品A", canonical_tag: "work_a", category: "game" }], candidates: [{ candidate_id: "yes", work_key: "w1", name: "採用候補", canonical_tag: "character_a", post_count: 20, overlap: .8, selected_by_default: true }, { candidate_id: "low", work_key: "w1", name: "低共起候補", canonical_tag: "character_b", post_count: 10, overlap: .1, selected_by_default: false }], errors: [], warnings: [] };
const client = (): CharacterCatalogApiClient => ({ listWorks: vi.fn(), listCharacters: vi.fn(), setFavorite: vi.fn(), componentize: vi.fn(), previewImport: vi.fn().mockResolvedValue(preview), commitImport: vi.fn().mockResolvedValue({ imported_works: 1, imported_characters: 1, updated_characters: 0, skipped: 0, replayed: false }) });
async function review(api: CharacterCatalogApiClient) {
  const onImported = vi.fn(); render(<CharacterCatalogImport apiClient={api} onImported={onImported} />);
  fireEvent.change(screen.getByRole("textbox", { name: "候補JSON本文" }), { target: { value: "{}" } });
  fireEvent.click(screen.getByRole("button", { name: "候補を確認" }));
  await screen.findByText("採用候補"); return onImported;
}
describe("CharacterCatalogImport", () => {
  it("previewで保存せず低共起候補は未選択、採用候補だけchecksum付きでcommitする", async () => {
    const api = client(); const onImported = await review(api);
    expect(api.commitImport).not.toHaveBeenCalled();
    const choices = screen.getAllByRole("checkbox"); expect(choices[0]).toBeChecked(); expect(choices[1]).not.toBeChecked();
    fireEvent.click(screen.getByRole("button", { name: "選択した1件を保存" }));
    await waitFor(() => expect(onImported).toHaveBeenCalledTimes(1));
    expect(api.commitImport).toHaveBeenCalledWith("p1", "hash", ["yes"], expect.any(String));
  });
  it("ファイル読込中に以前の本文をpreviewできない", async () => {
    const api = client(); render(<CharacterCatalogImport apiClient={api} onImported={vi.fn()} />);
    fireEvent.change(screen.getByRole("textbox", { name: "候補JSON本文" }), { target: { value: "old" } });
    let resolve!: (value: string) => void;
    const file = new File(["new"], "new.json", { type: "application/json" });
    Object.defineProperty(file, "text", { value: () => new Promise<string>(yes => { resolve = yes; }) });
    fireEvent.change(screen.getByLabelText("候補JSONファイル"), { target: { files: [file] } });
    expect(screen.getByRole("textbox", { name: "候補JSON本文" })).toHaveValue("");
    expect(screen.getByRole("button", { name: "処理中…" })).toBeDisabled();
    await act(async () => resolve("new"));
    expect(screen.getByRole("textbox", { name: "候補JSON本文" })).toHaveValue("new");
    expect(api.previewImport).not.toHaveBeenCalled();
  });
  it("legacy書き出しの投稿数nullを未取得として表示する", async () => {
    const api = client(); vi.mocked(api.previewImport).mockResolvedValue({ ...preview, candidates: preview.candidates.map(item => ({ ...item, post_count: null })) });
    await review(api);
    expect(screen.getAllByText(/投稿数 未取得/)).toHaveLength(2);
  });
  it("不正データのpreviewはcommitできない", async () => {
    const api = client(); vi.mocked(api.previewImport).mockResolvedValue({ ...preview, errors: ["孤児workId"] });
    await review(api);
    expect(screen.getByRole("alert")).toHaveTextContent("孤児workId");
    expect(screen.getByRole("button", { name: "選択した1件を保存" })).toBeDisabled();
  });
  it("本文変更で古いpreviewの採用操作を破棄する", async () => {
    const api = client(); await review(api);
    fireEvent.change(screen.getByRole("textbox", { name: "候補JSON本文" }), { target: { value: "{\"changed\":true}" } });
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /件を保存/ })).not.toBeInTheDocument();
  });
  it("commit結果不明の再試行でreceipt keyを維持する", async () => {
    const api = client(); vi.mocked(api.commitImport).mockRejectedValueOnce(new Error("通信が切れました"));
    await review(api);
    fireEvent.click(screen.getByRole("button", { name: "選択した1件を保存" })); await screen.findByRole("alert");
    fireEvent.click(screen.getByRole("button", { name: "選択した1件を保存" }));
    await waitFor(() => expect(api.commitImport).toHaveBeenCalledTimes(2));
    expect(vi.mocked(api.commitImport).mock.calls[0]).toEqual(vi.mocked(api.commitImport).mock.calls[1]);
  });
});
