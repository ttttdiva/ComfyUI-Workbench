import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { CharacterCatalogPicker } from "./CharacterCatalogPicker";
import type { CatalogCharacter, CharacterCatalogApiClient } from "./api/characterCatalogClient";
import { mapComponent } from "./api/variationProgramClient";

vi.mock("./usePresentationBack", () => ({ usePresentationBack: vi.fn() }));
const work = { workId: "w1", name: "作品A", canonicalTag: "work_a" };
const character: CatalogCharacter = { characterId: "c1", name: "アリス", canonicalTag: "alice_(work_a)", jaAliases: ["ありす"], postCount: 100, favorite: false, works: [work] };
const component = mapComponent({ component_id: "pc1", role_id: "character", latest_revision_id: "r1", latest_revision: { component_revision_id: "r1", label: "アリス" } });
function client(): CharacterCatalogApiClient {
  return { listWorks: vi.fn().mockResolvedValue([work]), listCharacters: vi.fn().mockResolvedValue({ items: [character], total: 1 }), componentize: vi.fn().mockResolvedValue(component), setFavorite: vi.fn().mockResolvedValue({ ...character, favorite: true }), previewImport: vi.fn(), commitImport: vi.fn() };
}
function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(yes => { resolve = yes; }); return { promise, resolve }; }

describe("CharacterCatalogPicker", () => {
  it("作品・日本語検索・お気に入りをAPIへ渡し、指定slotだけに選択を通知する", async () => {
    const api = client(); const onSelect = vi.fn(); const onClose = vi.fn();
    render(<CharacterCatalogPicker projectId="p1" apiClient={api} slotIndex={1} onSelect={onSelect} onClose={onClose} />);
    await screen.findByText("アリス");
    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "ありす" } });
    await waitFor(() => expect(api.listCharacters).toHaveBeenLastCalledWith(expect.objectContaining({ query: "ありす" })));
    fireEvent.click(screen.getByRole("button", { name: "★ お気に入り" }));
    await waitFor(() => expect(api.listCharacters).toHaveBeenLastCalledWith(expect.objectContaining({ favorite: true })));
    fireEvent.click(await screen.findByRole("button", { name: "アリスをCharacter 2に選択" }));
    await waitFor(() => expect(onSelect).toHaveBeenCalledWith(component, 1));
    expect(api.componentize).toHaveBeenCalledWith("c1", "w1", expect.any(String), "p1");
    expect(onClose).toHaveBeenCalledTimes(1);
  });
  it("未取得の投稿数を未取得と表示し、実際の0件は0と表示する", async () => {
    const api = client();
    vi.mocked(api.listCharacters).mockResolvedValue({
      items: [
        { ...character, postCount: null },
        { ...character, characterId: "c0", name: "ゼロ", canonicalTag: "zero", postCount: 0 },
      ],
      total: 2,
    });
    render(<CharacterCatalogPicker projectId="p1" apiClient={api} slotIndex={0} onSelect={vi.fn()} onClose={vi.fn()} />);
    expect(await screen.findByText(/Danbooru投稿数: 未取得/)).toBeInTheDocument();
    expect(screen.getByText(/Danbooru投稿数: 0/)).toBeInTheDocument();
  });
  it("閉じた後のComponent応答を選択へ反映せず、連打で二重登録しない", async () => {
    const api = client(); const result = deferred<typeof component>();
    vi.mocked(api.componentize).mockReturnValue(result.promise);
    const onSelect = vi.fn(); const onClose = vi.fn();
    render(<CharacterCatalogPicker projectId="p1" apiClient={api} slotIndex={2} onSelect={onSelect} onClose={onClose} />);
    const button = await screen.findByRole("button", { name: "アリスをCharacter 3に選択" });
    fireEvent.click(button); fireEvent.click(button);
    expect(api.componentize).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    await act(async () => result.resolve(component));
    expect(onSelect).not.toHaveBeenCalled();
    expect(onClose).toHaveBeenCalledTimes(1);
  });
  it("slot変更後に到着した選択応答を破棄する", async () => {
    const api = client(); const result = deferred<typeof component>();
    vi.mocked(api.componentize).mockReturnValue(result.promise);
    const onSelect = vi.fn(); const onClose = vi.fn();
    const view = render(<CharacterCatalogPicker projectId="p1" apiClient={api} slotIndex={0} onSelect={onSelect} onClose={onClose} />);
    fireEvent.click(await screen.findByRole("button", { name: "アリスをCharacter 1に選択" }));
    view.rerender(<CharacterCatalogPicker projectId="p1" apiClient={api} slotIndex={1} onSelect={onSelect} onClose={onClose} />);
    await act(async () => result.resolve(component));
    expect(onSelect).not.toHaveBeenCalled();
    expect(onClose).not.toHaveBeenCalled();
  });
  it("古い検索応答が新しい結果を上書きしない", async () => {
    const api = client(); const older = deferred<{ items: CatalogCharacter[]; total: number }>();
    vi.mocked(api.listCharacters).mockReturnValueOnce(older.promise).mockResolvedValueOnce({ items: [{ ...character, name: "新しい結果" }], total: 1 });
    render(<CharacterCatalogPicker projectId="p1" apiClient={api} slotIndex={0} onSelect={vi.fn()} onClose={vi.fn()} />);
    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "new" } });
    await screen.findByText("新しい結果");
    await act(async () => older.resolve({ items: [character], total: 1 }));
    expect(screen.queryByText("アリス")).not.toBeInTheDocument();
    expect(screen.getByText("新しい結果")).toBeInTheDocument();
  });
  it("複数作品に所属する場合は作品を勝手に決めず、選択を要求する", async () => {
    const api = client();
    vi.mocked(api.listCharacters).mockResolvedValue({ items: [{ ...character, works: [work, { ...work, workId: "w2", name: "作品B" }] }], total: 1 });
    render(<CharacterCatalogPicker projectId="p1" apiClient={api} slotIndex={0} onSelect={vi.fn()} onClose={vi.fn()} />);
    expect(await screen.findByRole("button", { name: "アリスをCharacter 1に選択" })).toBeDisabled();
    expect(screen.getByRole("combobox", { name: "アリスの所属作品" })).toBeInTheDocument();
    expect(api.componentize).not.toHaveBeenCalled();
  });
  it("失敗後は同じidempotency keyで選択を再試行できる", async () => {
    const api = client(); vi.mocked(api.componentize).mockRejectedValueOnce(new Error("再試行してください"));
    render(<CharacterCatalogPicker projectId="p1" apiClient={api} slotIndex={0} onSelect={vi.fn()} onClose={vi.fn()} />);
    fireEvent.click(await screen.findByRole("button", { name: "アリスをCharacter 1に選択" }));
    await screen.findByRole("alert");
    fireEvent.click(screen.getByRole("button", { name: "アリスをCharacter 1に選択" }));
    await waitFor(() => expect(api.componentize).toHaveBeenCalledTimes(2));
    expect(vi.mocked(api.componentize).mock.calls[0]).toEqual(vi.mocked(api.componentize).mock.calls[1]);
  });
  it("お気に入り最終ページが空になったら存在するページへ戻す", async () => {
    const api = client(); let removed = false;
    vi.mocked(api.listCharacters).mockImplementation(async input => ({ total: removed ? 50 : 51, items: removed && input?.offset === 50 ? [] : [{ ...character, favorite: true }] }));
    vi.mocked(api.setFavorite).mockImplementation(async () => { removed = true; return character; });
    render(<CharacterCatalogPicker projectId="p1" apiClient={api} slotIndex={0} onSelect={vi.fn()} onClose={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "★ お気に入り" }));
    fireEvent.click(await screen.findByRole("button", { name: "次へ" }));
    await waitFor(() => expect(api.listCharacters).toHaveBeenLastCalledWith(expect.objectContaining({ offset: 50 })));
    fireEvent.click(await screen.findByRole("button", { name: "アリスのお気に入り" }));
    await waitFor(() => expect(api.listCharacters).toHaveBeenLastCalledWith(expect.objectContaining({ offset: 0, favorite: true })));
    expect(screen.queryByText("51–50 / 50 件")).not.toBeInTheDocument();
  });
  it("Escapeで閉じる", async () => {
    const onClose = vi.fn(); render(<CharacterCatalogPicker projectId="p1" apiClient={client()} slotIndex={0} onSelect={vi.fn()} onClose={onClose} />);
    await screen.findByText("アリス"); fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });
  it("日本語IMEのcomposition中はEnter/Escapeで確定・closeせず、終了後のEscapeだけ閉じる", async () => {
    const api = client(); const onClose = vi.fn(); const onSelect = vi.fn();
    render(<CharacterCatalogPicker projectId="p1" apiClient={api} slotIndex={0} onSelect={onSelect} onClose={onClose} />);
    const input = await screen.findByRole("searchbox");
    fireEvent.compositionStart(input);
    fireEvent.compositionUpdate(input, { data: "に" });
    fireEvent.change(input, { target: { value: "に" } });
    fireEvent.keyDown(input, { key: "Enter", code: "Enter", isComposing: true, keyCode: 229 });
    fireEvent.keyDown(window, { key: "Escape", code: "Escape", isComposing: true, keyCode: 229 });
    expect(api.componentize).not.toHaveBeenCalled();
    expect(onSelect).not.toHaveBeenCalled();
    expect(onClose).not.toHaveBeenCalled();
    fireEvent.compositionEnd(input, { data: "日本語" });
    fireEvent.change(input, { target: { value: "日本語" } });
    fireEvent.keyDown(window, { key: "Escape", code: "Escape", isComposing: false, keyCode: 27 });
    expect(onClose).toHaveBeenCalledTimes(1);
  });
  it("空一覧で架空のキャラを出さず、取り込み入口を示す", async () => {
    const api = client(); vi.mocked(api.listCharacters).mockResolvedValue({ items: [], total: 0 });
    render(<CharacterCatalogPicker projectId="p1" apiClient={api} slotIndex={0} onSelect={vi.fn()} onClose={vi.fn()} />);
    await screen.findByText(/一致するキャラクターはありません/);
    fireEvent.click(screen.getByRole("button", { name: "候補JSONを取り込む" }));
    expect(screen.getByRole("region", { name: "キャラクター候補JSONの取り込み" })).toBeInTheDocument();
  });
});
