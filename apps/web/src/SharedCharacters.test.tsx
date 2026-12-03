import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import LibraryWorkspace from "./LibraryWorkspace";
import { createFakeVariationProgramApiClient } from "./api/variationProgramClient";
import { SharedCharacters, SharedCharacterReference } from "./SharedCharacters";
import type { SharedCharacterClient } from "./api/sharedCharacterClient";

const revision = { shared_id: "s", revision_id: "r", revision: 2, canonical_checksum: "sha", profile: { name: "花子", personality_summary: "明るい", appearance: "黒髪" } };
const adopted = { ...revision, revision: 1, connection_id: "c", base_url: "https://example.test", owner_user_id: "owner", version: 1, adopted_at: "2026-01-01", profile: { name: "花子", personality_summary: "静か", appearance: "黒髪" } };
function client(): SharedCharacterClient {
  return { status: vi.fn().mockResolvedValue({ status: "connected" }), remote: vi.fn().mockResolvedValue({ status: "connected", connection_id: "c", profiles: [{ shared_id: "s", name: "花子", revision: 2 }] }), adopted: vi.fn().mockResolvedValue({ items: [adopted] }), head: vi.fn().mockResolvedValue({ head_revision_id: "r" }), preview: vi.fn().mockResolvedValue({ preview_id: "p", connection_id: "c", revision, expected_version: 1, diff: [{ field: "personality_summary", before: "静か", after: "明るい" }] }), adopt: vi.fn().mockResolvedValue({}), checkUpdate: vi.fn().mockResolvedValue({ head: revision, withdrawn: true }), links: vi.fn().mockResolvedValue({ items: [] }), link: vi.fn(), unlink: vi.fn(), candidates: vi.fn().mockResolvedValue({ items: [{ connection_id: "c", shared_id: "s", asset_type: "prompt_component", asset_id: "a", name: "花子" }] }), applyCandidates: vi.fn().mockResolvedValue({}), reverseAll: vi.fn().mockResolvedValue({ items: [] }), reverse: vi.fn().mockResolvedValue({ items: [adopted] }), previewNumber: vi.fn().mockResolvedValue({ preview_id: "p1", connection_id: "c", revision: { ...revision, revision_id: "r1", revision: 1, profile: adopted.profile }, expected_version: 1, diff: [], current_revision: 1, is_current: true }), snapshots: vi.fn().mockResolvedValue({ items: [{ revision_id: "r", revision: 2, profile: revision.profile, canonical_checksum: "b".repeat(64), fetched_at: "2026-01-02", adopted: true }, { revision_id: "r1", revision: 1, profile: adopted.profile, canonical_checksum: "a".repeat(64), fetched_at: "2026-01-01", adopted: false }] }), previewSnapshot: vi.fn().mockResolvedValue({ preview_id: "p0", connection_id: "c", revision: { ...revision, revision_id: "r1", revision: 1, profile: adopted.profile }, expected_version: 2, diff: [{ field: "personality_summary", before: "明るい", after: "静か" }], current_revision: 2, is_current: false }) };
}

describe("共有キャラクター", () => {
  it("確認した版だけを明示操作で採用し、候補も選択後にリンクする", async () => {
    const api = client(); render(<SharedCharacters client={api} components={[]} onClose={vi.fn()} />);
    fireEvent.click(await screen.findByText("最新版を確認"));
    await screen.findByText("採用中: 静か");
    expect(api.adopt).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText("版 2 を採用"));
    await waitFor(() => expect(api.adopt).toHaveBeenCalledOnce());
    fireEvent.click(screen.getByText("候補を確認"));
    const checkbox = await screen.findByRole("checkbox");
    expect(api.applyCandidates).not.toHaveBeenCalled();
    fireEvent.click(checkbox); fireEvent.click(screen.getByText("選択した候補をリンク"));
    await waitFor(() => expect(api.applyCandidates).toHaveBeenCalledOnce());
  });
  it("旧版を版番号で取得し、採用中の版は採用操作を出さない", async () => {
    const api = client(); render(<SharedCharacters client={api} components={[]} onClose={vi.fn()} />);
    const input = (await screen.findAllByLabelText("版番号"))[0];
    fireEvent.change(input, { target: { value: "1" } });
    fireEvent.click(screen.getAllByText("指定した版を確認")[0]);
    await waitFor(() => expect(api.previewNumber).toHaveBeenCalledWith("s", 1));
    expect(await screen.findByText("この版を採用中です。")).toBeTruthy();
    expect(screen.queryByText("版 1 を採用")).toBeNull();
    expect(api.adopt).not.toHaveBeenCalled();
  });
  it("41に接続できなくても保存済みの旧版と比較して採用し直せる", async () => {
    const api = client();
    vi.mocked(api.remote).mockResolvedValue({ status: "unavailable", profiles: [] });
    vi.mocked(api.adopted).mockResolvedValue({ items: [{ ...adopted, revision: 2, revision_id: "r", profile: revision.profile, version: 2 }] });
    render(<SharedCharacters client={api} components={[]} onClose={vi.fn()} />);
    expect(await screen.findByText("確認不可")).toBeTruthy();
    fireEvent.click(screen.getByText("花子 · 版 2"));
    expect(await screen.findByText("版 2（採用中）")).toBeTruthy();
    fireEvent.click(screen.getByText("この版と比較"));
    await waitFor(() => expect(api.previewSnapshot).toHaveBeenCalledWith(expect.objectContaining({ shared_id: "s" }), "r1"));
    expect(await screen.findByText("採用中: 明るい")).toBeTruthy();
    expect(api.adopt).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText("版 1 を採用"));
    await waitFor(() => expect(api.adopt).toHaveBeenCalledWith(expect.objectContaining({ preview_id: "p0" })));
    expect(await screen.findByText("版 1 を採用しました。生成ではこの版を使います。", { exact: false })).toBeTruthy();
  });
  it("採用件数によらず一覧だけで更新を判定する", async () => {
    const api = client();
    vi.mocked(api.adopted).mockResolvedValue({ items: Array.from({ length: 85 }, (_, i) => ({ ...adopted, shared_id: i === 0 ? "s" : `s${i}` })) });
    render(<SharedCharacters client={api} components={[]} onClose={vi.fn()} />);
    expect(await screen.findByText("更新あり")).toBeTruthy();
    expect(api.remote).toHaveBeenCalledTimes(1);
    expect(api.status).not.toHaveBeenCalled();
    expect(api.checkUpdate).not.toHaveBeenCalled();
  });
  it("多数の部品を一括取得し、候補確定後に参照を更新する", async () => {
    const api = client();
    const materials = createFakeVariationProgramApiClient();
    const template = (await materials.listComponents({ includeRevisions: true }))[0];
    vi.spyOn(materials, "listComponents").mockResolvedValue(Array.from({ length: 85 }, (_, i) => ({ ...template, componentId: `part${i}`, roleId: "character", status: "active" })));
    vi.mocked(api.reverseAll).mockResolvedValueOnce({ items: [] }).mockResolvedValue({ items: [{ asset_type: "prompt_component", asset_id: "part0", character: adopted }] });
    render(<LibraryWorkspace sharedCharacterClient={api} variationProgramApiClient={materials} activeSection="materials" />);
    await waitFor(() => expect(api.reverseAll).toHaveBeenCalledTimes(1));
    fireEvent.click(screen.getByText("Prompt Library の作成・Import / Export"));
    await waitFor(() => expect(materials.listComponents).toHaveBeenCalled());
    expect(api.reverse).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "共有キャラクター" }));
    fireEvent.click(await screen.findByText("候補を確認"));
    fireEvent.click(await screen.findByRole("checkbox"));
    fireEvent.click(screen.getByText("選択した候補をリンク"));
    await waitFor(() => expect(api.reverseAll).toHaveBeenCalledTimes(2));
    expect(await screen.findByText("共有キャラクター: 花子 · 採用版 1")).toBeTruthy();
    expect(api.reverse).not.toHaveBeenCalled();
  });
  it("管理名と種別を区別し、組み込み部品と identity pack を選択できる", async () => {
    const api = client();
    vi.mocked(api.remote).mockResolvedValue({ status: "connected", profiles: [
      { shared_id: "s", name: "花子", management_name: "花子", kind: "general", revision: 2 },
      { shared_id: "u", name: "花子", management_name: "花子_U1", kind: "u1", revision: 1 },
    ] });
    const component = { componentId: "builtin", roleId: "character", materialCategory: null, latestRevision: { label: "組み込み花子" } } as Parameters<typeof SharedCharacters>[0]["components"][number];
    render(<SharedCharacters client={api} components={[component]} identityPacks={[{ id: "pack", name: "顔セット" }]} onClose={vi.fn()} />);
    expect(await screen.findByText("花子_U1")).toBeTruthy();
    expect(screen.getByText("独自版_U1")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "花子 · 版 1" }));
    expect(await screen.findByRole("option", { name: "組み込み花子" })).toBeTruthy();
    fireEvent.change(screen.getByLabelText("素材の種類"), { target: { value: "identity_pack" } });
    expect(screen.getByRole("option", { name: "顔セット" })).toBeTruthy();
    expect(screen.queryByText(/owner/)).toBeNull();
  });
  it("更新比較をリンク操作より上に表示し、採用通知をその場に残す", async () => {
    const api = client();
    vi.mocked(api.checkUpdate).mockResolvedValue({ head: revision, diff: [], withdrawn: false, has_update: true });
    render(<SharedCharacters client={api} components={[]} onClose={vi.fn()} />);
    fireEvent.click(await screen.findByRole("button", { name: "花子 · 版 1" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "更新を確認" })).not.toBeDisabled());
    fireEvent.click(screen.getByRole("button", { name: "更新を確認" }));
    const panel = await screen.findByRole("region", { name: "版の比較" });
    expect(panel.compareDocumentPosition(screen.getByText("リンク済み素材")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "版 2 を採用" }));
    expect(await screen.findByText("版 2 を採用しました。生成ではこの版を使います。", { exact: false })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "閉じる" }));
    expect(screen.queryByText("版 2 を採用しました。生成ではこの版を使います。", { exact: false })).toBeNull();
  });
  it("名前と別名で素材を絞り、固有名と特徴を分ける", async () => {
    const api = client();
    const parts = [
      { componentId: "named", roleId: "character", namespacePath: "builtin/character/named/hanako", aliases: ["はな"], latestRevision: { label: "花子" } },
      { componentId: "feature", roleId: "character", namespacePath: "builtin/character/archetype/hair", latestRevision: { label: "黒髪" } },
    ] as Parameters<typeof SharedCharacters>[0]["components"];
    render(<SharedCharacters client={api} components={parts} onClose={vi.fn()} />);
    fireEvent.click(await screen.findByRole("button", { name: "花子 · 版 1" }));
    expect(screen.getByRole("group", { name: "固有名キャラ部品" }).textContent).toContain("花子");
    expect(screen.getByRole("group", { name: "特徴部品" }).textContent).toContain("黒髪");
    fireEvent.change(screen.getByLabelText("キャラ素材を検索"), { target: { value: "はな" } });
    expect(screen.getByRole("option", { name: "花子" })).toBeTruthy();
    expect(screen.queryByRole("option", { name: "黒髪" })).toBeNull();
  });
  it("リンクがない部品には参照見出しを表示しない", async () => {
    const api = client(); vi.mocked(api.reverse).mockResolvedValue({ items: [] });
    render(<SharedCharacterReference client={api} componentId="empty" collapsible />);
    await waitFor(() => expect(api.reverse).toHaveBeenCalled());
    expect(screen.queryByText("共有キャラクター参照")).toBeNull();
  });
  it("prompt 部品から採用済みの外見と性格を表示する", async () => {
    render(<SharedCharacterReference client={client()} componentId="a" />);
    expect(await screen.findByText("基本外見: 黒髪")).toBeTruthy();
    expect(screen.getByText("性格: 静か")).toBeTruthy();
  });
});
