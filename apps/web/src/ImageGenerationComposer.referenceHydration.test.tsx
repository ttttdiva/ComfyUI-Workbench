import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ImageGenerationComposer, type ImageGenerationComposerProps } from "./ImageGenerationComposer";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import type { ImageModelSelection } from "./api/imageGenerationTypes";
import type { LibraryAsset } from "./api/coreTypes";
import type { CreationArtifact } from "./api/creationArtifactsClient";

const ph3: ImageModelSelection = {
  imageModelSelectionId: "ims_1899d4cc4e1137c74fe627048ac4a473", modelId: "imd_0b89cd0add8ec1abdeb1d71430666e61", familyId: "p-h3-image", workflowKey: "builtin_ph3_image",
  label: "P-H3-Image", executorKind: "comfy", transport: "local", available: true, issues: [], maxReferenceAssets: 8, maxInputAssets: 8,
  supportedAttachmentRoles: ["reference"], controls: [], defaults: {},
  structuredCapabilities: { multiCharacter: false, maxCharacterPrompts: 0, characterPositioning: false, perCharacterNegativePrompt: false, imageToImage: false, inpaintMode: "unsupported", vibeTransfer: false, maxVibes: 0, alphaOutput: false },
};
const assets: LibraryAsset[] = Array.from({ length: 9 }, (_, i) => ({ assetId: `ast_hydration_${i}`, label: `Reference ${i}`, mediaType: "picture", mimeType: "image/png", state: "ready", checksum: "a".repeat(64), contentUrl: `/api/v1/assets/ast_hydration_${i}/content` }));
function documentWith(ids: number[], id = "pdr_hydration"): CreationArtifact {
  return { id, media: "image", label: "Synthetic reference draft", prompt: "A landscape", status: "edited", revisionId: `prv_${id}`, revisionChecksum: "b".repeat(64), revision: 1,
    references: ids.map(i => ({ source_type: "asset", reference_id: assets[i].assetId, checksum: assets[i].checksum, role: "reference" })),
    settings: { image_model_selection_id: ph3.imageModelSelectionId }, outputIds: [], outputCount: 0, createdAt: "2026-11-05T00:00:00Z", updatedAt: "2026-11-05T00:00:00Z" };
}
function scopedDocument(ids: number[], id = "pdr_hydration"): CreationArtifact {
  return { ...documentWith(ids, id), workspaceId: "workspace", projectId: "project-A" };
}
async function mount(initial: Partial<ImageGenerationComposerProps> = {}) {
  const api = createFakeImageGenerationApiClient();
  const catalog = await api.getImageGenerationCatalog!();
  const qwen = { ...ph3, imageModelSelectionId: "ims_hydration_other", modelId: "other", familyId: "qwen", workflowKey: "other", providerFamily: "qwen", executorKind: "remote_image" as const, label: "Other", maxReferenceAssets: 10, maxInputAssets: 10 };
  api.getImageGenerationCatalog = vi.fn().mockResolvedValue({ ...catalog, selections: [ph3, qwen], defaults: { image_model_selection_id: ph3.imageModelSelectionId }, providerDefaults: {} });
  const create = vi.spyOn(api, "createGeneration");
  const draft = vi.fn();
  const openLibrary = vi.fn();
  const referencePickerRef: NonNullable<ImageGenerationComposerProps["referencePickerRef"]> = {};
  const assistantDraftRef: NonNullable<ImageGenerationComposerProps["assistantDraftRef"]> = { current: undefined };
  const primaryGenerateRef: NonNullable<ImageGenerationComposerProps["primaryGenerateRef"]> = {};
  let props: ImageGenerationComposerProps = { apiClient: api, assets, prompt: "A landscape", setPrompt: vi.fn(), onJobCreated: vi.fn(), onOpenLibrary: openLibrary, onCurrentCreationStateChange: draft, referencePickerRef, assistantDraftRef, primaryGenerateRef, projectScopeKey: "workspace:project-A", ...initial };
  const composer = () => <><button type="button" onClick={() => void primaryGenerateRef.current?.()}>Project Generate</button><ImageGenerationComposer {...props} /></>;
  const view = render(composer());
  await screen.findByRole("checkbox", { name: "プロンプト拡張" });
  return { create, draft, openLibrary, referencePickerRef, assistantDraftRef, rerender(patch: Partial<ImageGenerationComposerProps>) { props = { ...props, ...patch }; view.rerender(composer()); } };
}
const generate = () => screen.getByRole("button", { name: "Generate preview" });
const savedIds = (reader: NonNullable<ImageGenerationComposerProps["assistantDraftRef"]>) => reader.current!().state.references?.map(pin => pin.reference_id);

beforeEach(() => { vi.stubGlobal("fetch", vi.fn(() => Promise.reject(new Error("外部通信は禁止")))); });
afterEach(() => { expect(fetch).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

describe("保存参照の非同期Library復元", () => {
  it("Library到着前もSave pinを維持し、同じrevisionへの遅延到着で順序を復元する", async () => {
    const h = await mount({ activeCreationArtifact: documentWith([1, 0]), assets: [] });
    expect(generate()).toBeDisabled();
    expect(savedIds(h.assistantDraftRef)).toEqual([assets[1].assetId, assets[0].assetId]);
    await userEvent.setup().click(screen.getByRole("button", { name: "Project Generate" }));
    expect(h.create).not.toHaveBeenCalled();
    h.rerender({ assets });
    await waitFor(() => expect(generate()).toBeEnabled());
    const rows = within(screen.getByLabelText("順序付き参照画像")).getAllByText(/Image [12]/);
    expect(rows.map(row => row.parentElement?.textContent)).toEqual([expect.stringContaining("Reference 1"), expect.stringContaining("Reference 0")]);
    expect(savedIds(h.assistantDraftRef)).toEqual([assets[1].assetId, assets[0].assetId]);
    expect(h.assistantDraftRef.current!().state.references?.map(pin => pin.checksum)).toEqual([assets[1].checksum, assets[0].checksum]);
    await userEvent.setup().click(screen.getByRole("button", { name: "Project Generate" }));
    await waitFor(() => expect(h.create).toHaveBeenCalledOnce());
    expect(h.create.mock.calls[0][0].inputAssetIds).toEqual([assets[1].assetId, assets[0].assetId]);
    expect(h.create.mock.calls[0][0].creationArtifactPin).toEqual({ artifactId: "pdr_hydration", revisionId: "prv_pdr_hydration", revisionChecksum: "b".repeat(64) });
  });

  it("一時的な空一覧でpinを失わず、pending中の明示除去は遅延到着で戻らない", async () => {
    const h = await mount({ activeCreationArtifact: documentWith([0]) });
    await waitFor(() => expect(generate()).toBeEnabled());
    h.rerender({ assets: [] });
    await waitFor(() => expect(generate()).toBeDisabled());
    expect(savedIds(h.assistantDraftRef)).toEqual([assets[0].assetId]);
    const unavailable = await screen.findByRole("group", { name: "利用できない参照画像" });
    await userEvent.setup().click(within(unavailable).getByRole("button", { name: /Remove/ }));
    expect(savedIds(h.assistantDraftRef)).toEqual([]);
    h.rerender({ assets });
    await waitFor(() => expect(generate()).toBeEnabled());
    expect(savedIds(h.assistantDraftRef)).toEqual([]);
    expect(screen.getByRole("button", { name: "Select reference Reference 0" })).toHaveAttribute("aria-pressed", "false");
  });

  it.each(["trashed", "quarantined", "uploading", "checksum", "mime"])("%sは元pinを無断置換せずGenerateを閉じる", async issue => {
    const bad: LibraryAsset = { ...assets[0], ...(issue === "checksum" ? { checksum: "c".repeat(64) } : issue === "mime" ? { mimeType: "video/mp4" } : { state: issue as LibraryAsset["state"] }) };
    const h = await mount({ activeCreationArtifact: documentWith([0]), assets: [bad] });
    expect(generate()).toBeDisabled();
    expect(h.assistantDraftRef.current!().state.references).toEqual([{ source_type: "asset", reference_id: assets[0].assetId, checksum: assets[0].checksum, role: "reference" }]);
    expect(await screen.findByRole("group", { name: "利用できない参照画像" })).toBeInTheDocument();
    expect(h.create).not.toHaveBeenCalled();
  });

  it("不正な保存checksumも黙って落とさず、明示除去まで生成を拒否する", async () => {
    const artifact = documentWith([0]);
    artifact.references[0].checksum = "invalid-existing-checksum";
    const h = await mount({ activeCreationArtifact: artifact });
    expect(generate()).toBeDisabled();
    expect(h.assistantDraftRef.current!().state.references?.[0].checksum).toBe("invalid-existing-checksum");
    const unavailable = await screen.findByRole("group", { name: "利用できない参照画像" });
    await userEvent.setup().click(within(unavailable).getByRole("button", { name: "Remove Reference 0" }));
    expect(savedIds(h.assistantDraftRef)).toEqual([]);
    expect(h.create).not.toHaveBeenCalled();
  });

  it("別draftの遅いLibrary到着を現draftへ再選択しない", async () => {
    const h = await mount({ activeCreationArtifact: documentWith([0]), assets: [] });
    h.rerender({ activeCreationArtifact: documentWith([1], "pdr_next"), assets: [assets[0]] });
    await waitFor(() => expect(savedIds(h.assistantDraftRef)).toEqual([assets[1].assetId]));
    expect(generate()).toBeDisabled();
    h.rerender({ assets: [assets[0], assets[1]] });
    await waitFor(() => expect(generate()).toBeEnabled());
    expect(savedIds(h.assistantDraftRef)).toEqual([assets[1].assetId]);
  });

  it("scopeが変わると旧pinを同名一覧だけで承認しない", async () => {
    const h = await mount({ activeCreationArtifact: documentWith([0]) });
    await waitFor(() => expect(generate()).toBeEnabled());
    h.rerender({ projectScopeKey: "workspace:project-B" });
    await waitFor(() => expect(generate()).toBeDisabled());
    expect(h.create).not.toHaveBeenCalled();
    h.rerender({ activeCreationArtifact: documentWith([1], "pdr_scoped") });
    await waitFor(() => expect(generate()).toBeEnabled());
    expect(savedIds(h.assistantDraftRef)).toEqual([assets[1].assetId]);
  });

  it("初期scope ':' から 'workspace:project-A' へ確定すると先に届いたLibraryの保存参照が使える", async () => {
    const h = await mount({ projectScopeKey: ":", activeCreationArtifact: scopedDocument([1, 0]) });
    expect(generate()).toBeDisabled();
    await userEvent.setup().click(screen.getByRole("button", { name: "Project Generate" }));
    expect(h.create).not.toHaveBeenCalled();
    h.rerender({ projectScopeKey: "workspace:project-A" });
    await waitFor(() => expect(generate()).toBeEnabled());
    expect(savedIds(h.assistantDraftRef)).toEqual([assets[1].assetId, assets[0].assetId]);
    expect(h.assistantDraftRef.current!().state.references?.map(pin => pin.checksum)).toEqual([assets[1].checksum, assets[0].checksum]);
    await userEvent.setup().click(screen.getByRole("button", { name: "Project Generate" }));
    await waitFor(() => expect(h.create).toHaveBeenCalledOnce());
    expect(h.create.mock.calls[0][0].inputAssetIds).toEqual([assets[1].assetId, assets[0].assetId]);
    expect(h.create.mock.calls[0][0].creationArtifactPin).toEqual({ artifactId: "pdr_hydration", revisionId: "prv_pdr_hydration", revisionChecksum: "b".repeat(64) });
  });

  it("初期scope ':' から 'workspace:project-A' へ確定すると遅れて届いたLibraryの保存参照が使える", async () => {
    const h = await mount({ projectScopeKey: ":", activeCreationArtifact: scopedDocument([1, 0]), assets: [] });
    expect(generate()).toBeDisabled();
    expect(savedIds(h.assistantDraftRef)).toEqual([assets[1].assetId, assets[0].assetId]);
    await userEvent.setup().click(screen.getByRole("button", { name: "Project Generate" }));
    expect(h.create).not.toHaveBeenCalled();
    h.rerender({ projectScopeKey: "workspace:project-A" });
    expect(generate()).toBeDisabled();
    expect(h.assistantDraftRef.current!().state.references?.map(pin => pin.checksum)).toEqual([assets[1].checksum, assets[0].checksum]);
    await userEvent.setup().click(screen.getByRole("button", { name: "Project Generate" }));
    expect(h.create).not.toHaveBeenCalled();
    h.rerender({ assets });
    await waitFor(() => expect(generate()).toBeEnabled());
    expect(h.assistantDraftRef.current!().state.references?.map(pin => pin.checksum)).toEqual([assets[1].checksum, assets[0].checksum]);
    await userEvent.setup().click(screen.getByRole("button", { name: "Project Generate" }));
    await waitFor(() => expect(h.create).toHaveBeenCalledOnce());
    expect(h.create.mock.calls[0][0].inputAssetIds).toEqual([assets[1].assetId, assets[0].assetId]);
  });

  it("初期scope ':' から確定した保存参照はproject-Bへ切替後も旧artifactでcreateされない", async () => {
    const h = await mount({ projectScopeKey: ":", activeCreationArtifact: scopedDocument([0]) });
    await userEvent.setup().click(screen.getByRole("button", { name: "Project Generate" }));
    expect(h.create).not.toHaveBeenCalled();
    h.rerender({ projectScopeKey: "workspace:project-A" });
    await waitFor(() => expect(generate()).toBeEnabled());
    h.rerender({ projectScopeKey: "workspace:project-B" });
    await waitFor(() => expect(generate()).toBeDisabled());
    await userEvent.setup().click(screen.getByRole("button", { name: "Project Generate" }));
    expect(h.create).not.toHaveBeenCalled();
    expect(h.assistantDraftRef.current!().state.references).toEqual([{ source_type: "asset", reference_id: assets[0].assetId, checksum: assets[0].checksum, role: "reference" }]);
  });

  it.each([
    { workspaceId: "workspace", projectId: undefined },
    { workspaceId: undefined, projectId: "project-A" },
  ])("partial artifact ownership is fail-closed: %j", async owner => {
    const h = await mount({ activeCreationArtifact: { ...documentWith([0]), ...owner } });
    expect(generate()).toBeDisabled();
    await userEvent.setup().click(screen.getByRole("button", { name: "Project Generate" }));
    expect(h.create).not.toHaveBeenCalled();
    expect(h.assistantDraftRef.current!().state.references).toEqual([{ source_type: "asset", reference_id: assets[0].assetId, checksum: assets[0].checksum, role: "reference" }]);
  });

  it("ownerなし一覧からscopeと正本ownerが順に到着してもpinを復元し、後続一覧の省略でownerを失わない", async () => {
    const h = await mount({ projectScopeKey: ":", activeCreationArtifact: documentWith([0]) });
    expect(generate()).toBeDisabled();
    await userEvent.setup().click(screen.getByRole("button", { name: "Project Generate" }));
    expect(h.create).not.toHaveBeenCalled();
    expect(savedIds(h.assistantDraftRef)).toEqual([assets[0].assetId]);
    h.rerender({ projectScopeKey: "workspace:project-A" });
    expect(generate()).toBeDisabled();
    h.rerender({ activeCreationArtifact: scopedDocument([0]) });
    await waitFor(() => expect(generate()).toBeEnabled());
    expect(h.assistantDraftRef.current!().state.references?.[0].checksum).toBe(assets[0].checksum);
    h.rerender({ activeCreationArtifact: documentWith([0]) });
    await waitFor(() => expect(generate()).toBeEnabled());
    h.rerender({ projectScopeKey: "workspace:project-B" });
    await waitFor(() => expect(generate()).toBeDisabled());
    await userEvent.setup().click(screen.getByRole("button", { name: "Project Generate" }));
    expect(h.create).not.toHaveBeenCalled();
  });

  it("正本ownerがscopeとLibraryより先でも使え、明示除去はowner再到着で戻らない", async () => {
    const h = await mount({ projectScopeKey: ":", activeCreationArtifact: documentWith([0]), assets: [] });
    h.rerender({ activeCreationArtifact: scopedDocument([0]) });
    expect(generate()).toBeDisabled();
    expect(savedIds(h.assistantDraftRef)).toEqual([assets[0].assetId]);
    h.rerender({ projectScopeKey: "workspace:project-A", assets });
    await waitFor(() => expect(generate()).toBeEnabled());
    await userEvent.setup().click(screen.getByRole("button", { name: "Remove Reference 0" }));
    expect(savedIds(h.assistantDraftRef)).toEqual([]);
    h.rerender({ activeCreationArtifact: documentWith([0]) });
    h.rerender({ activeCreationArtifact: scopedDocument([0]) });
    expect(savedIds(h.assistantDraftRef)).toEqual([]);
    expect(h.create).not.toHaveBeenCalled();
  });

  it("partial ownerの欠けたfieldだけを補い、同revisionの矛盾ownerは生成を閉じる", async () => {
    const h = await mount({ activeCreationArtifact: { ...documentWith([0]), workspaceId: "workspace" } });
    expect(generate()).toBeDisabled();
    h.rerender({ activeCreationArtifact: scopedDocument([0]) });
    await waitFor(() => expect(generate()).toBeEnabled());
    h.rerender({ activeCreationArtifact: { ...scopedDocument([0]), projectId: "project-B" } });
    await waitFor(() => expect(generate()).toBeDisabled());
    h.rerender({ activeCreationArtifact: documentWith([0]) });
    expect(generate()).toBeDisabled();
    await userEvent.setup().click(screen.getByRole("button", { name: "Project Generate" }));
    expect(h.create).not.toHaveBeenCalled();
    expect(savedIds(h.assistantDraftRef)).toEqual([assets[0].assetId]);
  });

  it("9pinを黙って捨てず上限で停止し、除去とモデル往復後も8pinの順序を保つ", async () => {
    const h = await mount({ activeCreationArtifact: documentWith([0, 1, 2, 3, 4, 5, 6, 7, 8]), assets: [] });
    expect(savedIds(h.assistantDraftRef)).toHaveLength(9);
    expect(generate()).toBeDisabled();
    h.rerender({ assets });
    await waitFor(() => expect(screen.getByRole("button", { name: "Remove Reference 8" })).toBeInTheDocument());
    expect(generate()).toBeDisabled();
    await userEvent.setup().click(screen.getByRole("button", { name: "Remove Reference 8" }));
    fireEvent.change(screen.getByRole("combobox", { name: "Image Model" }), { target: { value: "ims_hydration_other" } });
    fireEvent.change(screen.getByRole("combobox", { name: "Image Model" }), { target: { value: ph3.imageModelSelectionId } });
    await waitFor(() => expect(generate()).toBeEnabled());
    expect(savedIds(h.assistantDraftRef)).toEqual(assets.slice(0, 8).map(asset => asset.assetId));
  });
});

describe("参照cardの選択とmedia再試行", () => {
  it("失敗したthumbnailのRetryと選択を兄弟buttonに分離し、keyboardでも独立させる", async () => {
    const loader = vi.fn(() => Promise.reject(new Error("合成media失敗")));
    const h = await mount({ assets: [assets[0]], loadAssetMedia: loader });
    const select = screen.getByRole("button", { name: "Select reference Reference 0" });
    await screen.findByRole("button", { name: "Retry media Reference 0" });
    expect(document.querySelector("button button")).toBeNull();
    const user = userEvent.setup();
    select.focus();
    await user.keyboard("{Enter}");
    await waitFor(() => expect(savedIds(h.assistantDraftRef)).toEqual([assets[0].assetId]));
    const before = loader.mock.calls.length;
    await user.click(screen.getByRole("button", { name: "Retry media Reference 0" }));
    await waitFor(() => expect(loader).toHaveBeenCalledTimes(before + 1));
    expect(savedIds(h.assistantDraftRef)).toEqual([assets[0].assetId]);
    const remove = screen.getByRole("button", { name: "Remove from references Reference 0" });
    remove.focus();
    await user.keyboard(" ");
    expect(savedIds(h.assistantDraftRef)).toEqual([]);
  });

  it("pending参照には既存Library導線を出し、新しい取得や生成を勝手に始めない", async () => {
    const h = await mount({ activeCreationArtifact: documentWith([0]), assets: [] });
    const unavailable = await screen.findByRole("group", { name: "利用できない参照画像" });
    await userEvent.setup().click(within(unavailable).getByRole("button", { name: "Open Library" }));
    expect(h.openLibrary).toHaveBeenCalledOnce();
    expect(h.create).not.toHaveBeenCalled();
    act(() => h.referencePickerRef.current?.());
  });
});
