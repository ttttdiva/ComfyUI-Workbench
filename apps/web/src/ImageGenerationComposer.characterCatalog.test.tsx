import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ImageGenerationComposer } from "./ImageGenerationComposer";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import { createFakeVariationProgramApiClient } from "./api/variationProgramClient";
import type { CharacterCatalogApiClient } from "./api/characterCatalogClient";

vi.mock("./usePresentationBack", () => ({ usePresentationBack: vi.fn() }));
async function setup() {
  const variation = createFakeVariationProgramApiClient();
  const component = await variation.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "catalog/test/alice", label: "カタログのアリス", templateSource: "alice", defaultCategory: "positive" });
  const catalog: CharacterCatalogApiClient = { listWorks: vi.fn().mockResolvedValue([{ workId: "w1", name: "作品A", canonicalTag: "work_a" }]), listCharacters: vi.fn().mockResolvedValue({ total: 1, items: [{ characterId: "c1", name: "アリス", canonicalTag: "alice", jaAliases: [], favorite: false, postCount: 5, works: [{ workId: "w1", name: "作品A", canonicalTag: "work_a" }] }] }), componentize: vi.fn().mockResolvedValue(component), setFavorite: vi.fn(), previewImport: vi.fn(), commitImport: vi.fn() };
  const props = { apiClient: createFakeImageGenerationApiClient(), variationProgramApiClient: variation, characterCatalogApiClient: catalog, characterCatalogProjectId: "project-a", projectScopeKey: "workspace:project-a", assets: [], prompt: "keep text", setPrompt: vi.fn(), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), mediaFirst: true };
  return { props, catalog, component };
}
describe("Image CreateのCharacter Catalog接続", () => {
  it("通常Character slotから開き、component/revisionだけを選択してPrompt本文を維持する", async () => {
    const { props, component } = await setup();
    render(<ImageGenerationComposer {...props} />);
    fireEvent.click(screen.getByRole("tab", { name: /^(プロンプトツール|Prompt Tools)$/ }));
    const slots = screen.getByRole("region", { name: "Prompt Library roles" });
    fireEvent.click(within(slots).getAllByRole("button", { name: "Add Character" })[0]);
    fireEvent.click(await screen.findByRole("button", { name: "アリスをCharacter 1に選択" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    const selected = document.querySelector('.prompt-workbench-slot.is-selected[data-role="character"]');
    expect(selected).toHaveAttribute("data-component-id", component.componentId);
    expect(selected).toHaveAttribute("data-component-revision-id", component.latestRevisionId);
    expect(screen.getByLabelText("Positive Prompt", { selector: "textarea" })).toHaveValue("keep text");
    expect(props.setPrompt).not.toHaveBeenCalled();
  });
  it("project変更は進行中のpickerを閉じ、遅い応答を新projectへ適用しない", async () => {
    const { props, catalog, component } = await setup();
    let resolve!: (value: typeof component) => void;
    vi.mocked(catalog.componentize).mockReturnValue(new Promise(yes => { resolve = yes; }));
    const view = render(<ImageGenerationComposer {...props} />);
    fireEvent.click(screen.getByRole("tab", { name: /^(プロンプトツール|Prompt Tools)$/ }));
    fireEvent.click(screen.getByRole("button", { name: "作品から選ぶ" }));
    fireEvent.click(await screen.findByRole("button", { name: "アリスをCharacter 1に選択" }));
    view.rerender(<ImageGenerationComposer {...props} projectScopeKey="workspace:project-b" />);
    await act(async () => resolve(component));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(document.querySelector('.prompt-workbench-slot.is-selected[data-role="character"]')).toBeNull();
  });
  it("Advanced Charactersの内容を残し、catalogとの二重指定を選択前に止める", async () => {
    const { props, catalog } = await setup(); const user = userEvent.setup();
    render(<ImageGenerationComposer {...props} />);
    await user.click(await screen.findByRole("combobox", { name: /^(画像モデル|Image Model)$/ }));
    await user.click(await screen.findByRole("option", { name: "NovelAI V4.5 Full" }));
    const add = await screen.findByRole("button", { name: "Add character" });
    fireEvent.click(add);
    const prompt = screen.getByRole("textbox", { name: "Character 1 positive prompt" });
    fireEvent.change(prompt, { target: { value: "existing advanced character" } });
    fireEvent.click(screen.getByRole("tab", { name: /^(プロンプトツール|Prompt Tools)$/ }));
    fireEvent.click(screen.getByRole("button", { name: "作品から選ぶ" }));
    expect(await screen.findByRole("button", { name: "アリスをCharacter 1に選択" })).toBeDisabled();
    expect(screen.getByText(/Advancedのキャラクタープロンプトと同時には使えません/)).toBeInTheDocument();
    expect(catalog.componentize).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(prompt).toHaveValue("existing advanced character");
  });
});


it("loads the exact older character revision for its registered reference", async () => {
  const { props, component } = await setup();
  const oldRevision = { ...component.latestRevision!, referenceAssets: [{ assetId: "ast_old", checksum: "a".repeat(64), role: "primary" as const }] };
  const newer = { ...oldRevision, componentRevisionId: "prv_newer", referenceAssets: [{ assetId: "ast_new", checksum: "b".repeat(64), role: "primary" as const }] };
  vi.spyOn(props.variationProgramApiClient, "getComponent").mockResolvedValue({ ...component, latestRevisionId: newer.componentRevisionId, latestRevision: newer, revisions: [oldRevision, newer] });
  const api = props.apiClient;
  const catalog = await api.getImageGenerationCatalog!();
  const anima = catalog.selections.find((item) => item.imageModelSelectionId === "ims_fake_anima")!;
  const controls = [{ id: "reference_mode", label: "Reference mode", type: "select" as const, defaultValue: "anima_role_ref_kv_v3", options: [{ value: "anima_role_ref_kv_v3", label: "Role v3" }] }];
  api.getImageGenerationCatalog = vi.fn(async () => ({ ...catalog, controls, selections: [{ ...anima, controls, defaults: { reference_mode: "anima_role_ref_kv_v3" }, maxInputAssets: 2, maxReferenceAssets: 2, supportedAttachmentRoles: ["reference", "pose_structure"] }] }));
  const assets = [{ assetId: "ast_old", label: "Old image", mediaType: "picture" as const, mimeType: "image/png", state: "ready" as const, checksum: "a".repeat(64), contentUrl: "/api/v1/assets/ast_old/content" }, { assetId: "ast_new", label: "New image", mediaType: "picture" as const, mimeType: "image/png", state: "ready" as const, checksum: "b".repeat(64), contentUrl: "/api/v1/assets/ast_new/content" }];
  render(<ImageGenerationComposer {...props} assets={assets} />);
  fireEvent.click(screen.getByRole("tab", { name: /^(プロンプトツール|Prompt Tools)$/ }));
  fireEvent.click(screen.getByRole("button", { name: "作品から選ぶ" }));
  fireEvent.click(await screen.findByRole("button", { name: "アリスをCharacter 1に選択" }));
  fireEvent.click(await screen.findByRole("button", { name: "Use registered reference" }));
  expect(await screen.findByRole("button", { name: "Clear selected reference Old image", hidden: true })).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Clear selected reference New image", hidden: true })).not.toBeInTheDocument();
});
