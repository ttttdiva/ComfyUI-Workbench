import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ImageGenerationComposer } from "./ImageGenerationComposer";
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
const assets: LibraryAsset[] = Array.from({ length: 9 }, (_, index) => ({ assetId: `ast_ph3_reference_${index}`, label: `Library ${index}`, mediaType: "picture", mimeType: "image/png", state: "ready", checksum: "a".repeat(64), contentUrl: `/api/v1/assets/ast_ph3_reference_${index}/content` }));

async function setup(artifact?: CreationArtifact, options?: { other?: boolean; qwenOther?: boolean; unavailable?: boolean; mediaFirst?: boolean; uploadedInLibrary?: boolean }) {
  const api = createFakeImageGenerationApiClient();
  const catalog = await api.getImageGenerationCatalog!();
  const selection = options?.unavailable ? { ...ph3, available: false, issues: [{ code: "missing_dependency", message: "P-H3 registry dependency missing" }] } : ph3;
  const other = catalog.selections.find((item) => item.imageModelSelectionId === "ims_fake_anima")!;
  const qwen = { ...ph3, imageModelSelectionId: "ims_qwen_switch", modelId: "qwen_switch", familyId: "qwen", workflowKey: "qwen_switch", providerFamily: "qwen", label: "Qwen switch", executorKind: "remote_image" as const, maxReferenceAssets: 10, maxInputAssets: 10 };
  api.getImageGenerationCatalog = vi.fn().mockResolvedValue({ ...catalog, selections: [selection, ...(options?.other ? [other] : []), ...(options?.qwenOther ? [qwen] : [])], defaults: { image_model_selection_id: ph3.imageModelSelectionId }, providerDefaults: {} });
  const create = vi.spyOn(api, "createGeneration");
  const referencePickerRef: { current?: (assetId?: string, role?: string) => void } = {};
  const onCurrentCreationStateChange = vi.fn();
  const library = options?.uploadedInLibrary ? [...assets, { ...assets[0], assetId: "ast_fake_upload_0001", label: "Uploaded library image" }] : assets;
  render(<ImageGenerationComposer apiClient={api} assets={library} prompt="A landscape" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} referencePickerRef={referencePickerRef} onCurrentCreationStateChange={onCurrentCreationStateChange} activeCreationArtifact={artifact} mediaFirst={options?.mediaFirst} />);
  if (options?.mediaFirst) await userEvent.setup().click(await screen.findByRole("tab", { name: "設定" }));
  await screen.findByRole("checkbox", { name: "プロンプト拡張" });
  return { create, referencePickerRef, onCurrentCreationStateChange };
}

describe("P-H3-Image", () => {
  it("exposes only the supported settings and validates dimensions and area", async () => {
    const user = userEvent.setup();
    const { create } = await setup();
    expect(screen.getByRole("note")).toHaveTextContent("MiniMax-H3");
    expect(screen.queryByRole("textbox", { name: "Negative prompt" })).not.toBeInTheDocument();
    expect(screen.queryByRole("spinbutton", { name: /steps|cfg/i })).not.toBeInTheDocument();
    expect(screen.getByRole("spinbutton", { name: "幅" })).toHaveValue(2048);
    expect(screen.getByRole("checkbox", { name: "プロンプト拡張" })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: "自動モザイク" })).not.toBeChecked();
    const width = screen.getByRole("spinbutton", { name: "幅" });
    fireEvent.change(width, { target: { value: "2081" } });
    expect(width).toHaveValue(2081);
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate preview" })).toBeDisabled());
    fireEvent.change(screen.getByRole("spinbutton", { name: "幅" }), { target: { value: "8192" } });
    expect(screen.getByRole("button", { name: "Generate preview" })).toBeDisabled();
    fireEvent.change(screen.getByRole("spinbutton", { name: "幅" }), { target: { value: "2048" } });
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    expect(create.mock.calls[0][0]).toMatchObject({ imageModelSelectionId: ph3.imageModelSelectionId, inputAssetIds: [], generationSettings: { width: 2048, height: 2048, prompt_upsampling_enabled: true, auto_mosaic_enabled: false } });
    expect(create.mock.calls[0][0]).not.toHaveProperty("negativePrompt");
    expect(create.mock.calls[0][0]).not.toHaveProperty("imageSemantics");
  });

  it("keeps mixed reference order through reorder and removal in both the request and draft", async () => {
    const user = userEvent.setup();
    const { create, referencePickerRef, onCurrentCreationStateChange } = await setup();
    act(() => referencePickerRef.current?.(assets[0].assetId, "reference"));
    const input = document.querySelector<HTMLInputElement>('input[type="file"][multiple]')!;
    fireEvent.change(input, { target: { files: [new File(["x"], "upload.png", { type: "image/png" })] } });
    await screen.findByText("upload.png");
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate preview" })).toBeEnabled());
    act(() => referencePickerRef.current?.(assets[1].assetId, "reference"));
    await user.click(screen.getByRole("button", { name: "Move upload.png earlier" }));
    await user.click(screen.getByRole("button", { name: "Remove Library 0" }));
    const list = screen.getByLabelText("順序付き参照画像");
    expect(within(list).getAllByText(/Image [12]/).map((node) => node.parentElement?.textContent)).toEqual([expect.stringContaining("upload.png"), expect.stringContaining("Library 1")]);
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    expect(create.mock.calls[0][0].inputAssetIds).toEqual(["ast_fake_upload_0001", assets[1].assetId]);
    const last = onCurrentCreationStateChange.mock.calls.at(-1)?.[0];
    expect(last.references.map((item: { reference_id: string }) => item.reference_id)).toEqual(["ast_fake_upload_0001", assets[1].assetId]);
  });

  it("restores the stored ordered references and removes them without stale inputs", async () => {
    const user = userEvent.setup();
    const artifact: CreationArtifact = { id: "pdr_ph3", media: "image", label: "P-H3", prompt: "A landscape", status: "edited", revisionId: "prv_ph3", revisionChecksum: "b".repeat(64), revision: 1, references: [assets[1], assets[0]].map((asset) => ({ source_type: "asset", reference_id: asset.assetId, checksum: asset.checksum, role: "reference" })), settings: { image_model_selection_id: ph3.imageModelSelectionId }, outputIds: [], outputCount: 0, createdAt: "2026-11-04T00:00:00Z", updatedAt: "2026-11-04T00:00:00Z" };
    const { create } = await setup(artifact);
    const list = await screen.findByLabelText("順序付き参照画像");
    expect(within(list).getAllByText(/Image [12]/).map((node) => node.parentElement?.textContent)).toEqual([expect.stringContaining("Library 1"), expect.stringContaining("Library 0")]);
    await user.click(screen.getByRole("button", { name: "Remove Library 1" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate preview" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    expect(create.mock.calls[0][0].inputAssetIds).toEqual([assets[0].assetId]);
  });

  it("preserves the mixed order and edited settings across model switches", async () => {
    const user = userEvent.setup();
    const { create, referencePickerRef } = await setup(undefined, { other: true });
    fireEvent.change(screen.getByRole("spinbutton", { name: "幅" }), { target: { value: "1024" } });
    act(() => referencePickerRef.current?.(assets[0].assetId, "reference"));
    fireEvent.change(document.querySelector<HTMLInputElement>('input[type="file"][multiple]')!, { target: { files: [new File(["x"], "switch.png", { type: "image/png" })] } });
    await screen.findByRole("button", { name: "Move switch.png earlier" });
    await user.click(screen.getByRole("button", { name: "Move switch.png earlier" }));
    fireEvent.change(screen.getByRole("combobox", { name: "Image Model" }), { target: { value: "ims_fake_anima" } });
    fireEvent.change(screen.getByRole("combobox", { name: "Image Model" }), { target: { value: ph3.imageModelSelectionId } });
    expect(screen.getByRole("spinbutton", { name: "幅" })).toHaveValue(1024);
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate preview" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    expect(create.mock.calls[0][0].inputAssetIds).toEqual(["ast_fake_upload_0001", assets[0].assetId]);
  });

  it("enforces eight reference slots", async () => {
    const { referencePickerRef } = await setup();
    for (const asset of assets.slice(0, 8)) act(() => referencePickerRef.current?.(asset.assetId, "reference"));
    expect(screen.getByRole("button", { name: "Select reference Library 8" })).toBeDisabled();
  });

  it("keeps an inline reorder made in Qwen after switching back", async () => {
    const user = userEvent.setup();
    const { create } = await setup(undefined, { qwenOther: true });
    fireEvent.change(document.querySelector<HTMLInputElement>('input[type="file"][multiple]')!, { target: { files: [new File(["1"], "first.png", { type: "image/png" }), new File(["2"], "second.png", { type: "image/png" })] } });
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate preview" })).toBeEnabled());
    fireEvent.change(screen.getByRole("combobox", { name: "Image Model" }), { target: { value: "ims_qwen_switch" } });
    await user.click(screen.getByRole("button", { name: "Move second.png earlier" }));
    fireEvent.change(screen.getByRole("combobox", { name: "Image Model" }), { target: { value: ph3.imageModelSelectionId } });
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate preview" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    expect(create.mock.calls[0][0].inputAssetIds).toEqual(["ast_fake_upload_0002", "ast_fake_upload_0001"]);
  });

  it("does not add the same uploaded asset twice through the Library picker", async () => {
    const { referencePickerRef } = await setup(undefined, { uploadedInLibrary: true });
    fireEvent.change(document.querySelector<HTMLInputElement>('input[type="file"][multiple]')!, { target: { files: [new File(["x"], "duplicate.png", { type: "image/png" })] } });
    await screen.findByRole("button", { name: "Move duplicate.png earlier" });
    await waitFor(() => expect(screen.getByRole("button", { name: "Remove from references Uploaded library image" })).toHaveAttribute("aria-pressed", "true"));
    act(() => referencePickerRef.current?.("ast_fake_upload_0001", "reference"));
    expect(within(screen.getByLabelText("順序付き参照画像")).getAllByText(/Image [0-9]/)).toHaveLength(1);
  });

  it("does not submit an inpaint mask restored from another model", async () => {
    const user = userEvent.setup();
    const artifact: CreationArtifact = { id: "pdr_ph3_mask", media: "image", label: "P-H3", prompt: "A landscape", status: "edited", revisionId: "prv_ph3_mask", revisionChecksum: "b".repeat(64), revision: 1, references: [assets[0], assets[1]].map((asset) => ({ source_type: "asset", reference_id: asset.assetId, checksum: asset.checksum, role: "inpaint" })), settings: { image_model_selection_id: ph3.imageModelSelectionId, image_semantics: { characters: [], vibes: [], inpaint: { assetId: assets[0].assetId, maskAssetId: assets[1].assetId, addOriginalImage: true } } }, outputIds: [], outputCount: 0, createdAt: "2026-11-04T00:00:00Z", updatedAt: "2026-11-04T00:00:00Z" };
    const { create } = await setup(artifact);
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate preview" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    expect(create.mock.calls[0][0].inputAssetIds).toEqual([assets[0].assetId]);
  });

  it("keeps P-H3 settings operable in the 390px media-first DOM", async () => {
    const originalWidth = window.innerWidth;
    Object.defineProperty(window, "innerWidth", { configurable: true, value: 390 });
    try {
      const user = userEvent.setup();
      await setup(undefined, { mediaFirst: true });
      await user.click(screen.getByRole("checkbox", { name: "プロンプト拡張" }));
      expect(screen.getByRole("checkbox", { name: "プロンプト拡張" })).not.toBeChecked();
      expect(screen.getByRole("spinbutton", { name: "幅" })).toHaveValue(2048);
    } finally {
      Object.defineProperty(window, "innerWidth", { configurable: true, value: originalWidth });
    }
  });

  it("keeps an unavailable saved selection and shows its dependency reason", async () => {
    const artifact: CreationArtifact = { id: "pdr_ph3_missing", media: "image", label: "P-H3", prompt: "A landscape", status: "edited", revisionId: "prv_ph3_missing", revisionChecksum: "b".repeat(64), revision: 1, references: [], settings: { image_model_selection_id: ph3.imageModelSelectionId }, outputIds: [], outputCount: 0, createdAt: "2026-11-04T00:00:00Z", updatedAt: "2026-11-04T00:00:00Z" };
    const { create } = await setup(artifact, { unavailable: true });
    expect(screen.getAllByText("P-H3 registry dependency missing").length).toBeGreaterThan(0);
    expect(screen.getByRole("button", { name: "Generate preview" })).toBeDisabled();
    expect(create).not.toHaveBeenCalled();
  });
});
