import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ImageGenerationComposer } from "./ImageGenerationComposer";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import type { LibraryAsset } from "./api/coreTypes";
import type { ImageModelSelection } from "./api/imageGenerationTypes";

const qwen: ImageModelSelection = {
  imageModelSelectionId: "ims_qwen_image21_test",
  label: "Qwen-Image-2.1",
  executorKind: "remote_image",
  transport: "local",
  providerFamily: "qwen",
  available: true,
  issues: [],
  maxReferenceAssets: 10,
  maxInputAssets: 10,
  requiresMeteredConfirmation: false,
  genericReferenceRequiresMeteredConfirmation: false,
  supportedAttachmentRoles: ["reference"],
  controls: [
    { id: "width", label: "幅", type: "number", defaultValue: 1024, min: 256, max: 2048, step: 32 },
    { id: "height", label: "高さ", type: "number", defaultValue: 1024, min: 256, max: 2048, step: 32 },
    { id: "steps", label: "Steps", type: "number", defaultValue: 40 },
    { id: "alpha_output", label: "背景を透過（RGBA PNG）", type: "boolean", defaultValue: false },
  ],
  defaults: { width: 1024, height: 1024, steps: 40, alpha_output: false },
  structuredCapabilities: { multiCharacter: false, maxCharacterPrompts: 0, characterPositioning: false, perCharacterNegativePrompt: false, imageToImage: false, inpaintMode: "unsupported", vibeTransfer: false, maxVibes: 0, alphaOutput: true },
};

async function setup() {
  const api = createFakeImageGenerationApiClient();
  const catalog = await api.getImageGenerationCatalog!();
  api.getImageGenerationCatalog = vi.fn().mockResolvedValue({ ...catalog, selections: [qwen], defaults: { image_model_selection_id: qwen.imageModelSelectionId }, providerDefaults: { qwen: qwen.imageModelSelectionId } });
  const capabilities = await api.getCapabilities();
  vi.spyOn(api, "getCapabilities").mockResolvedValue({ ...capabilities, configured: false, available: false });
  const create = vi.spyOn(api, "createGeneration");
  const onJobCreated = vi.fn();
  const referencePickerRef: { current?: (assetId?: string, role?: string) => void } = {};
  const assets: LibraryAsset[] = Array.from({ length: 11 }, (_, i) => ({ assetId: `ast_qwen_reference_${i}`, label: `Qwen reference ${i}`, mediaType: "picture", mimeType: "image/png", state: "ready", checksum: "a".repeat(64), contentUrl: `/api/v1/assets/ast_qwen_reference_${i}/content` }));
  render(<ImageGenerationComposer apiClient={api} assets={assets} prompt="透明背景の素材" setPrompt={vi.fn()} onJobCreated={onJobCreated} onOpenLibrary={vi.fn()} referencePickerRef={referencePickerRef} />);
  await screen.findByRole("checkbox", { name: "背景を透過（RGBA PNG）" });
  return { api, create, assets, onJobCreated, referencePickerRef };
}

describe("Qwen-Image-2.1", () => {
  it("sends ten references and real RGBA/dimension controls without cloud billing or presets", async () => {
    const user = userEvent.setup();
    const { create, assets, referencePickerRef } = await setup();
    expect(screen.getByRole("note")).toHaveTextContent("商用利用には別途ライセンス");
    expect(screen.queryByRole("combobox", { name: "Image size" })).not.toBeInTheDocument();
    expect(screen.queryByRole("combobox", { name: "Aspect ratio" })).not.toBeInTheDocument();
    await user.clear(screen.getByRole("spinbutton", { name: "幅" }));
    await user.type(screen.getByRole("spinbutton", { name: "幅" }), "512");
    await user.clear(screen.getByRole("spinbutton", { name: "高さ" }));
    await user.type(screen.getByRole("spinbutton", { name: "高さ" }), "512");
    await user.click(screen.getByRole("checkbox", { name: "背景を透過（RGBA PNG）" }));
    for (const asset of assets.slice(0, 10)) act(() => referencePickerRef.current?.(asset.assetId, "reference"));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate preview" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    expect(create.mock.calls[0][0]).toMatchObject({ inputAssetIds: assets.slice(0, 10).map(asset => asset.assetId), generationSettings: { width: 512, height: 512, steps: 40, alpha_output: true } });
    expect(create.mock.calls[0][0]).not.toHaveProperty("width");
    expect(create.mock.calls[0][0]).not.toHaveProperty("height");
    expect(create.mock.calls[0][0]).not.toHaveProperty("sizePresetId");
    expect(create.mock.calls[0][0].generationSettings).not.toHaveProperty("accept_metered_generation");
  });

  it("numbers dropped references, lets the user reorder them, and submits exactly that Image 1/Image 2 order", async () => {
    const user = userEvent.setup();
    const { create } = await setup();
    const dropInput = document.querySelector<HTMLInputElement>('input[type="file"][multiple]');
    expect(dropInput).not.toBeNull();
    const first = new File(["first"], "first.png", { type: "image/png" });
    const second = new File(["second"], "second.jpg", { type: "image/jpeg" });
    fireEvent.change(dropInput!, { target: { files: [first, second] } });
    const dialog = await screen.findByRole("dialog", { name: /投入画像の用途を選択/ });
    await user.click(within(dialog).getByRole("radio", { name: /参照画像/ }));
    await user.click(within(dialog).getByRole("radio", { name: "通常参照" }));
    await user.click(within(dialog).getByRole("button", { name: "この用途で使用する" }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: /投入画像の用途を選択/ })).not.toBeInTheDocument());
    const list = await screen.findByLabelText("Inline image attachments");
    await waitFor(() => expect(within(list).getByText("Image 1")).toBeInTheDocument());
    expect(within(list).getByText("Image 2")).toBeInTheDocument();
    expect(within(list).getByText("first.png")).toBeInTheDocument();
    expect(within(list).getByText("second.jpg")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Move second.jpg earlier" }));
    await waitFor(() => {
      const cards = list.querySelectorAll(".selected-reference");
      expect(cards[0]).toHaveTextContent("Image 1");
      expect(cards[0]).toHaveTextContent("second.jpg");
      expect(cards[1]).toHaveTextContent("Image 2");
      expect(cards[1]).toHaveTextContent("first.png");
    });

    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    expect(create.mock.calls[0][0].inputAssetIds).toEqual([
      "ast_fake_upload_0002",
      "ast_fake_upload_0001",
    ]);
  });

  it("shows the active run in the center and updates real job progress instead of a fixed 50 percent", async () => {
    const user = userEvent.setup();
    const { onJobCreated } = await setup();
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    const live = await screen.findByLabelText("Current image generation progress");
    await waitFor(() => expect(within(live).getByText("20%")).toBeInTheDocument(), { timeout: 2500 });
    await waitFor(() => expect(within(live).getByText("60%")).toBeInTheDocument(), { timeout: 2500 });
    await waitFor(() => expect(within(live).getByText("100%")).toBeInTheDocument(), { timeout: 3000 });
    const progresses = onJobCreated.mock.calls.map(([job]) => job.progress);
    expect(progresses).toContain(20);
    expect(progresses).toContain(60);
    expect(progresses).toContain(100);
  });

  it("does not submit invalid local dimensions", async () => {
    const { create } = await setup();
    fireEvent.change(screen.getByRole("spinbutton", { name: "幅" }), { target: { value: "513" } });
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate preview" })).toBeDisabled());
    expect(create).not.toHaveBeenCalled();
  });
});
