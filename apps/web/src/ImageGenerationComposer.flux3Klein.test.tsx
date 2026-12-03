import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ImageGenerationComposer, imageAspectRatioForDimensions } from "./ImageGenerationComposer";
import { createFakeImageGenerationApiClient, createHttpImageGenerationApiClient } from "./api/imageGenerationClient";
import type { LibraryAsset } from "./api/coreTypes";
import type { ImageGenerationCatalog, ImageModelSelection, ImageStructuredCapabilities } from "./api/imageGenerationTypes";

const familyId = "family_flux3_image_klein";
const distillId = "ims_flux3_klein_distill_fixture";
const baseId = "ims_flux3_klein_base_fixture";
const klein2kPresets = [
  { id: "2k_square", label: "2K · 2048 × 2048 · 1:1", width: 2048, height: 2048 },
  { id: "2k_landscape_4_3", label: "2K · 2048 × 1536 · 4:3", width: 2048, height: 1536 },
  { id: "2k_portrait_3_4", label: "2K · 1536 × 2048 · 3:4", width: 1536, height: 2048 },
  { id: "2k_landscape_16_9", label: "2K · 2048 × 1152 · 16:9", width: 2048, height: 1152 },
  { id: "2k_portrait_9_16", label: "2K · 1152 × 2048 · 9:16", width: 1152, height: 2048 },
] as const;

const structuredCapabilities: ImageStructuredCapabilities = {
  regionLayout: true,
  regionEdit: true,
  regionOperations: ["create", "keep", "move", "replace", "remove"],
  multiCharacter: false,
  maxCharacterPrompts: 0,
  characterPositioning: false,
  perCharacterNegativePrompt: false,
  imageToImage: false,
  inpaintMode: "unsupported" as const,
  vibeTransfer: false,
  maxVibes: 0,
  alphaOutput: false,
};

function selection(id: string, label: string, defaults: Record<string, string | number | boolean>): ImageModelSelection {
  return {
    imageModelSelectionId: id,
    label,
    group: "ComfyUI Local / FLUX3 Image Klein",
    familyId,
    familyLabel: "FLUX3 Image Klein",
    modelLabel: label,
    engineLabel: "ComfyUI Local",
    workflowKey: "builtin_flux3_klein",
    workflowVersionId: "wfv_flux3_klein_fixture_12345678",
    executorKind: "comfy",
    transport: "local",
    available: true,
    issues: [],
    maxInputAssets: 10,
    maxReferenceAssets: 10,
    genericReferenceRequiresMeteredConfirmation: false,
    requiresMeteredConfirmation: false,
    controls: [
      { id: "width", label: "Width", type: "number", min: 64, max: 4096, step: 16, defaultValue: defaults.width },
      { id: "height", label: "Height", type: "number", min: 64, max: 4096, step: 16, defaultValue: defaults.height },
      { id: "steps", label: "Steps", type: "number", min: 4, max: 50, step: 1, defaultValue: defaults.steps },
      { id: "cfg", label: "CFG", type: "number", min: 0, max: 20, step: 0.1, defaultValue: defaults.cfg },
      { id: "seed", label: "Seed", type: "number", min: 0, max: 9_999_999, step: 1, defaultValue: defaults.seed },
      { id: "prompt_upsampling_enabled", label: "Prompt upsampling", type: "boolean", defaultValue: defaults.prompt_upsampling_enabled },
      { id: "face_refine_enabled", label: "Face refine", type: "boolean", defaultValue: defaults.face_refine_enabled },
      { id: "hand_refine_enabled", label: "Hand refine", type: "boolean", defaultValue: defaults.hand_refine_enabled },
    ],
    defaults,
    sizePresets: [...klein2kPresets],
    structuredCapabilities,
  };
}

function catalog(): ImageGenerationCatalog {
  const distill = selection(distillId, "FLUX3 Image Klein · Distilled", { width: 1024, height: 1024, steps: 8, cfg: 1.5, seed: 7, prompt_upsampling_enabled: true, face_refine_enabled: false, hand_refine_enabled: false });
  const base = selection(baseId, "FLUX3 Image Klein · Base", { width: 1024, height: 1024, steps: 28, cfg: 4, seed: 11, prompt_upsampling_enabled: true, face_refine_enabled: false, hand_refine_enabled: false });
  return { selections: [distill, base], engines: [], families: [], models: [], controls: [], defaults: { image_model_selection_id: distillId }, available: true, issues: [], serverTime: "fixture" };
}

function assets(): LibraryAsset[] {
  return Array.from({ length: 11 }, (_, index) => ({
    assetId: `ast_flux3_reference_${index + 1}`,
    label: `Klein reference ${index + 1}`,
    mediaType: "picture" as const,
    mimeType: "image/png",
    state: "ready" as const,
    checksum: `${index + 1}`.repeat(64),
    contentUrl: `/api/v1/assets/ast_flux3_reference_${index + 1}/content`,
  }));
}

async function setup() {
  const api = createFakeImageGenerationApiClient();
  const models = catalog();
  api.getImageGenerationCatalog = vi.fn(async () => models);
  const create = vi.spyOn(api, "createGeneration");
  const referencePickerRef: { current?: (assetId?: string, role?: string) => void } = {};
  const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
  render(<ImageGenerationComposer apiClient={api} assets={assets()} prompt="A quiet Klein scene" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} referencePickerRef={referencePickerRef} primaryGenerateRef={primaryGenerateRef} mediaFirst />);
  await screen.findByRole("combobox", { name: /^(画像モデル|Image Model)$/ });
  await userEvent.setup().click(screen.getByRole("tab", { name: /^(設定|Settings)$/ }));
  await screen.findByRole("spinbutton", { name: "Width" });
  return { api, create, referencePickerRef, primaryGenerateRef, models, references: assets() };
}

describe("FLUX3 Image Klein catalog integration", () => {
  it("derives a reduced region frame ratio from local dimensions", () => {
    expect(imageAspectRatioForDimensions(512, 768)).toBe("2:3");
    expect(imageAspectRatioForDimensions(1024, 1024)).toBe("1:1");
    expect(imageAspectRatioForDimensions(512.5, 768)).toBeUndefined();
  });

  it("keeps Distilled and Base as separate catalog selections and uses declared controls", async () => {
    const user = userEvent.setup();
    const { models } = await setup();
    const picker = screen.getByRole("combobox", { name: /^(画像モデル|Image Model)$/ });
    await user.click(picker);
    expect(screen.getByRole("option", { name: models.selections[0].label })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: models.selections[1].label })).toBeInTheDocument();
    await user.click(screen.getByRole("option", { name: models.selections[1].label }));
    expect(screen.getByRole("spinbutton", { name: "Steps" })).toHaveValue(28);
    expect(screen.getByRole("spinbutton", { name: "CFG" })).toHaveValue(4);
    expect(screen.getAllByRole("spinbutton", { name: "Seed" })).toHaveLength(1);
    expect(screen.queryByText(/Mask \/ Inpaint/i)).not.toBeInTheDocument();
  });

  it("accepts ten ordered references and rejects the eleventh through the picker", async () => {
    const { referencePickerRef, references } = await setup();
    await userEvent.setup().click(screen.getByRole("tab", { name: /^(プロンプトツール|Prompt Tools)$/ }));
    for (const asset of references.slice(0, 10)) act(() => referencePickerRef.current?.(asset.assetId, "reference"));
    await waitFor(() => expect(screen.getByText(/10\/10 (?:参照枠|reference slots)/)).toBeInTheDocument());
    act(() => referencePickerRef.current?.(references[10].assetId, "reference"));
    expect(await screen.findByText("Choose up to 10 reference images.")).toBeInTheDocument();
    expect(screen.getByText(/10\/10 (?:参照枠|reference slots)/)).toBeInTheDocument();
  });

  it("wires steps, CFG, seed, and size while preserving the local selection contract", async () => {
    const { create, primaryGenerateRef } = await setup();
    fireEvent.change(screen.getByRole("spinbutton", { name: "Width" }), { target: { value: "1280" } });
    fireEvent.change(screen.getByRole("spinbutton", { name: "Height" }), { target: { value: "768" } });
    fireEvent.change(screen.getByRole("spinbutton", { name: "Steps" }), { target: { value: "20" } });
    fireEvent.change(screen.getByRole("spinbutton", { name: "CFG" }), { target: { value: "3.5" } });
    fireEvent.change(document.getElementById("image-seed")!, { target: { value: "7302" } });
    await act(async () => { await primaryGenerateRef.current?.(); });
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    const request = create.mock.calls[0][0];
    expect(request.generationSettings).toMatchObject({ width: 1280, height: 768, steps: 20, cfg: 3.5, seed: 7302 });
    expect(request).not.toHaveProperty("acceptMeteredGeneration", true);
  });

  it("uses all five explicit 2K frames for normal and reference-edit requests, with FLUX3 switches", async () => {
    const user = userEvent.setup();
    const { create, primaryGenerateRef, referencePickerRef, references } = await setup();
    const sizeMenu = screen.getByRole("combobox", { name: "FLUX3 2K output frame" });
    const expected = [
      [2048, 2048, "1:1"],
      [2048, 1536, "4:3"],
      [1536, 2048, "3:4"],
      [2048, 1152, "16:9"],
      [1152, 2048, "9:16"],
    ] as const;
    for (const [index, [width, height, ratio]] of expected.entries()) {
      await user.click(sizeMenu);
      await user.click(await screen.findByRole("option", { name: klein2kPresets[index].label }));
      expect(screen.getByRole("spinbutton", { name: "Width" })).toHaveValue(width);
      expect(screen.getByRole("spinbutton", { name: "Height" })).toHaveValue(height);
      expect(imageAspectRatioForDimensions(width, height)).toBe(ratio);
      await act(async () => { await primaryGenerateRef.current?.(); });
      await waitFor(() => expect(create).toHaveBeenCalledTimes(index + 1));
      const request = create.mock.calls.at(-1)?.[0];
      expect(request?.generationSettings).toMatchObject({ width, height });
      expect(request?.generationSettings).not.toHaveProperty("size_preset_id");
    }

    act(() => referencePickerRef.current?.(references[0].assetId, "reference"));
    await waitFor(() => expect(screen.getByText(/1\/10 (?:参照枠|reference slots)/)).toBeInTheDocument());
    await act(async () => { await primaryGenerateRef.current?.(); });
    await waitFor(() => expect(create).toHaveBeenCalledTimes(6));
    expect(create.mock.calls.at(-1)?.[0].inputAssetIds).toContain(references[0].assetId);
    expect(create.mock.calls.at(-1)?.[0].generationSettings).toMatchObject({ width: 1152, height: 2048 });

    await user.click(screen.getByRole("tab", { name: /^(設定|Settings)$/ }));
    const upsampling = screen.getByRole("checkbox", { name: "Prompt upsampling" });
    const face = screen.getByRole("checkbox", { name: "Face refine" });
    const hand = screen.getByRole("checkbox", { name: "Hand refine" });
    expect(upsampling).toBeChecked();
    expect(face).not.toBeChecked();
    expect(hand).not.toBeChecked();
    await user.click(upsampling);
    await user.click(face);
    expect(upsampling).not.toBeChecked();
    expect(face).toBeChecked();
    expect(hand).not.toBeChecked();
    await act(async () => { await primaryGenerateRef.current?.(); });
    await waitFor(() => expect(create).toHaveBeenCalledTimes(7));
    expect(create.mock.calls.at(-1)?.[0].generationSettings).toMatchObject({
      prompt_upsampling_enabled: false,
      face_refine_enabled: true,
      hand_refine_enabled: false,
      width: 1152,
      height: 2048,
    });
  });

  it("restores Base selection and declared sampling/size controls from safe metadata", async () => {
    const api = createFakeImageGenerationApiClient();
    const models = catalog();
    api.getImageGenerationCatalog = vi.fn(async () => models);
    render(<ImageGenerationComposer apiClient={api} assets={[]} prompt="draft" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst pendingMetadataRestore={{ model_selection_id: baseId, prompt: "restored", width: 1536, height: 1024, steps: 24, cfg: 4.5, seed: 42 }} />);
    await userEvent.setup().click(await screen.findByRole("tab", { name: /^(設定|Settings)$/ }));
    await waitFor(() => expect(screen.getByRole("combobox", { name: /^(画像モデル|Image Model)$/ })).toHaveTextContent("FLUX3 Image Klein · Base"));
    expect(screen.getByRole("spinbutton", { name: "Width" })).toHaveValue(1536);
    expect(screen.getByRole("spinbutton", { name: "Height" })).toHaveValue(1024);
    expect(screen.getByRole("spinbutton", { name: "Steps" })).toHaveValue(24);
    expect(screen.getByRole("spinbutton", { name: "CFG" })).toHaveValue(4.5);
    expect(document.getElementById("image-seed")).toHaveValue(42);
  });

  it("uses the catalog-declared ten-reference capacity at the HTTP boundary", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (url, _init) => {
      if (String(url).endsWith("/catalog")) {
        return new Response(JSON.stringify({ selections: [{ image_model_selection_id: distillId, label: "FLUX3 Image Klein · Distilled", executor_kind: "comfy", transport: "local", max_reference_assets: 10, max_input_assets: 10, available: true, issues: [], controls: [] }] }), { status: 200 });
      }
      return new Response(JSON.stringify({ run_id: "run_flux3_klein_fixture", status: "queued" }), { status: 202 });
    });
    const client = createHttpImageGenerationApiClient({ fetchImpl });
    await client.getImageGenerationCatalog!();
    await client.createGeneration({ prompt: "Klein", imageModelSelectionId: distillId, inputAssetIds: Array.from({ length: 10 }, (_, index) => `ast_reference_${index}`), idempotencyKey: "flux3-klein-ten" });
    await expect(client.createGeneration({ prompt: "Klein", imageModelSelectionId: distillId, inputAssetIds: Array.from({ length: 11 }, (_, index) => `ast_reference_${index}`), idempotencyKey: "flux3-klein-eleven" })).rejects.toThrow(/up to 10 reference images/i);
    expect(fetchImpl).toHaveBeenCalledTimes(2);
    expect(JSON.parse(String(fetchImpl.mock.calls[1][1]?.body)).input_asset_ids).toHaveLength(10);
  });
});
