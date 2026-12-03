import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ImageGenerationComposer, clampImageSemantics } from "./ImageGenerationComposer";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import type { ImageGenerationCatalog, ImageRegionPlan } from "./api/imageGenerationTypes";

const catalog: ImageGenerationCatalog = {
  selections: [{ imageModelSelectionId: "ims_regions", label: "Region model", available: true, issues: [], executorKind: "remote_image", transport: "api", requiresMeteredConfirmation: true, maxInputAssets: 10, maxReferenceAssets: 10,
    controls: [{ id: "aspect_ratio", label: "Aspect ratio", type: "select", options: [{ value: "1:1", label: "Square" }, { value: "16:9", label: "Wide" }] }, { id: "resolution", label: "Resolution", type: "select", options: [{ value: "1k", label: "1k" }] }, { id: "grounding", label: "Grounding", type: "boolean", description: "Optional external search. Off by default." }], defaults: { aspect_ratio: "1:1", grounding: false, resolution: "1k" },
    structuredCapabilities: { regionLayout: true, regionEdit: true, regionOperations: ["create", "keep", "move", "replace", "remove"], multiCharacter: false, maxCharacterPrompts: 0, characterPositioning: false, perCharacterNegativePrompt: false, imageToImage: false, inpaintMode: "unsupported", vibeTransfer: false, maxVibes: 0, alphaOutput: false } },
    { imageModelSelectionId: "ims_plain", label: "Plain model", available: true, issues: [], controls: [], defaults: {}, maxReferenceAssets: 3 }],
  engines: [], families: [], models: [], controls: [], defaults: { image_model_selection_id: "ims_regions" }, available: true, issues: [], serverTime: "",
};

describe("Image composer region layout", () => {
  it("submits the layout losslessly with metered consent and only supported controls", async () => {
    const api = createFakeImageGenerationApiClient(); api.getImageGenerationCatalog = async () => catalog;
    const submit = vi.spyOn(api, "createGeneration");
    render(<ImageGenerationComposer apiClient={api} assets={[]} prompt="A garden composition" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Image Model" })).toHaveValue("ims_regions"));
    expect(screen.queryByLabelText("Negative prompt")).not.toBeInTheDocument();
    expect(screen.queryByRole("spinbutton", { name: "Seed" })).not.toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "Grounding" })).not.toBeChecked();
    fireEvent.click(screen.getByRole("checkbox", { name: "Use region layout" }));
    fireEvent.click(screen.getByRole("button", { name: "Add region" }));
    fireEvent.change(screen.getByLabelText("Region description"), { target: { value: "A red flower at the left" } });
    expect(screen.getByRole("button", { name: /generate preview/i })).toBeDisabled();
    fireEvent.click(screen.getByRole("checkbox", { name: /paid generation/i }));
    fireEvent.change(screen.getByRole("combobox", { name: "Aspect ratio" }), { target: { value: "16:9" } });
    expect(screen.getByRole("button", { name: /generate preview/i })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Use 16:9 output frame" }));
    fireEvent.click(screen.getByRole("button", { name: /generate preview/i }));
    await waitFor(() => expect(submit).toHaveBeenCalledTimes(1));
    const request = submit.mock.calls[0][0];
    expect(request.imageSemantics?.regionPlan).toMatchObject({ kind: "layout", targetAspectRatio: "16:9", regions: [{ operation: "create", description: "A red flower at the left" }] });
    expect(request.generationSettings).toEqual({ aspect_ratio: "16:9", grounding: false, resolution: "1k" });
    expect(request).toMatchObject({ acceptMeteredGeneration: true, aspectRatio: "16:9" });
    expect(request).not.toHaveProperty("seed"); expect(request).not.toHaveProperty("negativePrompt"); expect(request).not.toHaveProperty("width"); expect(request).not.toHaveProperty("sizePresetId");
  });

  it("preserves a draft and blocks incompatible model switches", async () => {
    const api = createFakeImageGenerationApiClient(); api.getImageGenerationCatalog = async () => catalog;
    render(<ImageGenerationComposer apiClient={api} assets={[]} prompt="A garden" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);
    await screen.findByRole("checkbox", { name: "Use region layout" });
    fireEvent.click(screen.getByRole("checkbox", { name: "Use region layout" }));
    fireEvent.click(screen.getByRole("button", { name: "Add region" }));
    fireEvent.change(screen.getByLabelText("Region description"), { target: { value: "Keep my layout draft" } });
    fireEvent.change(screen.getByRole("combobox", { name: "Image Model" }), { target: { value: "ims_plain" } });
    await waitFor(() => expect(screen.getByLabelText("Region description")).toHaveValue("Keep my layout draft"));
    expect(screen.getByRole("button", { name: /generate preview/i })).toBeDisabled();
    expect(screen.getByText(/selected model does not support region plans/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("checkbox", { name: "Use region layout" }));
    expect(screen.queryByLabelText("Region description")).not.toBeInTheDocument();
  });

  it("does not clamp away a persisted region plan when capabilities disappear", () => {
    const regionPlan: ImageRegionPlan = { schemaVersion: 1, kind: "layout", targetAspectRatio: "1:1", regions: [{ regionId: "flower", operation: "create", description: "Flower", targetBox: { x: 0, y: 0, width: 1, height: 1 } }] };
    expect(clampImageSemantics({ characters: [], preserveCharacterOrder: true, vibes: [], regionPlan }, undefined).regionPlan).toEqual(regionPlan);
  });
});
