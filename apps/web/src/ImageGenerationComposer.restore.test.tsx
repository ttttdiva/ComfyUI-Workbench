import { render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ImageGenerationComposer } from "./ImageGenerationComposer";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import type { CreationArtifact } from "./api/creationArtifactsClient";
import type { PresetApiClient } from "./api/presetTypes";

describe("Metadata → Create restore", () => {
  it("restores a saved preset stack without applying defaults over the saved image controls", async () => {
    const presetId = "pst_saved_stack_12345678";
    const apiClient = createFakeImageGenerationApiClient();
    const catalog = await apiClient.getImageGenerationCatalog!();
    const otherModel = catalog.selections.find(item => item.imageModelSelectionId === "ims_fake_novelai_v5_full")!;
    const artifact: CreationArtifact = {
      id: "pdr_preset_roundtrip", media: "image", label: "Preset fixture", prompt: "Saved prompt", negative: "Manual negative",
      status: "edited", revisionId: "prv_preset_roundtrip", revisionChecksum: "b".repeat(64), revision: 1,
      references: [], settings: { preset_ids: [presetId], image_model_selection_id: otherModel.imageModelSelectionId, seed: 83 },
      outputIds: [], outputCount: 0, createdAt: "", updatedAt: "",
    };
    const presetApiClient: PresetApiClient = {
      list: vi.fn(), create: vi.fn(), get: vi.fn(), patch: vi.fn(), remove: vi.fn(),
      resolve: vi.fn(async ({ presetIds }) => ({ prompt: { positive: "Preset prompt", negative: "Preset negative" }, generationSettings: { seed: 12 }, imageSettings: {}, attachments: [], modelId: catalog.selections[0].imageModelSelectionId, modelFamily: null, metadata: {}, layers: presetIds, checksum: "a".repeat(64) })),
    };
    const state = vi.fn();
    const props = { apiClient, assets: [], prompt: artifact.prompt!, setPrompt: vi.fn(), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), activeCreationArtifact: artifact, presetApiClient, onCurrentCreationStateChange: state, mediaFirst: true };
    const { rerender } = render(<ImageGenerationComposer {...props} activePresetIds={[presetId]} />);
    await waitFor(() => expect(presetApiClient.resolve).toHaveBeenCalledWith({ presetIds: [presetId] }));
    await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ settings: expect.objectContaining({ preset_ids: [presetId], seed: 83 }) })));
    expect(screen.getByRole("combobox", { name: /^(画像モデル|Image Model)$/ })).toHaveTextContent(otherModel.label);
    expect(document.getElementById("image-negative-prompt")).toHaveValue("Manual negative");
    rerender(<ImageGenerationComposer {...props} activePresetIds={[]} />);
    await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ settings: expect.objectContaining({ preset_ids: [], seed: 83 }) })));
  });

  it("restores WebP format and quality without exposing JPEG background controls", async () => {
    const consumed = vi.fn();
    render(<ImageGenerationComposer
      apiClient={createFakeImageGenerationApiClient()}
      assets={[]}
      prompt=""
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      pendingMetadataRestore={{ image_save: { format: "webp", quality: 87 } }}
      onMetadataRestoreConsumed={consumed}
    />);
    await waitFor(() => expect(consumed).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("combobox", { name: "Image save format" })).toHaveValue("webp");
    expect(screen.getByRole("spinbutton", { name: "WebP quality" })).toHaveValue(87);
    expect(screen.queryByLabelText("JPEG background color")).not.toBeInTheDocument();
  });

  it("loads prompt, negative and seed, and reports values it could not restore", async () => {
    const consumed = vi.fn();
    render(<ImageGenerationComposer
      apiClient={createFakeImageGenerationApiClient()}
      assets={[]}
      prompt=""
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      pendingMetadataRestore={{ prompt: "1girl, smile", negative_prompt: "lowres", seed: 1234, sampler: "mystery", model: "unknownModel", has_comfy_workflow: true }}
      onMetadataRestoreConsumed={consumed}
    />);
    await waitFor(() => expect(consumed).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("textbox", { name: "Negative prompt" })).toHaveValue("lowres");
    expect(screen.getAllByDisplayValue("1girl, smile").length).toBeGreaterThan(0);
    const status = await screen.findByText(/Loaded from image metadata/);
    expect(status.textContent).toMatch(/Prompt, Negative, Seed/);
    expect(status.textContent).toMatch(/Model \(identity cannot be verified/);
    expect(status.textContent).toMatch(/ComfyUI graph \(never restored\)/);
  });

  it("switches to the server-issued model selection before applying its snapshot controls", async () => {
    const api = createFakeImageGenerationApiClient();
    const catalog = await api.getImageGenerationCatalog!();
    const target = catalog.selections[1];
    api.getImageGenerationCatalog = vi.fn(async () => ({ ...catalog, selections: [catalog.selections[0], target] }));
    const consumed = vi.fn();
    render(<ImageGenerationComposer
      apiClient={api}
      assets={[]}
      prompt=""
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      pendingMetadataRestore={{ model_selection_id: target.imageModelSelectionId, seed: 7301005 }}
      onMetadataRestoreConsumed={consumed}
      mediaFirst
    />);
    await waitFor(() => expect(screen.getByRole("combobox", { name: /^(画像モデル|Image Model)$/ })).toHaveTextContent(target.label));
    expect(consumed).toHaveBeenCalledTimes(1);
  });

  it("fails closed when the snapshot model is unavailable and keeps the current editor/preset stack", async () => {
    const api = createFakeImageGenerationApiClient();
    const catalog = await api.getImageGenerationCatalog!();
    const current = catalog.selections[0];
    const unavailable = { ...catalog.selections[1], available: false, issues: [{ code: "model_missing", message: "missing" }] };
    api.getImageGenerationCatalog = vi.fn(async () => ({ ...catalog, selections: [current, unavailable] }));
    const consumed = vi.fn();
    const onPresetStackChange = vi.fn();
    render(<ImageGenerationComposer
      apiClient={api}
      assets={[]}
      prompt="Current editor prompt"
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      activePresetIds={["pst_current_stack"]}
      onPresetStackChange={onPresetStackChange}
      pendingMetadataRestore={{ model_selection_id: unavailable.imageModelSelectionId, prompt: "Must not apply", negative_prompt: "Must not apply", seed: 5 }}
      onMetadataRestoreConsumed={consumed}
      mediaFirst
    />);
    await waitFor(() => expect(consumed).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("combobox", { name: /^(画像モデル|Image Model)$/ })).toHaveTextContent(current.label);
    expect(screen.queryByDisplayValue("Must not apply")).not.toBeInTheDocument();
    expect(onPresetStackChange).not.toHaveBeenCalled();
    expect(screen.getByText(/model selection .* unavailable/i)).toBeInTheDocument();
  });
});

describe("Duplicate generation warning", () => {
  it("warns on an identical fixed-seed request and still allows an intentional re-run", async () => {
    const { default: userEvent } = await import("@testing-library/user-event");
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(client, "createGeneration");
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    render(<ImageGenerationComposer
      apiClient={client}
      assets={[]}
      prompt=""
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      primaryGenerateRef={primaryGenerateRef}
      mediaFirst
      pendingMetadataRestore={{ prompt: "1girl, smile", seed: 4242 }}
      onMetadataRestoreConsumed={vi.fn()}
    />);
    await screen.findByText(/Loaded from image metadata/);
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).not.toBeDisabled());
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    await primaryGenerateRef.current?.();
    const warning = await screen.findByText(/same prompt, model, settings, references and seed/);
    expect(createGeneration).toHaveBeenCalledTimes(1);
    await user.click(screen.getByRole("button", { name: "Generate again anyway" }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(2));
    expect(warning).not.toBeInTheDocument();
    expect(createGeneration.mock.calls[0][0].idempotencyKey).not.toBe(createGeneration.mock.calls[1][0].idempotencyKey);
  });
});
