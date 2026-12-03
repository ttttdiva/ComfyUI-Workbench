import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ImageGenerationComposer } from "./ImageGenerationComposer";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import type { CreationArtifact } from "./api/creationArtifactsClient";
import type { PresetApiClient, PresetRevision } from "./api/presetTypes";
import type { ImageModelSelection } from "./api/imageGenerationTypes";

async function setupNegativeDefaults() {
  const api = createFakeImageGenerationApiClient();
  const baseCatalog = await api.getImageGenerationCatalog!();
  const base = baseCatalog.selections.find((item) => item.imageModelSelectionId === "ims_fake_anima");
  if (!base) throw new Error("The fake Anima selection is required for this focused test.");
  const plain: ImageModelSelection = {
    ...base,
    imageModelSelectionId: "ims_negative_plain",
    label: "Plain Anima default",
    defaults: { ...base.defaults, negative_prompt: "plain model default" },
  };
  const nya: ImageModelSelection = {
    ...base,
    imageModelSelectionId: "ims_negative_nya",
    label: "Nya Iris Anima",
    defaults: { ...base.defaults, negative_prompt: "nya author default" },
  };
  api.getImageGenerationCatalog = vi.fn(async () => ({
    ...baseCatalog,
    defaults: { image_model_selection_id: plain.imageModelSelectionId },
    selections: [plain, nya],
  }));
  return { api, plain, nya };
}

function renderComposer(api: ReturnType<typeof createFakeImageGenerationApiClient>, props: Record<string, unknown> = {}) {
  return render(<ImageGenerationComposer
    apiClient={api}
    assets={[]}
    prompt="A quiet Anima scene"
    setPrompt={vi.fn()}
    onJobCreated={vi.fn()}
    onOpenLibrary={vi.fn()}
    {...props}
  />);
}

async function waitForDefaultModel(modelId: string) {
  await waitFor(() => expect(screen.getByRole("combobox", { name: "Image Model" })).toHaveValue(modelId));
}

describe("ImageGenerationComposer model negative defaults", () => {
  it("hydrates an untouched negative prompt from each selected model", async () => {
    const user = userEvent.setup();
    const { api, plain, nya } = await setupNegativeDefaults();
    renderComposer(api);
    await waitForDefaultModel(plain.imageModelSelectionId);
    const negative = screen.getByRole("textbox", { name: "Negative prompt" });
    expect(negative).toHaveValue("plain model default");

    await user.selectOptions(screen.getByRole("combobox", { name: "Image Model" }), nya.imageModelSelectionId);
    await waitFor(() => expect(negative).toHaveValue("nya author default"));
  });

  it("keeps an explicitly cleared negative prompt across a model switch", async () => {
    const user = userEvent.setup();
    const { api, plain, nya } = await setupNegativeDefaults();
    renderComposer(api);
    await waitForDefaultModel(plain.imageModelSelectionId);
    const negative = screen.getByRole("textbox", { name: "Negative prompt" });
    await user.clear(negative);

    await user.selectOptions(screen.getByRole("combobox", { name: "Image Model" }), nya.imageModelSelectionId);
    await waitFor(() => expect(negative).toHaveValue(""));
  });

  it("keeps an explicitly saved empty Creation negative prompt across a model switch", async () => {
    const user = userEvent.setup();
    const { api, plain, nya } = await setupNegativeDefaults();
    const creation: CreationArtifact = {
      id: "pdr_negative_saved_empty",
      media: "image",
      label: "Saved empty negative",
      prompt: "Saved prompt",
      negative: "",
      status: "edited",
      revisionId: "prv_negative_saved_empty",
      revisionChecksum: "a".repeat(64),
      revision: 1,
      references: [],
      settings: { image_model_selection_id: plain.imageModelSelectionId },
      outputIds: [],
      outputCount: 0,
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    };
    renderComposer(api, { activeCreationArtifact: creation });
    await waitForDefaultModel(plain.imageModelSelectionId);
    const negative = screen.getByRole("textbox", { name: "Negative prompt" });
    await waitFor(() => expect(negative).toHaveValue(""));

    await user.selectOptions(screen.getByRole("combobox", { name: "Image Model" }), nya.imageModelSelectionId);
    await waitFor(() => expect(negative).toHaveValue(""));
  });

  it("keeps a restored History negative prompt across a model switch", async () => {
    const user = userEvent.setup();
    const { api, plain, nya } = await setupNegativeDefaults();
    renderComposer(api, {
      pendingMetadataRestore: { prompt: "history prompt", negative_prompt: "history negative" },
    });
    await waitForDefaultModel(plain.imageModelSelectionId);
    const negative = screen.getByRole("textbox", { name: "Negative prompt" });
    await waitFor(() => expect(negative).toHaveValue("history negative"));

    await user.selectOptions(screen.getByRole("combobox", { name: "Image Model" }), nya.imageModelSelectionId);
    await waitFor(() => expect(negative).toHaveValue("history negative"));
  });

  it("keeps a resolved Preset negative prompt across a model switch", async () => {
    const user = userEvent.setup();
    const { api, plain, nya } = await setupNegativeDefaults();
    const preset: PresetRevision = {
      presetId: "pst_negative_saved",
      revisionId: "psr_negative_saved",
      revision: 1,
      workspaceId: "wsp_test",
      projectId: "prj_test",
      ownerPrincipalId: "prn_test",
      name: "Saved negative",
      description: "",
      prompt: { positive: "preset prompt", negative: "preset negative" },
      imageSettings: {},
      generationSettings: {},
      attachments: [],
      modelId: plain.imageModelSelectionId,
      modelFamily: plain.familyLabel,
      metadata: {},
      checksum: "b".repeat(64),
      createdAt: "2026-01-01T00:00:00Z",
    };
    const presetApiClient: PresetApiClient = {
      list: vi.fn(async () => ({ items: [preset], total: 1 })),
      create: vi.fn(),
      get: vi.fn(),
      patch: vi.fn(),
      remove: vi.fn(),
      resolve: vi.fn(async () => ({
        prompt: { positive: "preset prompt", negative: "preset negative" },
        imageSettings: {},
        generationSettings: {},
        attachments: [],
        modelId: plain.imageModelSelectionId,
        modelFamily: plain.familyLabel,
        metadata: {},
        layers: [preset.presetId],
        checksum: "c".repeat(64),
      })),
    };
    renderComposer(api, { activePresetIds: [preset.presetId], presetItems: [preset], presetApiClient });
    await waitForDefaultModel(plain.imageModelSelectionId);
    const negative = screen.getByRole("textbox", { name: "Negative prompt" });
    await waitFor(() => expect(negative).toHaveValue("preset negative"));
    expect(screen.getByText("Applied 1 generation preset.")).toBeInTheDocument();

    await user.selectOptions(screen.getByRole("combobox", { name: "Image Model" }), nya.imageModelSelectionId);
    await waitFor(() => expect(negative).toHaveValue("preset negative"));
  });
});
