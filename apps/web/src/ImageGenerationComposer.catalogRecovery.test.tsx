import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ImageGenerationComposer } from "./ImageGenerationComposer";
import type { ImageCurrentCreationState } from "./ImageGenerationComposer";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import type { CreationArtifact } from "./api/creationArtifactsClient";
import type { ImageGenerationCatalog, ImageGenerationCapabilities, ImageModelSelection } from "./api/imageGenerationTypes";

const savedModelId = "ims_saved_animagine_a";
const savedLoraA = { adapterId: "lora_saved_style", label: "Saved Style LoRA" };
const savedLoraB = { adapterId: "lora_saved_detail", label: "Saved Detail LoRA" };

const savedArtifact = (): CreationArtifact => ({
  id: "pdr_catalog_recovery_saved",
  media: "image",
  label: "Saved image draft",
  prompt: "A quiet watercolor landscape",
  negative: "blur and noise",
  status: "edited",
  revisionId: "prv_catalog_recovery_saved",
  revisionChecksum: "a".repeat(64),
  revision: 4,
  references: [],
  settings: {
    image_model_selection_id: savedModelId,
    size_preset_id: "normal_square",
    width: 1024,
    height: 1024,
    steps: 24,
    cfg: 5.5,
    lora_1_id: savedLoraA.adapterId,
    lora_1_strength: 0.65,
    lora_2_id: savedLoraB.adapterId,
    lora_2_strength: 0.85,
  },
  outputIds: [],
  outputCount: 0,
  createdAt: "2026-10-16T00:00:00Z",
  updatedAt: "2026-10-16T00:00:00Z",
});

function makeSavedModel(base: ImageModelSelection): ImageModelSelection {
  return {
    ...base,
    imageModelSelectionId: savedModelId,
    label: "Animagine A",
    group: "ComfyUI Local / Animagine",
    engineLabel: "ComfyUI Local",
    familyLabel: "Animagine",
    modelLabel: "Animagine A",
    available: true,
    issues: [],
    executorKind: "comfy",
    maxInputAssets: 0,
    maxLoras: 4,
    loraOptions: [savedLoraA, savedLoraB],
    defaults: { checkpoint: "animagine_a" },
  };
}

function makeUnconfiguredLegacyCapabilities(capabilities: ImageGenerationCapabilities, fallback: ImageModelSelection): ImageGenerationCapabilities {
  return {
    ...capabilities,
    available: true,
    configured: false,
    capabilities: [{
      ...capabilities.capabilities[0]!,
      capabilityId: fallback.imageModelSelectionId,
      label: fallback.label,
      enabled: true,
      configured: false,
      verification: "unconfigured",
    }],
  };
}

async function createCatalogFixture() {
  const client = createFakeImageGenerationApiClient();
  const originalCatalog = await client.getImageGenerationCatalog!();
  const originalCapabilities = await client.getCapabilities();
  const fallback = originalCatalog.selections.find((item) => item.imageModelSelectionId === "ims_fake_novelai_v5_full") ?? originalCatalog.selections[0]!;
  const model = makeSavedModel(originalCatalog.selections.find((item) => item.executorKind === "comfy") ?? fallback);
  const fullCatalog: ImageGenerationCatalog = {
    ...originalCatalog,
    selections: [fallback, model],
    defaults: { ...originalCatalog.defaults, image_model_selection_id: fallback.imageModelSelectionId },
  };
  return {
    client,
    fallback,
    model,
    fullCatalog,
    legacyCapabilities: makeUnconfiguredLegacyCapabilities(originalCapabilities, fallback),
  };
}

function assertSavedState(state: ImageCurrentCreationState | undefined): void {
  expect(state).toEqual(expect.objectContaining({ negative: "blur and noise" }));
  expect(state?.settings).toEqual(expect.objectContaining({
    image_model_selection_id: savedModelId,
    width: 1024,
    height: 1024,
    steps: 24,
    cfg: 5.5,
    lora_1_id: savedLoraA.adapterId,
    lora_1_strength: 0.65,
    lora_2_id: savedLoraB.adapterId,
    lora_2_strength: 0.85,
  }));
}

function catalogRetryButton(): HTMLElement {
  return screen.getByRole("button", { name: /(?:retry.*catalog|catalog.*retry|カタログ.*再試行|再試行.*カタログ)/i });
}

function catalogStatus(): HTMLElement {
  return screen.getByRole("status", { name: "Image model catalog status" });
}

function loraStack(): HTMLElement {
  return screen.getByRole("region", { name: "LoRA stack" });
}

async function configuredLegacyCapabilities(client: ReturnType<typeof createFakeImageGenerationApiClient>): Promise<ImageGenerationCapabilities> {
  const capabilities = await client.getCapabilities();
  const base = capabilities.capabilities[0]!;
  return {
    ...capabilities,
    available: true,
    configured: true,
    capabilities: ["legacy_model_a", "legacy_model_b"].map((capabilityId, index) => ({
      ...base,
      capabilityId,
      label: index === 0 ? "Legacy Model A" : "Legacy Model B",
      enabled: true,
      configured: true,
      verification: "configured" as const,
    })),
  };
}

async function chooseImageModel(user: ReturnType<typeof userEvent.setup>, label: string): Promise<void> {
  await user.click(await screen.findByRole("combobox", { name: /^(画像モデル|Image Model)$/ }));
  await user.click(await screen.findByRole("option", { name: label }));
}

function composerProps(client: ReturnType<typeof createFakeImageGenerationApiClient>, artifact: CreationArtifact, states: ImageCurrentCreationState[]) {
  return {
    apiClient: client,
    assets: [],
    prompt: artifact.prompt ?? "",
    setPrompt: vi.fn(),
    onJobCreated: vi.fn(),
    onOpenLibrary: vi.fn(),
    activeCreationArtifact: artifact,
    onCurrentCreationStateChange: (state: ImageCurrentCreationState) => states.push(state),
    mediaFirst: true,
  };
}

describe("ImageGenerationComposer catalog recovery", () => {
  it.each([true, false])("shows catalog loading status and a disabled option until the catalog resolves (mediaFirst: %s)", async (mediaFirst) => {
    const user = userEvent.setup();
    const { client, fullCatalog } = await createCatalogFixture();
    let resolveCatalog!: (catalog: ImageGenerationCatalog) => void;
    client.getImageGenerationCatalog = vi.fn(() => new Promise<ImageGenerationCatalog>((resolve) => { resolveCatalog = resolve; }));
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst={mediaFirst} />);

    expect(await screen.findByText("画像モデル一覧を読み込んでいます…")).toHaveAttribute("role", "status");
    if (mediaFirst) await user.click(screen.getByRole("combobox", { name: /^(画像モデル|Image Model)$/ }));
    const loadingOption = screen.getByRole("option", { name: "読み込み中…（他のモデルは取得後に表示）" });
    if (mediaFirst) expect(loadingOption).toHaveAttribute("aria-disabled", "true");
    else expect(loadingOption).toBeDisabled();
    resolveCatalog(fullCatalog);
    await waitFor(() => expect(screen.queryByText("画像モデル一覧を読み込んでいます…")).not.toBeInTheDocument());
    expect(screen.queryByRole("option", { name: "読み込み中…（他のモデルは取得後に表示）" })).not.toBeInTheDocument();
  });

  it("does not duplicate the loading status for a saved model", async () => {
    const { client } = await createCatalogFixture();
    client.getImageGenerationCatalog = vi.fn(() => new Promise<ImageGenerationCatalog>(() => {}));
    render(<ImageGenerationComposer {...composerProps(client, savedArtifact(), [])} />);
    expect(await within(catalogStatus()).findByText("画像モデルカタログを確認しています。下書きは保持しています。")).toBeInTheDocument();
    expect(screen.queryByText("画像モデル一覧を読み込んでいます…")).not.toBeInTheDocument();
  });
  it("keeps a saved model and two LoRAs across a catalog failure, then restores them on catalog retry", async () => {
    const user = userEvent.setup();
    const { client, model, fullCatalog, legacyCapabilities } = await createCatalogFixture();
    const getCatalog = vi.fn()
      .mockRejectedValueOnce(new Error("catalog timeout"))
      .mockResolvedValue(fullCatalog);
    client.getImageGenerationCatalog = getCatalog;
    client.getCapabilities = vi.fn().mockResolvedValue(legacyCapabilities);
    const createGeneration = vi.spyOn(client, "createGeneration");
    const states: ImageCurrentCreationState[] = [];
    render(<ImageGenerationComposer {...composerProps(client, savedArtifact(), states)} />);

    await waitFor(() => expect(getCatalog).toHaveBeenCalledTimes(1));
    await waitFor(() => assertSavedState(states.at(-1)));
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("A quiet watercolor landscape");
    expect(screen.getByRole("textbox", { name: "Negative prompt" })).toHaveValue("blur and noise");
    expect(within(catalogStatus()).getByText("画像モデルカタログを確認できません。下書きは保持しています。")).toBeInTheDocument();
    expect(screen.queryByText("NovelAI V5 Full")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    expect(createGeneration).not.toHaveBeenCalled();

    await user.click(catalogRetryButton());
    await waitFor(() => expect(getCatalog).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(screen.getByRole("combobox", { name: /^(画像モデル|Image Model)$/ })).toHaveTextContent(model.label));
    expect(within(loraStack()).getByText(savedLoraA.label)).toBeInTheDocument();
    expect(within(loraStack()).getByText(savedLoraB.label)).toBeInTheDocument();
    await waitFor(() => assertSavedState(states.at(-1)));
  });

  it("keeps a saved model when a successful partial catalog omits it, then recovers on manual retry", async () => {
    const user = userEvent.setup();
    const { client, model, fallback, fullCatalog, legacyCapabilities } = await createCatalogFixture();
    const partialCatalog: ImageGenerationCatalog = { ...fullCatalog, selections: [fallback], defaults: { ...fullCatalog.defaults, image_model_selection_id: fallback.imageModelSelectionId } };
    const getCatalog = vi.fn().mockResolvedValueOnce(partialCatalog).mockResolvedValue(fullCatalog);
    client.getImageGenerationCatalog = getCatalog;
    client.getCapabilities = vi.fn().mockResolvedValue(legacyCapabilities);
    const createGeneration = vi.spyOn(client, "createGeneration");
    const states: ImageCurrentCreationState[] = [];
    render(<ImageGenerationComposer {...composerProps(client, savedArtifact(), states)} />);

    await waitFor(() => expect(getCatalog).toHaveBeenCalledTimes(1));
    await waitFor(() => assertSavedState(states.at(-1)));
    expect(within(catalogStatus()).getByText("保存した画像モデルを確認できません。下書きは保持しています。")).toBeInTheDocument();
    expect(screen.queryByText("NovelAI V5 Full")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    expect(createGeneration).not.toHaveBeenCalled();

    await user.click(catalogRetryButton());
    await waitFor(() => expect(getCatalog).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(screen.getByRole("combobox", { name: /^(画像モデル|Image Model)$/ })).toHaveTextContent(model.label));
    expect(within(loraStack()).getByText(savedLoraA.label)).toBeInTheDocument();
    expect(within(loraStack()).getByText(savedLoraB.label)).toBeInTheDocument();
    await waitFor(() => assertSavedState(states.at(-1)));
  });

  it("retains saved settings and LoRAs for a known unavailable model and fails Generate closed", async () => {
    const { client, model, fallback, fullCatalog } = await createCatalogFixture();
    const unavailable: ImageModelSelection = {
      ...model,
      available: false,
      issues: [{ code: "model_missing", message: "Animagine A is currently unavailable." }],
      loraOptions: [],
    };
    client.getImageGenerationCatalog = vi.fn().mockResolvedValue({ ...fullCatalog, selections: [fallback, unavailable], defaults: { ...fullCatalog.defaults, image_model_selection_id: savedModelId } });
    const capabilities = await client.getCapabilities();
    client.getCapabilities = vi.fn().mockResolvedValue({ ...capabilities, configured: true, available: true });
    const createGeneration = vi.spyOn(client, "createGeneration");
    const states: ImageCurrentCreationState[] = [];
    render(<ImageGenerationComposer {...composerProps(client, savedArtifact(), states)} />);

    await waitFor(() => expect(screen.getByRole("combobox", { name: /^(画像モデル|Image Model)$/ })).toHaveTextContent(model.label));
    await waitFor(() => assertSavedState(states.at(-1)));
    expect(within(catalogStatus()).getByText("保存した画像モデルを確認できません。下書きは保持しています。")).toBeInTheDocument();
    expect(within(loraStack()).getAllByText("Unavailable LoRA")).toHaveLength(2);
    const generate = screen.getByRole("button", { name: "Generate" });
    expect(generate).toBeDisabled();
    fireEvent.click(generate);
    expect(createGeneration).not.toHaveBeenCalled();
    await waitFor(() => assertSavedState(states.at(-1)));
  });

  it("does not block Generate for an explicitly disabled adapter omitted by a ready catalog", async () => {
    const { client, model, fallback, fullCatalog } = await createCatalogFixture();
    const inventoryOffModel: ImageModelSelection = {
      ...model,
      available: true,
      issues: [],
      loraOptions: [],
    };
    const artifact = savedArtifact();
    artifact.settings = { ...artifact.settings, lora_1_enabled: false, lora_2_enabled: false };
    client.getImageGenerationCatalog = vi.fn().mockResolvedValue({ ...fullCatalog, selections: [fallback, inventoryOffModel], defaults: { ...fullCatalog.defaults, image_model_selection_id: savedModelId } });
    const capabilities = await client.getCapabilities();
    client.getCapabilities = vi.fn().mockResolvedValue({ ...capabilities, configured: true, available: true });
    const createGeneration = vi.spyOn(client, "createGeneration");
    const states: ImageCurrentCreationState[] = [];
    render(<ImageGenerationComposer {...composerProps(client, artifact, states)} />);

    await waitFor(() => expect(screen.getByRole("combobox", { name: /^(画像モデル|Image Model)$/ })).toHaveTextContent(inventoryOffModel.label));
    const generate = screen.getByRole("button", { name: "Generate" });
    expect(generate).toBeEnabled();
    fireEvent.click(generate);
    await waitFor(() => expect(createGeneration).toHaveBeenCalled());
  });

  it("reconciles a saved Creation that arrives after the catalog default has settled", async () => {
    const { client, model, fallback, fullCatalog } = await createCatalogFixture();
    client.getImageGenerationCatalog = vi.fn().mockResolvedValue(fullCatalog);
    const capabilities = await client.getCapabilities();
    client.getCapabilities = vi.fn().mockResolvedValue({ ...capabilities, configured: true, available: true });
    const states: ImageCurrentCreationState[] = [];
    const baseProps = {
      apiClient: client,
      assets: [],
      prompt: "",
      setPrompt: vi.fn(),
      onJobCreated: vi.fn(),
      onOpenLibrary: vi.fn(),
      onCurrentCreationStateChange: (state: ImageCurrentCreationState) => states.push(state),
      mediaFirst: true,
    };
    const view = render(<ImageGenerationComposer {...baseProps} />);
    await waitFor(() => expect(screen.getByRole("combobox", { name: /^(画像モデル|Image Model)$/ })).toHaveTextContent(fallback.label));
    await waitFor(() => expect(states.at(-1)?.settings?.image_model_selection_id).toBe(fallback.imageModelSelectionId));

    const saved = savedArtifact();
    view.rerender(<ImageGenerationComposer {...baseProps} prompt={saved.prompt ?? ""} activeCreationArtifact={saved} />);
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue(saved.prompt));
    await waitFor(() => expect(screen.getByRole("combobox", { name: /^(画像モデル|Image Model)$/ })).toHaveTextContent(model.label));
    expect(within(loraStack()).getByText(savedLoraA.label)).toBeInTheDocument();
    expect(within(loraStack()).getByText(savedLoraB.label)).toBeInTheDocument();
    await waitFor(() => assertSavedState(states.at(-1)));
  });

  it("keeps a late saved Creation intact after an initial catalog rejection and recovers on retry", async () => {
    const user = userEvent.setup();
    const { client, model, fullCatalog } = await createCatalogFixture();
    const getCatalog = vi.fn().mockRejectedValueOnce(new Error("catalog timeout")).mockResolvedValue(fullCatalog);
    client.getImageGenerationCatalog = getCatalog;
    const capabilities = await client.getCapabilities();
    client.getCapabilities = vi.fn().mockResolvedValue({ ...capabilities, configured: true, available: true });
    const createGeneration = vi.spyOn(client, "createGeneration");
    const states: ImageCurrentCreationState[] = [];
    const baseProps = {
      apiClient: client,
      assets: [],
      prompt: "A quiet watercolor landscape",
      setPrompt: vi.fn(),
      onJobCreated: vi.fn(),
      onOpenLibrary: vi.fn(),
      onCurrentCreationStateChange: (state: ImageCurrentCreationState) => states.push(state),
      mediaFirst: true,
    };
    const view = render(<ImageGenerationComposer {...baseProps} />);
    await waitFor(() => expect(getCatalog).toHaveBeenCalledTimes(1));

    const saved = savedArtifact();
    view.rerender(<ImageGenerationComposer {...baseProps} prompt={saved.prompt ?? ""} activeCreationArtifact={saved} />);
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue(saved.prompt));
    await waitFor(() => assertSavedState(states.at(-1)));
    expect(screen.getByRole("textbox", { name: "Negative prompt" })).toHaveValue(saved.negative);
    expect(within(catalogStatus()).getByText("画像モデルカタログを確認できません。下書きは保持しています。")).toBeInTheDocument();
    expect(catalogRetryButton()).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    expect(createGeneration).not.toHaveBeenCalled();

    await user.click(catalogRetryButton());
    await waitFor(() => expect(getCatalog).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(screen.getByRole("combobox", { name: /^(画像モデル|Image Model)$/ })).toHaveTextContent(model.label));
    expect(within(loraStack()).getByText(savedLoraA.label)).toBeInTheDocument();
    expect(within(loraStack()).getByText(savedLoraB.label)).toBeInTheDocument();
    await waitFor(() => assertSavedState(states.at(-1)));
  });

  it("keeps both saved LoRAs through an unavailable-to-partial catalog retry and recovers when inventory returns", async () => {
    const user = userEvent.setup();
    const { client, model, fallback, fullCatalog } = await createCatalogFixture();
    const unavailable: ImageModelSelection = {
      ...model,
      available: false,
      issues: [{ code: "model_missing", message: "Animagine A is currently unavailable." }],
      loraOptions: [],
    };
    const partial: ImageModelSelection = { ...model, available: true, issues: [], loraOptions: [savedLoraA] };
    const unavailableCatalog: ImageGenerationCatalog = { ...fullCatalog, selections: [fallback, unavailable], defaults: { ...fullCatalog.defaults, image_model_selection_id: savedModelId } };
    const partialCatalog: ImageGenerationCatalog = { ...fullCatalog, selections: [fallback, partial], defaults: { ...fullCatalog.defaults, image_model_selection_id: savedModelId } };
    const getCatalog = vi.fn().mockResolvedValueOnce(unavailableCatalog).mockResolvedValueOnce(partialCatalog).mockResolvedValueOnce(fullCatalog);
    client.getImageGenerationCatalog = getCatalog;
    const capabilities = await client.getCapabilities();
    client.getCapabilities = vi.fn().mockResolvedValue({ ...capabilities, configured: true, available: true });
    const createGeneration = vi.spyOn(client, "createGeneration");
    const states: ImageCurrentCreationState[] = [];
    render(<ImageGenerationComposer {...composerProps(client, savedArtifact(), states)} />);

    await waitFor(() => expect(getCatalog).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(screen.getByRole("combobox", { name: /^(画像モデル|Image Model)$/ })).toHaveTextContent(model.label));
    await waitFor(() => assertSavedState(states.at(-1)));
    expect(within(catalogStatus()).getByText("保存した画像モデルを確認できません。下書きは保持しています。")).toBeInTheDocument();
    expect(catalogRetryButton()).toBeInTheDocument();
    expect(within(loraStack()).getAllByText("Unavailable LoRA")).toHaveLength(2);
    const generate = screen.getByRole("button", { name: "Generate" });
    expect(generate).toBeDisabled();
    fireEvent.click(generate);
    expect(createGeneration).not.toHaveBeenCalled();

    await user.click(catalogRetryButton());
    await waitFor(() => expect(getCatalog).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(within(catalogStatus()).getByRole("button", { name: "Retry catalog" })).toBeInTheDocument());
    expect(within(catalogStatus()).getByText(/LoRA|inventory|カタログ|保持|確認/i)).toBeInTheDocument();
    await waitFor(() => assertSavedState(states.at(-1)));
    expect(within(loraStack()).getByText(savedLoraA.label)).toBeInTheDocument();
    expect(within(loraStack()).getByText("Unavailable LoRA")).toBeInTheDocument();
    expect(generate).toBeDisabled();
    fireEvent.click(generate);
    expect(createGeneration).not.toHaveBeenCalled();

    await user.click(catalogRetryButton());
    await waitFor(() => expect(getCatalog).toHaveBeenCalledTimes(3));
    await waitFor(() => expect(screen.getByRole("combobox", { name: /^(画像モデル|Image Model)$/ })).toHaveTextContent(model.label));
    expect(within(loraStack()).getByText(savedLoraA.label)).toBeInTheDocument();
    expect(within(loraStack()).getByText(savedLoraB.label)).toBeInTheDocument();
    await waitFor(() => assertSavedState(states.at(-1)));
    await waitFor(() => expect(generate).toBeEnabled());
    expect(createGeneration).not.toHaveBeenCalled();
  });

  it("does not inject the old requested model into a new empty Creation owner", async () => {
    const { client, model, fullCatalog } = await createCatalogFixture();
    client.getImageGenerationCatalog = vi.fn().mockResolvedValue(fullCatalog);
    const capabilities = await client.getCapabilities();
    client.getCapabilities = vi.fn().mockResolvedValue({ ...capabilities, configured: true, available: true });
    const states: ImageCurrentCreationState[] = [];
    const first = savedArtifact();
    const next: CreationArtifact = {
      ...first,
      id: "pdr_catalog_recovery_new_owner",
      label: "New empty image draft",
      prompt: "",
      negative: "",
      revisionId: "prv_catalog_recovery_new_owner",
      revisionChecksum: "b".repeat(64),
      revision: 1,
      settings: {},
    };
    const view = render(<ImageGenerationComposer {...composerProps(client, first, states)} />);
    await waitFor(() => expect(screen.getByRole("combobox", { name: /^(画像モデル|Image Model)$/ })).toHaveTextContent(model.label));
    view.rerender(<ImageGenerationComposer {...composerProps(client, next, states)} />);
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue(""));
    await waitFor(() => expect(states.at(-1)?.settings?.image_model_selection_id).not.toBe(savedModelId));
  });

  it("keeps the optional legacy capability fallback executable when the catalog method is absent", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    client.getImageGenerationCatalog = undefined;
    const legacyCapabilities = await configuredLegacyCapabilities(client);
    client.getCapabilities = vi.fn().mockResolvedValue(legacyCapabilities);
    render(<ImageGenerationComposer
      apiClient={client}
      assets={[]}
      prompt="A quiet watercolor landscape"
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      mediaFirst
    />);

    await chooseImageModel(user, "Legacy Model B");
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
  });

  it("keeps a manually selected legacy model executable after a catalog 404 without queueing a Run", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const getCatalog = vi.fn().mockRejectedValue(new Error("catalog 404"));
    client.getImageGenerationCatalog = getCatalog;
    const legacyCapabilities = await configuredLegacyCapabilities(client);
    client.getCapabilities = vi.fn().mockResolvedValue(legacyCapabilities);
    const createGeneration = vi.spyOn(client, "createGeneration");
    render(<ImageGenerationComposer
      apiClient={client}
      assets={[]}
      prompt="A quiet watercolor landscape"
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      mediaFirst
    />);

    await waitFor(() => expect(getCatalog).toHaveBeenCalledTimes(1));
    await chooseImageModel(user, "Legacy Model B");
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    expect(createGeneration).not.toHaveBeenCalled();
  });
});


describe("LoRA一覧の再読込", () => {
  it("再読込で最新のLoRAを選択肢に表示する", async () => {
    const user = userEvent.setup();
    const { client, model, fullCatalog } = await createCatalogFixture();
    const empty = { ...fullCatalog, selections: fullCatalog.selections.map((item) => item.imageModelSelectionId === savedModelId ? { ...model, loraOptions: [] } : item) };
    const getCatalog = vi.fn().mockResolvedValueOnce(empty).mockResolvedValue(fullCatalog);
    client.getImageGenerationCatalog = getCatalog;
    render(<ImageGenerationComposer {...composerProps(client, savedArtifact(), [])} />);
    expect(await screen.findByText(/設定済みのAIモデルフォルダ/)).toBeInTheDocument();
    await user.click(within(loraStack()).getByRole("button", { name: "LoRA一覧を再読込" }));
    await waitFor(() => expect(getCatalog).toHaveBeenCalledWith({ refresh: true }));
    await user.click(await within(loraStack()).findByRole("button", { name: "Add LoRA" }));
    expect(await screen.findByRole("button", { name: "Add Saved Style LoRA" })).toBeInTheDocument();
  });

  it("ダイアログを開く際の再取得でモデルとLoRA設定を保持する", async () => {
    const user = userEvent.setup();
    const { client, fullCatalog } = await createCatalogFixture();
    const getCatalog = vi.fn().mockResolvedValue(fullCatalog);
    client.getImageGenerationCatalog = getCatalog;
    const states: ImageCurrentCreationState[] = [];
    render(<ImageGenerationComposer {...composerProps(client, savedArtifact(), states)} />);
    await waitFor(() => assertSavedState(states.at(-1)));
    await user.click(await within(loraStack()).findByRole("button", { name: "Add LoRA" }));
    await waitFor(() => expect(getCatalog).toHaveBeenCalledTimes(2));
    expect(getCatalog.mock.calls[1]).toEqual([undefined]);
    await waitFor(() => assertSavedState(states.at(-1)));
  });

  it("15秒後に可視状態へ戻ると再取得する", async () => {
    const { client, fullCatalog } = await createCatalogFixture();
    const getCatalog = vi.fn().mockResolvedValue(fullCatalog);
    client.getImageGenerationCatalog = getCatalog;
    const now = Date.now();
    const clock = vi.spyOn(Date, "now").mockReturnValue(now);
    try {
      render(<ImageGenerationComposer {...composerProps(client, savedArtifact(), [])} />);
      await screen.findByRole("region", { name: "LoRA stack" });
      fireEvent(document, new Event("visibilitychange"));
      expect(getCatalog).toHaveBeenCalledTimes(1);
      clock.mockReturnValue(now + 15_000);
      fireEvent(document, new Event("visibilitychange"));
      await waitFor(() => expect(getCatalog).toHaveBeenCalledTimes(2));
      expect(getCatalog.mock.calls[1]).toEqual([undefined]);
    } finally {
      clock.mockRestore();
    }
  });
});
