import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ImageGenerationComposer, type ImageCurrentCreationState, type SaveAsPresetPayload } from "./ImageGenerationComposer";
import { createFakeImageGenerationApiClient, createHttpImageGenerationApiClient } from "./api/imageGenerationClient";
import type { ImageModelSelection } from "./api/imageGenerationTypes";
import type { CreationArtifact } from "./api/creationArtifactsClient";
import type { PresetRevision } from "./api/presetTypes";
import "./MediaCreateWorkspace.css";

// 実機受入で確認したprofile寸法。上位のNovelAI capabilityとは独立する。
const profiles = [
  { id: "lavender", label: "Anima Light Lavender", width: 1280, height: 1280 },
  { id: "nya", label: "Nya Iris Anima", width: 1536, height: 1280 },
  { id: "catplus", label: "Anima Cat Tower Plus", width: 1152, height: 1536 },
] as const;

async function setupClient(profile = profiles[0] as typeof profiles[number]) {
  const client = createFakeImageGenerationApiClient();
  const original = await client.getImageGenerationCatalog!();
  const selections: ImageModelSelection[] = profiles.map((item) => ({
    imageModelSelectionId: `ims_${item.id}`,
    label: item.label,
    available: true,
    issues: [],
    transport: "local",
    executorKind: "comfy",
    defaults: { width: item.width, height: item.height, seed: 73 },
    controls: [
      { id: "width", label: "Width", type: "number", defaultValue: item.width },
      { id: "height", label: "Height", type: "number", defaultValue: item.height },
      { id: "seed", label: "Seed", type: "number", defaultValue: 73 },
    ],
    maxInputAssets: 0,
  }));
  client.getImageGenerationCatalog = async () => ({
    ...original,
    defaults: { image_model_selection_id: `ims_${profile.id}` },
    selections: [...selections, ...original.selections.filter((item) => item.imageModelSelectionId === "ims_fake_novelai_v5_full")],
  });
  return client;
}

const project: CreationArtifact = {
  id: "pdr_size_restore",
  media: "image",
  label: "Size restore",
  status: "edited",
  revisionId: "prv_size_restore",
  revisionChecksum: "a".repeat(64),
  revision: 1,
  prompt: "A city park",
  references: [],
  settings: {},
  outputIds: [],
  outputCount: 0,
  createdAt: "2026-10-04T00:00:00Z",
  updatedAt: "2026-10-04T00:00:00Z",
};

function expectDimensionControls(width: number, height: number) {
  expect(screen.getAllByRole("spinbutton", { name: "Width", hidden: true })).toHaveLength(1);
  expect(screen.getAllByRole("spinbutton", { name: "Height", hidden: true })).toHaveLength(1);
  expect(screen.getByRole("spinbutton", { name: "Width", hidden: true })).toHaveValue(width);
  expect(screen.getByRole("spinbutton", { name: "Height", hidden: true })).toHaveValue(height);
  expect(screen.queryByRole("combobox", { name: "Image size", hidden: true })).not.toBeInTheDocument();
  expect(screen.queryByRole("combobox", { name: "Aspect ratio", hidden: true })).not.toBeInTheDocument();
  expect(screen.queryByRole("spinbutton", { name: "Custom width", hidden: true })).not.toBeInTheDocument();
  expect(screen.queryByRole("checkbox", { name: /consume Anlas/i, hidden: true })).not.toBeInTheDocument();
}

describe.each([false, true])("Comfy寸法の単一操作面 mediaFirst=%s", (mediaFirst) => {
  it.each(profiles)("$labelのprofile寸法を表示・送信し、無効な共通presetを出さない", async (profile) => {
    const client = await setupClient(profile);
    const create = vi.spyOn(client, "createGeneration");
    const states: ImageCurrentCreationState[] = [];
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A city park" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst={mediaFirst} primaryGenerateRef={primaryGenerateRef} onCurrentCreationStateChange={(state) => states.push(state)} />);
    await waitFor(() => expectDimensionControls(profile.width, profile.height));
    await act(async () => primaryGenerateRef.current?.());
    await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
    const input = create.mock.calls[0][0];
    expect(input.generationSettings).toMatchObject({ width: profile.width, height: profile.height, seed: 73 });
    for (const key of ["sizePresetId", "width", "height", "aspectRatio", "acceptMeteredGeneration"]) expect(input).not.toHaveProperty(key);
    expect(input.generationSettings).not.toHaveProperty("size_preset_id");
    expect(states.at(-1)?.settings).toMatchObject({ width: profile.width, height: profile.height });
    expect(states.at(-1)?.settings).not.toHaveProperty("size_preset_id");
  });

  it("旧Projectのcustom設定より保存済みの実寸法を優先し、手編集を送信する", async () => {
    const client = await setupClient();
    const create = vi.spyOn(client, "createGeneration");
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const states: ImageCurrentCreationState[] = [];
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A city park" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst={mediaFirst} primaryGenerateRef={primaryGenerateRef} activeCreationArtifact={{ ...project, settings: { image_model_selection_id: "ims_lavender", size_preset_id: "custom", sizePresetId: "custom", aspect_ratio: "3:4", aspectRatio: "3:4", width: 1152, height: 1536 } }} onCurrentCreationStateChange={(state) => states.push(state)} />);
    await waitFor(() => expectDimensionControls(1152, 1536));
    fireEvent.change(screen.getByRole("spinbutton", { name: "Width", hidden: true }), { target: { value: "1408" } });
    fireEvent.change(screen.getByRole("spinbutton", { name: "Height", hidden: true }), { target: { value: "1216" } });
    await act(async () => primaryGenerateRef.current?.());
    await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
    const input = create.mock.calls[0][0];
    expect(input.generationSettings).toMatchObject({ width: 1408, height: 1216 });
    expect(input).not.toHaveProperty("sizePresetId");
    expect(input).not.toHaveProperty("width");
    expect(input).not.toHaveProperty("height");
    expect(input).not.toHaveProperty("aspectRatio");
    expect(states.at(-1)?.settings).toMatchObject({ width: 1408, height: 1216 });
    expect(states.at(-1)?.settings).not.toHaveProperty("size_preset_id");
    expect(states.at(-1)?.settings).not.toHaveProperty("sizePresetId");
    expect(states.at(-1)?.settings?.aspect_ratio).toBeUndefined();
    expect(states.at(-1)?.settings).not.toHaveProperty("aspectRatio");
  });

  it("slash size候補にも別providerのサイズを露出しない", async () => {
    const user = userEvent.setup();
    render(<ImageGenerationComposer apiClient={await setupClient()} assets={[]} prompt="" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst={mediaFirst} />);
    await screen.findByRole("spinbutton", { name: "Width", hidden: true });
    await user.type(screen.getByRole("textbox", { name: /^Positive prompt$/i }), "/size ");
    expect(await screen.findByText("No command options match this query.")).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /Custom size|Normal.*Square/i })).not.toBeInTheDocument();
  });
});

describe("Comfy寸法とPreset・provider切替", () => {
  it.each(profiles)("$labelの表示寸法をHTTP wireでもそのまま送信する", async (profile) => {
    const client = await setupClient(profile);
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ run_id: "run_size_wire", status: "queued" }), { status: 202, headers: { "Content-Type": "application/json" } }));
    client.createGeneration = createHttpImageGenerationApiClient({ fetchImpl }).createGeneration;
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A city park" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} primaryGenerateRef={primaryGenerateRef} />);
    await waitFor(() => expectDimensionControls(profile.width, profile.height));
    await act(async () => primaryGenerateRef.current?.());
    await waitFor(() => expect(fetchImpl).toHaveBeenCalledTimes(1));
    expect(String(fetchImpl.mock.calls[0][0])).toContain("/api/v1/image-generations");
    const body = JSON.parse(String(fetchImpl.mock.calls[0][1]?.body)) as Record<string, unknown>;
    expect(body.generation_settings).toMatchObject({ width: profile.width, height: profile.height });
    for (const key of ["size_preset_id", "width", "height", "aspect_ratio", "accept_metered_generation"]) expect(body).not.toHaveProperty(key);
  });

  it.each(profiles.flatMap((profile) => [
    { ...profile, legacyCustom: false }, { ...profile, legacyCustom: true },
  ]))("$labelの旧Presetを実寸法で再現・再保存する custom=$legacyCustom", async (profile) => {
    const user = userEvent.setup();
    const client = await setupClient(profile);
    const create = vi.spyOn(client, "createGeneration");
    const save = vi.fn<(payload: SaveAsPresetPayload) => Promise<void>>(async () => undefined);
    const saved: PresetRevision = {
      presetId: `pst_${profile.id}`, revisionId: `psr_${profile.id}`, revision: 1, workspaceId: "wsp_test", projectId: "prj_test", ownerPrincipalId: "prn_test",
      name: "Saved actual size", description: "", prompt: { positive: "A city park" },
      imageSettings: profile.legacyCustom ? { size_preset_id: "custom", width: 1408, height: 1216 } : { size_preset_id: "normal_square" },
      generationSettings: { width: profile.legacyCustom ? profile.width : 1408, height: profile.legacyCustom ? profile.height : 1216, seed: 999 },
      modelId: `ims_${profile.id}`, modelFamily: "Anima", attachments: [], metadata: {}, checksum: "b".repeat(64), createdAt: "2026-10-04T00:00:00Z",
    };
    const view = render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A city park" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} activePresetIds={[saved.presetId]} presetItems={[saved]} onSaveAsPreset={save} />);
    await waitFor(() => expectDimensionControls(1408, 1216));
    await user.click(screen.getByRole("button", { name: /Generate preview/i }));
    await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
    expect(create.mock.calls[0][0].generationSettings).toMatchObject({ width: 1408, height: 1216, seed: 999 });
    expect(create.mock.calls[0][0]).not.toHaveProperty("sizePresetId");
    await user.click(screen.getByRole("button", { name: /プリセットとして保存|Save as preset/ }));
    await user.type(screen.getByRole("textbox", { name: /^(名前|Name)$/ }), "Actual size");
    await user.click(screen.getByRole("button", { name: /^(保存|Save preset)$/ }));
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    expect(save.mock.calls[0][0].generationSettings).toMatchObject({ width: 1408, height: 1216, seed: 999 });
    expect(save.mock.calls[0][0].imageSettings).not.toHaveProperty("size_preset_id");
    view.unmount();
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A city park" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} activePresetIds={[saved.presetId]} presetItems={[{ ...saved, ...save.mock.calls[0][0] }]} />);
    await waitFor(() => expectDimensionControls(1408, 1216));
  });

  it("NovelAI customからComfyへの切替で無関係な寸法・Anlas gateを外し、戻すと維持する", async () => {
    const user = userEvent.setup();
    render(<ImageGenerationComposer apiClient={await setupClient()} assets={[]} prompt="A city park" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);
    const model = await screen.findByRole("combobox", { name: /画像モデル|Image Model/ });
    await user.selectOptions(model, "ims_fake_novelai_v5_full");
    await user.selectOptions(screen.getByRole("combobox", { name: "Image size" }), "custom");
    fireEvent.change(screen.getByRole("spinbutton", { name: "Custom width" }), { target: { value: "65" } });
    expect(screen.getByRole("button", { name: /Generate preview/i })).toBeDisabled();
    await user.selectOptions(model, "ims_lavender");
    expectDimensionControls(1280, 1280);
    expect(screen.getByRole("button", { name: /Generate preview/i })).toBeEnabled();
    await user.selectOptions(model, "ims_nya");
    expectDimensionControls(1536, 1280);
    await user.selectOptions(model, "ims_catplus");
    expectDimensionControls(1152, 1536);
    await user.selectOptions(model, "ims_fake_novelai_v5_full");
    expect(screen.getByRole("combobox", { name: "Image size" })).toHaveValue("custom");
    expect(screen.getByRole("spinbutton", { name: "Custom width" })).toHaveValue(65);
    expect(screen.getByRole("checkbox", { name: /consume Anlas/i })).not.toBeChecked();
    expect(screen.getByRole("button", { name: /Generate preview/i })).toBeDisabled();
  });

  it("旧custom Preset適用中の手動model切替・寸法編集を古いPresetで戻さない", async () => {
    const user = userEvent.setup();
    const client = await setupClient();
    const create = vi.spyOn(client, "createGeneration");
    const saved: PresetRevision = {
      presetId: "pst_active_size", revisionId: "psr_active_size", revision: 1, workspaceId: "wsp_test", projectId: "prj_test", ownerPrincipalId: "prn_test",
      name: "Saved custom size", description: "", prompt: { positive: "A city park" },
      imageSettings: { size_preset_id: "custom", width: 1408, height: 1216 },
      generationSettings: { width: 1280, height: 1280, seed: 999 },
      modelId: "ims_lavender", modelFamily: "Anima", attachments: [], metadata: {}, checksum: "c".repeat(64), createdAt: "2026-10-04T00:00:00Z",
    };
    const props = { apiClient: client, assets: [], prompt: "A city park", setPrompt: vi.fn(), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), activePresetIds: [saved.presetId], presetItems: [saved] };
    const view = render(<ImageGenerationComposer {...props} />);
    await waitFor(() => expectDimensionControls(1408, 1216));
    const model = screen.getByRole("combobox", { name: /画像モデル|Image Model/ });
    await user.selectOptions(model, "ims_nya");
    expectDimensionControls(1536, 1280);
    fireEvent.change(screen.getByRole("spinbutton", { name: "Width" }), { target: { value: "1472" } });
    // 親の再描画・同じPresetの再投影でも手動入力を維持する。
    view.rerender(<ImageGenerationComposer {...props} activePresetIds={[saved.presetId]} presetItems={[{ ...saved }]} />);
    expect(model).toHaveValue("ims_nya");
    expectDimensionControls(1472, 1280);
    await user.click(screen.getByRole("button", { name: /Generate preview/i }));
    await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
    expect(create.mock.calls[0][0]).toMatchObject({ imageModelSelectionId: "ims_nya", generationSettings: { width: 1472, height: 1280, seed: 73 } });
    expect(create.mock.calls[0][0]).not.toHaveProperty("sizePresetId");
    await user.selectOptions(model, "ims_lavender");
    expectDimensionControls(1280, 1280);
  });
});

describe("browser画像の保存state寸法projection", () => {
  it("legacy size aliasesとhidden dimensionsを除去し、宣言済みaspectだけを保持する", async () => {
    const client = createFakeImageGenerationApiClient();
    const original = await client.getImageGenerationCatalog!();
    const browser = original.selections.find((item) => item.imageModelSelectionId === "ims_fake_chatgpt_browser");
    if (!browser) throw new Error("browser fixture is unavailable");
    client.getImageGenerationCatalog = async () => ({
      ...original,
      defaults: { ...original.defaults, image_model_selection_id: browser.imageModelSelectionId },
      selections: [browser],
    });
    const states: ImageCurrentCreationState[] = [];
    const artifact: CreationArtifact = {
      ...project,
      settings: {
        image_model_selection_id: browser.imageModelSelectionId,
        size_preset_id: "custom",
        sizePresetId: "custom",
        width: 1408,
        height: 1216,
        aspect_ratio: "9:16",
        aspectRatio: "16:9",
      },
    };
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A city park" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} activeCreationArtifact={artifact} onCurrentCreationStateChange={(state) => states.push(state)} />);
    await waitFor(() => expect(states.at(-1)?.settings?.image_model_selection_id).toBe(browser.imageModelSelectionId));
    await waitFor(() => expect(states.at(-1)?.settings?.aspect_ratio).toBe("9:16"));
    const settings = states.at(-1)?.settings ?? {};
    expect(settings).not.toHaveProperty("size_preset_id");
    expect(settings).not.toHaveProperty("sizePresetId");
    expect(settings).not.toHaveProperty("width");
    expect(settings).not.toHaveProperty("height");
    expect(settings).not.toHaveProperty("aspectRatio");
    expect(artifact.settings).toMatchObject({ size_preset_id: "custom", sizePresetId: "custom", width: 1408, height: 1216, aspect_ratio: "9:16", aspectRatio: "16:9" });
  });
});
