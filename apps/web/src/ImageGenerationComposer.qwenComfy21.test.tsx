import { useState, type ReactNode } from "react";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ImageGenerationComposer } from "./ImageGenerationComposer";
import { ImageWorkspaceLayoutContext } from "./ImageWorkspaceLayout";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import type { LibraryAsset } from "./api/coreTypes";
import type { ImageModelSelection } from "./api/imageGenerationTypes";
import type { CreationArtifact } from "./api/creationArtifactsClient";

const NATIVE_CAPABILITIES: ImageModelSelection["structuredCapabilities"] = {
  multiCharacter: false,
  maxCharacterPrompts: 0,
  characterPositioning: false,
  perCharacterNegativePrompt: false,
  imageToImage: false,
  inpaintMode: "unsupported",
  vibeTransfer: false,
  maxVibes: 0,
  alphaOutput: false,
};

function nativeControls(width: number, height: number, steps: number, cfg: number, loraStrength?: number): ImageModelSelection["controls"] {
  const controls: ImageModelSelection["controls"] = [
    { id: "width", label: "幅", type: "number", defaultValue: width, min: 256, max: 2048, step: 32 },
    { id: "height", label: "高さ", type: "number", defaultValue: height, min: 256, max: 2048, step: 32 },
    { id: "seed", label: "Seed", type: "number", min: 0, step: 1 },
    { id: "steps", label: "Steps", type: "number", defaultValue: steps },
    { id: "cfg", label: "CFG", type: "number", defaultValue: cfg, min: 0, max: 10, step: 0.1 },
  ];
  if (loraStrength !== undefined) {
    controls.push({ id: "lora_strength", label: "LoRA強度", type: "number", defaultValue: loraStrength, min: 0, max: 2, step: 0.05 });
  }
  return controls;
}

function nativeSelection(
  id: string,
  label: string,
  modelLabel: string,
  width: number,
  height: number,
  steps: number,
  cfg: number,
  loraStrength?: number,
): ImageModelSelection {
  return {
    imageModelSelectionId: id,
    label,
    group: "Qwen-Image-2.1 Comfy",
    engineLabel: "ComfyUI Local",
    familyLabel: "Qwen-Image-2.1 Comfy",
    modelLabel,
    familyId: "qwen-image-21-comfy",
    executorKind: "comfy",
    transport: "local",
    providerFamily: "qwen",
    available: true,
    issues: [],
    maxReferenceAssets: 10,
    maxInputAssets: 10,
    requiresMeteredConfirmation: false,
    genericReferenceRequiresMeteredConfirmation: false,
    supportedAttachmentRoles: ["reference"],
    controls: nativeControls(width, height, steps, cfg, loraStrength),
    defaults: {
      width,
      height,
      steps,
      cfg,
      ...(loraStrength !== undefined ? { lora_strength: loraStrength } : {}),
    },
    operationDefaults: { image_edit: { cfg: 1 } },
    structuredCapabilities: NATIVE_CAPABILITIES,
  };
}

const normal = nativeSelection("ims_qwen21_comfy_normal", "Qwen-Image-2.1 Comfy — Normal", "Qwen-Image-2.1 (Normal)", 1024, 1024, 40, 1);
const noctV4 = nativeSelection("ims_qwen21_comfy_noct_v4", "Qwen-Image-2.1 Comfy — Noct V4", "NoctQ V4", 1024, 1536, 25, 3);
const noctAnimeV1 = nativeSelection("ims_qwen21_comfy_noct_anime_v1", "Qwen-Image-2.1 Comfy — Noct Anime V1", "NoctQA V1", 1024, 1536, 25, 3);
const thesealpacasV2 = nativeSelection("ims_qwen21_comfy_thesealpacas_v2", "Qwen-Image-2.1 Comfy — NSFW LoRA (TheseAlpacas V2)", "Qwen-Image-2.1 + NSFW LoRA V2", 1024, 1024, 40, 1, 0.8);

// The existing Diffusers Qwen fixture, kept as the single legacy entry so the
// native changes cannot silently drop its alpha control or manual dimensions.
const diffusersQwen: ImageModelSelection = {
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

// A non-local ComfyUI Qwen selection: same family/executor as native but
// transport "api", so the native edit rules must not apply to it. It carries
// a generic LoRA option so a generic LoRA draft can be built on it.
const comfyApiQwen: ImageModelSelection = {
  imageModelSelectionId: "ims_qwen21_comfy_api",
  label: "Qwen-Image-2.1 Comfy — API",
  group: "Qwen-Image-2.1 Comfy",
  engineLabel: "ComfyUI Remote",
  familyLabel: "Qwen-Image-2.1 Comfy",
  modelLabel: "Qwen-Image-2.1 (API)",
  familyId: "qwen-image-21-comfy",
  executorKind: "comfy",
  transport: "api",
  providerFamily: "qwen",
  available: true,
  issues: [],
  maxReferenceAssets: 10,
  maxInputAssets: 10,
  requiresMeteredConfirmation: false,
  genericReferenceRequiresMeteredConfirmation: false,
  supportedAttachmentRoles: ["reference"],
  controls: nativeControls(1024, 1024, 40, 1),
  defaults: { width: 1024, height: 1024, seed: 0, steps: 40, cfg: 1 },
  structuredCapabilities: NATIVE_CAPABILITIES,
  loraOptions: [
    { adapterId: "wad_qwen21_generic_detail", label: "generic/qwen21-detail.safetensors", defaultStrength: 0.7 },
  ],
  maxLoras: 2,
};

// Same-family ComfyUI API selections used by the draft-memory tests: the
// twin allows the same generic LoRA adapter as comfyApiQwen, the other
// allows only a different one.
const comfyApiQwenTwin: ImageModelSelection = {
  ...comfyApiQwen,
  imageModelSelectionId: "ims_qwen21_comfy_api_twin",
  label: "Qwen-Image-2.1 Comfy — API Twin",
  modelLabel: "Qwen-Image-2.1 (API Twin)",
};
const comfyApiQwenOther: ImageModelSelection = {
  ...comfyApiQwen,
  imageModelSelectionId: "ims_qwen21_comfy_api_other",
  label: "Qwen-Image-2.1 Comfy — API Other",
  modelLabel: "Qwen-Image-2.1 (API Other)",
  loraOptions: [
    { adapterId: "wad_qwen21_other_detail", label: "generic/qwen21-other.safetensors", defaultStrength: 0.5 },
  ],
};

// The existing P-H3-Image selection (same fixture as the PH3 test file), so
// the generalized per-model draft memory can be checked against the model
// whose PH3-only memory it replaces.
const ph3Selection: ImageModelSelection = {
  imageModelSelectionId: "ims_1899d4cc4e1137c74fe627048ac4a473", modelId: "imd_0b89cd0add8ec1abdeb1d71430666e61", familyId: "p-h3-image", workflowKey: "builtin_ph3_image",
  label: "P-H3-Image", executorKind: "comfy", transport: "local", available: true, issues: [], maxReferenceAssets: 8, maxInputAssets: 8,
  supportedAttachmentRoles: ["reference"], controls: [], defaults: {},
  structuredCapabilities: { multiCharacter: false, maxCharacterPrompts: 0, characterPositioning: false, perCharacterNegativePrompt: false, imageToImage: false, inpaintMode: "unsupported", vibeTransfer: false, maxVibes: 0, alphaOutput: false },
};

function projectArtifact(id: string): CreationArtifact {
  return {
    id,
    media: "image",
    label: "Project image",
    status: "edited",
    revisionId: `prv_${id}`,
    revisionChecksum: "a".repeat(64),
    revision: 1,
    references: [],
    settings: {},
    outputIds: [],
    outputCount: 0,
    createdAt: "2026-01-01T00:00:00Z",
    updatedAt: "2026-01-01T00:00:00Z",
  };
}

const EDIT_SIZE_NOTE = "参照画像は表示された順に使います。編集サイズは1枚目の画像の向きと縦横比を基準に、約100万画素・32px単位でサーバーが決定します。";
const DIFFUSERS_QWEN_HELP = "Qwenには表示された番号順に参照画像が渡されます。編集内容はプロンプトで指定してください。";
const NATIVE_QWEN_HELP = "Qwenは参照画像を表示された順に使います。編集内容はプロンプトで指定してください。";

function LayoutHost({ children }: { children: ReactNode }) {
  const [bottom, setBottom] = useState<HTMLElement | null>(null);
  return (
    <>
      <div ref={setBottom} data-testid="qwen21-layout-bottom" />
      <ImageWorkspaceLayoutContext.Provider value={bottom ? { bottom } : null}>
        {children}
      </ImageWorkspaceLayoutContext.Provider>
    </>
  );
}

type UploadImpl = (file: File, label?: string) => Promise<{ assetId: string; checksum: string; label?: string }>;

async function setup(options?: { layout?: boolean; assetCount?: number; uploadImpl?: UploadImpl; artifact?: CreationArtifact; selections?: ImageModelSelection[]; defaultSelectionId?: string }) {
  const api = createFakeImageGenerationApiClient();
  if (options?.uploadImpl) vi.spyOn(api, "uploadAssetWithMetadata").mockImplementation(options.uploadImpl);
  const catalog = await api.getImageGenerationCatalog!();
  const selections = options?.selections ?? [normal, noctV4, noctAnimeV1, thesealpacasV2, diffusersQwen, comfyApiQwen];
  const defaultSelection = selections.find((item) => item.imageModelSelectionId === options?.defaultSelectionId) ?? normal;
  api.getImageGenerationCatalog = vi.fn().mockResolvedValue({
    ...catalog,
    selections,
    defaults: { image_model_selection_id: defaultSelection.imageModelSelectionId },
    providerDefaults: options?.selections ? {} : { qwen: normal.imageModelSelectionId },
  });
  const capabilities = await api.getCapabilities();
  vi.spyOn(api, "getCapabilities").mockResolvedValue({ ...capabilities, configured: false, available: false });
  const create = vi.spyOn(api, "createGeneration");
  const onJobCreated = vi.fn();
  const referencePickerRef: { current?: (assetId?: string, role?: string) => void } = {};
  const assets: LibraryAsset[] = Array.from({ length: options?.assetCount ?? 3 }, (_, i) => ({
    assetId: `ast_qwen21_reference_${i}`,
    label: `Qwen21 reference ${i}`,
    mediaType: "picture",
    mimeType: "image/png",
    state: "ready",
    checksum: "a".repeat(64),
    contentUrl: `/api/v1/assets/ast_qwen21_reference_${i}/content`,
  }));
  const buildComposer = (artifact?: CreationArtifact) => (
    <ImageGenerationComposer
      apiClient={api}
      assets={assets}
      prompt="Qwen21 編集テスト"
      setPrompt={vi.fn()}
      onJobCreated={onJobCreated}
      onOpenLibrary={vi.fn()}
      referencePickerRef={referencePickerRef}
      activeCreationArtifact={artifact}
    />
  );
  const wrap = (node: ReactNode) => (options?.layout ? <LayoutHost>{node}</LayoutHost> : node);
  const view = render(wrap(buildComposer(options?.artifact)));
  await screen.findByRole("spinbutton", { name: "幅" });
  await waitFor(() => expect(screen.getByRole("combobox", { name: "Image Model" })).toHaveValue(defaultSelection.imageModelSelectionId));
  return { api, create, assets, onJobCreated, referencePickerRef, view, rerenderArtifact: (artifact?: CreationArtifact) => view.rerender(wrap(buildComposer(artifact))) };
}

async function expectProfileValues(width: number, height: number, steps: number, cfg: number) {
  await waitFor(() => expect(screen.getByRole("spinbutton", { name: "Steps" })).toHaveValue(steps));
  expect(screen.getByRole("spinbutton", { name: "CFG" })).toHaveValue(cfg);
  expect(screen.getByRole("spinbutton", { name: "幅" })).toHaveValue(width);
  expect(screen.getByRole("spinbutton", { name: "高さ" })).toHaveValue(height);
}

describe("Qwen-Image-2.1 Comfy", () => {
  it("switches the four native profiles from the normal Image Model selector and reflects steps/CFG/size and LoRA strength", async () => {
    const user = userEvent.setup();
    await setup();
    const modelSelect = screen.getByRole("combobox", { name: "Image Model" });
    expect(within(modelSelect).getByRole("option", { name: "Qwen-Image-2.1 Comfy — Normal" })).toBeInTheDocument();
    expect(within(modelSelect).getByRole("option", { name: "Qwen-Image-2.1 Comfy — Noct V4" })).toBeInTheDocument();
    expect(within(modelSelect).getByRole("option", { name: "Qwen-Image-2.1 Comfy — Noct Anime V1" })).toBeInTheDocument();
    expect(within(modelSelect).getByRole("option", { name: "Qwen-Image-2.1 Comfy — NSFW LoRA (TheseAlpacas V2)" })).toBeInTheDocument();
    // Global provider capability is mocked unavailable in setup; the
    // individually available catalog selection still generates normally.
    await expectProfileValues(1024, 1024, 40, 1);
    expect(screen.queryByRole("spinbutton", { name: "LoRA強度" })).not.toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "LoRA stack" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Add LoRA" })).not.toBeInTheDocument();
    expect(screen.getByText(/Qwen Research License/)).toBeInTheDocument();
    expect(screen.queryByText(/追加LoRAのライセンスは未確認です。/)).not.toBeInTheDocument();

    await user.selectOptions(modelSelect, thesealpacasV2.imageModelSelectionId);
    await expectProfileValues(1024, 1024, 40, 1);
    expect(screen.getByRole("spinbutton", { name: "LoRA強度" })).toHaveValue(0.8);
    expect(screen.getByText(/追加LoRAのライセンスは未確認です。/)).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "LoRA stack" })).not.toBeInTheDocument();

    await user.selectOptions(modelSelect, noctV4.imageModelSelectionId);
    await expectProfileValues(1024, 1536, 25, 3);
    expect(screen.queryByRole("spinbutton", { name: "LoRA強度" })).not.toBeInTheDocument();
    expect(screen.queryByText(/追加LoRAのライセンスは未確認です。/)).not.toBeInTheDocument();

    await user.selectOptions(modelSelect, noctAnimeV1.imageModelSelectionId);
    await expectProfileValues(1024, 1536, 25, 3);
    expect(screen.queryByRole("spinbutton", { name: "LoRA強度" })).not.toBeInTheDocument();
  });

  it("uses an empty random seed and switches CFG with references until manually edited", async () => {
    const user = userEvent.setup();
    const { create, assets, referencePickerRef } = await setup();
    await user.selectOptions(screen.getByRole("combobox", { name: "Image Model" }), noctV4.imageModelSelectionId);
    await expectProfileValues(1024, 1536, 25, 3);
    expect(screen.getByRole("spinbutton", { name: "Seed" })).toHaveValue(null);
    await user.click(screen.getByRole("button", { name: /generate/i }));
    await waitFor(() => expect(create).toHaveBeenCalled());
    expect(create.mock.calls[0][0]).not.toHaveProperty("seed");
    expect(create.mock.calls[0][0].generationSettings).not.toHaveProperty("seed");
    act(() => referencePickerRef.current?.(assets[0].assetId, "reference"));
    await waitFor(() => expect(screen.getByRole("spinbutton", { name: "CFG" })).toHaveValue(1));
    await user.click(screen.getByRole("button", { name: `Clear selected reference ${assets[0].label}` }));
    await waitFor(() => expect(screen.getByRole("spinbutton", { name: "CFG" })).toHaveValue(3));
    act(() => referencePickerRef.current?.(assets[0].assetId, "reference"));
    await waitFor(() => expect(screen.getByRole("spinbutton", { name: "CFG" })).toHaveValue(1));
    fireEvent.change(screen.getByRole("spinbutton", { name: "CFG" }), { target: { value: "2" } });
    await user.click(screen.getByRole("button", { name: `Clear selected reference ${assets[0].label}` }));
    expect(screen.getByRole("spinbutton", { name: "CFG" })).toHaveValue(2);
    act(() => referencePickerRef.current?.(assets[0].assetId, "reference"));
    expect(screen.getByRole("spinbutton", { name: "CFG" })).toHaveValue(2);
  });

  it("disables width/height and aspect choices in edit mode, keeps the t2i draft, and restores editing when the last reference is removed", async () => {
    const user = userEvent.setup();
    const { assets, referencePickerRef } = await setup({ layout: true });
    const width = screen.getByRole("spinbutton", { name: "幅" });
    const height = screen.getByRole("spinbutton", { name: "高さ" });
    expect(width).toBeEnabled();
    expect(height).toBeEnabled();
    await user.clear(width);
    await user.type(width, "768");
    await waitFor(() => expect(width).toHaveValue(768));

    act(() => referencePickerRef.current?.(assets[0].assetId, "reference"));
    await waitFor(() => expect(width).toBeDisabled());
    expect(width).toHaveValue(768);
    expect(height).toBeDisabled();
    expect(height).toHaveValue(1024);
    expect(screen.getByText(EDIT_SIZE_NOTE)).toBeInTheDocument();
    const aspectChoices = screen.getByRole("group", { name: "アスペクト比" });
    const radios = within(aspectChoices).getAllByRole("radio");
    expect(radios.length).toBe(3);
    radios.forEach((radio) => expect(radio).toBeDisabled());
    expect(screen.queryByRole("checkbox", { name: "背景を透過（RGBA PNG）" })).not.toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "LoRA stack" })).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Reference imagesの説明" }));
    await screen.findByText(NATIVE_QWEN_HELP);
    expect(screen.queryByText(DIFFUSERS_QWEN_HELP)).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: `Clear selected reference ${assets[0].label}` }));
    await waitFor(() => expect(width).toBeEnabled());
    expect(width).toHaveValue(768);
    expect(height).toBeEnabled();
    expect(screen.queryByText(EDIT_SIZE_NOTE)).not.toBeInTheDocument();
    within(screen.getByRole("group", { name: "アスペクト比" })).getAllByRole("radio").forEach((radio) => expect(radio).toBeEnabled());
  });

  it("sends two references in order with the LoRA profile selection id and controls", async () => {
    const user = userEvent.setup();
    const { create, assets, referencePickerRef } = await setup();
    await user.selectOptions(screen.getByRole("combobox", { name: "Image Model" }), thesealpacasV2.imageModelSelectionId);
    await waitFor(() => expect(screen.getByRole("spinbutton", { name: "LoRA強度" })).toHaveValue(0.8));
    act(() => referencePickerRef.current?.(assets[0].assetId, "reference"));
    act(() => referencePickerRef.current?.(assets[1].assetId, "reference"));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate preview" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    expect(create.mock.calls[0][0]).toMatchObject({
      inputAssetIds: [assets[0].assetId, assets[1].assetId],
      imageModelSelectionId: thesealpacasV2.imageModelSelectionId,
      generationSettings: { width: 1024, height: 1024, steps: 40, cfg: 1, lora_strength: 0.8 },
    });
    expect(create.mock.calls[0][0]).not.toHaveProperty("referenceDimensions");
    expect(create.mock.calls[0][0]).not.toHaveProperty("reference_dimensions");
  });

  it("keeps the existing Diffusers Qwen fixture with its alpha control and manual dimensions", async () => {
    const user = userEvent.setup();
    await setup();
    await user.selectOptions(screen.getByRole("combobox", { name: "Image Model" }), diffusersQwen.imageModelSelectionId);
    const alpha = await screen.findByRole("checkbox", { name: "背景を透過（RGBA PNG）" });
    expect(alpha).toBeEnabled();
    const width = screen.getByRole("spinbutton", { name: "幅" });
    expect(width).toBeEnabled();
    await user.clear(width);
    await user.type(width, "512");
    await waitFor(() => expect(width).toHaveValue(512));
    await user.click(screen.getByRole("button", { name: "Reference imagesの説明" }));
    await screen.findByText(DIFFUSERS_QWEN_HELP);
  });
});

function deferredUpload() {
  let resolve!: (value: { assetId: string; checksum: string; label?: string }) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<{ assetId: string; checksum: string; label?: string }>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

async function dropFilesAsReference(user: ReturnType<typeof userEvent.setup>, files: File[]) {
  const dropzone = screen.getByLabelText("Drop or paste image attachment");
  const dropInput = dropzone.querySelector<HTMLInputElement>('input[type="file"]');
  expect(dropInput).not.toBeNull();
  fireEvent.change(dropInput!, { target: { files } });
  // The real drop-purpose route: the modal opens and the reference purpose
  // (the default for native Qwen) is confirmed through its Apply button.
  await user.click(await screen.findByRole("button", { name: "この用途で使用する" }));
}

describe("Qwen-Image-2.1 Comfy boundary additions", () => {
  it("accepts ten ready references, rejects the eleventh, and sends the ten ordered ids with role=reference", async () => {
    const user = userEvent.setup();
    const { create, assets, referencePickerRef } = await setup({ assetCount: 11 });
    const firstTen = assets.slice(0, 10);
    for (const asset of firstTen) act(() => referencePickerRef.current?.(asset.assetId, "reference"));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate preview" })).toBeEnabled());
    for (let n = 1; n <= 10; n += 1) {
      expect(screen.getByText(`Image ${n}`, { exact: true })).toBeInTheDocument();
    }
    expect(screen.getByRole("button", { name: "Select reference Qwen21 reference 10" })).toBeDisabled();
    act(() => referencePickerRef.current?.(assets[10].assetId, "reference"));
    await screen.findByText("Choose up to 10 reference images.");
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    const payload = create.mock.calls[0][0];
    expect(payload.inputAssetIds).toEqual(firstTen.map((asset) => asset.assetId));
    expect(payload.attachmentRoles).toEqual(Object.fromEntries(firstTen.map((asset) => [asset.assetId, "reference"])));
    expect(payload.generationSettings).toMatchObject({ width: 1024, height: 1024, steps: 40, cfg: 1 });
  });

  it("keeps reordered inline references in payload order after real up/down moves", async () => {
    const user = userEvent.setup();
    const { create } = await setup();
    await dropFilesAsReference(user, [
      new File(["first"], "first.png", { type: "image/png" }),
      new File(["second"], "second.jpg", { type: "image/jpeg" }),
      new File(["third"], "third.png", { type: "image/png" }),
    ]);
    const list = await screen.findByLabelText("Inline image attachments");
    await waitFor(() => expect(within(list).getByText("third.png")).toBeInTheDocument());
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate preview" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Move third.png earlier" }));
    await user.click(screen.getByRole("button", { name: "Move third.png earlier" }));
    await waitFor(() => {
      const cards = list.querySelectorAll(".selected-reference");
      expect(cards).toHaveLength(3);
      expect(cards[0]).toHaveTextContent("Image 1");
      expect(cards[0]).toHaveTextContent("third.png");
      expect(cards[1]).toHaveTextContent("Image 2");
      expect(cards[1]).toHaveTextContent("first.png");
      expect(cards[2]).toHaveTextContent("Image 3");
      expect(cards[2]).toHaveTextContent("second.jpg");
    });
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    const payload = create.mock.calls[0][0];
    expect(payload.inputAssetIds).toEqual(["ast_fake_upload_0003", "ast_fake_upload_0001", "ast_fake_upload_0002"]);
    expect(payload.attachmentRoles).toEqual({
      ast_fake_upload_0003: "reference",
      ast_fake_upload_0001: "reference",
      ast_fake_upload_0002: "reference",
    });
  });

  it("disables size editing while a reference upload is in flight, keeps the t2i draft on failure, and restores editing after removal and retry", async () => {
    const user = userEvent.setup();
    const gate = deferredUpload();
    let attempt = 0;
    const uploadImpl: UploadImpl = () => {
      attempt += 1;
      return attempt === 1
        ? gate.promise
        : Promise.resolve({ assetId: "ast_fake_upload_0001", checksum: "a".repeat(64), label: "slow.png" });
    };
    const { create } = await setup({ layout: true, uploadImpl });
    const width = screen.getByRole("spinbutton", { name: "幅" });
    const height = screen.getByRole("spinbutton", { name: "高さ" });
    await user.clear(width);
    await user.type(width, "768");
    await waitFor(() => expect(width).toHaveValue(768));

    await dropFilesAsReference(user, [new File(["slow"], "slow.png", { type: "image/png" })]);
    await waitFor(() => expect(screen.getByText(/slow\.png · uploading/)).toBeInTheDocument());
    expect(width).toBeDisabled();
    expect(width).toHaveValue(768);
    expect(height).toBeDisabled();
    expect(screen.getByText(EDIT_SIZE_NOTE)).toBeInTheDocument();
    within(screen.getByRole("group", { name: "アスペクト比" })).getAllByRole("radio").forEach((radio) => expect(radio).toBeDisabled());
    expect(screen.getByRole("button", { name: "Generate preview" })).toBeDisabled();

    await act(async () => { gate.reject(new Error("upload failed")); });
    await waitFor(() => expect(screen.getByText(/画像のアップロードに失敗しました。/)).toBeInTheDocument());
    expect(width).toBeDisabled();
    expect(width).toHaveValue(768);
    expect(screen.getByRole("button", { name: "Generate preview" })).toBeDisabled();

    await user.click(screen.getByRole("button", { name: "Remove inline image slow.png" }));
    await waitFor(() => expect(width).toBeEnabled());
    expect(width).toHaveValue(768);
    expect(height).toBeEnabled();
    expect(screen.queryByText(EDIT_SIZE_NOTE)).not.toBeInTheDocument();
    within(screen.getByRole("group", { name: "アスペクト比" })).getAllByRole("radio").forEach((radio) => expect(radio).toBeEnabled());

    await dropFilesAsReference(user, [new File(["slow"], "slow.png", { type: "image/png" })]);
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate preview" })).toBeEnabled());
    expect(width).toBeDisabled();
    expect(width).toHaveValue(768);
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    expect(create.mock.calls[0][0]).toMatchObject({
      inputAssetIds: ["ast_fake_upload_0001"],
      attachmentRoles: { ast_fake_upload_0001: "reference" },
      generationSettings: { width: 768, height: 1024, steps: 40, cfg: 1 },
    });
  });

  it("sends the dedicated LoRA strength 1.2 in the payload and does not leak it to another native profile", async () => {
    const user = userEvent.setup();
    const { create } = await setup();
    const modelSelect = screen.getByRole("combobox", { name: "Image Model" });
    await user.selectOptions(modelSelect, thesealpacasV2.imageModelSelectionId);
    const lora = await screen.findByRole("spinbutton", { name: "LoRA強度" });
    expect(lora).toHaveValue(0.8);
    await user.clear(lora);
    await user.type(lora, "1.2");
    await waitFor(() => expect(screen.getByRole("spinbutton", { name: "LoRA強度" })).toHaveValue(1.2));
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
    expect(create.mock.calls[0][0]).toMatchObject({
      imageModelSelectionId: thesealpacasV2.imageModelSelectionId,
      generationSettings: { lora_strength: 1.2 },
    });
    await user.selectOptions(modelSelect, noctV4.imageModelSelectionId);
    await waitFor(() => expect(screen.queryByRole("spinbutton", { name: "LoRA強度" })).not.toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(create).toHaveBeenCalledTimes(2));
    expect(create.mock.calls[1][0].imageModelSelectionId).toBe(noctV4.imageModelSelectionId);
    expect(create.mock.calls[1][0].generationSettings).not.toHaveProperty("lora_strength");
  });

  it("does not leak Diffusers alpha or generic LoRA settings into the native payload", async () => {
    const user = userEvent.setup();
    const { create } = await setup();
    const modelSelect = screen.getByRole("combobox", { name: "Image Model" });
    await user.selectOptions(modelSelect, diffusersQwen.imageModelSelectionId);
    const alpha = await screen.findByRole("checkbox", { name: "背景を透過（RGBA PNG）" });
    await user.click(alpha);
    expect(alpha).toBeChecked();

    await user.selectOptions(modelSelect, comfyApiQwen.imageModelSelectionId);
    await user.click(screen.getByRole("button", { name: "Add LoRA" }));
    await user.click(await screen.findByRole("button", { name: "Add generic/qwen21-detail.safetensors" }));
    await waitFor(() => expect(screen.getByRole("region", { name: "LoRA stack" })).toHaveTextContent("1/2"));
    await user.click(screen.getByRole("button", { name: "Close" }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "LoRA" })).not.toBeInTheDocument());

    await user.selectOptions(modelSelect, thesealpacasV2.imageModelSelectionId);
    await waitFor(() => expect(screen.getByRole("spinbutton", { name: "LoRA強度" })).toHaveValue(0.8));
    expect(screen.queryByRole("checkbox", { name: "背景を透過（RGBA PNG）" })).not.toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "LoRA stack" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Add LoRA" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    const settings = create.mock.calls[0][0].generationSettings as Record<string, unknown>;
    expect(settings).toMatchObject({ lora_strength: 0.8 });
    expect(settings).not.toHaveProperty("alpha_output");
    expect(settings).not.toHaveProperty("lora_1_id");
    expect(settings).not.toHaveProperty("lora_1_strength");
    expect(settings).not.toHaveProperty("lora_1_enabled");
  });

  it("restores the Diffusers alpha draft when switching back from native", async () => {
    // Requested contract (1793993267 item 3 / 1793998692): a Diffusers draft
    // left in place must survive a round trip through native and come back.
    const user = userEvent.setup();
    await setup();
    const modelSelect = screen.getByRole("combobox", { name: "Image Model" });
    await user.selectOptions(modelSelect, diffusersQwen.imageModelSelectionId);
    const alpha = await screen.findByRole("checkbox", { name: "背景を透過（RGBA PNG）" });
    await user.click(alpha);
    expect(alpha).toBeChecked();
    await user.selectOptions(modelSelect, thesealpacasV2.imageModelSelectionId);
    await waitFor(() => expect(screen.getByRole("spinbutton", { name: "LoRA強度" })).toHaveValue(0.8));
    expect(screen.queryByRole("checkbox", { name: "背景を透過（RGBA PNG）" })).not.toBeInTheDocument();
    await user.selectOptions(modelSelect, diffusersQwen.imageModelSelectionId);
    const alphaBack = await screen.findByRole("checkbox", { name: "背景を透過（RGBA PNG）" });
    expect(alphaBack).toBeChecked();
  });

  it("restores the generic LoRA draft when switching back from native", async () => {
    // Requested contract (1793993267 item 3 / 1793998692): a generic LoRA
    // draft left in place must survive a round trip through native.
    const user = userEvent.setup();
    await setup();
    const modelSelect = screen.getByRole("combobox", { name: "Image Model" });
    await user.selectOptions(modelSelect, comfyApiQwen.imageModelSelectionId);
    await user.click(screen.getByRole("button", { name: "Add LoRA" }));
    await user.click(await screen.findByRole("button", { name: "Add generic/qwen21-detail.safetensors" }));
    await waitFor(() => expect(screen.getByRole("region", { name: "LoRA stack" })).toHaveTextContent("1/2"));
    await user.click(screen.getByRole("button", { name: "Close" }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "LoRA" })).not.toBeInTheDocument());
    await user.selectOptions(modelSelect, thesealpacasV2.imageModelSelectionId);
    await waitFor(() => expect(screen.getByRole("spinbutton", { name: "LoRA強度" })).toHaveValue(0.8));
    expect(screen.queryByRole("region", { name: "LoRA stack" })).not.toBeInTheDocument();
    await user.selectOptions(modelSelect, comfyApiQwen.imageModelSelectionId);
    await waitFor(() => expect(screen.getByRole("region", { name: "LoRA stack" })).toHaveTextContent("1/2"));
  });

  it("does not apply native edit rules to Diffusers Qwen or to a non-local comfy selection", async () => {
    const user = userEvent.setup();
    const { assets, referencePickerRef } = await setup();
    const modelSelect = screen.getByRole("combobox", { name: "Image Model" });
    await user.selectOptions(modelSelect, diffusersQwen.imageModelSelectionId);
    const width = screen.getByRole("spinbutton", { name: "幅" });
    const height = screen.getByRole("spinbutton", { name: "高さ" });
    act(() => referencePickerRef.current?.(assets[0].assetId, "reference"));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate preview" })).toBeEnabled());
    expect(width).toBeEnabled();
    expect(height).toBeEnabled();
    expect(screen.queryByText(EDIT_SIZE_NOTE)).not.toBeInTheDocument();
    const alpha = screen.getByRole("checkbox", { name: "背景を透過（RGBA PNG）" });
    expect(alpha).toBeEnabled();
    await user.clear(width);
    await user.type(width, "512");
    await waitFor(() => expect(width).toHaveValue(512));

    await user.selectOptions(modelSelect, comfyApiQwen.imageModelSelectionId);
    await waitFor(() => expect(screen.getByRole("spinbutton", { name: "幅" })).toBeEnabled());
    expect(screen.getByRole("spinbutton", { name: "高さ" })).toBeEnabled();
    expect(screen.queryByText(EDIT_SIZE_NOTE)).not.toBeInTheDocument();
    expect(screen.getByRole("region", { name: "LoRA stack" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Add LoRA" })).toBeEnabled();
  });
});

describe("Qwen-Image-2.1 Comfy draft memory", () => {
  it("restores the dedicated LoRA strength after a round trip through Noct", async () => {
    const user = userEvent.setup();
    await setup();
    const modelSelect = screen.getByRole("combobox", { name: "Image Model" });
    await user.selectOptions(modelSelect, thesealpacasV2.imageModelSelectionId);
    const lora = await screen.findByRole("spinbutton", { name: "LoRA強度" });
    expect(lora).toHaveValue(0.8);
    await user.clear(lora);
    await user.type(lora, "1.2");
    await waitFor(() => expect(screen.getByRole("spinbutton", { name: "LoRA強度" })).toHaveValue(1.2));
    await user.selectOptions(modelSelect, noctV4.imageModelSelectionId);
    await expectProfileValues(1024, 1536, 25, 3);
    expect(screen.queryByRole("spinbutton", { name: "LoRA強度" })).not.toBeInTheDocument();
    await user.selectOptions(modelSelect, thesealpacasV2.imageModelSelectionId);
    await waitFor(() => expect(screen.getByRole("spinbutton", { name: "LoRA強度" })).toHaveValue(1.2));
  });

  it("applies catalog defaults on the first visit to a model and restores the edited draft on return", async () => {
    const user = userEvent.setup();
    await setup();
    const modelSelect = screen.getByRole("combobox", { name: "Image Model" });
    const steps = screen.getByRole("spinbutton", { name: "Steps" });
    await user.clear(steps);
    await user.type(steps, "33");
    await waitFor(() => expect(screen.getByRole("spinbutton", { name: "Steps" })).toHaveValue(33));
    await user.selectOptions(modelSelect, noctAnimeV1.imageModelSelectionId);
    await expectProfileValues(1024, 1536, 25, 3);
    await user.selectOptions(modelSelect, normal.imageModelSelectionId);
    await waitFor(() => expect(screen.getByRole("spinbutton", { name: "Steps" })).toHaveValue(33));
    expect(screen.getByRole("spinbutton", { name: "CFG" })).toHaveValue(1);
    expect(screen.getByRole("spinbutton", { name: "幅" })).toHaveValue(1024);
    expect(screen.getByRole("spinbutton", { name: "高さ" })).toHaveValue(1024);
  });

  it("carries the generic LoRA stack to an unvisited model of the same family", async () => {
    const user = userEvent.setup();
    await setup({ selections: [normal, noctV4, noctAnimeV1, thesealpacasV2, diffusersQwen, comfyApiQwen, comfyApiQwenTwin] });
    const modelSelect = screen.getByRole("combobox", { name: "Image Model" });
    await user.selectOptions(modelSelect, comfyApiQwen.imageModelSelectionId);
    await user.click(screen.getByRole("button", { name: "Add LoRA" }));
    await user.click(await screen.findByRole("button", { name: "Add generic/qwen21-detail.safetensors" }));
    await waitFor(() => expect(screen.getByRole("region", { name: "LoRA stack" })).toHaveTextContent("1/2"));
    await user.click(screen.getByRole("button", { name: "Close" }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "LoRA" })).not.toBeInTheDocument());
    await user.selectOptions(modelSelect, comfyApiQwenTwin.imageModelSelectionId);
    await waitFor(() => expect(screen.getByRole("region", { name: "LoRA stack" })).toHaveTextContent("1/2"));
  });

  it("drops a carried LoRA the destination model does not allow", async () => {
    const user = userEvent.setup();
    await setup({ selections: [normal, noctV4, noctAnimeV1, thesealpacasV2, diffusersQwen, comfyApiQwen, comfyApiQwenOther] });
    const modelSelect = screen.getByRole("combobox", { name: "Image Model" });
    await user.selectOptions(modelSelect, comfyApiQwen.imageModelSelectionId);
    await user.click(screen.getByRole("button", { name: "Add LoRA" }));
    await user.click(await screen.findByRole("button", { name: "Add generic/qwen21-detail.safetensors" }));
    await waitFor(() => expect(screen.getByRole("region", { name: "LoRA stack" })).toHaveTextContent("1/2"));
    await user.click(screen.getByRole("button", { name: "Close" }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "LoRA" })).not.toBeInTheDocument());
    await user.selectOptions(modelSelect, comfyApiQwenOther.imageModelSelectionId);
    await waitFor(() => expect(screen.getByRole("region", { name: "LoRA stack" })).toHaveTextContent("0/2"));
  });

  it("clears the per-model draft memory when the Project changes", async () => {
    const user = userEvent.setup();
    const { rerenderArtifact } = await setup({ artifact: projectArtifact("pdr_qwen21_project_a") });
    const modelSelect = screen.getByRole("combobox", { name: "Image Model" });
    await user.selectOptions(modelSelect, thesealpacasV2.imageModelSelectionId);
    const lora = await screen.findByRole("spinbutton", { name: "LoRA強度" });
    expect(lora).toHaveValue(0.8);
    await user.clear(lora);
    await user.type(lora, "1.2");
    await waitFor(() => expect(screen.getByRole("spinbutton", { name: "LoRA強度" })).toHaveValue(1.2));
    await user.selectOptions(modelSelect, normal.imageModelSelectionId);
    await expectProfileValues(1024, 1024, 40, 1);
    rerenderArtifact(projectArtifact("pdr_qwen21_project_b"));
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Image Model" })).toHaveValue(normal.imageModelSelectionId));
    await user.selectOptions(screen.getByRole("combobox", { name: "Image Model" }), thesealpacasV2.imageModelSelectionId);
    await waitFor(() => expect(screen.getByRole("spinbutton", { name: "LoRA強度" })).toHaveValue(0.8));
  });

  it("keeps the PH3 draft on a round trip through another model", async () => {
    const user = userEvent.setup();
    await setup({ selections: [ph3Selection, normal, noctV4], defaultSelectionId: ph3Selection.imageModelSelectionId });
    const upsampling = await screen.findByRole("checkbox", { name: "プロンプト拡張" });
    expect(upsampling).toBeChecked();
    await user.click(upsampling);
    expect(upsampling).not.toBeChecked();
    fireEvent.change(screen.getByRole("spinbutton", { name: "幅" }), { target: { value: "1024" } });
    await waitFor(() => expect(screen.getByRole("spinbutton", { name: "幅" })).toHaveValue(1024));
    const modelSelect = screen.getByRole("combobox", { name: "Image Model" });
    await user.selectOptions(modelSelect, normal.imageModelSelectionId);
    await expectProfileValues(1024, 1024, 40, 1);
    await user.selectOptions(modelSelect, ph3Selection.imageModelSelectionId);
    await waitFor(() => expect(screen.getByRole("checkbox", { name: "プロンプト拡張" })).not.toBeChecked());
    expect(screen.getByRole("spinbutton", { name: "幅" })).toHaveValue(1024);
    expect(screen.getByRole("spinbutton", { name: "高さ" })).toHaveValue(2048);
  });
});

it("restores an explicitly empty generic LoRA draft instead of carrying another model's stack", async () => {
  const user = userEvent.setup();
  const { create } = await setup({ selections: [normal, comfyApiQwen, comfyApiQwenTwin] });
  const modelSelect = screen.getByRole("combobox", { name: "Image Model" });
  await user.selectOptions(modelSelect, comfyApiQwen.imageModelSelectionId);
  await waitFor(() => expect(screen.getByRole("region", { name: "LoRA stack" })).toHaveTextContent("0/2"));
  await user.selectOptions(modelSelect, comfyApiQwenTwin.imageModelSelectionId);
  await waitFor(() => expect(screen.getByRole("region", { name: "LoRA stack" })).toHaveTextContent("0/2"));
  await user.click(screen.getByRole("button", { name: "Add LoRA" }));
  await user.click(await screen.findByRole("button", { name: "Add generic/qwen21-detail.safetensors" }));
  await user.click(screen.getByRole("button", { name: "Close" }));
  await waitFor(() => expect(screen.getByRole("region", { name: "LoRA stack" })).toHaveTextContent("1/2"));
  await user.selectOptions(modelSelect, comfyApiQwen.imageModelSelectionId);
  await waitFor(() => expect(screen.getByRole("region", { name: "LoRA stack" })).toHaveTextContent("0/2"));
  await user.click(screen.getByRole("button", { name: "Generate preview" }));
  await waitFor(() => expect(create).toHaveBeenCalledOnce());
  expect(create.mock.calls[0][0].generationSettings).not.toHaveProperty("lora_1_id");
});
