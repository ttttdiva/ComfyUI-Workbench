import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ImageGenerationComposer } from "./ImageGenerationComposer";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import { createFakeVariationProgramApiClient } from "./api/variationProgramClient";
import type { AssistantArtifact } from "./api/assistantEditingTypes";
import type { CreationArtifact } from "./api/creationArtifactsClient";
import type { LibraryAsset } from "./api/coreTypes";
import type { ImageFixedRecipe, ImageModelSelection } from "./api/imageGenerationTypes";
import type { PromptComponent } from "./api/variationProgramTypes";

const ANYANGLE_PROMPT = "Change the camera angle from <image2> to <image1>.";

const fixedRecipe: ImageFixedRecipe = {
  recipeId: "anyangle_camera_transfer",
  prompt: ANYANGLE_PROMPT,
  promptEditable: false,
  inputSlots: [
    {
      role: "camera_guide",
      label: "Camera guide",
      description: "目的のカメラ角度 / Blender / Tripo / Gaussian Splat / 3D render",
      imageNumber: 1,
      required: true,
      minItems: 1,
      maxItems: 1,
    },
    {
      role: "source_image",
      label: "Original image",
      description: "キャラクター・衣装・画風・背景を維持する元画像",
      imageNumber: 2,
      required: true,
      minItems: 1,
      maxItems: 1,
    },
  ],
  fixedParameters: { loraStrength: 1, scale: 3 },
  notices: ["Local / no external API"],
};

const anyAngle: ImageModelSelection = {
  imageModelSelectionId: "ims_anyangle_test",
  label: "Custom AnyAngle Label",
  executorKind: "remote_image",
  transport: "local",
  providerFamily: "qwen",
  available: true,
  issues: [],
  maxReferenceAssets: 2,
  maxInputAssets: 2,
  requiresMeteredConfirmation: false,
  genericReferenceRequiresMeteredConfirmation: false,
  supportedAttachmentRoles: ["camera_guide", "source_image"],
  controls: [
    { id: "width", label: "幅", type: "number", defaultValue: 1024, min: 256, max: 2048, step: 32 },
    { id: "height", label: "高さ", type: "number", defaultValue: 1024, min: 256, max: 2048, step: 32 },
    { id: "steps", label: "Steps", type: "number", defaultValue: 20 },
  ],
  defaults: { width: 1024, height: 1024, steps: 20 },
  structuredCapabilities: {
    multiCharacter: false,
    maxCharacterPrompts: 0,
    characterPositioning: false,
    perCharacterNegativePrompt: false,
    imageToImage: false,
    inpaintMode: "unsupported",
    vibeTransfer: false,
    maxVibes: 0,
    alphaOutput: false,
  },
  fixedRecipe,
  loraOptions: [{ adapterId: "wad_anyangle01", label: "AnyAngle LoRA" }],
  maxLoras: 1,
};

const plainQwen: ImageModelSelection = {
  imageModelSelectionId: "ims_qwen_plain_test",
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
  structuredCapabilities: {
    multiCharacter: false,
    maxCharacterPrompts: 0,
    characterPositioning: false,
    perCharacterNegativePrompt: false,
    imageToImage: false,
    inpaintMode: "unsupported",
    vibeTransfer: false,
    maxVibes: 0,
    alphaOutput: true,
  },
};

const semanticQwen: ImageModelSelection = {
  ...plainQwen,
  imageModelSelectionId: "ims_qwen_semantic_test",
  label: "Qwen semantic test",
  maxReferenceAssets: 9,
  maxInputAssets: 10,
  supportedAttachmentRoles: ["reference", "image-to-image"],
  structuredCapabilities: {
    multiCharacter: false,
    maxCharacterPrompts: 0,
    characterPositioning: false,
    perCharacterNegativePrompt: false,
    imageToImage: true,
    inpaintMode: "unsupported",
    vibeTransfer: false,
    maxVibes: 0,
    alphaOutput: true,
  },
};

const assistantArtifactWithExtraRefs: AssistantArtifact = {
  artifactId: "pdr_anyangle_assistant",
  workspaceId: "wsp_anyangle",
  projectId: "prj_anyangle",
  media: "image",
  currentRevisionId: "prv_anyangle_assistant_1",
  currentRevisionChecksum: "d".repeat(64),
  currentRevision: {
    revisionId: "prv_anyangle_assistant_1",
    artifactId: "pdr_anyangle_assistant",
    workspaceId: "wsp_anyangle",
    projectId: "prj_anyangle",
    media: "image",
    canonicalPrompt: {
      media: "image",
      positive: "keep me when switching models",
      negative: "",
      subject: "",
      composition: "",
      lighting: "",
      constraints: [],
    },
    references: [
      { reference_id: "ast_camera_guide_1", checksum: "a".repeat(64), role: "reference", source_type: "asset" },
      { reference_id: "ast_source_image_1", checksum: "b".repeat(64), role: "reference", source_type: "asset" },
      { reference_id: "ast_extra_ref_1", checksum: "c".repeat(64), role: "reference", source_type: "asset" },
    ],
    settings: {},
    revision: 1,
    source: "assistant",
    checksum: "d".repeat(64),
    createdAt: "2026-01-01T00:00:00Z",
  },
  revisions: [],
  references: [
    { reference_id: "ast_camera_guide_1", checksum: "a".repeat(64), role: "reference", source_type: "asset" },
    { reference_id: "ast_source_image_1", checksum: "b".repeat(64), role: "reference", source_type: "asset" },
    { reference_id: "ast_extra_ref_1", checksum: "c".repeat(64), role: "reference", source_type: "asset" },
  ],
  settings: {},
  outputIds: [],
  createdAt: "2026-01-01T00:00:00Z",
};

const pendingFragment: PromptComponent = {
  componentId: "fragment-anyangle-draft",
  componentKind: "fragment",
  namespacePath: "snippets/test/warm_light",
  status: "active",
  latestRevisionId: "fragment-revision-anyangle",
  latestRevision: {
    componentRevisionId: "fragment-revision-anyangle",
    componentId: "fragment-anyangle-draft",
    revision: 1,
    label: "Warm light fragment",
    templateSource: "should stay server-owned",
    positiveSegments: [],
    negativeTemplateSource: "",
    parameters: {},
    exports: {},
    compatibility: { provides: [], requiresAll: [], requiresAny: [], excludes: [] },
    metadata: {},
    baseWeight: 1,
    qualityScore: 1,
    checksum: "checksum-fragment",
    immutable: true,
    createdAt: "2026-01-01T00:00:00Z",
  },
  createdAt: "2026-01-01T00:00:00Z",
  updatedAt: "2026-01-01T00:00:00Z",
};

const projectArtifact: CreationArtifact = {
  id: "pdr_anyangle_project",
  media: "image",
  label: "AnyAngle draft project",
  prompt: "project owned prompt that must not pin",
  negative: "project negative",
  status: "edited",
  revisionId: "prv_anyangle_1",
  revisionChecksum: "a".repeat(64),
  revision: 1,
  references: [],
  settings: { image_model_selection_id: anyAngle.imageModelSelectionId },
  outputIds: [],
  outputCount: 0,
  createdAt: "2026-01-01T00:00:00Z",
  updatedAt: "2026-01-01T00:00:00Z",
};

async function setup(options?: {
  label?: string;
  selections?: ImageModelSelection[];
  prompt?: string;
  defaultSelectionId?: string;
  mediaFirst?: boolean;
  activeCreationArtifact?: CreationArtifact;
  onCreationArtifactSave?: (artifact: CreationArtifact, prompt: string) => Promise<CreationArtifact>;
  primaryGenerateRef?: { current?: () => void | Promise<void> };
  pendingPromptComponent?: PromptComponent;
  onPromptComponentConsumed?: () => void;
  variationProgramApiClient?: ReturnType<typeof createFakeVariationProgramApiClient>;
  assistantArtifact?: AssistantArtifact;
  waitForAnyAngle?: boolean;
}) {
  const selection = { ...anyAngle, label: options?.label ?? anyAngle.label };
  const selections = options?.selections ?? [selection, plainQwen];
  const defaultSelectionId = options?.defaultSelectionId ?? selection.imageModelSelectionId;
  const api = createFakeImageGenerationApiClient();
  const catalog = await api.getImageGenerationCatalog!();
  api.getImageGenerationCatalog = vi.fn().mockResolvedValue({
    ...catalog,
    selections,
    defaults: { image_model_selection_id: defaultSelectionId },
    providerDefaults: { qwen: defaultSelectionId },
  });
  const capabilities = await api.getCapabilities();
  vi.spyOn(api, "getCapabilities").mockResolvedValue({ ...capabilities, configured: false, available: false });
  const create = vi.spyOn(api, "createGeneration");
  const onJobCreated = vi.fn();
  const onOpenLibrary = vi.fn();
  const referencePickerRef: { current?: (assetId?: string, role?: string) => void } = {};
  const setPrompt = vi.fn();
  const assets: LibraryAsset[] = [
    { assetId: "ast_camera_guide_1", label: "Camera A", mediaType: "picture", mimeType: "image/png", state: "ready", checksum: "a".repeat(64), contentUrl: "/api/v1/assets/ast_camera_guide_1/content" },
    { assetId: "ast_source_image_1", label: "Source B", mediaType: "picture", mimeType: "image/png", state: "ready", checksum: "b".repeat(64), contentUrl: "/api/v1/assets/ast_source_image_1/content" },
    { assetId: "ast_extra_ref_1", label: "Extra C", mediaType: "picture", mimeType: "image/png", state: "ready", checksum: "c".repeat(64), contentUrl: "/api/v1/assets/ast_extra_ref_1/content" },
  ];
  render(
    <ImageGenerationComposer
      apiClient={api}
      assets={assets}
      prompt={options?.prompt ?? "keep me when switching models"}
      setPrompt={setPrompt}
      onJobCreated={onJobCreated}
      onOpenLibrary={onOpenLibrary}
      referencePickerRef={referencePickerRef}
      mediaFirst={options?.mediaFirst}
      activeCreationArtifact={options?.activeCreationArtifact}
      onCreationArtifactSave={options?.onCreationArtifactSave}
      primaryGenerateRef={options?.primaryGenerateRef}
      pendingPromptComponent={options?.pendingPromptComponent}
      onPromptComponentConsumed={options?.onPromptComponentConsumed}
      variationProgramApiClient={options?.variationProgramApiClient}
      assistantArtifact={options?.assistantArtifact}
    />,
  );
  if (options?.waitForAnyAngle !== false && defaultSelectionId === selection.imageModelSelectionId) {
    await screen.findByRole("group", { name: "AnyAngle camera transfer" });
  }
  return { api, create, assets, onJobCreated, onOpenLibrary, referencePickerRef, setPrompt, selections };
}

describe("AnyAngle fixed recipe UI", () => {
  it("activates from catalog fixedRecipe only, even when the model label changes", async () => {
    const user = userEvent.setup();
    await setup({ label: "Totally Unrelated Marketing Name" });
    expect(screen.getByText("Camera guide")).toBeInTheDocument();
    expect(screen.getByText("Original image")).toBeInTheDocument();
    expect(screen.queryByRole("dialog", { name: /^(画像|Image)の説明$/ })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /^(画像|Image)の説明$/ }));
    expect(screen.getByRole("dialog", { name: /^(画像|Image)の説明$/ })).toHaveTextContent(/AnyAngle(?:の固定指示は編集できません。生成前に各画像欄をライブラリまたはアップロードで埋めてください。| camera transfer keeps the fixed instruction read-only. Fill each named Image slot from Library or upload before generating.)/);
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog", { name: /^(画像|Image)の説明$/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("dialog", { name: "Camera guideの説明" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Camera guideの説明" }));
    expect(screen.getByRole("dialog", { name: "Camera guideの説明" })).toHaveTextContent("目的のカメラ角度 / Blender / Tripo / Gaussian Splat / 3D render");
    await user.keyboard("{Escape}");
    await user.click(screen.getByRole("button", { name: "Original imageの説明" }));
    expect(screen.getByRole("dialog", { name: "Original imageの説明" })).toHaveTextContent("キャラクター・衣装・画風・背景を維持する元画像");
    expect(screen.getByLabelText("Image 1")).toHaveTextContent("Image 1");
    expect(screen.getByLabelText("Image 2")).toHaveTextContent("Image 2");
    expect(screen.getByLabelText("Fixed recipe prompt card")).toHaveTextContent(ANYANGLE_PROMPT);
    expect(screen.getByText("固定指示")).toBeInTheDocument();
    expect(screen.queryByRole("textbox", { name: "Prompt" })).not.toBeInTheDocument();
    expect(screen.queryByRole("textbox", { name: "Positive Prompt" })).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Negative prompt")).not.toBeInTheDocument();
    expect(screen.queryByText("Prompt Tools / Presets")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Add LoRA" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Browse LoRA" })).not.toBeInTheDocument();
    expect(screen.getByText("AnyAngle LoRA")).toBeInTheDocument();
    expect(screen.getByText(/Strength 1\.0 · locked/)).toBeInTheDocument();
    expect(screen.getByText(/CFG 3\.0 · locked/)).toBeInTheDocument();
    expect(screen.queryByRole("checkbox", { name: /背景を透過/ })).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/Image role/i)).not.toBeInTheDocument();
  });

  it("keeps Generate disabled until both slots are filled, then submits canonical roles and fixed prompt", async () => {
    const user = userEvent.setup();
    const { create, assets, referencePickerRef } = await setup();
    const generate = screen.getByRole("button", { name: "Generate preview" });
    expect(generate).toBeDisabled();
    expect(screen.getByRole("alert")).toHaveTextContent(/Camera guide|Original image/);

    act(() => referencePickerRef.current?.(assets[0].assetId, "camera_guide"));
    await waitFor(() => expect(screen.getByText("Camera A")).toBeInTheDocument());
    expect(generate).toBeDisabled();
    expect(screen.getByRole("alert")).toHaveTextContent("Original image");

    act(() => referencePickerRef.current?.(assets[1].assetId, "source_image"));
    await waitFor(() => expect(generate).toBeEnabled());

    await user.click(generate);
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    const payload = create.mock.calls[0][0];
    expect(payload.prompt).toBe(ANYANGLE_PROMPT);
    expect(payload.inputAssetIds).toEqual([assets[0].assetId, assets[1].assetId]);
    expect(payload.attachmentRoles).toEqual({
      [assets[0].assetId]: "camera_guide",
      [assets[1].assetId]: "source_image",
    });
    expect(payload).not.toHaveProperty("negativePrompt");
    expect(payload).not.toHaveProperty("presetIds");
    expect(payload).not.toHaveProperty("promptFragments");
    expect(payload).not.toHaveProperty("imageSemantics");
    expect(payload.generationSettings).not.toHaveProperty("alpha_output");
    expect(payload.generationSettings).not.toHaveProperty("scale");
  });

  it("supports Swap, Clear, Replace, and rejects duplicate assets across slots", async () => {
    const user = userEvent.setup();
    const { create, assets, referencePickerRef } = await setup();
    act(() => referencePickerRef.current?.(assets[0].assetId, "camera_guide"));
    act(() => referencePickerRef.current?.(assets[1].assetId, "source_image"));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate preview" })).toBeEnabled());

    await user.click(screen.getByRole("button", { name: "Swap fixed recipe images" }));
    await user.click(screen.getByRole("button", { name: "Generate preview" }));
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    expect(create.mock.calls[0][0].inputAssetIds).toEqual([assets[1].assetId, assets[0].assetId]);
    expect(create.mock.calls[0][0].attachmentRoles).toEqual({
      [assets[1].assetId]: "camera_guide",
      [assets[0].assetId]: "source_image",
    });

    await user.click(screen.getByRole("button", { name: "Clear Camera guide" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate preview" })).toBeDisabled());
    expect(screen.getByRole("alert")).toHaveTextContent("Camera guide");

    // After swap + clear camera, source still holds assets[0]. Refill camera with assets[1].
    act(() => referencePickerRef.current?.(assets[1].assetId, "camera_guide"));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate preview" })).toBeEnabled());
    act(() => referencePickerRef.current?.(assets[0].assetId, "camera_guide"));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/same image/i));
  });

  it("preserves the ordinary prompt draft when leaving AnyAngle for normal Qwen", async () => {
    const user = userEvent.setup();
    await setup({ prompt: "ordinary draft prompt", selections: [anyAngle, plainQwen] });
    expect(screen.getByLabelText("Fixed recipe prompt card")).toHaveTextContent(ANYANGLE_PROMPT);
    await user.selectOptions(screen.getByLabelText(/^(画像モデル|Image Model)$/), plainQwen.imageModelSelectionId);
    await screen.findByRole("checkbox", { name: "背景を透過（RGBA PNG）" });
    expect(screen.queryByLabelText("Fixed recipe prompt card")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Prompt")).toHaveValue("ordinary draft prompt");
    expect(screen.getByRole("note")).toHaveTextContent("商用利用には別途ライセンス");
    expect(document.querySelector('input[type="file"][multiple]')).not.toBeNull();
    expect(screen.queryByRole("group", { name: "AnyAngle camera transfer" })).not.toBeInTheDocument();
  });

  it("keeps slot actions keyboard reachable and avoids horizontal overflow at mobile width", async () => {
    Object.defineProperty(window, "innerWidth", { configurable: true, value: 360 });
    fireEvent(window, new Event("resize"));
    await setup();
    const transfer = screen.getByRole("group", { name: "AnyAngle camera transfer" });
    expect(transfer.scrollWidth).toBeLessThanOrEqual(transfer.clientWidth + 1);
    const library = screen.getByRole("button", { name: "Select Camera guide from Library" });
    library.focus();
    expect(library).toHaveFocus();
    expect(library.getAttribute("aria-label")).toBe("Select Camera guide from Library");
    const swap = screen.getByRole("button", { name: "Swap fixed recipe images" });
    expect(swap.getAttribute("aria-label")).toBe("Swap fixed recipe images");
    expect(swap.tabIndex).not.toBe(-1);
  });

  it("allows inline upload into a fixed slot", async () => {
    await setup();
    const upload = screen.getByLabelText("Upload Camera guide");
    const fileInput = upload.querySelector('input[type="file"]') as HTMLInputElement;
    expect(fileInput).not.toBeNull();
    const file = new File(["camera"], "camera-guide.png", { type: "image/png" });
    fireEvent.change(fileInput, { target: { files: [file] } });
    await waitFor(() => expect(screen.getByText("camera-guide.png")).toBeInTheDocument());
    expect(screen.getByRole("button", { name: "Generate preview" })).toBeDisabled();
  });

  it("does not pin or save Project ownership while generating a fixed recipe with an active CreationArtifact", async () => {
    const onCreationArtifactSave = vi.fn(async (value: CreationArtifact) => value);
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const { create, assets, referencePickerRef } = await setup({
      mediaFirst: true,
      activeCreationArtifact: projectArtifact,
      onCreationArtifactSave,
      primaryGenerateRef,
    });

    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled());
    act(() => referencePickerRef.current?.(assets[0].assetId, "camera_guide"));
    act(() => referencePickerRef.current?.(assets[1].assetId, "source_image"));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());

    await act(async () => {
      await primaryGenerateRef.current?.();
    });
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    const payload = create.mock.calls[0][0];
    expect(payload.prompt).toBe(ANYANGLE_PROMPT);
    expect(payload.inputAssetIds).toEqual([assets[0].assetId, assets[1].assetId]);
    expect(payload.attachmentRoles).toEqual({
      [assets[0].assetId]: "camera_guide",
      [assets[1].assetId]: "source_image",
    });
    expect(payload).not.toHaveProperty("creationArtifactPin");
    expect(onCreationArtifactSave).not.toHaveBeenCalled();
  });

  it("ignores hidden ordinary references for AnyAngle readiness and restores them on normal Qwen", async () => {
    const user = userEvent.setup();
    const { create, assets, referencePickerRef } = await setup({
      selections: [plainQwen, anyAngle],
      defaultSelectionId: plainQwen.imageModelSelectionId,
      waitForAnyAngle: false,
    });

    await screen.findByRole("checkbox", { name: "背景を透過（RGBA PNG）" });
    act(() => referencePickerRef.current?.(assets[2].assetId, "reference"));
    await waitFor(() => expect(screen.getAllByText("Extra C").length).toBeGreaterThan(0));

    await user.selectOptions(screen.getByLabelText(/^(画像モデル|Image Model)$/), anyAngle.imageModelSelectionId);
    await screen.findByRole("group", { name: "AnyAngle camera transfer" });
    act(() => referencePickerRef.current?.(assets[0].assetId, "camera_guide"));
    act(() => referencePickerRef.current?.(assets[1].assetId, "source_image"));
    const generate = screen.getByRole("button", { name: "Generate preview" });
    await waitFor(() => expect(generate).toBeEnabled());

    await user.click(generate);
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    expect(create.mock.calls[0][0].inputAssetIds).toEqual([assets[0].assetId, assets[1].assetId]);
    expect(create.mock.calls[0][0].inputAssetIds).not.toContain(assets[2].assetId);

    await user.selectOptions(screen.getByLabelText(/^(画像モデル|Image Model)$/), plainQwen.imageModelSelectionId);
    await screen.findByRole("checkbox", { name: "背景を透過（RGBA PNG）" });
    expect(screen.getAllByText("Extra C").length).toBeGreaterThan(0);
  });

  it("ignores hidden structured semantics while a fixed recipe is active", async () => {
    const user = userEvent.setup();
    const { create, assets, referencePickerRef } = await setup({
      selections: [semanticQwen, anyAngle],
      defaultSelectionId: semanticQwen.imageModelSelectionId,
      waitForAnyAngle: false,
    });

    await screen.findByRole("checkbox", { name: "背景を透過（RGBA PNG）" });
    act(() => referencePickerRef.current?.(assets[2].assetId, "image-to-image"));

    await user.selectOptions(screen.getByLabelText(/^(画像モデル|Image Model)$/), anyAngle.imageModelSelectionId);
    await screen.findByRole("group", { name: "AnyAngle camera transfer" });
    act(() => referencePickerRef.current?.(assets[0].assetId, "camera_guide"));
    act(() => referencePickerRef.current?.(assets[1].assetId, "source_image"));
    const generate = screen.getByRole("button", { name: "Generate preview" });
    await waitFor(() => expect(generate).toBeEnabled());

    await user.click(generate);
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    const payload = create.mock.calls[0][0];
    expect(payload.inputAssetIds).toEqual([assets[0].assetId, assets[1].assetId]);
    expect(payload).not.toHaveProperty("imageSemantics");
  });

  it("ignores Assistant-pinned references for fixed-recipe capacity", async () => {
    const user = userEvent.setup();
    const { create, assets, referencePickerRef } = await setup({
      assistantArtifact: assistantArtifactWithExtraRefs,
    });

    act(() => referencePickerRef.current?.(assets[0].assetId, "camera_guide"));
    act(() => referencePickerRef.current?.(assets[1].assetId, "source_image"));
    const generate = screen.getByRole("button", { name: "Generate preview" });
    await waitFor(() => expect(generate).toBeEnabled());

    await user.click(generate);
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    const payload = create.mock.calls[0][0];
    expect(payload.inputAssetIds).toEqual([assets[0].assetId, assets[1].assetId]);
    expect(payload).not.toHaveProperty("assistantArtifactId");
    expect(payload).not.toHaveProperty("assistantRevisionId");
  });

  it("ignores leftover Direct Compose draft during AnyAngle Generate and restores it on normal Qwen", async () => {
    const user = userEvent.setup();
    const variationProgramApiClient = createFakeVariationProgramApiClient();
    const createPreview = vi.spyOn(variationProgramApiClient, "createPreview");
    const submitPreview = vi.spyOn(variationProgramApiClient, "submitPreview");
    const onPromptComponentConsumed = vi.fn();
    const { create, assets, referencePickerRef } = await setup({
      prompt: "ordinary draft prompt",
      selections: [plainQwen, anyAngle],
      defaultSelectionId: plainQwen.imageModelSelectionId,
      pendingPromptComponent: pendingFragment,
      onPromptComponentConsumed,
      variationProgramApiClient,
      waitForAnyAngle: false,
    });

    await screen.findByRole("checkbox", { name: "背景を透過（RGBA PNG）" });
    await waitFor(() => expect(onPromptComponentConsumed).toHaveBeenCalled());
    await screen.findByRole("button", { name: "Remove Snippet: Warm light fragment" });

    await user.selectOptions(screen.getByLabelText(/^(画像モデル|Image Model)$/), anyAngle.imageModelSelectionId);
    await screen.findByRole("group", { name: "AnyAngle camera transfer" });

    act(() => referencePickerRef.current?.(assets[0].assetId, "camera_guide"));
    act(() => referencePickerRef.current?.(assets[1].assetId, "source_image"));
    const generate = screen.getByRole("button", { name: "Generate preview" });
    await waitFor(() => expect(generate).toBeEnabled());

    await user.click(generate);
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    expect(createPreview).not.toHaveBeenCalled();
    expect(submitPreview).not.toHaveBeenCalled();
    const payload = create.mock.calls[0][0];
    expect(payload.prompt).toBe(ANYANGLE_PROMPT);
    expect(payload.inputAssetIds).toEqual([assets[0].assetId, assets[1].assetId]);
    expect(payload.attachmentRoles).toEqual({
      [assets[0].assetId]: "camera_guide",
      [assets[1].assetId]: "source_image",
    });
    expect(payload).not.toHaveProperty("presetIds");
    expect(payload).not.toHaveProperty("promptFragments");
    expect(payload).not.toHaveProperty("imageSemantics");

    await user.selectOptions(screen.getByLabelText(/^(画像モデル|Image Model)$/), plainQwen.imageModelSelectionId);
    await screen.findByRole("checkbox", { name: "背景を透過（RGBA PNG）" });
    expect(screen.getByLabelText("Prompt")).toHaveValue("ordinary draft prompt");
    expect(screen.getByRole("button", { name: "Remove Snippet: Warm light fragment" })).toBeInTheDocument();
  });
});
