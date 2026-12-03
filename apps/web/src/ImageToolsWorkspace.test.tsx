import { forwardRef, useImperativeHandle, useEffect } from "react";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { GalleryMediaItem } from "./Gallery";
import type { ImageGenerationApiClient, ImageGenerationCatalog, ImageModelSelection } from "./api/imageGenerationTypes";
import { createFakeImageToolsApiClient } from "./api/imageToolsClient";

const maskEditorState = vi.hoisted(() => ({
  disabled: false,
  lastProps: null as null | {
    onAiSelectMask?: () => Promise<Blob | undefined>;
    aiActionLabel?: string;
    aiSelectDisabled?: boolean;
  },
}));

vi.mock("./components/ImageMaskEditor", () => ({
  ImageMaskEditor: forwardRef((props: {
    onChange?: (dirty: boolean) => void;
    disabled?: boolean;
    onAiSelectMask?: () => Promise<Blob | undefined>;
    aiActionLabel?: string;
    aiSelectDisabled?: boolean;
  }, ref) => {
    maskEditorState.disabled = Boolean(props.disabled);
    maskEditorState.lastProps = {
      onAiSelectMask: props.onAiSelectMask,
      aiActionLabel: props.aiActionLabel,
      aiSelectDisabled: props.aiSelectDisabled,
    };
    // Mirrors the real editor: an export that finishes after the editor was
    // disabled is fenced and rejected.
    useImperativeHandle(ref, () => ({
      exportPNG: async () => {
        await new Promise((resolve) => setTimeout(resolve, 0));
        if (maskEditorState.disabled) throw new Error("Mask editor is no longer active.");
        return new File(["mask"], "mask.png", { type: "image/png" });
      },
      clear: vi.fn(),
    }));
    useEffect(() => { props.onChange?.(true); }, [props]);
    return (
      <div data-testid="image-mask-editor">
        {props.onAiSelectMask && (
          <button
            type="button"
            disabled={Boolean(props.disabled || props.aiSelectDisabled)}
            onClick={() => { void props.onAiSelectMask?.(); }}
          >
            {props.aiActionLabel ?? "AI Select"}
          </button>
        )}
      </div>
    );
  }),
}));

import { ImageToolsWorkspace } from "./ImageToolsWorkspace";

const item: GalleryMediaItem = {
  id: "gal_1",
  outputVersionId: "outv_source123456",
  assetId: "ast_source123456",
  title: "Source",
  label: "Source image",
  mediaType: "picture",
  contentUrl: "/api/v1/assets/ast_source123456/content",
  width: 1024,
  height: 1024,
};

function selection(overrides: Partial<ImageModelSelection> = {}): ImageModelSelection {
  return {
    imageModelSelectionId: "ims_cloud_edit",
    label: "Cloud edit",
    available: true,
    issues: [],
    controls: [],
    defaults: { quality: "high" },
    maxReferenceAssets: 3,
    genericReferenceRequiresMeteredConfirmation: true,
    executorKind: "remote_image",
    structuredCapabilities: { multiCharacter: false, maxCharacterPrompts: 0, characterPositioning: false, perCharacterNegativePrompt: false, imageToImage: true, inpaintMode: "unsupported", vibeTransfer: false, maxVibes: 0, alphaOutput: false },
    ...overrides,
  } as ImageModelSelection;
}

function catalog(selections: ImageModelSelection[]): ImageGenerationCatalog {
  return { selections, engines: [], families: [], models: [], controls: [], defaults: {}, available: true, issues: [], serverTime: "" } as unknown as ImageGenerationCatalog;
}

function generationClient(models: ImageModelSelection[]) {
  const createGeneration = vi.fn(async (_input: unknown) => ({ id: "run_ai_edit_1" }));
  const client = {
    getImageGenerationCatalog: vi.fn(async () => catalog(models)),
    createGeneration,
  } as unknown as ImageGenerationApiClient;
  return { client, createGeneration };
}

const loadAssetMedia = vi.fn(async () => new Blob(["x"], { type: "image/png" }));

describe("ImageToolsWorkspace", () => {
  beforeEach(() => {
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: vi.fn(() => "blob:preview"), revokeObjectURL: vi.fn() }));
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("switches Phase 2 operations and sends their parameters", async () => {
    const tools = createFakeImageToolsApiClient();
    const createRun = vi.spyOn(tools, "createRun");
    render(<ImageToolsWorkspace item={item} apiClient={tools} loadAssetMedia={loadAssetMedia} onClose={vi.fn()} />);
    await screen.findByText("Inspector");
    fireEvent.change(screen.getByLabelText("Operation"), { target: { value: "adjust" } });
    fireEvent.change(screen.getByLabelText("Brightness"), { target: { value: "1.5" } });
    fireEvent.click(screen.getByRole("button", { name: "Create derived output" }));
    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1));
    expect(createRun.mock.calls[0][0]).toMatchObject({ sourceType: "output_version", sourceId: "outv_source123456", operation: "adjust", parameters: expect.objectContaining({ brightness: 1.5 }) });
  });

  it("sends text overlay font, outline, rotation and balloon parameters", async () => {
    const tools = createFakeImageToolsApiClient();
    const createRun = vi.spyOn(tools, "createRun");
    render(<ImageToolsWorkspace item={item} apiClient={tools} loadAssetMedia={loadAssetMedia} onClose={vi.fn()} />);
    await screen.findByText("Inspector");
    fireEvent.change(screen.getByLabelText("Operation"), { target: { value: "watermark_text" } });
    fireEvent.change(screen.getByLabelText("Text"), { target: { value: "一行目\n二行目" } });
    fireEvent.change(screen.getByLabelText("Rotate°"), { target: { value: "15" } });
    fireEvent.click(screen.getByLabelText("Speech balloon"));
    fireEvent.click(screen.getByRole("button", { name: "Create derived output" }));
    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1));
    expect(createRun.mock.calls[0][0].parameters).toMatchObject({ text: "一行目\n二行目", font_id: "default", rotation: 15, balloon: true, tile: false, outline_width: 0, color: "#111111" });
  });

  it("forces metadata strip for formats that cannot keep metadata", async () => {
    const tools = createFakeImageToolsApiClient();
    const createRun = vi.spyOn(tools, "createRun");
    render(<ImageToolsWorkspace item={item} apiClient={tools} loadAssetMedia={loadAssetMedia} onClose={vi.fn()} />);
    await screen.findByText("Inspector");
    fireEvent.change(screen.getByLabelText("Operation"), { target: { value: "convert" } });
    const strip = await screen.findByRole("checkbox", { name: /Strip metadata/ });
    fireEvent.click(strip);
    expect(strip).not.toBeChecked();
    fireEvent.change(screen.getByLabelText("Format"), { target: { value: "tiff" } });
    expect(screen.getByRole("checkbox", { name: /Strip metadata/ })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: /Strip metadata/ })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Create derived output" }));
    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1));
    expect(createRun.mock.calls[0][0].parameters).toMatchObject({ format: "tiff", strip_metadata: true });
  });

  it("shows WebP quality without presenting the JPEG-only background setting", async () => {
    const tools = createFakeImageToolsApiClient();
    vi.spyOn(tools, "inspect").mockResolvedValue({ sourceType: "output_version", sourceId: "outv_source123456", assetId: "ast_source123456", checksum: "a".repeat(64), parentAvailable: false, metadata: { image_save: { format: "webp", quality: 85, jpeg_background: "#ffffff" } } });
    render(<ImageToolsWorkspace item={item} apiClient={tools} loadAssetMedia={loadAssetMedia} onClose={vi.fn()} />);
    expect(await screen.findByText("WEBP · quality 85")).toBeInTheDocument();
    expect(screen.queryByText(/background #ffffff/)).not.toBeInTheDocument();
  });

  it("shows provider generation conditions restored from WebP metadata", async () => {
    const tools = createFakeImageToolsApiClient();
    vi.spyOn(tools, "inspect").mockResolvedValue({
      sourceType: "asset",
      sourceId: "ast_source123456",
      assetId: "ast_source123456",
      checksum: "a".repeat(64),
      parentAvailable: false,
      metadata: {
        format: "WEBP",
        aspect_ratio: "16:9",
        quality: "high",
        size: "large",
        output_format: "png",
        resolution: "2k",
        grounding: true,
        safety_tolerance: 2,
        version: "latest",
        denoise: 0.4,
        size_preset_id: "portrait",
      },
    });
    render(<ImageToolsWorkspace item={item} apiClient={tools} loadAssetMedia={loadAssetMedia} onClose={vi.fn()} />);

    const inspector = within(await screen.findByLabelText("Image metadata inspector"));
    expect(inspector.getByText("16:9")).toBeInTheDocument();
    expect(inspector.getByText("high")).toBeInTheDocument();
    expect(inspector.getByText("large")).toBeInTheDocument();
    expect(inspector.getByText("png")).toBeInTheDocument();
    expect(inspector.getByText("2k")).toBeInTheDocument();
    expect(inspector.getByText("true")).toBeInTheDocument();
    expect(inspector.getByText("2")).toBeInTheDocument();
    expect(inspector.getByText("latest")).toBeInTheDocument();
    expect(inspector.getByText("0.4")).toBeInTheDocument();
    expect(inspector.getByText("portrait")).toBeInTheDocument();
  });

  it("marks an unavailable AI profile and never falls back to a builtin", async () => {
    const tools = createFakeImageToolsApiClient();
    const base = await tools.capabilities();
    vi.spyOn(tools, "capabilities").mockResolvedValue({
      ...base,
      operations: {
        ...base.operations,
        background_remove: [
          ...base.operations.background_remove,
          { profileId: "birefnet_local", operation: "background_remove", label: "BiRefNet", available: false, verification: "unavailable", builtin: false },
        ],
      },
    });
    render(<ImageToolsWorkspace item={item} apiClient={tools} loadAssetMedia={loadAssetMedia} onClose={vi.fn()} />);
    await screen.findByText("Inspector");
    fireEvent.change(screen.getByLabelText("Operation"), { target: { value: "background_remove" } });
    const option = await screen.findByRole("option", { name: "BiRefNet · Unavailable" });
    expect(option).toBeDisabled();
  });

  it("previews a builtin operation as an unsaved Before/After comparison", async () => {
    const tools = createFakeImageToolsApiClient();
    const preview = vi.spyOn(tools, "preview");
    const createRun = vi.spyOn(tools, "createRun");
    render(<ImageToolsWorkspace item={item} apiClient={tools} loadAssetMedia={loadAssetMedia} onClose={vi.fn()} />);
    await screen.findByText("Inspector");
    fireEvent.change(screen.getByLabelText("Operation"), { target: { value: "auto_color" } });
    fireEvent.click(screen.getByRole("button", { name: "Preview" }));
    await waitFor(() => expect(preview).toHaveBeenCalledTimes(1));
    expect(await screen.findByRole("region", { name: "Before / After comparison" })).toBeInTheDocument();
    expect(screen.getByAltText("Preview (unsaved)")).toBeInTheDocument();
    expect(createRun).not.toHaveBeenCalled();
  });

  it("submits AI Edit with the Canvas generic-reference semantics and a metered gate", async () => {
    const tools = createFakeImageToolsApiClient();
    const { client, createGeneration } = generationClient([selection()]);
    render(<ImageToolsWorkspace item={item} apiClient={tools} imageGenerationApiClient={client} loadAssetMedia={loadAssetMedia} onClose={vi.fn()} />);
    await screen.findByText("Inspector");
    fireEvent.change(screen.getByLabelText("Operation"), { target: { value: "ai_edit" } });
    await screen.findByRole("option", { name: "Cloud edit" });
    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "make it night" } });
    const run = screen.getByRole("button", { name: "Run AI Edit" });
    expect(run).toBeDisabled();
    fireEvent.click(screen.getByLabelText("Confirm metered reference generation"));
    fireEvent.click(run);
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    const request = createGeneration.mock.calls[0][0] as Record<string, unknown>;
    expect(request).toMatchObject({
      prompt: "make it night",
      inputAssetIds: ["ast_sim_image_tool"],
      attachmentRoles: { ast_sim_image_tool: "reference" },
      imageModelSelectionId: "ims_cloud_edit",
      acceptMeteredGeneration: true,
      generationSettings: { quality: "high" },
    });
    expect((request.imageSemantics as Record<string, unknown>).imageToImage).toBeUndefined();
    expect((request.imageSemantics as Record<string, unknown>).inpaint).toBeUndefined();
  });

  it("submits mask Inpaint only for inpaint-capable models with canonical local dimensions", async () => {
    const tools = createFakeImageToolsApiClient();
    const uploadMask = vi.spyOn(tools, "uploadMask");
    const local = selection({ imageModelSelectionId: "ims_local_inpaint", label: "Local inpaint", executorKind: "comfy", genericReferenceRequiresMeteredConfirmation: false, maxReferenceAssets: 0, structuredCapabilities: { ...selection().structuredCapabilities!, inpaintMode: "native" } });
    const { client, createGeneration } = generationClient([local]);
    render(<ImageToolsWorkspace item={item} apiClient={tools} imageGenerationApiClient={client} loadAssetMedia={loadAssetMedia} onClose={vi.fn()} />);
    await screen.findByText("Inspector");
    fireEvent.change(screen.getByLabelText("Operation"), { target: { value: "ai_edit" } });
    await screen.findByRole("option", { name: "Local inpaint" });
    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "fix the hand" } });
    expect(screen.getByText(/does not accept a reference image in Image Tools/)).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText("Use mask / Inpaint"));
    await screen.findByTestId("image-mask-editor");
    fireEvent.click(screen.getByRole("button", { name: "Run AI Edit" }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(uploadMask).toHaveBeenCalledTimes(1);
    const request = createGeneration.mock.calls[0][0] as Record<string, unknown>;
    expect(request.inputAssetIds).toEqual(["ast_sim_image_tool", "ast_sim_mask_image_tool"]);
    expect(request.attachmentRoles).toBeUndefined();
    expect(request.imageSemantics).toMatchObject({ inpaint: { assetId: "ast_sim_image_tool", maskAssetId: "ast_sim_mask_image_tool", addOriginalImage: true } });
    expect(request.generationSettings).toMatchObject({ width: 1024, height: 1024 });
  });

  it("shows Auto Censor unavailable copy and disables the action", async () => {
    const tools = createFakeImageToolsApiClient();
    render(<ImageToolsWorkspace item={item} apiClient={tools} loadAssetMedia={loadAssetMedia} onClose={vi.fn()} />);
    await screen.findByText("Inspector");
    await screen.findByTestId("image-mask-editor");
    expect(await screen.findByText("Manual Image Censor engine is unavailable. Manual mask and mosaic still work.")).toBeInTheDocument();
    expect(screen.getByLabelText("Auto Censor preset")).toBeDisabled();
    const action = screen.getByRole("button", { name: "Auto Censor" });
    expect(action).toBeDisabled();
    expect(maskEditorState.lastProps?.aiActionLabel).toBe("Auto Censor");
    expect(maskEditorState.lastProps?.aiSelectDisabled).toBe(true);
  });

  it("prefers the first available Auto Censor preset on load", async () => {
    const tools = createFakeImageToolsApiClient();
    tools.autoCensorStatus = vi.fn(async () => ({
      available: true,
      reason: "ok",
      presets: [
        { id: "broken", name: "Broken", schemaVersion: 1, available: false, reason: "model_unavailable" },
        { id: "working", name: "Working", schemaVersion: 1, available: true },
      ],
    }));
    render(<ImageToolsWorkspace item={item} apiClient={tools} loadAssetMedia={loadAssetMedia} onClose={vi.fn()} />);
    await screen.findByText("Inspector");
    await screen.findByTestId("image-mask-editor");
    await waitFor(() => expect(screen.getByLabelText("Auto Censor preset")).toHaveValue("working"));
    await waitFor(() => expect(maskEditorState.lastProps?.aiSelectDisabled).toBe(false));
  });

  it("keeps the preset selector enabled when an unavailable preset is selected", async () => {
    const tools = createFakeImageToolsApiClient();
    tools.autoCensorStatus = vi.fn(async () => ({
      available: true,
      reason: "ok",
      presets: [
        { id: "broken", name: "Broken", schemaVersion: 1, available: false, reason: "model_unavailable" },
        { id: "working", name: "Working", schemaVersion: 1, available: true },
      ],
    }));
    render(<ImageToolsWorkspace item={item} apiClient={tools} loadAssetMedia={loadAssetMedia} onClose={vi.fn()} />);
    await screen.findByText("Inspector");
    await screen.findByTestId("image-mask-editor");
    const presetSelect = await screen.findByLabelText("Auto Censor preset");
    await waitFor(() => expect(presetSelect).toHaveValue("working"));
    fireEvent.change(presetSelect, { target: { value: "broken" } });
    await waitFor(() => expect(presetSelect).toHaveValue("broken"));
    expect(presetSelect).not.toBeDisabled();
    expect(screen.getByRole("button", { name: "Auto Censor" })).toBeDisabled();
    expect(await screen.findByText(/Detection model is not available/)).toBeInTheDocument();
    fireEvent.change(presetSelect, { target: { value: "working" } });
    await waitFor(() => expect(maskEditorState.lastProps?.aiSelectDisabled).toBe(false));
    expect(screen.getByRole("button", { name: "Auto Censor" })).not.toBeDisabled();
  });

  it("disables only Auto Censor when every preset is unavailable", async () => {
    const tools = createFakeImageToolsApiClient();
    const createRun = vi.spyOn(tools, "createRun");
    tools.autoCensorStatus = vi.fn(async () => ({
      available: false,
      reason: "model_unavailable",
      presets: [
        { id: "broken_a", name: "Broken A", schemaVersion: 1, available: false, reason: "model_unavailable" },
        { id: "broken_b", name: "Broken B", schemaVersion: 1, available: false, reason: "model_unavailable" },
      ],
    }));
    render(<ImageToolsWorkspace item={item} apiClient={tools} loadAssetMedia={loadAssetMedia} onClose={vi.fn()} />);
    await screen.findByText("Inspector");
    await screen.findByTestId("image-mask-editor");
    const presetSelect = await screen.findByLabelText("Auto Censor preset");
    await waitFor(() => expect(maskEditorState.lastProps?.aiSelectDisabled).toBe(true));
    expect(presetSelect).not.toBeDisabled();
    expect(screen.getByRole("button", { name: "Auto Censor" })).toBeDisabled();
    expect(await screen.findByText(/Detection model is not available/)).toBeInTheDocument();
    expect(screen.queryByText("Manual Image Censor engine is unavailable. Manual mask and mosaic still work.")).not.toBeInTheDocument();
    const derived = screen.getByRole("button", { name: "Create derived output" });
    expect(derived).not.toBeDisabled();
    fireEvent.click(derived);
    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1));
  });

  it("passes a successful Auto Censor mask blob into the mask editor adapter", async () => {
    const tools = createFakeImageToolsApiClient();
    const maskBlob = new Blob([new Uint8Array([137, 80, 78, 71, 1, 2, 3])], { type: "image/png" });
    tools.autoCensorStatus = vi.fn(async () => ({
      available: true,
      reason: "ok",
      presets: [{ id: "default", name: "Default", schemaVersion: 1 }],
    }));
    tools.autoCensorMask = vi.fn(async () => maskBlob);
    render(<ImageToolsWorkspace item={item} apiClient={tools} loadAssetMedia={loadAssetMedia} onClose={vi.fn()} />);
    await screen.findByText("Inspector");
    await screen.findByTestId("image-mask-editor");
    await waitFor(() => expect(maskEditorState.lastProps?.aiSelectDisabled).toBe(false));
    const action = screen.getByRole("button", { name: "Auto Censor" });
    expect(action).not.toBeDisabled();
    fireEvent.click(action);
    await waitFor(() => expect(tools.autoCensorMask).toHaveBeenCalledWith(
      { sourceType: "output_version", sourceId: "outv_source123456" },
      "default",
    ));
  });
});
