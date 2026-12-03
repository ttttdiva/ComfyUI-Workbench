import { act, render, screen, fireEvent, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ImageGenerationComposer } from "./ImageGenerationComposer";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import type { ImageGenerationCatalog, ImageModelSelection } from "./api/imageGenerationTypes";

describe("ImageGenerationComposer image input purpose modal", () => {
  const createFile = (name: string, size = 1024, type = "image/png"): File => {
    const buffer = new Uint8Array(size);
    return new File([buffer], name, { type });
  };

  const dummyAnimaModel: ImageModelSelection = {
    imageModelSelectionId: "ims_anima_preview",
    label: "Anima Pencil-XL · Local ComfyUI",
    group: "Local ComfyUI",
    transport: "local",
    providerFamily: "comfy",
    defaultForProvider: true,
    available: true,
    issues: [],
    controls: [
      {
        id: "reference_mode",
        label: "Reference mode",
        type: "select",
        options: [
          { value: "none", label: "None" },
          { value: "anima_lllite", label: "AnimaRef (Kawai Inpaint)" },
          { value: "anima_ref_adapter_v2", label: "Anima Ref Adapter v2" },
          { value: "anima_snapref_char", label: "SnapRef char · snapref_v1b.safetensors" },
        ],
        defaultValue: "anima_lllite",
      },
      {
        id: "reference_patch_id",
        label: "Reference patch",
        type: "select",
        options: [
          { value: "anima_kawai_inpaint_lllite", label: "Anima Kawai Inpaint" },
          { value: "anima_lllite_v1", label: "Anytest LLLite v1" },
        ],
        defaultValue: "anima_kawai_inpaint_lllite",
      },
      { id: "reference_strength", label: "Legacy strength", type: "number", defaultValue: 1 },
      { id: "reference_start_percent", label: "Legacy start", type: "number", defaultValue: 0 },
      { id: "reference_end_percent", label: "Legacy end", type: "number", defaultValue: 1 },
      { id: "reference_v2_strength", label: "V2 strength", type: "number", defaultValue: 1 },
      { id: "reference_v2_guidance", label: "V2 guidance", type: "number", defaultValue: 4.5 },
      { id: "reference_v2_end", label: "V2 end", type: "number", defaultValue: 1 },
      { id: "reference_v2_correction", label: "V2 correction", type: "select", options: [{ value: "apg", label: "apg" }], defaultValue: "apg" },
    ],
    defaults: {
      reference_mode: "anima_lllite",
      reference_patch_id: "anima_kawai_inpaint_lllite",
    },
    maxReferenceAssets: 1,
    maxInputAssets: 2,
    structuredCapabilities: {
      multiCharacter: false,
      maxCharacterPrompts: 0,
      characterPositioning: false,
      perCharacterNegativePrompt: false,
      imageToImage: true,
      inpaintMode: "native",
      vibeTransfer: false,
      maxVibes: 0,
      alphaOutput: false,
    },
  };

  const dummyTextOnlyModel: ImageModelSelection = {
    imageModelSelectionId: "ims_text_only",
    label: "Text Only Model",
    group: "Custom",
    transport: "api",
    providerFamily: "custom",
    defaultForProvider: false,
    available: true,
    issues: [],
    controls: [],
    defaults: {},
    maxReferenceAssets: 0,
    maxInputAssets: 0,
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
  };

  const dummyFixedRecipeModel: ImageModelSelection = {
    imageModelSelectionId: "ims_fixed_recipe",
    label: "AnyAngle Camera Transfer",
    group: "Local ComfyUI",
    transport: "local",
    providerFamily: "comfy",
    defaultForProvider: false,
    available: true,
    issues: [],
    controls: [],
    defaults: {},
    maxReferenceAssets: 0,
    maxInputAssets: 2,
    fixedRecipe: {
      recipeId: "anyangle_camera_transfer",
      prompt: "Change the camera angle from <image2> to <image1>.",
      promptEditable: false,
      inputSlots: [
        {
          role: "camera_guide",
          label: "Camera guide",
          description: "カメラガイド",
          imageNumber: 1,
          required: true,
          minItems: 1,
          maxItems: 1,
        },
        {
          role: "source_image",
          label: "Original image",
          description: "元画像",
          imageNumber: 2,
          required: true,
          minItems: 1,
          maxItems: 1,
        },
      ],
      fixedParameters: { loraStrength: 1, scale: 3 },
      notices: [],
    },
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
  };

  const dummyVibeOnlyModel: ImageModelSelection = {
    imageModelSelectionId: "ims_vibe_only",
    label: "Vibe Only Model",
    group: "NovelAI",
    transport: "api",
    providerFamily: "novelai",
    defaultForProvider: false,
    available: true,
    issues: [],
    controls: [],
    defaults: {},
    maxReferenceAssets: 0,
    maxInputAssets: 3,
    structuredCapabilities: {
      multiCharacter: false,
      maxCharacterPrompts: 0,
      characterPositioning: false,
      perCharacterNegativePrompt: false,
      imageToImage: false,
      inpaintMode: "unsupported",
      vibeTransfer: true,
      maxVibes: 3,
      alphaOutput: false,
    },
  };

  const createCatalog = (selections: ImageModelSelection[]): ImageGenerationCatalog => ({
    selections,
    engines: [],
    families: [],
    models: [],
    controls: [],
    defaults: {},
    available: true,
    issues: [],
    serverTime: "2026-11-01T00:00:00Z",
  });

  const defaultComposerProps = {
    onJobCreated: vi.fn(),
    onOpenLibrary: vi.fn(),
  };

  const setupTest = (options: {
    catalogSelections?: ImageModelSelection[];
    initialPrompt?: string;
  } = {}) => {
    const selections = options.catalogSelections ?? [dummyAnimaModel];
    const catalog = createCatalog(selections);
    const apiClient = createFakeImageGenerationApiClient();
    apiClient.getImageGenerationCatalog = vi.fn(async () => catalog);

    const uploadAssetWithMetadata = vi.fn(async (file: File, label: string) => ({
      assetId: `ast_${file.name.replace(/[^a-zA-Z0-9]/g, "_")}`,
      checksum: "a".repeat(64),
      label,
    }));
    (apiClient as unknown as { uploadAssetWithMetadata: typeof uploadAssetWithMetadata }).uploadAssetWithMetadata = uploadAssetWithMetadata;

    const createGeneration = vi.spyOn(apiClient, "createGeneration");

    const canvasApiClient = {
      requestImageContext: vi.fn(async (_req?: any) => ({
        tagger: { status: "ok" as const, tags: [{ tag: "solo", confidence: 0.95, group: "general" }] },
        vision: { status: "queued" as const, jobId: "moss_test_job" },
        requestedFamilies: ["general"],
      })),
    };

    const mossCaptionApiClient = {
      capabilities: vi.fn(async () => ({
        enabled: true,
        profiles: [{ profileId: "default", label: "Default", modelRevision: "v1" }],
        reason: null,
        promptRevision: "v1",
        maxSources: 4,
      })),
    };

    let currentPrompt = options.initialPrompt ?? "A beautiful fantasy castle";
    const setPrompt = vi.fn((next: string | ((prev: string) => string)) => {
      currentPrompt = typeof next === "function" ? next(currentPrompt) : next;
    });

    return {
      apiClient,
      uploadAssetWithMetadata,
      createGeneration,
      canvasApiClient,
      mossCaptionApiClient,
      getPrompt: () => currentPrompt,
      setPrompt,
    };
  };

  it("keeps the model-tab file chooser after loading a multi-character model with zero reference slots", async () => {
    const user = userEvent.setup();
    const model = { ...dummyTextOnlyModel, structuredCapabilities: { ...dummyTextOnlyModel.structuredCapabilities!, multiCharacter: true } };
    const { apiClient, uploadAssetWithMetadata, createGeneration, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest({ catalogSelections: [dummyAnimaModel, model] });
    render(<ImageGenerationComposer {...defaultComposerProps} apiClient={apiClient} assets={[]} prompt="Existing synthetic prompt" setPrompt={setPrompt} canvasApiClient={canvasApiClient as any} mossCaptionApiClient={mossCaptionApiClient as any} mediaFirst />);
    const selector = await screen.findByRole("combobox", { name: "画像モデル" });
    await waitFor(() => expect(selector).toBeEnabled());
    await user.click(selector);
    await user.click(await screen.findByRole("option", { name: /Text Only Model/ }));
    expect(selector).toHaveTextContent("Text Only Model");
    expect(screen.getByTestId("image-generation-composer")).toHaveAttribute("data-inspector-tab", "model");
    const section = document.querySelector<HTMLDetailsElement>('[data-image-section="references"]');
    expect(section).not.toBeNull();
    await user.click(section!.querySelector("summary")!);
    const input = section!.querySelector<HTMLInputElement>('input[type="file"]')!;
    expect(input).not.toBeNull();
    await user.upload(input, createFile("existing.png"));
    await user.click(await screen.findByRole("radio", { name: /タグ・キャプション推定/ }));
    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));
    await screen.findByRole("button", { name: /Remove inline image existing.png/ });
    uploadAssetWithMetadata.mockClear();
    const file = createFile("chooser.png");
    for (let attempt = 0; attempt < 2; attempt++) {
      await user.upload(input, file);
      expect(await screen.findByRole("dialog", { name: /投入画像の用途を選択/ })).toBeInTheDocument();
      expect(screen.getByRole("radio", { name: /画像から画像へ/ })).toBeDisabled();
      expect(screen.getByRole("radio", { name: /インペイント/ })).toBeDisabled();
      expect(screen.getByRole("radio", { name: /タグ・キャプション推定/ })).toBeEnabled();
      expect(screen.getByRole("radio", { name: /参照画像/ })).toBeDisabled();
      expect(uploadAssetWithMetadata).not.toHaveBeenCalled();
      expect(createGeneration).not.toHaveBeenCalled();
      expect(canvasApiClient.requestImageContext).not.toHaveBeenCalled();
      expect(setPrompt).not.toHaveBeenCalled();
      expect(screen.getByRole("button", { name: /Remove inline image existing.png/ })).toBeInTheDocument();
      await user.click(screen.getByRole("button", { name: "キャンセル" }));
      expect(screen.queryByRole("dialog", { name: /投入画像の用途を選択/ })).not.toBeInTheDocument();
    }
  });

  it("shows only the controls for the selected Anima reference mode", async () => {
    const user = userEvent.setup();
    const { apiClient, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest();
    render(<ImageGenerationComposer {...defaultComposerProps} apiClient={apiClient} assets={[]} prompt="Synthetic landscape" setPrompt={setPrompt} canvasApiClient={canvasApiClient as any} mossCaptionApiClient={mossCaptionApiClient as any} />);
    const mode = await screen.findByLabelText("Reference mode");
    expect(screen.getByLabelText("Reference patch")).toBeInTheDocument();
    expect(screen.getByLabelText("Legacy strength")).toBeInTheDocument();
    expect(screen.queryByLabelText("V2 strength")).not.toBeInTheDocument();
    await user.selectOptions(mode, "anima_ref_adapter_v2");
    for (const label of ["V2 strength", "V2 guidance", "V2 end", "V2 correction"]) expect(screen.getByLabelText(label)).toBeInTheDocument();
    for (const label of ["Reference patch", "Legacy strength", "Legacy start", "Legacy end"]) expect(screen.queryByLabelText(label)).not.toBeInTheDocument();
    await user.selectOptions(mode, "anima_lllite");
    expect(screen.getByLabelText("Reference patch")).toBeInTheDocument();
    expect(screen.queryByLabelText("V2 strength")).not.toBeInTheDocument();
  });

  it.each([["Anima Kawai LLLite", "anima_lllite", "anima_kawai_inpaint_lllite"], ["SnapRef", "anima_snapref_char", undefined], ["Anima Ref Adapter v2", "anima_ref_adapter_v2", undefined]])("dispatches the effective %s reference request", async (method, mode, patch) => {
    const user = userEvent.setup();
    const { apiClient, createGeneration, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest();
    render(<ImageGenerationComposer {...defaultComposerProps} apiClient={apiClient} assets={[]} prompt="Synthetic landscape" setPrompt={setPrompt} canvasApiClient={canvasApiClient as any} mossCaptionApiClient={mossCaptionApiClient as any} />);
    fireEvent.drop(await screen.findByLabelText("Drop or paste image attachment"), { dataTransfer: { files: [createFile("reference.png")], types: ["Files"] } });
    await user.click(await screen.findByRole("radio", { name: /参照画像/ }));
    await user.click(screen.getByRole("radio", { name: method }));
    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));
    await screen.findByRole("button", { name: /Remove inline image reference.png/i });
    expect(createGeneration).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: /Generate|Make an image|生成/i }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    const request = createGeneration.mock.calls[0][0];
    expect(request.inputAssetIds).toEqual(["ast_reference_png"]);
    expect(request.attachmentRoles).toEqual({ ast_reference_png: "reference" });
    expect(request.generationSettings?.reference_mode).toBe(mode);
    expect(request.generationSettings?.reference_patch_id).toBe(patch);
  });

  it("uses SnapRef v2s style with two ordered images and individual strengths", async () => {
    const user = userEvent.setup();
    const model: ImageModelSelection = {
      ...dummyAnimaModel, maxReferenceAssets: 8, maxInputAssets: 8,
      controls: [
        ...dummyAnimaModel.controls.map((control) => control.id === "reference_mode"
          ? { ...control, options: [...(control.options ?? []), { value: "anima_snapref_v2s", label: "SnapRef v2s PRE1" }, { value: "anima_role_ref_kv_sdpose", label: "Role Ref KV SDPose" }] }
          : control),
        { id: "snapref_mode", label: "SnapRef mode", type: "select", defaultValue: "Style",
          options: ["Style", "Character", "Character & Style"].map((value) => ({ value, label: value })) },
        { id: "snapref_fidelity", label: "SnapRef Fidelity", type: "number", defaultValue: 1, min: 0, max: 1 },
        ...Array.from({ length: 8 }, (_, i) => ({ id: "snapref_strength_" + (i + 1), label: "Reference " + (i + 1) + " Strength", type: "number" as const, defaultValue: 1, min: 0, max: 2 })),
      ],
    };
    const { apiClient, createGeneration, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest({ catalogSelections: [model] });
    render(<ImageGenerationComposer {...defaultComposerProps} apiClient={apiClient} assets={[]} prompt="Synthetic landscape" setPrompt={setPrompt} canvasApiClient={canvasApiClient as any} mossCaptionApiClient={mossCaptionApiClient as any} />);
    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    for (const name of ["first.png", "second.png"]) {
      fireEvent.drop(dropzone, { dataTransfer: { files: [createFile(name)], types: ["Files"] } });
      await user.click(await screen.findByRole("radio", { name: /参照画像/ }));
      await user.click(screen.getByRole("radio", { name: "SnapRef" }));
      await user.click(screen.getByRole("button", { name: "この用途で使用する" }));
      await screen.findByRole("button", { name: "Remove inline image " + name });
    }
    expect(screen.getByLabelText("Reference mode")).toHaveValue("anima_snapref_v2s");
    const mode = screen.getByLabelText("SnapRef mode");
    expect(mode).toHaveValue("Style");
    await user.selectOptions(mode, "Character");
    await user.selectOptions(mode, "Character & Style");
    await user.selectOptions(mode, "Style");
    fireEvent.change(screen.getByLabelText("Reference 2 Strength"), { target: { value: "0.8" } });
    fireEvent.change(screen.getByLabelText("SnapRef Fidelity"), { target: { value: "0.9" } });
    expect(screen.queryByLabelText("Reference 3 Strength")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Generate|Make an image|生成/i }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    const request = createGeneration.mock.calls[0][0];
    expect(request.inputAssetIds).toEqual(["ast_first_png", "ast_second_png"]);
    expect(request.generationSettings?.reference_mode).toBe("anima_snapref_v2s");
    expect(request.generationSettings?.snapref_mode).toBe("Style");
    expect(request.generationSettings?.snapref_strength_2).toBe(0.8);
    expect(request.generationSettings?.snapref_fidelity).toBe(0.9);
    expect(request.generationSettings?.reference_patch_id).toBeUndefined();
  });

  it("keeps analysis outside reference capacity and the dispatched request", async () => {
    const user = userEvent.setup();
    const { apiClient, createGeneration, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest();
    render(<ImageGenerationComposer {...defaultComposerProps} apiClient={apiClient} assets={[]} prompt="Synthetic landscape" setPrompt={setPrompt} canvasApiClient={canvasApiClient as any} mossCaptionApiClient={mossCaptionApiClient as any} />);
    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    fireEvent.drop(dropzone, { dataTransfer: { files: [createFile("analysis.png")], types: ["Files"] } });
    await user.click(await screen.findByRole("radio", { name: /タグ・キャプション推定/ }));
    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));
    await screen.findByRole("button", { name: "タグ抽出" });
    fireEvent.drop(dropzone, { dataTransfer: { files: [createFile("reference.png")], types: ["Files"] } });
    await user.click(await screen.findByRole("radio", { name: /参照画像/ }));
    await user.click(screen.getByRole("radio", { name: "Anima Kawai LLLite" }));
    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));
    await screen.findByRole("button", { name: /Remove inline image reference.png/i });
    expect(screen.getByRole("button", { name: "タグ抽出" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Generate|Make an image|生成/i }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    const request = createGeneration.mock.calls[0][0];
    expect(request.inputAssetIds).toEqual(["ast_reference_png"]);
    expect(request.attachmentRoles).toEqual({ ast_reference_png: "reference" });
    expect(JSON.stringify(request.imageSemantics)).not.toContain("ast_analysis_png");
  });

  it.each([["CL Tagger", "タグ抽出", "tagger"], ["Vision", "キャプション抽出", "vision"]])("keeps %s analysis usable without media-first reference capacity and across replacement", async (choice, action, engine) => {
    const user = userEvent.setup();
    const model = { ...dummyTextOnlyModel, structuredCapabilities: { ...dummyTextOnlyModel.structuredCapabilities!, multiCharacter: true } };
    const { apiClient, createGeneration, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest({ catalogSelections: [model] });
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    render(<ImageGenerationComposer {...defaultComposerProps} apiClient={apiClient} assets={[]} prompt="Synthetic landscape" setPrompt={setPrompt} canvasApiClient={canvasApiClient as any} mossCaptionApiClient={mossCaptionApiClient as any} primaryGenerateRef={primaryGenerateRef} mediaFirst />);
    const composer = await screen.findByTestId("image-generation-composer");
    fireEvent.drop(composer, { dataTransfer: { files: [createFile("old.png")], types: ["Files"] } });
    await user.click(await screen.findByRole("radio", { name: /タグ・キャプション推定/ }));
    await user.click(screen.getByRole("radio", { name: new RegExp(choice) }));
    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));
    await screen.findByRole("button", { name: action });
    expect(screen.getByLabelText("Drop or paste image attachment", { selector: "div" })).toBeInTheDocument();
    await user.upload(screen.getByLabelText("Replace inline image old.png", { selector: "input" }), createFile("new.png"));
    const extract = await screen.findByRole("button", { name: action });
    expect(screen.queryByText("old.png")).not.toBeInTheDocument();
    expect(canvasApiClient.requestImageContext).not.toHaveBeenCalled();
    expect(createGeneration).not.toHaveBeenCalled();
    await user.click(extract);
    expect(canvasApiClient.requestImageContext).toHaveBeenCalledWith(expect.objectContaining({ sourceId: "ast_new_png", imageContextEngine: engine }));
    await act(async () => { await primaryGenerateRef.current?.(); });
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    const request = createGeneration.mock.calls[0][0];
    expect(request.inputAssetIds).toEqual([]);
    expect(request.attachmentRoles ?? {}).toEqual({});
    expect(JSON.stringify(request.imageSemantics)).not.toContain("ast_new_png");
  });

  it.each(["failed", "removed"])("does not dispatch a %s analysis replacement", async (outcome) => {
    const user = userEvent.setup();
    const { apiClient, createGeneration, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest();
    let finish!: (value: { assetId: string; checksum: string; label: string }) => void;
    let fail!: (reason: Error) => void;
    (apiClient as any).uploadAssetWithMetadata = vi.fn().mockResolvedValueOnce({ assetId: "ast_old", checksum: "a".repeat(64), label: "old.png" }).mockImplementationOnce(() => new Promise((resolve, reject) => { finish = resolve; fail = reject; }));
    render(<ImageGenerationComposer {...defaultComposerProps} apiClient={apiClient} assets={[]} prompt="Synthetic landscape" setPrompt={setPrompt} canvasApiClient={canvasApiClient as any} mossCaptionApiClient={mossCaptionApiClient as any} />);
    fireEvent.drop(await screen.findByLabelText("Drop or paste image attachment"), { dataTransfer: { files: [createFile("old.png")], types: ["Files"] } });
    await user.click(await screen.findByRole("radio", { name: /タグ・キャプション推定/ }));
    await user.click(screen.getByRole("radio", { name: /Vision/ }));
    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));
    await screen.findByRole("button", { name: "キャプション抽出" });
    await user.upload(screen.getByLabelText("Replace inline image old.png", { selector: "input" }), createFile("new.png"));
    if (outcome === "removed") {
      await user.click(screen.getByRole("button", { name: "Remove inline image new.png" }));
      await act(async () => finish({ assetId: "ast_new", checksum: "a".repeat(64), label: "new.png" }));
    } else {
      await act(async () => fail(new Error("upload failed")));
      await screen.findByText(/画像のアップロードに失敗しました/);
    }
    expect(screen.queryByRole("button", { name: "キャプション抽出" })).not.toBeInTheDocument();
    expect(canvasApiClient.requestImageContext).not.toHaveBeenCalled();
    expect(createGeneration).not.toHaveBeenCalled();
  });

  it("does not apply a removed upload when it finishes later", async () => {
    const user = userEvent.setup();
    let resolveUpload!: (value: { assetId: string; checksum: string; label: string }) => void;
    const { apiClient, createGeneration, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest();
    (apiClient as any).uploadAssetWithMetadata = vi.fn(() => new Promise((resolve) => { resolveUpload = resolve; }));
    render(<ImageGenerationComposer {...defaultComposerProps} apiClient={apiClient} assets={[]} prompt="Synthetic landscape" setPrompt={setPrompt} canvasApiClient={canvasApiClient as any} mossCaptionApiClient={mossCaptionApiClient as any} />);
    fireEvent.drop(await screen.findByLabelText("Drop or paste image attachment"), { dataTransfer: { files: [createFile("removed.png")], types: ["Files"] } });
    await user.click(await screen.findByRole("radio", { name: /参照画像/ }));
    await user.click(screen.getByRole("radio", { name: "SnapRef" }));
    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));
    await user.click(await screen.findByRole("button", { name: /Remove inline image removed.png/i }));
    resolveUpload({ assetId: "ast_removed", checksum: "a".repeat(64), label: "removed.png" });
    await user.click(screen.getByRole("button", { name: /Generate|Make an image|生成/i }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    const request = createGeneration.mock.calls[0][0];
    expect(request.inputAssetIds).toEqual([]);
    expect(request.attachmentRoles).toEqual({});
    expect(request.generationSettings?.reference_mode).toBe("anima_lllite");
    expect(request.generationSettings?.reference_patch_id).toBe("anima_kawai_inpaint_lllite");
  });

  it("does not upload immediately or assign i2i on drop; opens purpose modal instead", async () => {
    const { apiClient, uploadAssetWithMetadata, createGeneration, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest();

    render(
      <ImageGenerationComposer
        {...defaultComposerProps}
        apiClient={apiClient}
        assets={[]}
        prompt="Initial prompt"
        setPrompt={setPrompt}
        canvasApiClient={canvasApiClient as any}
        mossCaptionApiClient={mossCaptionApiClient as any}
      />
    );

    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    const testFile = createFile("sketch.png", 2048);

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [testFile],
        types: ["Files"],
      },
    });

    expect(await screen.findByRole("dialog", { name: /投入画像の用途を選択/ })).toBeInTheDocument();
    expect(screen.getByText("sketch.png")).toBeInTheDocument();

    expect(uploadAssetWithMetadata).not.toHaveBeenCalled();
    expect(createGeneration).not.toHaveBeenCalled();
  });

  it("preserves draft prompt and closes modal without modifications on cancel or Escape", async () => {
    const user = userEvent.setup();
    const { apiClient, uploadAssetWithMetadata, createGeneration, canvasApiClient, mossCaptionApiClient, getPrompt, setPrompt } = setupTest({
      initialPrompt: "Preserved fantasy prompt",
    });

    render(
      <ImageGenerationComposer
        {...defaultComposerProps}
        apiClient={apiClient}
        assets={[]}
        prompt="Preserved fantasy prompt"
        setPrompt={setPrompt}
        canvasApiClient={canvasApiClient as any}
        mossCaptionApiClient={mossCaptionApiClient as any}
      />
    );

    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    const testFile = createFile("test-draft.png", 1024);

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [testFile],
        types: ["Files"],
      },
    });

    const modal = await screen.findByRole("dialog", { name: /投入画像の用途を選択/ });
    expect(modal).toBeInTheDocument();

    const cancelBtn = screen.getByRole("button", { name: "キャンセル" });
    await user.click(cancelBtn);

    expect(screen.queryByRole("dialog", { name: /投入画像の用途を選択/ })).not.toBeInTheDocument();

    expect(getPrompt()).toBe("Preserved fantasy prompt");
    expect(uploadAssetWithMetadata).not.toHaveBeenCalled();
    expect(createGeneration).not.toHaveBeenCalled();
  });

  it("allows re-dropping the same file after closing", async () => {
    const user = userEvent.setup();
    const { apiClient, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest();

    render(
      <ImageGenerationComposer
        {...defaultComposerProps}
        apiClient={apiClient}
        assets={[]}
        prompt="Initial prompt"
        setPrompt={setPrompt}
        canvasApiClient={canvasApiClient as any}
        mossCaptionApiClient={mossCaptionApiClient as any}
      />
    );

    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    const testFile = createFile("repeat.png", 1024);

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [testFile],
        types: ["Files"],
      },
    });

    expect(await screen.findByRole("dialog", { name: /投入画像の用途を選択/ })).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "キャンセル" }));
    expect(screen.queryByRole("dialog", { name: /投入画像の用途を選択/ })).not.toBeInTheDocument();

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [testFile],
        types: ["Files"],
      },
    });

    expect(await screen.findByRole("dialog", { name: /投入画像の用途を選択/ })).toBeInTheDocument();
    expect(screen.getByText("repeat.png")).toBeInTheDocument();
  });

  it("handles multiple files dropped at once", async () => {
    const { apiClient, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest();

    render(
      <ImageGenerationComposer
        {...defaultComposerProps}
        apiClient={apiClient}
        assets={[]}
        prompt="Initial prompt"
        setPrompt={setPrompt}
        canvasApiClient={canvasApiClient as any}
        mossCaptionApiClient={mossCaptionApiClient as any}
      />
    );

    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    const file1 = createFile("photo1.png", 1024);
    const file2 = createFile("photo2.png", 2048);

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [file1, file2],
        types: ["Files"],
      },
    });

    expect(await screen.findByRole("dialog", { name: /投入画像の用途を選択/ })).toBeInTheDocument();
    expect(screen.getByText("photo1.png")).toBeInTheDocument();
    expect(screen.getByText("photo2.png")).toBeInTheDocument();
  });

  it("applies i2i role explicitly when chosen, preserving manual generation boundary", async () => {
    const user = userEvent.setup();
    const { apiClient, uploadAssetWithMetadata, createGeneration, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest();

    render(
      <ImageGenerationComposer
        {...defaultComposerProps}
        apiClient={apiClient}
        assets={[]}
        prompt="Initial prompt"
        setPrompt={setPrompt}
        canvasApiClient={canvasApiClient as any}
        mossCaptionApiClient={mossCaptionApiClient as any}
      />
    );

    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    const testFile = createFile("base-sketch.png", 1024);

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [testFile],
        types: ["Files"],
      },
    });

    await screen.findByRole("dialog", { name: /投入画像の用途を選択/ });

    const applyBtn = screen.getByRole("button", { name: "この用途で使用する" });
    await user.click(applyBtn);

    await waitFor(() => {
      expect(uploadAssetWithMetadata).toHaveBeenCalledWith(testFile, "base-sketch.png");
    });

    expect(createGeneration).not.toHaveBeenCalled();
  });

  it("delivers selected Vision engine to requestImageContext without auto-executing analysis or generation", async () => {
    const user = userEvent.setup();
    const { apiClient, uploadAssetWithMetadata, createGeneration, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest();

    render(
      <ImageGenerationComposer
        {...defaultComposerProps}
        apiClient={apiClient}
        assets={[]}
        prompt="Initial prompt"
        setPrompt={setPrompt}
        canvasApiClient={canvasApiClient as any}
        mossCaptionApiClient={mossCaptionApiClient as any}
      />
    );

    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    const testFile = createFile("vision-target.png", 1024);

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [testFile],
        types: ["Files"],
      },
    });

    await screen.findByRole("dialog", { name: /投入画像の用途を選択/ });

    const tagRadio = screen.getByRole("radio", { name: /タグ・キャプション推定/ });
    await user.click(tagRadio);

    const visionRadio = screen.getByRole("radio", { name: /Vision/ });
    await user.click(visionRadio);

    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));

    await waitFor(() => {
      expect(uploadAssetWithMetadata).toHaveBeenCalledWith(testFile, "vision-target.png");
    });

    // 自動送信/解析は 0
    expect(canvasApiClient.requestImageContext).not.toHaveBeenCalled();
    expect(createGeneration).not.toHaveBeenCalled();

    // カードに「キャプション抽出」ボタンが表示される
    const extractBtn = await screen.findByRole("button", { name: "キャプション抽出" });
    expect(extractBtn).toBeInTheDocument();

    // ユーザーが明示的にボタンをクリックすると解析が要求される
    await user.click(extractBtn);

    // 選択した Vision 用の指示テキストが届いていることを assert（タグ除外指示を含む）
    expect(canvasApiClient.requestImageContext).toHaveBeenCalledWith(
      expect.objectContaining({
        imageContextEngine: "vision",
        userInstruction: "タグは不要。この画像の説明・キャプションを抽出してください。",
      })
    );
  });

  it.each(["画像から画像", "インペイント"])('rejects multiple source files for %s before upload', async (purpose) => {
    const user = userEvent.setup();
    const { apiClient, uploadAssetWithMetadata, setPrompt } = setupTest();
    render(<ImageGenerationComposer {...defaultComposerProps} apiClient={apiClient} assets={[]} prompt="draft" setPrompt={setPrompt} />);
    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    fireEvent.drop(dropzone, { dataTransfer: { files: [createFile("one.png"), createFile("two.png")], types: ["Files"] } });
    await screen.findByRole("dialog", { name: /投入画像の用途を選択/ });
    await user.click(screen.getByRole("radio", { name: new RegExp(purpose) }));
    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));
    expect(screen.getByText("元画像は1枚だけ選択してください。")).toBeInTheDocument();
    expect(uploadAssetWithMetadata).not.toHaveBeenCalled();
  });

  it("disables tag estimation when both tagger and vision are unavailable", async () => {
    const { apiClient, setPrompt } = setupTest();

    render(
      <ImageGenerationComposer
        {...defaultComposerProps}
        apiClient={apiClient}
        assets={[]}
        prompt="Initial prompt"
        setPrompt={setPrompt}
        canvasApiClient={undefined}
        mossCaptionApiClient={undefined}
      />
    );

    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    const testFile = createFile("no-tagger.png", 1024);

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [testFile],
        types: ["Files"],
      },
    });

    await screen.findByRole("dialog", { name: /投入画像の用途を選択/ });

    const tagRadio = screen.getByRole("radio", { name: /タグ・キャプション推定/ });
    expect(tagRadio).toBeDisabled();
    expect(screen.getByText("解析機能未接続")).toBeInTheDocument();
  });

  it("allows tag estimation on maxReferenceAssets=0 text-only model without consuming reference slots", async () => {
    const user = userEvent.setup();
    const { apiClient, uploadAssetWithMetadata, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest({
      catalogSelections: [dummyTextOnlyModel],
    });

    render(
      <ImageGenerationComposer
        {...defaultComposerProps}
        apiClient={apiClient}
        assets={[]}
        prompt="Initial prompt"
        setPrompt={setPrompt}
        canvasApiClient={canvasApiClient as any}
        mossCaptionApiClient={mossCaptionApiClient as any}
      />
    );

    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    const testFile = createFile("analysis-only.png", 1024);

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [testFile],
        types: ["Files"],
      },
    });

    await screen.findByRole("dialog", { name: /投入画像の用途を選択/ });

    const tagRadio = screen.getByRole("radio", { name: /タグ・キャプション推定/ });
    expect(tagRadio).not.toBeDisabled();
    await user.click(tagRadio);

    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));

    await waitFor(() => {
      expect(uploadAssetWithMetadata).toHaveBeenCalledWith(testFile, "analysis-only.png");
    });

    const extractBtn = await screen.findByRole("button", { name: "タグ抽出" });
    expect(extractBtn).toBeInTheDocument();

    expect(screen.queryByText(/This model accepts up to 0 reference/)).not.toBeInTheDocument();
  });

  it("does not disguise inpaint source image as mask and blocks generation until valid mask is ready", async () => {
    const user = userEvent.setup();
    const { apiClient, uploadAssetWithMetadata, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest();

    render(
      <ImageGenerationComposer
        {...defaultComposerProps}
        apiClient={apiClient}
        assets={[]}
        prompt="Initial prompt"
        setPrompt={setPrompt}
        canvasApiClient={canvasApiClient as any}
        mossCaptionApiClient={mossCaptionApiClient as any}
      />
    );

    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    const testFile = createFile("inpaint-source.png", 1024);

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [testFile],
        types: ["Files"],
      },
    });

    await screen.findByRole("dialog", { name: /投入画像の用途を選択/ });

    const inpaintRadio = screen.getByRole("radio", { name: /インペイント/ });
    await user.click(inpaintRadio);

    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));

    await waitFor(() => {
      expect(uploadAssetWithMetadata).toHaveBeenCalledWith(testFile, "inpaint-source.png");
    });

    // Generate ボタンは mask 未準備のため disabled
    const generateButtons = screen.getAllByRole("button", { name: /Generate|Make an image|生成/i });
    expect(generateButtons[0]).toBeDisabled();
  });

  it("cleans up obsolete reference_patch_id when switching reference subtype from AnimaRef to SnapRef", async () => {
    const user = userEvent.setup();
    const { apiClient, uploadAssetWithMetadata, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest();

    render(
      <ImageGenerationComposer
        {...defaultComposerProps}
        apiClient={apiClient}
        assets={[]}
        prompt="Fantasy landscape"
        setPrompt={setPrompt}
        canvasApiClient={canvasApiClient as any}
        mossCaptionApiClient={mossCaptionApiClient as any}
      />
    );

    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    const testFile = createFile("snapref-sample.png", 1024);

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [testFile],
        types: ["Files"],
      },
    });

    await screen.findByRole("dialog", { name: /投入画像の用途を選択/ });

    const refRadio = screen.getByRole("radio", { name: /参照画像/ });
    await user.click(refRadio);

    const snaprefRadio = screen.getByRole("radio", { name: "SnapRef" });
    await user.click(snaprefRadio);

    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));

    await waitFor(() => {
      expect(uploadAssetWithMetadata).toHaveBeenCalledWith(testFile, "snapref-sample.png");
    });

    const refModeSelect = screen.getByLabelText(/Reference mode/i);
    expect(refModeSelect).toHaveValue("anima_snapref_char");
  });

  it("preserves draft prompt and existing inputs if upload fails", async () => {
    const user = userEvent.setup();
    const { apiClient, canvasApiClient, mossCaptionApiClient, getPrompt, setPrompt } = setupTest({
      initialPrompt: "Persistent prompt on error",
    });

    (apiClient as any).uploadAssetWithMetadata = vi.fn(async () => {
      throw new Error("Upload network error");
    });

    render(
      <ImageGenerationComposer
        {...defaultComposerProps}
        apiClient={apiClient}
        assets={[]}
        prompt="Persistent prompt on error"
        setPrompt={setPrompt}
        canvasApiClient={canvasApiClient as any}
        mossCaptionApiClient={mossCaptionApiClient as any}
      />
    );

    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    const testFile = createFile("failing.png", 1024);

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [testFile],
        types: ["Files"],
      },
    });

    await screen.findByRole("dialog", { name: /投入画像の用途を選択/ });

    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));

    await waitFor(() => {
      expect(screen.getByText(/画像のアップロードに失敗しました/)).toBeInTheDocument();
    });

    expect(getPrompt()).toBe("Persistent prompt on error");
  });

  it("shows disabled states for unsupported models in the modal", async () => {
    const { apiClient, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest({
      catalogSelections: [dummyTextOnlyModel],
    });

    render(
      <ImageGenerationComposer
        {...defaultComposerProps}
        apiClient={apiClient}
        assets={[]}
        prompt="Initial prompt"
        setPrompt={setPrompt}
        canvasApiClient={canvasApiClient as any}
        mossCaptionApiClient={mossCaptionApiClient as any}
      />
    );

    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    const testFile = createFile("unsupported.png", 1024);

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [testFile],
        types: ["Files"],
      },
    });

    await screen.findByRole("dialog", { name: /投入画像の用途を選択/ });

    expect(screen.getByRole("radio", { name: /画像から画像へ/ })).toBeDisabled();
    expect(screen.getByRole("radio", { name: /インペイント/ })).toBeDisabled();
    expect(screen.getByRole("radio", { name: /参照画像/ })).toBeDisabled();
  });

  // Blocker A: upload reject / failure preserves reference mode / patch / settings
  it("preserves reference mode and patch settings when upload promise rejects", async () => {
    const user = userEvent.setup();
    const { apiClient, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest();

    (apiClient as any).uploadAssetWithMetadata = vi.fn(async () => {
      throw new Error("Network disconnect during upload");
    });

    render(
      <ImageGenerationComposer
        {...defaultComposerProps}
        apiClient={apiClient}
        assets={[]}
        prompt="Safe draft prompt"
        setPrompt={setPrompt}
        canvasApiClient={canvasApiClient as any}
        mossCaptionApiClient={mossCaptionApiClient as any}
      />
    );

    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    const testFile = createFile("reject-test.png", 1024);

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [testFile],
        types: ["Files"],
      },
    });

    await screen.findByRole("dialog", { name: /投入画像の用途を選択/ });

    const refRadio = screen.getByRole("radio", { name: /参照画像/ });
    await user.click(refRadio);

    const snaprefRadio = screen.getByRole("radio", { name: "SnapRef" });
    await user.click(snaprefRadio);

    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));

    await waitFor(() => {
      expect(screen.getByText(/画像のアップロードに失敗しました/)).toBeInTheDocument();
    });

    // upload 失敗により、Reference mode は旧設定 "inpaint" のまま保全され "anima_snapref_char" に書き換わっていないことを assert
    const refModeSelect = screen.getByLabelText(/Reference mode/i);
    expect(refModeSelect).toHaveValue("anima_lllite");
  });

  // Blocker A: stale-upload when model changes during upload
  it("dispatches the new model without a stale attachment after upload completes", async () => {
    const user = userEvent.setup();
    let resolveUpload: (val: any) => void = () => {};
    const deferredUploadPromise = new Promise((resolve) => {
      resolveUpload = resolve;
    });

    const fakeCatalog = await createFakeImageGenerationApiClient().getImageGenerationCatalog!();
    const newModel = fakeCatalog.selections.find((selection) => selection.imageModelSelectionId === "ims_fake_sdxl_illustrious")!;
    expect(newModel).toBeDefined();
    const { apiClient, createGeneration, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest({
      catalogSelections: [dummyAnimaModel, newModel],
    });

    (apiClient as any).uploadAssetWithMetadata = vi.fn(() => deferredUploadPromise);

    render(
      <ImageGenerationComposer
        {...defaultComposerProps}
        apiClient={apiClient}
        assets={[]}
        prompt="Safe draft prompt"
        setPrompt={setPrompt}
        canvasApiClient={canvasApiClient as any}
        mossCaptionApiClient={mossCaptionApiClient as any}
      />
    );

    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    const testFile = createFile("stale-test.png", 1024);

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [testFile],
        types: ["Files"],
      },
    });

    await screen.findByRole("dialog", { name: /投入画像の用途を選択/ });

    const refRadio = screen.getByRole("radio", { name: /参照画像/ });
    await user.click(refRadio);

    const snaprefRadio = screen.getByRole("radio", { name: "SnapRef" });
    await user.click(snaprefRadio);

    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));

    expect((apiClient as any).uploadAssetWithMetadata).toHaveBeenCalledTimes(1);
    expect(createGeneration).not.toHaveBeenCalled();
    // upload 完了前に実際の fake catalog にあるローカルモデルへ切り替える。
    const modelSelect = screen.getByLabelText("Image Model");
    fireEvent.change(modelSelect, { target: { value: newModel.imageModelSelectionId } });

    // その後 upload が完了
    await act(async () => {
      resolveUpload({
        assetId: "ast_stale_done",
        checksum: "a".repeat(64),
        label: "stale-test.png",
      });
      await deferredUploadPromise;
    });
    expect(modelSelect).toHaveValue(newModel.imageModelSelectionId);
    expect(screen.queryByRole("button", { name: /Remove inline image stale-test.png/i })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Generate|Make an image|生成/i }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    const request = createGeneration.mock.calls[0][0];
    expect(request.imageModelSelectionId).toBe(newModel.imageModelSelectionId);
    expect(request.inputAssetIds).toEqual([]);
    expect(request.attachmentRoles ?? {}).toEqual({});
    expect(JSON.stringify(request.imageSemantics)).not.toContain("ast_stale_done");
    expect(request.generationSettings?.reference_mode).toBeUndefined();
    expect(request.generationSettings?.reference_patch_id).toBeUndefined();
  });

  // Blocker B: analysis role does not corrupt fixed recipe slots even with maxReferenceAssets=0
  it("does not assign dropped analysis image to fixed recipe slot even with maxReferenceAssets=0", async () => {
    const user = userEvent.setup();
    const { apiClient, uploadAssetWithMetadata, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest({
      catalogSelections: [dummyFixedRecipeModel],
    });

    render(
      <ImageGenerationComposer
        {...defaultComposerProps}
        apiClient={apiClient}
        assets={[]}
        prompt="Fixed recipe test"
        setPrompt={setPrompt}
        canvasApiClient={canvasApiClient as any}
        mossCaptionApiClient={mossCaptionApiClient as any}
      />
    );

    const dropzone = await screen.findByTestId("image-generation-composer");
    const testFile = createFile("recipe-analysis.png", 1024);

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [testFile],
        types: ["Files"],
      },
    });

    await screen.findByRole("dialog", { name: /投入画像の用途を選択/ });

    const tagRadio = screen.getByRole("radio", { name: /タグ・キャプション推定/ });
    expect(tagRadio).not.toBeDisabled();
    await user.click(tagRadio);

    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));

    await waitFor(() => {
      expect(uploadAssetWithMetadata).toHaveBeenCalledWith(testFile, "recipe-analysis.png");
    });

    // 固定 Recipe の入力スロットには入らず、カードのタグ抽出ボタンが表示される
    const extractBtn = await screen.findByRole("button", { name: "タグ抽出" });
    expect(extractBtn).toBeInTheDocument();

    // 固定スロットは消費されず、エラーも出ない
    expect(screen.queryByText(/固定Recipeの枠は既に埋まっています/)).not.toBeInTheDocument();
  });

  // Blocker C: resolves all 7 families when Tagger engine is selected and verifies contract matching backend parser
  it("resolves all 7 families when Tagger engine is selected and verifies contract matching backend parser", async () => {
    const user = userEvent.setup();
    const { apiClient, uploadAssetWithMetadata, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest();

    render(
      <ImageGenerationComposer
        {...defaultComposerProps}
        apiClient={apiClient}
        assets={[]}
        prompt="Initial prompt"
        setPrompt={setPrompt}
        canvasApiClient={canvasApiClient as any}
        mossCaptionApiClient={mossCaptionApiClient as any}
      />
    );

    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    const testFile = createFile("tagger-full.png", 1024);

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [testFile],
        types: ["Files"],
      },
    });

    await screen.findByRole("dialog", { name: /投入画像の用途を選択/ });

    const tagRadio = screen.getByRole("radio", { name: /タグ・キャプション推定/ });
    await user.click(tagRadio);

    const taggerOption = screen.getByRole("radio", { name: /CL Tagger/ });
    await user.click(taggerOption);

    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));

    await waitFor(() => {
      expect(uploadAssetWithMetadata).toHaveBeenCalledWith(testFile, "tagger-full.png");
    });

    // カードに「タグ抽出」ボタンが表示される
    const extractBtn = await screen.findByRole("button", { name: "タグ抽出" });
    expect(extractBtn).toBeInTheDocument();

    // 自動送信/解析は 0
    expect(canvasApiClient.requestImageContext).not.toHaveBeenCalled();

    // ユーザーが明示的にクリック
    await user.click(extractBtn);

    expect(canvasApiClient.requestImageContext).toHaveBeenCalledWith(
      expect.objectContaining({
        imageContextEngine: "tagger",
        userInstruction: "この画像のキャラクター、衣装、髪型、顔、ポーズ、背景、スタイルのタグを抽出してください。",
      })
    );

    // バックエンド select_image_context_families が期待する 7 family のキーワードが全て含まれていることを検証
    const expectedKeywords = ["キャラクター", "衣装", "髪型", "顔", "ポーズ", "背景", "スタイル"];
    const firstCall = canvasApiClient.requestImageContext.mock.calls[0] as unknown[] | undefined;
    const sentInstruction = (firstCall?.[0] as { userInstruction?: string } | undefined)?.userInstruction ?? "";
    for (const keyword of expectedKeywords) {
      expect(sentInstruction).toContain(keyword);
    }
  });

  // Blocker D: allows Vibe selection and successfully uploads when supportsVibe=true but maxReferenceAssets=0
  it("allows Vibe selection and successfully uploads when supportsVibe=true but maxReferenceAssets=0", async () => {
    const user = userEvent.setup();
    const { apiClient, uploadAssetWithMetadata, createGeneration, canvasApiClient, mossCaptionApiClient, setPrompt } = setupTest({
      catalogSelections: [dummyVibeOnlyModel],
    });

    render(
      <ImageGenerationComposer
        {...defaultComposerProps}
        apiClient={apiClient}
        assets={[]}
        prompt="Initial prompt"
        setPrompt={setPrompt}
        canvasApiClient={canvasApiClient as any}
        mossCaptionApiClient={mossCaptionApiClient as any}
      />
    );

    const dropzone = await screen.findByLabelText("Drop or paste image attachment");
    const testFile = createFile("vibe-art.png", 1024);

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [testFile],
        types: ["Files"],
      },
    });

    await screen.findByRole("dialog", { name: /投入画像の用途を選択/ });

    const refRadio = screen.getByRole("radio", { name: /参照画像 \(キャラクター・スタイル\)/ });
    expect(refRadio).not.toBeDisabled();
    await user.click(refRadio);

    // Vibe が選ばれている
    const vibeOption = screen.getByRole("radio", { name: "Vibe" });
    expect(vibeOption).toBeChecked();

    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));

    // generic slot 0 で拒否されることなく upload が成功する
    await waitFor(() => {
      expect(uploadAssetWithMetadata).toHaveBeenCalledWith(testFile, "vibe-art.png");
    });

    expect(screen.queryByText(/選択中のモデルは参照画像に対応していません/)).not.toBeInTheDocument();
    await screen.findByRole("button", { name: /Remove inline image vibe-art.png/i });
    expect(createGeneration).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: /Generate|Make an image|生成/i }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    const request = createGeneration.mock.calls[0][0];
    expect(request.imageSemantics?.vibes).toEqual([expect.objectContaining({ assetId: "ast_vibe_art_png" })]);
    expect(request.attachmentRoles ?? {}).not.toHaveProperty("ast_vibe_art_png");
  });
});

