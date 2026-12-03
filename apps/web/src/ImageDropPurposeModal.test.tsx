import { render, screen, fireEvent } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ImageDropPurposeModal } from "./ImageDropPurposeModal";
import type { ImageModelSelection, ImageControlSpec } from "./api/imageGenerationTypes";

describe("ImageDropPurposeModal", () => {
  const createFile = (name: string, size = 1024, type = "image/png"): File => {
    const buffer = new Uint8Array(size);
    return new File([buffer], name, { type });
  };

  it("画像モデルの対応状況に関係なく画風素材として登録できる", async () => {
    const user = userEvent.setup();
    const onApply = vi.fn();
    render(<ImageDropPurposeModal open files={[createFile("style.png")]} onClose={vi.fn()} onApply={onApply} />);

    expect(screen.getByRole("radio", { name: "素材として登録" })).toBeChecked();
    await user.click(screen.getByRole("radio", { name: "画風" }));
    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));
    expect(onApply).toHaveBeenCalledWith({ purpose: "material", referenceSubtype: undefined, tagEstimationEngine: undefined, materialCategory: "style" });
  });

  const dummyAnimaModel: ImageModelSelection = {
    imageModelSelectionId: "ims_anima_preview",
    label: "Anima Pencil-XL · Local ComfyUI",
    group: "Local ComfyUI",
    transport: "local",
    providerFamily: "comfy",
    defaultForProvider: true,
    available: true,
    issues: [],
    controls: [],
    defaults: {},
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

  const dummyAnimaControls: ImageControlSpec[] = [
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
  ];

  const dummyNovelAIModel: ImageModelSelection = {
    imageModelSelectionId: "ims_novelai_v3",
    label: "NovelAI V3",
    group: "NovelAI",
    transport: "api",
    providerFamily: "novelai",
    defaultForProvider: false,
    available: true,
    issues: [],
    controls: [],
    defaults: {},
    maxReferenceAssets: 3,
    maxInputAssets: 3,
    structuredCapabilities: {
      multiCharacter: true,
      maxCharacterPrompts: 4,
      characterPositioning: false,
      perCharacterNegativePrompt: false,
      imageToImage: true,
      inpaintMode: "native",
      vibeTransfer: true,
      maxVibes: 3,
      alphaOutput: true,
    },
  };

  const dummyRestrictedModel: ImageModelSelection = {
    imageModelSelectionId: "ims_text_only",
    label: "Text Only Model",
    group: "Experimental",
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

  it("renders modal with file information and model label when open", () => {
    const file = createFile("character-draft.png", 2048);
    const onClose = vi.fn();
    const onApply = vi.fn();

    render(
      <ImageDropPurposeModal
        open={true}
        files={[file]}
        selectedImageModel={dummyAnimaModel}
        modelControls={dummyAnimaControls}
        onClose={onClose}
        onApply={onApply}
      />
    );

    expect(screen.getByRole("dialog", { name: /投入画像の用途を選択/ })).toBeInTheDocument();
    expect(screen.getByText("character-draft.png")).toBeInTheDocument();
    expect(screen.getByText("2.0 KB")).toBeInTheDocument();
    expect(screen.getByText(/Anima Pencil-XL/)).toBeInTheDocument();
  });

  it("handles cancel button, close button, and escape key to close without applying", async () => {
    const user = userEvent.setup();
    const file = createFile("test.png");
    const onClose = vi.fn();
    const onApply = vi.fn();

    render(
      <ImageDropPurposeModal
        open={true}
        files={[file]}
        selectedImageModel={dummyAnimaModel}
        onClose={onClose}
        onApply={onApply}
      />
    );

    // Cancel button
    const cancelBtn = screen.getByRole("button", { name: "キャンセル" });
    await user.click(cancelBtn);
    expect(onClose).toHaveBeenCalledTimes(1);
    expect(onApply).not.toHaveBeenCalled();

    // Close button (×)
    const closeBtn = screen.getByRole("button", { name: "Close" });
    await user.click(closeBtn);
    expect(onClose).toHaveBeenCalledTimes(2);

    // Escape key
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(3);
    expect(onApply).not.toHaveBeenCalled();
  });

  it("displays multiple files cleanly without long paragraph text", () => {
    const file1 = createFile("face.png", 1024);
    const file2 = createFile("costume.png", 2048);

    render(
      <ImageDropPurposeModal
        open={true}
        files={[file1, file2]}
        selectedImageModel={dummyAnimaModel}
        onClose={vi.fn()}
        onApply={vi.fn()}
      />
    );

    expect(screen.getByText(/投入画像 \(2件\)/)).toBeInTheDocument();
    expect(screen.getByText("face.png")).toBeInTheDocument();
    expect(screen.getByText("costume.png")).toBeInTheDocument();
  });

  it("disables tag estimation when both tagger and vision are unavailable", () => {
    const file = createFile("input.png");

    render(
      <ImageDropPurposeModal
        open={true}
        files={[file]}
        selectedImageModel={dummyAnimaModel}
        taggerAvailable={false}
        visionAvailable={false}
        onClose={vi.fn()}
        onApply={vi.fn()}
      />
    );

    const tagRadio = screen.getByRole("radio", { name: /タグ・キャプション推定/ });
    expect(tagRadio).toBeDisabled();
    expect(screen.getByText("解析機能未接続")).toBeInTheDocument();
  });

  it("enables tag estimation when tagger or vision is available and allows choosing engine", async () => {
    const user = userEvent.setup();
    const file = createFile("sample.png");
    const onApply = vi.fn();

    render(
      <ImageDropPurposeModal
        open={true}
        files={[file]}
        selectedImageModel={dummyAnimaModel}
        taggerAvailable={true}
        visionAvailable={true}
        onClose={vi.fn()}
        onApply={onApply}
      />
    );

    const tagRadio = screen.getByRole("radio", { name: /タグ・キャプション推定/ });
    expect(tagRadio).not.toBeDisabled();
    await user.click(tagRadio);

    // 方式の選択肢が表示される
    expect(screen.getByText("CL Tagger v2 (タグ候補)")).toBeInTheDocument();
    expect(screen.getByText("Vision (MOSS Caption)")).toBeInTheDocument();

    // Vision を選択
    const visionRadio = screen.getByRole("radio", { name: /Vision \(MOSS Caption\)/ });
    await user.click(visionRadio);
    expect(visionRadio).toBeChecked();

    // 適用
    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));
    expect(onApply).toHaveBeenCalledWith({
      purpose: "tag-estimation",
      referenceSubtype: undefined,
      tagEstimationEngine: "vision",
    });
  });

  it("disables Vision option if only tagger is available", async () => {
    const user = userEvent.setup();
    const file = createFile("sample.png");

    render(
      <ImageDropPurposeModal
        open={true}
        files={[file]}
        selectedImageModel={dummyAnimaModel}
        taggerAvailable={true}
        visionAvailable={false}
        onClose={vi.fn()}
        onApply={vi.fn()}
      />
    );

    const tagRadio = screen.getByRole("radio", { name: /タグ・キャプション推定/ });
    await user.click(tagRadio);

    const taggerOption = screen.getByRole("radio", { name: /CL Tagger v2 \(タグ候補\)/ });
    const visionOption = screen.getByRole("radio", { name: /Vision \(MOSS Caption\)/ });

    expect(taggerOption).not.toBeDisabled();
    expect(visionOption).toBeDisabled();
  });

  it("shows disabled states and badges for unsupported model capabilities", () => {
    const file = createFile("input.png");

    render(
      <ImageDropPurposeModal
        open={true}
        files={[file]}
        selectedImageModel={dummyRestrictedModel}
        taggerAvailable={false}
        visionAvailable={false}
        onClose={vi.fn()}
        onApply={vi.fn()}
      />
    );

    const i2iRadio = screen.getByRole("radio", { name: /画像から画像へ \(i2i\)/ });
    expect(i2iRadio).toBeDisabled();

    const inpaintRadio = screen.getByRole("radio", { name: /インペイント \(部分修正\)/ });
    expect(inpaintRadio).toBeDisabled();

    const refRadio = screen.getByRole("radio", { name: /参照画像 \(キャラクター・スタイル\)/ });
    expect(refRadio).toBeDisabled();

    const tagRadio = screen.getByRole("radio", { name: /タグ・キャプション推定/ });
    expect(tagRadio).toBeDisabled();
  });

  it("presents registered Anima reference methods (AnimaRef, SnapRef, Anytest) for Anima model", async () => {
    const user = userEvent.setup();
    const file = createFile("chara.png");
    const onApply = vi.fn();

    render(
      <ImageDropPurposeModal
        open={true}
        files={[file]}
        selectedImageModel={dummyAnimaModel}
        modelControls={dummyAnimaControls}
        onClose={vi.fn()}
        onApply={onApply}
      />
    );

    const refRadio = screen.getByRole("radio", { name: /参照画像 \(キャラクター・スタイル\)/ });
    await user.click(refRadio);

    // SnapRef, AnimaRef, Anytest が選択肢に表示される
    expect(screen.getByText("SnapRef")).toBeInTheDocument();
    expect(screen.getByText("Anima Ref Adapter v2")).toBeInTheDocument();
    expect(screen.getByText("Anima Kawai LLLite")).toBeInTheDocument();
    expect(screen.getByText("Anytest")).toBeInTheDocument();

    // SnapRef を選択
    const snaprefOption = screen.getByRole("radio", { name: "SnapRef" });
    await user.click(snaprefOption);
    expect(snaprefOption).toBeChecked();

    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));
    expect(onApply).toHaveBeenCalledWith({
      purpose: "reference",
      referenceSubtype: "snapref",
      tagEstimationEngine: undefined,
    });
  });

  it("presents Vibe and generic reference for NovelAI model", async () => {
    const user = userEvent.setup();
    const file = createFile("style.png");
    const onApply = vi.fn();

    render(
      <ImageDropPurposeModal
        open={true}
        files={[file]}
        selectedImageModel={dummyNovelAIModel}
        onClose={vi.fn()}
        onApply={onApply}
      />
    );

    const refRadio = screen.getByRole("radio", { name: /参照画像 \(キャラクター・スタイル\)/ });
    await user.click(refRadio);

    expect(screen.getByText("Vibe")).toBeInTheDocument();
    expect(screen.getByText("通常参照")).toBeInTheDocument();

    const vibeOption = screen.getByRole("radio", { name: "Vibe" });
    await user.click(vibeOption);

    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));
    expect(onApply).toHaveBeenCalledWith({
      purpose: "reference",
      referenceSubtype: "vibe",
      tagEstimationEngine: undefined,
    });
  });

  it("allows selecting i2i and inpaint when model supports them", async () => {
    const user = userEvent.setup();
    const file = createFile("base.png");
    const onApply = vi.fn();

    render(
      <ImageDropPurposeModal
        open={true}
        files={[file]}
        selectedImageModel={dummyAnimaModel}
        modelControls={dummyAnimaControls}
        onClose={vi.fn()}
        onApply={onApply}
      />
    );

    const i2iRadio = screen.getByRole("radio", { name: /画像から画像へ \(i2i\)/ });
    expect(i2iRadio).toBeChecked();

    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));
    expect(onApply).toHaveBeenCalledWith({
      purpose: "image-to-image",
      referenceSubtype: undefined,
      tagEstimationEngine: undefined,
    });

    onApply.mockClear();

    // Inpaint
    const inpaintRadio = screen.getByRole("radio", { name: /インペイント \(部分修正\)/ });
    await user.click(inpaintRadio);
    expect(inpaintRadio).toBeChecked();

    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));
    expect(onApply).toHaveBeenCalledWith({
      purpose: "inpaint",
      referenceSubtype: undefined,
      tagEstimationEngine: undefined,
    });
  });

  it("enables reference category for Vibe-only model (supportsVibe=true, maxReferenceAssets=0) and disables generic reference", async () => {
    const user = userEvent.setup();
    const vibeOnlyModel: ImageModelSelection = {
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
      maxInputAssets: 2,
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

    const file = createFile("style.png");
    const onApply = vi.fn();

    render(
      <ImageDropPurposeModal
        open={true}
        files={[file]}
        selectedImageModel={vibeOnlyModel}
        onClose={vi.fn()}
        onApply={onApply}
      />
    );

    const refRadio = screen.getByRole("radio", { name: /参照画像 \(キャラクター・スタイル\)/ });
    expect(refRadio).not.toBeDisabled();
    await user.click(refRadio);

    const vibeOption = screen.getByRole("radio", { name: "Vibe" });
    const genericOption = screen.queryByRole("radio", { name: "通常参照" });

    expect(vibeOption).not.toBeDisabled();
    expect(genericOption).not.toBeInTheDocument();

    await user.click(vibeOption);
    expect(vibeOption).toBeChecked();

    await user.click(screen.getByRole("button", { name: "この用途で使用する" }));
    expect(onApply).toHaveBeenCalledWith({
      purpose: "reference",
      referenceSubtype: "vibe",
      tagEstimationEngine: undefined,
    });
  });
});

