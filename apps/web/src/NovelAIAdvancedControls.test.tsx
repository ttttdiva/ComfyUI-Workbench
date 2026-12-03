import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it } from "vitest";
import { NovelAIAdvancedControls } from "./NovelAIAdvancedControls";
import type { LibraryAsset } from "./api/coreTypes";
import type {
  ImageGenerationSemantics,
  ImageStructuredCapabilities,
} from "./api/imageGenerationTypes";

const assets: LibraryAsset[] = [1, 2, 3].map((index) => ({
  assetId: `ast_novelai_test_${index}`,
  label: `NovelAI test image ${index}`,
  mediaType: "picture",
  mimeType: "image/png",
  state: "ready",
  checksum: `${index}`.repeat(64),
  contentUrl: `/api/v1/assets/ast_novelai_test_${index}/content`,
  thumbnailUrl: `/api/v1/assets/ast_novelai_test_${index}/thumbnail`,
}));

const emptySemantics = (): ImageGenerationSemantics => ({
  characters: [],
  preserveCharacterOrder: true,
  vibes: [],
});

const v5Full: ImageStructuredCapabilities = {
  multiCharacter: true,
  maxCharacterPrompts: 22,
  characterPositioning: true,
  perCharacterNegativePrompt: true,
  imageToImage: true,
  inpaintMode: "native",
  vibeTransfer: false,
  maxVibes: 0,
  alphaOutput: true,
};

function ControlledControls({
  capabilities,
  providerFamily,
}: {
  capabilities: ImageStructuredCapabilities;
  providerFamily?: string;
}) {
  const [value, setValue] = useState<ImageGenerationSemantics>(emptySemantics());
  return <NovelAIAdvancedControls capabilities={capabilities} providerFamily={providerFamily} assets={assets} value={value} onChange={setValue} />;
}

function UploadControls({ uploadAsset }: { uploadAsset: (file: File) => Promise<string> }) {
  const [value, setValue] = useState<ImageGenerationSemantics>(emptySemantics());
  return <NovelAIAdvancedControls capabilities={v5Full} assets={assets} value={value} onChange={setValue} uploadAsset={uploadAsset} />;
}

describe("NovelAIAdvancedControls", () => {
  it("edits each precise reference independently", async () => {
    const user = userEvent.setup();
    function Controls() {
      const [value, setValue] = useState<ImageGenerationSemantics>(emptySemantics());
      return <><NovelAIAdvancedControls capabilities={v5Full} assets={assets} preciseReferenceAssetIds={assets.slice(0, 2).map((asset) => asset.assetId)} value={value} onChange={setValue} /><output data-testid="precise-state">{JSON.stringify(value.preciseReferences)}</output></>;
    }
    render(<Controls />);
    await user.click(screen.getByText("精密参照", { selector: "summary" }));
    await user.selectOptions(screen.getByRole("combobox", { name: "Precise reference 1 mode" }), "style");
    fireEvent.change(screen.getByRole("slider", { name: "Precise reference 1 strength" }), { target: { value: "0.42" } });
    fireEvent.change(screen.getByRole("slider", { name: "Precise reference 1 fidelity" }), { target: { value: "0.73" } });
    expect(JSON.parse(screen.getByTestId("precise-state").textContent ?? "[]")).toEqual([
      { assetId: assets[0].assetId, mode: "style", strength: 0.42, fidelity: 0.73 },
      { assetId: assets[1].assetId, mode: "character_and_style", strength: 1, fidelity: 1 },
    ]);
  });
  it("exposes V5 outfit mode and controls but not fidelity", async () => {
    const user = userEvent.setup();
    function Controls() {
      const [value, setValue] = useState<ImageGenerationSemantics>(emptySemantics());
      return <><NovelAIAdvancedControls capabilities={{ ...v5Full, preciseReferenceVersion: "v5" }} assets={assets} preciseReferenceAssetIds={assets.slice(0, 2).map((asset) => asset.assetId)} value={value} onChange={setValue} /><output data-testid="precise-state">{JSON.stringify(value.preciseReferences)}</output></>;
    }
    render(<Controls />);
    await user.click(screen.getByText("精密参照", { selector: "summary" }));
    await user.selectOptions(screen.getByRole("combobox", { name: "Precise reference 1 mode" }), "costume");
    const slider = screen.getByRole("slider", { name: "Precise reference 1 strength" });
    expect(slider).toHaveAttribute("max", "5");
    fireEvent.change(slider, { target: { value: "3.5" } });
    expect(screen.queryByRole("slider", { name: "Precise reference 1 fidelity" })).not.toBeInTheDocument();
    expect(screen.queryByRole("checkbox", { name: "Precise reference 1 prefer same outfit" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("checkbox", { name: "Precise reference 2 prefer same outfit" }));
    expect(JSON.parse(screen.getByTestId("precise-state").textContent ?? "[]")).toEqual([
      { assetId: assets[0].assetId, mode: "costume", strength: 3.5, fidelity: 1 },
      { assetId: assets[1].assetId, mode: "character_and_style", strength: 1, fidelity: 1, preferSameOutfit: false },
    ]);
  });
  it("exposes the V5 Full character, edit, positioning, and alpha surfaces with a 22-character cap", async () => {
    const user = userEvent.setup();
    render(<ControlledControls capabilities={v5Full} />);

    const characters = screen.getByRole("region", { name: "Characters" });
    expect(characters).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Add character" })).toBeEnabled();
    expect(screen.getByRole("combobox", { name: "Image guidance mode" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "Image to Image" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "Inpaint" })).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Vibe Transfer" })).not.toBeInTheDocument();
    expect(screen.queryByText("Use an image asset for img2img or inpainting.")).not.toBeInTheDocument();
    const guidanceHelp = screen.getByRole("button", { name: "参照画像の説明" });
    const guidanceDetails = guidanceHelp.closest("details") as HTMLDetailsElement | null;
    expect(guidanceDetails?.open).toBe(false);
    await user.click(guidanceHelp);
    expect(guidanceDetails?.open).toBe(false);
    expect(screen.getByRole("dialog", { name: "参照画像の説明" })).toHaveTextContent("Use an image asset for img2img or inpainting.");
    await user.keyboard("{Escape}");
    guidanceHelp.focus();
    await user.keyboard("{Enter}");
    expect(guidanceDetails?.open).toBe(false);
    await user.keyboard("{Escape}");
    guidanceHelp.focus();
    await user.keyboard("{Space}");
    expect(guidanceDetails?.open).toBe(false);
    await user.keyboard("{Escape}");
    const guidanceSummary = guidanceDetails?.querySelector("summary");
    expect(guidanceSummary).not.toBeNull();
    await user.click(guidanceSummary!);
    expect(guidanceDetails?.open).toBe(true);
    await user.click(guidanceSummary!);
    expect(guidanceDetails?.open).toBe(false);
    expect(screen.getByRole("region", { name: "Alpha output" })).not.toHaveTextContent("transparent background");
    await user.click(screen.getByRole("button", { name: "Alpha outputの説明" }));
    expect(screen.getByRole("dialog", { name: "Alpha outputの説明" })).toHaveTextContent("transparent background");
    await user.keyboard("{Escape}");

    const addCharacter = screen.getByRole("button", { name: "Add character" });
    await user.click(addCharacter);
    const positive = screen.getByRole("textbox", { name: "Character 1 positive prompt" });
    const negative = screen.getByRole("textbox", { name: "Character 1 undesired content" });
    await user.type(positive, "girl, red hair");
    await user.type(negative, "blue hair");
    expect(positive).toHaveValue("girl, red hair");
    expect(negative).toHaveValue("blue hair");

    await user.click(screen.getByRole("button", { name: "カスタム" }));
    const pad = screen.getByRole("button", { name: "Character 1 position" });
    Object.defineProperty(pad, "getBoundingClientRect", {
      configurable: true,
      value: () => ({ left: 10, top: 20, width: 100, height: 100, right: 110, bottom: 120 }),
    });
    fireEvent.click(pad, { clientX: 30, clientY: 70 });
    expect(screen.getByText("x: 0.20 · y: 0.50")).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("group", { name: "Character position grid" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Open character position grid" })).toHaveFocus();
    await user.click(screen.getByRole("button", { name: "AIにおまかせ" }));
    expect(screen.getByRole("button", { name: "AIにおまかせ" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.queryByText("x: 0.20 · y: 0.50")).not.toBeInTheDocument();

    for (let index = 1; index < 22; index += 1) await user.click(addCharacter);
    expect(characters.querySelectorAll(".image-character-card")).toHaveLength(22);
    expect(addCharacter).toBeDisabled();
  });

  it("shows the V5 Curated inpaint fallback notice", async () => {
    const user = userEvent.setup();
    render(<ControlledControls capabilities={{ ...v5Full, inpaintMode: "fallback" }} providerFamily="novelai" />);
    await user.selectOptions(screen.getByRole("combobox", { name: "Image guidance mode" }), "inpaint");
    expect(screen.getByRole("button", { name: "Inpaint fallbackの説明" })).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "Add original image" })).toBeChecked();
  });

  it("does not show the NovelAI fallback copy for a non-NovelAI provider", async () => {
    const user = userEvent.setup();
    render(<ControlledControls capabilities={{ ...v5Full, inpaintMode: "fallback" }} providerFamily="local" />);
    await user.selectOptions(screen.getByRole("combobox", { name: "Image guidance mode" }), "inpaint");
    expect(screen.queryByText(/V5 Curated inpainting currently uses/i)).not.toBeInTheDocument();
  });

  it("exposes V4.5's six-character cap and editable Vibe Transfer references", async () => {
    const user = userEvent.setup();
    render(<ControlledControls capabilities={{ ...v5Full, maxCharacterPrompts: 6, vibeTransfer: true, maxVibes: 16, alphaOutput: false }} />);

    const addCharacter = screen.getByRole("button", { name: "Add character" });
    for (let index = 0; index < 6; index += 1) await user.click(addCharacter);
    expect(screen.getAllByText(/^Character \d+$/)).toHaveLength(6);
    expect(addCharacter).toBeDisabled();

    const vibes = screen.getByRole("region", { name: "Vibe Transfer" });
    expect(within(vibes).queryByText(/total reference strength/i)).not.toBeInTheDocument();
    const vibeHelp = screen.getByRole("button", { name: "Vibe Transferの説明" });
    const vibeDetails = vibeHelp.closest("details") as HTMLDetailsElement | null;
    expect(vibeDetails?.open).toBe(false);
    await user.click(vibeHelp);
    expect(vibeDetails?.open).toBe(false);
    expect(screen.getByRole("dialog", { name: "Vibe Transferの説明" })).toHaveTextContent(/total reference strength/i);
    await user.keyboard("{Escape}");
    const addVibe = within(vibes).getByRole("button", { name: "Add vibe" });
    await user.click(addVibe);
    await user.click(addVibe);
    expect(within(vibes).getAllByText(/^Vibe \d+$/)).toHaveLength(2);
    const information = within(vibes).getByRole("slider", { name: "Vibe 1 information extracted" });
    const strength = within(vibes).getByRole("slider", { name: "Vibe 1 strength" });
    fireEvent.change(information, { target: { value: "0.42" } });
    fireEvent.change(strength, { target: { value: "0.73" } });
    expect(information).toHaveValue("0.42");
    expect(strength).toHaveValue("0.73");
  });

  it("surfaces upload failures inside the form instead of leaking an unhandled rejection", async () => {
    const user = userEvent.setup();
    const uploadAsset = async () => { throw new Error("upload unavailable"); };
    render(<UploadControls uploadAsset={uploadAsset} />);
    await user.selectOptions(screen.getByRole("combobox", { name: "Image guidance mode" }), "image-to-image");
    const file = new File(["image"], "reference.png", { type: "image/png" });
    await user.upload(screen.getByLabelText("Upload Image to Image source"), file);
    expect(await screen.findByRole("alert")).toHaveTextContent(/could not be uploaded/i);
  });
});
