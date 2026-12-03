import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { NovelAIAdvancedControls, describeCharacterPosition } from "./NovelAIAdvancedControls";
import { executableImageSemantics } from "./ImageGenerationComposer";
import { snakeImageSemantics } from "./api/imageGenerationSemantics";
import type { ImageGenerationSemantics, ImageStructuredCapabilities } from "./api/imageGenerationTypes";

const caps: ImageStructuredCapabilities = {
  multiCharacter: true,
  maxCharacterPrompts: 6,
  characterPositioning: true,
  perCharacterNegativePrompt: true,
  imageToImage: false,
  inpaintMode: "unsupported",
  vibeTransfer: false,
  maxVibes: 0,
  alphaOutput: false,
};

function Harness({ initial, onEditCharacterSlot }: { initial: ImageGenerationSemantics; onEditCharacterSlot?: (role: string, slot: number) => void }) {
  const [value, setValue] = useState(initial);
  return <>
    <NovelAIAdvancedControls
      capabilities={caps}
      assets={[]}
      value={value}
      onChange={setValue}
      characterSlots={[{ slotIndex: 1, items: [{ role: "character", roleLabel: "Character", label: "Aoi" }, { role: "outfit", roleLabel: "Outfit", label: "School uniform" }] }]}
      onEditCharacterSlot={onEditCharacterSlot}
    />
    <output data-testid="json">{JSON.stringify(value.characters)}</output>
  </>;
}

describe("character cards", () => {
  it("edits an optional name and keeps it out of empty requests", async () => {
    const user = userEvent.setup();
    render(<Harness initial={{ characters: [{ prompt: "1girl", negativePrompt: "", position: { x: 0.2, y: 0.5 } }], preserveCharacterOrder: true, vibes: [] }} />);
    await user.type(screen.getByRole("textbox", { name: "Character 1 name" }), "Mika");
    expect(screen.getByRole("article", { name: "Character 1: Mika" })).toBeInTheDocument();
    expect(JSON.parse(screen.getByTestId("json").textContent ?? "[]")[0].label).toBe("Mika");
    expect(screen.getByText("left")).toBeInTheDocument();
    await user.clear(screen.getByRole("textbox", { name: "Character 1 name" }));
    expect(JSON.parse(screen.getByTestId("json").textContent ?? "[]")[0].label).toBeUndefined();
  });

  it("shows Prompt Library slots per character without flattening them", async () => {
    const user = userEvent.setup();
    const onEdit = vi.fn();
    render(<Harness initial={{ characters: [], preserveCharacterOrder: true, vibes: [] }} onEditCharacterSlot={onEdit} />);
    const card = screen.getByRole("article", { name: "Prompt Library character 2" });
    expect(card).toHaveTextContent("Character: Aoi");
    await user.click(screen.getByRole("button", { name: "Change Outfit for character 2: School uniform" }));
    expect(onEdit).toHaveBeenCalledWith("outfit", 1);
    expect(screen.queryByText("No character prompts yet.")).not.toBeInTheDocument();
  });

  it("describes positions in plain words", () => {
    expect(describeCharacterPosition(undefined)).toBe("AI placement");
    expect(describeCharacterPosition({ x: 0.5, y: 0.5 })).toBe("center");
    expect(describeCharacterPosition({ x: 0.9, y: 0.1 })).toBe("top right");
  });
});

describe("executable character semantics", () => {
  it("strips comment lines and drops fully commented characters", () => {
    const result = executableImageSemantics({
      characters: [
        { label: "A", prompt: "1girl\n// red hair", negativePrompt: "// none" },
        { prompt: "// disabled character" },
      ],
      preserveCharacterOrder: true,
      vibes: [],
    });
    expect(result.characters).toEqual([{ label: "A", prompt: "1girl", negativePrompt: "" }]);
  });

  it("serializes the label only when present", () => {
    const body = snakeImageSemantics({ characters: [{ prompt: "a" }, { label: " Mika ", prompt: "b" }], preserveCharacterOrder: true, vibes: [] });
    const characters = body?.characters as Array<Record<string, unknown>>;
    expect(characters[0]).not.toHaveProperty("label");
    expect(characters[1].label).toBe("Mika");
  });
});
