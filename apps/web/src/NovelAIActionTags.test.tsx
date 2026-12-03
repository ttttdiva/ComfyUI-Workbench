import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it } from "vitest";
import {
  NovelAIAdvancedControls,
  novelAiActionTagIssue,
} from "./NovelAIAdvancedControls";
import type {
  ImageGenerationSemantics,
  ImageStructuredCapabilities,
} from "./api/imageGenerationTypes";

const capabilities: ImageStructuredCapabilities = {
  multiCharacter: true,
  maxCharacterPrompts: 6,
  characterPositioning: false,
  characterActionTags: true,
  perCharacterNegativePrompt: true,
  imageToImage: false,
  inpaintMode: "unsupported",
  vibeTransfer: false,
  maxVibes: 0,
  alphaOutput: false,
};

const emptySemantics = (): ImageGenerationSemantics => ({
  characters: [],
  preserveCharacterOrder: true,
  vibes: [],
});

function Harness() {
  const [value, setValue] = useState<ImageGenerationSemantics>(emptySemantics());
  return <>
    <NovelAIAdvancedControls
      capabilities={capabilities}
      assets={[]}
      value={value}
      onChange={setValue}
    />
    <output data-testid="characters">{JSON.stringify(value.characters)}</output>
  </>;
}

describe("NovelAI action tags", () => {
  it("keeps raw source/target strings in character order and explains the syntax in a popover", async () => {
    const user = userEvent.setup();
    render(<Harness />);

    await user.click(screen.getByRole("button", { name: "Add character" }));
    await user.click(screen.getByRole("button", { name: "Add action tag for Character 1" }));
    await user.type(screen.getByRole("textbox", { name: "Character 1 action tag 1" }), "source#smiling");
    await user.click(screen.getByRole("button", { name: "Add action tag for Character 1" }));
    await user.type(screen.getByRole("textbox", { name: "Character 1 action tag 2" }), "target#pointing at another");

    const characters = JSON.parse(screen.getByTestId("characters").textContent ?? "[]") as Array<Record<string, unknown>>;
    expect(characters[0].actionTags).toEqual(["source#smiling", "target#pointing at another"]);

    const help = screen.getByRole("button", { name: "Character 1 action tagsの説明" });
    await user.click(help);
    expect(screen.getByRole("dialog", { name: "Character 1 action tagsの説明" })).toHaveTextContent("does not complete tag bodies");
  });

  it("shows an error for malformed input without completing the tag body", async () => {
    const user = userEvent.setup();
    render(<Harness />);

    await user.click(screen.getByRole("button", { name: "Add character" }));
    await user.click(screen.getByRole("button", { name: "Add action tag for Character 1" }));
    const input = screen.getByRole("textbox", { name: "Character 1 action tag 1" });
    await user.type(input, "hug");

    expect(input).toHaveValue("hug");
    expect(screen.getByRole("alert")).toHaveTextContent("source#, target#, or mutual#");
    expect(novelAiActionTagIssue("source#smiling")).toBeUndefined();
    expect(novelAiActionTagIssue("hug")).toMatch(/source#/);
  });
});
