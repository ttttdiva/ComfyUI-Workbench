import { useState } from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { createFakeTagDictionaryApiClient } from "./api/tagDictionaryClient";
import { PromptAssistProvider, PromptAssistTextarea, promptSpelling, promptWeightSyntaxFor } from "./PromptAssist";
import type { PromptWeightSyntax } from "./promptText";

function Harness({ initial = "", syntax = "a1111", withDictionary = true }: { initial?: string; syntax?: PromptWeightSyntax; withDictionary?: boolean }) {
  const [value, setValue] = useState(initial);
  return <PromptAssistProvider value={{ tagDictionary: withDictionary ? createFakeTagDictionaryApiClient() : undefined, weightSyntax: syntax }}>
    <PromptAssistTextarea aria-label="Prompt" label="Prompt" value={value} onValueChange={setValue} />
    <output data-testid="value">{value}</output>
  </PromptAssistProvider>;
}

describe("PromptAssistTextarea autocomplete", () => {
  it("suggests dictionary tags and inserts the prompt spelling with Enter", async () => {
    const user = userEvent.setup();
    render(<Harness initial="1girl, " />);
    const input = screen.getByRole("textbox", { name: "Prompt" });
    await user.click(input);
    await user.keyboard("{End}blue h");
    const listbox = await screen.findByRole("listbox", { name: "Tag suggestions" });
    expect(listbox).toHaveTextContent("blue hair");
    expect(input).toHaveAttribute("aria-expanded", "true");
    await user.keyboard("{Enter}");
    expect(screen.getByTestId("value").textContent).toBe("1girl, blue hair, ");
    expect(screen.queryByRole("listbox", { name: "Tag suggestions" })).not.toBeInTheDocument();
  });

  it("matches Japanese aliases and closes on Escape without changing text", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    const input = screen.getByRole("textbox", { name: "Prompt" });
    await user.click(input);
    await user.keyboard("金");
    const option = await screen.findByRole("option", { name: /blonde hair/ });
    expect(option).toHaveTextContent("金髪");
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("listbox", { name: "Tag suggestions" })).not.toBeInTheDocument();
    expect(screen.getByTestId("value").textContent).toBe("金");
  });

  it("does not query without a dictionary", async () => {
    const user = userEvent.setup();
    render(<Harness withDictionary={false} />);
    await user.type(screen.getByRole("textbox", { name: "Prompt" }), "blue");
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 200)); });
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
  });
});

describe("Prompt Tools panel", () => {
  it("is hidden until requested, then dedupes and can undo", async () => {
    const user = userEvent.setup();
    render(<Harness initial="1girl, smile, Smile, (smile:1.2)" />);
    expect(screen.queryByRole("toolbar")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Edit tools" }));
    await user.click(screen.getByRole("button", { name: "Dedupe" }));
    expect(screen.getByTestId("value").textContent).toBe("1girl, smile");
    expect(screen.getByText("Removed 2 duplicate tags")).toHaveAttribute("role", "status");
    await user.click(screen.getByRole("button", { name: "Undo tool" }));
    expect(screen.getByTestId("value").textContent).toBe("1girl, smile, Smile, (smile:1.2)");
  });

  it("searches and replaces all matches", async () => {
    const user = userEvent.setup();
    render(<Harness initial="cat, black cat, dog" />);
    await user.click(screen.getByRole("button", { name: "Edit tools" }));
    await user.type(screen.getByLabelText("Find"), "cat");
    expect(screen.getByText("1/2")).toBeInTheDocument();
    await user.type(screen.getByLabelText("Replace with"), "fox");
    await user.click(screen.getByRole("button", { name: "Replace all" }));
    expect(screen.getByTestId("value").textContent).toBe("fox, black fox, dog");
  });

  it("loads related tags for the tag at the cursor and inserts one", async () => {
    const user = userEvent.setup();
    render(<Harness initial="blue hair" />);
    const input = screen.getByRole("textbox", { name: "Prompt" }) as HTMLTextAreaElement;
    input.setSelectionRange(4, 4);
    await user.click(screen.getByRole("button", { name: "Edit tools" }));
    input.setSelectionRange(4, 4);
    await user.click(screen.getByRole("button", { name: "Related tags" }));
    const chip = await screen.findByRole("button", { name: "+ blue eyes" });
    await user.click(chip);
    expect(screen.getByTestId("value").textContent).toBe("blue hair, blue eyes");
  });
});

describe("prompt keyboard shortcuts", () => {
  it("adjusts weight with Ctrl+ArrowUp and toggles comments with Ctrl+/", async () => {
    render(<Harness initial={"smile\nsad"} />);
    const input = screen.getByRole("textbox", { name: "Prompt" }) as HTMLTextAreaElement;
    input.setSelectionRange(2, 2);
    fireEvent.keyDown(input, { key: "ArrowUp", ctrlKey: true });
    expect(screen.getByTestId("value").textContent).toBe("(smile:1.1)\nsad");
    input.setSelectionRange(0, 0);
    fireEvent.keyDown(input, { key: "/", ctrlKey: true });
    await waitFor(() => expect(screen.getByTestId("value").textContent).toBe("// (smile:1.1)\nsad"));
  });

  it("uses NovelAI numeric weights when the provider is NovelAI", () => {
    expect(promptWeightSyntaxFor("NovelAI")).toBe("novelai");
    expect(promptWeightSyntaxFor("comfy")).toBe("a1111");
    render(<Harness initial="smile" syntax="novelai" />);
    const input = screen.getByRole("textbox", { name: "Prompt" }) as HTMLTextAreaElement;
    input.setSelectionRange(1, 1);
    fireEvent.keyDown(input, { key: "ArrowUp", ctrlKey: true });
    expect(screen.getByTestId("value").textContent).toBe("1.1::smile::");
  });

  it("escapes parentheses only for A1111-style prompts", () => {
    expect(promptSpelling({ display: "cosplay (genshin)" }, "a1111")).toBe("cosplay \\(genshin\\)");
    expect(promptSpelling({ display: "cosplay (genshin)" }, "novelai")).toBe("cosplay (genshin)");
  });
});

describe("fake tag dictionary client", () => {
  it("mirrors favorite ranking and related exclusion", async () => {
    const client = createFakeTagDictionaryApiClient();
    await client.setFavorite("blush", true);
    expect((await client.suggest("bl"))[0].name).toBe("blush");
    const related = await client.related(["1girl", "solo"]);
    expect(related.map((item) => item.name)).not.toContain("1girl");
    const spy = vi.fn();
    await client.remove("blush").then(spy);
    expect(spy).toHaveBeenCalled();
  });
});
