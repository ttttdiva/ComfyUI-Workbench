import { useState } from "react";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { createFakeVariationProgramApiClient, fakeExpandTemplate } from "./api/variationProgramClient";
import type { PromptComponent } from "./api/variationProgramTypes";
import { createFakeTagDictionaryApiClient } from "./api/tagDictionaryClient";
import { WildcardManager, choiceTemplateToLines, linesToChoiceTemplate } from "./WildcardManager";
import { WildcardBatchDialog, batchSeeds, hasWildcardSyntax } from "./WildcardBatchDialog";
import { TagDictionaryManager } from "./TagDictionaryManager";

function ManagerHarness({ client }: { client: ReturnType<typeof createFakeVariationProgramApiClient> }) {
  const [components, setComponents] = useState<PromptComponent[]>([]);
  return <WildcardManager apiClient={client} components={components} onComponentsChange={setComponents} />;
}

describe("wildcard template helpers", () => {
  it("round-trips simple choices and keeps complex templates raw", () => {
    expect(choiceTemplateToLines("{red|blue\\|green|{a|b}}")).toEqual(["red", "blue|green", "{a|b}"]);
    expect(choiceTemplateToLines("{2$$a|b}")).toBeUndefined();
    expect(choiceTemplateToLines("{@a|b}")).toBeUndefined();
    expect(choiceTemplateToLines("single")).toEqual(["single"]);
    expect(linesToChoiceTemplate("# comment\nred\n\nblue|green\n")).toBe("{red|blue\\|green}");
    expect(linesToChoiceTemplate("only")).toBe("only");
  });

  it("detects wildcard syntax and plans seeds", () => {
    expect(hasWildcardSyntax("1girl, __wildcards/pose__")).toBe(true);
    expect(hasWildcardSyntax("{@red|blue} hair")).toBe(true);
    expect(hasWildcardSyntax("{best quality}, 1girl")).toBe(false);
    expect(hasWildcardSyntax("// {a|b}\nplain")).toBe(false);
    expect(batchSeeds(3, "increment", 10)).toEqual([10, 11, 12]);
    expect(batchSeeds(2, "fixed", 5)).toEqual([5, 5]);
    expect(batchSeeds(2, "random", 5)).toEqual([undefined, undefined]);
  });

  it("fake expansion enumerates sequential choices", () => {
    const result = fakeExpandTemplate("__@c__ {@x|y}", { c: "{red|blue}" }, { mode: "sequential", count: 10 });
    expect(result.sequentialTotal).toBe(4);
    expect(result.items.map((item) => item.prompt)).toEqual(["red x", "blue x", "red y", "blue y"]);
  });
});

describe("WildcardManager", () => {
  it("creates a wildcard from lines, previews it, saves a revision and archives it", async () => {
    const user = userEvent.setup();
    render(<ManagerHarness client={createFakeVariationProgramApiClient()} />);
    await user.click(screen.getByText("Wildcards"));
    const editor = screen.getByRole("form", { name: "Wildcard editor" });
    const namespace = within(editor).getByLabelText("Namespace");
    await user.clear(namespace);
    await user.type(namespace, "wildcards/colors");
    await user.type(within(editor).getByLabelText(/Options/), "red{enter}blue");
    await user.click(within(editor).getByRole("button", { name: "Create wildcard" }));
    expect(await screen.findByText("Created __wildcards/colors__")).toBeInTheDocument();
    expect(within(screen.getByRole("list", { name: "Wildcard list" })).getByText("__wildcards/colors__ · r1")).toBeInTheDocument();
    await user.click(within(editor).getByRole("button", { name: "Preview" }));
    const preview = await screen.findByRole("list", { name: "Wildcard preview" });
    expect(preview).toHaveTextContent("red");
    expect(preview).toHaveTextContent("blue");
    await user.type(within(editor).getByLabelText(/Options/), "{enter}green");
    await user.click(within(editor).getByRole("button", { name: "Save revision" }));
    expect(await screen.findByText("Saved revision 2")).toBeInTheDocument();
    await user.click(within(editor).getByRole("button", { name: "Delete (archive)" }));
    expect(await screen.findByText(/Archived __wildcards\/colors__/)).toBeInTheDocument();
    expect(within(screen.getByRole("list", { name: "Wildcard list" })).queryByText(/wildcards\/colors/)).not.toBeInTheDocument();
  });

  it("previews a TXT import before creating anything", async () => {
    const user = userEvent.setup();
    const client = createFakeVariationProgramApiClient();
    const bulk = vi.spyOn(client, "bulkCreateComponents");
    render(<ManagerHarness client={client} />);
    await user.click(screen.getByText("Wildcards"));
    const file = new File(["sitting\nstanding\n"], "poses.txt", { type: "text/plain" });
    await user.upload(screen.getByLabelText("Wildcard file"), file);
    const preview = await screen.findByLabelText("Wildcard import preview");
    expect(preview).toHaveTextContent("__wildcards/poses__ · 2 options · new");
    expect(bulk).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: "Import 1" }));
    expect(bulk).toHaveBeenCalledTimes(1);
    expect(await screen.findByText(/Imported 1 new/)).toBeInTheDocument();
  });
});

describe("WildcardBatchDialog", () => {
  it("previews expanded prompts with summary and queues only after confirmation", async () => {
    const user = userEvent.setup();
    const client = { expandTemplate: vi.fn(async () => ({ items: [{ ordinal: 0, prompt: "red cat", references: [] }, { ordinal: 1, prompt: "blue cat", references: [] }], sequentialTotal: 2, hasSequential: true, truncated: false })) };
    const onSubmit = vi.fn(async () => undefined);
    const onClose = vi.fn();
    render(<WildcardBatchDialog apiClient={client} prompt={"{@red|blue} cat\n// note"} modelLabel="Test model" baseSeed={40} onSubmit={onSubmit} onClose={onClose} />);
    expect(screen.getByRole("button", { name: "Queue 0 images" })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Preview prompts" }));
    expect(client.expandTemplate).toHaveBeenCalledWith(expect.objectContaining({ templateSource: "{@red|blue} cat", mode: "sequential" }));
    const list = await screen.findByRole("list", { name: "Expanded prompts" });
    expect(list).toHaveTextContent("red cat");
    expect(screen.getByText("2 of 2 combinations")).toBeInTheDocument();
    expect(screen.getByText("Test model")).toBeInTheDocument();
    expect(screen.getByText("40…41")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Queue 2 images" }));
    expect(onSubmit).toHaveBeenCalledWith([{ ordinal: 0, prompt: "red cat", seed: 40 }, { ordinal: 1, prompt: "blue cat", seed: 41 }]);
    expect(onClose).toHaveBeenCalled();
  });

  it("requires explicit metered acknowledgement and shows blocking reasons", async () => {
    const user = userEvent.setup();
    const client = { expandTemplate: vi.fn(async () => ({ items: [{ ordinal: 0, prompt: "a", references: [] }], sequentialTotal: null, hasSequential: false, truncated: false })) };
    render(<WildcardBatchDialog apiClient={client} prompt="{a|b}" metered blockedReason="Choose a model" onSubmit={vi.fn()} onClose={vi.fn()} />);
    await user.selectOptions(screen.getByLabelText("Mode"), "random");
    await user.click(screen.getByRole("button", { name: "Preview prompts" }));
    await screen.findByRole("list", { name: "Expanded prompts" });
    expect(screen.getByRole("alert")).toHaveTextContent("Choose a model");
    expect(screen.getByRole("button", { name: "Queue 1 image" })).toBeDisabled();
  });
});

describe("TagDictionaryManager", () => {
  it("shows tags.gallery samples and V5 score only for a safe source URL", async () => {
    const user = userEvent.setup();
    const client = createFakeTagDictionaryApiClient([
      { name: "example", sources: { tags_gallery: { url: "https://tags.gallery/artist/example", models: { v5: { top_score: 685 } } } } },
      { name: "unsafe", sources: { tags_gallery: { url: "javascript:alert(1)" } } },
    ]);
    render(<TagDictionaryManager apiClient={client} />);
    await user.click(screen.getByText("Tag Dictionary"));
    const link = await screen.findByRole("link", { name: "tags.gallery で見本" });
    expect(link).toHaveAttribute("href", "https://tags.gallery/artist/example");
    expect(link).toHaveAttribute("target", "_blank");
    expect(link).toHaveAttribute("rel", "noopener noreferrer");
    expect(screen.getByText(/V5 top_score: 685/)).toBeInTheDocument();
    expect(screen.getAllByRole("link", { name: "tags.gallery で見本" })).toHaveLength(1);
  });

  it("lists, favorites, adds and hides tags", async () => {
    const user = userEvent.setup();
    const client = createFakeTagDictionaryApiClient();
    render(<TagDictionaryManager apiClient={client} />);
    await user.click(screen.getByText("Tag Dictionary"));
    expect(await screen.findByText("blue hair")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Favorite blush" }));
    expect(await screen.findByRole("button", { name: "Unfavorite blush" })).toHaveAttribute("aria-pressed", "true");
    const form = screen.getByRole("form", { name: "Tag editor" });
    await user.type(within(form).getByLabelText("Tag"), "my oc");
    await user.type(within(form).getByLabelText("Japanese aliases"), "うちの子");
    await user.click(within(form).getByRole("button", { name: "Add tag" }));
    expect(await screen.findByText("Saved “my oc”.")).toBeInTheDocument();
    expect((await client.suggest("うちの"))[0].name).toBe("my_oc");
    await user.click(screen.getByRole("button", { name: "Hide smile" }));
    expect(await screen.findByText("Hidden “smile” in this workspace.")).toBeInTheDocument();
  });
});

describe("Prompt batch from search", () => {
  it("reviews concrete prompts without expansion and queues them", async () => {
    const user = userEvent.setup();
    const onSubmit = vi.fn(async () => undefined);
    const expandTemplate = vi.fn();
    render(<WildcardBatchDialog apiClient={{ expandTemplate }} prompt="" initialPrompts={["a cat", "a dog"]} baseSeed={9} onSubmit={onSubmit} onClose={vi.fn()} />);
    expect(screen.getByRole("heading", { name: "Prompt batch" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Preview prompts" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Queue 2 images" }));
    expect(expandTemplate).not.toHaveBeenCalled();
    expect(onSubmit).toHaveBeenCalledWith([{ ordinal: 0, prompt: "a cat", seed: 9 }, { ordinal: 1, prompt: "a dog", seed: 10 }]);
  });
});
