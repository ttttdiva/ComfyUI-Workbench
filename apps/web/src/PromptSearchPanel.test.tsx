import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { PromptSearchPanel } from "./PromptSearchPanel";

describe("PromptSearchPanel", () => {
  it("filters by tags and connects results to Create actions", async () => {
    const user = userEvent.setup();
    const onUse = vi.fn();
    const onSave = vi.fn(async () => undefined);
    const onBatch = vi.fn();
    const onVariation = vi.fn();
    render(<PromptSearchPanel entries={[
      { id: "h1", source: "history", prompt: "1girl, blue hair, smile", createdAt: "2026-01-02", ref: { id: "h1" } },
      { id: "h2", source: "history", prompt: "1boy, red hair", createdAt: "2026-01-01" },
      { id: "l1", source: "library", prompt: "{red|blue} hair", label: "Hair" },
    ]} onUsePrompt={onUse} onSaveAsSnippet={onSave} onAddToBatch={onBatch} onCreateVariation={onVariation} />);
    await user.click(screen.getByText("Prompt Search"));
    expect(screen.getByText("3 results")).toBeInTheDocument();
    await user.type(screen.getByLabelText("Include tags"), "blue hair");
    await user.type(screen.getByLabelText("Exclude tags"), "1boy");
    const results = screen.getByRole("list", { name: "Prompt search results" });
    expect(within(results).getAllByRole("listitem")).toHaveLength(1);
    await user.click(within(results).getByRole("button", { name: "Use prompt" }));
    expect(onUse).toHaveBeenCalledWith("1girl, blue hair, smile");
    await user.click(within(results).getByRole("button", { name: "Save as snippet" }));
    expect(onSave).toHaveBeenCalledWith(expect.objectContaining({ id: "h1" }));
    expect(await screen.findByText("Saved as a Prompt Library snippet.")).toBeInTheDocument();
    await user.click(within(results).getByRole("button", { name: "Create variation" }));
    expect(onVariation).toHaveBeenCalledWith(expect.objectContaining({ id: "h1" }));
    await user.click(within(results).getByRole("button", { name: "Add to batch" }));
    await user.click(screen.getByRole("button", { name: "Review batch in Create" }));
    expect(onBatch).toHaveBeenCalledWith(["1girl, blue hair, smile"]);
  });
});
