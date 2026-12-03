import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ImageGenerationComposer } from "./ImageGenerationComposer";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";

describe("画風探索のCreateタグ追加", () => {
  it("adds only positive and negative tags once and never generates", async () => {
    const apiClient = createFakeImageGenerationApiClient();
    const create = vi.spyOn(apiClient, "createGeneration");
    const consumed = vi.fn(); const setPrompt = vi.fn();
    const props = { apiClient, assets: [], prompt: "existing composition", setPrompt, onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), onStyleTagsConsumed: consumed };
    const view = render(<ImageGenerationComposer {...props} />);
    const positive = await screen.findByRole("textbox", { name: "Positive prompt" });
    const negative = screen.getByRole("textbox", { name: "Negative prompt" });
    fireEvent.change(positive, { target: { value: "edited composition" } });
    fireEvent.change(negative, { target: { value: "existing negative" } });
    const pending = { id: "style-add", tags: "0.7::artist:synthetic_alpha::, soft colors", negativeTags: "lowres" };
    view.rerender(<ImageGenerationComposer {...props} pendingStyleTags={pending} />);
    await waitFor(() => expect(positive).toHaveValue("edited composition, 0.7::artist:synthetic_alpha::, soft colors"));
    expect(negative).toHaveValue("existing negative, lowres");
    view.rerender(<ImageGenerationComposer {...props} pendingStyleTags={pending} />);
    expect(negative).toHaveValue("existing negative, lowres");
    expect(consumed).toHaveBeenCalledTimes(1); expect(create).not.toHaveBeenCalled();
  });
});
