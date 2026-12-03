import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { LibraryWorkspace } from "./LibraryWorkspace";
import type { GalleryMediaItem } from "./Gallery";

const items: GalleryMediaItem[] = [
  { id: "a", outputVersionId: "outv_library_a", assetId: "ast_library_a", runId: "run_a", title: "Red cat", label: "Red cat", prompt: "1girl, red hair, cat ears", favorite: true, mediaType: "picture", contentUrl: "/api/v1/assets/ast_library_a/content", checksum: "a".repeat(64) },
  { id: "b", outputVersionId: "outv_library_b", assetId: "ast_library_b", runId: "run_b", title: "Blue dog", label: "Blue dog", prompt: "1boy, blue hair, dog", favorite: false, mediaType: "picture", contentUrl: "/api/v1/assets/ast_library_b/content", checksum: "b".repeat(64) },
  { id: "c", outputVersionId: "outv_library_c", assetId: "ast_library_c", runId: "run_c", title: "Clip", label: "Clip", mediaType: "video", contentUrl: "/api/v1/assets/ast_library_c/content" },
];

function names(): string[] {
  return screen.queryAllByRole("checkbox", { name: /^Select / }).map((node) => node.getAttribute("aria-label") ?? "");
}

describe("Library Generated management", () => {
  it("filters by favorites, media type, prompt text and hidden state", async () => {
    const user = userEvent.setup();
    render(<LibraryWorkspace generated={items} hiddenOutputVersionIds={new Set(["outv_library_c"])} onSetOutputsHidden={vi.fn()} onSetOutputsFavorite={vi.fn()} />);
    await user.click(screen.getByRole("button", { name: "Select" }));
    expect(names()).toEqual(["Select Red cat", "Select Blue dog"]);
    await user.click(screen.getByRole("button", { name: "★ Favorites" }));
    expect(names()).toEqual(["Select Red cat"]);
    await user.click(screen.getByRole("button", { name: "All" }));
    await user.type(screen.getByRole("searchbox"), "blue hair");
    expect(names()).toEqual(["Select Blue dog"]);
    await user.clear(screen.getByRole("searchbox"));
    await user.click(screen.getByRole("button", { name: "Hidden (1)" }));
    expect(names()).toEqual(["Select Clip"]);
    await user.click(screen.getByRole("button", { name: "All" }));
    await user.selectOptions(screen.getByLabelText("Media type"), "video");
    expect(names()).toEqual([]);
  });

  it("runs bulk favorite, hide (with confirmation), reference and prompt actions on the explicit selection", async () => {
    const user = userEvent.setup();
    const onHidden = vi.fn(async () => undefined);
    const onFavorite = vi.fn(async () => undefined);
    const onReference = vi.fn();
    const onPrompt = vi.fn();
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(true);
    render(<LibraryWorkspace generated={items} hiddenOutputVersionIds={new Set()} onSetOutputsHidden={onHidden} onSetOutputsFavorite={onFavorite} onUseOutputsAsReference={onReference} onUseOutputPrompt={onPrompt} />);
    await user.click(screen.getByRole("button", { name: "Select" }));
    await user.click(screen.getByRole("checkbox", { name: "Select Blue dog" }));
    const bar = screen.getByRole("toolbar", { name: "Generated selection" });
    await user.click(within(bar).getByRole("button", { name: "Use prompt" }));
    expect(onPrompt).toHaveBeenCalledWith(expect.objectContaining({ id: "b" }));
    await user.click(within(bar).getByRole("button", { name: "★ Favorite" }));
    expect(onFavorite).toHaveBeenCalledWith([expect.objectContaining({ id: "b" })], true);
    expect(await within(bar).findByText("Marked as Favorite")).toBeInTheDocument();
    await user.click(screen.getByRole("checkbox", { name: "Select Red cat" }));
    await user.click(screen.getByRole("checkbox", { name: "Select Blue dog" }));
    await user.click(within(bar).getByRole("button", { name: "Use as reference" }));
    expect(onReference).toHaveBeenCalledWith([expect.objectContaining({ id: "a" }), expect.objectContaining({ id: "b" })]);
    await user.click(within(bar).getByRole("button", { name: "Delete (hide)" }));
    expect(confirm).toHaveBeenCalled();
    expect(onHidden).toHaveBeenCalledWith([expect.objectContaining({ id: "a" }), expect.objectContaining({ id: "b" })], true);
    confirm.mockRestore();
  });

  it("does not hide anything when the confirmation is cancelled", async () => {
    const user = userEvent.setup();
    const onHidden = vi.fn(async () => undefined);
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    render(<LibraryWorkspace generated={items} hiddenOutputVersionIds={new Set()} onSetOutputsHidden={onHidden} />);
    await user.click(screen.getByRole("button", { name: "Select" }));
    await user.click(screen.getByRole("checkbox", { name: "Select Red cat" }));
    await user.click(screen.getByRole("button", { name: "Delete (hide)" }));
    expect(onHidden).not.toHaveBeenCalled();
    confirm.mockRestore();
  });
});
