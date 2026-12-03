import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import LibraryWorkspace from "./LibraryWorkspace";
import { clearGalleryViewedState } from "./Gallery";
import type { LibraryAsset } from "./api/coreTypes";
import stylesheet from "./styles.css?raw";

const asset: LibraryAsset = {
  assetId: "ast_library_layout", label: "Layout reference", mediaType: "video",
  mimeType: "video/mp4", state: "ready", checksum: "a".repeat(64),
  contentUrl: "/api/v1/assets/ast_library_layout/content",
};

afterEach(() => { clearGalleryViewedState(); vi.restoreAllMocks(); });

describe("Reference Asset card interaction boundaries", () => {
  it("retains empty bounded columns instead of stretching a lone asset", () => {
    // JSDOM は寸法を計算しないため、実画面受入とは別の CSS 契約を固定する。
    const gridRule = stylesheet.match(/\.library-assets-grid\s*>\s*\.gallery-virtual-grid\s*\{([^}]+)\}/)?.[1] ?? "";
    expect(gridRule).toContain("repeat(auto-fill, minmax(min(100%, 240px), 280px))");
    expect(gridRule).toContain("align-items: start");
    expect(gridRule).toContain("justify-content: start");
  });
  it("does not select from the card wrapper or unused grid space", () => {
    const onSelectAsset = vi.fn();
    const { container } = render(<LibraryWorkspace activeSection="assets" assets={[asset]} onSelectAsset={onSelectAsset} />);
    fireEvent.click(container.querySelector(".library-asset-selectable")!);
    fireEvent.click(container.querySelector(".gallery-virtual-grid")!);
    fireEvent.click(container.querySelector(".gallery-virtual-host")!);
    expect(onSelectAsset).not.toHaveBeenCalled();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("opens the exact asset through an explicit keyboard-accessible title button", async () => {
    const onSelectAsset = vi.fn();
    render(<LibraryWorkspace activeSection="assets" assets={[asset]} onSelectAsset={onSelectAsset} />);
    const button = screen.getByRole("button", { name: "Open Layout reference" });
    button.focus();
    await userEvent.keyboard("{Enter}");
    expect(onSelectAsset).toHaveBeenCalledOnce();
    expect(onSelectAsset).toHaveBeenCalledWith(asset);
    expect(screen.getByRole("dialog", { name: "Layout reference" })).toBeInTheDocument();
  });

  it("keeps rename and mark-viewed actions separate from asset selection", async () => {
    const onSelectAsset = vi.fn();
    const onRenameAsset = vi.fn();
    render(<LibraryWorkspace activeSection="assets" assets={[asset]} onSelectAsset={onSelectAsset} onRenameAsset={onRenameAsset} />);
    fireEvent.click(screen.getByRole("button", { name: "Mark Layout reference as viewed" }));
    fireEvent.click(screen.getByRole("button", { name: "Rename" }));
    const form = screen.getByRole("form", { name: "Rename Layout reference" });
    fireEvent.change(within(form).getByRole("textbox", { name: "Asset name" }), { target: { value: "Updated label" } });
    fireEvent.click(within(form).getByRole("button", { name: "Save name" }));
    expect(onRenameAsset).toHaveBeenCalledWith(asset, "Updated label");
    expect(onSelectAsset).not.toHaveBeenCalled();
  });

  it("scopes bounded card geometry to the asset list without nested buttons", () => {
    const { container } = render(<LibraryWorkspace activeSection="assets" assets={[asset]} />);
    expect(container.querySelector(".library-assets-grid .gallery-virtual-grid")).toBeInTheDocument();
    expect(container.querySelector("button button")).not.toBeInTheDocument();
  });
});
