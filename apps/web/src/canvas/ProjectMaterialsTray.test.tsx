import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ProjectMaterialsTray } from "./ProjectMaterialsTray";
import type { CanvasMaterial } from "./canvasMaterials";

const materials: CanvasMaterial[] = [
  { key: "asset:ast_material_one", origin: "asset", title: "Reference one", sourceType: "asset", sourceId: "ast_material_one", assetId: "ast_material_one", sourceChecksum: "a".repeat(64), mediaType: "picture", placeable: true },
  { key: "generated:outv_material_two", origin: "generated", title: "Generated two", sourceType: "output_version", sourceId: "outv_material_two", outputVersionId: "outv_material_two", sourceChecksum: "b".repeat(64), mediaType: "video", placeable: true },
  { key: "history:outv_history_three", origin: "history", title: "History three", sourceType: "output_version", sourceId: "outv_history_three", outputVersionId: "outv_history_three", sourceChecksum: "c".repeat(64), mediaType: "picture", placeable: true },
  { key: "asset:ast_quarantined", origin: "asset", title: "Quarantined", sourceType: "asset", sourceId: "ast_quarantined", assetId: "ast_quarantined", mediaType: "picture", placeable: false, disabledReason: "The Asset is quarantined and cannot be placed." },
];

describe("ProjectMaterialsTray", () => {
  it("filters Materials and History without exposing source ids", () => {
    const onPlace = vi.fn();
    render(<ProjectMaterialsTray materials={materials} onPlace={onPlace} />);
    expect(screen.getByRole("tab", { name: /Materials/ })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByText("Reference one")).toBeInTheDocument();
    expect(screen.getByText("Generated two")).toBeInTheDocument();
    expect(screen.queryByText("History three")).not.toBeInTheDocument();
    expect(screen.queryByText("ast_material_one")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: /History/ }));
    expect(screen.getByText("History three")).toBeInTheDocument();
    expect(screen.queryByText("Reference one")).not.toBeInTheDocument();
  });

  it("uses the same placement callback for Add and drag start carries only a key", async () => {
    const onPlace = vi.fn(async () => undefined);
    render(<ProjectMaterialsTray materials={materials} onPlace={onPlace} />);
    fireEvent.click(screen.getByRole("button", { name: "Add Reference one to Canvas" }));
    await waitFor(() => expect(onPlace).toHaveBeenCalledWith(materials[0]));
    const item = screen.getByText("Generated two").closest("article");
    expect(item).toBeTruthy();
    const setData = vi.fn();
    fireEvent.dragStart(item!, { dataTransfer: { effectAllowed: "", setData } });
    expect(setData).toHaveBeenCalledWith("application/x-canvas-material", "generated:outv_material_two");
    expect(setData).toHaveBeenCalledWith("text/plain", "generated:outv_material_two");
    expect(setData.mock.calls.flat().join(" ")).not.toContain("base64");
  });

  it("shows a visible reason and disables placement for unavailable sources", () => {
    render(<ProjectMaterialsTray materials={materials} onPlace={vi.fn()} />);
    expect(screen.getByRole("button", { name: "Add Quarantined to Canvas" })).toBeDisabled();
    expect(screen.getByText("The Asset is quarantined and cannot be placed.")).toBeInTheDocument();
  });

  it("supports query and media filters", () => {
    render(<ProjectMaterialsTray materials={materials} onPlace={vi.fn()} />);
    fireEvent.change(screen.getByLabelText("Search Project Materials"), { target: { value: "generated" } });
    expect(screen.getByText("Generated two")).toBeInTheDocument();
    expect(screen.queryByText("Reference one")).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Search Project Materials"), { target: { value: "" } });
    fireEvent.change(screen.getByLabelText("Filter material type"), { target: { value: "video" } });
    expect(screen.getByText("Generated two")).toBeInTheDocument();
    expect(screen.queryByText("Reference one")).not.toBeInTheDocument();
  });

  it("does not fetch full video/audio content while the tray is mounted", () => {
    const loader = vi.fn(async () => new Blob(["media"], { type: "video/mp4" }));
    render(<ProjectMaterialsTray materials={materials} onPlace={vi.fn()} loadAssetMedia={loader} />);
    expect(loader).not.toHaveBeenCalled();
  });

  it("keeps the newest history output visible and paginates older history", () => {
    const history = Array.from({ length: 81 }, (_, index): CanvasMaterial => ({
      key: `history:outv_history_${String(index).padStart(3, "0")}`,
      origin: "history",
      title: `Historical ${String(index).padStart(3, "0")}`,
      sourceType: "output_version",
      sourceId: `outv_history_${String(index).padStart(3, "0")}`,
      outputVersionId: `outv_history_${String(index).padStart(3, "0")}`,
      mediaType: "picture",
      createdAt: new Date(Date.UTC(2026, 9, 1, 0, index)).toISOString(),
      placeable: true,
    }));
    const latest = { ...history[80], key: "history:outv_latest", title: "Latest generated source", createdAt: "2026-10-05T00:00:00.000Z" };
    history[80] = latest;

    render(<ProjectMaterialsTray materials={history} activeTab="history" onPlace={vi.fn()} />);
    const panel = screen.getByRole("tabpanel", { name: "Canvas history materials" });
    expect(within(panel).getByText("Latest generated source")).toBeInTheDocument();
    expect(within(panel).queryByText("Historical 000")).not.toBeInTheDocument();
    expect(panel).toHaveAttribute("data-rendered-count", "80");
    expect(panel).toHaveAttribute("data-total-count", "81");

    fireEvent.click(screen.getByRole("button", { name: "Load more history" }));
    expect(within(panel).getByText("Historical 000")).toBeInTheDocument();
    expect(panel).toHaveAttribute("data-rendered-count", "81");
    expect(screen.queryByRole("button", { name: "Load more history" })).not.toBeInTheDocument();
  });

  it("keeps the display cap when a search still matches more than one page", () => {
    const history = Array.from({ length: 81 }, (_, index): CanvasMaterial => ({
      key: `history:outv_search_${String(index).padStart(3, "0")}`,
      origin: "history",
      title: `Searchable result ${String(index).padStart(3, "0")}`,
      sourceType: "output_version",
      sourceId: `outv_search_${String(index).padStart(3, "0")}`,
      outputVersionId: `outv_search_${String(index).padStart(3, "0")}`,
      mediaType: "picture",
      createdAt: new Date(Date.UTC(2026, 9, 1, 0, index)).toISOString(),
      placeable: true,
    }));
    render(<ProjectMaterialsTray materials={history} activeTab="history" onPlace={vi.fn()} />);
    fireEvent.change(screen.getByLabelText("Search Project Materials"), { target: { value: "searchable" } });
    const panel = screen.getByRole("tabpanel", { name: "Canvas history materials" });
    expect(panel).toHaveAttribute("data-rendered-count", "80");
    expect(panel).toHaveAttribute("data-total-count", "81");
    expect(screen.getByRole("button", { name: "Load more history" })).toBeInTheDocument();
  });
});
