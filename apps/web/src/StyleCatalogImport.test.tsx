import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { StyleCatalogImport } from "./StyleCatalogImport";
import { manualStyleCatalog } from "./StyleTuningPanel";
import type { StyleAtlasImport, StyleTuningApiClient } from "./api/styleTuningTypes";

const job = (status: string): StyleAtlasImport => ({ import_id: "ati_synthetic_01", status, current_file: "artist-tags.json", received_bytes: status === "completed" ? 50_000_000 : 5000, total_bytes: 50_000_000, files: [] });
const catalog = manualStyleCatalog("artist:synthetic_a\nartist:synthetic_b");
function client() {
  return { getWorkspaceCatalog: vi.fn().mockResolvedValue({ catalog, source: "workspace-tag-dictionary", total: 2, excluded_count: 0, limitations: [] }), startAtlasImport: vi.fn().mockResolvedValue(job("downloading")), getAtlasImport: vi.fn().mockResolvedValue(job("completed")), cancelAtlasImport: vi.fn().mockResolvedValue(job("cancelled")), getAtlasCatalog: vi.fn().mockResolvedValue({ catalog, provenance: { source: "Booru Atlas" } }) } as unknown as StyleTuningApiClient;
}
afterEach(() => { vi.useRealTimers(); });

describe("StyleCatalogImport", () => {
  it("does not download or read on mount and uses workspace tags only when requested", async () => {
    const api = client(); const receive = vi.fn();
    render(<StyleCatalogImport apiClient={api} onCatalog={receive} ja={false} disabled={false} />);
    expect(api.startAtlasImport).not.toHaveBeenCalled(); expect(api.getWorkspaceCatalog).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Use workspace artist tags" }));
    await waitFor(() => expect(receive).toHaveBeenCalledWith(catalog, "Workspace artist tags"));
    expect(api.startAtlasImport).not.toHaveBeenCalled();
  });
  it("starts explicitly, reads progress and adopts completed data without repeated download", async () => {
    vi.useFakeTimers(); const api = client(); const receive = vi.fn();
    render(<StyleCatalogImport apiClient={api} onCatalog={receive} ja={false} disabled={false} />);
    await act(async () => fireEvent.click(screen.getByRole("button", { name: "Import public Booru Atlas data" })));
    expect(api.startAtlasImport).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("progressbar")).toHaveAttribute("value", "5000");
    await act(async () => { await vi.advanceTimersByTimeAsync(1001); });
    expect(api.getAtlasImport).toHaveBeenCalledTimes(1); expect(api.getAtlasCatalog).toHaveBeenCalledTimes(1);
    expect(receive).toHaveBeenCalledWith(catalog, "Booru Atlas", "ati_synthetic_01");
    await act(async () => { await vi.advanceTimersByTimeAsync(5000); });
    expect(api.startAtlasImport).toHaveBeenCalledTimes(1);
  });
  it("cancels explicitly and only retries with another user click", async () => {
    const api = client(); render(<StyleCatalogImport apiClient={api} onCatalog={vi.fn()} ja={false} disabled={false} />);
    fireEvent.click(screen.getByRole("button", { name: "Import public Booru Atlas data" }));
    fireEvent.click(await screen.findByRole("button", { name: "Cancel import" }));
    await screen.findByText(/cancelled/); expect(api.cancelAtlasImport).toHaveBeenCalledWith("ati_synthetic_01");
    expect(api.startAtlasImport).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole("button", { name: "Retry public data import" }));
    await waitFor(() => expect(api.startAtlasImport).toHaveBeenCalledTimes(2));
    expect(vi.mocked(api.startAtlasImport).mock.calls[0][0].idempotency_key).not.toBe(vi.mocked(api.startAtlasImport).mock.calls[1][0].idempotency_key);
  });
  it("reuses the request key when the start response is uncertain", async () => {
    const api = client(); vi.mocked(api.startAtlasImport).mockRejectedValueOnce(new Error("Network interrupted"));
    render(<StyleCatalogImport apiClient={api} onCatalog={vi.fn()} ja={false} disabled={false} />);
    fireEvent.click(screen.getByRole("button", { name: "Import public Booru Atlas data" })); await screen.findByRole("alert");
    expect(api.startAtlasImport).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole("button", { name: "Retry public data import" })); await screen.findByRole("button", { name: "Cancel import" });
    expect(vi.mocked(api.startAtlasImport).mock.calls[0][0].idempotency_key).toBe(vi.mocked(api.startAtlasImport).mock.calls[1][0].idempotency_key);
  });
});

it("does not carry an in-flight import into a new Project-scoped client", async () => {
  const first = client();
  const view = render(<StyleCatalogImport apiClient={first} onCatalog={vi.fn()} ja={false} disabled={false} />);
  fireEvent.click(screen.getByRole("button", { name: "Import public Booru Atlas data" }));
  await screen.findByRole("button", { name: "Cancel import" });
  view.unmount();
  const nextProject = client();
  render(<StyleCatalogImport apiClient={nextProject} onCatalog={vi.fn()} ja={false} disabled={false} />);
  expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
  expect(nextProject.getAtlasImport).not.toHaveBeenCalled();
  expect(nextProject.getAtlasCatalog).not.toHaveBeenCalled();
  expect(nextProject.startAtlasImport).not.toHaveBeenCalled();
});

it("shows structured snapshot errors and disables unsupported retries", async () => {
  const api = client();
  vi.mocked(api.startAtlasImport).mockResolvedValue({ ...job("failed"), error: { code: "atlas_snapshot_changed", message: "公開データ版が変わりました。対応するコード更新が必要です。", retryable: false } });
  render(<StyleCatalogImport apiClient={api} onCatalog={vi.fn()} ja={false} disabled={false} />);
  fireEvent.click(screen.getByRole("button", { name: "Import public Booru Atlas data" }));
  await screen.findByText("公開データ版が変わりました。対応するコード更新が必要です。");
  expect(screen.getByRole("button", { name: "Retry public data import" })).toBeDisabled();
  expect(api.startAtlasImport).toHaveBeenCalledTimes(1);
});
