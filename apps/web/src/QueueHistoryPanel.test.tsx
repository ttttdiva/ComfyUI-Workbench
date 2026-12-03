import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import QueueHistoryPanel from "./QueueHistoryPanel";

describe("global Queue and History panel", () => {
  it("switches tabs and keeps status/actions semantic", () => {
    const cancel = vi.fn();
    render(<QueueHistoryPanel queue={[{ id: "run_queue", title: "Soft afternoon light", status: "running", progress: 42, onCancel: cancel }]} history={[{ id: "run_history", title: "Finished portrait", status: "succeeded", timestamp: "2026-08-24T00:00:00Z" }]} />);
    expect(screen.getByRole("tabpanel", { name: "Queue" })).toHaveTextContent("Soft afternoon light");
    fireEvent.click(screen.getByRole("tab", { name: /History/i }));
    expect(screen.getByRole("tabpanel", { name: "History" })).toHaveTextContent("Finished portrait");
    expect(screen.queryByText("run_history")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: /Queue/i }));
    fireEvent.click(screen.getByRole("button", { name: /キャンセル|Cancel/i }));
    expect(cancel).toHaveBeenCalledTimes(1);
  });

  it("reports unknown progress without inventing a percentage", () => {
    const view = render(<QueueHistoryPanel queue={[{ id: "pending", title: "Unknown", status: "running" }]} />);
    const bar = screen.getByRole("progressbar", { name: /Unknown/ });
    expect(bar).not.toHaveAttribute("aria-valuenow");
    expect(bar).toHaveAttribute("data-indeterminate", "true");
    view.rerender(<QueueHistoryPanel queue={[{ id: "pending", title: "Unknown", status: "running", progress: 42 }]} />);
    expect(bar).toHaveAttribute("aria-valuenow", "42");
    expect(bar.querySelector("span")).toHaveStyle({ transform: "scaleX(0.42)" });
    expect(bar).not.toHaveAttribute("data-indeterminate");
  });

  it("renders an actionable empty state", () => {
    const refresh = vi.fn();
    render(<QueueHistoryPanel onRefresh={refresh} />);
    expect(screen.getByText(/キューは空|Queue is clear/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /更新|Refresh/i }));
    expect(refresh).toHaveBeenCalledTimes(1);
  });
});


const identity = { patchId: "anima_kawai_inpaint_lllite", sha256: "a".repeat(64), revision: "b".repeat(40), filename: "kawai.safetensors", byteSize: 1234, condInChannels: 4 as const, inpaintMaskedInput: true as const };
function toggleProvenance(open: boolean) {
  const details = screen.getByText("Reference adapter provenance").closest("details")!;
  details.open = open;
  fireEvent(details, new Event("toggle"));
}

describe("read-only reference provenance", () => {
  it("loads lazily, deduplicates reopen, and displays recorded ID/hash/revision", async () => {
    let finish!: (value: typeof identity) => void;
    const load = vi.fn(() => new Promise<typeof identity>(resolve => { finish = resolve; }));
    render(<QueueHistoryPanel activeTab="history" history={[{ id: "run_a", title: "A", status: "succeeded", loadReferencePatchIdentity: load }]} />);
    expect(load).not.toHaveBeenCalled();
    toggleProvenance(true);
    expect(load).toHaveBeenCalledTimes(1);
    toggleProvenance(false);
    toggleProvenance(true);
    expect(load).toHaveBeenCalledTimes(1);
    await act(async () => { finish(identity); });
    expect(screen.getByLabelText("Recorded reference adapter identity")).toHaveTextContent(identity.patchId);
    expect(screen.getByText(identity.sha256)).toBeVisible();
    expect(screen.getByText(identity.revision)).toBeVisible();
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
    toggleProvenance(false);
    toggleProvenance(true);
    expect(load).toHaveBeenCalledTimes(1);
  });
  it("leaves an unrecorded identity absent without a Kawai default", async () => {
    const load = vi.fn(async () => undefined);
    render(<QueueHistoryPanel activeTab="history" history={[{ id: "run_old", title: "Old", status: "succeeded", loadReferencePatchIdentity: load }]} />);
    toggleProvenance(true);
    await screen.findByText("No reference adapter identity was recorded for this Run.");
    expect(screen.queryByText(identity.patchId)).not.toBeInTheDocument();
    toggleProvenance(false);
    toggleProvenance(true);
    expect(load).toHaveBeenCalledTimes(1);
  });
  it("allows retry after a failed read and ignores a pending old row after switching", async () => {
    let finish!: (value: typeof identity) => void;
    const load = vi.fn<() => Promise<typeof identity>>().mockRejectedValueOnce(new Error("offline")).mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
    const view = render(<QueueHistoryPanel activeTab="history" history={[{ id: "run_a", title: "A", status: "succeeded", loadReferencePatchIdentity: load }]} />);
    toggleProvenance(true);
    fireEvent.click(await screen.findByRole("button", { name: "Retry provenance" }));
    await waitFor(() => expect(load).toHaveBeenCalledTimes(2));
    view.rerender(<QueueHistoryPanel activeTab="history" history={[{ id: "run_b", title: "B", status: "succeeded", loadReferencePatchIdentity: async () => undefined }]} />);
    await act(async () => { finish(identity); });
    toggleProvenance(true);
    await screen.findByText("No reference adapter identity was recorded for this Run.");
    expect(screen.queryByText(identity.sha256)).not.toBeInTheDocument();
  });
  it("uses a recorded identity without fetching", () => {
    const load = vi.fn(async () => identity);
    render(<QueueHistoryPanel activeTab="history" history={[{ id: "run_pin", title: "Recorded", status: "succeeded", referencePatchIdentity: identity, loadReferencePatchIdentity: load }]} />);
    toggleProvenance(true);
    expect(screen.getByText(identity.sha256)).toBeVisible();
    expect(load).not.toHaveBeenCalled();
  });
});
