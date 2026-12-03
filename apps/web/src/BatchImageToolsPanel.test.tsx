import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { BatchImageToolsPanel } from "./BatchImageToolsPanel";
import { createFakeImageToolsApiClient } from "./api/imageToolsClient";

const sources = Array.from({ length: 10 }, (_, index) => ({ sourceType: "output_version" as const, sourceId: `outv_batch_${index}_abcdef` }));

describe("BatchImageToolsPanel", () => {
  it("creates one server-side batch, cancels the remainder and retries one item", async () => {
    const tools = createFakeImageToolsApiClient();
    const createBatch = vi.spyOn(tools, "createBatch");
    const cancelBatch = vi.spyOn(tools, "cancelBatch");
    const retryBatchItem = vi.spyOn(tools, "retryBatchItem");
    const onRunCreated = vi.fn();
    render(<BatchImageToolsPanel sources={sources} apiClient={tools} onRunCreated={onRunCreated} onClose={vi.fn()} />);

    fireEvent.change(screen.getByLabelText("Operation"), { target: { value: "convert" } });
    fireEvent.change(screen.getByLabelText("Format"), { target: { value: "webp" } });
    fireEvent.click(screen.getByRole("button", { name: "Run batch" }));
    await waitFor(() => expect(createBatch).toHaveBeenCalledTimes(1));
    expect(createBatch.mock.calls[0][0]).toMatchObject({ sources, operation: "convert", parameters: { format: "webp", strip_metadata: true } });
    expect(onRunCreated).toHaveBeenCalledTimes(10);
    expect(await screen.findAllByText("#10")).toHaveLength(1);

    fireEvent.click(screen.getByRole("button", { name: "Cancel remaining" }));
    await waitFor(() => expect(cancelBatch).toHaveBeenCalledTimes(1));
    const retries = await screen.findAllByRole("button", { name: "Retry" });
    expect(retries).toHaveLength(10);
    fireEvent.click(retries[3]);
    await waitFor(() => expect(retryBatchItem).toHaveBeenCalledWith(expect.stringMatching(/^itb_/), "run_sim_batch_3"));
    expect(await screen.findAllByRole("button", { name: "Retry" })).toHaveLength(9);
  });

  it("blocks a batch when the selected AI profile is unavailable", async () => {
    const tools = createFakeImageToolsApiClient();
    const base = await tools.capabilities();
    vi.spyOn(tools, "capabilities").mockResolvedValue({
      ...base,
      operations: {
        ...base.operations,
        upscale: [
          ...base.operations.upscale,
          { profileId: "esrgan_missing", operation: "upscale", label: "Missing ESRGAN", available: false, verification: "unavailable", builtin: false },
        ],
      },
    });
    render(<BatchImageToolsPanel sources={sources.slice(0, 2)} apiClient={tools} onClose={vi.fn()} />);
    fireEvent.change(screen.getByLabelText("Operation"), { target: { value: "upscale" } });
    expect(await screen.findByRole("option", { name: "Missing ESRGAN · Unavailable" })).toBeDisabled();
  });
});
