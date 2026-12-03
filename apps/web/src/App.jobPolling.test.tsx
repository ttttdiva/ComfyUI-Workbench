import { render, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import App from "./App";
import { createFakeApiClient } from "./api/fakeClient";
import { createFakeCoreApiClient } from "./api/coreClient";
import type { Job } from "./api/types";
import { createSimulationAppProps } from "./test/createSimulationAppProps";

const activeJob: Job = { id: "run_polling_active", status: "running", progress: 10, prompt: "Polling Run", profile: "Image generation", seed: 1, createdAt: "2026-11-03T00:00:00Z", outputKind: "image" };
const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

describe("Core job polling", () => {
  it("does not send an overlapping getJob while the previous one is still in flight", async () => {
    const core = createFakeCoreApiClient();
    core.listJobsPage = vi.fn(async () => ({ items: [activeJob], hasMore: false }));
    // A slow server: the first read never answers during the test window.
    core.getJob = vi.fn(() => new Promise<Job>(() => undefined));
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} />);
    await waitFor(() => expect(core.getJob).toHaveBeenCalledWith(activeJob.id), { timeout: 3000 });
    await sleep(4500);
    expect(core.getJob).toHaveBeenCalledTimes(1);
    view.unmount();
  }, 15000);

  it("backs off exponentially while getJob keeps failing (e.g. 502)", async () => {
    const core = createFakeCoreApiClient();
    core.listJobsPage = vi.fn(async () => ({ items: [activeJob], hasMore: false }));
    core.getJob = vi.fn(async () => { throw new Error("502 Bad Gateway"); });
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} />);
    await waitFor(() => expect(core.getJob).toHaveBeenCalled(), { timeout: 3000 });
    await sleep(7000);
    // Fixed 1.1s interval would issue ~7 reads; backoff (1.1s, 2.2s, 4.4s, ...) issues at most 3.
    expect((core.getJob as ReturnType<typeof vi.fn>).mock.calls.length).toBeLessThanOrEqual(3);
    view.unmount();
  }, 20000);

  it("stops polling once the job reaches a terminal state", async () => {
    const core = createFakeCoreApiClient();
    core.listJobsPage = vi.fn(async () => ({ items: [activeJob], hasMore: false }));
    core.getJob = vi.fn(async () => ({ ...activeJob, status: "succeeded" as const, progress: 100 }));
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} />);
    await waitFor(() => expect(core.getJob).toHaveBeenCalled(), { timeout: 3000 });
    const calls = (core.getJob as ReturnType<typeof vi.fn>).mock.calls.length;
    await sleep(3500);
    expect((core.getJob as ReturnType<typeof vi.fn>).mock.calls.length).toBe(calls);
    view.unmount();
  }, 15000);
});
