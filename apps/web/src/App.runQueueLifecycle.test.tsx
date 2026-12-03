import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import App from "./App";
import { createFakeCoreApiClient, createHttpCoreApiClient } from "./api/coreClient";
import { createSimulationAppProps } from "./test/createSimulationAppProps";

const runId = "run_queue_fixture";
const runPath = `/api/v1/jobs/${runId}`;
const run = {
  job_id: runId,
  workspace_id: "wsp_queue_fixture",
  project_id: "prj_queue_fixture",
  purpose: "image_generation",
  output_kind: "image",
  output_asset_ids: [],
  output_version_ids: [],
  status: "running",
  attempt: 1,
  progress: 0.72,
  cancel_requested: false,
  created_at: "2026-12-02T00:00:00Z",
  updated_at: "2026-12-02T00:00:10.000100Z",
};

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

function openQueue(fetchImpl: typeof fetch) {
  const http = createHttpCoreApiClient({
    fetchImpl,
    workspaceId: run.workspace_id,
    projectId: run.project_id,
  });
  const coreApiClient = {
    ...createFakeCoreApiClient(),
    listJobsPage: http.listJobsPage,
    getJob: http.getJob,
    retryJob: http.retryJob,
    cancelJob: http.cancelJob,
  };
  render(<App {...createSimulationAppProps({ coreApiClient })} />);
  fireEvent.keyDown(window, { code: "KeyQ", key: "q", altKey: true });
  return within(screen.getByRole("dialog", { name: "Queue" }));
}

describe("Run lifecycle through the Queue and canonical job transport", () => {
  it("shows pending cancellation, rejects an older poll and converges after reconnect", async () => {
    let releaseOldPoll!: (response: Response) => void;
    const oldPoll = new Promise<Response>((resolve) => { releaseOldPoll = resolve; });
    const cancellation = { ...run, cancel_requested: true, updated_at: "2026-12-02T00:00:10.000200Z" };
    const cancelled = { ...cancellation, status: "cancelled", updated_at: "2026-12-02T00:00:11Z" };
    let detailReads = 0;
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = String(input);
      if (path.startsWith("/api/v1/jobs?")) return json({ items: [{ ...run, prompt: "Synthetic frame", seed: 42 }] });
      if (path === `${runPath}/cancel`) return json(cancellation);
      if (path === runPath) {
        detailReads += 1;
        if (detailReads === 1) return oldPoll;
        if (detailReads === 2) return json({}, 502);
        return json(cancelled);
      }
      throw new Error(`Unexpected fixture request: ${path}`);
    });
    const queue = openQueue(fetchImpl);
    await queue.findByText("Synthetic frame");
    await waitFor(() => expect(detailReads).toBe(1), { timeout: 3000 });
    fireEvent.click(queue.getByRole("button", { name: "Cancel generation" }));
    await queue.findByText("Cancelling");
    expect(screen.getByText("Cancellation requested")).toBeVisible();
    expect(queue.queryByRole("button", { name: "Cancel generation" })).not.toBeInTheDocument();

    await act(async () => releaseOldPoll(json({ ...run, progress: 0.31 })));
    expect(queue.getByText("Cancelling")).toBeVisible();
    expect(queue.getByText("72%")).toBeVisible();
    expect(queue.getByText("Synthetic frame")).toBeVisible();
    expect(queue.getByText("Seed 42")).toBeVisible();

    await queue.findByText("Cancelled", {}, { timeout: 6000 });
    expect(detailReads).toBe(3);
    expect(queue.getByText("0 active")).toBeVisible();
  }, 10000);

  it("keeps the retry at zero progress when a delayed queue refresh contains the failed snapshot", async () => {
    let releaseOldList!: (response: Response) => void;
    const oldList = new Promise<Response>((resolve) => { releaseOldList = resolve; });
    let releaseRetry!: (response: Response) => void;
    const retryResponse = new Promise<Response>((resolve) => { releaseRetry = resolve; });
    const failed = { ...run, status: "failed", error_code: "comfy_poll_attempt_limit" };
    const retried = { ...run, status: "queued", progress: 0, updated_at: "2026-12-02T00:00:10.000200Z" };
    let listReads = 0;
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = String(input);
      if (path.startsWith("/api/v1/jobs?")) {
        listReads += 1;
        return listReads === 1 ? json({ items: [{ ...failed, prompt: "Synthetic timeout", seed: 42 }] }) : oldList;
      }
      if (path === `${runPath}/retry`) return retryResponse;
      if (path === runPath) return json(failed);
      throw new Error(`Unexpected fixture request: ${path}`);
    });
    const queue = openQueue(fetchImpl);
    await queue.findByText("Generation status timed out.");
    fireEvent.click(queue.getByRole("button", { name: /Reload queue/i }));
    await waitFor(() => expect(listReads).toBe(2));
    fireEvent.click(queue.getByRole("button", { name: "Retry generation" }));
    fireEvent.click(queue.getByRole("button", { name: "Retry generation" }));
    expect(fetchImpl.mock.calls.filter(([path]) => path === `${runPath}/retry`)).toHaveLength(1);
    await act(async () => releaseRetry(json(retried, 202)));
    await queue.findByText("In queue");
    expect(queue.getByText("Waiting")).toBeVisible();

    await act(async () => releaseOldList(json({ items: [failed] })));
    await waitFor(() => expect(fetchImpl.mock.calls.some(([path]) => path === runPath)).toBe(true));
    await screen.findByText(/^Queue refresh/);
    expect(queue.getByText("In queue")).toBeVisible();
    expect(queue.getByText("Synthetic timeout")).toBeVisible();
    expect(queue.getByText("Seed 42")).toBeVisible();
    expect(queue.queryByRole("button", { name: "Retry generation" })).not.toBeInTheDocument();
  });
});
