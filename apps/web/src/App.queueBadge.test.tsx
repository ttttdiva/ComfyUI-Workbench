import { render, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import App from "./App";
import { createFakeApiClient } from "./api/fakeClient";
import { createFakeVideoApiClient } from "./api/videoClient";
import type { VideoJob } from "./api/videoTypes";
import { createSimulationAppProps } from "./test/createSimulationAppProps";

const finished: VideoJob = { id: "vjob_badge_succeeded", status: "succeeded", progress: 100, label: "Finished video", createdAt: "2026-11-03T00:00:00Z", updatedAt: "2026-11-03T00:00:05Z" };
const queueBadge = () => document.querySelector(".studio-queue-indicator span")?.textContent;

describe("Queue badge", () => {
  it("counts an active video Run", async () => {
    const video = createFakeVideoApiClient();
    const queued: VideoJob = { ...finished, id: "vjob_badge_queued", status: "queued", progress: 0 };
    video.listJobs = vi.fn(async () => [queued]);
    video.listHistory = vi.fn(async () => ({ items: [queued], nextCursor: undefined }));
    video.getJob = vi.fn(() => new Promise<VideoJob>(() => undefined));
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} videoApiClient={video} />);
    await waitFor(() => expect(queueBadge()).toBe("1"), { timeout: 3000 });
    view.unmount();
  });

  it("does not count the latest video Run once it is terminal", async () => {
    const video = createFakeVideoApiClient();
    video.listJobs = vi.fn(async () => [finished]);
    video.listHistory = vi.fn(async () => ({ items: [finished], nextCursor: undefined }));
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} videoApiClient={video} />);
    await waitFor(() => expect(video.listJobs).toHaveBeenCalled());
    await new Promise((resolve) => setTimeout(resolve, 500));
    expect(queueBadge()).toBe("0");
    view.unmount();
  });
});
