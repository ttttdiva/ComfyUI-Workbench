import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { createFakeApiClient } from "./api/fakeClient";
import { createFakeCoreApiClient } from "./api/coreClient";
import type { Job } from "./api/types";
import { createSimulationAppProps } from "./test/createSimulationAppProps";

const readyJob = (seed?: number): Job => ({
  id: "run_seed_gallery", status: "succeeded", progress: 100, prompt: "Seed receipt output", profile: "studio profile", seed,
  createdAt: "2026-08-08T00:00:00Z", outputKind: "video", assetId: "ast_seed_gallery", outputVersionId: "outv_seed_gallery",
  output: { assetRoute: "/api/v1/assets/ast_seed_gallery/content", width: 1024, height: 1024, label: "Generated video" },
});

async function openQueue(user: ReturnType<typeof userEvent.setup>) {
  const queue = within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(キュー|Queue)$/ });
  await user.click(queue);
  if (!screen.queryByRole("button", { name: /reload queue/i })) await user.click(queue);
}

describe("Run seed provenance in Queue and Gallery", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    window.history.replaceState({}, "", "/");
  });

  it.each([undefined, 0, 73031003])("shows only a known Gallery seed and safely gates reroll: %s", async (seed) => {
    const user = userEvent.setup();
    const core = createFakeCoreApiClient();
    const ready = readyJob(seed);
    core.listJobsPage = vi.fn(async () => ({ items: [ready], hasMore: false }));
    core.listGallery = vi.fn(async () => ({ items: [], hasMore: false }));
    core.rerollJob = vi.fn(async (_jobId: string, nextSeed: number): Promise<Job> => ({ ...ready, id: "run_seed_child", seed: nextSeed, status: "queued" }));
    const legacy = createFakeApiClient();
    const createJob = vi.spyOn(legacy, "createJob");
    render(<App {...createSimulationAppProps()} apiClient={legacy} coreApiClient={core} />);
    await waitFor(() => expect(core.listJobsPage).toHaveBeenCalled());
    await user.click(screen.getAllByRole("button", { name: /^(素材|ライブラリ|Library)$/i })[0]);
    await user.click((await screen.findAllByRole("button", { name: "Details: Generated video" }))[0]);
    const dialog = screen.getByRole("dialog", { name: "Generated video" });
    if (seed === undefined) expect(within(dialog).queryByText(/^Seed (?:0|undefined)$/)).not.toBeInTheDocument();
    else expect(within(dialog).getByText(`Seed ${seed}`)).toBeInTheDocument();
    await user.keyboard("{Escape}");
    const summary = await screen.findByText("Review / Compare / Output actions");
    await user.click(summary);
    const reroll = await screen.findByRole("button", { name: "Seed-only reroll" });
    if (seed === undefined) {
      expect(screen.queryByText(/^Seed (?:0|undefined)$/)).not.toBeInTheDocument();
      expect(reroll).toBeDisabled();
      expect(reroll).toHaveAccessibleDescription("Seed-only reroll is unavailable because the original seed was not provided.");
      await user.click(reroll);
      expect(core.rerollJob).not.toHaveBeenCalled();
      expect(createJob).not.toHaveBeenCalled();
    } else {
      expect(reroll).toBeEnabled();
      await user.click(reroll);
      expect(core.rerollJob).toHaveBeenCalledWith(ready.id, seed + 1);
    }
  });

  it("keeps a known zero seed through reload without leaking it to another Run or a fresh scope", async () => {
    const user = userEvent.setup();
    const ready = { ...readyJob(0), outputKind: "image" as const };
    const other: Job = { ...ready, id: "run_seed_other", prompt: "Other Run", seed: undefined, assetId: "ast_seed_other", outputVersionId: "outv_seed_other", output: { assetRoute: "/api/v1/assets/ast_seed_other/content", width: 1024, height: 1024, label: "Other Run" } };
    const core = createFakeCoreApiClient();
    core.listJobsPage = vi.fn().mockResolvedValueOnce({ items: [ready], hasMore: false }).mockResolvedValue({ items: [{ ...ready, seed: undefined }, other], hasMore: false });
    core.listGallery = vi.fn(async () => ({ items: [], hasMore: false }));
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} />);
    await waitFor(() => expect(core.listJobsPage).toHaveBeenCalled());
    await openQueue(user);
    expect(screen.getByText("Seed 0")).toBeInTheDocument();
    expect(screen.queryByText("Auto seed")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /reload queue/i }));
    await waitFor(() => expect(core.listJobsPage).toHaveBeenCalledTimes(2));
    await screen.findByText("Other Run");
    expect(screen.getAllByText("Seed 0")).toHaveLength(1);
    view.unmount();
    const fresh = createFakeCoreApiClient();
    fresh.getSession = vi.fn(async () => ({ workspaceId: "wsp_fresh_scope", projectId: "prj_fresh_scope", principalId: "usr_fresh_scope" }));
    fresh.listJobsPage = vi.fn(async () => ({ items: [{ ...ready, seed: undefined }], hasMore: false }));
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={fresh} />);
    await waitFor(() => expect(fresh.listJobsPage).toHaveBeenCalled());
    await openQueue(user);
    expect(screen.queryByText("Seed 0")).not.toBeInTheDocument();
    expect(screen.queryByText("Auto seed")).not.toBeInTheDocument();
  });
});
