import { describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { VideoWorkspace } from "./VideoWorkspace";
import { createFakeVideoApiClient } from "./api/videoClient";
import type { VideoProfile } from "./api/videoTypes";

describe("VideoWorkspace postprocess integration", () => {
  it("restores postprocess settings, exposes independent controls, and saves the typed field", async () => {
    const client = createFakeVideoApiClient();
    const profiles = await client.listProfiles();
    client.listProfiles = vi.fn(async () => profiles.map((profile) => ({ ...profile, postprocessAvailable: true })) as VideoProfile[]);
    const onSave = vi.fn();
    const user = userEvent.setup();
    render(
      <VideoWorkspace
        apiClient={client}
        allowSimulation
        mediaFirst
        creationArtifactId="pdr_restore_postprocess"
        creationArtifactSettings={{
          workflow: "workflow.video.general",
          postprocess: { frame_interpolation: true, target_fps: 48, upscale: true, scale: 2 },
        }}
        onCurrentCreationStateChange={onSave}
      />,
    );
    await user.click(await screen.findByRole("tab", { name: "Settings" }));
    await waitFor(() => expect(screen.getByRole("checkbox", { name: "フレーム補間" })).toBeChecked());
    expect(screen.getByRole("spinbutton", { name: "目標FPS" })).toHaveValue(48);
    expect(screen.getByRole("checkbox", { name: "Lanczos拡大" })).toBeChecked();
    await user.click(screen.getByRole("checkbox", { name: "Lanczos拡大" }));
    await waitFor(() => expect(onSave).toHaveBeenLastCalledWith(expect.objectContaining({ settings: expect.objectContaining({ postprocess: expect.objectContaining({ frame_interpolation: true, target_fps: 48, upscale: false, scale: 2 }) }) })));
  });
});
