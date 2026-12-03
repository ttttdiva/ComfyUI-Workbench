import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { VideoWorkspace } from "./VideoWorkspace";
import { createFakeVideoApiClient, createHttpVideoApiClient } from "./api/videoClient";
import type { VideoProfile } from "./api/videoTypes";

const base: VideoProfile = { value: "standard", label: "Standard", verification: "verified", enabled: true, nativeH3: true, mode: "T2VA", variantGroup: "family", inputRoles: [], workflowSelectorId: "ws", workflowVersionId: "wv_standard", renderProfileId: "rp_standard", modelId: "model", generationModelIds: ["model"], stages: [] };
const profiles: VideoProfile[] = [base,
  { ...base, value: "turbo", label: "Turbo", generationMethod: "h3_turbo", workflowVersionId: "wv_turbo", renderProfileId: "rp_turbo" },
  { ...base, value: "pika", label: "Pika", generationMethod: "pika_h3_flex", workflowVersionId: "wv_pika", renderProfileId: "rp_pika" },
  { ...base, value: "relay", label: "Relay", relayHires: true, workflowVersionId: "wv_relay", renderProfileId: "rp_relay" },
  { ...base, value: "fast", label: "Fast", generationMethod: "h3_fast_tail", workflowVersionId: "wv_fast", renderProfileId: "rp_fast" },
];

describe("H3 pipeline selection", () => {
  it("switches all exclusive methods, defaults Turbo to 6, and removes its controls from later requests", async () => {
    const client = createFakeVideoApiClient(); client.listProfiles = vi.fn(async () => profiles);
    const create = vi.spyOn(client, "createManualPlan"); const generate: { current?: () => void | Promise<void> } = {};
    render(<VideoWorkspace apiClient={client} consolidatedPrimary primaryGenerateRef={generate} currentPrompt="A test scene" />);
    await screen.findByLabelText("生成方式");
    for (const [method, expected] of [["h3_turbo", "turbo"], ["pika_h3_flex", "pika"], ["h3_relay", "relay"], ["h3_fast_tail", "fast"], ["h3", "standard"]]) {
      fireEvent.change(screen.getByLabelText("生成方式"), { target: { value: method } });
      await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(expected));
      expect(screen.queryByLabelText("Relay 高解像度仕上げ")).not.toBeInTheDocument();
      if (method === "h3_turbo") {
        expect(screen.getByLabelText("Turbo steps")).toHaveValue("6");
        fireEvent.change(screen.getByLabelText("Turbo steps"), { target: { value: "8" } });
        await act(async () => { await generate.current?.(); });
        expect(create).toHaveBeenLastCalledWith(expect.objectContaining({ settings: expect.objectContaining({ turboSteps: 8 }) }));
      } else {
        expect(screen.queryByLabelText("Turbo steps")).not.toBeInTheDocument();
        await act(async () => { await generate.current?.(); });
        expect(create.mock.calls.at(-1)?.[0].settings).not.toHaveProperty("turboSteps");
      }
    }
  });

  it("shows dependency reason and blocks the unavailable or conflicting pipeline", async () => {
    const client = createFakeVideoApiClient(); client.listProfiles = vi.fn(async () => [base, { ...profiles[1], enabled: false, verification: "blocked" as const, unavailableReason: "Turbo node is missing" }, { ...profiles[4], value: "conflict", relayHires: true }]);
    const create = vi.spyOn(client, "createManualPlan"); const generate: { current?: () => void | Promise<void> } = {};
    render(<VideoWorkspace apiClient={client} consolidatedPrimary primaryGenerateRef={generate} currentPrompt="A test scene" />);
    await screen.findByLabelText("生成方式"); fireEvent.change(screen.getByLabelText("生成方式"), { target: { value: "h3_turbo" } });
    expect(screen.getByText(/Turbo node is missing/)).toBeInTheDocument();
    await act(async () => { await generate.current?.(); }); expect(create).not.toHaveBeenCalled();
    fireEvent.change(screen.getByLabelText("生成方式"), { target: { value: "h3_fast_tail" } });
    await act(async () => { await generate.current?.(); }); expect(create).not.toHaveBeenCalled();
  });

  it("restores the Turbo identity and saved steps from Run plan data", async () => {
    const client = createFakeVideoApiClient(); client.listProfiles = vi.fn(async () => profiles);
    const http = createHttpVideoApiClient({ workspaceId: "wsp_test", projectId: "prj_test", fetchImpl: vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ video_plan_id: "vpl_saved", mode: "manual", workflow_selection: { workflow_selector_id: "ws", workflow_version_id: "wv_turbo", render_profile_id: "rp_turbo", generation_model_id: "model", named_parameters: [{ name: "steps", value: 4 }, { name: "denoise", value: 1 }] }, media_settings: { duration_ms: 5167, fps: 24, codec: "h264", audio: { enabled: false } }, asset_bindings: [] }))) });
    client.getPlan = http.getPlan;
    render(<VideoWorkspace apiClient={client} creationArtifactId="vpl_saved" />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue("turbo"));
    expect(screen.getByLabelText("生成方式")).toHaveValue("h3_turbo");
    expect(screen.getByLabelText("Turbo steps")).toHaveValue("4");
  });

  it("shows method and steps in Run history when the server supplies them", async () => {
    const client = createFakeVideoApiClient(); client.listProfiles = vi.fn(async () => profiles);
    client.listJobs = vi.fn(async () => [{ id: "vjob_one", status: "succeeded" as const, progress: 100, label: "Test run", generationMethod: "h3_turbo", relayHires: false, turboSteps: 6, createdAt: "2026-11-05", updatedAt: "2026-11-05" }]);
    render(<VideoWorkspace apiClient={client} />);
    await screen.findByLabelText("生成方式");
    fireEvent.click(screen.getByText("Open history"));
    expect(screen.getByText("H3 Turbo · 6 steps")).toBeInTheDocument();
  });
});
