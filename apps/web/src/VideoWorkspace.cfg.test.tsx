import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { VideoWorkspace } from "./VideoWorkspace";
import { createFakeVideoApiClient, createHttpVideoApiClient } from "./api/videoClient";
import type { VideoApiClient, VideoPlanInput, VideoProfile } from "./api/videoTypes";

const cfgControl = { cfg: { default: 8, values: [1, 8] } };

const localProfile: VideoProfile = {
  value: "vpf_local_truevision_cfg",
  label: "Wan Truevision CFG",
  verification: "verified",
  enabled: true,
  mode: "I2V",
  workflowSelectorId: "wsl_local_truevision_cfg",
  workflowVersionId: "wfv_local_truevision_cfg",
  renderProfileId: "rpf_local_truevision_cfg",
  modelId: "gmd_local_truevision_cfg",
  generationModelIds: ["gmd_local_truevision_cfg"],
  generationModelOptions: [{ id: "gmd_local_truevision_cfg", label: "Wan Truevision" }],
  adapterId: "wad_local_truevision_i2v",
  localVideoAdapterId: "wad_local_truevision_i2v",
  localSamplingControls: cfgControl,
  supportedBindingRoles: [],
  inputRoles: [],
  requiredBindingRoles: [],
  stages: [],
};

function fixture(profiles: VideoProfile[] = [localProfile]): VideoApiClient {
  const client = createFakeVideoApiClient();
  const originalCapabilities = client.getCapabilities;
  client.listProfiles = vi.fn(async () => profiles);
  client.getCapabilities = vi.fn(async () => ({
    ...(await originalCapabilities()),
    workflows: [],
    stages: [],
    capabilities: (await originalCapabilities()).capabilities.map((item) => ({ ...item, verification: "verified" as const })),
  }));
  return client;
}

describe("local video CFG controls", () => {
  it("shows only server-declared local CFG values and restores the selected value", async () => {
    const client = fixture();
    const create = vi.spyOn(client, "createManualPlan");
    const generate: { current?: () => void | Promise<void> } = {};
    render(<VideoWorkspace
      apiClient={client}
      allowSimulation
      consolidatedPrimary
      primaryGenerateRef={generate}
      currentPrompt="A measured camera move"
      creationArtifactId="pdr_local_cfg"
      creationArtifactSettings={{
        workflow: localProfile.workflowSelectorId,
        workflow_version: localProfile.workflowVersionId,
        render_profile: localProfile.renderProfileId,
        generation_model: localProfile.modelId,
        cfg: 1,
      }}
    />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(localProfile.value));
    expect(screen.getByLabelText("Local CFG")).toHaveValue("1");
    expect(screen.getByRole("button", { name: "Local CFG guidanceの説明" })).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Local CFG"), { target: { value: "8" } });
    expect(screen.getByLabelText("Local CFG")).toHaveValue("8");
    await act(async () => { await generate.current?.(); });
    await waitFor(() => expect(create).toHaveBeenCalledWith(expect.objectContaining({ settings: expect.objectContaining({ cfg: 8 }) })));
  });

  it("maps local sampling controls and cfg named parameters through the HTTP adapter", async () => {
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    const input: VideoPlanInput = {
      source: "manual",
      prompt: "A local camera move",
      workflow: "wsl_local_truevision_cfg",
      workflowVersion: "wfv_local_truevision_cfg",
      renderProfile: "rpf_local_truevision_cfg",
      model: "gmd_local_truevision_cfg",
      generationModel: "gmd_local_truevision_cfg",
      settings: { durationMs: 5000, fps: 24, codec: "h264", audio: false, seed: 7, variation: 0.2, strength: 0.65, denoise: 0.35, cfg: 1, stageValues: {} },
      bindings: [],
    };
    const fetchImpl = vi.fn(async (url: string, init?: RequestInit) => {
      calls.push({ url, init });
      if (url.endsWith("/profiles")) return new Response(JSON.stringify({ items: [{ video_profile_id: localProfile.value, label: localProfile.label, verification: "verified", enabled: true, local_video_adapter_id: localProfile.localVideoAdapterId, local_sampling_controls: cfgControl }] }), { status: 200 });
      if (url.endsWith("/plans/manual")) return new Response(JSON.stringify({ video_plan_id: "vpl_local_cfg", mode: "manual", status: "draft", prompt: input.prompt, workflow_selection: { workflow_selector_id: input.workflow, workflow_version_id: input.workflowVersion, render_profile_id: input.renderProfile, generation_model_id: input.generationModel, named_parameters: [{ name: "cfg", value: 1 }] }, asset_bindings: [], media_settings: { duration_ms: 5000, fps: 24, codec: "h264", audio: { enabled: false }, poster: { enabled: true, mode: "first_frame" } } }), { status: 201 });
      throw new Error(`unexpected ${url}`);
    });
    const client = createHttpVideoApiClient({ workspaceId: "wsp_scope_12345678", projectId: "prj_scope_12345678", fetchImpl: fetchImpl as unknown as typeof fetch });
    const profiles = await client.listProfiles();
    expect(profiles[0]?.localSamplingControls).toEqual(cfgControl);
    const plan = await client.createManualPlan(input);
    const body = JSON.parse(String(calls.at(-1)?.init?.body));
    expect(body.workflow_selection.named_parameters).toEqual(expect.arrayContaining([{ name: "cfg", value: 1 }]));
    expect(plan.settings.cfg).toBe(1);
  });

  it("keeps the typed @handle in the editor and still queues when the server expands materials", async () => {
    const client = fixture();
    const original = client.createManualPlan;
    client.createManualPlan = vi.fn(async (input) => ({ ...(await original(input)), prompt: "1girl, blue jacket, walks", materialExpanded: true }));
    const confirm = vi.spyOn(client, "confirmApplication");
    const onCurrentPromptChange = vi.fn();
    const generate: { current?: () => void | Promise<void> } = {};
    render(<VideoWorkspace
      apiClient={client}
      allowSimulation
      consolidatedPrimary
      primaryGenerateRef={generate}
      currentPrompt="@ミナ walks"
      onCurrentPromptChange={onCurrentPromptChange}
      creationArtifactId="pdr_local_cfg"
      creationArtifactSettings={{
        workflow: localProfile.workflowSelectorId,
        workflow_version: localProfile.workflowVersionId,
        render_profile: localProfile.renderProfileId,
        generation_model: localProfile.modelId,
        cfg: 1,
      }}
    />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(localProfile.value));
    await act(async () => { await generate.current?.(); });
    await waitFor(() => expect(confirm).toHaveBeenCalled());
    expect(onCurrentPromptChange).not.toHaveBeenCalledWith("1girl, blue jacket, walks");
  });
});
