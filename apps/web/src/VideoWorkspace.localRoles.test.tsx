import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { VideoWorkspace } from "./VideoWorkspace";
import { createFakeVideoApiClient } from "./api/videoClient";
import type { VideoProfile } from "./api/videoTypes";

describe("local Video profile role gates", () => {
  it("uses typed local required roles before Generate instead of the global role union", async () => {
    const client = createFakeVideoApiClient();
    const localProfile: VideoProfile = {
      value: "vpf_local_s2v",
      label: "Wan S2V lip-sync",
      verification: "verified",
      enabled: true,
      workflowSelectorId: "wsl_local_s2v",
      workflowVersionId: "wfv_local_s2v",
      renderProfileId: "rpf_local_s2v",
      modelId: "gmd_local_s2v",
      generationModelIds: ["gmd_local_s2v"],
      generationModelOptions: [{ id: "gmd_local_s2v", label: "Wan S2V" }],
      adapterId: "wad_local_wan_s2v_lipsync",
      localVideoAdapterId: "wad_local_wan_s2v_lipsync",
      supportedBindingRoles: ["reference_video", "reference_audio", "first_frame"],
      inputRoles: [
        { role: "reference_video", label: "Reference video", media: "video", required: true, enabled: true, verification: "verified" },
        { role: "reference_audio", label: "Reference audio", media: "audio", required: true, enabled: true, verification: "verified" },
        { role: "first_frame", label: "First frame", media: "picture", required: false, enabled: true, verification: "verified" },
      ],
      requiredBindingRoles: ["reference_video", "reference_audio"],
      stages: [],
    };
    const originalCapabilities = client.getCapabilities;
    client.listProfiles = vi.fn(async () => [localProfile]);
    client.getCapabilities = vi.fn(async () => ({ ...(await originalCapabilities()), inputRoles: [{ role: "first_frame", label: "Global first frame", media: "picture" as const, enabled: true, verification: "verified" as const }], inputRolesDeclared: true }));
    const create = vi.spyOn(client, "createManualPlan");
    const generate: { current?: () => void | Promise<void> } = {};
    render(<VideoWorkspace apiClient={client} allowSimulation consolidatedPrimary primaryGenerateRef={generate} currentPrompt="Lip sync scene" />);
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Video model" })).toHaveTextContent("Wan S2V"));
    expect(screen.getByLabelText("Reference video asset")).toBeInTheDocument();
    expect(screen.getByLabelText("Reference audio asset")).toBeInTheDocument();
    await act(async () => { await generate.current?.(); });
    expect(create).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toHaveTextContent("Reference video is required");
  });

  it("restores saved local LoRA after late profile hydration and keeps explicit choices scoped", async () => {
    const client = createFakeVideoApiClient();
    const originalCapabilities = client.getCapabilities;
    const localLora = { id: "wad_local_lora_12345678", label: "Wan Motion", stages: ["model"] as Array<"model"> };
    const secondLora = { id: "wad_local_lora_87654321", label: "Wan Detail", stages: ["high"] as Array<"high"> };
    const localProfile: VideoProfile = {
      value: "vpf_local_truevision_i2v",
      label: "Wan Truevision I2V",
      verification: "verified",
      enabled: true,
      workflowSelectorId: "wsl_local_truevision_i2v",
      workflowVersionId: "wfv_local_truevision_i2v",
      renderProfileId: "rpf_local_truevision_i2v",
      modelId: "gmd_local_truevision_i2v",
      generationModelIds: ["gmd_local_truevision_i2v"],
      generationModelOptions: [{ id: "gmd_local_truevision_i2v", label: "Wan Truevision" }],
      adapterId: "wad_local_truevision_i2v",
      localVideoAdapterId: "wad_local_truevision_i2v",
      localLoraOptions: [localLora, secondLora],
      supportedBindingRoles: ["first_frame"],
      inputRoles: [{ role: "first_frame", label: "First frame", media: "picture", required: true, enabled: true, verification: "verified" }],
      requiredBindingRoles: ["first_frame"],
      stages: [],
    };
    const otherProfile: VideoProfile = { ...localProfile, value: "vpf_other_local", label: "Other local profile", workflowSelectorId: "wsl_other_local", workflowVersionId: "wfv_other_local", renderProfileId: "rpf_other_local", modelId: "gmd_other_local", generationModelIds: ["gmd_other_local"], generationModelOptions: [{ id: "gmd_other_local", label: "Other local" }], localVideoAdapterId: "wad_local_other", localLoraOptions: [{ id: "wad_local_other_lora_12345678", label: "Other LoRA", stages: ["model"] }], adapterId: "wad_local_other" };
    let resolveProfiles: ((profiles: VideoProfile[]) => void) | undefined;
    client.listProfiles = vi.fn(() => new Promise<VideoProfile[]>((resolve) => { resolveProfiles = resolve; }));
    client.getCapabilities = vi.fn(async () => ({ ...(await originalCapabilities()), workflows: [], stages: [] }));
    const onState = vi.fn();
    const props = {
      apiClient: client,
      creationArtifactId: "pdr_local_lora_restore",
      onCurrentCreationStateChange: onState,
      creationArtifactSettings: {
        workflow: localProfile.workflowSelectorId,
        workflow_version: localProfile.workflowVersionId,
        render_profile: localProfile.renderProfileId,
        generation_model: localProfile.modelId,
        local_video_adapter_id: localProfile.localVideoAdapterId,
        local_loras: [{ adapter_id: localLora.id, stage: "model", strength: 0.5 }],
      },
    };
    const { rerender } = render(<VideoWorkspace {...props} />);
    await waitFor(() => expect(resolveProfiles).toBeTypeOf("function"));
    resolveProfiles?.([localProfile, otherProfile]);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(localProfile.value));
    await waitFor(() => expect(screen.getByLabelText("Local LoRA strength 1")).toHaveValue(0.5));
    expect(screen.getByText("Wan Motion")).toBeInTheDocument();
    expect(screen.getByLabelText("Local LoRA stage 1")).toHaveValue("model");
    await waitFor(() => expect(onState).toHaveBeenLastCalledWith(expect.objectContaining({ settings: expect.objectContaining({ local_loras: [{ adapter_id: localLora.id, strength: 0.5, stage: "model" }] }) })));

    const user = userEvent.setup();
    await user.selectOptions(screen.getByLabelText("Local Wan LoRA"), secondLora.id);
    expect(screen.getByLabelText("Local LoRA strength 2")).toHaveValue(1);
    await waitFor(() => expect(onState.mock.calls.some(([state]) => Array.isArray(state.settings?.local_loras) && state.settings.local_loras.some((item: { adapter_id?: string; strength?: number; stage?: string }) => item.adapter_id === secondLora.id && item.strength === 1 && item.stage === "high"))).toBe(true));
    fireEvent.change(screen.getByLabelText("Local LoRA strength 2"), { target: { value: "0.75" } });
    await waitFor(() => expect(onState.mock.calls.some(([state]) => Array.isArray(state.settings?.local_loras) && state.settings.local_loras.some((item: { adapter_id?: string; strength?: number; stage?: string }) => item.adapter_id === secondLora.id && item.strength === 0.75 && item.stage === "high"))).toBe(true));
    await user.click(screen.getAllByRole("button", { name: "Remove" }).at(-1)!);
    await waitFor(() => expect(onState.mock.calls.some(([state]) => Array.isArray(state.settings?.local_loras) && state.settings.local_loras.length === 1 && state.settings.local_loras[0]?.adapter_id === localLora.id && state.settings.local_loras[0]?.strength === 0.5)).toBe(true));
    rerender(<VideoWorkspace {...props} />);
    expect(screen.getByLabelText("Local LoRA strength 1")).toHaveValue(0.5);

    fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: otherProfile.value } });
    await waitFor(() => expect(screen.queryByLabelText("Local LoRA strength 1")).not.toBeInTheDocument());
    fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: localProfile.value } });
    await waitFor(() => expect(screen.getByLabelText("Local Wan LoRA")).toHaveValue("none"));
    expect(screen.queryByLabelText("Local LoRA strength 1")).not.toBeInTheDocument();
  });

  it("does not clear a restored third-profile LoRA when Creation settings arrive after the first catalog profile", async () => {
    const client = createFakeVideoApiClient();
    const originalCapabilities = client.getCapabilities;
    const localLora = { id: "wad_local_lora_22334455", label: "Wan Motion", stages: ["model"] as Array<"model"> };
    const localProfile: VideoProfile = {
      value: "vpf_local_truevision_i2v",
      label: "Wan Truevision I2V",
      verification: "verified",
      enabled: true,
      workflowSelectorId: "wsl_local_truevision_i2v",
      workflowVersionId: "wfv_local_truevision_i2v",
      renderProfileId: "rpf_local_truevision_i2v",
      modelId: "gmd_local_truevision_i2v",
      generationModelIds: ["gmd_local_truevision_i2v"],
      generationModelOptions: [{ id: "gmd_local_truevision_i2v", label: "Wan Truevision" }],
      adapterId: "wad_local_truevision_i2v",
      localVideoAdapterId: "wad_local_truevision_i2v",
      localLoraOptions: [localLora],
      supportedBindingRoles: ["first_frame"],
      inputRoles: [{ role: "first_frame", label: "First frame", media: "picture", required: true, enabled: true, verification: "verified" }],
      requiredBindingRoles: ["first_frame"],
      stages: [],
    };
    const h3Profile: VideoProfile = { ...localProfile, value: "vpf_h3_i2va", label: "MiniMax H3 I2VA", nativeH3: true, mode: "I2VA", workflowSelectorId: "wsl_h3_i2va", workflowVersionId: "wfv_h3_i2va", renderProfileId: "rpf_h3_i2va", modelId: "gmd_h3_i2va", generationModelIds: ["gmd_h3_i2va"], generationModelOptions: [{ id: "gmd_h3_i2va", label: "H3 I2VA" }], adapterId: "wad_h3_runtime", localVideoAdapterId: undefined, localLoraOptions: [] };
    const t2vProfile: VideoProfile = { ...h3Profile, value: "vpf_h3_t2va", label: "MiniMax H3 T2VA", mode: "T2VA", workflowSelectorId: "wsl_h3_t2va", workflowVersionId: "wfv_h3_t2va", renderProfileId: "rpf_h3_t2va", modelId: "gmd_h3_t2va", generationModelIds: ["gmd_h3_t2va"], generationModelOptions: [{ id: "gmd_h3_t2va", label: "H3 T2VA" }] };
    client.listProfiles = vi.fn(async () => [h3Profile, t2vProfile, localProfile]);
    client.getCapabilities = vi.fn(async () => ({ ...(await originalCapabilities()), workflows: [], stages: [] }));
    const baseProps = { apiClient: client, creationArtifactId: "pdr_late_creation_settings" };
    const { rerender } = render(<VideoWorkspace {...baseProps} creationArtifactSettings={{}} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(h3Profile.value));
    rerender(<VideoWorkspace {...baseProps} creationArtifactSettings={{ workflow: localProfile.workflowSelectorId, workflow_version: localProfile.workflowVersionId, render_profile: localProfile.renderProfileId, generation_model: localProfile.modelId, local_loras: [{ adapter_id: localLora.id, stage: "model", strength: 0.5 }] }} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(localProfile.value));
    await waitFor(() => expect(screen.getByLabelText("Local LoRA strength 1")).toHaveValue(0.5));
    expect(screen.getByText("Wan Motion")).toBeInTheDocument();
    expect(screen.getByLabelText("Local LoRA stage 1")).toHaveValue("model");
  });
});
