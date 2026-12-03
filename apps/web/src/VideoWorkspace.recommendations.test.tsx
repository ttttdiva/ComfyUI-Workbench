import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { VideoWorkspace } from "./VideoWorkspace";
import { createFakeVideoApiClient } from "./api/videoClient";
import type { VideoApiClient, VideoProfile } from "./api/videoTypes";

const loraId = "wad_h3_lora_12345678";
const presetRef = { presetId: "pst_video_rec_12345678", presetRevision: 2, checksum: "a".repeat(64) };

function fixture(): VideoApiClient {
  const client = createFakeVideoApiClient();
  const originalCapabilities = client.getCapabilities;
  const profile: VideoProfile = {
    value: "vpf_recommendation_h3",
    label: "Recommendation H3",
    verification: "verified",
    enabled: true,
    nativeH3: true,
    mode: "I2VA",
    workflowSelectorId: "wsl_recommendation_h3",
    workflowVersionId: "wfv_recommendation_h3",
    renderProfileId: "rpf_recommendation_h3",
    modelId: "gmd_recommendation_h3",
    generationModelIds: ["gmd_recommendation_h3"],
    generationModelOptions: [{ id: "gmd_recommendation_h3", label: "Recommendation H3" }],
    adapterId: "wad_recommendation_h3",
    h3LoraOptions: [{ id: loraId, label: "Recommendation LoRA" }],
    h3LoraDefaultStrength: 1,
    supportedBindingRoles: ["first_frame"],
    inputRoles: [{ role: "first_frame", label: "First frame", media: "picture", required: true, enabled: true, verification: "verified" }],
    requiredBindingRoles: ["first_frame"],
    stages: [],
  };
  client.listProfiles = vi.fn(async () => [profile]);
  client.getCapabilities = vi.fn(async () => ({ ...(await originalCapabilities()), workflows: [], stages: [], capabilities: (await originalCapabilities()).capabilities.map((item) => ({ ...item, verification: "verified" as const })) }));
  return client;
}

describe("Video recommendation switch persistence", () => {
  it("saves independent model/LoRA switches in snake_case and restores them", async () => {
    const client = fixture();
    const state = vi.fn();
    const savedSettings = {
      workflow: "wsl_recommendation_h3",
      workflow_version: "wfv_recommendation_h3",
      render_profile: "rpf_recommendation_h3",
      generation_model: "gmd_recommendation_h3",
      h3_lora: { adapter_id: loraId, strength: 0.5 },
      recommendation_preset_refs: [presetRef],
      recommendation_switches: { model: { settings_enabled: true, prompt_enabled: false }, loras: { [loraId]: { settings_enabled: false, prompt_enabled: true } } },
    };
    const props = { apiClient: client, allowSimulation: true, creationArtifactId: "pdr_recommendation_switches", creationArtifactSettings: savedSettings, recommendationPresetRefs: [presetRef], onCurrentCreationStateChange: state };
    const { rerender } = render(<VideoWorkspace {...props} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue("vpf_recommendation_h3"));
    await waitFor(() => expect(screen.getByLabelText("Apply model settings")).toBeChecked());
    expect(screen.getByLabelText("Apply model prompt overlay")).not.toBeChecked();
    expect(screen.getByLabelText("Apply settings")).not.toBeChecked();
    expect(screen.getByLabelText("Apply prompt")).toBeChecked();

    fireEvent.click(screen.getByLabelText("Apply model prompt overlay"));
    fireEvent.click(screen.getByLabelText("Apply settings"));
    await waitFor(() => expect(state.mock.calls.some(([entry]) => entry.settings?.recommendation_switches?.model?.prompt_enabled === true && entry.settings?.recommendation_switches?.loras?.[loraId]?.settings_enabled === true && entry.settings?.recommendation_switches?.loras?.[loraId]?.prompt_enabled === true)).toBe(true));
    const latest = state.mock.calls.at(-1)?.[0]?.settings ?? savedSettings;

    rerender(<VideoWorkspace {...props} creationArtifactRestoreEpoch={1} creationArtifactSettings={latest} />);
    await waitFor(() => expect(screen.getByLabelText("Apply model prompt overlay")).toBeChecked());
    expect(screen.getByLabelText("Apply settings")).toBeChecked();
    expect(screen.getByLabelText("Apply prompt")).toBeChecked();
  });

  it("keeps an explicit all-off switch snapshot through a fresh restore", async () => {
    const client = fixture();
    const state = vi.fn();
    const savedSettings = {
      workflow: "wsl_recommendation_h3",
      workflow_version: "wfv_recommendation_h3",
      render_profile: "rpf_recommendation_h3",
      generation_model: "gmd_recommendation_h3",
      h3_lora: { adapter_id: loraId, strength: 0.5 },
      recommendation_preset_refs: [presetRef],
      recommendation_switches: { model: { settings_enabled: false, prompt_enabled: false }, loras: { [loraId]: { settings_enabled: false, prompt_enabled: false } } },
    };
    const props = { apiClient: client, allowSimulation: true, creationArtifactId: "pdr_recommendation_switches_off", creationArtifactSettings: savedSettings, recommendationPresetRefs: [presetRef], onCurrentCreationStateChange: state };
    const { rerender } = render(<VideoWorkspace {...props} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue("vpf_recommendation_h3"));
    await waitFor(() => expect(screen.getByLabelText("Apply settings")).toBeInTheDocument());
    await waitFor(() => expect(state.mock.calls.some(([entry]) => entry.settings?.recommendation_switches?.model?.settings_enabled === false && entry.settings?.recommendation_switches?.model?.prompt_enabled === false && entry.settings?.recommendation_switches?.loras?.[loraId]?.settings_enabled === false && entry.settings?.recommendation_switches?.loras?.[loraId]?.prompt_enabled === false)).toBe(true));
    expect(screen.getByLabelText("Apply model settings")).not.toBeChecked();
    expect(screen.getByLabelText("Apply model prompt overlay")).not.toBeChecked();
    expect(screen.getByLabelText("Apply settings")).not.toBeChecked();
    expect(screen.getByLabelText("Apply prompt")).not.toBeChecked();

    const snapshot = state.mock.calls.find(([entry]) => entry.settings?.recommendation_switches?.model?.settings_enabled === false && entry.settings?.recommendation_switches?.model?.prompt_enabled === false && entry.settings?.recommendation_switches?.loras?.[loraId]?.settings_enabled === false && entry.settings?.recommendation_switches?.loras?.[loraId]?.prompt_enabled === false)?.[0]?.settings ?? savedSettings;
    rerender(<VideoWorkspace {...props} creationArtifactRestoreEpoch={1} creationArtifactSettings={snapshot} />);
    await waitFor(() => expect(screen.getByLabelText("Apply settings")).toBeInTheDocument());
    expect(screen.getByLabelText("Apply model settings")).not.toBeChecked();
    expect(screen.getByLabelText("Apply model prompt overlay")).not.toBeChecked();
    expect(screen.getByLabelText("Apply settings")).not.toBeChecked();
    expect(screen.getByLabelText("Apply prompt")).not.toBeChecked();
  });

  it("gives canonical snake_case false values precedence over stale camelCase true values", async () => {
    const client = fixture();
    const savedSettings = {
      workflow: "wsl_recommendation_h3",
      workflow_version: "wfv_recommendation_h3",
      render_profile: "rpf_recommendation_h3",
      generation_model: "gmd_recommendation_h3",
      h3_lora: { adapter_id: loraId, strength: 0.5 },
      recommendation_preset_refs: [presetRef],
      recommendation_switches: {
        model: { settings_enabled: false, settingsEnabled: true, prompt_enabled: false, promptEnabled: true },
        loras: { [loraId]: { settings_enabled: false, settingsEnabled: true, prompt_enabled: false, promptEnabled: true } },
      },
    };
    render(<VideoWorkspace apiClient={client} allowSimulation creationArtifactId="pdr_recommendation_mixed" creationArtifactSettings={savedSettings} recommendationPresetRefs={[presetRef]} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue("vpf_recommendation_h3"));
    await waitFor(() => expect(screen.getByLabelText("Apply settings")).toBeInTheDocument());
    expect(screen.getByLabelText("Apply model settings")).not.toBeChecked();
    expect(screen.getByLabelText("Apply model prompt overlay")).not.toBeChecked();
    expect(screen.getByLabelText("Apply settings")).not.toBeChecked();
    expect(screen.getByLabelText("Apply prompt")).not.toBeChecked();
  });
});
