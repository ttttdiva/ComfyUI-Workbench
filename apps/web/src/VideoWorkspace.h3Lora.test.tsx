import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { VideoWorkspace } from "./VideoWorkspace";
import { createFakeVideoApiClient } from "./api/videoClient";
import type { VideoApiClient, VideoProfile } from "./api/videoTypes";

const h3Profile: VideoProfile = { value: "vpf_h3", label: "MiniMax H3", verification: "verified", enabled: true, nativeH3: true, mode: "T2VA", workflowSelectorId: "wsl_h3", workflowVersionId: "wfv_h3", renderProfileId: "rpf_h3", modelId: "gmd_h3", generationModelIds: ["gmd_h3", "gmd_h3_alt"], generationModelOptions: [{ id: "gmd_h3", label: "H3 Base" }], adapterId: "wad_runtime", h3LoraOptions: [{ id: "wad_age", label: "Age Slider" }, { id: "wad_ppp", label: "PPP" }], h3LoraDefaultStrength: 1, stages: [] };
const otherProfile: VideoProfile = { ...h3Profile, value: "vpf_other", label: "Other video", nativeH3: false, workflowSelectorId: "wsl_other", workflowVersionId: "wfv_other", renderProfileId: "rpf_other", modelId: "gmd_other", generationModelIds: ["gmd_other"], generationModelOptions: [{ id: "gmd_other", label: "Other model" }], h3LoraOptions: [] };
function fixture(profiles = [h3Profile, otherProfile]): VideoApiClient {
  const client = createFakeVideoApiClient(); const originalCapabilities = client.getCapabilities;
  client.listProfiles = vi.fn(async () => profiles);
  client.getCapabilities = vi.fn(async () => {
    const caps = await originalCapabilities();
    return { ...caps, capabilities: caps.capabilities.map((item) => ({ ...item, verification: "verified" as const })), models: caps.models.filter((item) => item.provider).map((item) => ({ ...item, verification: "verified" as const })), workflows: [], adapters: [], presets: [], stages: [] };
  }); return client;
}
async function pick(label: string, option: string) {
  const user = userEvent.setup(); await user.click(screen.getByRole("combobox", { name: label }));
  await user.click(await screen.findByRole("option", { name: option }));
}
async function loaded() { await waitFor(() => expect(screen.getByRole("combobox", { name: "Video model" })).toHaveTextContent("H3 Base")); }

describe("通常VideoのモデルとH3 LoRA選択", () => {
  it("capabilitiesにモデル一覧がなくてもprofileのモデル名を表示し、他profileを混ぜない", async () => {
    render(<VideoWorkspace apiClient={fixture()} />); await loaded(); await pick("Video model", "MiniMax H3 · Model 2");
    expect(screen.getByRole("combobox", { name: "Video model" })).toHaveTextContent("MiniMax H3 · Model 2");
    expect(screen.queryByText("gmd_h3_alt")).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: "vpf_other" } });
    expect(screen.getByRole("combobox", { name: "Video model" })).toHaveTextContent("Other model");
    await userEvent.setup().click(screen.getByRole("combobox", { name: "Video model" }));
    expect(screen.queryByRole("option", { name: "H3 Base" })).not.toBeInTheDocument();
  });
  it("LoRAは初期未選択で、選択した名前・強度をruntime adapterとは別に送る", async () => {
    const client = fixture(); const create = vi.spyOn(client, "createManualPlan"); const generate: { current?: () => void | Promise<void> } = {};
    render(<VideoWorkspace apiClient={client} consolidatedPrimary primaryGenerateRef={generate} currentPrompt="Quiet light" />); await loaded();
    expect(screen.getByRole("combobox", { name: "H3 LoRA" })).toHaveTextContent("None"); expect(screen.queryByLabelText("H3 LoRA strength")).not.toBeInTheDocument();
    await pick("H3 LoRA", "Age Slider"); expect(screen.getByLabelText("H3 LoRA strength")).toHaveValue(1);
    await userEvent.setup().click(screen.getByRole("button", { name: /H3 LoRA strength guidance/ }));
    expect(screen.getByText(/LoRA variant compatibility and publisher recommendations are not verified/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("H3 LoRA strength"), { target: { value: "0.75" } });
    await act(async () => { await generate.current?.(); });
    expect(create).toHaveBeenCalledWith(expect.objectContaining({ generationModel: "gmd_h3", adapter: "wad_runtime", h3Lora: { adapterId: "wad_age", strength: 0.75 } }));
  });
  it("profile変更・再選択・scope変更でLoRA選択を消去する", async () => {
    const client = fixture(); const state = vi.fn(); const { rerender } = render(<VideoWorkspace apiClient={client} onCurrentCreationStateChange={state} />);
    await loaded(); await pick("H3 LoRA", "PPP"); fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: "vpf_other" } });
    expect(screen.queryByRole("combobox", { name: "H3 LoRA" })).not.toBeInTheDocument(); expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ settings: expect.objectContaining({ h3_lora: null }) }));
    fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: "vpf_h3" } }); expect(screen.getByRole("combobox", { name: "H3 LoRA" })).toHaveTextContent("None");
    await pick("H3 LoRA", "Age Slider"); rerender(<VideoWorkspace apiClient={fixture()} onCurrentCreationStateChange={state} />); await loaded();
    expect(screen.getByRole("combobox", { name: "H3 LoRA" })).toHaveTextContent("None"); expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ settings: expect.objectContaining({ h3_lora: null }) }));
  });
  it.each(["", "-0.1", "2.1"])("不正な強度では生成しない: %s", async (strength) => {
    const client = fixture(); const create = vi.spyOn(client, "createManualPlan"); const generate: { current?: () => void | Promise<void> } = {};
    render(<VideoWorkspace apiClient={client} consolidatedPrimary primaryGenerateRef={generate} currentPrompt="Quiet light" />); await loaded(); await pick("H3 LoRA", "Age Slider");
    fireEvent.change(screen.getByLabelText("H3 LoRA strength"), { target: { value: strength } }); expect(screen.getByLabelText("H3 LoRA strength")).toHaveAttribute("aria-invalid", "true");
    await act(async () => { await generate.current?.(); }); expect(create).not.toHaveBeenCalled();
  });
  it("LoRA変更をAssistant planの変更検出・再利用へ反映する", async () => {
    const client = fixture(); const create = vi.spyOn(client, "createManualPlan"); const reuse = vi.spyOn(client, "reusePlan"); const generate: { current?: () => void | Promise<void> } = {};
    render(<VideoWorkspace apiClient={client} consolidatedPrimary primaryGenerateRef={generate} />); await loaded();
    fireEvent.click(screen.getByRole("button", { name: "Update final prompt" })); await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(screen.getByRole("button", { name: "Update final prompt" })).toBeEnabled()); await pick("H3 LoRA", "PPP");
    fireEvent.click(screen.getByRole("button", { name: "Update final prompt" })); await waitFor(() => expect(reuse).toHaveBeenCalledWith(expect.any(String), expect.objectContaining({ h3Lora: { adapterId: "wad_ppp", strength: 1 } })));
    await waitFor(() => expect(screen.getByRole("button", { name: "Update final prompt" })).toBeEnabled()); fireEvent.change(screen.getByLabelText("H3 LoRA strength"), { target: { value: "0.5" } });
    await act(async () => { await generate.current?.(); }); expect(create).toHaveBeenLastCalledWith(expect.objectContaining({ source: "manual", h3Lora: { adapterId: "wad_ppp", strength: 0.5 } }));
  });
});

it("H3の実行defaultを表示し、未結線の汎用Strength/Variationを公開しない", async () => {
  const client = fixture([{ ...h3Profile, defaults: { width: 1344, height: 768, duration_ms: 1625, fps: 24, codec: "h264", audio: true, denoise: 1 } }, otherProfile]);
  const create = vi.spyOn(client, "createManualPlan"); const generate: { current?: () => void | Promise<void> } = {};
  render(<VideoWorkspace apiClient={client} consolidatedPrimary primaryGenerateRef={generate} currentPrompt="Quiet light" />); await loaded();
  expect(screen.getByLabelText("Video duration")).toHaveValue(1625);
  expect(screen.getByLabelText("Video denoise")).toHaveValue(1);
  expect(screen.getByLabelText("Video FPS")).toBeDisabled();
  expect(screen.getByLabelText("Video codec")).toBeDisabled();
  expect(screen.queryByLabelText("Video strength")).not.toBeInTheDocument();
  expect(screen.queryByLabelText("Video variation")).not.toBeInTheDocument();
  expect(screen.getByText(/H3 canvas: 1344 × 768/)).toBeInTheDocument();
  expect(screen.getByLabelText("Video denoise")).toBeDisabled();
  fireEvent.click(screen.getByRole("checkbox", { name: "Audio" }));
  await act(async () => { await generate.current?.(); });
  expect(create).toHaveBeenLastCalledWith(expect.objectContaining({ nativeH3: true, stageSettings: [], settings: expect.objectContaining({ width: 1344, height: 768, durationMs: 1625, denoise: 1, audio: false }) }));
  fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: "vpf_other" } });
  expect(screen.getByLabelText("Video strength")).toBeInTheDocument();
  expect(screen.getByLabelText("Video variation")).toBeInTheDocument();
});

it("H3のframe grid外のdurationは実行前に理由を出して止める", async () => {
  const client = fixture(); const create = vi.spyOn(client, "createManualPlan"); const generate: { current?: () => void | Promise<void> } = {};
  render(<VideoWorkspace apiClient={client} consolidatedPrimary primaryGenerateRef={generate} currentPrompt="Quiet light" />); await loaded();
  fireEvent.change(screen.getByLabelText("Video duration"), { target: { value: "5000" } });
  expect(screen.getByRole("alert")).toHaveTextContent("17k+5 frames");
  await act(async () => { await generate.current?.(); });
  expect(create).not.toHaveBeenCalled();
});

it("Apply後にLoRAを変更すると古いapplicationをConfirmできない", async () => {
  const client = fixture();
  const confirm = vi.spyOn(client, "confirmApplication");
  const generate: { current?: () => void | Promise<void> } = {};
  render(<VideoWorkspace apiClient={client} primaryGenerateRef={generate} currentPrompt="Quiet light" />);
  await loaded();
  await act(async () => { await generate.current?.(); });
  await waitFor(() => expect(screen.getByRole("button", { name: "Preview prompt" })).toBeInTheDocument());
  fireEvent.click(screen.getByRole("button", { name: "Preview prompt" }));
  await waitFor(() => expect(screen.getByRole("button", { name: "Apply workflow proposal" })).toBeEnabled());
  fireEvent.click(screen.getByRole("button", { name: "Apply workflow proposal" }));
  await waitFor(() => expect(screen.getByRole("button", { name: "Confirm & Queue" })).toBeInTheDocument());
  await pick("H3 LoRA", "Age Slider");
  await waitFor(() => expect(screen.queryByRole("button", { name: "Confirm & Queue" })).not.toBeInTheDocument());
  expect(confirm).not.toHaveBeenCalled();
});

it("保存済みH3 LoRAの不正shapeをdropせずrestoreErrorへ出す", async () => {
  render(<VideoWorkspace apiClient={fixture()} creationArtifactId="art_video_corrupt" creationArtifactSettings={{ workflow: "wsl_h3", workflow_version: "wfv_h3", render_profile: "rpf_h3", generation_model: "gmd_h3", h3_lora: { adapter_id: "wad_age", strength: "bad" } }} />);
  await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("Saved H3 LoRA selection is invalid"));
});

it("H3 LoRAを順序付きで複数追加・削除し、単一legacy shapeとは分けて送る", async () => {
  const client = fixture(); const create = vi.spyOn(client, "createManualPlan"); const generate: { current?: () => void | Promise<void> } = {};
  render(<VideoWorkspace apiClient={client} consolidatedPrimary primaryGenerateRef={generate} currentPrompt="Quiet light" />); await loaded();
  await pick("H3 LoRA", "Age Slider");
  await pick("Add H3 LoRA", "PPP");
  expect(screen.getByRole("combobox", { name: "H3 LoRA 2" })).toHaveTextContent("PPP");
  fireEvent.change(screen.getByLabelText("H3 LoRA strength"), { target: { value: "0.4" } });
  fireEvent.change(screen.getByLabelText("H3 LoRA strength 2"), { target: { value: "0.8" } });
  await act(async () => { await generate.current?.(); });
  expect(create).toHaveBeenLastCalledWith(expect.objectContaining({ h3Lora: null, h3Loras: [{ adapterId: "wad_age", strength: 0.4 }, { adapterId: "wad_ppp", strength: 0.8 }] }));
  fireEvent.click(screen.getByRole("button", { name: "Remove H3 LoRA 2" }));
  expect(screen.queryByLabelText("H3 LoRA strength 2")).not.toBeInTheDocument();
});
