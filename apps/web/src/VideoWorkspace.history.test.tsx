import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { LLMWorkspace } from "./LLMWorkspace";
import App from "./App";
import { VideoWorkspace } from "./VideoWorkspace";
import { createFakeLLMApiClient } from "./api/llmClient";
import { createFakeVideoApiClient, createHttpVideoApiClient } from "./api/videoClient";
import type { VideoApiClient, VideoCapabilities, VideoPlan, VideoProfile } from "./api/videoTypes";
import type { CreationArtifact } from "./api/creationArtifactsClient";
import { createSimulationAppProps } from "./test/createSimulationAppProps";

const profile: VideoProfile = { value: "vpf_h3", label: "Native H3", enabled: true, verification: "verified", nativeH3: true, h3DenoiseFixed: 1, mode: "I2VA", workflowSelectorId: "wsl_h3", workflowVersionId: "wfv_h3", renderProfileId: "rpf_h3", generationModelIds: ["gmd_default", "gmd_saved"], modelId: "gmd_default", generationModelOptions: [{ id: "gmd_default", label: "H3 Default" }, { id: "gmd_saved", label: "H3 Saved" }], adapterId: "wad_native", h3LoraOptions: [{ id: "wad_age_12345678", label: "Age Slider" }], stages: [], supportedBindingRoles: ["first_frame"], defaults: { width: 1344, height: 768, duration_ms: 5167, fps: 24, denoise: 1 } };
const assets = [{ assetId: "ast_source", label: "Saved first frame", mediaType: "picture" as const, mimeType: "image/png", state: "ready" as const, checksum: "a".repeat(64), contentUrl: "/api/v1/assets/ast_source/content" }];
const rawPlan = { video_plan_id: "vpl_saved", mode: "manual", prompt: "Saved quiet scene", plan_checksum: "e".repeat(64), workflow_selection: { workflow_selector_id: "wsl_h3", workflow_version_id: "wfv_h3", render_profile_id: "rpf_h3", generation_model_id: "gmd_saved", adapter_id: "wad_native", verified: true, h3_lora: { adapter_id: "wad_age_12345678", strength: 0.85 }, named_parameters: [{ name: "seed", value: 7301013 }, { name: "denoise", value: 0.35 }] }, asset_bindings: [{ source_type: "asset", source_id: "ast_source", source_checksum: "a".repeat(64), role: "first_frame", label: "<Picture 1>", media_type: "image" }], media_settings: { width: 768, height: 768, duration_ms: 1625, fps: 24, codec: "h264", audio: { enabled: true, codec: "aac", sample_rate_hz: null, channels: null } } };
const saved: CreationArtifact = { id: "vpl_saved", media: "video", label: "Saved H3", prompt: "Saved quiet scene", revisionId: "prv_saved", revisionChecksum: "e".repeat(64), revision: 1, status: "succeeded", settings: {}, references: [{ reference_id: "ast_source", source_type: "asset", role: "first_frame", checksum: "a".repeat(64) }], outputIds: ["ast_saved"], outputCount: 1, latestOutput: { media: "video", status: "succeeded", assetId: "ast_saved", createdAt: "2026-10-05T00:00:00Z", updatedAt: "2026-10-05T00:00:00Z", label: "Saved H3 output" }, createdAt: "2026-10-05T00:00:00Z", updatedAt: "2026-10-05T00:00:00Z" };
const catalogDefaultProfile: VideoProfile = { ...profile, value: "vpf_catalog_default", label: "Catalog default", workflowSelectorId: undefined, workflowVersionId: undefined, renderProfileId: undefined, generationModelIds: ["gmd_catalog"], generationModelOptions: [{ id: "gmd_catalog", label: "Catalog Default" }], modelId: "gmd_catalog", h3LoraOptions: [] };
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}
function client() {
  const api = createFakeVideoApiClient();
  const caps = api.getCapabilities;
  api.getCapabilities = async () => { const value = await caps(); return { ...value, workflows: [], stages: [], capabilities: value.capabilities.map(item => ({ ...item, verification: "verified" as const })) }; };
  api.listProfiles = vi.fn(async () => [profile]);
  const http = createHttpVideoApiClient({ workspaceId: "wsp_test", projectId: "prj_test", fetchImpl: vi.fn<typeof fetch>(async () => new Response(JSON.stringify(rawPlan), { status: 200 })) });
  api.getPlan = vi.fn(http.getPlan);
  return api;
}
function HistoryHost({ api, initial, save }: { api: VideoApiClient; initial?: CreationArtifact; save?: (artifact: CreationArtifact, prompt: string) => Promise<CreationArtifact> }) {
  const [selected, setSelected] = useState(initial);
  const [epoch, setEpoch] = useState(0);
  const [prompt, setPrompt] = useState(initial?.prompt ?? "New quiet scene");
  const [llm] = useState(createFakeLLMApiClient);
  const [artifactsApi] = useState(() => ({ list: async () => [saved], create: async () => saved, rename: async () => saved, save: async () => { throw new Error("immutable VideoPlan cannot be saved"); } }));
  return <LLMWorkspace creationArtifactsApiClient={artifactsApi} onCreationArtifactSave={save} apiClient={llm} videoApiClient={api} videoAssets={assets} patterns={[]} renderProfiles={[]} subtab="video" createSurface="video-generate" prompt={prompt} setPrompt={setPrompt} onManualGenerate={async () => undefined} onOpenLibrary={() => undefined} onOpenGallery={() => undefined} onOpenSettings={() => undefined} activeCreationArtifact={selected} creationArtifacts={[saved]} creationArtifactRestoreEpoch={epoch} onCreationArtifactSelect={artifact => { setSelected(artifact); setEpoch(value => value + 1); setPrompt(artifact.prompt ?? ""); }} />;
}
async function settingsTab() {
  await waitFor(() => expect(screen.getByRole("combobox", { name: "Video model" })).toHaveTextContent(/H3/));
  fireEvent.click(screen.getByRole("tab", { name: "Settings" }));
}
async function loadSavedSettings() {
  fireEvent.contextMenu(screen.getByRole("button", { name: "Select Saved H3" }));
  fireEvent.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
  await waitFor(() => expect(screen.getByLabelText("Video seed")).toHaveValue(7301013));
}

describe("Historyの実設定復元経路", () => {
  it("URLから開いた動画履歴の初期フレームを元のOutputVersionで再利用する", async () => {
    const api = client();
    const planId = "vpl_saved_output_version_1234";
    const source = { source_type: "output_version", source_id: "outv_saved_frame", source_checksum: "a".repeat(64), role: "first_frame", label: "<Picture 1>", media_type: "image" };
    const material = { handle: "lighting-guide", component_id: "pco_lighting_12345678", component_revision_id: "pcr_lighting_12345678", checksum: "b".repeat(64) };
    const http = createHttpVideoApiClient({ workspaceId: "wsp_test", projectId: "prj_test", fetchImpl: vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ ...rawPlan, video_plan_id: planId, prompt: "Saved scene @lighting-guide", asset_bindings: [source], material_bindings: [material] }))) });
    api.getPlan = vi.fn(http.getPlan);
    const create = vi.spyOn(api, "createManualPlan");
    const previous = window.location.href;
    window.history.replaceState({}, "", `/?studio=create&surface=video-generate&artifact=${planId}`);
    try {
      render(<App {...createSimulationAppProps({ videoApiClient: api, creationArtifactsApiClient: { list: vi.fn(async () => []), create: vi.fn(), rename: vi.fn(), save: vi.fn() } })} persistNavigation />);
      await settingsTab();
      const updateDenoise = await screen.findByRole("button", { name: "新規生成をDenoise 1.0にする" });
      fireEvent.click(updateDenoise);
      const generate = screen.getByRole("button", { name: "Generate" });
      await waitFor(() => expect(generate).toBeEnabled());
      fireEvent.click(generate);
      await waitFor(() => expect(create).toHaveBeenCalledWith(expect.objectContaining({
        bindings: [expect.objectContaining({ sourceType: "output_version", sourceId: source.source_id, sourceChecksum: source.source_checksum, role: source.role })],
        materialBindings: [material],
      })));
    } finally {
      window.history.replaceState({}, "", previous);
    }
  }, 15000);

  it("ユーザーのClearはcleanup markerなしで選択解除を通知する", () => {
    const onAssistantArtifactChange = vi.fn();
    render(<VideoWorkspace apiClient={client()} assets={assets} onAssistantArtifactChange={onAssistantArtifactChange} />);
    fireEvent.click(screen.getByRole("button", { name: "Clear" }));
    expect(onAssistantArtifactChange.mock.calls.at(-1)).toEqual([undefined]);
  });
  it("previewは設定を変えず、設定を読み込むで全controls復元。旧.35から新規1.0生成へ戻れる", async () => {
    const api = client(); const create = vi.spyOn(api, "createManualPlan");
    const save = vi.fn(async () => { throw new Error("immutable VideoPlan cannot be saved"); });
    render(<HistoryHost api={api} save={save} />); await settingsTab();
    expect(screen.getByLabelText("Video seed")).toHaveValue(42);
    fireEvent.click(screen.getByRole("button", { name: "Select Saved H3" }));
    expect(screen.getByLabelText("Video seed")).toHaveValue(42);
    await loadSavedSettings();
    expect(screen.getByLabelText("Video denoise")).toHaveValue(0.35);
    expect(screen.getByLabelText("Video denoise")).toBeDisabled();
    expect(screen.getByRole("checkbox", { name: "Audio" })).toBeChecked();
    expect(screen.getByLabelText("Video duration")).toHaveValue(1625);
    expect(screen.getByText(/H3 canvas: 768 × 768/)).toBeInTheDocument();
    const generate = screen.getByRole("button", { name: "Generate" });
    expect(generate).toBeDisabled(); expect(create).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "新規生成をDenoise 1.0にする" }));
    await waitFor(() => expect(generate).toBeEnabled());
    fireEvent.click(generate);
    await waitFor(() => expect(create).toHaveBeenCalledWith(expect.objectContaining({ generationModel: "gmd_saved", h3Lora: { adapterId: "wad_age_12345678", strength: 0.85 }, settings: expect.objectContaining({ seed: 7301013, denoise: 1, width: 768, height: 768, audio: true }), bindings: [expect.objectContaining({ assetId: "ast_source", role: "first_frame" })] })));
    expect(save).not.toHaveBeenCalled();
    expect(rawPlan.workflow_selection.named_parameters).toContainEqual({ name: "denoise", value: 0.35 });
    // 同じHistoryをもう一度明示選択しても、保存値を復帰できる。
    fireEvent.change(screen.getByLabelText("Video seed"), { target: { value: "777" } });
    await loadSavedSettings(); expect(screen.getByLabelText("Video denoise")).toHaveValue(0.35);
  });
  it("fresh reloadはcatalog既定値で保存seed/denoiseを上書きしない", async () => {
    const api = client(); render(<HistoryHost api={api} initial={saved} />); await settingsTab();
    await waitFor(() => expect(screen.getByLabelText("Video seed")).toHaveValue(7301013));
    expect(screen.getByLabelText("Video denoise")).toHaveValue(0.35);
    fireEvent.click(screen.getByRole("tab", { name: "Model" }));
    expect(screen.getByLabelText("Video profile")).toHaveValue(profile.value);
    expect(screen.getByLabelText("Video workflow")).toHaveValue("wsl_h3");
    expect(screen.getByRole("combobox", { name: "Video model" })).toHaveTextContent("H3 Saved");
    fireEvent.click(screen.getByRole("tab", { name: "Inputs" }));
    expect(screen.getByLabelText("First frame asset")).toHaveValue("ast_source");
    expect(api.getPlan).toHaveBeenCalledWith("vpl_saved");
  });
  it("capability workflowを順序維持し、同IDのprofile fallbackを重複追加せず不足selectorだけ補完する", async () => {
    const api = client();
    const baseCapabilities = await api.getCapabilities();
    api.getCapabilities = vi.fn(async () => ({
      ...baseCapabilities,
      workflows: [
        { value: "wsl_h3", label: "Unavailable capability workflow", enabled: false, verification: "unverified" as const, workflowVersionId: "wfv_capability", renderProfileId: "rpf_capability" },
        { value: "wsl_capability_only", label: "Capability only", enabled: true, verification: "verified" as const, workflowVersionId: "wfv_capability_only", renderProfileId: "rpf_capability_only" },
      ],
    }));
    const profileOnly = { ...profile, value: "vpf_profile_only", label: "Profile fallback", workflowSelectorId: "wsl_profile_only", workflowVersionId: "wfv_profile_only", renderProfileId: "rpf_profile_only", generationModelIds: ["gmd_profile_only"], generationModelOptions: [{ id: "gmd_profile_only", label: "Profile only" }], modelId: "gmd_profile_only" };
    api.listProfiles = vi.fn(async () => [profile, profileOnly]);
    render(<VideoWorkspace apiClient={api} />);
    await waitFor(() => expect(screen.getByLabelText("Video workflow")).toHaveValue("wsl_h3"));
    const workflow = screen.getByLabelText("Video workflow");
    const options = Array.from(workflow.querySelectorAll("option"));
    expect(options.map((option) => option.value)).toEqual(["", "wsl_h3", "wsl_capability_only", "wsl_profile_only"]);
    expect(options.filter((option) => option.value === "wsl_h3")).toHaveLength(1);
    expect(options.find((option) => option.value === "wsl_h3")).toBeDisabled();
  });
  it.each(["catalog-first", "plan-first"] as const)("a delayed capabilities/profile catalog does not apply draft defaults while an immutable plan is restoring (%s)", async (resolutionOrder) => {
    const api = client();
    const savedPromptModel = { value: "lmd_saved_prompt", label: "Saved prompt model", provider: "llp_fake_video_00000001", verification: "configured" as const, enabled: true, configured: true, available: true, status: "available" };
    const catalogDefaultPromptModel = { value: "lmd_catalog_default", label: "Catalog default prompt model", provider: "llp_fake_video_00000001", verification: "configured" as const, enabled: true, configured: true, available: true, status: "available" };
    const firstCapabilities = { ...(await api.getCapabilities()), models: [savedPromptModel] };
    const plan = await api.getPlan("vpl_saved");
    const lateCapabilities = deferred<VideoCapabilities>();
    const lateProfiles = deferred<VideoProfile[]>();
    let catalogRequest = 0;
    api.getCapabilities = vi.fn(() => ++catalogRequest === 1 ? Promise.resolve(firstCapabilities) : lateCapabilities.promise);
    api.listProfiles = vi.fn(() => catalogRequest === 1 ? Promise.resolve([profile]) : lateProfiles.promise);
    api.listJobs = vi.fn(async () => []);
    const pendingPlan = deferred<VideoPlan>();
    api.getPlan = vi.fn(() => pendingPlan.promise);
    const createManualPlan = vi.spyOn(api, "createManualPlan");
    const onState = vi.fn();
    const initialSettings = { workflow: profile.workflowSelectorId!, workflow_version: profile.workflowVersionId!, render_profile: profile.renderProfileId!, generation_model: "gmd_saved", seed: 123, denoise: 1 };
    const props = { apiClient: api, assets, creationArtifactId: "pdr_before_plan_restore", creationArtifactSettings: initialSettings, currentPrompt: "Before restore", onCurrentCreationStateChange: onState };
    const { rerender } = render(<VideoWorkspace {...props} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(profile.value));
    await waitFor(() => expect(screen.getByLabelText("Video prompt LLM")).toHaveValue(savedPromptModel.value));
    rerender(<VideoWorkspace {...props} creationArtifactId="vpl_saved" creationArtifactSettings={{}} creationArtifactReferences={saved.references} creationArtifactRestoreEpoch={1} currentPrompt={saved.prompt} />);
    await waitFor(() => expect(api.getPlan).toHaveBeenCalledWith("vpl_saved"));
    const capabilities = { ...firstCapabilities, workflows: [{ value: "wsl_catalog_fallback", label: "Catalog workflow", enabled: true, verification: "verified" as const, workflowVersionId: "wfv_catalog_fallback", renderProfileId: "rpf_catalog_fallback" }], models: [catalogDefaultPromptModel, savedPromptModel] };
    const resolveCatalog = async () => {
      await act(async () => {
        lateProfiles.resolve([catalogDefaultProfile, profile]);
        lateCapabilities.resolve(capabilities);
      });
      if (resolutionOrder === "catalog-first") await waitFor(() => expect(vi.mocked(api.getPlan).mock.calls.length).toBeGreaterThan(1));
    };
    const resolvePlan = async () => {
      await act(async () => pendingPlan.resolve(plan));
      await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(profile.value));
    };
    if (resolutionOrder === "catalog-first") {
      await resolveCatalog();
      expect(screen.getByLabelText("Video profile")).toHaveValue("");
      await resolvePlan();
    } else {
      await resolvePlan();
      await resolveCatalog();
    }
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(profile.value));
    expect(screen.getByLabelText("Video workflow")).toHaveValue("wsl_h3");
    expect(screen.getByRole("combobox", { name: "Video model" })).toHaveTextContent("H3 Saved");
    expect(screen.getByLabelText("Video prompt LLM")).toHaveValue(savedPromptModel.value);
    expect(screen.getByLabelText("Video seed")).toHaveValue(7301013);
    expect(screen.getByLabelText("Video denoise")).toHaveValue(0.35);
    expect(screen.getByLabelText("First frame asset")).toHaveValue("ast_source");
    await waitFor(() => expect(onState).toHaveBeenLastCalledWith(expect.objectContaining({
      references: [expect.objectContaining({ reference_id: "ast_source", checksum: "a".repeat(64), role: "first_frame", source_type: "asset" })],
      settings: expect.objectContaining({ workflow: "wsl_h3", workflow_version: "wfv_h3", render_profile: "rpf_h3", generation_model: "gmd_saved", seed: 7301013, denoise: 0.35 }),
    })));
    expect(createManualPlan).not.toHaveBeenCalled();
  });
  it("遅い旧History応答がworkflow identityと参照を含め後から選んだ新しいHistoryを上書きしない", async () => {
    const api = client(); const plan = await api.getPlan("vpl_saved");
    const newPlan = { ...plan, id: "vpl_new", settings: { ...plan.settings, seed: 888, denoise: 1 } };
    const oldProfile: VideoProfile = { ...profile, value: "vpf_old", label: "Old profile", workflowSelectorId: "wsl_old", workflowVersionId: "wfv_old", renderProfileId: "rpf_old", generationModelIds: ["gmd_old"], generationModelOptions: [{ id: "gmd_old", label: "Old model" }], modelId: "gmd_old" };
    api.listProfiles = vi.fn(async () => [oldProfile, profile]);
    const oldPlan: VideoPlan = {
      ...newPlan,
      id: "vpl_old",
      selection: { workflowSelectorId: "wsl_old", workflowVersionId: "wfv_old", renderProfileId: "rpf_old", generationModelId: "gmd_old", adapterId: "wad_old" },
      workflow: "Old workflow",
      workflowVersion: "Old version",
      renderProfile: "Old profile",
      generationModel: "Old model",
      model: "Old model",
      bindings: [{ ...newPlan.bindings[0]!, assetId: "ast_old", sourceId: "ast_old", sourceChecksum: "b".repeat(64), sourceType: "asset" }],
    };
    const pendingOld = deferred<VideoPlan>();
    api.getPlan = vi.fn(id => id === "vpl_old" ? pendingOld.promise : Promise.resolve(newPlan));
    const onState = vi.fn();
    const oldAssets = [...assets, { assetId: "ast_old", label: "Old frame", mediaType: "picture" as const, mimeType: "image/png", state: "ready" as const, checksum: "b".repeat(64), contentUrl: "/api/v1/assets/ast_old/content" }];
    const { rerender } = render(<VideoWorkspace apiClient={api} assets={oldAssets} onCurrentCreationStateChange={onState} creationArtifactId="vpl_old" creationArtifactRestoreEpoch={1} currentPrompt="Old" />);
    await waitFor(() => expect(api.getPlan).toHaveBeenCalledWith("vpl_old"));
    rerender(<VideoWorkspace apiClient={api} assets={assets} onCurrentCreationStateChange={onState} creationArtifactId="vpl_new" creationArtifactRestoreEpoch={2} currentPrompt="New" />);
    await waitFor(() => expect(screen.getByLabelText("Video seed")).toHaveValue(888));
    const expectNewPlanState = () => expect(onState).toHaveBeenLastCalledWith(expect.objectContaining({
      references: [expect.objectContaining({ reference_id: "ast_source", checksum: "a".repeat(64), role: "first_frame", source_type: "asset" })],
      settings: expect.objectContaining({ workflow: "wsl_h3", workflow_version: "wfv_h3", render_profile: "rpf_h3", generation_model: "gmd_saved", seed: 888, denoise: 1 }),
    }));
    await waitFor(expectNewPlanState);
    await act(async () => pendingOld.resolve(oldPlan));
    expect(screen.getByLabelText("Video seed")).toHaveValue(888);
    expect(screen.getByLabelText("Video profile")).toHaveValue(profile.value);
    expect(screen.getByLabelText("Video workflow")).toHaveValue("wsl_h3");
    expect(screen.getByRole("combobox", { name: "Video model" })).toHaveTextContent("H3 Saved");
    expect(screen.getByLabelText("First frame asset")).toHaveValue("ast_source");
    expectNewPlanState();
  });
});

it("restores the saved Video prompt material revision and removes its pin when the handle is deleted", async () => {
  const textOnly: VideoProfile = { ...profile, mode: "T2VA", supportedBindingRoles: [], requiredBindingRoles: [] };
  const api = client();
  api.listProfiles = vi.fn(async () => [textOnly]);
  const pin = { handle: "studio-scene", component_id: "pco_scene_12345678", component_revision_id: "pcr_first_12345678", checksum: "c".repeat(64) };
  const state = vi.fn();
  const create = vi.spyOn(api, "createManualPlan");
  const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
  render(<VideoWorkspace apiClient={api} mediaFirst primaryGenerateRef={primaryGenerateRef} currentPrompt="Pan past @studio-scene slowly" creationArtifactId="pdr_material_video" creationArtifactSettings={{ workflow: profile.workflowSelectorId, workflow_version: profile.workflowVersionId, render_profile: profile.renderProfileId, generation_model: profile.modelId, material_bindings: [pin] }} creationArtifactReferences={[]} onCurrentCreationStateChange={state} />);
  await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ settings: expect.objectContaining({ material_bindings: [pin] }) })));
  await act(async () => { await primaryGenerateRef.current?.(); });
  await waitFor(() => expect(create).toHaveBeenCalledWith(expect.objectContaining({ prompt: "Pan past @studio-scene slowly", materialBindings: [pin] })));
  fireEvent.change(screen.getByLabelText("Final video prompt"), { target: { value: "Pan past the room slowly" } });
  await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ settings: expect.objectContaining({ material_bindings: [] }) })));
});

it("Projectの保存settingsもAPI参照のないdefaultへ戻さず復元する", async () => {
  const api = client();
  const settings = { workflow: "wsl_h3", workflow_version: "wfv_h3", render_profile: "rpf_h3", generation_model: "gmd_saved", adapter: "wad_native", seed: 987, denoise: 1, durationMs: 1625, width: 768, height: 768, audio: true, audioCodec: "aac", sampleRateHz: null, channels: null, h3_lora: { adapter_id: "wad_age_12345678", strength: 0.85 } };
  render(<VideoWorkspace apiClient={api} assets={assets} creationArtifactId="pdr_saved" creationArtifactSettings={settings} currentPrompt="Saved project" creationArtifactReferences={saved.references} />);
  await waitFor(() => expect(screen.getByLabelText("Video seed")).toHaveValue(987));
  expect(screen.getByRole("checkbox", { name: "Audio" })).toBeChecked();
  await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(profile.value));
  expect(screen.getByRole("combobox", { name: "Video model" })).toHaveTextContent("H3 Saved");
  expect(screen.getByLabelText("H3 LoRA strength")).toHaveValue(0.85);
  expect(api.getPlan).not.toHaveBeenCalled();
});

it("保存settings付きpdrでも空のPrompt LLMだけcatalog既定を使い、遅い再読込は選択済みBを維持する", async () => {
  const api = client();
  const baseCapabilities = await api.getCapabilities();
  const provider = "llp_fake_video_00000001";
  const modelA = { value: "lmd_prompt_a", label: "Prompt model A", provider, verification: "configured" as const, enabled: true, configured: true, available: true, status: "available" };
  const modelB = { value: "lmd_prompt_b", label: "Prompt model B", provider, verification: "configured" as const, enabled: true, configured: true, available: true, status: "available" };
  const capabilities = { ...baseCapabilities, models: [modelA, modelB] };
  const lateCapabilities = deferred<VideoCapabilities>();
  api.getCapabilities = vi.fn(() => lateCapabilities.promise).mockResolvedValueOnce(capabilities);
  const props = { apiClient: api, creationArtifactId: "pdr_prompt_models", creationArtifactSettings: { workflow_version_id: "wfv_h3", render_profile_id: "rpf_h3", seed: 456, denoise: 1 } };
  const { rerender } = render(<VideoWorkspace {...props} />);
  await waitFor(() => expect(screen.getByLabelText("Video seed")).toHaveValue(456));
  await waitFor(() => expect(screen.getByLabelText("Video prompt LLM")).toHaveValue(modelA.value));
  expect(screen.getByLabelText("Video prompt provider")).toHaveValue(modelA.provider);
  const optionB = screen.getByRole("option", { name: "Prompt model B · configured" });
  expect(optionB).toHaveValue(modelB.value);
  expect(optionB).toBeEnabled();
  fireEvent.change(screen.getByLabelText("Video prompt LLM"), { target: { value: modelB.value } });
  expect(screen.getByLabelText("Video prompt LLM")).toHaveValue(modelB.value);
  expect(screen.getByLabelText("Video prompt provider")).toHaveValue(modelB.provider);
  rerender(<VideoWorkspace {...props} creationArtifactRestoreEpoch={1} />);
  await waitFor(() => expect(api.getCapabilities).toHaveBeenCalledTimes(2));
  await act(async () => lateCapabilities.resolve(capabilities));
  expect(screen.getByLabelText("Video prompt LLM")).toHaveValue(modelB.value);
  expect(screen.getByLabelText("Video prompt provider")).toHaveValue(modelB.provider);
});

it("catalogにないidentityのpdrも直前documentのsettingsを残さず保存seedを復元する", async () => {
  const api = client();
  const { rerender } = render(<VideoWorkspace apiClient={api} creationArtifactId="pdr_legacy" creationArtifactSettings={{ workflow_version_id: "wfv_h3", render_profile_id: "rpf_h3", seed: 456, denoise: 1 }} />);
  await waitFor(() => expect(screen.getByLabelText("Video seed")).toHaveValue(456));
  rerender(<VideoWorkspace apiClient={api} creationArtifactId="pdr_missing_workflow" creationArtifactSettings={{ workflow: "wsl_missing", seed: 555, denoise: 1 }} />);
  await waitFor(() => expect(screen.getByText("The saved video workflow or model is unavailable. Select an available profile for a new video.")).toBeInTheDocument());
  expect(screen.getByLabelText("Video profile")).toHaveValue("");
  expect(screen.getByLabelText("Video seed")).toHaveValue(555);
  expect(screen.getByLabelText("Video denoise")).toHaveValue(1);
});

it("同revisionのpollは編集済みcontrolsを戻さず、明示epochだけ再復元する", async () => {
  const api = client();
  const props = { apiClient: api, assets, creationArtifactId: saved.id, creationArtifactRevisionId: saved.revisionId, creationArtifactSettings: {}, creationArtifactReferences: saved.references, currentPrompt: saved.prompt };
  const { rerender } = render(<VideoWorkspace {...props} creationArtifactRestoreEpoch={1} />);
  await waitFor(() => expect(screen.getByLabelText("Video seed")).toHaveValue(7301013));
  fireEvent.change(screen.getByLabelText("Video seed"), { target: { value: "999" } });
  const calls = vi.mocked(api.getPlan).mock.calls.length;
  rerender(<VideoWorkspace {...props} creationArtifactSettings={{}} creationArtifactReferences={saved.references.map(item => ({ ...item }))} creationArtifactRestoreEpoch={1} />);
  await act(async () => undefined);
  expect(screen.getByLabelText("Video seed")).toHaveValue(999);
  expect(api.getPlan).toHaveBeenCalledTimes(calls);
  rerender(<VideoWorkspace {...props} creationArtifactRestoreEpoch={2} />);
  await waitFor(() => expect(screen.getByLabelText("Video seed")).toHaveValue(7301013));
});

it("旧pdrのworkflow_version_id/render_profile_idを解決し、不明identityは先頭modelに置換しない", async () => {
  const api = client();
  const primaryState = vi.fn();
  const { rerender } = render(<VideoWorkspace apiClient={api} onPrimaryGenerateStateChange={primaryState} creationArtifactId="pdr_legacy" creationArtifactSettings={{ workflow_version_id: "wfv_h3", render_profile_id: "rpf_h3", seed: 456, denoise: 1 }} />);
  await waitFor(() => expect(screen.getByLabelText("Video seed")).toHaveValue(456));
  rerender(<VideoWorkspace apiClient={api} onPrimaryGenerateStateChange={primaryState} creationArtifactId="pdr_unknown" creationArtifactSettings={{ seed: 777, denoise: 1 }} />);
  await waitFor(() => expect(screen.getByText("The saved workflow identity is unavailable. Select a profile for a new video.")).toBeInTheDocument());
  expect(screen.getByLabelText("Video profile")).toHaveValue("");
  expect(screen.getByLabelText("Video seed")).toHaveValue(777);
  expect(screen.getByLabelText("Video denoise")).toHaveValue(1);
  expect(primaryState).toHaveBeenLastCalledWith(expect.objectContaining({ ready: false }));
});

it("plan準備をHistory選択で中断してもbusyが残らず、古い応答はqueueしない", async () => {
  const api = client(); const original = api.createManualPlan;
  let release: () => void = () => undefined;
  api.createManualPlan = vi.fn(input => new Promise<VideoPlan>(resolve => { release = () => { void original(input).then(resolve); }; }));
  const preview = vi.spyOn(api, "previewPlan");
  const savedPlan = await api.getPlan("vpl_saved");
  api.getPlan = vi.fn(async () => ({ ...savedPlan, settings: { ...savedPlan.settings, denoise: 1 } }));
  const generate: { current?: () => void | Promise<void> } = {}; const state = vi.fn();
  const props = { apiClient: api, assets, currentPrompt: "Prepare old plan", creationArtifactReferences: saved.references, consolidatedPrimary: true, primaryGenerateRef: generate, onPrimaryGenerateStateChange: state };
  const { rerender } = render(<VideoWorkspace {...props} />);
  await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ ready: true })));
  let pending: void | Promise<void>;
  act(() => { pending = generate.current?.(); });
  await waitFor(() => expect(api.createManualPlan).toHaveBeenCalledOnce());
  rerender(<VideoWorkspace {...props} creationArtifactId="vpl_saved" creationArtifactRestoreEpoch={1} />);
  await waitFor(() => expect(screen.getByLabelText("Video seed")).toHaveValue(7301013));
  await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ ready: true })));
  await act(async () => { release(); await pending; });
  expect(preview).not.toHaveBeenCalled();
});

it("同じpdrの設定再読込では手編集した参照も保存値へ戻す", async () => {
  const api = client();
  const props = { apiClient: api, assets, creationArtifactId: "pdr_same", creationArtifactSettings: { workflow_version_id: "wfv_h3", render_profile_id: "rpf_h3", seed: 456, denoise: 1 }, creationArtifactReferences: saved.references };
  const { rerender } = render(<VideoWorkspace {...props} creationArtifactRestoreEpoch={1} />);
  await waitFor(() => expect(screen.getByLabelText("First frame asset")).toHaveValue("ast_source"));
  await waitFor(() => expect(screen.getByLabelText("First frame asset")).toBeEnabled());
  fireEvent.change(screen.getByLabelText("First frame asset"), { target: { value: "" } });
  expect(screen.getByLabelText("First frame asset")).toHaveValue("");
  rerender(<VideoWorkspace {...props} creationArtifactRestoreEpoch={2} />);
  await waitFor(() => expect(screen.getByLabelText("First frame asset")).toHaveValue("ast_source"));
});

it("denoise未指定のH3保存データは危険な汎用.35を補わず固定1を継承する", async () => {
  const api = client();
  const { rerender } = render(<VideoWorkspace apiClient={api} creationArtifactId="pdr_null" creationArtifactSettings={{ workflow_version_id: "wfv_h3", render_profile_id: "rpf_h3", denoise: null, seed: null }} />);
  await waitFor(() => expect(screen.getByLabelText("Video denoise")).toHaveValue(1));
  const loaded = await api.getPlan("vpl_saved");
  api.getPlan = vi.fn(async () => ({ ...loaded, inheritsDenoise: true, settings: { ...loaded.settings, denoise: 0.35 } }));
  rerender(<VideoWorkspace apiClient={api} creationArtifactId="vpl_missing_denoise" />);
  await waitFor(() => expect(screen.getByLabelText("Video seed")).toHaveValue(7301013));
  expect(screen.getByLabelText("Video denoise")).toHaveValue(1);
  expect(screen.queryByRole("button", { name: "新規生成をDenoise 1.0にする" })).not.toBeInTheDocument();
});

it("保存した入力を外すとcurrent draftの参照からも削除し、次の保存で復活させない", async () => {
  const onState = vi.fn();
  render(<VideoWorkspace apiClient={client()} assets={assets} creationArtifactId="pdr_remove_reference" creationArtifactSettings={{ workflow_version_id: "wfv_h3", render_profile_id: "rpf_h3", seed: 456, denoise: 1 }} creationArtifactReferences={[...saved.references, { reference_id: "ast_provenance", checksum: "b".repeat(64), source_type: "asset", role: "source_asset" }]} onCurrentCreationStateChange={onState} />);
  await waitFor(() => expect(screen.getByLabelText("First frame asset")).toHaveValue("ast_source"));
  fireEvent.change(screen.getByLabelText("First frame asset"), { target: { value: "" } });
  await waitFor(() => expect(onState).toHaveBeenLastCalledWith(expect.objectContaining({ references: [{ reference_id: "ast_provenance", checksum: "b".repeat(64), source_type: "asset", role: "source_asset" }] })));
});

it("保存中はHistory Assets経由の参照変更も止め、保存完了後に再び受け付ける", async () => {
  const picker: { current?: (assetId?: string) => void } = {};
  const api = client();
  const props = { apiClient: api, assets: [...assets, { ...assets[0], assetId: "ast_other", label: "Other frame" }], creationArtifactId: "pdr_busy_reference", creationArtifactSettings: { workflow_version_id: "wfv_h3", render_profile_id: "rpf_h3", seed: 456, denoise: 1 }, creationArtifactReferences: saved.references, referencePickerRef: picker };
  const { rerender } = render(<VideoWorkspace {...props} creationArtifactSaving />);
  await waitFor(() => expect(screen.getByLabelText("First frame asset")).toHaveValue("ast_source"));
  act(() => picker.current?.("ast_other"));
  expect(screen.getByLabelText("First frame asset")).toHaveValue("ast_source");
  rerender(<VideoWorkspace {...props} creationArtifactSaving={false} />);
  act(() => picker.current?.("ast_other"));
  expect(screen.getByLabelText("First frame asset")).toHaveValue("ast_other");
});
