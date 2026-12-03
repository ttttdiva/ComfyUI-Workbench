import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { VideoWorkspace } from "./VideoWorkspace";
import { createFakeVideoApiClient, createHttpVideoApiClient } from "./api/videoClient";
import type { VideoApiClient, VideoProfile } from "./api/videoTypes";
import type { GenerationReferencePin } from "./api/assistantEditingTypes";

const frame = { assetId: "ast_first_frame", label: "Project frame", mediaType: "picture" as const, mimeType: "image/png", state: "ready" as const, checksum: "a".repeat(64), contentUrl: "/api/v1/assets/ast_first_frame/content" };
const lastFrame = { assetId: "ast_last_frame", label: "Project end frame", mediaType: "picture" as const, mimeType: "image/png", state: "ready" as const, checksum: "b".repeat(64), contentUrl: "/api/v1/assets/ast_last_frame/content" };
const motionVideo = { assetId: "ast_motion_reference", label: "Accepted previz", mediaType: "video" as const, mimeType: "video/mp4", state: "ready" as const, checksum: "c".repeat(64), durationMs: 7500, contentUrl: "/api/v1/assets/ast_motion_reference/content" };
const candidate: VideoProfile = {
  value: "vpf_i2va",
  label: "Verified I2VA",
  verification: "verified",
  enabled: true,
  nativeH3: true,
  mode: "I2VA",
  workflowSelectorId: "wsl_i2va",
  workflowVersionId: "wfv_i2va",
  renderProfileId: "rpf_i2va",
  modelId: "gmd_i2va",
  generationModelIds: ["gmd_i2va"],
  generationModelOptions: [{ id: "gmd_i2va", label: "I2VA model" }],
  adapterId: "wad_i2va",
  h3LoraOptions: [],
  supportedBindingRoles: ["first_frame"],
  stages: [],
};
const fl2vaCandidate: VideoProfile = {
  ...candidate,
  value: "vpf_h3_fl2va",
  label: "Verified FL2VA",
  mode: "FL2VA",
  workflowSelectorId: "wsl_fl2va",
  workflowVersionId: "wfv_fl2va",
  renderProfileId: "rpf_fl2va",
  modelId: "gmd_fl2va",
  generationModelIds: ["gmd_fl2va"],
  generationModelOptions: [{ id: "gmd_fl2va", label: "FL2VA model" }],
  supportedBindingRoles: ["first_frame", "last_frame"],
  inputRoles: [
    { role: "first_frame", label: "First frame", media: "picture", required: true, enabled: true, verification: "verified" },
    { role: "last_frame", label: "Last frame", media: "picture", required: true, enabled: true, verification: "verified" },
  ],
  requiredBindingRoles: ["first_frame", "last_frame"],
};
const t2vCandidate: VideoProfile = { ...candidate, value: "vpf_t2v", label: "Verified T2V", mode: "T2VA", workflowSelectorId: "wsl_t2v", workflowVersionId: "wfv_t2v", renderProfileId: "rpf_t2v", modelId: "gmd_t2v", generationModelIds: ["gmd_t2v"], generationModelOptions: [{ id: "gmd_t2v", label: "T2V model" }], supportedBindingRoles: [], inputRoles: [], requiredBindingRoles: [] };

function fixture(profiles: VideoProfile[]): VideoApiClient {
  const api = createFakeVideoApiClient();
  const originalCapabilities = api.getCapabilities;
  api.listProfiles = vi.fn(async () => profiles);
  api.getCapabilities = vi.fn(async () => {
    const caps = await originalCapabilities();
    return { ...caps, workflows: [], stages: [], capabilities: caps.capabilities.map((item) => ({ ...item, verification: "verified" as const })) };
  });
  return api;
}

describe("FeiHou cinematic controls", () => {
  const roles = [
    { role: "first_frame", label: "First frame", media: "picture" as const },
    { role: "last_frame", label: "Last frame", media: "picture" as const },
    { role: "reference_picture_1", label: "Picture 1", media: "picture" as const },
    { role: "reference_picture_2", label: "Picture 2", media: "picture" as const },
    { role: "reference_video_1", label: "Video 1", media: "video" as const },
    { role: "reference_audio_1", label: "Audio 1", media: "audio" as const },
  ].map(role => ({ ...role, enabled: true, verification: "verified" as const }));
  const profile: VideoProfile = { ...candidate, value: "vpf_feihou", label: "FeiHou INT8", nativeH3: false, feihou: true, feihouInlineRefmodAvailable: true, feihouSamplerOptions: ["euler", "res_multistep"], feihouSchedulerOptions: ["beta", "simple"], mode: "REF2VA", workflowSelectorId: "wsl_feihou", workflowVersionId: "wfv_feihou", renderProfileId: "rpf_feihou", modelId: "gmd_feihou", generationModelIds: ["gmd_feihou"], inputRoles: roles, supportedBindingRoles: roles.map(role => role.role), defaults: { width: 512, height: 512, duration_ms: 12000, fps: 24 } };
  const audio = { assetId: "ast_audio", label: "Audio reference", mediaType: "audio" as const, mimeType: "audio/wav", state: "ready" as const, checksum: "d".repeat(64), contentUrl: "/api/v1/assets/ast_audio/content" };
  const assets = [frame, lastFrame, motionVideo, audio];
  it("prefers the first ready existing profile over earlier FeiHou entries", async () => {
    const bf16 = { ...profile, value: "vpf_feihou_bf16", label: "FeiHou BF16", feihouModel: "v0.6-bf16" as const };
    const int8 = { ...profile, feihouModel: "v0.6-int8-convrot-v2" as const };
    const existing = { ...candidate, value: "vpf_existing", label: "Existing H3" };
    const other = { ...candidate, value: "vpf_other", label: "Other existing" };
    render(<VideoWorkspace apiClient={fixture([bf16, int8, existing, other])} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(existing.value));
  });
  it("keeps the existing first-frame default ahead of FeiHou", async () => {
    const int8 = { ...profile, feihouModel: "v0.6-int8-convrot-v2" as const };
    render(<VideoWorkspace apiClient={fixture([int8, candidate])} assets={[frame]} creationArtifactId="pdr_default_frame" creationArtifactSettings={{}} creationArtifactReferences={[{ reference_id: frame.assetId, checksum: frame.checksum, role: "first_frame", source_type: "asset" }]} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(candidate.value));
  });
  it("prefers ready INT8 only when no existing profile is ready", async () => {
    const bf16 = { ...profile, value: "vpf_feihou_bf16", label: "FeiHou BF16", feihouModel: "v0.6-bf16" as const };
    const int8 = { ...profile, feihouModel: "v0.6-int8-convrot-v2" as const };
    render(<VideoWorkspace apiClient={fixture([{ ...candidate, enabled: false }, bf16, int8])} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(int8.value));
  });
  it("keeps an explicitly saved FeiHou choice when an older profile is ready", async () => {
    const int8 = { ...profile, feihouModel: "v0.6-int8-convrot-v2" as const };
    render(<VideoWorkspace apiClient={fixture([candidate, int8])} creationArtifactId="pdr_saved_feihou" creationArtifactSettings={{ workflow: "wsl_feihou", workflow_version: "wfv_feihou", render_profile: "rpf_feihou", generation_model: "gmd_feihou" }} creationArtifactReferences={[]} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(int8.value));
    fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: candidate.value } });
    expect(screen.getByLabelText("Video profile")).toHaveValue(candidate.value);
    fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: int8.value } });
    expect(screen.getByLabelText("Video profile")).toHaveValue(int8.value);
  });
  it("restores cinematic settings and numbered references from a saved draft", async () => {
    const state = vi.fn();
    const api = fixture([profile]);
    const initial = { workflow: "wsl_feihou", workflow_version: "wfv_feihou", render_profile: "rpf_feihou", generation_model: "gmd_feihou" };
    const view = render(<VideoWorkspace apiClient={api} assets={assets} creationArtifactId="pdr_feihou" creationArtifactSettings={initial} creationArtifactReferences={[]} onCurrentCreationStateChange={state} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(profile.value));
    fireEvent.click(screen.getByRole("button", { name: "Cinematic 2-Passを適用" }));
    fireEvent.change(screen.getByLabelText("FeiHou Steps"), { target: { value: "12" } });
    fireEvent.change(screen.getByLabelText("FeiHou Split step"), { target: { value: "5" } });
    fireEvent.change(screen.getByLabelText("Picture 1 asset"), { target: { value: frame.assetId } });
    fireEvent.change(screen.getByLabelText("Picture 2 asset"), { target: { value: lastFrame.assetId } });
    fireEvent.change(screen.getByLabelText("Video 1 asset"), { target: { value: motionVideo.assetId } });
    fireEvent.change(screen.getByLabelText("Audio 1 asset"), { target: { value: audio.assetId } });
    await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ settings: expect.objectContaining({ durationMs: 12000, stageValues: expect.objectContaining({ "feihou.steps": 12, "feihou.split_step": 5 }) }), references: expect.arrayContaining([expect.objectContaining({ role: "reference_picture_1" }), expect.objectContaining({ role: "reference_picture_2" }), expect.objectContaining({ role: "reference_video_1" }), expect.objectContaining({ role: "reference_audio_1" })]) })));
    const saved = state.mock.calls.at(-1)![0];
    view.unmount();
    render(<VideoWorkspace apiClient={api} assets={assets} creationArtifactId="pdr_feihou_saved" creationArtifactSettings={saved.settings} creationArtifactReferences={saved.references} />);
    await waitFor(() => expect(screen.getByLabelText("FeiHou Steps")).toHaveValue(12));
    expect(screen.getByLabelText("FeiHou Split step")).toHaveValue(5);
    expect(screen.getByLabelText("Video duration")).toHaveValue(12000);
    await waitFor(() => expect(screen.getByLabelText("Picture 2 asset")).toHaveValue(lastFrame.assetId));
    expect(screen.getByLabelText("Video 1 asset")).toHaveValue(motionVideo.assetId);
    expect(screen.getByLabelText("Audio 1 asset")).toHaveValue(audio.assetId);
  });
  it("requires exactly Picture 1 for inline Full RefMod and retains its selection", async () => {
    const primary = vi.fn(); const state = vi.fn(); const api = fixture([profile]);
    const view = render(<VideoWorkspace apiClient={api} assets={assets} creationArtifactId="pdr_refmod" creationArtifactSettings={{ workflow: "wsl_feihou", workflow_version: "wfv_feihou", render_profile: "rpf_feihou", generation_model: "gmd_feihou" }} creationArtifactReferences={[]} onCurrentCreationStateChange={state} onPrimaryGenerateStateChange={primary} />);
    await waitFor(() => expect(screen.getByLabelText("画像をFull RefModとして使用")).toBeEnabled());
    fireEvent.click(screen.getByLabelText("画像をFull RefModとして使用"));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/requires exactly one Picture 1/));
    fireEvent.change(screen.getByLabelText("Picture 1 asset"), { target: { value: frame.assetId } });
    await waitFor(() => expect(screen.queryByText(/requires exactly one Picture 1/)).not.toBeInTheDocument());
    for (const [role, asset] of [["Picture 2", lastFrame.assetId], ["Video 1", motionVideo.assetId], ["Audio 1", audio.assetId], ["First frame", lastFrame.assetId], ["Last frame", lastFrame.assetId]]) {
      fireEvent.change(screen.getByLabelText(`${role} asset`), { target: { value: asset } });
      await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/requires exactly one Picture 1/));
      expect(primary.mock.calls.at(-1)?.[0].ready).toBe(false);
      fireEvent.change(screen.getByLabelText(`${role} asset`), { target: { value: "" } });
    }
    await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ settings: expect.objectContaining({ stageValues: expect.objectContaining({ "feihou.inline_refmod": true }) }) })));
    const saved = state.mock.calls.at(-1)![0]; view.unmount();
    render(<VideoWorkspace apiClient={api} assets={assets} creationArtifactId="pdr_refmod_saved" creationArtifactSettings={saved.settings} creationArtifactReferences={saved.references} />);
    await waitFor(() => expect(screen.getByLabelText("画像をFull RefModとして使用")).toBeChecked());
  });
  it("pins a saved RefMod through draft reload and blocks reference media", async () => {
    const api = fixture([{ ...profile, feihouSavedRefmodAvailable: true }]);
    api.listSavedRefmods = vi.fn(async () => [{ refmodId: "h3refmod_saved", revision: 2, sha256: "e".repeat(64), sourceChecksum: frame.checksum, sourceAssetId: frame.assetId, label: "Character", variant: "compressed" }]);
    const state = vi.fn(); const primary = vi.fn();
    const view = render(<VideoWorkspace apiClient={api} assets={assets} creationArtifactId="pdr_saved_refmod" creationArtifactSettings={{ workflow: "wsl_feihou", workflow_version: "wfv_feihou", render_profile: "rpf_feihou", generation_model: "gmd_feihou" }} creationArtifactReferences={[]} onCurrentCreationStateChange={state} onPrimaryGenerateStateChange={primary} />);
    await screen.findByRole("option", { name: `${frame.label} · Compressed` });
    fireEvent.change(screen.getByLabelText("保存済み RefMod"), { target: { value: "h3refmod_saved" } });
    expect(screen.queryByText(/cannot be combined with reference media/)).not.toBeInTheDocument();
    await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ settings: expect.objectContaining({ stageValues: expect.objectContaining({ "feihou.saved_refmod_id": "h3refmod_saved", "feihou.saved_refmod_revision": 2, "feihou.saved_refmod_sha256": "e".repeat(64), "feihou.saved_refmod_source_checksum": frame.checksum }) }) })));
    const saved = state.mock.calls.at(-1)![0]; view.unmount();
    render(<VideoWorkspace apiClient={api} assets={assets} creationArtifactId="pdr_saved_refmod_reload" creationArtifactSettings={saved.settings} creationArtifactReferences={saved.references} onPrimaryGenerateStateChange={primary} />);
    await waitFor(() => expect(screen.getByLabelText("保存済み RefMod")).toHaveValue("h3refmod_saved"));
    fireEvent.change(screen.getByLabelText("Picture 1 asset"), { target: { value: lastFrame.assetId } });
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/cannot be combined with reference media/));
    expect(primary.mock.calls.at(-1)?.[0].ready).toBe(false);
    fireEvent.click(screen.getByLabelText("画像をFull RefModとして使用"));
    expect(screen.getByLabelText("保存済み RefMod")).toHaveValue("h3refmod_saved");
  });
  it("identifies a saved RefMod by its source image and lets the user replace a stale revision of the same ID", async () => {
    const api = fixture([{ ...profile, feihouSavedRefmodAvailable: true }]);
    const item = { refmodId: "h3refmod_same", revision: 2, sha256: "e".repeat(64), sourceChecksum: frame.checksum, sourceAssetId: frame.assetId, label: "Full RefMod · same", variant: "full" };
    api.listSavedRefmods = vi.fn(async () => [item]);
    const state = vi.fn();
    const savedValues = { "feihou.saved_refmod_id": item.refmodId, "feihou.saved_refmod_revision": 1, "feihou.saved_refmod_sha256": "f".repeat(64), "feihou.saved_refmod_source_checksum": frame.checksum };
    render(<VideoWorkspace apiClient={api} assets={assets} creationArtifactId="pdr_stale_refmod" creationArtifactSettings={{ workflow: "wsl_feihou", workflow_version: "wfv_feihou", render_profile: "rpf_feihou", generation_model: "gmd_feihou", stageValues: savedValues }} creationArtifactReferences={[]} onCurrentCreationStateChange={state} />);
    const unavailable = await screen.findByRole("option", { name: "利用不可の保存済みRefMod" });
    const choice = await screen.findByRole("option", { name: `${frame.label} · Full` });
    expect(unavailable).toBeDisabled();
    expect((unavailable as HTMLOptionElement).value).not.toBe((choice as HTMLOptionElement).value);
    expect(screen.getByRole("alert")).toHaveTextContent(/saved RefMod revision is unavailable/i);
    expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ settings: expect.objectContaining({ stageValues: expect.objectContaining(savedValues) }) }));

    fireEvent.change(screen.getByLabelText("保存済み RefMod"), { target: { value: item.refmodId } });
    expect(screen.queryByText(/saved RefMod revision is unavailable/i)).not.toBeInTheDocument();
    expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ settings: expect.objectContaining({ stageValues: expect.objectContaining({ ...savedValues, "feihou.saved_refmod_revision": item.revision, "feihou.saved_refmod_sha256": item.sha256 }) }) }));
  });
  it("reloads the saved RefMod catalog without dropping the draft pin", async () => {
    const api = fixture([{ ...profile, feihouSavedRefmodAvailable: true }]);
    const item = { refmodId: "h3refmod_retry", revision: 3, sha256: "e".repeat(64), sourceChecksum: frame.checksum, sourceAssetId: frame.assetId, label: "Full RefMod · retry", variant: "full" };
    api.listSavedRefmods = vi.fn().mockRejectedValueOnce(new Error("temporary")).mockResolvedValueOnce([item]);
    const savedValues = { "feihou.saved_refmod_id": item.refmodId, "feihou.saved_refmod_revision": item.revision, "feihou.saved_refmod_sha256": item.sha256, "feihou.saved_refmod_source_checksum": item.sourceChecksum };
    render(<VideoWorkspace apiClient={api} assets={assets} creationArtifactId="pdr_retry_refmod" creationArtifactSettings={{ workflow: "wsl_feihou", workflow_version: "wfv_feihou", render_profile: "rpf_feihou", generation_model: "gmd_feihou", stageValues: savedValues }} creationArtifactReferences={[]} />);
    await screen.findByText("保存済みRefModの一覧を取得できません。");
    fireEvent.click(screen.getByRole("button", { name: "RefMod一覧を再読込" }));
    await waitFor(() => expect(screen.getByLabelText("保存済み RefMod")).toHaveValue(item.refmodId));
    expect(api.listSavedRefmods).toHaveBeenCalledTimes(2);
  });
  it("creates and copies a scoped CineGraph handoff and reports failure", async () => {
    const api = fixture([{ ...profile, feihouSavedRefmodAvailable: true }]);
    const item = { refmodId: "h3refmod_saved", revision: 2, sha256: "e".repeat(64), sourceChecksum: frame.checksum, sourceAssetId: frame.assetId, label: "Character", variant: "full" };
    api.listSavedRefmods = vi.fn(async () => [item]);
    const connection = "cnx_connection_123";
    const handoff = { connection_id: connection, refmod_id: item.refmodId, revision: item.revision, sha256: item.sha256, source_checksum: item.sourceChecksum, variant: item.variant, label: item.label };
    api.listRefmodShareConnections = vi.fn(async () => [{ connectionId: connection, label: "CineGraph" }]);
    api.shareSavedRefmod = vi.fn().mockResolvedValueOnce(handoff).mockRejectedValueOnce(new Error("unavailable"));
    const copy = vi.fn().mockResolvedValue(undefined); Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText: copy } });
    render(<VideoWorkspace apiClient={api} creationArtifactId="pdr_share" creationArtifactSettings={{ workflow: "wsl_feihou", workflow_version: "wfv_feihou", render_profile: "rpf_feihou", generation_model: "gmd_feihou" }} creationArtifactReferences={[]} />);
    await screen.findByRole("option", { name: "Character · Full" });
    fireEvent.change(screen.getByLabelText("保存済み RefMod"), { target: { value: item.refmodId } });
    await screen.findByText("共有先: CineGraph");
    fireEvent.click(screen.getByRole("button", { name: "CineGraph共有JSONをコピー" }));
    await waitFor(() => expect(copy).toHaveBeenCalledWith(JSON.stringify(handoff, null, 2)));
    expect(api.shareSavedRefmod).toHaveBeenCalledWith(undefined, expect.objectContaining({ refmodId: item.refmodId, revision: 2, sha256: item.sha256, sourceChecksum: item.sourceChecksum }));
    fireEvent.click(screen.getByRole("button", { name: "CineGraph共有JSONをコピー" }));
    await screen.findByText(/共有JSONを作成できません/);
  });
  it("requires an explicit CineGraph destination when several connections exist", async () => {
    const api = fixture([{ ...profile, feihouSavedRefmodAvailable: true }]);
    const item = { refmodId: "h3refmod_saved", revision: 1, sha256: "e".repeat(64), sourceChecksum: frame.checksum, sourceAssetId: frame.assetId, label: "Character", variant: "full" };
    const first = "cnx_connection_a", second = "cnx_connection_b";
    api.listSavedRefmods = vi.fn(async () => [item]);
    api.listRefmodShareConnections = vi.fn(async () => [{ connectionId: first, label: "Studio A" }, { connectionId: second, label: "Studio B" }]);
    api.shareSavedRefmod = vi.fn(async id => ({ connection_id: id!, refmod_id: item.refmodId, revision: item.revision, sha256: item.sha256, source_checksum: item.sourceChecksum, variant: item.variant, label: item.label }));
    render(<VideoWorkspace apiClient={api} creationArtifactId="pdr_share_many" creationArtifactSettings={{ workflow: "wsl_feihou", workflow_version: "wfv_feihou", render_profile: "rpf_feihou", generation_model: "gmd_feihou" }} creationArtifactReferences={[]} />);
    await screen.findByRole("option", { name: "Character · Full" });
    fireEvent.change(screen.getByLabelText("保存済み RefMod"), { target: { value: item.refmodId } });
    const destination = await screen.findByLabelText("CineGraph共有先");
    expect(screen.getByRole("button", { name: "CineGraph共有JSONをコピー" })).toBeDisabled();
    fireEvent.change(destination, { target: { value: second } });
    fireEvent.click(screen.getByRole("button", { name: "CineGraph共有JSONをコピー" }));
    await waitFor(() => expect(api.shareSavedRefmod).toHaveBeenCalledWith(second, expect.objectContaining({ refmodId: item.refmodId })));
  });
  it("does not offer inline Full RefMod on an unavailable profile", async () => {
    render(<VideoWorkspace apiClient={fixture([{ ...profile, feihouInlineRefmodAvailable: false }])} assets={assets} creationArtifactId="pdr_no_refmod" creationArtifactSettings={{ workflow: "wsl_feihou", workflow_version: "wfv_feihou", render_profile: "rpf_feihou", generation_model: "gmd_feihou" }} creationArtifactReferences={[]} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(profile.value));
    expect(screen.queryByLabelText("画像をFull RefModとして使用")).not.toBeInTheDocument();
  });
  it("blocks mixed first or last frames and numbered reference media", async () => {
    const primary = vi.fn();
    render(<VideoWorkspace apiClient={fixture([profile])} assets={assets} creationArtifactId="pdr_feihou_mix" creationArtifactSettings={{ workflow: "wsl_feihou", workflow_version: "wfv_feihou", render_profile: "rpf_feihou", generation_model: "gmd_feihou" }} creationArtifactReferences={[]} onPrimaryGenerateStateChange={primary} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(profile.value));
    fireEvent.change(screen.getByLabelText("Picture 1 asset"), { target: { value: frame.assetId } });
    fireEvent.change(screen.getByLabelText("Last frame asset"), { target: { value: lastFrame.assetId } });
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/cannot be combined/));
    expect(primary.mock.calls.at(-1)?.[0].ready).toBe(false);
    fireEvent.change(screen.getByLabelText("Last frame asset"), { target: { value: "" } });
    fireEvent.change(screen.getByLabelText("First frame asset"), { target: { value: lastFrame.assetId } });
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/cannot be combined/));
  });
});

describe("Video draft first-frame reference receiver", () => {
  it("keeps an explicit empty capability input_roles declaration instead of legacy supported-role fallback", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({
      input_roles: [],
      capabilities: [{ video_capability_id: "vcap_empty_roles", supported_binding_roles: ["first_frame"], verification: "verified", enabled: true }],
    }), { status: 200 }));
    const capabilities = await createHttpVideoApiClient({ fetchImpl: fetchImpl as unknown as typeof fetch }).getCapabilities();
    expect(capabilities.inputRoles).toEqual([]);
    expect(capabilities.inputRolesDeclared).toBe(true);
  });

  it("does not publish unknown dynamic roles without explicit media", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({ input_roles: [
      { role: "depth_map", label: "Depth map", required: true, enabled: true, verification: "verified" },
      { role: "motion_mask", label: "Motion mask", media: "picture", required: false, enabled: true, verification: "verified" },
      { role: "motion_video", label: "Motion video", media: "video", required: false, enabled: true, verification: "verified" },
    ] }), { status: 200 }));
    const capabilities = await createHttpVideoApiClient({ fetchImpl: fetchImpl as unknown as typeof fetch }).getCapabilities();
    expect(capabilities.inputRoles).toEqual(expect.arrayContaining([
      expect.objectContaining({ role: "motion_mask", media: "picture" }),
      expect.objectContaining({ role: "motion_video", media: "video" }),
    ]));
    expect(capabilities.inputRoles?.some((role) => role.role === "depth_map")).toBe(false);
  });

  it("maps the normal native H3 supported-role DTO into typed media slots", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({ items: [{
      video_profile_id: "vpf_h3_fl2va_mapped",
      label: "MiniMax H3 FL2VA",
      mode: "FL2VA",
      native_h3: true,
      workflow_selector_id: "wsl_h3_fl2va_mapped",
      workflow_version_id: "wfv_h3_fl2va_mapped",
      render_profile_id: "rpf_h3_fl2va_mapped",
      generation_model_ids: ["gmd_h3_fl2va_mapped"],
      supported_binding_roles: ["first_frame", "last_frame"],
      verification: "verified",
      enabled: true,
    }] }), { status: 200 }));
    const profiles = await createHttpVideoApiClient({ fetchImpl: fetchImpl as unknown as typeof fetch }).listProfiles();
    expect(profiles[0]).toMatchObject({
      mode: "FL2VA",
      inputRoles: [
        { role: "first_frame", media: "picture", required: true },
        { role: "last_frame", media: "picture", required: true },
      ],
      requiredBindingRoles: ["first_frame", "last_frame"],
    });
  });

  it("auto-selects a verified first-frame profile without rewriting the pinned reference", async () => {
    const state = vi.fn();
    render(<VideoWorkspace apiClient={fixture([candidate])} assets={[frame]} creationArtifactId="pdr_new_video" creationArtifactSettings={{}} creationArtifactReferences={[{ reference_id: frame.assetId, checksum: frame.checksum, role: "first_frame", source_type: "asset" }]} onCurrentCreationStateChange={state} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(candidate.value));
    await waitFor(() => expect(screen.getByLabelText("First frame asset")).toHaveValue(frame.assetId));
    expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ references: [expect.objectContaining({ reference_id: frame.assetId, role: "first_frame" })] }));
  });

  it("retains an accepted motion handoff pin and blocks an image-only H3 profile", async () => {
    const state = vi.fn();
    const primaryState = vi.fn();
    const ref: GenerationReferencePin = { reference_id: motionVideo.assetId, checksum: motionVideo.checksum, role: "reference_video", source_type: "asset" };
    const handoff = { version: 1, source_session_id: "pvs_motion", source_stage_id: "pvs_stage_motion", source_video_asset_id: motionVideo.assetId, source_video_checksum: motionVideo.checksum, source_revision: 4, candidate_revision: 2, duration_ms: 7500, duration_basis: "browser_media_metadata", fps: 24, fps_basis: "agent_declared", camera_timing: [{ start_ms: 0, end_ms: 2500, description: "pan" }], action_timing: [{ start_ms: 500, end_ms: 7000, description: "walk" }], timing_consumption: "informational_until_profile_contract" };
    const imageOnlyH3: VideoProfile = { ...candidate, inputRoles: [{ role: "first_frame", label: "First frame", media: "picture", required: true, enabled: true, verification: "verified" }], requiredBindingRoles: ["first_frame"] };
    render(<VideoWorkspace apiClient={fixture([imageOnlyH3])} assets={[motionVideo]} creationArtifactId="pdr_motion_handoff" creationArtifactSettings={{ previs_motion_handoff: handoff }} creationArtifactReferences={[ref]} onCurrentCreationStateChange={state} onPrimaryGenerateStateChange={primaryState} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(""));
    expect(screen.getByLabelText("Previsualization motion handoff")).toHaveTextContent(/No video profile is selected/);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toBeEnabled());
    fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: imageOnlyH3.value } });
    await waitFor(() => expect(screen.getByLabelText("Previsualization motion handoff")).toHaveTextContent(/does not declare a verified, ready reference_video role/));
    expect(screen.getByLabelText("Video input mode")).toHaveTextContent(/V2V \(blocked\)/);
    await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({
      references: [ref],
      settings: expect.objectContaining({ previs_motion_handoff: handoff }),
    })));
    expect(primaryState.mock.calls.every(([value]) => value.ready === false)).toBe(true);
  });

  it("blocks a declared reference_video profile when a required companion role is missing", async () => {
    const ref: GenerationReferencePin = { reference_id: motionVideo.assetId, checksum: motionVideo.checksum, role: "reference_video", source_type: "asset" };
    const handoff = { version: 1, source_session_id: "pvs_motion", source_stage_id: "pvs_stage_motion", source_video_asset_id: motionVideo.assetId, source_video_checksum: motionVideo.checksum, source_revision: 4, candidate_revision: 2, duration_ms: 7500, duration_basis: "browser_media_metadata", fps: 24, fps_basis: "agent_declared", camera_timing: [{ start_ms: 0, end_ms: 2500, description: "pan" }], action_timing: [{ start_ms: 500, end_ms: 7000, description: "walk" }], timing_consumption: "informational_until_profile_contract" };
    const videoWithRequiredAudio: VideoProfile = {
      ...t2vCandidate,
      value: "vpf_reference_video_audio",
      label: "R2V with required audio",
      inputRoles: [
        { role: "reference_video", label: "Reference video", media: "video", required: true, enabled: true, verification: "verified" },
        { role: "reference_audio", label: "Reference audio", media: "audio", required: true, enabled: true, verification: "verified" },
      ],
      supportedBindingRoles: ["reference_video", "reference_audio"],
      requiredBindingRoles: ["reference_video", "reference_audio"],
    };
    render(<VideoWorkspace apiClient={fixture([videoWithRequiredAudio])} assets={[motionVideo]} creationArtifactId="pdr_motion_handoff_required_audio" creationArtifactSettings={{ previs_motion_handoff: handoff }} creationArtifactReferences={[ref]} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toBeEnabled());
    fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: videoWithRequiredAudio.value } });
    await waitFor(() => expect(screen.getByLabelText("Previsualization motion handoff")).toHaveTextContent(/missing required input role\(s\): reference_audio/));
    expect(screen.getByLabelText("Video input mode")).toHaveTextContent(/V2V \(blocked\)/);
  });

  it("does not treat a reference_video role alone as proof of an accepted R2V motion contract", async () => {
    const ref: GenerationReferencePin = { reference_id: motionVideo.assetId, checksum: motionVideo.checksum, role: "reference_video", source_type: "asset" };
    const handoff = { version: 1, source_session_id: "pvs_motion", source_stage_id: "pvs_stage_motion", source_video_asset_id: motionVideo.assetId, source_video_checksum: motionVideo.checksum, source_revision: 4, candidate_revision: 2, duration_ms: 7500, duration_basis: "browser_media_metadata", fps: 24, fps_basis: "agent_declared", camera_timing: [{ start_ms: 0, end_ms: 2500, description: "pan" }], action_timing: [{ start_ms: 500, end_ms: 7000, description: "walk" }], timing_consumption: "informational_until_profile_contract" };
    const roleOnlyProfile: VideoProfile = {
      ...t2vCandidate,
      value: "vpf_role_only_r2v",
      inputRoles: [{ role: "reference_video", label: "Reference video", media: "video", required: true, enabled: true, verification: "verified" }],
      supportedBindingRoles: ["reference_video"],
      requiredBindingRoles: ["reference_video"],
    };
    render(<VideoWorkspace apiClient={fixture([roleOnlyProfile])} assets={[motionVideo]} creationArtifactId="pdr_motion_contract_pending" creationArtifactSettings={{ previs_motion_handoff: handoff }} creationArtifactReferences={[ref]} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toBeEnabled());
    fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: roleOnlyProfile.value } });
    await waitFor(() => expect(screen.getByLabelText("Previsualization motion handoff")).toHaveTextContent(/no confirmed R2V motion-input\/length contract is available yet/));
    expect(screen.getByLabelText("Video input mode")).toHaveTextContent(/V2V \(blocked\)/);
  });

  it("skips an earlier FL2VA profile whose required last frame is not present", async () => {
    render(<VideoWorkspace apiClient={fixture([fl2vaCandidate, t2vCandidate, candidate])} assets={[frame]} creationArtifactId="pdr_ordered_video" creationArtifactSettings={{}} creationArtifactReferences={[{ reference_id: frame.assetId, checksum: frame.checksum, role: "first_frame", source_type: "asset" }]} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(candidate.value));
    expect(screen.getByLabelText("Video profile")).toHaveValue(candidate.value);
  });

  it("re-evaluates an untouched default profile when the first-frame reference arrives later", async () => {
    const api = fixture([fl2vaCandidate, t2vCandidate, candidate]);
    const props = { apiClient: api, assets: [frame], creationArtifactId: "pdr_late_reference", creationArtifactSettings: {}, creationArtifactReferences: [] as GenerationReferencePin[] };
    const { rerender } = render(<VideoWorkspace {...props} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(fl2vaCandidate.value));
    rerender(<VideoWorkspace {...props} creationArtifactReferences={[{ reference_id: frame.assetId, checksum: frame.checksum, role: "first_frame", source_type: "asset" as const }]} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(candidate.value));
  });

  it("does not replace a manually selected profile when the first-frame reference arrives later", async () => {
    const api = fixture([fl2vaCandidate, t2vCandidate, candidate]);
    const props = { apiClient: api, assets: [frame], creationArtifactId: "pdr_manual_late_reference", creationArtifactSettings: {}, creationArtifactReferences: [] as GenerationReferencePin[] };
    const { rerender } = render(<VideoWorkspace {...props} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(fl2vaCandidate.value));
    fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: t2vCandidate.value } });
    rerender(<VideoWorkspace {...props} creationArtifactReferences={[{ reference_id: frame.assetId, checksum: frame.checksum, role: "first_frame", source_type: "asset" as const }]} />);
    expect(screen.getByLabelText("Video profile")).toHaveValue(t2vCandidate.value);
  });

  it("keeps an explicitly saved FL2VA identity even when its last frame is not currently bound", async () => {
    render(<VideoWorkspace apiClient={fixture([fl2vaCandidate, t2vCandidate, candidate])} assets={[frame]} creationArtifactId="pdr_saved_fl2va" creationArtifactSettings={{ workflow: fl2vaCandidate.workflowSelectorId, workflow_version: fl2vaCandidate.workflowVersionId, render_profile: fl2vaCandidate.renderProfileId, generation_model: fl2vaCandidate.modelId }} creationArtifactReferences={[{ reference_id: frame.assetId, checksum: frame.checksum, role: "first_frame", source_type: "asset" }]} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(fl2vaCandidate.value));
    expect(screen.getByLabelText("Video profile")).toHaveValue(fl2vaCandidate.value);
  });

  it("exposes each declared FL2VA media slot without adding undeclared roles", async () => {
    render(<VideoWorkspace apiClient={fixture([fl2vaCandidate])} assets={[frame, lastFrame]} creationArtifactId="pdr_fl2va_slots" creationArtifactSettings={{ workflow: fl2vaCandidate.workflowSelectorId, workflow_version: fl2vaCandidate.workflowVersionId, render_profile: fl2vaCandidate.renderProfileId, generation_model: fl2vaCandidate.modelId }} creationArtifactReferences={[{ reference_id: frame.assetId, checksum: frame.checksum, role: "first_frame", source_type: "asset" }]} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(fl2vaCandidate.value));
    expect(screen.getByLabelText("First frame asset")).toBeInTheDocument();
    expect(screen.getByLabelText("Last frame asset")).toBeInTheDocument();
    expect(screen.queryByLabelText("Reference audio asset")).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Last frame asset"), { target: { value: lastFrame.assetId } });
    expect(screen.getByLabelText("Last frame asset")).toHaveValue(lastFrame.assetId);
  });

  it("sends the immutable OutputVersion from an App pin pair and saves both halves", async () => {
    const api = fixture([candidate]);
    const createManualPlan = vi.spyOn(api, "createManualPlan");
    const state = vi.fn();
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const outputPin = { reference_id: "outv_video_source", checksum: frame.checksum, role: "source", source_type: "output_version" as const };
    const assetPin = { reference_id: frame.assetId, checksum: frame.checksum, role: "first_frame", source_type: "asset" as const };
    render(<VideoWorkspace apiClient={api} assets={[frame]} allowSimulation primaryGenerateRef={primaryGenerateRef} creationArtifactId="pdr_video_pair" creationArtifactSettings={{ workflow: candidate.workflowSelectorId, workflow_version: candidate.workflowVersionId, render_profile: candidate.renderProfileId, generation_model: candidate.modelId }} creationArtifactReferences={[outputPin, assetPin]} onCurrentCreationStateChange={state} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(candidate.value));
    await waitFor(() => expect(primaryGenerateRef.current).toBeTypeOf("function"));
    fireEvent.click(screen.getByRole("tab", { name: "Manual Video" }));
    fireEvent.change(screen.getByLabelText("Manual video prompt"), { target: { value: "A slow camera move" } });
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createManualPlan).toHaveBeenCalled());
    expect(createManualPlan.mock.calls.at(-1)?.[0].bindings).toEqual([expect.objectContaining({ sourceType: "output_version", sourceId: outputPin.reference_id, outputVersionId: outputPin.reference_id, sourceChecksum: frame.checksum, role: "first_frame" })]);
    await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ references: expect.arrayContaining([outputPin, assetPin]) })));
  });

  it("keeps the first-frame pin and blocks generation when no verified profile supports it", async () => {
    const state = vi.fn();
    const unsupported = { ...candidate, value: "vpf_t2v", label: "Verified T2V", supportedBindingRoles: [] };
    const api = fixture([unsupported]); const ready = vi.fn();
    const createManualPlan = vi.spyOn(api, "createManualPlan"); const createNaturalPlan = vi.spyOn(api, "createNaturalPlan");
    render(<VideoWorkspace apiClient={api} assets={[frame]} creationArtifactId="pdr_new_video" creationArtifactSettings={{ previs_i2va_handoff: { capture_method: "browser_decoded_first_frame", motion_constraint: "first_frame_only_no_motion_retention" } }} creationArtifactReferences={[{ reference_id: frame.assetId, checksum: frame.checksum, role: "first_frame", source_type: "asset" }]} onCurrentCreationStateChange={state} onPrimaryGenerateStateChange={ready} />);
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/first-frame image is not supported/i));
    expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ references: [expect.objectContaining({ reference_id: frame.assetId, role: "first_frame" })] }));
    expect(ready).toHaveBeenLastCalledWith(expect.objectContaining({ ready: false, reason: expect.stringMatching(/first-frame image is not supported/i) }));
    expect(createManualPlan).not.toHaveBeenCalled(); expect(createNaturalPlan).not.toHaveBeenCalled();
  });

  it("retains a typed first-frame pin while its scoped asset arrives asynchronously", async () => {
    const state = vi.fn();
    const api = fixture([candidate]);
    const props = { apiClient: api, assets: [], creationArtifactId: "pdr_async_video", creationArtifactSettings: {}, creationArtifactReferences: [{ reference_id: frame.assetId, checksum: frame.checksum, role: "first_frame", source_type: "asset" as const }], onCurrentCreationStateChange: state };
    const { rerender } = render(<VideoWorkspace {...props} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(candidate.value));
    expect(screen.getByRole("alert")).toHaveTextContent(/still loading or unavailable/i);
    rerender(<VideoWorkspace {...props} assets={[frame]} />);
    await waitFor(() => expect(screen.getByLabelText("First frame asset")).toHaveValue(frame.assetId));
    expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ references: [expect.objectContaining({ reference_id: frame.assetId, role: "first_frame" })] }));
  });
});

it("keeps an RF reference pinned while excluding it from a C T2VA request", async () => {
  const rf: VideoProfile = { ...candidate, value: "vpf_rf", label: "RF Seamless", mode: "RF2VA", generationMethod: "pika_h3_flex", videoVaeId: "seamless_anime", variantGroup: "rf_family", supportedBindingRoles: ["reference_picture"], inputRoles: [{ role: "reference_picture", label: "Reference picture", media: "picture", required: false, enabled: true, verification: "verified" }] };
  const c: VideoProfile = { ...t2vCandidate, value: "vpf_pikarelay_937a28586e90f39afca7", label: "C Relay", workflowVersionId: "wfv_6n5fvCXIBqND47d0-0bKphbK", generationMethod: "h3", videoVaeId: "official", relayHires: true, variantGroup: "h3_t2va_960x544_124f", verifiedCanvas: { width: 960, height: 544, frameCount: 124, fps: 24, finalWidth: 1920, finalHeight: 1088 } };
  const api = fixture([rf, c]); const create = vi.spyOn(api, "createManualPlan"); const state = vi.fn();
  const generate: { current?: () => void | Promise<void> } = {};
  const pin: GenerationReferencePin = { reference_id: frame.assetId, checksum: frame.checksum, role: "reference_picture", source_type: "asset" };
  render(<VideoWorkspace apiClient={api} assets={[frame]} consolidatedPrimary currentPrompt="A public robot test" primaryGenerateRef={generate} creationArtifactId="pdr_rf_to_c" creationArtifactSettings={{ workflow: rf.workflowSelectorId, workflow_version: rf.workflowVersionId, render_profile: rf.renderProfileId, generation_model: rf.modelId }} creationArtifactReferences={[pin]} onCurrentCreationStateChange={state} />);
  await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(rf.value));
  await waitFor(() => expect(screen.getByLabelText("Reference picture asset")).toHaveValue(frame.assetId));
  fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: "" } });
  fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: c.value } });
  await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(c.value));
  await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ references: expect.arrayContaining([pin]) })));
  await generate.current?.();
  await waitFor(() => expect(create).toHaveBeenCalled());
  expect(create.mock.calls.at(-1)?.[0]).toMatchObject({ nativeH3: true, bindings: [], stageSettings: [], settings: { width: 960, height: 544, fps: 24, durationMs: 5167, denoise: 1 } });
});

it("未対応profileで保存・再表示しても参照を保持し、対応profileの明示解除だけを保存する", async () => {
  const rf: VideoProfile = { ...candidate, value: "vpf_rf", label: "RF Seamless", mode: "RF2VA", generationMethod: "pika_h3_flex", videoVaeId: "seamless_anime", variantGroup: "rf_family", supportedBindingRoles: ["reference_picture"], inputRoles: [{ role: "reference_picture", label: "Reference picture", media: "picture", required: false, enabled: true, verification: "verified" }] };
  const c: VideoProfile = { ...t2vCandidate, value: "vpf_c", label: "C T2VA", generationMethod: "pika_h3_flex", videoVaeId: "official" };
  const api = fixture([rf, c]);
  const state = vi.fn();
  const pin: GenerationReferencePin = { reference_id: frame.assetId, checksum: frame.checksum, role: "reference_picture", source_type: "asset" };
  const props = { apiClient: api, assets: [frame], creationArtifactId: "pdr_roundtrip", onCurrentCreationStateChange: state };
  const initialSettings = { workflow: rf.workflowSelectorId, workflow_version: rf.workflowVersionId, render_profile: rf.renderProfileId, generation_model: rf.modelId };
  let view = render(<VideoWorkspace {...props} creationArtifactSettings={initialSettings} creationArtifactReferences={[pin]} />);
  await waitFor(() => expect(screen.getByLabelText("Reference picture asset")).toHaveValue(frame.assetId));
  fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: "" } });
  fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: c.value } });
  await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ settings: expect.objectContaining({ workflow: c.workflowSelectorId }) })));
  for (const [snapshot] of state.mock.calls) expect(snapshot.references).toContainEqual(pin);

  // 実親と同様に最新emitを保存snapshotとし、再取得・remount時にpropsへ戻す。
  const savedC = state.mock.calls.at(-1)![0];
  view.unmount(); state.mockClear();
  view = render(<VideoWorkspace {...props} creationArtifactSettings={savedC.settings} creationArtifactReferences={savedC.references} />);
  await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(c.value));
  fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: "" } });
  fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: rf.value } });
  await waitFor(() => expect(screen.getByLabelText("Reference picture asset")).toHaveValue(frame.assetId));
  for (const [snapshot] of state.mock.calls) expect(snapshot.references).toContainEqual(pin);

  fireEvent.change(screen.getByLabelText("Reference picture asset"), { target: { value: "" } });
  await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ references: [] })));
  fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: "" } });
  fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: c.value } });
  await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ references: [], settings: expect.objectContaining({ workflow: c.workflowSelectorId }) })));
  fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: "" } });
  fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: rf.value } });
  await waitFor(() => expect(screen.getByLabelText("Reference picture asset")).toHaveValue(""));
  const savedDetached = state.mock.calls.at(-1)![0];
  view.unmount(); state.mockClear();
  render(<VideoWorkspace {...props} creationArtifactSettings={savedDetached.settings} creationArtifactReferences={savedDetached.references} />);
  await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(rf.value));
  await waitFor(() => expect(screen.getByLabelText("Reference picture asset")).toHaveValue(""));
  for (const [snapshot] of state.mock.calls) expect(snapshot.references).toEqual([]);
});

it.each(["document", "revision", "epoch", "external_refs", "client"])("%s変更時に旧bindingsから参照を混入させない", async (change) => {
  const rf: VideoProfile = { ...candidate, value: "vpf_rf", label: "RF Seamless", mode: "RF2VA", supportedBindingRoles: ["reference_picture"], inputRoles: [{ role: "reference_picture", label: "Reference picture", media: "picture", required: false, enabled: true, verification: "verified" }] };
  const api = fixture([rf, t2vCandidate]); const state = vi.fn();
  const pin: GenerationReferencePin = { reference_id: frame.assetId, checksum: frame.checksum, role: "reference_picture", source_type: "asset" };
  const settingsFor = (profile: VideoProfile) => ({ workflow: profile.workflowSelectorId, workflow_version: profile.workflowVersionId, render_profile: profile.renderProfileId, generation_model: profile.modelId });
  const props = { apiClient: api, assets: [frame, lastFrame], onCurrentCreationStateChange: state };
  const { rerender } = render(<VideoWorkspace {...props} creationArtifactId="pdr_old" creationArtifactRevisionId="rev_old" creationArtifactSettings={settingsFor(rf)} creationArtifactReferences={[pin]} />);
  await waitFor(() => expect(screen.getByLabelText("Reference picture asset")).toHaveValue(frame.assetId));
  state.mockClear();
  rerender(<VideoWorkspace {...props} apiClient={change === "client" ? fixture([rf, t2vCandidate]) : api} creationArtifactId={change === "document" ? "pdr_new" : "pdr_old"} creationArtifactRevisionId={change === "revision" ? "rev_new" : "rev_old"} creationArtifactRestoreEpoch={change === "epoch" ? 1 : 0} creationArtifactSettings={settingsFor(change === "external_refs" ? rf : t2vCandidate)} creationArtifactReferences={[]} />);
  await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(change === "external_refs" ? rf.value : t2vCandidate.value));
  await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ references: [] })));
  for (const [snapshot] of state.mock.calls) expect(snapshot.references).toEqual([]);
});

it.each(["document", "revision", "epoch", "client"])("参照propsが同値でも%s変更時は保存snapshotを復元する", async (change) => {
  const rf: VideoProfile = { ...candidate, value: "vpf_rf", label: "RF Seamless", mode: "RF2VA", supportedBindingRoles: ["reference_picture"], inputRoles: [{ role: "reference_picture", label: "Reference picture", media: "picture", required: false, enabled: true, verification: "verified" }] };
  const api = fixture([rf, t2vCandidate]); const state = vi.fn();
  const pin: GenerationReferencePin = { reference_id: frame.assetId, checksum: frame.checksum, role: "reference_picture", source_type: "asset" };
  const settingsFor = (profile: VideoProfile) => ({ workflow: profile.workflowSelectorId, workflow_version: profile.workflowVersionId, render_profile: profile.renderProfileId, generation_model: profile.modelId });
  const props = { apiClient: api, assets: [frame], creationArtifactReferences: [pin], onCurrentCreationStateChange: state };
  const { rerender } = render(<VideoWorkspace {...props} creationArtifactId="pdr_old" creationArtifactRevisionId="rev_old" creationArtifactSettings={settingsFor(rf)} />);
  await waitFor(() => expect(screen.getByLabelText("Reference picture asset")).toHaveValue(frame.assetId));
  fireEvent.change(screen.getByLabelText("Reference picture asset"), { target: { value: "" } });
  await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ references: [] })));
  state.mockClear();
  rerender(<VideoWorkspace {...props} apiClient={change === "client" ? fixture([rf, t2vCandidate]) : api} creationArtifactId={change === "document" ? "pdr_new" : "pdr_old"} creationArtifactRevisionId={change === "revision" ? "rev_new" : "rev_old"} creationArtifactRestoreEpoch={change === "epoch" ? 1 : 0} creationArtifactSettings={settingsFor(t2vCandidate)} />);
  await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(t2vCandidate.value));
  await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ references: [pin] })));
  for (const [snapshot] of state.mock.calls) expect(snapshot.references).toEqual([pin]);
});

it("dynamic roleのOutputVersionとAssetの組をprofile往復で欠落させない", async () => {
  const dynamic: VideoProfile = { ...candidate, value: "vpf_dynamic", label: "Dynamic reference", mode: "RF2VA", supportedBindingRoles: ["control_picture"], inputRoles: [{ role: "control_picture", label: "Control picture", media: "picture", required: false, enabled: true, verification: "verified" }] };
  const api = fixture([dynamic, t2vCandidate]); const state = vi.fn();
  const assetPin: GenerationReferencePin = { reference_id: frame.assetId, checksum: frame.checksum, role: "control_picture", source_type: "asset" };
  const outputPin: GenerationReferencePin = { reference_id: "outv_dynamic", checksum: frame.checksum, role: "source", source_type: "output_version" };
  render(<VideoWorkspace apiClient={api} assets={[frame]} creationArtifactId="pdr_dynamic" creationArtifactSettings={{ workflow: t2vCandidate.workflowSelectorId, workflow_version: t2vCandidate.workflowVersionId, render_profile: t2vCandidate.renderProfileId, generation_model: t2vCandidate.modelId }} creationArtifactReferences={[assetPin, outputPin]} onCurrentCreationStateChange={state} />);
  await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(t2vCandidate.value));
  await waitFor(() => expect(screen.queryByLabelText("Control picture asset")).not.toBeInTheDocument());
  fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: dynamic.value } });
  await waitFor(() => expect(screen.getByLabelText("Control picture asset")).toHaveValue(frame.assetId));
  for (const [snapshot] of state.mock.calls) expect(snapshot.references).toEqual(expect.arrayContaining([assetPin, outputPin]));
});

it("does not resurrect a replaced direct OutputVersion input after switching profiles", async () => {
  const api = fixture([candidate, t2vCandidate]);
  const state = vi.fn();
  const pin: GenerationReferencePin = { reference_id: "outv_first_frame_history", checksum: "a".repeat(64), role: "first_frame", source_type: "output_version" };
  render(<VideoWorkspace apiClient={api} assets={[lastFrame]} creationArtifactId="pdr_replace_output" creationArtifactSettings={{ workflow: candidate.workflowSelectorId, workflow_version: candidate.workflowVersionId, render_profile: candidate.renderProfileId, generation_model: candidate.modelId }} creationArtifactReferences={[pin]} onCurrentCreationStateChange={state} />);
  await waitFor(() => expect(screen.getByLabelText("First frame asset")).toHaveDisplayValue("Saved output"));
  fireEvent.change(screen.getByLabelText("First frame asset"), { target: { value: lastFrame.assetId } });
  fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: t2vCandidate.value } });
  fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: candidate.value } });
  await waitFor(() => expect(screen.getByLabelText("First frame asset")).toHaveValue(lastFrame.assetId));
  expect(screen.queryByRole("option", { name: "Saved output" })).not.toBeInTheDocument();
  expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ references: [expect.objectContaining({ reference_id: lastFrame.assetId, role: "first_frame", source_type: "asset" })] }));
});

it("detaches both Stage pins for an unlisted initial frame before saving or generating", async () => {
  const optionalFrame: VideoProfile = {
    ...candidate, mode: "T2VA", requiredBindingRoles: [],
    inputRoles: [{ role: "first_frame", label: "First frame", media: "picture", required: false, enabled: true, verification: "verified" }],
  };
  const api = fixture([optionalFrame, t2vCandidate]);
  const createManualPlan = vi.spyOn(api, "createManualPlan");
  const state = vi.fn();
  const generate: { current?: () => void | Promise<void> } = {};
  const outputPin: GenerationReferencePin = { reference_id: "outv_stage_frame", checksum: frame.checksum, role: "source", source_type: "output_version" };
  const assetPin: GenerationReferencePin = { reference_id: frame.assetId, checksum: frame.checksum, role: "first_frame", source_type: "asset" };
  render(<VideoWorkspace apiClient={api} assets={[]} allowSimulation primaryGenerateRef={generate} creationArtifactId="pdr_stage_frame"
    creationArtifactSettings={{ workflow: optionalFrame.workflowSelectorId, workflow_version: optionalFrame.workflowVersionId, render_profile: optionalFrame.renderProfileId, generation_model: optionalFrame.modelId }}
    creationArtifactReferences={[outputPin, assetPin]} onCurrentCreationStateChange={state} />);
  const detach = await screen.findByRole("button", { name: "Detach First frame" });
  await waitFor(() => expect(detach).toBeEnabled());
  fireEvent.click(detach);
  await waitFor(() => expect(state.mock.lastCall?.[0].references).toEqual([]));
  fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: t2vCandidate.value } });
  await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(t2vCandidate.value));
  fireEvent.change(screen.getByLabelText("Video profile"), { target: { value: optionalFrame.value } });
  await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(optionalFrame.value));
  expect(state.mock.lastCall?.[0].references).toEqual([]);
  expect(screen.queryByRole("button", { name: "Detach First frame" })).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("tab", { name: "Manual Video" }));
  fireEvent.change(screen.getByLabelText("Manual video prompt"), { target: { value: "A slow camera move" } });
  await generate.current?.();
  await waitFor(() => expect(createManualPlan).toHaveBeenCalled());
  expect(createManualPlan.mock.calls.at(-1)?.[0].bindings).toEqual([]);
});
