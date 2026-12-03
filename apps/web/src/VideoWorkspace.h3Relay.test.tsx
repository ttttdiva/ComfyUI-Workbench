import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import userEvent from "@testing-library/user-event";
import { VideoWorkspace } from "./VideoWorkspace";
import { createFakeVideoApiClient } from "./api/videoClient";
import type { VideoProfile } from "./api/videoTypes";

it("retains selected LoRA and blocks automatic profile changes", async () => {
  const base: VideoProfile = { value: "normal", label: "Normal", verification: "verified", enabled: true, nativeH3: true, mode: "T2VA", variantGroup: "family_a", inputRoles: [], workflowSelectorId: "ws", workflowVersionId: "wv", renderProfileId: "rp", modelId: "model", generationModelIds: ["model"], h3LoraOptions: [{ id: "wad_age", label: "Age Slider" }], stages: [] };
  const client = createFakeVideoApiClient(); client.listProfiles = vi.fn(async (): Promise<VideoProfile[]> => [base, { ...base, value: "relay", label: "Relay", relayHires: true }]);
  render(<VideoWorkspace apiClient={client} currentPrompt="A public test" />);
  await screen.findByLabelText("生成方式");
  const user = userEvent.setup(); await user.click(screen.getByRole("combobox", { name: "H3 LoRA" }));
  await user.click(await screen.findByRole("option", { name: "Age Slider" }));
  fireEvent.change(screen.getByLabelText("生成方式"), { target: { value: "h3_relay" } });
  expect(screen.getByLabelText("Video profile")).toHaveValue("normal");
  expect(screen.getByRole("combobox", { name: "H3 LoRA" })).toHaveTextContent("Age Slider");
  expect(screen.getByText(/選択中のLoRAを維持/)).toBeInTheDocument();
});

it("pins source canvas and duration across Relay changes and sends the certified source values", async () => {
  const canvas = { width: 960, height: 544, frameCount: 124, fps: 24, finalWidth: 960, finalHeight: 544 };
  const base: VideoProfile = { value: "normal", label: "Normal", verification: "verified", enabled: true, nativeH3: true, mode: "T2VA", variantGroup: "family_a", inputRoles: [], verifiedCanvas: canvas, defaults: { width: 1344, height: 768, duration_ms: 1000 }, workflowSelectorId: "ws", workflowVersionId: "wv", renderProfileId: "rp", modelId: "model", generationModelIds: ["model"], stages: [] };
  const relay: VideoProfile = { ...base, value: "relay", label: "Relay", relayHires: true, verifiedCanvas: { ...canvas, finalWidth: 1920, finalHeight: 1088 }, workflowVersionId: "wv_relay", renderProfileId: "rp_relay" };
  const client = createFakeVideoApiClient(); client.listProfiles = vi.fn(async (): Promise<VideoProfile[]> => [base, relay]);
  const create = vi.spyOn(client, "createManualPlan"); const generate: { current?: () => void | Promise<void> } = {};
  render(<VideoWorkspace apiClient={client} consolidatedPrimary primaryGenerateRef={generate} currentPrompt="A public test" />);
  await screen.findByLabelText("生成方式");
  expect(screen.getByLabelText("Video duration")).toBeDisabled();
  expect(screen.getByLabelText("Video duration")).toHaveValue(5167);
  expect(screen.getByText(/固定プレビュー寸法/)).toHaveTextContent("960 × 544");
  fireEvent.change(screen.getByLabelText("生成方式"), { target: { value: "h3_relay" } });
  await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue("relay"));
  expect(screen.getByText(/固定プレビュー寸法/)).toHaveTextContent("最終寸法: 1920 × 1088");
  fireEvent.change(screen.getByLabelText("生成方式"), { target: { value: "h3" } });
  await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue("normal"));
  expect(screen.getByText(/固定プレビュー寸法/)).toHaveTextContent("最終寸法: 960 × 544");
  fireEvent.change(screen.getByLabelText("生成方式"), { target: { value: "h3_relay" } });
  await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue("relay"));
  expect(create).not.toHaveBeenCalled();
  await act(async () => { await generate.current?.(); });
  expect(create).toHaveBeenCalledWith(expect.objectContaining({ settings: expect.objectContaining({ width: 960, height: 544, fps: 24, durationMs: 5167 }) }));
});

it("blocks an invalid canvas and an explicitly saved legacy upscale without dropping it", async () => {
  const canvas = { width: 960, height: 544, frameCount: 124, fps: 24, finalWidth: 1920, finalHeight: 1088 };
  const base: VideoProfile = { value: "relay", label: "Relay", verification: "verified", enabled: true, nativeH3: true, mode: "T2VA", relayHires: true, verifiedCanvas: canvas, workflowSelectorId: "ws", workflowVersionId: "wv", renderProfileId: "rp", modelId: "model", generationModelIds: ["model"], stages: [] };
  const client = createFakeVideoApiClient(); client.listProfiles = vi.fn(async (): Promise<VideoProfile[]> => [base]);
  const create = vi.spyOn(client, "createManualPlan"); const state = vi.fn(); const generate: { current?: () => void | Promise<void> } = {};
  const saved = { h3_upscale: { enabled: true } };
  const { unmount } = render(<VideoWorkspace apiClient={client} consolidatedPrimary primaryGenerateRef={generate} currentPrompt="A public test" creationArtifactSettings={saved} onCurrentCreationStateChange={state} />);
  await screen.findByText(/旧H3 UpscaleとRelayは併用できません/);
  await act(async () => { await generate.current?.(); }); expect(create).not.toHaveBeenCalled();
  await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ settings: expect.objectContaining({ h3_upscale: { enabled: true } }) })));
  unmount();
  const invalidClient = createFakeVideoApiClient(); invalidClient.listProfiles = vi.fn(async (): Promise<VideoProfile[]> => [{ ...base, verifiedCanvas: undefined, verifiedCanvasInvalid: true }]);
  const invalidCreate = vi.spyOn(invalidClient, "createManualPlan"); const next: { current?: () => void | Promise<void> } = {};
  render(<VideoWorkspace apiClient={invalidClient} consolidatedPrimary primaryGenerateRef={next} currentPrompt="A public test" />);
  await screen.findByText(/認定寸法の情報が不正/);
  await act(async () => { await next.current?.(); }); expect(invalidCreate).not.toHaveBeenCalled();
});

it("reapplies certified canvas after a saved draft restores stale dimensions", async () => {
  const canvas = { width: 960, height: 544, frameCount: 124, fps: 24, finalWidth: 1920, finalHeight: 1088 };
  const profile: VideoProfile = { value: "relay", label: "Relay", verification: "verified", enabled: true, nativeH3: true, mode: "T2VA", relayHires: true, verifiedCanvas: canvas, workflowSelectorId: "ws", workflowVersionId: "wv", renderProfileId: "rp", modelId: "model", generationModelIds: ["model"], stages: [] };
  const client = createFakeVideoApiClient(); client.listProfiles = vi.fn(async (): Promise<VideoProfile[]> => [profile]);
  const saved = { workflow_version_id: "wv", render_profile_id: "rp", width: 1344, height: 768, duration_ms: 3000, fps: 12, denoise: 1 };
  const state = vi.fn();
  render(<VideoWorkspace apiClient={client} creationArtifactId="pdr_saved_canvas" creationArtifactSettings={saved} currentPrompt="A public test" onCurrentCreationStateChange={state} />);
  await waitFor(() => expect(screen.getByLabelText("Video duration")).toHaveValue(5167));
  expect(screen.getByLabelText("Video duration")).toBeDisabled();
  expect(screen.getByLabelText("Video FPS")).toHaveValue(24);
  await waitFor(() => expect(state).toHaveBeenLastCalledWith(expect.objectContaining({ settings: expect.objectContaining({ width: 960, height: 544, fps: 24, durationMs: 5167 }) })));
});

it("keeps certified dimensions during repeated generate clicks", async () => {
  const canvas = { width: 960, height: 544, frameCount: 124, fps: 24, finalWidth: 1920, finalHeight: 1088 };
  const profile: VideoProfile = { value: "relay", label: "Relay", verification: "verified", enabled: true, nativeH3: true, mode: "T2VA", relayHires: true, verifiedCanvas: canvas, workflowSelectorId: "ws", workflowVersionId: "wv", renderProfileId: "rp", modelId: "model", generationModelIds: ["model"], stages: [] };
  const client = createFakeVideoApiClient(); client.listProfiles = vi.fn(async (): Promise<VideoProfile[]> => [profile]);
  const original = client.createManualPlan.bind(client); let release!: () => void;
  const waiting = new Promise<void>((resolve) => { release = resolve; });
  const create = vi.spyOn(client, "createManualPlan").mockImplementation(async (input) => { await waiting; return original(input); });
  const generate: { current?: () => void | Promise<void> } = {};
  render(<VideoWorkspace apiClient={client} consolidatedPrimary primaryGenerateRef={generate} currentPrompt="A public test" />);
  await screen.findByText(/固定プレビュー寸法/);
  await act(async () => {
    const first = generate.current?.(); const second = generate.current?.();
    await Promise.resolve(); release(); await Promise.all([first, second]);
  });
  expect(create).toHaveBeenCalledTimes(1);
  expect(create).toHaveBeenCalledWith(expect.objectContaining({ settings: expect.objectContaining({ width: 960, height: 544, fps: 24, durationMs: 5167 }) }));
});

it("switches the video VAE within a verified family without submitting", async () => {
  const base: VideoProfile = { value: "normal", label: "Normal", verification: "verified", enabled: true, nativeH3: true, mode: "T2VA", variantGroup: "family_a", inputRoles: [], workflowSelectorId: "ws", workflowVersionId: "wv", renderProfileId: "rp", modelId: "model", generationModelIds: ["model"], stages: [] };
  const seamless: VideoProfile = { ...base, value: "seamless", videoVaeId: "seamless_anime", workflowVersionId: "wv_s", renderProfileId: "rp_s" };
  const client = createFakeVideoApiClient(); client.listProfiles = vi.fn(async () => [base, seamless]);
  const create = vi.spyOn(client, "createManualPlan");
  render(<VideoWorkspace apiClient={client} currentPrompt="A public test" />);
  await screen.findByLabelText("動画 VAE");
  fireEvent.change(screen.getByLabelText("動画 VAE"), { target: { value: "seamless_anime" } });
  await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue("seamless"));
  fireEvent.change(screen.getByLabelText("動画 VAE"), { target: { value: "official" } });
  await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue("normal"));
  expect(create).not.toHaveBeenCalled();
});
