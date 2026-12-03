import { describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { VideoWorkspace } from "./VideoWorkspace";
import { createFakeVideoApiClient } from "./api/videoClient";
import type { VideoCapabilities, VideoJob } from "./api/videoTypes";

const assets = [
  { assetId: "ast_picture", label: "Sunlit room", mediaType: "picture" as const, mimeType: "image/png", state: "ready" as const, checksum: "a".repeat(64), contentUrl: "/api/v1/assets/ast_picture/content" },
  { assetId: "ast_video", label: "Room motion", mediaType: "video" as const, mimeType: "video/mp4", state: "ready" as const, checksum: "b".repeat(64), durationMs: 4000, contentUrl: "/api/v1/assets/ast_video/content" },
];

function succeededJob(overrides: Partial<VideoJob> = {}): VideoJob {
  return {
    id: "vjob_protected_media",
    status: "succeeded",
    progress: 100,
    label: "Protected video output",
    createdAt: "2026-08-28T00:00:00Z",
    updatedAt: "2026-08-28T00:00:01Z",
    output: {
      assetRoute: "/api/v1/assets/ast_video_output/content",
      posterRoute: "/api/v1/assets/ast_video_output/poster",
      durationMs: 5000,
      fps: 24,
      codec: "h264",
      hasAudio: false,
      width: 1280,
      height: 720,
      label: "Protected video output",
    },
    ...overrides,
  };
}

function clientWithJobs(jobs: VideoJob[]) {
  const client = createFakeVideoApiClient();
  return {
    ...client,
    async listJobs() { return jobs; },
    async listHistory() { return { items: jobs, nextCursor: undefined }; },
  };
}

function runningJob(overrides: Partial<VideoJob> = {}): VideoJob {
  return {
    id: "vjob_polling",
    status: "running",
    progress: 12,
    label: "Polling video job",
    createdAt: "2026-08-28T00:00:00Z",
    updatedAt: "2026-08-28T00:00:01Z",
    ...overrides,
  };
}

async function invokePrimaryGenerate(ref: { current?: () => void | Promise<void> }): Promise<void> {
  await waitFor(() => expect(ref.current).toBeTypeOf("function"));
  await act(async () => { await ref.current?.(); });
}

describe("VideoWorkspace", () => {
  it("reloads the video catalog after an initial failure", async () => {
    const user = userEvent.setup();
    const api = createFakeVideoApiClient();
    const load = api.getCapabilities.bind(api);
    api.getCapabilities = vi.fn().mockRejectedValueOnce(new Error("temporary failure")).mockImplementation(load);
    const profiles = await api.listProfiles();
    render(<VideoWorkspace apiClient={api} assets={assets} currentPrompt="A calm scene" mediaFirst allowSimulation />);
    await user.click(await screen.findByRole("button", { name: "Retry video readiness" }));
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(profiles[0].value));
    expect(api.getCapabilities).toHaveBeenCalledTimes(2);
  });

  it("loads profiles even while recent jobs are still pending", async () => {
    const api = createFakeVideoApiClient();
    const profiles = await api.listProfiles();
    api.listJobs = vi.fn(() => new Promise<VideoJob[]>(() => {}));
    render(<VideoWorkspace apiClient={api} assets={assets} currentPrompt="A calm scene" mediaFirst allowSimulation />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(profiles[0].value));
  });

  it("loads the video catalog without waiting for the assistant catalog", async () => {
    const api = createFakeVideoApiClient();
    const video = await api.getCapabilities();
    const profiles = await api.listProfiles();
    api.getVideoCapabilities = vi.fn(async () => video);
    api.getAssistantEnrichedCapabilities = vi.fn(() => new Promise<VideoCapabilities>(() => {}));
    render(<VideoWorkspace apiClient={api} assets={assets} currentPrompt="A calm scene" mediaFirst allowSimulation />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(profiles[0].value));
    expect(api.getAssistantEnrichedCapabilities).toHaveBeenCalledTimes(1);
  });

  it("offers a retry when catalog loading never settles", async () => {
    const api = createFakeVideoApiClient();
    api.getCapabilities = vi.fn(() => new Promise<VideoCapabilities>(() => {}));
    render(<VideoWorkspace apiClient={api} assets={assets} currentPrompt="A calm scene" mediaFirst allowSimulation />);
    expect(await screen.findByRole("button", { name: "Retry video readiness" }, { timeout: 12000 })).toBeInTheDocument();
    expect(screen.getByText(/taking longer than expected/i)).toBeInTheDocument();
  }, 15000);
  it("requires the frame declared by a native I2VA profile and hides unsupported roles", async () => {
    const user = userEvent.setup(); const api = createFakeVideoApiClient(); const profiles = await api.listProfiles();
    api.listProfiles = vi.fn(async () => [{ ...profiles[0], nativeH3: true, durationMs: 5167, mode: "I2VA", supportedBindingRoles: ["first_frame"] }]);
    const state = vi.fn(); const create = vi.spyOn(api, "createManualPlan"); const primary: { current?: () => void | Promise<void> } = {};
    render(<VideoWorkspace apiClient={api} assets={assets} currentPrompt="Animate the room" mediaFirst primaryGenerateRef={primary} onPrimaryGenerateStateChange={state} allowSimulation />);
    await waitFor(() => expect(state.mock.calls.at(-1)?.[0]).toMatchObject({ ready: false, reason: expect.stringMatching(/frame.*required/i) }));
    await act(async () => primary.current?.()); expect(create).not.toHaveBeenCalled();
    await user.click(screen.getByRole("tab", { name: "Inputs" }));
    expect(screen.queryByRole("combobox", { name: "Last frame asset" })).not.toBeInTheDocument();
    await user.selectOptions(screen.getByRole("combobox", { name: /first frame asset/i }), "ast_picture");
    await waitFor(() => expect(state.mock.calls.at(-1)?.[0].ready).toBe(true));
  });

  it("通常New videoの空settingsと参照はverified I2VAの既定profileを維持し、first frame入力後だけreadyになる", async () => {
    const user = userEvent.setup();
    const api = createFakeVideoApiClient();
    const defaultProfile = (await api.listProfiles())[0];
    if (!defaultProfile) throw new Error("fake video profile missing");
    api.listProfiles = vi.fn(async () => [{ ...defaultProfile, enabled: true, verification: "verified" as const, nativeH3: true, durationMs: 5167, mode: "I2VA", supportedBindingRoles: ["first_frame"] }]);
    const primaryState = vi.fn();
    const props = { apiClient: api, assets, currentPrompt: "Animate the sunlit room", mediaFirst: true, consolidatedPrimary: true, allowSimulation: true, onPrimaryGenerateStateChange: primaryState };
    const { rerender } = render(<VideoWorkspace {...props} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(defaultProfile.value));
    rerender(<VideoWorkspace {...props} creationArtifactId="pdr_new_empty" creationArtifactSettings={{}} creationArtifactReferences={[]} creationArtifactRestoreEpoch={1} />);
    await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue(defaultProfile.value));
    expect(screen.queryByText(/The saved workflow identity is unavailable/)).not.toBeInTheDocument();
    await waitFor(() => expect(primaryState).toHaveBeenLastCalledWith(expect.objectContaining({ ready: false, reason: expect.stringMatching(/first frame.*required/i) })));
    await user.click(screen.getByRole("tab", { name: "Inputs" }));
    expect(screen.getByRole("combobox", { name: "First frame asset" })).toHaveValue("");
    await user.selectOptions(screen.getByRole("combobox", { name: "First frame asset" }), "ast_picture");
    await waitFor(() => expect(primaryState).toHaveBeenLastCalledWith(expect.objectContaining({ ready: true })));
  });

  it("queues a consolidated Primary Generate in one click using the final prompt", async () => {
    const client = createFakeVideoApiClient();
    const createManualPlan = vi.spyOn(client, "createManualPlan");
    const previewPlan = vi.spyOn(client, "previewPlan");
    const applyPreview = vi.spyOn(client, "applyPreview");
    const confirmApplication = vi.spyOn(client, "confirmApplication");
    const changes: VideoJob[] = [];
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    render(<VideoWorkspace apiClient={client} allowSimulation consolidatedPrimary currentPrompt="Final cinematic prompt" primaryGenerateRef={primaryGenerateRef} onCurrentPromptChange={vi.fn()} onJobChange={(job) => { if (job) changes.push(job); }} />);
    await invokePrimaryGenerate(primaryGenerateRef);
    await waitFor(() => expect(confirmApplication).toHaveBeenCalledTimes(1));
    expect(createManualPlan).toHaveBeenCalledWith(expect.objectContaining({ source: "manual", prompt: "Final cinematic prompt" }));
    expect(previewPlan).toHaveBeenCalledTimes(1);
    expect(applyPreview).toHaveBeenCalledTimes(1);
    expect(changes).toHaveLength(1);
    expect(await screen.findByText(/Video queued/i)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Generate video plan|Preview prompt|Apply workflow proposal|Confirm & Queue/i })).not.toBeInTheDocument();
  });

  it("uses the owner save token for a new-pin queue transaction", async () => {
    const client = createFakeVideoApiClient();
    const profile = (await client.listProfiles())[0];
    if (!profile) throw new Error("fake video profile missing");
    const primaryState = vi.fn();
    const props = {
      apiClient: client,
      allowSimulation: true,
      consolidatedPrimary: true,
      currentPrompt: "Prompt across saved revision hydration",
      primaryGenerateRef: {} as { current?: () => void | Promise<void> },
      creationArtifactId: "pdr_queue_hydration_race",
      creationArtifactRevisionId: "prv_queue_new",
      creationArtifactRevisionChecksum: "b".repeat(64),
      creationArtifactRestoreEpoch: 1,
      videoSaveTransitionToken: { artifactId: "pdr_queue_hydration_race", previousRevisionId: "prv_queue_old", previousRevisionChecksum: "a".repeat(64), nextRevisionId: "prv_queue_new", nextRevisionChecksum: "b".repeat(64), saveEpoch: 1, expectedRestoreEpoch: 1, expectedRestoreKey: `pdr_queue_hydration_race:prv_queue_new:${"b".repeat(64)}:1` },
      creationArtifactSettings: {
        workflow: profile.workflowSelectorId,
        workflow_version: profile.workflowVersionId,
        render_profile: profile.renderProfileId,
        generation_model: profile.modelId,
      },
      onPrimaryGenerateStateChange: primaryState,
    };
    const originalApplyPreview = client.applyPreview.bind(client);
    const applyPreview = vi.spyOn(client, "applyPreview").mockImplementation(async (...args) => {
      await new Promise((resolve) => setTimeout(resolve, 0));
      return originalApplyPreview(...args);
    });
    const confirmApplication = vi.spyOn(client, "confirmApplication");
    render(<VideoWorkspace {...props} />);
    await waitFor(() => expect(primaryState.mock.calls.at(-1)?.[0]).toMatchObject({ ready: true }));
    await invokePrimaryGenerate(props.primaryGenerateRef);
    await waitFor(() => expect(applyPreview).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(confirmApplication).toHaveBeenCalledTimes(1));
  });

  it("rejects a same-pin manual restore epoch during queueing", async () => {
    const client = createFakeVideoApiClient();
    const profile = (await client.listProfiles())[0];
    if (!profile) throw new Error("fake video profile missing");
    const primaryState = vi.fn();
    const props = { apiClient: client, allowSimulation: true, consolidatedPrimary: true, currentPrompt: "Same pin restore", primaryGenerateRef: {} as { current?: () => void | Promise<void> }, creationArtifactId: "pdr_same_pin_queue", creationArtifactRevisionId: "prv_same", creationArtifactRevisionChecksum: "c".repeat(64), creationArtifactSettings: { workflow: profile.workflowSelectorId, workflow_version: profile.workflowVersionId, render_profile: profile.renderProfileId, generation_model: profile.modelId }, onPrimaryGenerateStateChange: primaryState };
    let rerender!: ReturnType<typeof render>["rerender"];
    let releaseApply!: () => void;
    let startApply!: () => void;
    const applyStarted = new Promise<void>((resolve) => { startApply = resolve; });
    const applyGate = new Promise<void>((resolve) => { releaseApply = resolve; });
    const originalApplyPreview = client.applyPreview.bind(client);
    const applyPreview = vi.spyOn(client, "applyPreview").mockImplementation(async (...args) => {
      startApply();
      await applyGate;
      return originalApplyPreview(...args);
    });
    const confirmApplication = vi.spyOn(client, "confirmApplication");
    const rendered = render(<VideoWorkspace {...props} />);
    rerender = rendered.rerender;
    await waitFor(() => expect(primaryState.mock.calls.at(-1)?.[0]).toMatchObject({ ready: true }));
    let pending!: void | Promise<void>;
    act(() => { pending = props.primaryGenerateRef.current?.(); });
    await applyStarted;
    await act(async () => { rerender(<VideoWorkspace {...props} creationArtifactRestoreEpoch={1} />); });
    releaseApply();
    await act(async () => { await pending; });
    expect(applyPreview).toHaveBeenCalledTimes(1);
    expect(confirmApplication).not.toHaveBeenCalled();
  });

  it("rejects a final prompt change after Apply", async () => {
    const client = createFakeVideoApiClient();
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    let rerender!: ReturnType<typeof render>["rerender"];
    let releaseApply!: () => void;
    let startApply!: () => void;
    const applyStarted = new Promise<void>((resolve) => { startApply = resolve; });
    const applyGate = new Promise<void>((resolve) => { releaseApply = resolve; });
    const originalApplyPreview = client.applyPreview.bind(client);
    const applyPreview = vi.spyOn(client, "applyPreview").mockImplementation(async (...args) => {
      startApply();
      await applyGate;
      return originalApplyPreview(...args);
    });
    const confirmApplication = vi.spyOn(client, "confirmApplication");
    const rendered = render(<VideoWorkspace apiClient={client} allowSimulation consolidatedPrimary currentPrompt="Original prompt" primaryGenerateRef={primaryGenerateRef} />);
    rerender = rendered.rerender;
    await waitFor(() => expect(primaryGenerateRef.current).toBeTypeOf("function"));
    let pending!: void | Promise<void>;
    act(() => { pending = primaryGenerateRef.current?.(); });
    await applyStarted;
    await act(async () => { rerender(<VideoWorkspace apiClient={client} allowSimulation consolidatedPrimary currentPrompt="Changed after Apply" primaryGenerateRef={primaryGenerateRef} />); });
    releaseApply();
    await act(async () => { await pending; });
    expect(applyPreview).toHaveBeenCalledTimes(1);
    expect(confirmApplication).not.toHaveBeenCalled();
  });

  it("rejects a source-mode change after direct Apply", async () => {
    const user = userEvent.setup();
    const client = createFakeVideoApiClient();
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    let releaseApply!: () => void;
    let startApply!: () => void;
    const applyStarted = new Promise<void>((resolve) => { startApply = resolve; });
    const applyGate = new Promise<void>((resolve) => { releaseApply = resolve; });
    const originalApplyPreview = client.applyPreview.bind(client);
    const applyPreview = vi.spyOn(client, "applyPreview").mockImplementation(async (...args) => {
      startApply();
      await applyGate;
      return originalApplyPreview(...args);
    });
    const confirmApplication = vi.spyOn(client, "confirmApplication");
    render(<VideoWorkspace apiClient={client} allowSimulation primaryGenerateRef={primaryGenerateRef} />);
    await invokePrimaryGenerate(primaryGenerateRef);
    await user.click(screen.getByRole("button", { name: /Preview prompt/i }));
    await waitFor(() => expect(screen.getByRole("button", { name: /Apply workflow proposal/i })).toBeEnabled());
    const pendingApply = user.click(screen.getByRole("button", { name: /Apply workflow proposal/i }));
    await applyStarted;
    const manualTab = screen.getByRole("tab", { name: "Manual Video" });
    fireEvent.click(manualTab);
    expect(manualTab).toHaveAttribute("aria-selected", "true");
    releaseApply();
    await pendingApply;
    expect(applyPreview).toHaveBeenCalledTimes(1);
    expect(confirmApplication).not.toHaveBeenCalled();
  });

  it("rejects a final prompt edit after direct Apply", async () => {
    const user = userEvent.setup();
    const client = createFakeVideoApiClient();
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    let releaseApply!: () => void;
    let startApply!: () => void;
    const applyStarted = new Promise<void>((resolve) => { startApply = resolve; });
    const applyGate = new Promise<void>((resolve) => { releaseApply = resolve; });
    const originalApplyPreview = client.applyPreview.bind(client);
    const applyPreview = vi.spyOn(client, "applyPreview").mockImplementation(async (...args) => {
      startApply();
      await applyGate;
      return originalApplyPreview(...args);
    });
    const confirmApplication = vi.spyOn(client, "confirmApplication");
    const rendered = render(<VideoWorkspace apiClient={client} allowSimulation primaryGenerateRef={primaryGenerateRef} />);
    await invokePrimaryGenerate(primaryGenerateRef);
    await user.click(screen.getByRole("button", { name: /Preview prompt/i }));
    await waitFor(() => expect(screen.getByRole("button", { name: /Apply workflow proposal/i })).toBeEnabled());
    const pendingApply = user.click(screen.getByRole("button", { name: /Apply workflow proposal/i }));
    await applyStarted;
    rendered.rerender(<VideoWorkspace apiClient={client} allowSimulation primaryGenerateRef={primaryGenerateRef} currentPrompt="Changed after direct Apply" />);
    releaseApply();
    await pendingApply;
    expect(applyPreview).toHaveBeenCalledTimes(1);
    expect(confirmApplication).not.toHaveBeenCalled();
  });

  it("ignores a late preview response after the current prompt context changes", async () => {
    const user = userEvent.setup();
    const client = createFakeVideoApiClient();
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    let releasePreview!: () => void;
    let startPreview!: () => void;
    const previewStarted = new Promise<void>((resolve) => { startPreview = resolve; });
    const previewGate = new Promise<void>((resolve) => { releasePreview = resolve; });
    const originalPreviewPlan = client.previewPlan.bind(client);
    const previewPlan = vi.spyOn(client, "previewPlan").mockImplementation(async (...args) => {
      startPreview();
      await previewGate;
      return originalPreviewPlan(...args);
    });
    const rendered = render(<VideoWorkspace apiClient={client} allowSimulation primaryGenerateRef={primaryGenerateRef} />);
    await invokePrimaryGenerate(primaryGenerateRef);
    const pendingPreview = user.click(screen.getByRole("button", { name: /Preview prompt/i }));
    await previewStarted;
    rendered.rerender(<VideoWorkspace apiClient={client} allowSimulation primaryGenerateRef={primaryGenerateRef} currentPrompt="Changed while preview loads" />);
    releasePreview();
    await pendingPreview;
    expect(previewPlan).toHaveBeenCalledTimes(1);
    expect(screen.queryByText(/Preview validated/i)).not.toBeInTheDocument();
    expect(screen.getByText(/plan changed while the preview was loading/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Preview prompt/i })).not.toBeDisabled();
  });

  it("rejects a preview response whose plan id is no longer the current plan", async () => {
    const user = userEvent.setup();
    const client = createFakeVideoApiClient();
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const originalPreviewPlan = client.previewPlan.bind(client);
    const previewPlan = vi.spyOn(client, "previewPlan").mockImplementation(async (...args) => ({ ...(await originalPreviewPlan(...args)), planId: "vpl_stale_preview_plan" }));
    render(<VideoWorkspace apiClient={client} allowSimulation primaryGenerateRef={primaryGenerateRef} />);
    await invokePrimaryGenerate(primaryGenerateRef);
    await user.click(screen.getByRole("button", { name: /Preview prompt/i }));
    await waitFor(() => expect(previewPlan).toHaveBeenCalledTimes(1));
    expect(screen.queryByText(/Preview validated/i)).not.toBeInTheDocument();
    expect(screen.getByText(/plan changed while the preview was loading/i)).toBeInTheDocument();
  });

  it("keeps a restored operation busy while an older preview finally resolves", async () => {
    const user = userEvent.setup();
    const client = createFakeVideoApiClient();
    const profile = (await client.listProfiles())[0];
    if (!profile) throw new Error("fake video profile missing");
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    let releaseFirst!: () => void;
    let releaseSecond!: () => void;
    let startFirst!: () => void;
    let startSecond!: () => void;
    const firstGate = new Promise<void>((resolve) => { releaseFirst = resolve; });
    const secondGate = new Promise<void>((resolve) => { releaseSecond = resolve; });
    const firstStarted = new Promise<void>((resolve) => { startFirst = resolve; });
    const secondStarted = new Promise<void>((resolve) => { startSecond = resolve; });
    const primaryState = vi.fn();
    const originalPreviewPlan = client.previewPlan.bind(client);
    let previewCalls = 0;
    const previewPlan = vi.spyOn(client, "previewPlan").mockImplementation(async (...args) => {
      previewCalls += 1;
      if (previewCalls === 1) { startFirst(); await firstGate; }
      else { startSecond(); await secondGate; }
      return originalPreviewPlan(...args);
    });
    const props = {
      apiClient: client,
      allowSimulation: true,
      creationArtifactId: "pdr_preview_busy_restore",
      creationArtifactRevisionId: "prv_preview_busy_restore",
      creationArtifactRevisionChecksum: "a".repeat(64),
      creationArtifactSettings: { workflow: profile.workflowSelectorId, render_profile: profile.renderProfileId, generation_model: profile.modelId },
      creationArtifactRestoreEpoch: 0,
      primaryGenerateRef,
      onPrimaryGenerateStateChange: primaryState,
    };
    const rendered = render(<VideoWorkspace {...props} />);
    await waitFor(() => expect(primaryState.mock.calls.at(-1)?.[0]).toMatchObject({ ready: true }));
    await invokePrimaryGenerate(primaryGenerateRef);
    const pendingFirst = user.click(screen.getByRole("button", { name: /Preview prompt/i }));
    await firstStarted;
    rendered.rerender(<VideoWorkspace {...props} creationArtifactRestoreEpoch={1} />);
    await invokePrimaryGenerate(primaryGenerateRef);
    const previewButton = screen.getByRole("button", { name: /Preview prompt/i });
    fireEvent.click(previewButton);
    await secondStarted;
    releaseFirst();
    await pendingFirst;
    expect(previewButton).toBeDisabled();
    releaseSecond();
    await waitFor(() => expect(previewPlan).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(screen.getByText(/Preview validated/i)).toBeInTheDocument());
    expect(previewButton).not.toBeDisabled();
  });

  it("keeps direct Confirm scoped to the Apply context and notifies a stale job once", async () => {
    const user = userEvent.setup();
    const client = createFakeVideoApiClient();
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const changes: Array<{ id: string | undefined; origin: string }> = [];
    let releaseConfirm!: () => void;
    let startConfirm!: () => void;
    const confirmStarted = new Promise<void>((resolve) => { startConfirm = resolve; });
    const confirmGate = new Promise<void>((resolve) => { releaseConfirm = resolve; });
    const originalConfirmApplication = client.confirmApplication.bind(client);
    const confirmApplication = vi.spyOn(client, "confirmApplication").mockImplementation(async (...args) => {
      startConfirm();
      await confirmGate;
      return originalConfirmApplication(...args);
    });
    const rendered = render(<VideoWorkspace apiClient={client} allowSimulation primaryGenerateRef={primaryGenerateRef} onJobChange={(job, meta) => changes.push({ id: job?.id, origin: meta.origin })} />);
    await invokePrimaryGenerate(primaryGenerateRef);
    await user.click(screen.getByRole("button", { name: /Preview prompt/i }));
    await user.click(screen.getByRole("button", { name: /Apply workflow proposal/i }));
    const confirm = await screen.findByRole("button", { name: /Confirm & Queue/i });
    const pendingConfirm = user.click(confirm);
    await confirmStarted;
    rendered.rerender(<VideoWorkspace apiClient={client} allowSimulation primaryGenerateRef={primaryGenerateRef} currentPrompt="Changed before direct Confirm returned" onJobChange={(job, meta) => changes.push({ id: job?.id, origin: meta.origin })} />);
    releaseConfirm();
    await pendingConfirm;
    expect(confirmApplication).toHaveBeenCalledTimes(1);
    await waitFor(() => expect(changes.filter((change) => change.origin === "user-start")).toHaveLength(1));
    expect(screen.queryByText(/Confirmed; shared video Run/i)).not.toBeInTheDocument();
  });

  it("notifies user-start exactly once when post-confirm history refresh fails", async () => {
    const client = createFakeVideoApiClient();
    let listJobsCalls = 0;
    const originalListJobs = client.listJobs.bind(client);
    client.listJobs = vi.fn(async () => { listJobsCalls += 1; if (listJobsCalls > 1) throw new Error("history unavailable"); return originalListJobs(); });
    const changes: Array<{ id: string | undefined; origin: string }> = [];
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const confirmApplication = vi.spyOn(client, "confirmApplication");
    render(<VideoWorkspace apiClient={client} allowSimulation consolidatedPrimary currentPrompt="Notify once" primaryGenerateRef={primaryGenerateRef} onJobChange={(job, meta) => changes.push({ id: job?.id, origin: meta.origin })} />);
    await invokePrimaryGenerate(primaryGenerateRef);
    await waitFor(() => expect(confirmApplication).toHaveBeenCalledTimes(1));
    expect(changes.filter((change) => change.origin === "user-start")).toHaveLength(1);
  });

  it("updates the final prompt from the Assistant instruction without queueing", async () => {
    const user = userEvent.setup();
    const client = createFakeVideoApiClient();
    const createNaturalPlan = vi.spyOn(client, "createNaturalPlan");
    const confirmApplication = vi.spyOn(client, "confirmApplication");
    render(<VideoWorkspace apiClient={client} allowSimulation consolidatedPrimary />);
    const instruction = await screen.findByRole("textbox", { name: "Natural-language video request" });
    await user.clear(instruction);
    await user.type(instruction, "Make the camera drift slowly to the left.");
    await user.click(screen.getByRole("button", { name: "Update final prompt" }));
    await waitFor(() => expect(createNaturalPlan).toHaveBeenCalledTimes(1));
    expect(confirmApplication).not.toHaveBeenCalled();
    expect(await screen.findByText(/Assistant updated the final prompt/i)).toBeInTheDocument();
    expect((screen.getByRole("textbox", { name: "Final video prompt" }) as HTMLTextAreaElement).value).toContain("camera");
  });

  it("does not fall back to the default Assistant instruction for an empty Primary Generate", async () => {
    const client = createFakeVideoApiClient();
    const createNaturalPlan = vi.spyOn(client, "createNaturalPlan");
    const createManualPlan = vi.spyOn(client, "createManualPlan");
    const confirmApplication = vi.spyOn(client, "confirmApplication");
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    render(<VideoWorkspace apiClient={client} allowSimulation consolidatedPrimary primaryGenerateRef={primaryGenerateRef} />);
    expect(createNaturalPlan).not.toHaveBeenCalled();
    expect(createManualPlan).not.toHaveBeenCalled();
    expect(confirmApplication).not.toHaveBeenCalled();

    await waitFor(() => expect(primaryGenerateRef.current).toBeTypeOf("function"));
    let result!: void | Promise<void>;
    await act(async () => {
      result = primaryGenerateRef.current?.();
      await result;
    });
    expect(result).toBeInstanceOf(Promise);
    expect(screen.getByRole("alert")).toHaveTextContent("Enter a video prompt before generating.");
    expect(createNaturalPlan).not.toHaveBeenCalled();
    expect(createManualPlan).not.toHaveBeenCalled();
    expect(confirmApplication).not.toHaveBeenCalled();
  });

  it.each([
    ["without editing", "none", ""],
    ["with a one-character edit", "append", "!"],
    ["with a full replacement", "replace", "A completely replaced final motion prompt."],
    ["after deleting and entering a new prompt", "clear-and-type", "A prompt entered after deletion."],
    ["after editing only the Assistant instruction", "request", "Change only the camera framing."],
  ] as const)("queues the displayed final prompt after Assistant Update (%s)", async (_label, edit, value) => {
    const user = userEvent.setup();
    const client = createFakeVideoApiClient();
    const createNaturalPlan = vi.spyOn(client, "createNaturalPlan");
    const createManualPlan = vi.spyOn(client, "createManualPlan");
    const reusePlan = vi.spyOn(client, "reusePlan");
    const previewPlan = vi.spyOn(client, "previewPlan");
    const confirmApplication = vi.spyOn(client, "confirmApplication");
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    render(<VideoWorkspace apiClient={client} allowSimulation consolidatedPrimary primaryGenerateRef={primaryGenerateRef} />);

    const instruction = await screen.findByRole("textbox", { name: "Natural-language video request" });
    const update = await screen.findByRole("button", { name: "Update final prompt" });
    await waitFor(() => expect(update).toBeEnabled());
    await user.clear(instruction);
    await user.type(instruction, "Create a quiet camera move through the room.");
    await user.click(update);
    await waitFor(() => expect(createNaturalPlan).toHaveBeenCalledTimes(1));
    const naturalResult = await (createNaturalPlan.mock.results[0]?.value as Promise<{ planId: string }>);
    const naturalPlan = await client.getPlan(naturalResult.planId);

    const finalPrompt = screen.getByRole("textbox", { name: "Final video prompt" });
    if (edit === "append") await user.type(finalPrompt, value);
    if (edit === "replace") { await user.clear(finalPrompt); await user.type(finalPrompt, value); }
    if (edit === "clear-and-type") { await user.clear(finalPrompt); await user.type(finalPrompt, value); }
    if (edit === "request") { await user.clear(instruction); await user.type(instruction, value); }
    const expectedPrompt = (finalPrompt as HTMLTextAreaElement).value;
    // createNaturalPlan in the fake adapter uses createManualPlan internally
    // to construct its typed plan. Clear that setup call so this assertion
    // covers only the subsequent Primary Generate path.
    if (edit === "none" || edit === "request") createManualPlan.mockClear();

    await invokePrimaryGenerate(primaryGenerateRef);
    await waitFor(() => expect(confirmApplication).toHaveBeenCalledTimes(1));
    expect(createNaturalPlan).toHaveBeenCalledTimes(1);
    expect(reusePlan).not.toHaveBeenCalled();
    if (edit === "none" || edit === "request") {
      expect(createManualPlan).not.toHaveBeenCalled();
      expect(naturalPlan.promptProvenance).toEqual(expect.objectContaining({ source: "generated", promptRevisionId: expect.any(String), outputChecksum: expect.any(String) }));
      expect(previewPlan).toHaveBeenCalledWith(naturalPlan.id, { expectedPlanChecksum: naturalPlan.planChecksum });
    } else {
      expect(createManualPlan).toHaveBeenLastCalledWith(expect.objectContaining({ source: "manual", prompt: expectedPrompt }));
    }
    expect(await screen.findByText(/Video queued/i)).toBeInTheDocument();
  });

  it.each([
    ["seed", "Video seed", "99", { seed: 99 }],
    ["adapter", "Video adapter", "adapter.video.simulation", { adapter: "adapter.video.simulation" }],
  ] as const)("creates a new manual payload when the displayed prompt is unchanged but %s changes", async (_label, controlLabel, value, expectedPayload) => {
    const user = userEvent.setup();
    const client = createFakeVideoApiClient();
    const createNaturalPlan = vi.spyOn(client, "createNaturalPlan");
    const createManualPlan = vi.spyOn(client, "createManualPlan");
    const reusePlan = vi.spyOn(client, "reusePlan");
    const previewPlan = vi.spyOn(client, "previewPlan");
    const confirmApplication = vi.spyOn(client, "confirmApplication");
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    render(<VideoWorkspace apiClient={client} allowSimulation consolidatedPrimary primaryGenerateRef={primaryGenerateRef} />);

    const instruction = await screen.findByRole("textbox", { name: "Natural-language video request" });
    await user.clear(instruction);
    await user.type(instruction, "Create a quiet camera move through the room.");
    await user.click(await screen.findByRole("button", { name: "Update final prompt" }));
    await waitFor(() => expect(createNaturalPlan).toHaveBeenCalledTimes(1));
    expect(await screen.findByText(/Assistant updated the final prompt/i)).toBeInTheDocument();
    const finalPrompt = screen.getByRole("textbox", { name: "Final video prompt" }) as HTMLTextAreaElement;
    const displayedPrompt = finalPrompt.value;
    createManualPlan.mockClear();

    const control = screen.getByLabelText(controlLabel);
    if (controlLabel === "Video adapter") await user.selectOptions(control, value);
    else { await user.clear(control); await user.type(control, value); }
    expect(control).toHaveValue(controlLabel === "Video adapter" ? value : Number(value));
    expect(finalPrompt).toHaveValue(displayedPrompt);

    await invokePrimaryGenerate(primaryGenerateRef);
    await waitFor(() => expect(confirmApplication).toHaveBeenCalledTimes(1));
    expect(createNaturalPlan).toHaveBeenCalledTimes(1);
    expect(reusePlan).not.toHaveBeenCalled();
    expect(createManualPlan).toHaveBeenCalledTimes(1);
    if ("seed" in expectedPayload) {
      expect(createManualPlan).toHaveBeenLastCalledWith(expect.objectContaining({ source: "manual", prompt: displayedPrompt, settings: expect.objectContaining({ seed: expectedPayload.seed }) }));
    } else {
      expect(createManualPlan).toHaveBeenLastCalledWith(expect.objectContaining({ source: "manual", prompt: displayedPrompt, adapter: expectedPayload.adapter }));
    }
    const manualPlanId = previewPlan.mock.calls.at(-1)?.[0] as string;
    const manualPlan = await client.getPlan(manualPlanId);
    expect(manualPlan.source).toBe("manual");
    expect(manualPlan.prompt).toBe(displayedPrompt);
    if ("seed" in expectedPayload) expect(manualPlan.settings.seed).toBe(expectedPayload.seed);
    expect(previewPlan).toHaveBeenCalledWith(manualPlan.id, { expectedPlanChecksum: manualPlan.planChecksum });
    expect(await screen.findByText(/Video queued/i)).toBeInTheDocument();
  });

  it("returns a pending Promise from the Primary Generate ref until queue completion", async () => {
    const client = createFakeVideoApiClient();
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const originalConfirmApplication = client.confirmApplication.bind(client);
    const confirmApplication = vi.spyOn(client, "confirmApplication");
    let releaseConfirmation!: () => void;
    const confirmationGate = new Promise<void>((resolve) => { releaseConfirmation = resolve; });
    confirmApplication.mockImplementation(async (...args) => {
      await confirmationGate;
      return originalConfirmApplication(...args);
    });
    render(<VideoWorkspace apiClient={client} allowSimulation consolidatedPrimary currentPrompt="Prompt for the queued video" primaryGenerateRef={primaryGenerateRef} />);

    await waitFor(() => expect(primaryGenerateRef.current).toBeTypeOf("function"));
    let pending!: void | Promise<void>;
    await act(async () => { pending = primaryGenerateRef.current?.(); });
    expect(pending).toBeInstanceOf(Promise);
    await waitFor(() => expect(confirmApplication).toHaveBeenCalledTimes(1));
    let settled = false;
    void (pending as Promise<void>).then(() => { settled = true; });
    await Promise.resolve();
    expect(settled).toBe(false);

    releaseConfirmation();
    await act(async () => { await pending; });
    expect(settled).toBe(true);
    expect(await screen.findByText(/Video queued/i)).toBeInTheDocument();
  });

  it("labels restored and polled jobs with their update origins", async () => {
    const initial = runningJob();
    const completed = runningJob({ status: "succeeded", progress: 100, updatedAt: "2026-08-28T00:00:02Z" });
    const client = clientWithJobs([initial]);
    client.getJob = vi.fn(async () => completed);
    const changes: Array<{ id: string | undefined; origin: string }> = [];

    render(<VideoWorkspace apiClient={client} allowSimulation onJobChange={(job, meta) => changes.push({ id: job?.id, origin: meta.origin })} />);

    await waitFor(() => expect(changes).toContainEqual({ id: initial.id, origin: "restore" }));
    await waitFor(() => expect(changes).toContainEqual({ id: completed.id, origin: "poll" }), { timeout: 2500 });
    expect(client.getJob).toHaveBeenCalledWith(initial.id);
  });

  it("reports a local history retry as an explicit retry Run event", async () => {
    const user = userEvent.setup();
    const failed = runningJob({ id: "vjob_retry_source", status: "failed", progress: 100 });
    const retried = runningJob({ id: "vjob_retry_new", status: "queued", progress: 0 });
    const client = clientWithJobs([failed]);
    client.retryJob = vi.fn(async () => retried);
    const changes: Array<{ id: string | undefined; origin: string }> = [];

    render(<VideoWorkspace apiClient={client} allowSimulation onJobChange={(job, meta) => changes.push({ id: job?.id, origin: meta.origin })} />);
    await user.click(await screen.findByRole("button", { name: /Open history/i }));
    await user.click(await screen.findByRole("button", { name: "Retry" }));

    await waitFor(() => expect(client.retryJob).toHaveBeenCalledWith(failed.id));
    expect(changes).toContainEqual({ id: retried.id, origin: "retry" });
  });

  it("keeps the current typed Prompt when a later natural instruction is prepared", async () => {
    const user = userEvent.setup();
    const client = createFakeVideoApiClient();
    const createNaturalPlan = vi.spyOn(client, "createNaturalPlan");
    const reusePlan = vi.spyOn(client, "reusePlan");
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    render(<VideoWorkspace apiClient={client} allowSimulation primaryGenerateRef={primaryGenerateRef} />);
    await invokePrimaryGenerate(primaryGenerateRef);
    expect(await screen.findByText(/Natural-language video plan ready/i)).toBeInTheDocument();
    const request = screen.getByRole("textbox", { name: "Natural-language video request" });
    await user.clear(request);
    await user.type(request, "Fix only the camera framing and preserve the current scene.");
    await invokePrimaryGenerate(primaryGenerateRef);
    await waitFor(() => expect(reusePlan).toHaveBeenCalledTimes(1));
    expect(createNaturalPlan).toHaveBeenCalledTimes(1);
    expect(reusePlan.mock.calls[0][1].naturalRequest).toContain("camera framing");
  });

  it("keeps natural and manual paths, typed reference roles, preview/edit/apply, and fake evidence explicit", async () => {
    const user = userEvent.setup();
    const changes: Array<{ id: string | undefined; origin: string }> = [];
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    render(<VideoWorkspace apiClient={createFakeVideoApiClient()} assets={assets} allowSimulation primaryGenerateRef={primaryGenerateRef} onJobChange={(job, meta) => changes.push({ id: job?.id, origin: meta.origin })} />);
    expect(await screen.findByRole("heading", { name: "Motion, with a plan." })).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent(/fake capabilities/i);
    expect(screen.getByLabelText("Video input mode")).toHaveTextContent("T2V");
    await user.selectOptions(await screen.findByRole("combobox", { name: "Reference picture asset" }), "ast_picture");
    expect(screen.getByLabelText("Video input mode")).toHaveTextContent("I2V");
    await user.selectOptions(await screen.findByRole("combobox", { name: "Reference video asset" }), "ast_video");
    expect(screen.getByLabelText("Video input mode")).toHaveTextContent("V2V");
    await invokePrimaryGenerate(primaryGenerateRef);
    expect(await screen.findByText(/Natural-language video plan ready/i)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Preview prompt/i }));
    expect(await screen.findByText(/Preview validated/i)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Edit prompt/i }));
    const preview = screen.getByRole("textbox", { name: "Editable video prompt preview" });
    await user.clear(preview);
    await user.type(preview, "Edited camera movement with a gentle pan");
    await user.click(screen.getByRole("button", { name: /Save edited plan/i }));
    expect(await screen.findByText(/Edited prompt saved/i)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Preview prompt/i }));
    await user.click(screen.getByRole("button", { name: /Apply workflow proposal/i }));
    expect(screen.getByRole("button", { name: /Confirm & Queue/i })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Confirm & Queue/i }));
    expect(await screen.findByText(/Confirmed; shared video Run/i)).toBeInTheDocument();
    expect(changes.filter((change) => change.origin === "user-start")).toHaveLength(1);
    expect(changes.filter((change) => change.origin === "user-start")[0]?.id).toBeTruthy();
    await user.click(screen.getByRole("button", { name: /Open history/i }));
    await waitFor(() => expect(screen.getAllByText(/Video output · simulation/i).length).toBeGreaterThan(0));
    expect(screen.queryByText(/ast_picture/)).not.toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: /Manual Video/i }));
    const manualPrompt = screen.getByRole("textbox", { name: "Manual video prompt" });
    await user.clear(manualPrompt);
    await user.type(manualPrompt, "Manual no-LLM orbit around the subject");
    await invokePrimaryGenerate(primaryGenerateRef);
    expect(await screen.findByText(/Manual video plan ready/i)).toBeInTheDocument();
  });

  it("loads authenticated video content and poster through blob URLs for latest output and history", async () => {
    const createObjectURL = vi.fn((blob: Blob) => `blob:protected-${blob.type}-${createObjectURL.mock.calls.length}`);
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL, revokeObjectURL }));
    const loader = vi.fn(async (route: string) => new Blob([route], { type: route.endsWith("/poster") ? "image/png" : "video/mp4" }));
    const view = render(<VideoWorkspace apiClient={clientWithJobs([succeededJob()])} loadAssetMedia={loader} />);

    const latest = await screen.findByLabelText("Latest generated video");
    expect(latest).toHaveAttribute("src", "blob:protected-video/mp4-1");
    expect(latest).toHaveAttribute("poster", "blob:protected-image/png-2");
    expect(loader).toHaveBeenNthCalledWith(1, "/api/v1/assets/ast_video_output/content");
    expect(loader).toHaveBeenNthCalledWith(2, "/api/v1/assets/ast_video_output/poster");

    await userEvent.setup().click(screen.getByRole("button", { name: /Open history/i }));
    const historyVideo = await screen.findByLabelText("Generated video output");
    expect(historyVideo).toHaveAttribute("src", "blob:protected-video/mp4-3");
    expect(historyVideo).toHaveAttribute("poster", "blob:protected-image/png-4");
    view.unmount();
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:protected-video/mp4-1");
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:protected-image/png-2");
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:protected-video/mp4-3");
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:protected-image/png-4");
    vi.unstubAllGlobals();
  });

  it("shows a retry affordance when protected media fails and recovers on retry", async () => {
    const createObjectURL = vi.fn(() => "blob:recovered-video");
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL, revokeObjectURL }));
    const loader = vi.fn(async () => {
      if (loader.mock.calls.length === 1) throw new Error("expired session");
      return new Blob(["media"], { type: "video/mp4" });
    });
    render(<VideoWorkspace apiClient={clientWithJobs([succeededJob()])} loadAssetMedia={loader} />);
    expect(await screen.findByRole("button", { name: "Retry media" })).toBeInTheDocument();
    await userEvent.setup().click(screen.getByRole("button", { name: "Retry media" }));
    await waitFor(() => expect(screen.getByLabelText("Latest generated video")).toHaveAttribute("src", expect.stringMatching(/^blob:/)));
    expect(loader).toHaveBeenCalledTimes(4);
    expect(createObjectURL).toHaveBeenCalledTimes(2);
    vi.unstubAllGlobals();
  });

  it("revokes the previous lineage blobs before displaying a replacement output", async () => {
    let serial = 0;
    const createObjectURL = vi.fn(() => `blob:lineage-${++serial}`);
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL, revokeObjectURL }));
    const loader = vi.fn(async (route: string) => new Blob([route], { type: route.endsWith("/poster") ? "image/png" : "video/mp4" }));
    const oldClient = clientWithJobs([succeededJob({ id: "vjob_old_lineage", label: "Old lineage output" })]);
    const nextClient = clientWithJobs([succeededJob({ id: "vjob_new_lineage", label: "New lineage output" })]);
    const view = render(<VideoWorkspace apiClient={oldClient} loadAssetMedia={loader} />);
    await waitFor(() => expect(screen.getByLabelText("Latest generated video")).toHaveAttribute("src", "blob:lineage-1"));
    view.rerender(<VideoWorkspace apiClient={nextClient} loadAssetMedia={loader} />);
    await waitFor(() => expect(screen.getByLabelText("Latest generated video")).toHaveAttribute("src", "blob:lineage-3"));
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:lineage-1");
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:lineage-2");
    view.unmount();
    vi.unstubAllGlobals();
  });

  it("keeps mixed protected/direct content and poster routes correctly named", async () => {
    const createObjectURL = vi.fn((blob: Blob) => `blob:mixed-${blob.type}`);
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL, revokeObjectURL }));
    const loader = vi.fn(async (route: string) => new Blob([route], { type: route.endsWith("/poster") ? "image/png" : "video/mp4" }));
    const directContent = succeededJob({ output: { ...succeededJob().output!, assetRoute: "/simulation/video.mp4" } });
    const directPoster = succeededJob({ output: { ...succeededJob().output!, posterRoute: "/simulation/poster.jpg" } });
    const first = render(<VideoWorkspace apiClient={clientWithJobs([directContent])} loadAssetMedia={loader} />);
    expect(await screen.findByLabelText("Latest generated video")).toHaveAttribute("src", "/simulation/video.mp4");
    expect(screen.getByLabelText("Latest generated video")).toHaveAttribute("poster", "blob:mixed-image/png");
    expect(loader).toHaveBeenCalledWith("/api/v1/assets/ast_video_output/poster");
    first.unmount();
    render(<VideoWorkspace apiClient={clientWithJobs([directPoster])} loadAssetMedia={loader} />);
    expect(await screen.findByLabelText("Latest generated video")).toHaveAttribute("poster", "/simulation/poster.jpg");
    expect(screen.getByLabelText("Latest generated video")).toHaveAttribute("src", "blob:mixed-video/mp4");
    vi.unstubAllGlobals();
  });

  it("keeps simulation/direct media URLs native and never sends them to the protected loader", async () => {
    const job = succeededJob({ output: { ...succeededJob().output!, assetRoute: "/simulation/video.mp4", posterRoute: "/simulation/poster.jpg" } });
    const loader = vi.fn();
    render(<VideoWorkspace apiClient={clientWithJobs([job])} loadAssetMedia={loader} />);
    const latest = await screen.findByLabelText("Latest generated video");
    expect(latest).toHaveAttribute("src", "/simulation/video.mp4");
    expect(latest).toHaveAttribute("poster", "/simulation/poster.jpg");
    expect(loader).not.toHaveBeenCalled();
  });

  it("media-first keeps Final video prompt and the plan ref without inventing Negative Prompt", async () => {
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    render(<VideoWorkspace apiClient={createFakeVideoApiClient()} allowSimulation consolidatedPrimary mediaFirst currentPrompt="Cinematic drift" primaryGenerateRef={primaryGenerateRef} />);
    expect(await screen.findByRole("textbox", { name: "Final video prompt" })).toHaveValue("Cinematic drift");
    expect(screen.queryByLabelText("Negative prompt")).not.toBeInTheDocument();
    expect(screen.queryByRole("textbox", { name: /negative prompt/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Generate" })).not.toBeInTheDocument();
    await waitFor(() => expect(primaryGenerateRef.current).toBeTypeOf("function"));
  });

  it("projects the same readiness gate as the shell Generate action", async () => {
    const states: Array<{ ready: boolean; reason?: string }> = [];
    render(<VideoWorkspace apiClient={createFakeVideoApiClient()} allowSimulation consolidatedPrimary currentPrompt="A cinematic prompt" onPrimaryGenerateStateChange={(state) => states.push(state)} />);
    await waitFor(() => expect(states.at(-1)).toEqual(expect.objectContaining({ ready: true, reason: undefined })));
  });

  it("projects an unready reason for the shell Generate action", async () => {
    const states: Array<{ ready: boolean; reason?: string }> = [];
    render(<VideoWorkspace apiClient={createFakeVideoApiClient()} allowSimulation consolidatedPrimary onPrimaryGenerateStateChange={(state) => states.push(state)} />);
    await waitFor(() => expect(states.at(-1)).toEqual(expect.objectContaining({ ready: false, reason: "Enter a video prompt before generating." })));
  });

  it("keeps Model, Inputs, Settings, and Advanced as distinct inspector panels", async () => {
    const user = userEvent.setup();
    render(<VideoWorkspace apiClient={createFakeVideoApiClient()} allowSimulation consolidatedPrimary mediaFirst currentPrompt="Cinematic drift" />);
    expect(await screen.findByRole("combobox", { name: "Video profile" })).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Video workflow" })).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Video model" })).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Video adapter" })).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Video pipeline preset" })).toBeInTheDocument();
    expect(screen.queryByLabelText("Video duration")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("First frame asset")).not.toBeInTheDocument();
    expect(screen.queryByText("STAGE SETTINGS")).not.toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: "Settings" }));
    expect(screen.getByLabelText("Video duration")).toBeInTheDocument();
    expect(screen.getByLabelText("Video FPS")).toBeInTheDocument();
    expect(screen.getByLabelText("Video codec")).toBeInTheDocument();
    expect(screen.getByLabelText("Video variation")).toBeInTheDocument();
    expect(screen.getByLabelText("Video strength")).toBeInTheDocument();
    expect(screen.getByLabelText("Video denoise")).toBeInTheDocument();
    expect(screen.getByLabelText("Video seed")).toBeInTheDocument();
    expect(screen.queryByRole("combobox", { name: "Video profile" })).not.toBeInTheDocument();
    expect(screen.queryByText("STAGE SETTINGS")).not.toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: "Advanced" }));
    expect(screen.getByText("STAGE SETTINGS")).toBeInTheDocument();
    expect(screen.getByLabelText("Motion Variation")).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Video prompt provider" })).toBeInTheDocument();
    expect(screen.queryByLabelText("Video duration")).not.toBeInTheDocument();
    expect(screen.queryByRole("combobox", { name: "Video profile" })).not.toBeInTheDocument();
  });

  it("shows a capability-derived Advanced empty state when no stages exist", async () => {
    const user = userEvent.setup();
    const client = createFakeVideoApiClient();
    const getCapabilities = client.getCapabilities.bind(client);
    const listProfiles = client.listProfiles.bind(client);
    client.getCapabilities = async () => {
      const caps = await getCapabilities();
      return { ...caps, stages: [] };
    };
    client.listProfiles = async () => {
      const profiles = await listProfiles();
      return profiles.map((profile) => ({ ...profile, stages: [] }));
    };
    render(<VideoWorkspace apiClient={client} allowSimulation consolidatedPrimary mediaFirst currentPrompt="Cinematic drift" />);
    await user.click(await screen.findByRole("tab", { name: "Advanced" }));
    expect(screen.getByText("This workflow does not expose advanced stage controls.")).toBeInTheDocument();
    expect(screen.queryByText("STAGE SETTINGS")).not.toBeInTheDocument();
  });

  it("keeps Inputs functional for declared first frame, last frame, and references", async () => {
    const user = userEvent.setup();
    render(<VideoWorkspace apiClient={createFakeVideoApiClient()} assets={assets} allowSimulation consolidatedPrimary mediaFirst currentPrompt="Cinematic drift" />);
    await user.click(await screen.findByRole("tab", { name: "Inputs" }));
    const firstFrame = screen.getByRole("combobox", { name: "First frame asset" });
    await user.selectOptions(firstFrame, "ast_picture");
    expect(firstFrame).toHaveValue("ast_picture");
    expect(screen.getByRole("combobox", { name: "Last frame asset" })).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Reference picture asset" })).toBeInTheDocument();
    expect(screen.getByText("I2V")).toBeInTheDocument();
    expect(screen.queryByRole("combobox", { name: "Video profile" })).not.toBeInTheDocument();
  });

  it("moves inspector tabs with arrow keys and does not leak plan, activity, or output", async () => {
    const user = userEvent.setup();
    render(<VideoWorkspace apiClient={clientWithJobs([succeededJob()])} allowSimulation consolidatedPrimary mediaFirst currentPrompt="Cinematic drift" />);
    const modelTab = await screen.findByRole("tab", { name: "Model" });
    modelTab.focus();
    await user.keyboard("{ArrowRight}");
    expect(screen.getByRole("tab", { name: "Inputs" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("combobox", { name: "First frame asset" })).toBeInTheDocument();
    expect(screen.queryByText("Video Activity")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Video generation details")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Latest generated video")).not.toBeInTheDocument();
    expect(screen.queryByText("OUTPUT / PROVENANCE")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Negative prompt")).not.toBeInTheDocument();
  });
});


describe("VideoWorkspace remote Prompt LLM", () => {
  it("treats configured DeepInfra as selectable prompt planning without weakening workflow verification", async () => {
    const user = userEvent.setup();
    const client = createFakeVideoApiClient();
    const base = await client.getCapabilities();
    client.getCapabilities = vi.fn(async () => ({
      ...base,
      capabilities: [
        ...base.capabilities,
        {
          key: "llp_deepinfra_cloud",
          label: "DeepInfra",
          enabled: true,
          verification: "configured" as const,
          configured: true,
          available: true,
          status: "configured",
          providerId: "llp_deepinfra_cloud",
          requiresExternalEgress: true,
          supportsCostBudget: true,
          defaultMaxCostMicros: 10_000,
        },
      ],
      models: [
        ...base.models,
        {
          value: "lmd_deepseek_v4_flash_0731",
          label: "DeepSeek V4 Flash 0731",
          enabled: true,
          verification: "configured" as const,
          configured: true,
          available: true,
          status: "configured",
          provider: "llp_deepinfra_cloud",
          requiresExternalEgress: true,
          supportsCostBudget: true,
          defaultMaxCostMicros: 10_000,
        },
      ],
    }));
    const createNaturalPlan = vi.spyOn(client, "createNaturalPlan");

    render(<VideoWorkspace apiClient={client} allowSimulation consolidatedPrimary />);

    const provider = await screen.findByRole("combobox", { name: "Video prompt provider" });
    await user.selectOptions(provider, "llp_deepinfra_cloud");
    const model = screen.getByRole("combobox", { name: "Video prompt LLM" });
    expect(model).toHaveValue("lmd_deepseek_v4_flash_0731");
    expect(screen.getByRole("option", { name: /DeepSeek V4 Flash 0731 · configured/i })).toBeEnabled();

    const instruction = screen.getByRole("textbox", { name: "Natural-language video request" });
    await user.clear(instruction);
    await user.type(instruction, "Slow dolly left while preserving the subject.");
    const update = screen.getByRole("button", { name: "Update final prompt" });
    expect(update).toBeDisabled();

    await user.click(screen.getByRole("checkbox", { name: /configured remote provider/i }));
    expect(update).toBeEnabled();
    await user.click(update);

    await waitFor(() => expect(createNaturalPlan).toHaveBeenCalledTimes(1));
    expect(createNaturalPlan).toHaveBeenCalledWith(expect.objectContaining({
      provider: "llp_deepinfra_cloud",
      model: "lmd_deepseek_v4_flash_0731",
      externalEgressApproved: true,
      maxCostMicros: 10_000,
    }));
    expect(await screen.findByText(/Assistant updated the final prompt/i)).toBeInTheDocument();
  });
});
