import { useState } from "react";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { LLMWorkspace } from "./LLMWorkspace";
import { createFakeLLMApiClient } from "./api/llmClient";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import { createFakeVideoApiClient } from "./api/videoClient";
import { createFakeCreationArtifactsApiClient } from "./api/creationArtifactsClient";
import type { CreationArtifact } from "./api/creationArtifactsClient";
import type { VideoSaveTransitionReceipt } from "./VideoWorkspace";
import { defaultPatterns } from "./CoreImage";

function imageArtifact(): CreationArtifact {
  return {
    id: "pdr_media_first_image",
    media: "image",
    label: "Image draft",
    prompt: "A lantern in rain",
    status: "edited",
    revisionId: "prv_media_first_image",
    revisionChecksum: "a".repeat(64),
    revision: 1,
    references: [],
    settings: {},
    outputIds: [],
    outputCount: 0,
    createdAt: "2026-09-01T00:00:00Z",
    updatedAt: "2026-09-01T00:00:00Z",
  };
}

describe("LLMWorkspace media-first Create", () => {
  it("renders the media-first Image shell without the large Current Creation generate card", async () => {
    render(
      <LLMWorkspace
        apiClient={createFakeLLMApiClient()}
        imageGenerationApiClient={createFakeImageGenerationApiClient()}
        identityPack={undefined}
        patterns={defaultPatterns()}
        renderProfiles={[]}
        prompt="A lantern in rain"
        setPrompt={vi.fn()}
        onManualGenerate={vi.fn(async () => undefined)}
        onOpenLibrary={vi.fn()}
        onOpenGallery={vi.fn()}
        allowSimulation
      />,
    );

    expect(await screen.findByRole("combobox", { name: /^(画像モデル|Image Model)$/ })).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("A lantern in rain");
    expect(screen.getByLabelText("Generated media stage")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Fit" })).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Current Creation" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Generate" })).toBeInTheDocument();
  });

  it("creates a separate Video draft from the visible prompt and queues once without modifying the Image", async () => {
    const user = userEvent.setup(); const creation = createFakeCreationArtifactsApiClient(); const video = createFakeVideoApiClient();
    const create = vi.spyOn(creation, "create"); const manual = vi.spyOn(video, "createManualPlan");
    const source = imageArtifact();
    function Harness() {
      const [artifact, setArtifact] = useState(source);
      return <LLMWorkspace apiClient={createFakeLLMApiClient()} videoApiClient={video} creationArtifactsApiClient={creation} creationArtifacts={[artifact]} activeCreationArtifact={artifact} onCreationArtifactSelect={setArtifact} subtab="video" createSurface="video-generate" prompt="A slow camera pan" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} patterns={defaultPatterns()} renderProfiles={[]} allowSimulation />;
    }
    render(<Harness />);
    const generate = await screen.findByRole("button", { name: "Generate" });
    await waitFor(() => expect(generate).toBeEnabled());
    await user.click(generate);
    await waitFor(() => expect(manual).toHaveBeenCalledTimes(1));
    expect(create).toHaveBeenCalledTimes(1);
    expect(create.mock.calls[0][0]).toEqual(expect.objectContaining({ media: "video", prompt: "A slow camera pan" }));
    expect(source.media).toBe("image"); expect(source.prompt).toBe("A lantern in rain");
  });

  it("does not select or queue a late-created draft after the workspace unmounts", async () => {
    const user = userEvent.setup(); const creation = createFakeCreationArtifactsApiClient(); const video = createFakeVideoApiClient(); const select = vi.fn(); const manual = vi.spyOn(video, "createManualPlan");
    let resolve!: (artifact: CreationArtifact) => void;
    const create = vi.spyOn(creation, "create").mockImplementation(() => new Promise(done => { resolve = done; }));
    const view = render(<LLMWorkspace apiClient={createFakeLLMApiClient()} videoApiClient={video} creationArtifactsApiClient={creation} activeCreationArtifact={imageArtifact()} onCreationArtifactSelect={select} subtab="video" createSurface="video-generate" prompt="A slow pan" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} patterns={defaultPatterns()} renderProfiles={[]} allowSimulation />);
    const generate = await screen.findByRole("button", { name: "Generate" }); await waitFor(() => expect(generate).toBeEnabled()); await user.click(generate);
    expect(create).toHaveBeenCalledTimes(1); view.unmount();
    await act(async () => { resolve({ ...imageArtifact(), id: "pdr_new_video", media: "video" }); });
    expect(select).not.toHaveBeenCalled(); expect(manual).not.toHaveBeenCalled();
  });

  it("keeps a single Generate on Project Video and still focuses the final prompt from Edit", async () => {
    const artifact: CreationArtifact = {
      ...imageArtifact(),
      id: "pdr_media_first_video",
      media: "video",
      label: "Video draft",
      prompt: "A slow dolly",
      revisionId: "prv_media_first_video",
    };
    render(
      <LLMWorkspace
        apiClient={createFakeLLMApiClient()}
        videoApiClient={createFakeVideoApiClient()}
        creationArtifactsApiClient={createFakeCreationArtifactsApiClient()}
        creationArtifacts={[artifact]}
        activeCreationArtifact={artifact}
        subtab="video"
        createSurface="video-generate"
        prompt={artifact.prompt ?? ""}
        setPrompt={vi.fn()}
        onManualGenerate={vi.fn(async () => undefined)}
        onOpenLibrary={vi.fn()}
        onOpenGallery={vi.fn()}
        patterns={defaultPatterns()}
        renderProfiles={[]}
        allowSimulation
      />,
    );

    expect(await screen.findByRole("textbox", { name: "Final video prompt" })).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "Generate" })).toHaveLength(1);
    expect(screen.getByRole("button", { name: "Generate" })).toHaveAttribute("data-studio-shortcut-action", "generate");
    expect(screen.queryByLabelText("Current Creative Prompt")).not.toBeInTheDocument();
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Creation / Save / Rename" }));
    await user.click(screen.getByRole("button", { name: "Edit" }));
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Final video prompt" })).toHaveFocus());
  });

  it("shows Ready on Project Video when Generate is enabled", async () => {
    const artifact: CreationArtifact = {
      ...imageArtifact(),
      id: "pdr_media_first_video_ready",
      media: "video",
      label: "Video draft",
      prompt: "A slow dolly",
      revisionId: "prv_media_first_video_ready",
    };
    render(
      <LLMWorkspace
        apiClient={createFakeLLMApiClient()}
        videoApiClient={createFakeVideoApiClient()}
        creationArtifactsApiClient={createFakeCreationArtifactsApiClient()}
        creationArtifacts={[artifact]}
        activeCreationArtifact={artifact}
        subtab="video"
        createSurface="video-generate"
        prompt={artifact.prompt ?? ""}
        setPrompt={vi.fn()}
        onManualGenerate={vi.fn(async () => undefined)}
        onOpenLibrary={vi.fn()}
        onOpenGallery={vi.fn()}
        patterns={defaultPatterns()}
        renderProfiles={[]}
        allowSimulation
      />,
    );

    const generate = await screen.findByRole("button", { name: "Generate" });
    await waitFor(() => expect(generate).toBeEnabled());
    expect(within(document.querySelector(".media-create-chrome-actions") as HTMLElement).getByText("Ready")).toBeInTheDocument();
    expect(screen.queryByText("Enter a video prompt before generating.")).not.toBeInTheDocument();
  });

  it("does not save when the hydrated Video snapshot only differs by omitted optional nulls", async () => {
    const user = userEvent.setup();
    const video = createFakeVideoApiClient();
    const manual = vi.spyOn(video, "createManualPlan");
    const save = vi.fn(async (current: CreationArtifact) => current);
    const artifact: CreationArtifact = {
      ...imageArtifact(),
      id: "pdr_media_first_video_canonical_snapshot",
      media: "video",
      label: "Video draft",
      prompt: "A slow dolly",
      revisionId: "prv_media_first_video_canonical_snapshot",
      settings: {
        workflow: "workflow.video.general",
        workflow_version: "",
        render_profile: "profile.video.simulation",
        generation_model: "model.video.simulation",
        adapter: "",
        durationMs: 5000,
        fps: 24,
        width: 1280,
        height: 720,
        codec: "h264",
        audio: false,
        audioCodec: "aac",
        sampleRateHz: 48000,
        channels: 2,
        posterEnabled: true,
        seed: 42,
        variation: 0.2,
        strength: 0.65,
        denoise: 0.35,
        stageValues: {},
        preset: "",
        provider: "llp_fake_video_00000001",
        provider_id: "llp_fake_video_00000001",
        model_id: "lmd_fake_video_00000001",
        external_egress_approved: false,
      },
    };
    render(
      <LLMWorkspace
        apiClient={createFakeLLMApiClient()}
        videoApiClient={video}
        creationArtifactsApiClient={createFakeCreationArtifactsApiClient()}
        creationArtifacts={[artifact]}
        activeCreationArtifact={artifact}
        onCreationArtifactSave={save}
        subtab="video"
        createSurface="video-generate"
        prompt={artifact.prompt ?? ""}
        setPrompt={vi.fn()}
        onManualGenerate={vi.fn(async () => undefined)}
        onOpenLibrary={vi.fn()}
        onOpenGallery={vi.fn()}
        patterns={defaultPatterns()}
        renderProfiles={[]}
        allowSimulation
      />,
    );

    const generate = await screen.findByRole("button", { name: "Generate" });
    await waitFor(() => expect(generate).toBeEnabled());
    await user.click(generate);
    await waitFor(() => expect(manual).toHaveBeenCalledTimes(1));
    expect(save).not.toHaveBeenCalled();
  });

  it("CAS-saves a cleared Seed as semantic null and keeps it across the saved revision hydrate", async () => {
    const user = userEvent.setup();
    const creation = createFakeCreationArtifactsApiClient();
    const video = createFakeVideoApiClient();
    const manual = vi.spyOn(video, "createManualPlan");
    const source: CreationArtifact = {
      ...imageArtifact(),
      id: "pdr_media_first_video_seed_null",
      media: "video",
      label: "Video draft",
      prompt: "Seed clear scene",
      revisionId: "prv_video_seed_null_old",
      revisionChecksum: "a".repeat(64),
      settings: {
        workflow: "workflow.video.general",
        workflow_version: "",
        render_profile: "profile.video.simulation",
        generation_model: "model.video.simulation",
        adapter: "",
        durationMs: 5000,
        fps: 24,
        width: 1280,
        height: 720,
        codec: "h264",
        audio: false,
        audioCodec: "aac",
        sampleRateHz: 48000,
        channels: 2,
        posterEnabled: true,
        seed: 42,
        variation: 0.2,
        strength: 0.65,
        denoise: 0.35,
        stageValues: {},
        preset: "",
        provider: "llp_fake_video_00000001",
      },
    };
    let setArtifact!: (artifact: CreationArtifact) => void;
    let setRestoreEpoch!: (update: (value: number) => number) => void;
    let setTransition!: (value: VideoSaveTransitionReceipt) => void;
    const save = vi.fn(async (current: CreationArtifact, nextPrompt: string, state?: { settings?: Record<string, unknown> }) => {
      const saved = { ...current, prompt: nextPrompt, revisionId: "prv_video_seed_null_new", revisionChecksum: "b".repeat(64), revision: current.revision + 1, settings: { ...current.settings, ...(state?.settings ?? {}) }, updatedAt: "2026-09-01T00:00:05Z" };
      setArtifact(saved);
      setRestoreEpoch((value) => value + 1);
      setTransition({ artifactId: saved.id, previousRevisionId: current.revisionId, previousRevisionChecksum: current.revisionChecksum, nextRevisionId: saved.revisionId, nextRevisionChecksum: saved.revisionChecksum, expectedRestoreEpoch: 1, expectedRestoreKey: `${saved.id}:${saved.revisionId}:${saved.revisionChecksum}:1` });
      return saved;
    });
    function Harness() {
      const [artifact, updateArtifact] = useState(source);
      const [restoreEpoch, updateRestoreEpoch] = useState(0);
      const [transition, updateTransition] = useState<VideoSaveTransitionReceipt>();
      setArtifact = updateArtifact;
      setRestoreEpoch = updateRestoreEpoch;
      setTransition = updateTransition;
      return <LLMWorkspace apiClient={createFakeLLMApiClient()} videoApiClient={video} creationArtifactsApiClient={creation} creationArtifacts={[artifact]} activeCreationArtifact={artifact} onCreationArtifactSave={save} creationArtifactRestoreEpoch={restoreEpoch} creationArtifactSaveTransition={transition} subtab="video" createSurface="video-generate" prompt={artifact.prompt ?? ""} setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} patterns={defaultPatterns()} renderProfiles={[]} allowSimulation />;
    }
    render(<Harness />);
    await user.click(await screen.findByRole("tab", { name: /^(設定|Settings)$/ }));
    const seed = await screen.findByLabelText("Video seed");
    const generate = await screen.findByRole("button", { name: "Generate" });
    await waitFor(() => expect(generate).toBeEnabled());
    expect(seed).toHaveValue(42);
    await user.clear(seed);
    expect(seed).toHaveValue(null);
    await user.click(generate);
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    expect(save.mock.calls[0]?.[2]?.settings?.seed).toBeNull();
    await waitFor(() => expect(manual).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    expect(save).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(manual).toHaveBeenCalledTimes(2));
    expect(save).toHaveBeenCalledTimes(1);
    expect(screen.getByLabelText("Video seed")).toHaveValue(null);
  });

  it("runs one saved revision after a fast plan rejection, retries explicitly, and saves an intentional prompt edit", async () => {
    const user = userEvent.setup();
    const creation = createFakeCreationArtifactsApiClient();
    const video = createFakeVideoApiClient();
    const manual = vi.spyOn(video, "createManualPlan");
    const source: CreationArtifact = {
      ...imageArtifact(),
      id: "pdr_media_first_video_fast_rejection",
      media: "video",
      label: "Video draft",
      prompt: "Old video prompt",
      revisionId: "prv_video_fast_rejection_old",
      revisionChecksum: "a".repeat(64),
      settings: { workflow: "workflow.video.general", render_profile: "profile.video.simulation", generation_model: "model.video.simulation" },
    };
    let releaseSave!: () => void;
    const saveGate = new Promise<void>((resolve) => { releaseSave = resolve; });
    let firstSave = true;
    let setArtifact!: (artifact: CreationArtifact) => void;
    let setRestoreEpoch!: (update: (value: number) => number) => void;
    let setTransition!: (value: VideoSaveTransitionReceipt) => void;
    let setPrompt!: (value: string) => void;
    const save = vi.fn(async (current: CreationArtifact, nextPrompt: string, state?: { settings?: Record<string, unknown> }) => {
      const saveNumber = save.mock.calls.length;
      if (firstSave) { firstSave = false; await saveGate; }
      const suffix = saveNumber === 1 ? "new" : "edited";
      const checksum = saveNumber === 1 ? "b" : "c";
      const saved = { ...current, prompt: nextPrompt, revisionId: `prv_video_fast_rejection_${suffix}`, revisionChecksum: checksum.repeat(64), revision: current.revision + 1, settings: { ...current.settings, ...(state?.settings ?? {}) }, updatedAt: `2026-09-01T00:00:0${saveNumber}Z` };
      setArtifact(saved);
      setRestoreEpoch((value) => value + 1);
      setTransition({ artifactId: saved.id, previousRevisionId: current.revisionId, previousRevisionChecksum: current.revisionChecksum, nextRevisionId: saved.revisionId, nextRevisionChecksum: saved.revisionChecksum, expectedRestoreEpoch: saveNumber, expectedRestoreKey: `${saved.id}:${saved.revisionId}:${saved.revisionChecksum}:${saveNumber}` });
      return saved;
    });
    function Harness() {
      const [artifact, updateArtifact] = useState(source);
      const [restoreEpoch, updateRestoreEpoch] = useState(0);
      const [transition, updateTransition] = useState<VideoSaveTransitionReceipt>();
      const [prompt, updatePrompt] = useState("New video prompt");
      setArtifact = updateArtifact;
      setRestoreEpoch = updateRestoreEpoch;
      setTransition = updateTransition;
      setPrompt = updatePrompt;
      return <LLMWorkspace apiClient={createFakeLLMApiClient()} videoApiClient={video} creationArtifactsApiClient={creation} creationArtifacts={[artifact]} activeCreationArtifact={artifact} onCreationArtifactSave={save} creationArtifactRestoreEpoch={restoreEpoch} creationArtifactSaveTransition={transition} subtab="video" createSurface="video-generate" prompt={prompt} setPrompt={updatePrompt} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} patterns={defaultPatterns()} renderProfiles={[]} allowSimulation />;
    }
    render(<Harness />);
    const generate = await screen.findByRole("button", { name: "Generate" });
    await waitFor(() => expect(generate).toBeEnabled());
    await user.click(generate);
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    manual.mockRejectedValueOnce(new Error("fast plan rejection"));
    releaseSave();
    await waitFor(() => expect(manual).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    await act(async () => { await new Promise<void>((resolve) => setTimeout(resolve, 25)); });
    expect(manual).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(manual).toHaveBeenCalledTimes(2));
    expect(save).toHaveBeenCalledTimes(1);

    act(() => setPrompt("Intentionally edited video prompt"));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(save).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(manual).toHaveBeenCalledTimes(3));
  });

  it("waits for the owner save revision before creating and confirming the Video plan", async () => {
    const user = userEvent.setup();
    const creation = createFakeCreationArtifactsApiClient();
    const video = createFakeVideoApiClient();
    const manual = vi.spyOn(video, "createManualPlan");
    const preview = vi.spyOn(video, "previewPlan");
    const apply = vi.spyOn(video, "applyPreview");
    const confirm = vi.spyOn(video, "confirmApplication");
    const source: CreationArtifact = {
      ...imageArtifact(),
      id: "pdr_media_first_video_save",
      media: "video",
      label: "Video draft",
      prompt: "Old video prompt",
      revisionId: "prv_video_old",
      revisionChecksum: "a".repeat(64),
      settings: { workflow: "workflow.video.general", render_profile: "profile.video.simulation", generation_model: "model.video.simulation" },
    };
    let releaseSave!: () => void;
    const saveGate = new Promise<void>((resolve) => { releaseSave = resolve; });
    const save = vi.fn(async (current: CreationArtifact, nextPrompt: string, state?: { settings?: Record<string, unknown> }) => {
      await saveGate;
      const saved = { ...current, prompt: nextPrompt, revisionId: "prv_video_new", revisionChecksum: "b".repeat(64), revision: current.revision + 1, settings: { ...current.settings, ...(state?.settings ?? {}) }, updatedAt: "2026-09-01T00:00:02Z" };
      setArtifact(saved);
      setRestoreEpoch((value) => value + 1);
      setTransition({ artifactId: saved.id, previousRevisionId: current.revisionId, previousRevisionChecksum: current.revisionChecksum, nextRevisionId: saved.revisionId, nextRevisionChecksum: saved.revisionChecksum, expectedRestoreEpoch: 1, expectedRestoreKey: `${saved.id}:${saved.revisionId}:${saved.revisionChecksum}:1` });
      return saved;
    });
    let setArtifact!: (artifact: CreationArtifact) => void;
    let setRestoreEpoch!: (update: (value: number) => number) => void;
    let setTransition!: (value: VideoSaveTransitionReceipt) => void;
    function Harness() {
      const [artifact, updateArtifact] = useState(source);
      const [restoreEpoch, updateRestoreEpoch] = useState(0);
      const [transition, updateTransition] = useState<VideoSaveTransitionReceipt>();
      setArtifact = updateArtifact;
      setRestoreEpoch = updateRestoreEpoch;
      setTransition = updateTransition;
      return <LLMWorkspace apiClient={createFakeLLMApiClient()} videoApiClient={video} creationArtifactsApiClient={creation} creationArtifacts={[artifact]} activeCreationArtifact={artifact} onCreationArtifactSave={save} creationArtifactRestoreEpoch={restoreEpoch} creationArtifactSaveTransition={transition} subtab="video" createSurface="video-generate" prompt="New video prompt" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} patterns={defaultPatterns()} renderProfiles={[]} allowSimulation />;
    }
    render(<Harness />);
    const generate = await screen.findByRole("button", { name: "Generate" });
    await waitFor(() => expect(generate).toBeEnabled());
    await user.click(generate);
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    expect(manual).not.toHaveBeenCalled();
    releaseSave();
    await waitFor(() => expect(manual).toHaveBeenCalledTimes(1));
    expect(manual.mock.invocationCallOrder[0]).toBeGreaterThan(save.mock.invocationCallOrder[0]!);
    expect(manual.mock.calls[0]?.[0].creationArtifactPin).toEqual({ artifactId: source.id, revisionId: "prv_video_new", revisionChecksum: "b".repeat(64) });
    await waitFor(() => expect(preview).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(apply).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(confirm).toHaveBeenCalledTimes(1));
  });

  it("cancels on a cleared owner receipt and permits the next Generate", async () => {
    const user = userEvent.setup();
    const creation = createFakeCreationArtifactsApiClient();
    const video = createFakeVideoApiClient();
    const manual = vi.spyOn(video, "createManualPlan");
    const source: CreationArtifact = {
      ...imageArtifact(),
      id: "pdr_media_first_video_same_pin",
      media: "video",
      label: "Video draft",
      prompt: "Old video prompt",
      revisionId: "prv_video_same_pin",
      revisionChecksum: "a".repeat(64),
      settings: { workflow: "workflow.video.general", render_profile: "profile.video.simulation", generation_model: "model.video.simulation" },
    };
    let releaseSave!: () => void;
    const saveGate = new Promise<void>((resolve) => { releaseSave = resolve; });
    let setArtifact!: (artifact: CreationArtifact) => void;
    let setRestoreEpoch!: (update: (value: number) => number) => void;
    let setTransition!: (value: VideoSaveTransitionReceipt | undefined) => void;
    const save = vi.fn(async (current: CreationArtifact, nextPrompt: string) => {
      if (save.mock.calls.length > 1) return current;
      await saveGate;
      const saved = { ...current, prompt: nextPrompt, revisionId: "prv_video_same_pin_new", revisionChecksum: "b".repeat(64), revision: current.revision + 1, updatedAt: "2026-09-01T00:00:03Z" };
      setArtifact(saved);
      setRestoreEpoch((value) => value + 1);
      return saved;
    });
    function Harness() {
      const [artifact, updateArtifact] = useState(source);
      const [restoreEpoch, updateRestoreEpoch] = useState(0);
      const [transition, updateTransition] = useState<VideoSaveTransitionReceipt>();
      setArtifact = updateArtifact;
      setRestoreEpoch = updateRestoreEpoch;
      setTransition = updateTransition;
      return <LLMWorkspace apiClient={createFakeLLMApiClient()} videoApiClient={video} creationArtifactsApiClient={creation} creationArtifacts={[artifact]} activeCreationArtifact={artifact} onCreationArtifactSave={save} creationArtifactRestoreEpoch={restoreEpoch} creationArtifactSaveTransition={transition} subtab="video" createSurface="video-generate" prompt="New video prompt" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} patterns={defaultPatterns()} renderProfiles={[]} allowSimulation />;
    }
    render(<Harness />);
    const generate = await screen.findByRole("button", { name: "Generate" });
    await waitFor(() => expect(generate).toBeEnabled());
    await user.click(generate);
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    releaseSave();
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Final video prompt" })).toHaveValue("New video prompt"));
    expect(manual).not.toHaveBeenCalled();
    await waitFor(() => expect(screen.getAllByText(/no owner restore receipt/i).length).toBeGreaterThan(0));
    expect(manual).not.toHaveBeenCalled();
    setTransition({ artifactId: source.id, previousRevisionId: "prv_video_same_pin_new", previousRevisionChecksum: "b".repeat(64), nextRevisionId: "prv_video_same_pin_new", nextRevisionChecksum: "b".repeat(64), expectedRestoreEpoch: 1, expectedRestoreKey: `${source.id}:prv_video_same_pin_new:${"b".repeat(64)}:1` });
    const retry = await screen.findByRole("button", { name: "Generate" });
    await waitFor(() => expect(retry).toBeEnabled());
    await user.click(retry);
    await waitFor(() => expect(manual).toHaveBeenCalledTimes(1));
  });

  it("shows Not ready with the Generate reason when the video prompt is blank", async () => {
    const artifact: CreationArtifact = {
      ...imageArtifact(),
      id: "pdr_media_first_video_unready",
      media: "video",
      label: "Video draft",
      prompt: "",
      revisionId: "prv_media_first_video_unready",
    };
    render(
      <LLMWorkspace
        apiClient={createFakeLLMApiClient()}
        videoApiClient={createFakeVideoApiClient()}
        creationArtifactsApiClient={createFakeCreationArtifactsApiClient()}
        creationArtifacts={[artifact]}
        activeCreationArtifact={artifact}
        subtab="video"
        createSurface="video-generate"
        prompt=""
        setPrompt={vi.fn()}
        onManualGenerate={vi.fn(async () => undefined)}
        onOpenLibrary={vi.fn()}
        onOpenGallery={vi.fn()}
        patterns={defaultPatterns()}
        renderProfiles={[]}
        allowSimulation
      />,
    );

    const generate = await screen.findByRole("button", { name: "Generate" });
    await waitFor(() => expect(generate).toBeDisabled());
    expect(within(document.querySelector(".media-create-chrome-actions") as HTMLElement).getByText("Not ready")).toBeInTheDocument();
    expect(screen.getByText("Enter a video prompt before generating.")).toBeInTheDocument();
  });

  it("does not project an Image draft as video media on the Video surface", async () => {
    const artifact: CreationArtifact = {
      ...imageArtifact(),
      status: "succeeded",
      outputIds: ["ov_image_output"],
      outputCount: 1,
      latestOutput: {
        media: "image",
        status: "succeeded",
        createdAt: "2026-09-01T00:00:00Z",
        updatedAt: "2026-09-01T00:00:00Z",
        assetRoute: "/api/v1/assets/ast_image_output/content",
        assetId: "ast_image_output",
        outputVersionId: "ov_image_output",
        checksum: "b".repeat(64),
        mimeType: "image/png",
        width: 1024,
        height: 1024,
        label: "Lantern still",
      },
    };
    const loadAssetMedia = vi.fn(async () => new Blob(["not-a-video"], { type: "image/png" }));
    render(
      <LLMWorkspace
        apiClient={createFakeLLMApiClient()}
        videoApiClient={createFakeVideoApiClient()}
        imageGenerationApiClient={createFakeImageGenerationApiClient()}
        creationArtifactsApiClient={createFakeCreationArtifactsApiClient()}
        creationArtifacts={[artifact]}
        activeCreationArtifact={artifact}
        subtab="video"
        createSurface="video-generate"
        prompt={artifact.prompt ?? ""}
        setPrompt={vi.fn()}
        onManualGenerate={vi.fn(async () => undefined)}
        onOpenLibrary={vi.fn()}
        onOpenGallery={vi.fn()}
        loadAssetMedia={loadAssetMedia}
        patterns={defaultPatterns()}
        renderProfiles={[]}
        allowSimulation
      />,
    );

    expect(await screen.findByRole("textbox", { name: "Final video prompt" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Creation / Save / Rename" }));
    expect(within(screen.getByRole("region", { name: "Current Creation" })).getByRole("heading", { name: "Image draft" })).toBeInTheDocument();
    expect(screen.getByLabelText("Generated media stage")).toBeInTheDocument();
    expect(screen.getByText(/No video yet|動画はまだありません/i)).toBeInTheDocument();
    expect(document.querySelector("video")).toBeNull();
    expect(document.querySelector(".media-stage-video")).toBeNull();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.queryByText(/Video media is temporarily unavailable/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Loading protected video/i)).not.toBeInTheDocument();
    expect(within(screen.getByLabelText("Generated media stage")).queryByRole("img")).not.toBeInTheDocument();
    await waitFor(() => {
      expect(document.querySelector("video")).toBeNull();
      expect(screen.queryByText(/Video media is temporarily unavailable/i)).not.toBeInTheDocument();
    });
  });

  it("gates Body Repair when Video is selected while the Image artifact remains active", async () => {
    const imageClient = createFakeImageGenerationApiClient();
    const videoClient = createFakeVideoApiClient();
    const creationClient = createFakeCreationArtifactsApiClient();
    const onBodyRepair = vi.fn();
    const { rerender } = render(
      <LLMWorkspace
        apiClient={createFakeLLMApiClient()}
        imageGenerationApiClient={imageClient}
        videoApiClient={videoClient}
        creationArtifactsApiClient={creationClient}
        creationArtifacts={[imageArtifact()]}
        activeCreationArtifact={imageArtifact()}
        subtab="compose"
        createSurface="image-generate"
        prompt="A lantern in rain"
        setPrompt={vi.fn()}
        onManualGenerate={vi.fn(async () => undefined)}
        onOpenLibrary={vi.fn()}
        onOpenGallery={vi.fn()}
        patterns={defaultPatterns()}
        renderProfiles={[]}
        allowSimulation
        bodyRepairAvailable
        onBodyRepair={onBodyRepair}
      />,
    );

    const imageAction = await screen.findByRole("button", { name: "Body Repair" });
    expect(imageAction).not.toBeDisabled();

    const image = imageArtifact();
    rerender(
      <LLMWorkspace
        apiClient={createFakeLLMApiClient()}
        imageGenerationApiClient={imageClient}
        videoApiClient={videoClient}
        creationArtifactsApiClient={creationClient}
        creationArtifacts={[image]}
        activeCreationArtifact={image}
        subtab="video"
        createSurface="video-generate"
        prompt="A lantern in rain"
        setPrompt={vi.fn()}
        onManualGenerate={vi.fn(async () => undefined)}
        onOpenLibrary={vi.fn()}
        onOpenGallery={vi.fn()}
        patterns={defaultPatterns()}
        renderProfiles={[]}
        allowSimulation
        bodyRepairAvailable
        onBodyRepair={onBodyRepair}
      />,
    );

    expect(screen.queryByRole("button", { name: "Body Repair" })).not.toBeInTheDocument();
    expect(onBodyRepair).not.toHaveBeenCalled();
  });

  it("keeps Project Image Generate in the workbench action column and CAS-saves before create", async () => {
    const user = userEvent.setup();
    const artifact = imageArtifact();
    const imageClient = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const save = vi.fn(async (current: CreationArtifact, nextPrompt: string) => ({
      ...current,
      prompt: nextPrompt,
      revisionId: "prv_media_first_image_saved",
      revisionChecksum: "b".repeat(64),
      revision: current.revision + 1,
      updatedAt: "2026-09-01T00:00:01Z",
    }));
    function Harness() {
      const [currentArtifact, updateArtifact] = useState(artifact);
      const [restoreEpoch, updateRestoreEpoch] = useState(0);
      const [transition, updateTransition] = useState<VideoSaveTransitionReceipt>();
      return <LLMWorkspace apiClient={createFakeLLMApiClient()} imageGenerationApiClient={imageClient} creationArtifactsApiClient={createFakeCreationArtifactsApiClient()} creationArtifacts={[currentArtifact]} activeCreationArtifact={currentArtifact} onCreationArtifactSave={async (current, nextPrompt, state) => { const saved = await save(current, nextPrompt); updateArtifact({ ...saved, settings: { ...saved.settings, ...(state?.settings ?? {}) } }); updateRestoreEpoch((value) => value + 1); updateTransition({ artifactId: saved.id, previousRevisionId: current.revisionId, previousRevisionChecksum: current.revisionChecksum, nextRevisionId: saved.revisionId, nextRevisionChecksum: saved.revisionChecksum, expectedRestoreEpoch: 1, expectedRestoreKey: `${saved.id}:${saved.revisionId}:${saved.revisionChecksum}:1` }); return saved; }} creationArtifactRestoreEpoch={restoreEpoch} creationArtifactSaveTransition={transition} subtab="compose" createSurface="image-generate" prompt={currentArtifact.prompt ?? ""} setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} patterns={defaultPatterns()} renderProfiles={[]} allowSimulation />;
    }
    render(<Harness />);

    const generate = await screen.findByRole("button", { name: "Generate" });
    await waitFor(() => expect(generate).toBeEnabled());
    expect(screen.getAllByRole("button", { name: "Generate" })).toHaveLength(1);
    const actions = document.querySelector(".prompt-workbench-actions");
    expect(actions).toBeTruthy();
    expect(actions).toContainElement(generate);
    expect(document.querySelector(".media-create-generate")).toBeNull();
    expect(generate).toHaveAttribute("data-studio-shortcut-action", "generate");

    const positive = screen.getByRole("textbox", { name: "Positive Prompt" });
    await user.clear(positive);
    await user.type(positive, "Edited lantern in rain");
    await waitFor(() => expect(generate).toBeEnabled());
    await user.click(generate);

    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1), { timeout: 5000 });
    expect(save).toHaveBeenCalledTimes(1);
    expect(save.mock.calls[0]?.[0]).toBe(artifact);
    expect(save.mock.calls[0]?.[1]).toBe("Edited lantern in rain");
    expect(save.mock.invocationCallOrder[0]).toBeLessThan(createGeneration.mock.invocationCallOrder[0]!);
    expect(createGeneration.mock.calls[0]?.[0]).toMatchObject({
      prompt: "Edited lantern in rain",
      creationArtifactPin: {
        artifactId: artifact.id,
        revisionId: "prv_media_first_image_saved",
        revisionChecksum: "b".repeat(64),
      },
    });
  }, 15000);
});
