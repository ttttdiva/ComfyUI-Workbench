import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, onTestFinished, vi } from "vitest";

const completionSoundHarness = vi.hoisted(() => ({
  play: vi.fn(),
  prepare: vi.fn(),
}));

vi.mock("./completionSound", async () => {
  const actual = await vi.importActual<typeof import("./completionSound")>("./completionSound");
  return {
    ...actual,
    createCompletionSoundPlayer: vi.fn(() => ({
      play: completionSoundHarness.play,
      prepare: completionSoundHarness.prepare,
    })),
  };
});

import App, { EvaluationDimensions, evaluationForImage, evaluationForVideo, H3VideoOutput, imageSnapshotToMetadata, resolveEvaluationSourceSnapshot, resolveImageHistorySnapshot, retainSelectedCreationArtifact } from "./App";
import { createFakeApiClient } from "./api/fakeClient";
import { createFakeCoreApiClient } from "./api/coreClient";
import { createFakeH3ApiClient, renderH3Content } from "./api/h3Client";
import { createFakeHandoffApiClient } from "./api/handoffClient";
import { createFakeCaseApiClient } from "./api/caseClient";
import { createFakeCanvasApiClient } from "./api/canvasClient";
import { createFakeProjectApiClient } from "./api/projectClient";
import { createFakePipelineApiClient } from "./api/pipelineClient";
import { createFakeVideoApiClient } from "./api/videoClient";
import { createFakeLLMApiClient } from "./api/llmClient";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import { createFakeVariationProgramApiClient } from "./api/variationProgramClient";
import { createFakeAssistantEditingApiClient } from "./api/assistantEditingClient";
import { createFakeCreationArtifactsApiClient } from "./api/creationArtifactsClient";
import type { CreationArtifact, CreationArtifactsApiClient } from "./api/creationArtifactsClient";
import type { H3Application, H3GalleryContext } from "./api/h3Types";
import type { CoreGalleryItem, EvaluationInput, LibraryAsset } from "./api/coreTypes";
import type { BodyRepairCapability, BodyRepairPlan } from "./api/imageGenerationTypes";
import type { Job } from "./api/types";
import type { VideoJob } from "./api/videoTypes";
import * as LLMWorkspaceModule from "./LLMWorkspace";
import * as VideoWorkspaceModule from "./VideoWorkspace";
import type { SequenceApiClient, SequenceSnapshot, SequenceTemplate } from "./api/sequenceTypes";
import type { CanvasHydration } from "./api/canvasTypes";
import type { PipelinePage, PipelineRun } from "./api/pipelineTypes";
import { createSimulationAppProps } from "./test/createSimulationAppProps";
import { COMPLETION_SOUND_STORAGE_KEY } from "./completionSound";

async function openGeneratedReview(user: ReturnType<typeof userEvent.setup>) {
  const summary = await screen.findByText("Review / Compare / Output actions");
  if (!(summary.parentElement as HTMLDetailsElement).open) await user.click(summary);
  await waitFor(() => expect(summary.parentElement!.children.length).toBeGreaterThan(1));
}

const confirmedH3Application: H3Application = {
  id: "h3a_reload_example",
  revisionId: "h3r_reload_example",
  workspaceId: "wsp_reload_example",
  projectId: "prj_reload_example",
  workflowSelectorId: "wsl_reload_example",
  workflowProposalId: "wfp_reload_example",
  status: "confirmed",
  runId: "run_reload_example",
  createdAt: "2026-08-08T00:00:00Z",
  confirmedAt: "2026-08-08T00:00:01Z",
  workflowControls: { variation: null, strength: null, denoise: null, seed: 42, reference_strength: null, pipeline_preset_id: null, generation_model_id: null, adapter_id: null, duration_seconds: null, adapter_strength: null, stage_settings: [], h3_upscale: { enabled: false } },
};

const h3Job = (status: Job["status"], withOutput: boolean, application: H3Application = confirmedH3Application, createdAt = "2026-08-08T00:00:01Z"): Job => ({
  id: application.runId!, status, progress: status === "succeeded" ? 100 : 80, prompt: "H3 video", profile: "Verified H3 workflow", seed: 42, createdAt,
  purpose: "h3_base", outputKind: "video", h3ApplicationId: application.id, h3RevisionId: application.revisionId, h3PlanId: `h3p_${application.id.slice(4)}`,
  ...(withOutput ? { assetId: `ast_video_${application.id.slice(4)}`, outputVersionId: `outv_video_${application.id.slice(4)}`, output: { assetRoute: `/api/v1/assets/ast_video_${application.id.slice(4)}/content`, width: 1920, height: 1080, label: "Generated video" } } : {}),
});

const hasStudioOverlayHistorySentinel = () => Boolean(
  window.history.state
  && typeof window.history.state === "object"
  && (window.history.state as Record<string, unknown>).__generationStudioOverlay === true,
);

async function openAdvanced(user: ReturnType<typeof userEvent.setup>) {
  const global = screen.queryByRole("navigation", { name: "Global" });
  const button = global
    ? within(global).getByRole("button", { name: /^(詳細設定|Advanced)$/ })
    : screen.getByRole("button", { name: /^(詳細設定|Advanced)$/ });
  await user.click(button);
}

const storyboardRecord = (id = "seq_app_storyboard_aaaaaaaa"): SequenceSnapshot => ({
  id,
  title: "App Storyboard",
  summary: "Explicit Project story",
  character: {},
  status: "draft",
  commonPresets: {},
  commonOverrides: {},
  variables: {},
  revision: 1,
  items: [{ itemId: "sqi_app_scene_aaaaaaaa", ordinal: 1, title: "Opening scene", description: "", visualPrompt: "A quiet opening", negativePrompt: "", speaker: "", dialogue: "", placement: "bottom", presets: {}, overrides: {}, runs: [] }],
});

const storyboardClient = (rows = [storyboardRecord()]): SequenceApiClient => ({
  listSequences: vi.fn(async () => rows),
  listTemplates: vi.fn(async () => []),
  getSequence: vi.fn(async (id) => {
    const row = rows.find((item) => item.id === id);
    if (!row) throw new Error("Storyboard not found");
    return row;
  }),
} as unknown as SequenceApiClient);

const groupedCanvasHydration = (): CanvasHydration => {
  const canvasId = "cvs_group_aaaaaaaa";
  const revisionId = "cvr_group_aaaaaaaa";
  const createdAt = "2026-08-30T00:00:00.000Z";
  const checksum = "group-checksum-aaaaaaaa";
  const nodes = [
    { nodeId: "cvn_group_first", kind: "image" as const, title: "First beat", instruction: "A quiet first beat", payload: {}, execution: null, currentOutput: { bindingId: "cvb_group_first", sourceType: "output_version" as const, sourceId: "outv_group_first", sourceChecksum: "output-checksum-aaaaaaaa", runId: "run_group_first", assetId: "ast_group_first", outputVersionId: "outv_group_first", adoptedAt: createdAt, label: "First beat output" }, candidates: [], status: "draft" as const, staleInputs: [], groupId: "cvg_story_aaaaaaaa", orderIndex: 0 },
    { nodeId: "cvn_group_second", kind: "image" as const, title: "Second beat", instruction: "A warm second beat", payload: {}, execution: null, currentOutput: null, candidates: [], status: "draft" as const, staleInputs: [], groupId: "cvg_story_aaaaaaaa", orderIndex: 1 },
  ];
  return {
    canvas: { canvasId, title: "Grouped Canvas", brief: "A semantic group", currentRevisionId: revisionId, currentRevisionChecksum: checksum, status: "active", createdAt, updatedAt: createdAt },
    revision: { revisionId, canvasId, revision: 3, parentRevisionId: null, graph: { schemaVersion: 1, nodes, edges: [], groups: [{ groupId: "cvg_story_aaaaaaaa", title: "Story beats", nodeIds: nodes.map((node) => node.nodeId), orderIndex: 0 }] }, checksum, createdBy: "user", createdAt },
    layout: { canvasId, revision: 3, nodes: {}, viewport: { x: 0, y: 0, zoom: 1 }, updatedAt: createdAt },
  };
};

describe("Generation Studio foundation shell", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    window.localStorage.removeItem(COMPLETION_SOUND_STORAGE_KEY);
    completionSoundHarness.play.mockClear();
    completionSoundHarness.prepare.mockClear();
  });
  it("clears protected H3 media immediately when output lineage changes", async () => {
    let resolveOld!: (blob: Blob) => void;
    let resolveNew!: (blob: Blob) => void;
    const loadAssetMedia = vi.fn((route: string) => new Promise<Blob>((resolve) => { if (route.includes("old")) resolveOld = resolve; else resolveNew = resolve; }));
    Object.defineProperty(URL, "createObjectURL", { configurable: true, value: vi.fn((blob: Blob) => `blob:${blob.type}`) });
    Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: vi.fn() });
    const oldContext: H3GalleryContext = { applicationId: "h3a_old_lineage", revisionId: "h3r_old_lineage", runId: "run_old_lineage", outputVersionId: "outv_old_lineage", assetId: "ast_old_lineage", assetRoute: "/api/v1/assets/ast_old_lineage/content", outputReady: true, purpose: "h3_base" };
    const nextContext: H3GalleryContext = { ...oldContext, applicationId: "h3a_new_lineage", revisionId: "h3r_new_lineage", runId: "run_new_lineage", outputVersionId: "outv_new_lineage", assetId: "ast_new_lineage", assetRoute: "/api/v1/assets/ast_new_lineage/content" };
    const view = render(<H3VideoOutput context={oldContext} loadAssetMedia={loadAssetMedia} />);
    resolveOld(new Blob(["old"], { type: "video/old" }));
    expect(await screen.findByLabelText("H3 generated video")).toHaveAttribute("src", "blob:video/old");
    view.rerender(<H3VideoOutput context={nextContext} loadAssetMedia={loadAssetMedia} />);
    expect(screen.queryByLabelText("H3 generated video")).not.toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("Loading protected video");
    resolveNew(new Blob(["new"], { type: "video/new" }));
    expect(await screen.findByLabelText("H3 generated video")).toHaveAttribute("src", "blob:video/new");
  });
  it("submits a prompt and shows the job in the queue", async () => {
    const user = userEvent.setup();
    const client = createFakeApiClient();
    const createJob = vi.spyOn(client, "createJob");
    render(<App {...createSimulationAppProps({ imageGenerationApiClient: undefined })} apiClient={client} />);
    const prompt = screen.getByRole("textbox", { name: "Prompt" });
    await user.clear(prompt);
    await user.type(prompt, "A paper boat in warm afternoon light");
    await user.click(screen.getByRole("button", { name: /Generate/i }));
    expect(await screen.findByRole("status")).toHaveTextContent(/generation queue/i);
    expect(createJob).toHaveBeenCalledWith(expect.objectContaining({ prompt: "A paper boat in warm afternoon light" }));
  });

  it("suppresses an explicit user-start response that is already terminal", async () => {
    const user = userEvent.setup();
    window.localStorage.setItem(COMPLETION_SOUND_STORAGE_KEY, "true");
    const client = createFakeApiClient();
    const terminal: Job = {
      id: "run_sync_terminal",
      status: "succeeded",
      progress: 100,
      prompt: "A synchronous terminal response",
      profile: "Image generation",
      seed: 17,
      createdAt: "2026-08-08T00:00:00Z",
      outputKind: "image",
      output: { assetRoute: "/api/v1/assets/ast_sync_terminal/content", width: 1024, height: 1024, label: "Synchronous output" },
    };
    vi.spyOn(client, "createJob").mockResolvedValue(terminal);
    render(<App {...createSimulationAppProps({ imageGenerationApiClient: undefined })} apiClient={client} />);
    await user.click(screen.getByRole("button", { name: /Generate/i }));
    expect(await screen.findByRole("status")).toHaveTextContent(/generation queue/i);
    expect(client.createJob).toHaveBeenCalledTimes(1);
    expect(completionSoundHarness.play).not.toHaveBeenCalled();
  });

  it("does not notify when a restored active Core Run later reaches terminal", async () => {
    window.localStorage.setItem(COMPLETION_SOUND_STORAGE_KEY, "true");
    const core = createFakeCoreApiClient();
    const active: Job = { id: "run_restored_active", status: "running", progress: 42, prompt: "Restored active Run", profile: "Image generation", seed: 7, createdAt: "2026-08-08T00:00:00Z", outputKind: "image" };
    const terminal: Job = { ...active, status: "succeeded", progress: 100, output: { assetRoute: "/api/v1/assets/ast_restored_active/content", width: 1024, height: 1024, label: "Restored output" } };
    core.listJobsPage = vi.fn(async () => ({ items: [active], hasMore: false }));
    core.getJob = vi.fn(async () => terminal);
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} />);
    await waitFor(() => expect(core.listJobsPage).toHaveBeenCalled());
    await waitFor(() => expect(core.getJob).toHaveBeenCalledWith(active.id), { timeout: 3000 });
    expect(completionSoundHarness.play).not.toHaveBeenCalled();
  });

  it("keeps a reload of an active Core Run silent when it later completes", async () => {
    window.localStorage.setItem(COMPLETION_SOUND_STORAGE_KEY, "true");
    const active: Job = { id: "run_reload_active", status: "running", progress: 18, prompt: "Reload active Run", profile: "Image generation", seed: 8, createdAt: "2026-08-08T00:00:00Z", outputKind: "image" };
    const terminal: Job = { ...active, status: "failed", progress: 18 };
    const firstCore = createFakeCoreApiClient();
    firstCore.listJobsPage = vi.fn(async () => ({ items: [active], hasMore: false }));
    const first = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={firstCore} />);
    await waitFor(() => expect(firstCore.listJobsPage).toHaveBeenCalled());
    first.unmount();

    const secondCore = createFakeCoreApiClient();
    secondCore.listJobsPage = vi.fn(async () => ({ items: [active], hasMore: false }));
    secondCore.getJob = vi.fn(async () => terminal);
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={secondCore} />);
    await waitFor(() => expect(secondCore.listJobsPage).toHaveBeenCalled());
    await waitFor(() => expect(secondCore.getJob).toHaveBeenCalledWith(active.id), { timeout: 3000 });
    expect(completionSoundHarness.play).not.toHaveBeenCalled();
  });

  it("keeps the audio activation bridge available for later gestures", () => {
    window.localStorage.setItem(COMPLETION_SOUND_STORAGE_KEY, "true");
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    fireEvent.pointerDown(window);
    fireEvent.pointerDown(window);
    expect(completionSoundHarness.prepare).toHaveBeenCalledTimes(2);
  });

  it("persists the completion sound preference through the existing Settings route", async () => {
    const user = userEvent.setup();
    const first = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    await user.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(設定|Settings)$/ }));
    const toggle = await screen.findByRole("switch", { name: /(Play a notification sound when processing completes|処理の完了時に通知音を鳴らす)/i });
    expect(toggle).not.toBeChecked();
    await user.click(toggle);
    expect(window.localStorage.getItem(COMPLETION_SOUND_STORAGE_KEY)).toBe("true");
    first.unmount();

    window.history.replaceState({}, "", "/");
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    await user.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(設定|Settings)$/ }));
    expect(await screen.findByRole("switch", { name: /(Play a notification sound when processing completes|処理の完了時に通知音を鳴らす)/i })).toBeChecked();
  });

  it("propagates the locale switch through nested production workspaces", async () => {
    const user = userEvent.setup();
    render(<App {...createSimulationAppProps({ imageGenerationApiClient: undefined })} apiClient={createFakeApiClient()} />);
    await user.click(screen.getByRole("button", { name: "EN" }));
    expect(document.documentElement).toHaveAttribute("lang", "en");
    await user.click(screen.getByRole("button", { name: "日本語" }));
    expect(document.documentElement).toHaveAttribute("lang", "ja");
  });

  it("navigates to the durable Canvas view and returns to Create", async () => {
    const user = userEvent.setup();
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    await openAdvanced(user);
    expect(await screen.findByRole("heading", { name: /^(Canvases|Choose a Canvas)$/ })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Open Canvas" }));
    expect(await screen.findByRole("heading", { name: /MiniMax production canvas/i })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /^(画像|Image)$/i }));
    expect(await screen.findByRole("textbox", { name: "Prompt" })).toBeInTheDocument();
  });

  it("keeps primary Canvas and Advanced production graph routes canonical and distinct", async () => {
    const user = userEvent.setup();
    window.history.replaceState({}, "", "/?studio=canvas");
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} persistNavigation />);
    expect(await screen.findByRole("heading", { name: /^(Canvases|Choose a Canvas)$/ })).toBeInTheDocument();
    expect(window.location.search).toContain("studio=canvas");
    const mobileCanvas = within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(キャンバス|Canvas)$/ });
    expect(mobileCanvas).toHaveAttribute("aria-current", "page");

    await openAdvanced(user);
    expect(await screen.findByRole("heading", { name: /^(詳細設定|Advanced)$/ })).toBeInTheDocument();
    await screen.findByRole("heading", { name: /^(Canvases|Choose a Canvas)$/ });
    expect(window.location.search).toContain("studio=advanced");
    expect(window.location.search).toContain("advanced=production-graph");

    await user.click(screen.getByRole("button", { name: /^(キャンバス|Canvas)$/ }));
    expect(await screen.findByRole("heading", { name: /^(Canvases|Choose a Canvas)$/ })).toBeInTheDocument();
    expect(window.location.search).toContain("studio=canvas");
    expect(window.location.search).not.toContain("advanced=production-graph");
    view.unmount();
    window.history.replaceState({}, "", "/");
  });

  it("pushes user-opened Canvas documents so browser Back and Forward preserve the landing", async () => {
    const user = userEvent.setup();
    window.history.replaceState({}, "", "/?studio=canvas");
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} canvasApiClient={createFakeCanvasApiClient()} persistNavigation />);
    expect(await screen.findByRole("heading", { name: "Canvases" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Open Canvas" }));
    expect(await screen.findByRole("heading", { name: "MiniMax production canvas" })).toBeInTheDocument();
    const documentSearch = window.location.search;
    expect(documentSearch).toContain("canvas=cvs_fake_studio");

    window.history.back();
    await waitFor(() => expect(window.location.search).toBe("?studio=canvas"));
    expect(await screen.findByRole("heading", { name: "Canvases" })).toBeInTheDocument();

    window.history.forward();
    await waitFor(() => expect(window.location.search).toBe(documentSearch));
    expect(await screen.findByRole("heading", { name: "MiniMax production canvas" })).toBeInTheDocument();
    view.unmount();
    window.history.replaceState({}, "", "/");
  }, 10_000);

  it("replaces an archived Canvas document with the landing in browser history", async () => {
    const user = userEvent.setup();
    const grouped = groupedCanvasHydration();
    window.history.replaceState({}, "", "/?studio=canvas");
    window.history.pushState({}, "", `/?studio=canvas&canvas=${grouped.canvas.canvasId}`);
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} canvasApiClient={createFakeCanvasApiClient(grouped)} persistNavigation />);
    expect(await screen.findByRole("heading", { name: "Grouped Canvas" })).toBeInTheDocument();
    const replaceState = vi.spyOn(window.history, "replaceState");
    await user.click(screen.getByRole("button", { name: "Archive" }));
    await user.click(screen.getByRole("button", { name: "Archive Canvas" }));
    expect(await screen.findByRole("heading", { name: "Canvases" })).toBeInTheDocument();
    expect(window.location.search).toBe("?studio=canvas");
    expect(replaceState).toHaveBeenCalled();
    const popped = new Promise<void>((resolve) => window.addEventListener("popstate", () => resolve(), { once: true }));
    window.history.back();
    await popped;
    expect(window.location.search).toBe("?studio=canvas");
    expect(screen.queryByRole("heading", { name: "Grouped Canvas" })).not.toBeInTheDocument();
    replaceState.mockRestore();
    view.unmount();
    window.history.replaceState({}, "", "/");
  });

  it("preserves the selected Canvas ID while switching between primary and Advanced", async () => {
    const user = userEvent.setup();
    const grouped = groupedCanvasHydration();
    window.history.replaceState({}, "", `/?studio=canvas&canvas=${grouped.canvas.canvasId}`);
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} canvasApiClient={createFakeCanvasApiClient(grouped)} persistNavigation />);
    expect(await screen.findByRole("heading", { name: "Grouped Canvas" })).toBeInTheDocument();
    await openAdvanced(user);
    expect(await screen.findByRole("heading", { name: /^(詳細設定|Advanced)$/ })).toBeInTheDocument();
    expect(window.location.search).toContain("studio=advanced");
    expect(window.location.search).toContain(`canvas=${grouped.canvas.canvasId}`);
    expect(screen.getByRole("button", { name: /^(キャンバス|Canvas)$/ })).not.toHaveAttribute("aria-current");
    expect(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(キャンバス|Canvas)$/ })).not.toHaveClass("active");
    await user.click(screen.getByRole("button", { name: /^(キャンバス|Canvas)$/ }));
    expect(window.location.search).toContain("studio=canvas");
    expect(window.location.search).toContain(`canvas=${grouped.canvas.canvasId}`);
    expect(screen.getByRole("button", { name: /^(キャンバス|Canvas)$/ })).toHaveAttribute("aria-current", "page");
    view.unmount();
    window.history.replaceState({}, "", "/");
  });

  it("rejects malformed Canvas deep links without rewriting the address", async () => {
    window.history.replaceState({}, "", "/?studio=canvas&canvas=not-a-canvas-id");
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} persistNavigation />);
    expect(await screen.findByText(/Unsupported Studio URL/i)).toBeInTheDocument();
    expect(window.location.search).toBe("?studio=canvas&canvas=not-a-canvas-id");
    view.unmount();
    window.history.replaceState({}, "", "/");
  });

  it("rejects malformed Canvas locations reached after mount", async () => {
    window.history.replaceState({}, "", "/?studio=create&surface=image-generate");
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} persistNavigation />);
    expect(await screen.findByRole("textbox", { name: "Prompt" })).toBeInTheDocument();
    window.history.pushState({}, "", "/?studio=canvas&canvas=bad");
    window.dispatchEvent(new PopStateEvent("popstate"));
    expect(await screen.findByText(/Unsupported Studio URL/i)).toBeInTheDocument();
    expect(window.location.search).toBe("?studio=canvas&canvas=bad");
    view.unmount();
    window.history.replaceState({}, "", "/");
  });

  it("keeps a syntactically valid missing Canvas URL for the 404 surface", async () => {
    const missingCanvasId = "cvs_missing_aaaaaaaa";
    const canvasApi = createFakeCanvasApiClient();
    const getCanvas = vi.spyOn(canvasApi, "getCanvas");
    window.history.replaceState({}, "", `/?studio=canvas&canvas=${missingCanvasId}`);
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} canvasApiClient={canvasApi} persistNavigation />);
    await waitFor(() => expect(getCanvas).toHaveBeenCalledWith(missingCanvasId));
    expect(window.location.search).toContain(`canvas=${missingCanvasId}`);
    view.unmount();
    window.history.replaceState({}, "", "/");
  });

  it("routes Canvas handoff targets to consolidated H3, Video, and Pipeline surfaces", async () => {
    const user = userEvent.setup();
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} canvasApiClient={createFakeCanvasApiClient()} />);
    await openAdvanced(user);
    expect(await screen.findByRole("heading", { name: /^(Canvases|Choose a Canvas)$/ })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Open Canvas" }));
    expect(await screen.findByRole("heading", { name: "MiniMax production canvas" })).toBeInTheDocument();

    fireEvent.click(screen.getByText("Key image"));
    await user.click(screen.getByRole("button", { name: "H3" }));
    expect(await screen.findByRole("tab", { name: "MiniMax H3" })).toHaveAttribute("aria-selected", "true");

    await openAdvanced(user);
    expect(await screen.findByRole("heading", { name: "MiniMax production canvas" })).toBeInTheDocument();
    fireEvent.click(screen.getByText("Key image"));
    await user.click(screen.getAllByRole("button", { name: /^(動画|Video)$/ }).at(-1)!);
    expect(await screen.findByRole("tab", { name: "General Video" })).toHaveAttribute("aria-selected", "true");

    await openAdvanced(user);
    expect(await screen.findByRole("heading", { name: "MiniMax production canvas" })).toBeInTheDocument();
    fireEvent.click(screen.getByText("Key image"));
    await user.click(screen.getByRole("button", { name: "Pipeline" }));
    expect(await screen.findByTestId("pipeline-workspace")).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Pipeline" })).toHaveAttribute("aria-selected", "true");
  }, 10_000);

  it("keeps queue actions accessible and does not expose a raw id", async () => {
    const user = userEvent.setup();
    const client = createFakeApiClient();
    render(<App {...createSimulationAppProps({ imageGenerationApiClient: undefined })} apiClient={client} />);
    await user.click(screen.getByRole("button", { name: /Generate/i }));
    await user.click(screen.getByRole("button", { name: /^(キュー|Queue)$/ }));
    expect(screen.getAllByRole("button", { name: /cancel generation/i }).length).toBeGreaterThan(0);
    expect(screen.queryByText(/job-\d+/i)).not.toBeInTheDocument();
    expect(Array.from({ length: window.localStorage.length }, (_, index) => window.localStorage.key(index))).not.toContain("access_token");
  });

  it("Historyで選択したRunだけ参照pinを読み込み、編集設定へ送らない", async () => {
    const core = createFakeCoreApiClient();
    const image = createFakeImageGenerationApiClient();
    const job: Job = { id: "run_reference_provenance", status: "succeeded", progress: 100, prompt: "Kawai provenance", profile: "Image generation", seed: 7, createdAt: "2026-10-09T00:00:00Z", outputKind: "image" };
    const identity = { patchId: "anima_kawai_inpaint_lllite", sha256: "a".repeat(64), revision: "b".repeat(40), filename: "kawai.safetensors", byteSize: 1234, condInChannels: 4 as const, inpaintMaskedInput: true as const };
    core.listJobsPage = vi.fn(async () => ({ items: [job], hasMore: false }));
    image.getGeneration = vi.fn(async () => ({ ...job, generationSnapshot: { settings: { reference_patch_id: identity.patchId }, referencePatchIdentity: identity } }));
    const create = vi.spyOn(image, "createGeneration");
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} imageGenerationApiClient={image} />);
    await waitFor(() => expect(core.listJobsPage).toHaveBeenCalled());
    fireEvent.keyDown(window, { code: "KeyY", key: "y", altKey: true });
    const history = await screen.findByRole("dialog", { name: "Queue and History" });
    fireEvent.click(within(history).getByRole("tab", { name: /History/i }));
    expect(image.getGeneration).not.toHaveBeenCalled();
    fireEvent.click(within(history).getByText("Reference adapter provenance"));
    await within(history).findByText(identity.sha256);
    expect(within(history).getByText(identity.revision)).toBeVisible();
    expect(image.getGeneration).toHaveBeenCalledTimes(1);
    expect(image.getGeneration).toHaveBeenCalledWith(job.id);
    expect(create).not.toHaveBeenCalled();
  });

  it("keeps normalized image progress as a percentage in Queue History", async () => {
    const core = createFakeCoreApiClient();
    const running: Job = { id: "run_queue_history_progress", status: "running", progress: 42, prompt: "A progress check", profile: "Image generation", seed: 7, createdAt: "2026-08-08T00:00:00Z", outputKind: "image" };
    core.listJobsPage = vi.fn(async () => ({ items: [running], hasMore: false }));
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} />);
    await waitFor(() => expect(core.listJobsPage).toHaveBeenCalled());

    fireEvent.keyDown(window, { code: "KeyY", key: "y", altKey: true });
    const history = await screen.findByRole("dialog", { name: "Queue and History" });
    fireEvent.click(within(history).getByRole("tab", { name: /Queue/i }));
    expect(within(history).getByLabelText(/42%/)).toBeInTheDocument();
    expect(within(history).queryByLabelText(/4200%/)).not.toBeInTheDocument();
  });

  it("keeps server Gallery history visible beside a newly ready image Run", async () => {
    const user = userEvent.setup();
    const core = createFakeCoreApiClient();
    core.listJobsPage = vi.fn(async (): Promise<{ items: Job[]; hasMore: boolean }> => ({ items: [{ id: "run_ready_gallery", status: "succeeded", progress: 100, prompt: "New ready output", profile: "Image generation", seed: 11, createdAt: "2026-08-08T00:00:00Z", outputKind: "image", output: { assetRoute: "/api/v1/assets/ast_ready_gallery/content", width: 1024, height: 1024, label: "New ready output" }, assetId: "ast_ready_gallery", outputVersionId: "outv_ready_gallery" }], hasMore: false }));
    core.listGallery = vi.fn(async (): Promise<{ items: CoreGalleryItem[]; hasMore: boolean }> => ({ items: [{ id: "gal_historical_output", outputVersionId: "outv_historical_output", assetId: "ast_historical_output", favorite: false, stage: "final", decision: "Good", contentUrl: "/api/v1/assets/ast_historical_output/content", mediaType: "picture", mimeType: "image/png", createdAt: "2026-08-07T00:00:00Z" }], hasMore: false }));
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} />);
    await waitFor(() => expect(core.listGallery).toHaveBeenCalled());
    await user.click(screen.getAllByRole("button", { name: /^(素材|ライブラリ|Library)$/i })[0]);
    await openGeneratedReview(user);
    expect((await screen.findAllByText("New ready output")).length).toBeGreaterThan(0);
    expect(await screen.findByText("Immutable output")).toBeInTheDocument();
  });

  it("opens the Pattern editor in the canonical Advanced Identity surface", async () => {
    const user = userEvent.setup();
    const core = createFakeCoreApiClient();
    const readyJob: Job = { id: "run_pattern_editor", status: "succeeded", progress: 100, prompt: "A quiet portrait", profile: "Image generation", seed: 11, createdAt: "2026-08-08T00:00:00Z", outputKind: "image", output: { assetRoute: "/api/v1/assets/ast_pattern_editor/content", width: 1024, height: 1024, label: "Pattern source" }, assetId: "ast_pattern_editor", outputVersionId: "outv_pattern_editor" };
    core.listJobsPage = vi.fn(async () => ({ items: [readyJob], hasMore: false }));
    core.listGallery = vi.fn(async () => ({ items: [], hasMore: false }));
    window.history.replaceState({}, "", "/?studio=library");
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} persistNavigation />);
    await waitFor(() => expect(core.listJobsPage).toHaveBeenCalled());
    await openGeneratedReview(user);
    await user.click(screen.getByRole("button", { name: /Save as Pattern/i }));
    expect(await screen.findByRole("region", { name: "Pattern editor" })).toBeInTheDocument();
    expect(window.location.search).toBe("?studio=advanced&advanced=identity");
    view.unmount();
    window.history.replaceState({}, "", "/");
  });

  it("allows switching to capability Lab", async () => {
    const user = userEvent.setup();
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    await openAdvanced(user);
    await user.click(screen.getByRole("tab", { name: /Diagnostics/i }));
    expect(await screen.findByText(/know what is ready/i)).toBeInTheDocument();
    expect(screen.getByText(/image generation/i)).toBeInTheDocument();
    expect(screen.getAllByText(/simulation only/i).length).toBeGreaterThan(0);
    expect(screen.queryByText(/^Ready$/i)).not.toBeInTheDocument();
  });

  it("shows offline state when health and capability requests fail", async () => {
    const client = createFakeApiClient();
    vi.spyOn(client, "health").mockRejectedValue(new Error("offline"));
    vi.spyOn(client, "capabilities").mockRejectedValue(new Error("offline"));
    render(<App {...createSimulationAppProps({ imageGenerationApiClient: undefined })} apiClient={client} />);
    expect(await screen.findByText(/Offline/i)).toBeInTheDocument();
  });

  it("polls toward a ready preview", async () => {
    vi.useFakeTimers();
    const client = createFakeApiClient();
    render(<App {...createSimulationAppProps()} apiClient={client} />);
    await act(async () => {
      screen.getByRole("button", { name: /^Generate$/i }).click();
    });
    await act(async () => {
      vi.advanceTimersByTime(3600);
    });
    expect(screen.getAllByText(/ready/i).length).toBeGreaterThan(0);
    vi.useRealTimers();
  });

  it("keeps one shared mobile navigation and opens the app-level queue sheet", async () => {
    const user = userEvent.setup();
    const { container } = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    const mobileNav = container.querySelector(".studio-navigation");
    expect(mobileNav).not.toBeNull();
    expect(mobileNav?.textContent).toMatch(/(Image|画像).*(Video|動画).*(Canvas|キャンバス).*(Assets|素材)/);
    expect(container.querySelectorAll(".mobile-bottom-nav")).toHaveLength(0);
    const queueButton = within(mobileNav as HTMLElement).getByRole("button", { name: /^(キュー|Queue)$/ });
    expect(queueButton).not.toBeNull();
    await user.click(queueButton as HTMLElement);
    expect(await screen.findByRole("heading", { name: /Generation progress/i })).toBeInTheDocument();
  });

  it("persists the Project surface in the URL and restores it on back/deep-link", async () => {
    const user = userEvent.setup();
    window.history.replaceState({}, "", "/");
    const view = render(<App {...createSimulationAppProps({ imageGenerationApiClient: undefined })} apiClient={createFakeApiClient()} persistNavigation />);
    await user.click(screen.getByRole("button", { name: /^(アクティビティ|Activity)$/ }));
    expect(window.location.search).toBe("?studio=advanced&advanced=diagnostics");
    expect(await screen.findByText(/Know what is ready/i)).toBeInTheDocument();
    window.history.replaceState({}, "", "/?studio=create&surface=image-generate");
    fireEvent.popState(window);
    expect(await screen.findByRole("textbox", { name: "Prompt" })).toBeInTheDocument();
    view.unmount();
    window.history.replaceState({}, "", "/");
  });

  it("rejects legacy shell aliases and stale nested keys without normalization", async () => {
    const cases = [
      "?studio=compose",
      "?studio=core&mode=compose",
      "?studio=gallery&section=assets",
      "?studio=lab",
      "?studio=retrieval",
      "?studio=create&surface=image-generate&tab=video&video=h3",
      "?studio=create&tab=pipeline",
    ] as const;

    for (const input of cases) {
      window.history.replaceState({}, "", `/${input}`);
      const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} persistNavigation />);
      expect(await screen.findByText(/Unsupported Studio URL/i)).toBeInTheDocument();
      expect(window.location.search).toBe(input);
      view.unmount();
    }
    window.history.replaceState({}, "", "/");
  });

  it("rejects removed Create tabs with an explicit unsupported URL notice", async () => {
    for (const tab of ["batch", "repair"] as const) {
      window.history.replaceState({}, "", `/?studio=create&tab=${tab}`);
      const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} persistNavigation />);
      expect(await screen.findByText(/Unsupported Studio URL/i)).toBeInTheDocument();
      expect(window.location.search).toBe(`?studio=create&tab=${tab}`);
      view.unmount();
    }
    window.history.replaceState({}, "", "/");
  });

  it("rejects the legacy Sequence deep link without auto-opening a record", async () => {
    const sequences = storyboardClient();
    window.history.replaceState({}, "", "/?studio=create&surface=image-sequence");
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} sequenceApiClient={sequences} persistNavigation />);
    expect(await screen.findByText(/Unsupported Studio URL/i)).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "App Storyboard" })).not.toBeInTheDocument();
    expect(sequences.getSequence).not.toHaveBeenCalled();
    expect(window.location.search).toBe("?studio=create&surface=image-sequence");
    view.unmount();
    window.history.replaceState({}, "", "/");
  });

  it("restores only the explicitly selected Storyboard from its URL", async () => {
    const selected = storyboardRecord("seq_app_selected_aaaaaaaa");
    const sequences = storyboardClient([storyboardRecord(), selected]);
    window.history.replaceState({}, "", `/?studio=storyboard&storyboard=${selected.id}`);
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} sequenceApiClient={sequences} persistNavigation />);
    expect(await screen.findByLabelText("Storyboard editor")).toBeInTheDocument();
    expect(sequences.getSequence).toHaveBeenCalledWith(selected.id);
    expect(window.location.search).toContain(`storyboard=${selected.id}`);
    view.unmount();
    window.history.replaceState({}, "", "/");
  });

  it("keeps an Assistant-applied Storyboard revision when an earlier poll resolves in the same tick", async () => {
    const assistant = createFakeAssistantEditingApiClient();
    const artifactId = "pdr_storyboard_poll_race";
    const emptyArtifact = await assistant.getArtifact(artifactId);
    const baseArtifact = await assistant.startOver(artifactId, {
      canonicalPrompt: { ...emptyArtifact.currentRevision.canonicalPrompt, media: "image", positive: "A quiet opening", negative: "" },
      expectedRevisionId: emptyArtifact.currentRevisionId,
      expectedRevisionChecksum: emptyArtifact.currentRevisionChecksum,
    });
    const initial = {
      ...storyboardRecord("seq_app_assistant_race"),
      revision: 7,
      items: [{
        ...storyboardRecord().items[0],
        visualPrompt: "A quiet opening",
        overrides: {
          assistant_artifact_id: artifactId,
          assistant_revision_id: baseArtifact.currentRevisionId,
          assistant_revision_checksum: baseArtifact.currentRevisionChecksum,
        },
        runs: [{ runId: "run_app_assistant_race", itemId: "sqi_app_scene_aaaaaaaa", ordinal: 1, status: "running", outputs: [] }],
      }],
    } satisfies SequenceSnapshot;
    let current: SequenceSnapshot = initial;
    let deferNextPoll = false;
    let pollStarted = false;
    let resolvePoll!: (value: SequenceSnapshot) => void;
    const pendingPoll = new Promise<SequenceSnapshot>((resolve) => { resolvePoll = resolve; });
    let resolveAssistantMutation!: (value: SequenceSnapshot) => void;
    const pendingAssistantMutation = new Promise<SequenceSnapshot>((resolve) => { resolveAssistantMutation = resolve; });
    let assistantMutationResolved = false;
    const sequences = storyboardClient([initial]);
    sequences.getSequence = vi.fn(() => {
      if (deferNextPoll && !pollStarted) {
        pollStarted = true;
        return pendingPoll;
      }
      return Promise.resolve(current);
    });
    sequences.updateSequence = vi.fn(async (_id, input) => {
      if (!assistantMutationResolved) return pendingAssistantMutation;
      current = {
        ...current,
        ...input,
        items: (input.items as SequenceSnapshot["items"] | undefined) ?? current.items,
        revision: (current.revision ?? 0) + 1,
      };
      return current;
    });

    window.history.replaceState({}, "", `/?studio=storyboard&storyboard=${initial.id}`);
    const coreApi = createFakeApiClient();
    const creationArtifacts = createFakeCreationArtifactsApiClient();
    // Assistant更新はPrompt LLM選択が必須なので、画像Promptに使える決定的なsimulation modelを渡す。
    const promptLlm = {
      ...createFakeLLMApiClient(),
      async getAssistantCapabilities() {
        return [{
          key: "fake-image-prompt",
          label: "Prompt simulation",
          enabled: true,
          verification: "fake" as const,
          providerId: "fake-assistant-provider",
          modelId: "fake-assistant-model",
          models: [{ id: "fake-assistant-model", label: "Prompt simulation", enabled: true, verification: "fake" as const, capabilities: ["image_prompt"] }],
        }];
      },
    };
    const view = render(
      <App {...createSimulationAppProps()} apiClient={coreApi}
        llmApiClient={promptLlm}
        sequenceApiClient={sequences}
        assistantEditingApiClient={assistant}
        creationArtifactsApiClient={creationArtifacts}
        persistNavigation
      />,
    );
    const editor = await screen.findByLabelText("Selected scene editor");
    const replaceState = vi.spyOn(window.history, "replaceState").mockImplementation(() => undefined);
    const pushState = vi.spyOn(window.history, "pushState").mockImplementation(() => undefined);
    // 失敗時もhistoryを戻し、後続テストのURL・Back操作へmockを漏らさない。
    onTestFinished(() => { replaceState.mockRestore(); pushState.mockRestore(); window.history.replaceState({}, "", "/"); });
    view.rerender(
      <App {...createSimulationAppProps()} apiClient={coreApi}
        llmApiClient={promptLlm}
        sequenceApiClient={sequences}
        assistantEditingApiClient={assistant}
        creationArtifactsApiClient={creationArtifacts}
      />,
    );
    await userEvent.setup().click(within(editor).getByRole("button", { name: /^(アシスタント|Assistant)$/ }));
    expect(await screen.findByText(/Revision 2/)).toBeInTheDocument();
    await waitFor(() => expect(sequences.getSequence).toHaveBeenCalledTimes(3));

    deferNextPoll = true;
    await waitFor(() => expect(pollStarted).toBe(true), { timeout: 3000 });
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Start Chat" }));
    await user.type(screen.getByRole("textbox", { name: "Assistant instruction" }), "Make the lighting warmer");
    await user.click(screen.getByRole("button", { name: "Update prompt" }));
    expect(await screen.findByText(/Prompt updated\. Generate remains a separate action\./)).toBeInTheDocument();
    await waitFor(() => expect(sequences.updateSequence).toHaveBeenCalledTimes(1));

    const assistantInput = vi.mocked(sequences.updateSequence).mock.calls[0][1];
    const revisionEight: SequenceSnapshot = {
      ...current,
      ...assistantInput,
      items: (assistantInput.items as SequenceSnapshot["items"] | undefined) ?? current.items,
      revision: 8,
    };
    await act(async () => {
      assistantMutationResolved = true;
      current = revisionEight;
      resolveAssistantMutation(revisionEight);
      await pendingAssistantMutation;
      await Promise.resolve();
      resolvePoll(initial);
      await pendingPoll;
    });

    expect(await screen.findByText("Assistant changes were applied to the selected scene.")).toBeInTheDocument();
    const currentEditor = screen.getByLabelText("Selected scene editor");
    await waitFor(() => expect(within(currentEditor).getByLabelText("Creative Prompt")).toHaveValue("A quiet opening Make the lighting warmer"));
    const prompt = within(currentEditor).getByLabelText("Creative Prompt");
    await user.clear(prompt);
    await user.type(prompt, "Save after Assistant");
    await user.click(within(currentEditor).getByRole("button", { name: "Save scene" }));
    await waitFor(() => expect(sequences.updateSequence).toHaveBeenCalledTimes(2));
    expect(vi.mocked(sequences.updateSequence).mock.calls[1][1]).toEqual(expect.objectContaining({ revision: 8 }));
    expect(await screen.findByText("Scene saved.")).toBeInTheDocument();

    view.unmount();
    await act(async () => { await new Promise((resolve) => window.setTimeout(resolve, 100)); });
  }, 10_000);

  it("reuses the semantic Canvas group create key when the first Storyboard response is lost", async () => {
    const grouped = groupedCanvasHydration();
    const canvasApi = createFakeCanvasApiClient(grouped);
    const created = storyboardRecord("seq_canvas_storyboard_aaaaaaaa");
    const sequences = storyboardClient([]);
    const createSequence = vi.fn()
      .mockRejectedValueOnce(new Error("response lost"))
      .mockResolvedValueOnce(created);
    sequences.createSequence = createSequence;
    window.history.replaceState({}, "", `/?studio=canvas&canvas=${grouped.canvas.canvasId}`);
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} canvasApiClient={canvasApi} sequenceApiClient={sequences} persistNavigation />);
    expect(await screen.findByRole("heading", { name: "Grouped Canvas" }, { timeout: 3000 })).toBeInTheDocument();
    // Group-to-Storyboard conversion remains an Advanced production-graph
    // action; the primary Canvas keeps its media-first controls focused.
    await openAdvanced(userEvent.setup());
    expect(await screen.findByRole("heading", { name: "Grouped Canvas" }, { timeout: 3000 })).toBeInTheDocument();
    await userEvent.setup().selectOptions(screen.getByLabelText("Canvas group"), "cvg_story_aaaaaaaa");
    await userEvent.setup().click(screen.getByRole("button", { name: "Create Storyboard" }));
    await waitFor(() => expect(createSequence).toHaveBeenCalledTimes(1));
    await userEvent.setup().click(screen.getByRole("button", { name: "Create Storyboard" }));
    await waitFor(() => expect(createSequence).toHaveBeenCalledTimes(2));
    const firstInput = createSequence.mock.calls[0][0];
    const retryInput = createSequence.mock.calls[1][0];
    expect(firstInput.operationIdempotencyKey).toBeTruthy();
    expect(retryInput.operationIdempotencyKey).toBe(firstInput.operationIdempotencyKey);
    expect(retryInput.items).toEqual(expect.arrayContaining([
      expect.objectContaining({
        overrides: expect.objectContaining({ canvas_source: expect.objectContaining({ canvas_id: grouped.canvas.canvasId, revision_id: grouped.revision.revisionId, group_id: "cvg_story_aaaaaaaa" }) }),
        referenceBindings: [expect.objectContaining({ sourceType: "output_version", sourceId: "outv_group_first", sourceChecksum: "output-checksum-aaaaaaaa", assetId: "ast_group_first", outputVersionId: "outv_group_first" })],
      }),
    ]));
    expect(await screen.findByRole("heading", { name: created.title })).toBeInTheDocument();
    view.unmount();
    window.history.replaceState({}, "", "/");
  });

  it("re-identifies a replayed Storyboard Canvas node after an add response is lost", async () => {
    const baseCanvasApi = createFakeCanvasApiClient();
    let createdHydration: CanvasHydration | undefined;
    let firstAddResult: Awaited<ReturnType<typeof baseCanvasApi.createAction>> | undefined;
    let winnerNodeId: string | undefined;
    const canvasApi = {
      ...baseCanvasApi,
      createCanvas: vi.fn(async (input: Parameters<typeof baseCanvasApi.createCanvas>[0]) => {
        if (!createdHydration) {
          const created = await baseCanvasApi.createCanvas(input);
          createdHydration = "revision" in created ? created : await baseCanvasApi.getCanvas(created.canvasId) as CanvasHydration;
        }
        return await baseCanvasApi.getCanvas(createdHydration.canvas.canvasId) as CanvasHydration;
      }),
      createAction: vi.fn(async (canvasId: string, input: Parameters<typeof baseCanvasApi.createAction>[1]) => {
        if (input.action.actionType === "add_node" && !firstAddResult) {
          firstAddResult = await baseCanvasApi.createAction(canvasId, input);
          const after = await baseCanvasApi.getCanvas(canvasId) as CanvasHydration;
          winnerNodeId = after.revision.graph.nodes.at(-1)?.nodeId;
          throw new Error("response lost");
        }
        if (input.action.actionType === "add_node" && firstAddResult) {
          return firstAddResult;
        }
        return baseCanvasApi.createAction(canvasId, input);
      }),
    };
    const sequences = storyboardClient([storyboardRecord()]);
    window.history.replaceState({}, "", "/?studio=storyboard&storyboard=seq_app_storyboard_aaaaaaaa");
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} canvasApiClient={canvasApi} sequenceApiClient={sequences} persistNavigation />);
    expect(await screen.findByLabelText("Storyboard editor")).toBeInTheDocument();

    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Open on Canvas" }));
    await screen.findByText("The Storyboard could not be placed on Canvas.");
    await user.click(screen.getByRole("button", { name: "Open on Canvas" }));

    const canvas = await screen.findByTestId("canvas-workspace");
    expect(within(canvas).getByRole("heading", { name: "App Storyboard", level: 1 })).toBeInTheDocument();
    expect(winnerNodeId).toBeTruthy();
    const addCalls = vi.mocked(canvasApi.createAction).mock.calls.filter(([, input]) => input.action.actionType === "add_node");
    expect(addCalls).toHaveLength(2);
    expect(addCalls[1][1].idempotencyKey).toBe(addCalls[0][1].idempotencyKey);
    expect(addCalls[0][1].action.payload).toEqual(expect.objectContaining({
      storyboard_source: {
        sequence_id: "seq_app_storyboard_aaaaaaaa",
        revision: 1,
      },
    }));
    expect(addCalls[0][1].action).not.toHaveProperty("params");
    const final = await baseCanvasApi.getCanvas(createdHydration!.canvas.canvasId) as CanvasHydration;
    expect(final.revision.graph.nodes.filter((node) => node.nodeId === winnerNodeId)).toHaveLength(1);
    view.unmount();
    window.history.replaceState({}, "", "/");
  });

  it("reuses a Library template intent key after response loss and rotates it after success", async () => {
    const template: SequenceTemplate = { id: "sqt_library_aaaaaaaa", name: "Library Storyboard", summary: "Saved Storyboard template", character: {}, commonPresets: {}, commonOverrides: {}, variables: {}, items: [] };
    const first = storyboardRecord("seq_library_first_aaaaaaaa");
    const second = storyboardRecord("seq_library_second_aaaaaaaa");
    const sequences = storyboardClient([]);
    const instantiateTemplate = vi.fn()
      .mockRejectedValueOnce(new Error("response lost"))
      .mockResolvedValueOnce(first)
      .mockResolvedValueOnce(second);
    sequences.listTemplates = vi.fn(async () => [template]);
    sequences.instantiateTemplate = instantiateTemplate;
    window.history.replaceState({}, "", "/?studio=library&section=templates");
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} sequenceApiClient={sequences} persistNavigation />);
    expect(await screen.findByText(template.name)).toBeInTheDocument();

    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "使う" }));
    await screen.findByText("Storyboard template could not be opened.");
    await user.click(screen.getByRole("button", { name: "使う" }));
    await waitFor(() => expect(instantiateTemplate).toHaveBeenCalledTimes(2));
    const firstKey = instantiateTemplate.mock.calls[0][1]?.operationIdempotencyKey;
    expect(instantiateTemplate.mock.calls[1][1]?.operationIdempotencyKey).toBe(firstKey);
    expect(await screen.findByLabelText("Storyboard editor")).toBeInTheDocument();

    await user.click(screen.getAllByRole("button", { name: /^(素材|ライブラリ|Library)$/ })[0]);
    await user.click(await screen.findByRole("tab", { name: /Templates/ }));
    await user.click(screen.getByRole("button", { name: "使う" }));
    await waitFor(() => expect(instantiateTemplate).toHaveBeenCalledTimes(3));
    expect(instantiateTemplate.mock.calls[2][1]?.operationIdempotencyKey).not.toBe(firstKey);
    view.unmount();
    window.history.replaceState({}, "", "/");
  });

  it("opens the Project landing from a deep link and returns to the current surface", async () => {
    const user = userEvent.setup();
    window.history.replaceState({}, "", "/?studio=projects");
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} persistNavigation />);
    expect(await screen.findByRole("dialog", { name: "Your projects" })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("button", { name: "Open current project" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Open current project" }));
    expect(await screen.findByRole("textbox", { name: "Prompt" })).toBeInTheDocument();
    expect(window.location.search).toContain("studio=create");
    view.unmount();
    window.history.replaceState({}, "", "/");
  });

  it("clears project-owned deep links when switching to another project", async () => {
    const user = userEvent.setup();
    const projectApi = createFakeProjectApiClient({
      projects: [
        { projectId: "prj_fake_scope", workspaceId: "wsp_fake_scope", label: "Project A", createdAt: "2026-08-01T00:00:00Z" },
        { projectId: "prj_second_scope", workspaceId: "wsp_fake_scope", label: "Project B", createdAt: "2026-08-02T00:00:00Z" },
      ],
      session: { workspaceId: "wsp_fake_scope", projectId: "prj_fake_scope", principalId: "usr_fake_scope" },
    });
    window.history.replaceState({}, "", "/?studio=canvas&canvas=cvs_fake_studio");
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} projectApiClient={projectApi} canvasApiClient={createFakeCanvasApiClient()} persistNavigation />);
    expect(await screen.findByRole("heading", { name: "MiniMax production canvas" })).toBeInTheDocument();

    await user.click(screen.getAllByRole("button", { name: "Open Projects" })[0]);
    expect(await screen.findByRole("dialog", { name: "Your projects" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Switch to project" }));
    await waitFor(() => expect(window.location.search).toBe("?studio=create&surface=image-generate"));
    expect(window.location.search).not.toContain("cvs_fake_studio");
    view.unmount();
    window.history.replaceState({}, "", "/");
  });

  it("keeps nested Project controls and Advanced sub-surfaces in the URL", async () => {
    window.history.replaceState({}, "", "/?studio=create&surface=image-generate");
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} persistNavigation />);
    fireEvent.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(動画|Video)$/ }));
    expect(window.location.search).toContain("surface=video-generate");
    fireEvent.click(await screen.findByRole("tab", { name: "MiniMax H3" }));
    expect(window.location.search).toContain("surface=video-director");
    expect(window.location.search).not.toContain("video=");
    expect(screen.getByRole("tab", { name: "MiniMax H3" })).toHaveAttribute("aria-selected", "true");

    window.history.replaceState({}, "", "/?studio=create&surface=video-director&tab=video&video=h3");
    fireEvent.popState(window);
    expect(await screen.findByText(/Unsupported Studio URL/i)).toBeInTheDocument();
    expect(window.location.search).toBe("?studio=create&surface=video-director&tab=video&video=h3");

    view.unmount();
    window.history.replaceState({}, "", "/?studio=create&surface=video-director");
    const resumed = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} persistNavigation />);
    const projectNav = screen.getByRole("navigation", { name: "Global" });
    fireEvent.click(within(projectNav).getByRole("button", { name: /^(素材|ライブラリ|Library)$/ }));
    fireEvent.click(await screen.findByRole("tab", { name: /Assets/ }));
    expect(window.location.search).toContain("studio=library");
    expect(window.location.search).toContain("section=assets");
    fireEvent.click(within(projectNav).getByRole("button", { name: /^(キャンバス|Canvas)$/ }));
    expect(window.location.search).toContain("studio=canvas");
    expect(within(projectNav).getByRole("button", { name: /^(キャンバス|Canvas)$/ })).toHaveAttribute("aria-current", "page");
    fireEvent.click(within(projectNav).getByRole("button", { name: /^(詳細設定|Advanced)$/ }));
    fireEvent.click(await screen.findByRole("tab", { name: /^Pipeline\b/ }));
    expect(window.location.search).toContain("studio=advanced");
    expect(window.location.search).toContain("advanced=pipeline");
    expect(within(projectNav).getByRole("button", { name: /^(キャンバス|Canvas)$/ })).not.toHaveAttribute("aria-current");
    expect(within(projectNav).getByRole("button", { name: /^(アクティビティ|Activity)$/ })).not.toHaveAttribute("aria-current");
    fireEvent.click(await screen.findByRole("tab", { name: /^Retrieval\b/ }));
    expect(window.location.search).toContain("studio=advanced");
    expect(window.location.search).toContain("advanced=retrieval");
    expect(within(projectNav).getByRole("button", { name: /^(アクティビティ|Activity)$/ })).toHaveAttribute("aria-current", "page");

    fireEvent.click(within(projectNav).getByRole("button", { name: /^(設定|Settings)$/ }));
    fireEvent.click(await screen.findByRole("button", { name: /^(スタジオに戻る|Back to Studio)$/ }));
    expect(window.location.search).toContain("studio=create");
    resumed.unmount();
    window.history.replaceState({}, "", "/");
  });

  it("keeps Activity counts aligned with the canonical job status categories", async () => {
    const core = createFakeCoreApiClient();
    const now = "2026-08-08T00:00:00Z";
    const makeJob = (id: string, status: Job["status"]): Job => ({ id, status, progress: status === "succeeded" ? 100 : 10, prompt: id, profile: "Image generation", seed: 1, createdAt: now, outputKind: "image" });
    core.listJobsPage = vi.fn(async () => ({ items: [makeJob("draft", "draft"), makeJob("queued", "queued"), makeJob("running", "running"), makeJob("failed", "failed")], hasMore: false }));
    window.history.replaceState({}, "", "/?studio=advanced&advanced=diagnostics");
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} persistNavigation />);
    const queue = within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(キュー|Queue)$/ });
    await waitFor(() => expect(queue).toHaveTextContent("2"));
    window.history.replaceState({}, "", "/");
  });

  it("restores canonical Retrieval and Create modes without stale URL keys", async () => {
    window.history.replaceState({}, "", "/?studio=advanced&advanced=retrieval");
    const view = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} persistNavigation />);
    expect(await screen.findByTestId("retrieval-workspace")).toBeInTheDocument();

    window.history.replaceState({}, "", "/?studio=advanced&advanced=diagnostics");
    fireEvent.popState(window);
    expect(await screen.findByText(/Know what is ready/i)).toBeInTheDocument();

    window.history.replaceState({}, "", "/?studio=core&mode=compose");
    fireEvent.popState(window);
    expect(await screen.findByText(/Unsupported Studio URL/i)).toBeInTheDocument();
    expect(window.location.search).toBe("?studio=core&mode=compose");
    view.unmount();
    window.history.replaceState({}, "", "/?studio=library&section=assets");
    const resumed = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} persistNavigation />);
    expect(await screen.findByRole("tab", { name: /Assets/ })).toHaveAttribute("aria-selected", "true");
    resumed.unmount();
    view.unmount();
    window.history.replaceState({}, "", "/");
  });

  it("opens scoped Handoff and Case tools from Activity and the mobile More sheet", async () => {
    const core = createFakeCoreApiClient();
    const { container } = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} />);
    fireEvent.click(screen.getByRole("button", { name: /^(詳細設定|Advanced)$/ }));
    fireEvent.click(await screen.findByRole("tab", { name: /Diagnostics/i }));
    const handoff = await screen.findByRole("button", { name: "Open Handoff" });
    await waitFor(() => expect(handoff).toBeEnabled());
    fireEvent.click(handoff);
    expect(await screen.findByTestId("handoff-drawer")).toHaveAttribute("data-layout", "desktop-drawer-mobile-sheet");
    fireEvent.click(screen.getByRole("button", { name: "Close handoff" }));
    fireEvent.click(screen.getByRole("button", { name: "Open Case Bundles" }));
    expect(await screen.findByTestId("case-bundle-workspace")).toBeInTheDocument();
    const mobileNav = container.querySelector(".studio-navigation")!;
    fireEvent.click(within(mobileNav as HTMLElement).getByRole("button", { name: /^(詳細設定|Advanced)$/ }));
    fireEvent.click(await screen.findByRole("button", { name: /^(インスペクター|Inspector)$/ }));
    expect(screen.getByRole("button", { name: "External Handoff" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Case Bundle" })).toBeEnabled();
    fireEvent.click(screen.getByRole("button", { name: "Case Bundle" }));
    expect(await screen.findByTestId("case-bundle-workspace")).toBeInTheDocument();
    expect(Array.from({ length: window.localStorage.length }, (_, index) => window.localStorage.key(index))).not.toContain("refresh_token");
  });

  it("does not label explicitly connected transfer clients as simulation", async () => {
    const user = userEvent.setup();
    const scope = { workspaceId: "wsp_fake_scope", projectId: "prj_fake_scope", principalId: "usr_fake_scope" };
    const handoffApiClient = { ...createFakeHandoffApiClient({ scope }), simulation: false as const };
    const caseApiClient = { ...createFakeCaseApiClient({ scope }), simulation: false as const };
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={createFakeCoreApiClient()} handoffApiClient={handoffApiClient} caseApiClient={caseApiClient} />);
    await openAdvanced(user);
    await user.click(screen.getByRole("tab", { name: /Diagnostics/i }));
    const handoff = await screen.findByRole("button", { name: "Open Handoff" });
    await waitFor(() => expect(handoff).toBeEnabled());
    await user.click(handoff);
    expect(screen.queryByRole("note", { name: /simulation/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/fake protocol evidence/i)).not.toBeInTheDocument();
  });

  it("shows an explicit unavailable state when the revision Assistant client is absent", async () => {
    const user = userEvent.setup();
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    await user.click(screen.getByRole("button", { name: /^(アシスタント|Assistant)$/ }));
    const dialog = await screen.findByRole("dialog", { name: "Assistant and Inspector" });
    expect(within(dialog).getByRole("status", { name: "Assistant capability unavailable" })).toHaveTextContent(/Assistant is unavailable/i);
    expect(within(dialog).queryByRole("button", { name: "Build plan" })).not.toBeInTheDocument();
    await user.click(within(dialog).getByRole("tab", { name: "Inspector" }));
    expect(screen.getByText(/現在のワークスペース/i)).toBeInTheDocument();
  });

  it("does not report a successful queue refresh when a list source is unavailable", async () => {
    const user = userEvent.setup();
    const core = createFakeCoreApiClient();
    const coreWithList = core as typeof core & { listJobsPage: typeof core.listJobsPage };
    vi.spyOn(coreWithList, "listJobsPage").mockRejectedValue(new Error("503"));
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={coreWithList} />);
    await user.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(キュー|Queue)$/ }));
    await user.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(キュー|Queue)$/ }));
    await user.click(screen.getByRole("button", { name: /reload queue/i }));
    expect(await screen.findByText(/queue refresh incomplete/i)).toBeInTheDocument();
    expect(screen.queryByText(/^Queue refreshed$/i)).not.toBeInTheDocument();
  });

  it("integrates Pipeline into Create and mirrors its Run in the shared queue and Gallery", async () => {
    const user = userEvent.setup();
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    await openAdvanced(user);
    await user.click(screen.getByRole("tab", { name: /Diagnostics/i }));
    await user.click(screen.getByRole("tab", { name: /^Pipeline\b/i }));
    expect(screen.getByTestId("pipeline-workspace")).toBeInTheDocument();
    await user.click(screen.getByLabelText("Manual operation (no LLM)"));
    await user.click(screen.getByRole("button", { name: "Run manually" }));
    expect(await screen.findByRole("article", { name: /Stage 1/i })).toBeInTheDocument();
    await user.click(screen.getAllByRole("button", { name: /^(素材|ライブラリ|Library)$/i })[0]);
    await openGeneratedReview(user);
    expect(await screen.findByRole("region", { name: "Linked Pipeline output" })).toHaveTextContent(/Pipeline output ready/i);
  });

  it("keeps an explicitly injected simulation Pipeline client runnable", async () => {
    const user = userEvent.setup();
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} pipelineApiClient={createFakePipelineApiClient()} />);
    await openAdvanced(user);
    await user.click(screen.getByRole("tab", { name: /^Pipeline\b/i }));
    await user.click(screen.getByRole("checkbox", { name: /Manual operation/i }));
    await user.click(screen.getByRole("button", { name: "Run manually" }));
    expect(await screen.findByRole("article", { name: /Stage 1/i })).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("keeps the user-started Pipeline Run current when App history resolves late", async () => {
    const user = userEvent.setup();
    const simulationProps = createSimulationAppProps();
    const pipeline = createFakePipelineApiClient();
    const pattern = simulationProps.pipelineSimulationPatterns![0];
    const identity = simulationProps.pipelineSimulationIdentities![0];
    const plan = await pipeline.createPlan({
      patternRef: { refType: "pattern", refId: pattern.id, checksum: pattern.checksum! },
      stageContracts: simulationProps.pipelineStageContracts!,
      name: "Three-stage Generation Pipeline",
      idempotencyKey: "app-late-restore-plan",
    });
    const fixture = await pipeline.createRun({
      pipelineId: plan.pipelineId,
      identityRef: { refType: "identity", refId: identity.id, checksum: identity.checksum! },
      idempotencyKey: "app-late-restore-fixture",
      execute: false,
    });
    const staleRun: PipelineRun = { ...fixture, pipelineRunId: "prun_stale_restore", runId: "run_stale_restore", status: "running" };
    const userRun: PipelineRun = { ...fixture, pipelineRunId: "prun_user_started", runId: "run_user_started", status: "running" };
    const completedUserRun: PipelineRun = { ...userRun, status: "succeeded" };
    let releaseAppList: ((page: PipelinePage<PipelineRun>) => void) | undefined;
    pipeline.listRuns = vi.fn((): Promise<PipelinePage<PipelineRun>> => {
      if (!releaseAppList) return new Promise((resolve) => { releaseAppList = resolve; });
      return Promise.resolve({ items: [] });
    });
    pipeline.createRun = vi.fn(async () => userRun);
    pipeline.getRun = vi.fn(async (pipelineRunId: string): Promise<PipelineRun> => pipelineRunId === userRun.pipelineRunId ? completedUserRun : staleRun);

    render(<App {...simulationProps} pipelineApiClient={pipeline} />);
    await waitFor(() => expect(pipeline.listRuns).toHaveBeenCalledTimes(1));
    await openAdvanced(user);
    await user.click(screen.getByRole("tab", { name: /^Pipeline\b/i }));
    await user.click(screen.getByRole("checkbox", { name: /Manual operation/i }));
    await user.click(screen.getByRole("button", { name: "Run manually" }));
    expect(await screen.findByRole("article", { name: /Stage 1/i })).toBeInTheDocument();
    expect(releaseAppList).toBeDefined();
    releaseAppList!({ items: [staleRun] });
    await waitFor(() => expect(pipeline.getRun).toHaveBeenCalledWith(userRun.pipelineRunId), { timeout: 3500 });
    expect(pipeline.getRun).not.toHaveBeenCalledWith(staleRun.pipelineRunId);
  });

  it("does not re-arm a restored active Pipeline Run when Create replays the same identity", async () => {
    const user = userEvent.setup();
    window.localStorage.setItem(COMPLETION_SOUND_STORAGE_KEY, "true");
    const simulationProps = createSimulationAppProps();
    const pipeline = createFakePipelineApiClient();
    const pattern = simulationProps.pipelineSimulationPatterns![0];
    const identity = simulationProps.pipelineSimulationIdentities![0];
    const plan = await pipeline.createPlan({
      patternRef: { refType: "pattern", refId: pattern.id, checksum: pattern.checksum! },
      stageContracts: simulationProps.pipelineStageContracts!,
      name: "Three-stage Generation Pipeline",
      idempotencyKey: "same-id-replay-plan",
    });
    const fixture = await pipeline.createRun({
      pipelineId: plan.pipelineId,
      identityRef: { refType: "identity", refId: identity.id, checksum: identity.checksum! },
      idempotencyKey: "same-id-replay-run",
      execute: false,
    });
    const active: PipelineRun = { ...fixture, pipelineRunId: "prun_same_id_replay", runId: "run_same_id_replay", status: "running" };
    const terminal: PipelineRun = { ...active, status: "succeeded" };
    let terminalReady = false;
    pipeline.listRuns = vi.fn(async () => ({ items: [active] }));
    pipeline.createRun = vi.fn(async () => {
      terminalReady = true;
      return active;
    });
    pipeline.getRun = vi.fn(async () => terminalReady ? terminal : active);

    render(<App {...simulationProps} pipelineApiClient={pipeline} />);
    await waitFor(() => expect(pipeline.listRuns).toHaveBeenCalled());
    await openAdvanced(user);
    await user.click(screen.getByRole("tab", { name: /^Pipeline\b/i }));
    await user.click(screen.getByRole("checkbox", { name: /Manual operation/i }));
    await user.click(screen.getByRole("button", { name: "Run manually" }));
    expect(await screen.findByRole("article", { name: /Stage 1/i })).toBeInTheDocument();
    await waitFor(() => expect(pipeline.getRun).toHaveBeenCalledWith(active.pipelineRunId), { timeout: 3500 });
    expect(completionSoundHarness.play).not.toHaveBeenCalled();
  });

  it("hydrates shared Pipeline run history at App scope without mounting Create", async () => {
    const user = userEvent.setup();
    const pipeline = createFakePipelineApiClient();
    await pipeline.createRun({ pipelineId: "pip_app_reload", identityRef: { refType: "identity", refId: "idv_app_reload", checksum: "e".repeat(64) }, idempotencyKey: "pipeline-app-reload-0001", seed: 12 });
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} pipelineApiClient={pipeline} />);
    await user.click(screen.getAllByRole("button", { name: /^(素材|ライブラリ|Library)$/i })[0]);
    await openGeneratedReview(user);
    expect(await screen.findByRole("region", { name: "Linked Pipeline output" })).toHaveTextContent(/Pipeline output ready/i);
  });

  it("opens Retrieval search from Activity and keeps Analytics reachable from Lab", async () => {
    const user = userEvent.setup();
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    await openAdvanced(user);
    await user.click(screen.getByRole("tab", { name: /Diagnostics/i }));
    await user.click(screen.getAllByRole("button", { name: "Open Retrieval" })[0]);
    expect(await screen.findByTestId("retrieval-workspace")).toBeInTheDocument();
    await openAdvanced(user);
    await user.click(screen.getByRole("tab", { name: /Diagnostics/i }));
    await user.click(screen.getAllByRole("button", { name: "Open Analytics" })[0]);
    await user.click(screen.getByRole("tab", { name: "Analytics" }));
    expect(await screen.findByTestId("retrieval-analytics-panel")).toBeInTheDocument();
  });

  it("projects a successful video output into an evaluation snapshot and reuses it after reload", () => {
    const video: VideoJob = {
      id: "vjob_eval_projection",
      status: "succeeded",
      progress: 100,
      label: "Video evaluation source",
      createdAt: "2026-08-08T00:20:00Z",
      updatedAt: "2026-08-08T00:20:01Z",
      output: {
        assetRoute: "/api/v1/assets/ast_eval_projection/content",
        label: "Video evaluation source",
        outputVersionId: "outv_eval_projection",
        runId: "run_eval_projection",
        assetId: "ast_eval_projection",
        checksum: "a".repeat(64),
        mimeType: "video/mp4",
        immutable: true,
      },
    };
    const unrelatedImage: CoreGalleryItem = { id: "gal_unrelated_image", favorite: false, stage: "final", createdAt: "2026-08-08T00:20:00Z" };
    const snapshot = resolveEvaluationSourceSnapshot(video.id, undefined, video, [unrelatedImage]);
    expect(snapshot).toMatchObject({ sourceType: "output_version", sourceId: "outv_eval_projection", outputVersionId: "outv_eval_projection", backingAssetId: "ast_eval_projection", runId: "run_eval_projection", checksum: "a".repeat(64), mediaType: "video" });
    if (!snapshot) throw new Error("video evaluation source snapshot was not projected");
    const reloadedEvaluation: EvaluationInput = { jobId: "outv_eval_projection", decision: "maybe", notes: "", dimensions: { identity: 0, composition: 0, lighting: 0 }, favorite: false, winner: false, sourceSnapshot: snapshot };
    expect(evaluationForVideo(video, { "outv_eval_projection": reloadedEvaluation })?.jobId).toBe("outv_eval_projection");
  });

  it("preserves authoritative Creation owner fields only within the same immutable revision", () => {
    const scoped: CreationArtifact = { id: "pdr_owner_scope", media: "image", label: "Detail", prompt: "Synthetic", status: "edited", revisionId: "prv_owner_scope", revisionChecksum: "a".repeat(64), revision: 2, references: [], settings: {}, outputIds: [], outputCount: 0, createdAt: "2026-11-06T00:00:00Z", updatedAt: "2026-11-06T00:00:00Z", workspaceId: "workspace", projectId: "project-A" };
    const legacy = { ...scoped, label: "Newer list name", updatedAt: "2026-11-06T00:01:00Z" };
    delete legacy.workspaceId;
    delete legacy.projectId;
    const sibling = { ...legacy, id: "pdr_sibling_scope" };
    const detailThenList = retainSelectedCreationArtifact([scoped], [sibling, legacy], scoped.id);
    expect(detailThenList.map((item) => item.id)).toEqual([sibling.id, scoped.id]);
    expect(detailThenList[0]).toBe(sibling);
    expect(detailThenList[1]).toMatchObject({ workspaceId: "workspace", projectId: "project-A", label: "Newer list name" });
    expect(retainSelectedCreationArtifact([legacy], [scoped], scoped.id)[0]).toMatchObject({ workspaceId: "workspace", projectId: "project-A", label: "Newer list name" });
    const partial = { ...legacy, workspaceId: "workspace" };
    expect(retainSelectedCreationArtifact([scoped], [partial], scoped.id)[0]).toMatchObject({ workspaceId: "workspace", projectId: "project-A" });
    const conflict = { ...legacy, workspaceId: "other-workspace" };
    expect(retainSelectedCreationArtifact([scoped], [conflict], scoped.id)[0]).toBe(conflict);
    expect(retainSelectedCreationArtifact([scoped], [conflict], scoped.id)[0]).not.toHaveProperty("projectId");
    const newer = { ...legacy, revision: 3, revisionId: "prv_new_owner_scope", revisionChecksum: "b".repeat(64) };
    expect(retainSelectedCreationArtifact([scoped], [newer], scoped.id)[0]).toBe(newer);
    expect(retainSelectedCreationArtifact([scoped], [newer], scoped.id)[0]).not.toHaveProperty("workspaceId");
  });

  it("retains a just-created selected Creation document when a late list omits it", () => {
    const selectedId = "pdr_new_selected";
    const olderId = "pdr_existing";
    expect(retainSelectedCreationArtifact([{ id: selectedId, media: "image", label: "New image" } as never], [{ id: olderId, media: "image", label: "Existing image" } as never], selectedId).map((item) => item.id)).toEqual([selectedId, olderId]);
  });

  it("retains a selected CAS head across a lower late list without disturbing server ordering", () => {
    const selected: CreationArtifact = { id: "pdr_fresh_selected", media: "video", label: "Fresh", prompt: "Saved prompt", negative: "Saved negative", status: "edited", revisionId: "prv_fresh", revisionChecksum: "a".repeat(64), revision: 8, references: [{ reference_id: "ast_saved", checksum: "b".repeat(64), role: "first_frame", source_type: "asset" }], settings: { seed: 8 }, outputIds: [], outputCount: 0, createdAt: "", updatedAt: "" };
    const stale: CreationArtifact = { ...selected, label: "Stale", prompt: "Old prompt", negative: "Old negative", revisionId: "prv_stale", revisionChecksum: "c".repeat(64), revision: 7, references: [], settings: { seed: 7 } };
    const sibling: CreationArtifact = { ...selected, id: "pdr_server_sibling", label: "Sibling", prompt: "Sibling prompt", revisionId: "prv_sibling", revisionChecksum: "d".repeat(64), revision: 3 };
    const reconciled = retainSelectedCreationArtifact([selected], [sibling, stale], selected.id);
    expect(reconciled).toEqual([sibling, selected]);
    expect(reconciled[1]).toBe(selected);
  });

  it("accepts a newer or same-revision server list even when the checksum is unchanged or differs", () => {
    const current: CreationArtifact = { id: "pdr_revision_authority", media: "image", label: "Current", prompt: "Current", status: "edited", revisionId: "prv_current", revisionChecksum: "a".repeat(64), revision: 7, references: [], settings: { seed: 7 }, outputIds: [], outputCount: 0, createdAt: "", updatedAt: "" };
    const newerSameChecksum: CreationArtifact = { ...current, label: "Newer no-op", prompt: "Newer no-op", revisionId: "prv_newer", revision: 8 };
    const sameRevisionDifferentChecksum: CreationArtifact = { ...current, label: "Server equal revision", revisionId: "prv_server_equal", revisionChecksum: "b".repeat(64) };
    expect(retainSelectedCreationArtifact([current], [newerSameChecksum], current.id)[0]).toBe(newerSameChecksum);
    expect(retainSelectedCreationArtifact([current], [sameRevisionDifferentChecksum], current.id)[0]).toBe(sameRevisionDifferentChecksum);
    const renamed = { ...current, label: "Renamed", updatedAt: "2026-11-04T01:00:00Z" };
    expect(retainSelectedCreationArtifact([renamed], [current], current.id)).toEqual([renamed]);
    expect(retainSelectedCreationArtifact([current], [renamed], current.id)).toEqual([renamed]);
  });

  it("keeps a CAS-saved video pin through a late lower list before the primary Generate plan", async () => {
    const selectedId = "pdr_late_save_generate";
    const oldArtifact: CreationArtifact = { id: selectedId, media: "video", label: "Late save video", prompt: "Old prompt", negative: "Old negative", status: "edited", revisionId: "prv_late_save_7", revisionChecksum: "a".repeat(64), revision: 7, references: [{ reference_id: "ast_old", checksum: "b".repeat(64), role: "first_frame", source_type: "asset" }], settings: { seed: 7, workflow: "workflow.video.general", render_profile: "profile.video.simulation", generation_model: "model.video.simulation" }, outputIds: [], outputCount: 0, createdAt: "2026-10-15T00:00:00Z", updatedAt: "2026-10-15T00:00:00Z" };
    const savedArtifact: CreationArtifact = { ...oldArtifact, prompt: "Saved prompt", negative: "Saved negative", revisionId: "prv_late_save_8", revisionChecksum: "c".repeat(64), revision: 8, references: [{ reference_id: "ast_saved", checksum: "d".repeat(64), role: "first_frame", source_type: "asset" }], settings: { seed: 8, workflow: "workflow.video.general", render_profile: "profile.video.simulation", generation_model: "model.video.simulation" } };
    const libraryAssets: LibraryAsset[] = ["ast_old", "ast_saved"].map((assetId) => ({ assetId, label: assetId, mediaType: "picture", mimeType: "image/png", state: "ready", checksum: assetId === "ast_saved" ? "d".repeat(64) : "b".repeat(64), contentUrl: `/api/v1/assets/${assetId}/content` }));
    let listCalls = 0;
    let resolveLateList: ((items: CreationArtifact[]) => void) | undefined;
    const lateList = new Promise<CreationArtifact[]>((resolve) => { resolveLateList = resolve; });
    const creationArtifactsApiClient: CreationArtifactsApiClient = {
      list: vi.fn(async () => { listCalls += 1; return listCalls === 1 ? [oldArtifact] : lateList; }),
      create: vi.fn(),
      rename: vi.fn(),
      save: vi.fn(async (id, input) => {
        expect(id).toBe(selectedId);
        expect(input.expectedRevisionId).toBe(oldArtifact.revisionId);
        expect(input.expectedRevisionChecksum).toBe(oldArtifact.revisionChecksum);
        return savedArtifact;
      }),
    };
    const videoApiClient = createFakeVideoApiClient();
    const coreApiClient = createFakeCoreApiClient();
    vi.spyOn(coreApiClient, "listAssetsPage").mockResolvedValue({ items: libraryAssets, hasMore: false });
    const createPlan = vi.spyOn(videoApiClient, "createManualPlan");
    const previewPlan = vi.spyOn(videoApiClient, "previewPlan");
    const simulationProps = createSimulationAppProps({
      assistantEditingApiClient: undefined,
      assistantArtifactId: selectedId,
      assistantArtifactMedia: "video",
      creationArtifactsApiClient,
      coreApiClient,
      videoApiClient,
    });
    let latestLLMProps: LLMWorkspaceModule.LLMWorkspaceProps | undefined;
    let latestVideoProps: VideoWorkspaceModule.VideoWorkspaceProps | undefined;
    const originalLLMWorkspace = LLMWorkspaceModule.LLMWorkspace;
    const originalVideoWorkspace = VideoWorkspaceModule.VideoWorkspace;
    const llmObserver = vi.spyOn(LLMWorkspaceModule, "LLMWorkspace").mockImplementation((props) => { latestLLMProps = props; return originalLLMWorkspace(props); });
    const videoObserver = vi.spyOn(VideoWorkspaceModule, "VideoWorkspace").mockImplementation((props) => { latestVideoProps = props; return originalVideoWorkspace(props); });
    try {
      render(<App {...simulationProps} />);
      await waitFor(() => expect(latestLLMProps?.activeCreationArtifact?.revision).toBe(7), { timeout: 10000 });
      await waitFor(() => expect(latestVideoProps?.creationArtifactRevisionId).toBe(oldArtifact.revisionId), { timeout: 10000 });

      await act(async () => {
        latestVideoProps?.onJobChange?.({ id: "vjob_late_artifact_list", status: "succeeded", progress: 100, label: "Late artifact list", createdAt: "2026-10-15T00:00:01Z", updatedAt: "2026-10-15T00:00:02Z" }, { origin: "poll" });
      });
      await waitFor(() => expect(creationArtifactsApiClient.list).toHaveBeenCalledTimes(2), { timeout: 10000 });

      await act(async () => {
        const saved = await latestLLMProps?.onCreationArtifactSave?.(oldArtifact, savedArtifact.prompt!, { negative: savedArtifact.negative, references: savedArtifact.references, settings: savedArtifact.settings });
        expect(saved).toEqual(savedArtifact);
      });
      await waitFor(() => expect(latestLLMProps?.activeCreationArtifact?.revisionId).toBe(savedArtifact.revisionId), { timeout: 10000 });
      resolveLateList?.([oldArtifact]);
      await lateList;
      await waitFor(() => {
        expect(latestLLMProps?.activeCreationArtifact).toMatchObject({ id: selectedId, revision: 8, revisionId: savedArtifact.revisionId, revisionChecksum: savedArtifact.revisionChecksum, prompt: savedArtifact.prompt, negative: savedArtifact.negative, references: savedArtifact.references, settings: savedArtifact.settings });
        expect(latestVideoProps?.creationArtifactRevisionId).toBe(savedArtifact.revisionId);
        expect(latestVideoProps?.creationArtifactRevisionChecksum).toBe(savedArtifact.revisionChecksum);
        expect(latestVideoProps?.currentPrompt).toBe(savedArtifact.prompt);
        expect(latestVideoProps?.creationArtifactReferences).toEqual(savedArtifact.references);
        expect(latestVideoProps?.creationArtifactSettings).toEqual(expect.objectContaining(savedArtifact.settings));
      }, { timeout: 10000 });

      await waitFor(() => expect(latestLLMProps?.creationArtifactsBusy).toBe(false), { timeout: 10000 });
      await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled(), { timeout: 10000 });
      await act(async () => { await latestVideoProps?.primaryGenerateRef?.current?.(); });
      expect(createPlan).toHaveBeenCalledWith(expect.objectContaining({ prompt: savedArtifact.prompt, creationArtifactPin: { artifactId: selectedId, revisionId: savedArtifact.revisionId, revisionChecksum: savedArtifact.revisionChecksum } }));
      expect(previewPlan).toHaveBeenCalledTimes(1);
    } finally {
      llmObserver.mockRestore();
      videoObserver.mockRestore();
    }
  }, 30000);

  it("syncs a newer server prompt only while the local Creation prompt is clean", async () => {
    const selectedId = "pdr_server_prompt_refresh";
    const oldArtifact: CreationArtifact = { id: selectedId, media: "image", label: "Prompt refresh", prompt: "Prompt A", negative: "Negative A", status: "edited", revisionId: "prv_prompt_7", revisionChecksum: "a".repeat(64), revision: 7, references: [], settings: { seed: 7 }, outputIds: [], outputCount: 0, createdAt: "2026-10-15T00:00:00Z", updatedAt: "2026-10-15T00:00:00Z" };
    const cleanRefresh: CreationArtifact = { ...oldArtifact, prompt: "Prompt B", negative: "Negative B", revisionId: "prv_prompt_8", revisionChecksum: "b".repeat(64), revision: 8, settings: { seed: 8 } };
    const dirtyRefresh: CreationArtifact = { ...cleanRefresh, prompt: "Prompt D", revisionId: "prv_prompt_9", revisionChecksum: "c".repeat(64), revision: 9, settings: { seed: 9 } };
    let listCalls = 0;
    let resolveCleanRefresh: ((items: CreationArtifact[]) => void) | undefined;
    let resolveDirtyRefresh: ((items: CreationArtifact[]) => void) | undefined;
    const cleanList = new Promise<CreationArtifact[]>((resolve) => { resolveCleanRefresh = resolve; });
    const dirtyList = new Promise<CreationArtifact[]>((resolve) => { resolveDirtyRefresh = resolve; });
    const creationArtifactsApiClient: CreationArtifactsApiClient = {
      list: vi.fn(async () => {
        listCalls += 1;
        if (listCalls === 1) return [oldArtifact];
        if (listCalls === 2) return cleanList;
        return dirtyList;
      }),
      create: vi.fn(),
      rename: vi.fn(),
      save: vi.fn(),
    };
    const simulationProps = createSimulationAppProps({ assistantEditingApiClient: undefined, assistantArtifactId: selectedId, assistantArtifactMedia: "image", creationArtifactsApiClient });
    let latestProps: LLMWorkspaceModule.LLMWorkspaceProps | undefined;
    const originalLLMWorkspace = LLMWorkspaceModule.LLMWorkspace;
    const observer = vi.spyOn(LLMWorkspaceModule, "LLMWorkspace").mockImplementation((props) => { latestProps = props; return originalLLMWorkspace(props); });
    const refreshJob = (id: string): Job => ({ id, status: "succeeded", progress: 100, prompt: "Refresh trigger", profile: "Image generation", createdAt: "2026-10-15T00:00:00Z", outputKind: "image" });
    try {
      render(<App {...simulationProps} />);
      await waitFor(() => expect(latestProps?.activeCreationArtifact?.revision).toBe(7), { timeout: 10000 });
      await waitFor(() => expect(latestProps?.prompt).toBe(oldArtifact.prompt), { timeout: 10000 });

      await act(async () => { latestProps?.onImageJobChange?.(refreshJob("run_prompt_refresh_clean"), { origin: "poll" }); });
      await waitFor(() => expect(creationArtifactsApiClient.list).toHaveBeenCalledTimes(2), { timeout: 10000 });
      resolveCleanRefresh?.([cleanRefresh]);
      await cleanList;
      await waitFor(() => {
        expect(latestProps?.activeCreationArtifact?.revision).toBe(8);
        expect(latestProps?.prompt).toBe(cleanRefresh.prompt);
      }, { timeout: 10000 });

      await act(async () => { latestProps?.setPrompt("Dirty local prompt"); });
      await waitFor(() => expect(latestProps?.prompt).toBe("Dirty local prompt"), { timeout: 10000 });
      await act(async () => { latestProps?.onImageJobChange?.(refreshJob("run_prompt_refresh_dirty"), { origin: "poll" }); });
      await waitFor(() => expect(creationArtifactsApiClient.list).toHaveBeenCalledTimes(3), { timeout: 10000 });
      resolveDirtyRefresh?.([dirtyRefresh]);
      await dirtyList;
      await waitFor(() => expect(latestProps?.activeCreationArtifact?.revision).toBe(9), { timeout: 10000 });
      expect(latestProps?.prompt).toBe("Dirty local prompt");
    } finally {
      observer.mockRestore();
    }
  }, 30000);

  it("accepts an image History snapshot only for the exact Run, OutputVersion, Asset, and checksum", () => {
    const output = { media: "image" as const, status: "succeeded" as const, runId: "run_history_identity", outputVersionId: "outv_history_identity", assetId: "ast_history_identity", checksum: "a".repeat(64), createdAt: "2026-10-15T00:00:00Z", updatedAt: "2026-10-15T00:00:00Z" };
    const snapshot = { settings: { cfg: 5 }, prompt: "History draft", postprocess: { outputChecksum: output.checksum } };
    const job: Job = { id: output.runId, status: "succeeded", progress: 100, prompt: "History actual", profile: "Image generation", createdAt: output.createdAt, outputKind: "image", assetId: output.assetId, outputVersionId: output.outputVersionId, generationSnapshot: snapshot };
    expect(resolveImageHistorySnapshot(output, job)).toBe(snapshot);
    expect(resolveImageHistorySnapshot({ ...output, outputVersionId: "outv_other" }, job)).toBeUndefined();
    expect(resolveImageHistorySnapshot({ ...output, checksum: "b".repeat(64) }, job)).toBeUndefined();
  });

  it("protects legacy embedded recommendation prompts when immutable recommendation pins are absent", () => {
    const metadata = imageSnapshotToMetadata({
      presetIds: ["pst_embedded_recommendation_12345678"],
      prompt: "provider actual prompt",
      draftPrompt: "preset plus recommendation draft",
      recommendationTrace: [{ resourceKind: "model", resourceId: "ims_fake_model_12345678", effectivePromptEnabled: true, positiveOverlay: "embedded recommendation" }],
      recommendationPresetRefs: [],
      settings: {},
    });
    expect(metadata).toMatchObject({ actual_prompt: "provider actual prompt" });
    expect(metadata).not.toHaveProperty("prompt");
  });

  it("carries an explicitly disabled LoRA through History metadata restore", () => {
    const metadata = imageSnapshotToMetadata({
      settings: { steps: 8, cfg: 1 },
      loraSelections: [{ adapterId: "wad_moss_latest", strength: 0.7, enabled: false }],
    });
    expect(metadata.loras).toEqual([{ adapter_id: "wad_moss_latest", strength: 0.7, enabled: false }]);
  });

  it("projects image_save into metadata without merging it into provider quality", () => {
    const metadata = imageSnapshotToMetadata({
      settings: { quality: "high" },
      imageSave: { format: "jpeg", quality: 72, jpegBackground: "#ffccaa" },
    });
    expect(metadata.image_save).toEqual({ format: "jpeg", quality: 72, jpeg_background: "#ffccaa" });
    expect(metadata.quality).toBe("high");
  });

  it("keeps FLUX3 source and expanded prompts separate for History reuse", () => {
    const metadata = imageSnapshotToMetadata({
      workflowKey: "builtin_flux3_klein",
      workflowVersionId: "wfv_flux3_history_12345678",
      originalPrompt: "short source prompt",
      expandedPrompt: "worker expanded caption",
      promptUpsamplingEnabled: true,
      promptUpsamplerModel: "qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors",
      settings: { prompt_upsampling_enabled: true, face_refine_enabled: false, hand_refine_enabled: true, width: 2048, height: 1152 },
    });
    expect(metadata).toMatchObject({
      prompt: "short source prompt",
      original_prompt: "short source prompt",
      expanded_prompt: "worker expanded caption",
      prompt_upsampling_enabled: true,
      prompt_upsampler_model: "qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors",
      workflow_key: "builtin_flux3_klein",
      workflow_version_id: "wfv_flux3_history_12345678",
      history_projection: true,
      face_refine_enabled: false,
      hand_refine_enabled: true,
      width: 2048,
      height: 1152,
    });
    expect(metadata.prompt).not.toBe(metadata.expanded_prompt);
  });

  it("restores an image Evaluation by exact OutputVersion without crossing a shared Asset", () => {
    const evaluation: EvaluationInput = { jobId: "outv_eval_image", decision: "good", notes: "", dimensions: {}, favorite: false, winner: false, sourceSnapshot: { galleryId: "gal_eval_image", sourceType: "output_version", sourceId: "outv_eval_image", outputVersionId: "outv_eval_image", backingAssetId: "ast_shared_eval_image", checksum: "a".repeat(64) } };
    const current: Job = { id: "run_eval_image_current", status: "succeeded", progress: 100, prompt: "image", profile: "Image generation", createdAt: "2026-10-15T00:00:00Z", outputKind: "image", outputVersionId: "outv_eval_image", assetId: "ast_shared_eval_image" };
    const sibling: Job = { ...current, id: "run_eval_image_sibling", outputVersionId: "outv_other_image" };
    expect(evaluationForImage(current, { [evaluation.jobId]: evaluation })).toBe(evaluation);
    expect(evaluationForImage(sibling, { [evaluation.jobId]: evaluation })).toBeUndefined();
    const staleRunKey = { ...evaluation, jobId: current.id, sourceSnapshot: { ...evaluation.sourceSnapshot!, outputVersionId: "outv_stale_image", sourceId: "outv_stale_image" } };
    expect(evaluationForImage(current, { [current.id]: staleRunKey })).toBeUndefined();
  });

  it("prefers the known output version before shared asset or run matches for evaluation", () => {
    const video: VideoJob = { id: "vjob_shared_asset", status: "succeeded", progress: 100, label: "Shared asset video", createdAt: "2026-08-08T00:20:00Z", updatedAt: "2026-08-08T00:20:01Z", output: { assetRoute: "/api/v1/assets/ast_shared_eval/content", label: "Shared asset video", outputVersionId: "outv_expected_eval", runId: "run_expected_eval", assetId: "ast_shared_eval", checksum: "a".repeat(64), mimeType: "video/mp4", immutable: true } };
    const galleryRows: CoreGalleryItem[] = [
      { id: "gal_wrong_shared", outputVersionId: "outv_wrong_eval", assetId: "ast_shared_eval", runId: "run_wrong_eval", checksum: "b".repeat(64), favorite: false, stage: "final", createdAt: "2026-08-08T00:20:00Z" },
      { id: "gal_expected_eval", outputVersionId: "outv_expected_eval", assetId: "ast_shared_eval", runId: "run_expected_eval", checksum: "a".repeat(64), favorite: false, stage: "final", createdAt: "2026-08-08T00:20:01Z" },
    ];
    expect(resolveEvaluationSourceSnapshot(video.id, undefined, video, galleryRows)).toMatchObject({ galleryId: "gal_expected_eval", sourceId: "outv_expected_eval" });
    const missingVersionVideo: VideoJob = { ...video, output: { ...video.output!, outputVersionId: "outv_missing_eval" } };
    expect(resolveEvaluationSourceSnapshot(video.id, undefined, missingVersionVideo, [galleryRows[0]!])).toMatchObject({ sourceType: "output_version", sourceId: "outv_missing_eval" });
  });

  it("renders unscored evaluation dimensions without inventing zero scores", () => {
    const onSave = vi.fn();
    const { rerender } = render(<EvaluationDimensions evaluation={{ jobId: "run_unscored_dimensions", decision: "good", notes: "", dimensions: {}, favorite: false, winner: false }} onSave={onSave} />);
    expect(screen.getAllByText("未採点")).toHaveLength(3);
    expect(screen.queryByText(/NaN/)).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("identity quality"), { target: { value: "0.4" } });
    expect(onSave).toHaveBeenLastCalledWith({ identity: 0.4 });
    rerender(<EvaluationDimensions evaluation={{ jobId: "run_explicit_zero", decision: "good", notes: "", dimensions: { identity: 0 }, favorite: false, winner: false }} onSave={onSave} />);
    expect(screen.getByText("0%")).toBeInTheDocument();
    expect(screen.getAllByText("未採点")).toHaveLength(2);
  });

  it("keeps a General Video Run in active Queue, completed History, Gallery, Activity, and paginated history", async () => {
    const user = userEvent.setup();
    window.localStorage.setItem(COMPLETION_SOUND_STORAGE_KEY, "true");
    const video = createFakeVideoApiClient();
    const queued: VideoJob = { id: "vjob_app_general", status: "queued", progress: 0, label: "General Video output", prompt: "A slow camera move", workflow: "General Video", createdAt: "2026-08-08T00:30:00Z", updatedAt: "2026-08-08T00:30:00Z" };
    const running: VideoJob = { ...queued, status: "running", progress: 55, updatedAt: "2026-08-08T00:30:01Z" };
    const succeeded: VideoJob = { ...queued, status: "succeeded", progress: 100, updatedAt: "2026-08-08T00:30:02Z", output: { assetRoute: "/api/v1/assets/ast_video_app_general/content", posterRoute: "/api/v1/assets/ast_video_app_general/poster", durationMs: 5000, fps: 24, codec: "h264", hasAudio: true, width: 1280, height: 720, label: "General Video output", outputVersionId: "outv_video_app_general", runId: "run_video_app_general", assetId: "ast_video_app_general", checksum: "a".repeat(64), mimeType: "video/mp4", immutable: true }, provenance: ["Video Run", "Immutable Asset"] };
    let confirmed = false;
    let reads = 0;
    video.listJobs = vi.fn(async () => confirmed ? [reads < 2 ? queued : succeeded] : []);
    video.confirmApplication = vi.fn(async () => { confirmed = true; reads = 0; return queued; });
    video.getJob = vi.fn(async () => { reads += 1; return reads === 1 ? running : succeeded; });
    video.listHistory = vi.fn(async (cursor?: string) => {
      if (!confirmed) return { items: [], nextCursor: undefined };
      if (!cursor) return { items: [queued], nextCursor: "video-history-next" };
      return { items: [succeeded], nextCursor: undefined };
    });
    const creation = createFakeCreationArtifactsApiClient();
    await creation.create({
      media: "video",
      prompt: queued.prompt ?? "",
      settings: {
        workflow: "workflow.video.general",
        render_profile: "profile.video.simulation",
        generation_model: "model.video.simulation",
      },
      idempotencyKey: "app-general-video-artifact",
    });
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} videoApiClient={video} creationArtifactsApiClient={creation} />);
    await user.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(動画|Video)$/ }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Generate" }));
    await user.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(キュー|Queue)$/ }));
    expect(await screen.findByText(/In queue/i)).toBeInTheDocument();
    expect(await screen.findByText(/Rendering/i, {}, { timeout: 3000 })).toBeInTheDocument();
    await waitFor(() => expect(completionSoundHarness.play).toHaveBeenCalledTimes(1), { timeout: 3500 });
    await user.click(within(screen.getByRole("dialog", { name: /^(キュー|Queue)$/ })).getByRole("button", { name: "Close queue sheet" }));
    fireEvent.keyDown(window, { key: "y", code: "KeyY", altKey: true });
    const historyDialog = await screen.findByRole("dialog", { name: "Queue and History" });
    const history = within(historyDialog).getByRole("tabpanel", { name: "History" });
    await waitFor(() => expect(history.querySelector(`[data-queue-item="video:${queued.id}"]`)).toHaveTextContent(/完了|Completed/));
    await user.click(within(historyDialog).getByRole("button", { name: /^(閉じる|Close)$/ }));
    await user.click(screen.getAllByRole("button", { name: /^(素材|ライブラリ|Library)$/i })[0]);
    await openGeneratedReview(user);
    expect(document.querySelector('video[src="/api/v1/assets/ast_video_app_general/content"]')).not.toBeNull();
    expect(screen.getByText(/Immutable Asset/)).toBeInTheDocument();
    await openAdvanced(user);
    await user.click(screen.getByRole("tab", { name: /Diagnostics/i }));
    expect(await screen.findByRole("region", { name: "General Video activity" })).toHaveTextContent(/General Video output/);
    await user.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(キュー|Queue)$/ }));
    await user.click(screen.getByRole("button", { name: /reload queue/i }));
    await waitFor(() => expect(video.listHistory).toHaveBeenCalledWith("video-history-next"));
    const mobileNav = document.querySelector(".studio-navigation")!;
    await user.click(within(mobileNav as HTMLElement).getByRole("button", { name: /^(キュー|Queue)$/ }));
    expect(await screen.findByRole("heading", { name: /Generation progress/i })).toBeInTheDocument();
    await user.click(within(screen.getByRole("dialog", { name: /^(キュー|Queue)$/ })).getByRole("button", { name: "Close queue sheet" }));
    fireEvent.keyDown(window, { key: "y", code: "KeyY", altKey: true });
    const mobileHistoryDialog = await screen.findByRole("dialog", { name: "Queue and History" });
    const mobileHistory = within(mobileHistoryDialog).getByRole("tabpanel", { name: "History" });
    await waitFor(() => expect(mobileHistory.querySelector(`[data-queue-item="video:${queued.id}"]`)).toHaveTextContent("General Video output"));
  }, 20_000);

  it("arms a newly identified Video Run when retrying from history", async () => {
    const user = userEvent.setup();
    window.localStorage.setItem(COMPLETION_SOUND_STORAGE_KEY, "true");
    const video = createFakeVideoApiClient();
    const failed: VideoJob = { id: "vjob_retry_source", status: "failed", progress: 100, label: "Failed video", createdAt: "2026-08-08T00:40:00Z", updatedAt: "2026-08-08T00:40:01Z" };
    const queued: VideoJob = { ...failed, id: "vjob_retry_new", status: "queued", progress: 0, updatedAt: "2026-08-08T00:40:02Z" };
    const succeeded: VideoJob = { ...queued, status: "succeeded", progress: 100, updatedAt: "2026-08-08T00:40:03Z" };
    video.listJobs = vi.fn(async () => [failed]);
    video.listHistory = vi.fn(async () => ({ items: [failed], nextCursor: undefined }));
    video.retryJob = vi.fn(async () => queued);
    video.getJob = vi.fn(async (jobId) => jobId === queued.id ? succeeded : failed);
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} videoApiClient={video} />);

    fireEvent.keyDown(window, { key: "y", code: "KeyY", altKey: true });
    const historyDialog = await screen.findByRole("dialog", { name: "Queue and History" });
    const history = within(historyDialog).getByRole("tabpanel", { name: "History" });
    let failedRow: Element | null = null;
    await waitFor(() => {
      failedRow = history.querySelector(`[data-queue-item="video:${failed.id}"]`);
      expect(failedRow).not.toBeNull();
    });
    await user.click(within(failedRow as unknown as HTMLElement).getByRole("button", { name: /^(再試行|Retry)$/ }));
    await waitFor(() => expect(video.retryJob).toHaveBeenCalledWith(failed.id));
    await waitFor(() => expect(video.getJob).toHaveBeenCalledWith(queued.id), { timeout: 3000 });
    await waitFor(() => expect(completionSoundHarness.play).toHaveBeenCalledTimes(1), { timeout: 3500 });
  }, 10_000);

  it("does not mark an H3 output ready while the Run is still finishing without media", async () => {
    const user = userEvent.setup();
    window.sessionStorage.setItem("generation-studio:h3:application", confirmedH3Application.id);
    const core = createFakeCoreApiClient();
    core.listJobsPage = vi.fn(async () => ({ items: [h3Job("output_pending", false)], hasMore: false }));
    const h3 = createFakeH3ApiClient();
    const getApplication = vi.fn(async () => confirmedH3Application);
    h3.getApplication = getApplication;
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} h3ApiClient={h3} />);
    await waitFor(() => expect(core.listJobsPage).toHaveBeenCalled());
    await user.click(screen.getAllByRole("button", { name: /^(素材|ライブラリ|Library)$/i })[0]);
    expect(screen.queryByRole("region", { name: "Linked H3 video output" })).not.toBeInTheDocument();
    expect(screen.queryByText("Video output ready")).not.toBeInTheDocument();
  });

  it("recreates clients after unmount and hydrates a completed H3 video through canonical jobs", async () => {
    const user = userEvent.setup();
    window.sessionStorage.setItem("generation-studio:h3:application", confirmedH3Application.id);
    const firstCore = createFakeCoreApiClient();
    firstCore.listJobsPage = vi.fn(async () => ({ items: [h3Job("output_pending", false)], hasMore: false }));
    const firstH3 = createFakeH3ApiClient();
    const firstGetApplication = vi.fn(async () => confirmedH3Application);
    firstH3.getApplication = firstGetApplication;
    const first = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={firstCore} h3ApiClient={firstH3} />);
    await waitFor(() => expect(firstGetApplication).toHaveBeenCalled());
    first.unmount();

    const reloadedCore = createFakeCoreApiClient();
    reloadedCore.listJobsPage = vi.fn(async () => ({ items: [h3Job("succeeded", true)], hasMore: false }));
    const reloadedH3 = createFakeH3ApiClient();
    const reloadedGetApplication = vi.fn(async () => confirmedH3Application);
    reloadedH3.getApplication = reloadedGetApplication;
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={reloadedCore} h3ApiClient={reloadedH3} />);
    await waitFor(() => expect(reloadedGetApplication).toHaveBeenCalled());
    await user.click(screen.getAllByRole("button", { name: /^(素材|ライブラリ|Library)$/i })[0]);
    await openGeneratedReview(user);
    const output = await screen.findByRole("region", { name: "Linked H3 video output" });
    expect(output).toHaveTextContent("Video output ready");
    const video = screen.getByLabelText("H3 generated video");
    expect(video).toHaveAttribute("src", expect.stringMatching(/^\/api\/v1\/assets\/[^/]+\/content$/));
    expect(screen.queryByText(/h3a_|h3r_|ast_video|outv_video/i)).not.toBeInTheDocument();
    fireEvent.error(video);
    expect(screen.getByRole("alert")).toHaveTextContent("Video media is temporarily unavailable");
    expect(screen.queryByText(/ast_video|outv_video|h3a_|h3r_/i)).not.toBeInTheDocument();
  });

  it("polls a confirmed H3 Run until succeeded media is actually available", async () => {
    const user = userEvent.setup();
    window.sessionStorage.setItem("generation-studio:h3:application", confirmedH3Application.id);
    let newestOutputReady = false;
    const core = createFakeCoreApiClient();
    const pending = h3Job("output_pending", false);
    const ready = h3Job("succeeded", true);
    core.listJobsPage = vi.fn(async () => ({ items: [newestOutputReady ? ready : pending], hasMore: false }));
    const h3 = createFakeH3ApiClient();
    h3.getApplication = vi.fn(async () => confirmedH3Application);
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} h3ApiClient={h3} />);
    await user.click(screen.getAllByRole("button", { name: /^(素材|ライブラリ|Library)$/i })[0]);
    await openGeneratedReview(user);
    expect(screen.queryByRole("region", { name: "Linked H3 video output" })).not.toBeInTheDocument();
    newestOutputReady = true;
    expect(await screen.findByRole("region", { name: "Linked H3 video output" }, { timeout: 3000 })).toHaveTextContent("Video output ready");
  });

  it("keys H3 readiness to the newest confirmed application and never reuses an old succeeded video", async () => {
    const user = userEvent.setup();
    const newApplication: H3Application = { ...confirmedH3Application, id: "h3a_new_lineage", revisionId: "h3r_new_lineage", runId: "run_new_lineage", createdAt: "2026-08-08T00:10:00Z", confirmedAt: "2026-08-08T00:10:01Z" };
    window.sessionStorage.setItem("generation-studio:h3:application", newApplication.id);
    const oldReady = h3Job("succeeded", true, confirmedH3Application, "2026-08-08T00:00:01Z");
    const newPending = h3Job("output_pending", false, newApplication, "2026-08-08T00:10:01Z");
    const newReady = h3Job("succeeded", true, newApplication, "2026-08-08T00:10:01Z");
    // 操作速度やpoll回数ではなく、pendingを確認した後でだけreadyを公開する。
    let newestOutputReady = false;
    const core = createFakeCoreApiClient();
    core.listJobsPage = vi.fn(async () => ({ items: [oldReady, newestOutputReady ? newReady : newPending], hasMore: false }));
    const h3 = createFakeH3ApiClient();
    h3.getApplication = vi.fn(async (id) => id === newApplication.id ? newApplication : confirmedH3Application);
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} h3ApiClient={h3} />);
    await user.click(screen.getAllByRole("button", { name: /^(素材|ライブラリ|Library)$/i })[0]);
    await openGeneratedReview(user);
    expect(screen.queryByRole("region", { name: "Linked H3 video output" })).not.toBeInTheDocument();
    newestOutputReady = true;
    const video = await screen.findByLabelText("H3 generated video", {}, { timeout: 3000 });
    expect(video).toHaveAttribute("src", expect.stringContaining("new_lineage"));
    expect(video).not.toHaveAttribute("src", expect.stringContaining("reload_example"));
  });

  it("keeps rich ready media when H3 History opens the same revision lineage", async () => {
    const user = userEvent.setup();
    const h3 = createFakeH3ApiClient();
    const guide = (await h3.listGuides()).find((item) => item.kind === "base")!;
    const queued = await h3.createJob({ kind: "base", mode: "T2VA", naturalRequest: "A durable history shot", assetBindings: [], providerId: "fake-h3-provider", modelId: "h3-planner", guideRevisionId: guide.id });
    await h3.getJob(queued.id);
    const done = await h3.getJob(queued.id);
    const plan = await h3.getPlan(done.planId!);
    const preview = await h3.previewPlan(plan.id);
    await h3.validatePreview(preview.id, { content: plan.content, expectedPlanChecksum: plan.checksum });
    const validatedPlan = await h3.getPlan(plan.id);
    const revision = await h3.createRevision({ previewId: preview.id, exactOutput: renderH3Content(validatedPlan.content), content: validatedPlan.content, expectedPlanChecksum: validatedPlan.checksum });
    const prepared = await h3.applyRevision({ revisionId: revision.id, workflowSelectorId: "wsl_fake_h3" });
    const confirmed = await h3.confirmApplication(prepared.id, prepared.proposalChecksum);
    window.sessionStorage.setItem("generation-studio:h3:application", confirmed.id);
    const core = createFakeCoreApiClient();
    core.listJobsPage = vi.fn(async () => ({ items: [h3Job("succeeded", true, confirmed, "2026-08-08T00:20:01Z")], hasMore: false }));
    const { container } = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} h3ApiClient={h3} />);
    await waitFor(() => expect(core.listJobsPage).toHaveBeenCalled());
    await user.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(動画|Video)$/ }));
    await user.click(screen.getByRole("tab", { name: /MiniMax H3/i }));
    const history = await waitFor(() => {
      const node = container.querySelector(".h3-history");
      expect(node).not.toBeNull();
      expect(within(node as HTMLElement).getByRole("button", { name: /Gallery/i })).toBeInTheDocument();
      return node as HTMLElement;
    });
    await user.click(within(history).getByRole("button", { name: /Gallery/i }));
    await openGeneratedReview(user);
    expect(await screen.findByLabelText("H3 generated video")).toHaveAttribute("src", expect.stringContaining(confirmed.id.slice(4)));
  });

  it("owns global and contextual keyboard navigation without resetting the selected Create subtab", async () => {
    const { container } = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    const createTab = (id: string) => container.querySelector<HTMLButtonElement>(`#${id}`)!;
    fireEvent.keyDown(window, { code: "Digit3", key: "#", altKey: true, shiftKey: true });
    await waitFor(() => expect(createTab("studio-nav-video")).toHaveAttribute("aria-current", "page"));
    fireEvent.keyDown(window, { code: "Digit2", key: "@", altKey: true });
    expect(await screen.findByRole("heading", { name: /^(Canvases|Choose a Canvas|Canvas unavailable)$/i })).toBeInTheDocument();
    fireEvent.keyDown(window, { code: "Digit3", key: "#", altKey: true });
    expect(await screen.findByRole("tab", { name: /Generated/i })).toBeInTheDocument();
    fireEvent.keyDown(window, { code: "Digit1", key: "!", altKey: true });
    await waitFor(() => expect(createTab("studio-nav-image")).toHaveAttribute("aria-current", "page"));
    fireEvent.keyDown(window, { code: "Digit4", key: "$", altKey: true, shiftKey: true });
    await waitFor(() => expect(screen.getByRole("tab", { name: "MiniMax H3" })).toHaveAttribute("aria-selected", "true"));
    fireEvent.keyDown(window, { code: "Digit3", key: "#", altKey: true, shiftKey: true });
    await waitFor(() => expect(screen.getByRole("tab", { name: "General Video" })).toHaveAttribute("aria-selected", "true"));
  }, 10_000);

  it("routes consolidated Create surface chords into Image, Storyboard, Video, and H3 modes", async () => {
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} imageGenerationApiClient={createFakeImageGenerationApiClient()} variationProgramApiClient={createFakeVariationProgramApiClient()} />);

    expect(within(await screen.findByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(画像|Image)$/ })).toHaveAttribute("aria-current", "page");
    fireEvent.keyDown(window, { code: "Digit2", key: "@", altKey: true, shiftKey: true });
    expect(await screen.findByRole("heading", { name: /^(絵コンテ|Storyboard)$/ })).toBeInTheDocument();

    fireEvent.keyDown(window, { code: "Digit3", key: "#", altKey: true, shiftKey: true });
    await waitFor(() => expect(screen.getByRole("tab", { name: "General Video" })).toHaveAttribute("aria-selected", "true"));

    fireEvent.keyDown(window, { code: "Digit4", key: "$", altKey: true, shiftKey: true });
    await waitFor(() => expect(screen.getByRole("tab", { name: "MiniMax H3" })).toHaveAttribute("aria-selected", "true"));

    fireEvent.keyDown(window, { code: "Digit1", key: "!", altKey: true, shiftKey: true });
    await waitFor(() => expect(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(画像|Image)$/ })).toHaveAttribute("aria-current", "page"));
  });

  it("moves Ctrl+J focus after navigation and leaves the prompt value unchanged", async () => {
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    const original = (screen.getByRole("textbox", { name: "Prompt" }) as HTMLTextAreaElement).value;
    fireEvent.keyDown(window, { code: "Digit1", key: "1", altKey: true });
    expect(await screen.findByTestId("image-generation-composer")).toBeInTheDocument();
    fireEvent.keyDown(window, { code: "KeyJ", key: "j", ctrlKey: true });
    await waitFor(() => expect(document.activeElement).toHaveAttribute("data-studio-shortcut-target", "prompt"));
    expect((document.activeElement as HTMLTextAreaElement).value).toBe(original);
  });

  it("targets the Image / Generate Positive Command Composer for Ctrl+J", async () => {
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} imageGenerationApiClient={createFakeImageGenerationApiClient()} variationProgramApiClient={createFakeVariationProgramApiClient()} />);
    const instruction = await screen.findByRole("textbox", { name: "Prompt" });
    instruction.focus();
    fireEvent.keyDown(window, { code: "KeyJ", key: "j", ctrlKey: true });
    await waitFor(() => expect(document.activeElement).toHaveAttribute("data-studio-shortcut-target", "prompt"));
    expect(document.activeElement).toHaveAttribute("id", "image-positive-prompt");
  });

  it("clicks exactly the explicit current generation action and respects repeat/modal guards", async () => {
    const client = createFakeApiClient();
    const createJob = vi.spyOn(client, "createJob");
    render(<App {...createSimulationAppProps({ imageGenerationApiClient: undefined })} apiClient={client} />);
    fireEvent.keyDown(window, { code: "Enter", key: "Enter", ctrlKey: true });
    await waitFor(() => expect(createJob).toHaveBeenCalledTimes(1));
    fireEvent.keyDown(window, { code: "Enter", key: "Enter", ctrlKey: true, repeat: true });
    expect(createJob).toHaveBeenCalledTimes(1);
    fireEvent.keyDown(window, { code: "KeyQ", key: "q", altKey: true });
    expect(await screen.findByRole("dialog", { name: /^(キュー|Queue)$/ })).toBeInTheDocument();
    fireEvent.keyDown(window, { code: "Enter", key: "Enter", ctrlKey: true });
    expect(createJob).toHaveBeenCalledTimes(1);
    fireEvent.keyDown(window, { code: "Escape", key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog", { name: /^(キュー|Queue)$/ })).not.toBeInTheDocument());
  });

  it("toggles and switches global sheets with their panel shortcuts", async () => {
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    fireEvent.keyDown(window, { code: "KeyA", key: "a", altKey: true });
    expect(await screen.findByRole("dialog", { name: "Assistant and Inspector" })).toBeInTheDocument();
    fireEvent.keyDown(window, { code: "KeyA", key: "a", altKey: true });
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Assistant and Inspector" })).not.toBeInTheDocument());
    fireEvent.keyDown(window, { code: "KeyI", key: "i", altKey: true });
    expect(await screen.findByRole("tab", { name: "Inspector" })).toHaveAttribute("aria-selected", "true");
    fireEvent.keyDown(window, { code: "KeyQ", key: "q", altKey: true });
    expect(await screen.findByRole("dialog", { name: /^(キュー|Queue)$/ })).toBeInTheDocument();
    fireEvent.keyDown(window, { code: "KeyQ", key: "q", altKey: true });
    await waitFor(() => expect(screen.queryByRole("dialog", { name: /^(キュー|Queue)$/ })).not.toBeInTheDocument());
  });

  it("opens registry-backed help, ignores question mark in the prompt, and restores focus on Escape", async () => {
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    const prompt = screen.getByRole("textbox", { name: "Prompt" });
    prompt.focus();
    fireEvent.keyDown(prompt, { code: "Slash", key: "?" });
    expect(screen.queryByRole("dialog", { name: /Keyboard shortcuts/i })).not.toBeInTheDocument();
    fireEvent.keyDown(window, { code: "Slash", key: "?" });
    const help = await screen.findByRole("dialog", { name: /Keyboard shortcuts/i });
    expect(within(help).getByText("Workspace")).toBeInTheDocument();
    expect(within(help).getAllByText("Alt+Shift+2").length).toBeGreaterThan(0);
    fireEvent.keyDown(window, { code: "Escape", key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog", { name: /Keyboard shortcuts/i })).not.toBeInTheDocument());
    await waitFor(() => expect(document.activeElement).toBe(prompt));
  });

  it("uses one compact top navigation across Image and Assets and keeps Queue over the workspace", async () => {
    const user = userEvent.setup();
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} imageGenerationApiClient={createFakeImageGenerationApiClient()} />);
    const global = await screen.findByRole("navigation", { name: "Global" });
    for (const name of [/^(プロジェクト|Projects)$/, /^(画像|Image)$/, /^(動画|Video)$/, /^(キャンバス|Canvas)$/, /^(素材|Library)$/, /^(アシスタント|Assistant)$/, /^(キュー|Queue)$/]) expect(within(global).getByRole("button", { name })).toBeInTheDocument();
    expect(within(global).getByRole("button", { name: /^(画像|Image)$/ })).toHaveAttribute("aria-current", "page");
    expect(screen.getByLabelText("Preview controls")).toContainElement(screen.getByRole("button", { name: "Fit" }));
    expect(document.querySelector(".studio-global-rail")).toBeNull();
    expect(screen.queryByLabelText("Workspace navigation")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Open Projects" })).toBeInTheDocument();
    await user.click(within(global).getByRole("button", { name: /^(キュー|Queue)$/ }));
    expect(await screen.findByRole("dialog", { name: /^(キュー|Queue)$/ })).toBeInTheDocument();
    expect(screen.getByLabelText("Generated media stage")).toBeInTheDocument();
    fireEvent.keyDown(window, { code: "Escape", key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog", { name: /^(キュー|Queue)$/ })).not.toBeInTheDocument());
    await user.click(within(global).getByRole("button", { name: /^(素材|ライブラリ|Library)$/ }));
    expect(await screen.findByRole("heading", { name: /^(素材|ライブラリ|Library)$/ })).toBeInTheDocument();
    expect(screen.getAllByRole("navigation", { name: "Global" })).toHaveLength(1);
    expect(document.querySelector("header.topbar")).toBeNull();
    expect(screen.queryByLabelText("Generation queue")).not.toBeInTheDocument();
  });

  it("opens Studio Help from the visible button and /help deep-links to Slash Commands", async () => {
    const user = userEvent.setup();
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} imageGenerationApiClient={createFakeImageGenerationApiClient()} />);
    const helpButton = within(await screen.findByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(ヘルプ|Help)$/ });
    await user.click(helpButton);
    const studioHelp = await screen.findByRole("dialog", { name: "Studio Help" });
    expect(within(studioHelp).getByRole("tab", { name: "Quick Start" })).toHaveAttribute("aria-selected", "true");
    await user.click(within(studioHelp).getByRole("button", { name: "Close Studio Help" }));
    await waitFor(() => expect(document.activeElement).toBe(helpButton));
    const positive = screen.getByRole("textbox", { name: "Positive Prompt" });
    await user.click(positive);
    await user.clear(positive);
    await user.type(positive, "/help");
    await user.keyboard("{Enter}");
    const deepLinked = await screen.findByRole("dialog", { name: "Studio Help" });
    expect(within(deepLinked).getByRole("tab", { name: "Slash Commands" })).toHaveAttribute("aria-selected", "true");
  });

  it("closes Studio Help on browser Back without changing the current view", async () => {
    const user = userEvent.setup();
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    const prompt = screen.getByRole("textbox", { name: "Prompt" });
    await user.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(ヘルプ|Help)$/ }));
    expect(await screen.findByRole("dialog", { name: "Studio Help" })).toBeInTheDocument();
    await waitFor(() => expect(hasStudioOverlayHistorySentinel()).toBe(true));

    window.history.back();
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Studio Help" })).not.toBeInTheDocument());
    expect(screen.getByRole("textbox", { name: "Prompt" })).toBe(prompt);
    expect(hasStudioOverlayHistorySentinel()).toBe(false);
  });

  it("uses the same Back guard for the app-level Queue sheet", async () => {
    const user = userEvent.setup();
    const { container } = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    const queueButton = within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(キュー|Queue)$/ });
    expect(queueButton).not.toBeNull();
    await user.click(queueButton as HTMLElement);
    expect(await screen.findByRole("dialog", { name: /^(キュー|Queue)$/ })).toBeInTheDocument();
    await waitFor(() => expect(hasStudioOverlayHistorySentinel()).toBe(true));

    window.history.back();
    await waitFor(() => expect(screen.queryByRole("dialog", { name: /^(キュー|Queue)$/ })).not.toBeInTheDocument());
    expect(screen.getByRole("textbox", { name: "Prompt" })).toBeInTheDocument();
    expect(hasStudioOverlayHistorySentinel()).toBe(false);
  });

  it("closes Body Repair on browser Back without leaving Library", async () => {
    const sourceJob: Job = {
      id: "run_body_repair_back_source",
      status: "succeeded",
      progress: 100,
      prompt: "A full body portrait",
      profile: "Image generation",
      seed: 42,
      createdAt: "2026-08-29T00:00:00Z",
      outputKind: "image",
      outputVersionId: "outv_body_repair_back_source",
      assetId: "ast_body_repair_back_source",
      output: { assetRoute: "/api/v1/assets/ast_body_repair_back_source/content", width: 640, height: 832, label: "Generated image" },
    };
    const core = createFakeCoreApiClient();
    core.listJobsPage = vi.fn(async () => ({ items: [sourceJob], hasMore: false }));
    core.listGallery = vi.fn(async () => ({ items: [], hasMore: false }));
    const image = createFakeImageGenerationApiClient();
    const capability: BodyRepairCapability = { enabled: true, sam31Ready: true, sam3dReady: true, animaInpaintReady: true, structureGuideReady: false, issues: [] };
    const plan: BodyRepairPlan = {
      planId: "brp_body_repair_back_source",
      status: "awaiting_target",
      revision: 1,
      sourceOutputVersionId: sourceJob.outputVersionId!,
      sourceOutputId: sourceJob.id,
      sourceAssetId: sourceJob.assetId!,
      sourceChecksum: "a".repeat(64),
      sourceContentUrl: sourceJob.output!.assetRoute,
      sourceWidth: 640,
      sourceHeight: 832,
      persons: [],
      warnings: [],
    };
    image.getBodyRepairCapability = vi.fn(async () => capability);
    image.createBodyRepair = vi.fn(async () => plan);
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} imageGenerationApiClient={image} />);
    await waitFor(() => expect(core.listJobsPage).toHaveBeenCalled());

    fireEvent.click(screen.getAllByRole("button", { name: /^(素材|ライブラリ|Library)$/i })[0]);
    const reviewSummary = await screen.findByText("Review / Compare / Output actions");
    if (!(reviewSummary.parentElement as HTMLDetailsElement).open) fireEvent.click(reviewSummary);
    await waitFor(() => expect(reviewSummary.parentElement!.children.length).toBeGreaterThan(1));
    fireEvent.click(await screen.findByRole("button", { name: "Body Repair" }));
    expect(await screen.findByRole("dialog", { name: "Body Repair" })).toBeInTheDocument();
    await waitFor(() => expect(hasStudioOverlayHistorySentinel()).toBe(true));

    window.history.back();
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Body Repair" })).not.toBeInTheDocument());
    expect(hasStudioOverlayHistorySentinel()).toBe(false);
    expect(screen.getByRole("heading", { name: /^(素材|ライブラリ|Library)$/ })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: /Generated/i })).toHaveAttribute("aria-selected", "true");
  });

  it("removes the overlay sentinel after Escape and explicit X closes", async () => {
    const user = userEvent.setup();
    const { container } = render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    await user.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(ヘルプ|Help)$/ }));
    expect(await screen.findByRole("dialog", { name: "Studio Help" })).toBeInTheDocument();
    await waitFor(() => expect(hasStudioOverlayHistorySentinel()).toBe(true));
    fireEvent.keyDown(window, { code: "Escape", key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Studio Help" })).not.toBeInTheDocument());
    await waitFor(() => expect(hasStudioOverlayHistorySentinel()).toBe(false));

    await user.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(キュー|Queue)$/ }));
    const queue = await screen.findByRole("dialog", { name: /^(キュー|Queue)$/ });
    await waitFor(() => expect(hasStudioOverlayHistorySentinel()).toBe(true));
    await user.click(within(queue).getByRole("button", { name: /Close queue sheet/i }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: /^(キュー|Queue)$/ })).not.toBeInTheDocument());
    await waitFor(() => expect(hasStudioOverlayHistorySentinel()).toBe(false));
  });

  it("passes ordinary popstate through when no App overlay is open", () => {
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    const event = new PopStateEvent("popstate", { state: { externalRoute: "/library" } });
    window.dispatchEvent(event);
    expect(event.defaultPrevented).toBe(false);
    expect(screen.getByRole("textbox", { name: "Prompt" })).toBeInTheDocument();
  });

  it("navigates the top destinations with Arrow/Home/End and retains focus", async () => {
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    const nav = screen.getByRole("navigation", { name: "Global" });
    const image = within(nav).getByRole("button", { name: /^(画像|Image)$/ });
    image.focus(); fireEvent.keyDown(image, { code: "ArrowRight", key: "ArrowRight" });
    const video = within(nav).getByRole("button", { name: /^(動画|Video)$/ });
    expect(document.activeElement).toBe(video); expect(video).toHaveAttribute("aria-current", "page");
    fireEvent.keyDown(video, { code: "Home", key: "Home" }); expect(document.activeElement).toBe(image);
    fireEvent.keyDown(image, { code: "End", key: "End" });
    expect(document.activeElement).toBe(within(nav).getByRole("button", { name: /^(素材|ライブラリ|Library)$/ }));
  });
});
