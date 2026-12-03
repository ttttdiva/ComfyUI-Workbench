import userEvent from "@testing-library/user-event";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import App from "./App";
import { createFakeCreationArtifactsApiClient } from "./api/creationArtifactsClient";
import type { CreationArtifact, CreationArtifactsApiClient } from "./api/creationArtifactsClient";
import type { SequenceApiClient } from "./api/sequenceTypes";
import { createFakeLLMApiClient } from "./api/llmClient";
import { createFakeH3ApiClient } from "./api/h3Client";
import { defaultPatterns } from "./CoreImage";
import { LLMWorkspace } from "./LLMWorkspace";
import * as LLMWorkspaceModule from "./LLMWorkspace";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import { createFakeCoreApiClient } from "./api/coreClient";
import { createFakeAssistantEditingApiClient } from "./api/assistantEditingClient";
import type { AssistantEditingApiClient } from "./api/assistantEditingClient";
import type { AssistantArtifact } from "./api/assistantEditingTypes";
import { createSimulationAppProps } from "./test/createSimulationAppProps";
import { createH3ProductionClient, newScene } from "./api/h3ProductionClient";
import type { VideoFrameEditHandler } from "./VideoFrameEditor";
import type { CoreGalleryItem, LibraryAsset } from "./api/coreTypes";
import type { Job } from "./api/types";
import type { PresetApiClient, PresetRevision, ResolvedPreset } from "./api/presetTypes";
import { initialPrevisDraft } from "./PrevisVideoWorkspace";
import type { PrevisSession, PrevisStage, PrevisVideoApiClient } from "./api/previsVideoTypes";

async function openCreationDocumentTools(user = userEvent.setup(), triggerContainer?: HTMLElement) {
  const trigger = await (triggerContainer ? within(triggerContainer) : screen).findByRole("button", { name: "Creation / Save / Rename" });
  if (trigger.getAttribute("aria-expanded") !== "true") await user.click(trigger);
  return screen.findByRole("dialog", { name: "Creation / Save / Rename" });
}

async function closeCreationDocumentTools(user: ReturnType<typeof userEvent.setup>, dialog = screen.getByRole("dialog", { name: "Creation / Save / Rename" })) {
  await user.click(within(dialog).getByRole("button", { name: "Close" }));
}

describe("Create artifact ownership", () => {
  it("一覧応答前に URL の下書きを単体取得して選択する", async () => {
    const creations = createFakeCreationArtifactsApiClient();
    const artifact = await creations.create({ media: "image", prompt: "URL draft", idempotencyKey: "fixture" });
    vi.spyOn(creations, "list").mockImplementation(() => new Promise(() => undefined));
    const get = vi.spyOn(creations, "get");
    const original = LLMWorkspaceModule.LLMWorkspace;
    const observed: Array<Parameters<typeof original>[0]> = [];
    const observer = vi.spyOn(LLMWorkspaceModule, "LLMWorkspace").mockImplementation(props => { observed.push(props); return original(props); });
    const previous = window.location.href;
    try {
      window.history.replaceState({}, "", `/?studio=create&surface=image-generate&artifact=${artifact.id}`);
      render(<App {...createSimulationAppProps()} persistNavigation creationArtifactsApiClient={creations} />);
      await waitFor(() => expect(get).toHaveBeenCalledWith(artifact.id));
      await waitFor(() => expect(observed.at(-1)?.activeCreationArtifact?.id).toBe(artifact.id));
    } finally { observer.mockRestore(); window.history.replaceState({}, "", previous); }
  });

  it("フレームuploadのHTTPラベルをASCIIにし、日本語作品名と元動画pinを保持する", async () => {
    const props = createSimulationAppProps();
    const video: LibraryAsset = { assetId: "ast_fixture_video", checksum: "a".repeat(64), label: "Synthetic", state: "ready", mediaType: "video", mimeType: "video/mp4", contentUrl: "/api/v1/assets/ast_fixture_video/content" };
    const frame: LibraryAsset = { ...video, assetId: "ast_fixture_frame", checksum: "b".repeat(64), width: 768, height: 768, mediaType: "picture", mimeType: "image/png", contentUrl: "/api/v1/assets/ast_fixture_frame/content" };
    vi.spyOn(props.coreApiClient, "listAssetsPage").mockResolvedValue({ items: [video], hasMore: false });
    props.coreApiClient.uploadAssetWithMetadata = vi.fn(async (_file, label) => { new Headers({ "X-Asset-Label": label! }); return frame; });
    vi.spyOn(props.imageToolsApiClient!, "inspect").mockResolvedValue({ sourceType: "asset", sourceId: frame.assetId, assetId: frame.assetId, checksum: frame.checksum, parentAvailable: false, metadata: { width: 768, height: 768 } });
    const creations = createFakeCreationArtifactsApiClient(); const create = vi.spyOn(creations, "create");
    const editing = createFakeAssistantEditingApiClient(); const originalGet = editing.getArtifact.bind(editing);
    vi.spyOn(editing, "getArtifact").mockImplementation(async id => {
      const base = await originalGet(id); const saved = (await creations.list()).find(item => item.id === id);
      return saved ? { ...base, currentRevisionId: saved.revisionId, currentRevisionChecksum: saved.revisionChecksum, settings: saved.settings, references: saved.references, currentRevision: { ...base.currentRevision, revisionId: saved.revisionId, checksum: saved.revisionChecksum, settings: saved.settings, references: saved.references, canonicalPrompt: { ...base.currentRevision.canonicalPrompt as Record<string, unknown>, positive: saved.prompt } } } : base;
    });
    const original = LLMWorkspaceModule.LLMWorkspace; let edit: VideoFrameEditHandler | undefined;
    const observer = vi.spyOn(LLMWorkspaceModule, "LLMWorkspace").mockImplementation(p => { edit = p.onVideoFrameEdit; return original(p); });
    try {
      render(<App {...props} imageGenerationApiClient={createFakeImageGenerationApiClient()} creationArtifactsApiClient={creations} assistantEditingApiClient={editing} />);
      await waitFor(() => expect(props.coreApiClient.listAssetsPage).toHaveBeenCalled());
      await waitFor(() => expect(edit).toBeDefined());
      const capture = { source: { media: "video" as const, status: "succeeded", assetId: video.assetId, checksum: video.checksum, outputVersionId: "outv_fixture_video", createdAt: "", updatedAt: "" }, file: new File(["fixture"], "video-frame-500ms.png", { type: "image/png" }), timestampMs: 500, width: 768, height: 768 };
      await act(async () => { await edit!(capture, () => true); });
      expect(props.coreApiClient.uploadAssetWithMetadata).toHaveBeenCalledWith(capture.file, "video-frame-500ms.png");
      expect(create).toHaveBeenCalledWith(expect.objectContaining({ label: "動画フレーム · 0.500s", references: expect.arrayContaining([expect.objectContaining({ source_type: "output_version", role: "source_asset", reference_id: "outv_fixture_video" })]) }));
      expect(await screen.findByRole("textbox", { name: "Assistant instruction" })).toBeInTheDocument();
      await waitFor(() => expect(screen.getByRole("region", { name: "Generated media stage" })).toHaveAttribute("data-asset-id", frame.assetId));
    } finally { observer.mockRestore(); }
  });
  it("実PromptDraftのartifact側設定を会話hydrate後のCreationへ保持する", async () => {
    const user = userEvent.setup();
    const editing = createFakeAssistantEditingApiClient();
    const base = await editing.getArtifact("pdr_real_projection");
    const settings = { image_model_selection_id: "ims_fixture", width: 768, height: 1024, image_semantics: { inpaint: { assetId: "ast_source", maskAssetId: "ast_mask" } } };
    const projection = { ...base, settings, currentRevision: { ...base.currentRevision, settings: {}, canonicalPrompt: { ...base.currentRevision.canonicalPrompt as Record<string, unknown>, media: "image", positive: "Assistant canonical prompt", negative: "" } } };
    vi.spyOn(editing, "getArtifact").mockResolvedValue(projection);
    const artifact: CreationArtifact = { id: base.artifactId, media: "image", label: "実投影fixture", prompt: "A room", status: "edited", revisionId: base.currentRevisionId, revisionChecksum: base.currentRevisionChecksum, revision: 1, references: [], settings: { width: 768, height: 1024 }, outputIds: [], outputCount: 0, createdAt: "", updatedAt: "" };
    const creations = { list: vi.fn(async () => [artifact]), create: vi.fn(), rename: vi.fn(), save: vi.fn() } as unknown as CreationArtifactsApiClient;
    const original = LLMWorkspaceModule.LLMWorkspace;
    const observed: Array<Parameters<typeof original>[0]> = [];
    const observer = vi.spyOn(LLMWorkspaceModule, "LLMWorkspace").mockImplementation(p => { observed.push(p); return original(p); });
    try {
      render(<App {...createSimulationAppProps()} assistantArtifactId={base.artifactId} assistantArtifactMedia="image" imageGenerationApiClient={createFakeImageGenerationApiClient()} creationArtifactsApiClient={creations} assistantEditingApiClient={editing} />);
      await user.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(画像|Image)$/ }));
      if (!screen.queryByRole("textbox", { name: "Assistant instruction" })) await user.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(アシスタント|Assistant)$/ }));
      await screen.findByRole("textbox", { name: "Assistant instruction" });
      await waitFor(() => expect(observed.at(-1)?.activeCreationArtifact?.settings).toEqual(settings));
      expect(observed.at(-1)?.activeCreationArtifact?.revisionId).toBe(base.currentRevisionId);
      expect(observed.at(-1)?.activeCreationArtifact?.revisionChecksum).toBe(base.currentRevisionChecksum);
      expect(observed.at(-1)?.assistantArtifact?.currentRevision.canonicalPrompt).toMatchObject({ positive: "Assistant canonical prompt" });
      expect(observed.at(-1)?.prompt).toBe("Assistant canonical prompt");
    } finally { observer.mockRestore(); }
  });
  it("keeps the VideoPlan-owned Creation settings and typed references after an empty Assistant projection hydrates", async () => {
    const backing = createFakeAssistantEditingApiClient();
    const base = await backing.getArtifact("pdr_video_plan_projection");
    const id = "vpl_history_projection";
    const references = [{ reference_id: "ast_plan_frame", checksum: "c".repeat(64), role: "first_frame", source_type: "asset" as const }];
    const settings = { workflow: "wsl_plan", workflow_version: "wfv_plan", render_profile: "rpf_plan", generation_model: "gmd_plan", seed: 7301013 };
    const artifact: CreationArtifact = { id, media: "video", label: "Immutable History Plan", prompt: "Plan-owned scene", status: "succeeded", revisionId: id, revisionChecksum: "d".repeat(64), revision: 1, references, settings, outputIds: [], outputCount: 0, createdAt: "", updatedAt: "" };
    const projection: AssistantArtifact = {
      ...base,
      artifactId: id,
      media: "video",
      references: [],
      settings: {},
      currentRevision: { ...base.currentRevision, artifactId: id, media: "video", canonicalPrompt: { media: "video", scene: "Assistant projection" }, references: [], settings: {} },
    };
    vi.spyOn(backing, "getArtifact").mockResolvedValue(projection);
    const creations = { list: vi.fn(async () => [artifact]), create: vi.fn(), rename: vi.fn(), save: vi.fn() } as unknown as CreationArtifactsApiClient;
    const original = LLMWorkspaceModule.LLMWorkspace;
    const observed: Array<Parameters<typeof original>[0]> = [];
    const observer = vi.spyOn(LLMWorkspaceModule, "LLMWorkspace").mockImplementation(p => { observed.push(p); return original(p); });
    try {
      render(<App {...createSimulationAppProps()} assistantArtifactId={id} assistantArtifactMedia="video" creationArtifactsApiClient={creations} assistantEditingApiClient={backing} />);
      await waitFor(() => expect(backing.getArtifact).toHaveBeenCalledWith(id));
      await waitFor(() => expect(observed.at(-1)?.activeCreationArtifact?.id).toBe(id));
      expect(observed.at(-1)?.activeCreationArtifact).toMatchObject({ id, settings, references });
      expect(observed.at(-1)?.assistantArtifact).toMatchObject({ artifactId: id, media: "video" });
      expect(observed.at(-1)?.assistantArtifact?.currentRevision.canonicalPrompt).toMatchObject({ scene: "Assistant projection" });
      expect(creations.create).not.toHaveBeenCalled();
      expect(creations.save).not.toHaveBeenCalled();
    } finally { observer.mockRestore(); }
  }, 15000);
  it.each([
    { id: "pdr_history_selection_race", media: "image" as const },
    { id: "vpl_history_selection_race", media: "video" as const },
  ])("keeps a just-selected $media artifact when a child reports an empty Assistant selection", async ({ id, media }) => {
    const user = userEvent.setup();
    const existing: CreationArtifact = { id: "pdr_existing_selection", media: "image", label: "Existing draft", prompt: "Existing", status: "edited", revisionId: "prv_existing_selection", revisionChecksum: "a".repeat(64), revision: 1, references: [], settings: {}, outputIds: [], outputCount: 0, createdAt: "", updatedAt: "" };
    const target: CreationArtifact = { id, media, label: "Selected from History", prompt: "History prompt", status: "succeeded", revisionId: id, revisionChecksum: "b".repeat(64), revision: 1, references: [], settings: {}, outputIds: [], outputCount: 0, createdAt: "", updatedAt: "" };
    const creations = { list: vi.fn(async () => [existing]), create: vi.fn(), rename: vi.fn(), save: vi.fn() } as unknown as CreationArtifactsApiClient;
    const original = LLMWorkspaceModule.LLMWorkspace;
    let currentProps: Parameters<typeof original>[0] | undefined;
    const observer = vi.spyOn(LLMWorkspaceModule, "LLMWorkspace").mockImplementation(p => { currentProps = p; return original(p); });
    try {
      render(<App {...createSimulationAppProps()} creationArtifactsApiClient={creations} assistantEditingApiClient={createFakeAssistantEditingApiClient()} />);
      await waitFor(() => expect(currentProps?.onCreationArtifactSelect).toBeTypeOf("function"));
      act(() => {
        currentProps?.onCreationArtifactSelect?.(target);
        currentProps?.onAssistantArtifactChange?.(undefined, media);
      });
      await waitFor(() => expect(currentProps?.activeCreationArtifact?.id).toBe(id));
      const dialog = await openCreationDocumentTools(user);
      const current = within(dialog).getByRole("region", { name: "Current Creation" });
      expect(within(current).getByRole("heading", { level: 2 })).toHaveTextContent("Selected from History");
      await closeCreationDocumentTools(user);
      act(() => currentProps?.onAssistantArtifactChange?.(undefined));
      await waitFor(() => expect(currentProps?.activeCreationArtifact).toBeUndefined());
    } finally { observer.mockRestore(); }
  }, 15000);
  it("同じ作品の成果物を選び直しても制作画面の会話を閉じない", async () => {
    const user = userEvent.setup();
    const artifact: CreationArtifact = { id: "pdr_same_preview_chat", media: "image", label: "会話を続ける作品", prompt: "A fictional face", status: "succeeded", revisionId: "prv_same_preview", revisionChecksum: "a".repeat(64), revision: 1, references: [], settings: {}, outputIds: ["outv_same_preview"], outputCount: 1, latestOutput: { media: "image", status: "succeeded", assetId: "ast_same_preview", outputVersionId: "outv_same_preview", checksum: "b".repeat(64), assetRoute: "/api/v1/assets/ast_same_preview/content", createdAt: "", updatedAt: "" }, createdAt: "", updatedAt: "" };
    const creations = { list: vi.fn(async () => [artifact]), create: vi.fn(), rename: vi.fn(), save: vi.fn() } as unknown as CreationArtifactsApiClient;
    render(<App {...createSimulationAppProps()} assistantArtifactId={artifact.id} assistantArtifactMedia="image" imageGenerationApiClient={createFakeImageGenerationApiClient()} creationArtifactsApiClient={creations} assistantEditingApiClient={createFakeAssistantEditingApiClient()} />);
    await user.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(画像|Image)$/ }));
    await screen.findByRole("button", { name: "Select 会話を続ける作品" });
    await user.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(アシスタント|Assistant)$/ }));
    await screen.findByRole("textbox", { name: "Assistant instruction" });
    await user.click(screen.getByRole("button", { name: "Select 会話を続ける作品" }));
    expect(screen.getByRole("dialog", { name: "Assistant and Inspector" })).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "Assistant instruction" })).toBeInTheDocument();
  }, 15000);
  it("keeps an explicit Image navigation when a delayed initial list contains a Video first", async () => {
    const user = userEvent.setup();
    let resolveList!: (items: CreationArtifact[]) => void;
    const pending = new Promise<CreationArtifact[]>(resolve => { resolveList = resolve; });
    const client = { list: vi.fn(() => pending), create: vi.fn(), rename: vi.fn(), save: vi.fn() } as CreationArtifactsApiClient;
    render(<App {...createSimulationAppProps()} imageGenerationApiClient={createFakeImageGenerationApiClient()} creationArtifactsApiClient={client} />);
    const nav = screen.getByRole("navigation", { name: "Global" });
    await user.click(within(nav).getByRole("button", { name: /^(画像|Image)$/ }));
    await act(async () => resolveList([{ id: "pdr_late_video", media: "video", label: "Late Video", prompt: "Video request", status: "draft", revisionId: "prv_late_video", revisionChecksum: "a".repeat(64), revision: 1, settings: {}, references: [], outputIds: [], outputCount: 0, createdAt: "", updatedAt: "" }]));
    expect(within(nav).getByRole("button", { name: /^(画像|Image)$/ })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).not.toHaveValue("Video request");
    expect(client.list).toHaveBeenCalledTimes(1);
  }, 15000);

  it("ignores a late History snapshot after switching the current Creation document", async () => {
    const imageClient = createFakeImageGenerationApiClient();
    const catalog = await imageClient.getImageGenerationCatalog!();
    let resolveCatalog!: (value: typeof catalog) => void;
    const catalogPending = new Promise<typeof catalog>(resolve => { resolveCatalog = resolve; });
    imageClient.getImageGenerationCatalog = vi.fn(() => catalogPending);
    const getGeneration = vi.fn<NonNullable<typeof imageClient.getGeneration>>();
    getGeneration.mockResolvedValue({
      id: "run_history_a",
      status: "succeeded",
      progress: 100,
      prompt: "History A",
      profile: "Image generation",
      createdAt: "2026-10-05T00:00:00Z",
      outputKind: "image",
      assetId: "ast_history_a",
      outputVersionId: "outv_history_a",
      output: { assetRoute: "/api/v1/assets/ast_history_a/content", width: 1536, height: 1280, label: "History A output" },
      generationSnapshot: { modelSelectionId: catalog.selections[0].imageModelSelectionId, presetIds: [], draftPrompt: "Delayed history draft", settings: { seed: 5 } },
    });
    imageClient.getGeneration = getGeneration;
    const output = (suffix: string) => ({ media: "image" as const, status: "succeeded", runId: `run_history_${suffix}`, outputVersionId: `outv_history_${suffix}`, assetId: `ast_history_${suffix}`, checksum: "a".repeat(64), assetRoute: `/api/v1/assets/ast_history_${suffix}/content`, createdAt: "2026-10-05T00:00:00Z", updatedAt: "2026-10-05T00:00:00Z" });
    const artifact = (suffix: string): CreationArtifact => ({ id: `pdr_history_${suffix}`, media: "image", label: `History ${suffix.toUpperCase()}`, prompt: `Prompt ${suffix}`, status: "succeeded", revisionId: `prv_history_${suffix}`, revisionChecksum: "b".repeat(64), revision: 1, references: [], settings: { seed: suffix === "a" ? 6 : 7 }, outputIds: [`outv_history_${suffix}`], outputCount: 1, latestOutput: output(suffix), createdAt: "2026-10-05T00:00:00Z", updatedAt: "2026-10-05T00:00:00Z" });
    const artifacts = [artifact("a"), artifact("b")];
    const creations = { list: vi.fn(async () => artifacts), create: vi.fn(), rename: vi.fn(), save: vi.fn() } as unknown as CreationArtifactsApiClient;
    render(<App {...createSimulationAppProps()} imageGenerationApiClient={imageClient} creationArtifactsApiClient={creations} />);
    await screen.findByRole("button", { name: "Select History A" });
    fireEvent.contextMenu(screen.getByRole("button", { name: "Select History A" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    await waitFor(() => expect(imageClient.getGeneration).toHaveBeenCalledWith("run_history_a"));
    fireEvent.click(screen.getByRole("button", { name: "Creation / Save / Rename" }));
    const dialog = await screen.findByRole("dialog", { name: "Creation / Save / Rename" });
    const switchToB = await within(dialog).findByRole("button", { name: /History B/ });
    await waitFor(() => expect(switchToB).toBeEnabled());
    fireEvent.click(switchToB);
    await act(async () => { resolveCatalog(catalog); await catalogPending; });
    await waitFor(() => expect(switchToB).toHaveAttribute("aria-pressed", "true"));
    expect(document.getElementById("image-positive-prompt")).toHaveValue("Prompt b");
  }, 15000);
  it("raw Image History settings use the exact immutable Run before applying the existing restore plan", async () => {
    const user = userEvent.setup();
    const core = createFakeCoreApiClient();
    const image = createFakeImageGenerationApiClient();
    const checksum = "a".repeat(64);
    const job: Job = {
      id: "run_raw_history_restore",
      status: "succeeded",
      progress: 100,
      prompt: "Provider actual prompt",
      profile: "Image generation",
      createdAt: "2026-10-15T01:00:00Z",
      outputKind: "image",
      assetId: "ast_raw_history_restore",
      outputVersionId: "outv_raw_history_restore",
      output: { assetRoute: "/api/v1/assets/ast_raw_history_restore/content", width: 1024, height: 1024, label: "Raw history output" },
      generationSnapshot: { modelSelectionId: "ims_fake_novelai_v5_full", prompt: "Provider actual prompt", draftPrompt: "Historical draft prompt", negativePrompt: "Provider actual negative", draftNegativePrompt: "", settings: { seed: 37 }, postprocess: { outputChecksum: checksum } },
    };
    const gallery: CoreGalleryItem = { id: "gal_raw_history_restore", outputVersionId: job.outputVersionId, runId: job.id, assetId: job.assetId, checksum, favorite: false, stage: "final", mediaType: "picture", contentUrl: job.output!.assetRoute, createdAt: job.createdAt };
    core.listJobsPage = vi.fn(async () => ({ items: [job], hasMore: false }));
    core.listGallery = vi.fn(async () => ({ items: [gallery], hasMore: false }));
    image.getGeneration = vi.fn(async () => job);
    render(<App {...createSimulationAppProps()} coreApiClient={core} imageGenerationApiClient={image} />);
    const historyButton = await screen.findByRole("button", { name: "Preview output 1" });
    fireEvent.contextMenu(historyButton);
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    await waitFor(() => expect(image.getGeneration).toHaveBeenCalledWith(job.id));
    expect(await screen.findByRole("textbox", { name: "Positive Prompt" })).toHaveValue("Historical draft prompt");
    expect(await screen.findByText(/Loaded from image metadata/i)).toBeInTheDocument();
  }, 15000);
  it("keeps the owner prompt and active preset when raw History restore cannot resolve its model", async () => {
    const user = userEvent.setup();
    const core = createFakeCoreApiClient();
    const image = createFakeImageGenerationApiClient();
    const stalePreset: PresetRevision = {
      presetId: "pst_unavailable_history_12345678",
      revisionId: "psr_unavailable_history_12345678",
      revision: 1,
      workspaceId: "wsp_unavailable_history",
      projectId: "prj_unavailable_history",
      ownerPrincipalId: "prn_unavailable_history",
      name: "Unavailable history preset",
      description: "Unavailable history preset",
      prompt: { positive: "preset contribution", negative: "" },
      imageSettings: {},
      generationSettings: {},
      attachments: [],
      modelId: null,
      modelFamily: null,
      metadata: {},
      checksum: "e".repeat(64),
      createdAt: "2026-10-15T01:00:00Z",
    };
    const presetClient: PresetApiClient = {
      list: vi.fn(async () => ({ items: [stalePreset], total: 1 })),
      create: vi.fn(),
      get: vi.fn(),
      patch: vi.fn(),
      remove: vi.fn(),
      resolve: vi.fn(async (stack) => ({ prompt: { positive: "preset contribution", negative: "" }, imageSettings: {}, generationSettings: {}, attachments: [], modelId: null, modelFamily: null, metadata: {}, layers: stack.presetIds, checksum: "f".repeat(64) })),
    };
    const checksum = "f".repeat(64);
    const job: Job = {
      id: "run_unavailable_history_restore",
      status: "succeeded",
      progress: 100,
      prompt: "provider actual unavailable",
      profile: "Image generation",
      createdAt: "2026-10-15T01:06:00Z",
      outputKind: "image",
      assetId: "ast_unavailable_history_restore",
      outputVersionId: "outv_unavailable_history_restore",
      output: { assetRoute: "/api/v1/assets/ast_unavailable_history_restore/content", width: 1024, height: 1024, label: "Unavailable history output" },
      generationSnapshot: {
        modelSelectionId: "ims_unavailable_history_model",
        presetIds: [stalePreset.presetId],
        prompt: "provider actual unavailable",
        draftPrompt: "restored unavailable draft",
        settings: {},
        postprocess: { outputChecksum: checksum },
      },
    };
    const gallery: CoreGalleryItem = { id: "gal_unavailable_history_restore", outputVersionId: job.outputVersionId, runId: job.id, assetId: job.assetId, checksum, favorite: false, stage: "final", mediaType: "picture", contentUrl: job.output!.assetRoute, createdAt: job.createdAt };
    core.listJobsPage = vi.fn(async () => ({ items: [job], hasMore: false }));
    core.listGallery = vi.fn(async () => ({ items: [gallery], hasMore: false }));
    image.getGeneration = vi.fn(async () => job);
    render(<App {...createSimulationAppProps()} coreApiClient={core} imageGenerationApiClient={image} presetApiClient={presetClient} />);
    const promptToolsSummary = await screen.findByText("Prompt Tools / Presets", { selector: "summary" });
    const promptToolsDetails = promptToolsSummary.closest("details");
    expect(promptToolsDetails).not.toBeNull();
    if (!promptToolsDetails!.hasAttribute("open")) await user.click(promptToolsSummary);
    // jsdomではsplitレイアウトの@media規則が適用されず、inspector tabがmodelの間
    // Composition Stripはdisplay:noneのままになるため、hidden要素として扱う。
    const presetPicks = screen.getByRole("region", { name: "Generation Preset Quick Picks", hidden: true });
    await user.click(await within(presetPicks).findByRole("button", { name: stalePreset.name, hidden: true }));
    await waitFor(() => expect(screen.getByRole("button", { name: `Remove ${stalePreset.name}`, hidden: true })).toBeInTheDocument());
    const prompt = screen.getByRole("textbox", { name: "Positive Prompt" });
    const beforePrompt = (prompt as HTMLTextAreaElement).value;
    const historyButton = await screen.findByRole("button", { name: "Preview output 1" });
    fireEvent.contextMenu(historyButton);
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    await waitFor(() => expect(image.getGeneration).toHaveBeenCalledWith(job.id));
    expect((prompt as HTMLTextAreaElement).value).toBe(beforePrompt);
    expect(screen.getByRole("button", { name: `Remove ${stalePreset.name}`, hidden: true })).toBeInTheDocument();
    expect(screen.queryByDisplayValue("restored unavailable draft")).not.toBeInTheDocument();
  }, 15000);
  it("restores a post-preset History draft without reactivating its preset stack", async () => {
    const user = userEvent.setup();
    const core = createFakeCoreApiClient();
    const image = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(image, "createGeneration");
    const stalePreset: PresetRevision = {
      presetId: "pst_history_stale_12345678",
      revisionId: "psr_history_stale_12345678",
      revision: 1,
      workspaceId: "wsp_history_restore",
      projectId: "prj_history_restore",
      ownerPrincipalId: "prn_history_restore",
      name: "History preset",
      description: "History preset",
      prompt: { positive: "preset contribution", negative: "" },
      imageSettings: {},
      generationSettings: {},
      attachments: [],
      modelId: null,
      modelFamily: null,
      metadata: {},
      checksum: "a".repeat(64),
      createdAt: "2026-10-15T01:00:00Z",
    };
    const presetClient: PresetApiClient = {
      list: vi.fn(async () => ({ items: [stalePreset], total: 1 })),
      create: vi.fn(),
      get: vi.fn(),
      patch: vi.fn(),
      remove: vi.fn(),
      resolve: vi.fn(async (stack) => ({ prompt: { positive: "preset contribution", negative: "" }, imageSettings: {}, generationSettings: {}, attachments: [], modelId: null, modelFamily: null, metadata: {}, layers: stack.presetIds, checksum: "b".repeat(64) })),
    };
    const checksum = "b".repeat(64);
    const snapshot = {
      modelSelectionId: "ims_fake_novelai_v5_full",
      presetIds: [stalePreset.presetId],
      prompt: "provider actual prompt",
      draftPrompt: "post-preset draft prompt",
      negativePrompt: "provider negative",
      draftNegativePrompt: "",
      settings: { seed: 37 },
      recommendationSwitches: {
        model: { settingsEnabled: true, promptEnabled: false },
        loras: {},
      },
      recommendationTrace: [],
      postprocess: { outputChecksum: checksum },
    } satisfies NonNullable<Job["generationSnapshot"]>;
    const job: Job = {
      id: "run_post_preset_history_restore",
      status: "succeeded",
      progress: 100,
      prompt: "provider actual prompt",
      profile: "Image generation",
      createdAt: "2026-10-15T01:05:00Z",
      outputKind: "image",
      assetId: "ast_post_preset_history_restore",
      outputVersionId: "outv_post_preset_history_restore",
      output: { assetRoute: "/api/v1/assets/ast_post_preset_history_restore/content", width: 1024, height: 1024, label: "Post-preset history output" },
      generationSnapshot: snapshot,
    };
    const output = { media: "image" as const, status: "succeeded" as const, runId: job.id, outputVersionId: job.outputVersionId!, assetId: job.assetId!, checksum, assetRoute: "/api/v1/assets/ast_post_preset_history_restore/content", createdAt: job.createdAt, updatedAt: job.createdAt };
    const artifact: CreationArtifact = {
      id: "pdr_post_preset_history_restore",
      media: "image",
      label: "Post-preset history",
      prompt: "artifact stale prompt",
      status: "succeeded",
      revisionId: "prv_post_preset_history_restore",
      revisionChecksum: "c".repeat(64),
      revision: 1,
      references: [],
      settings: { seed: 37 },
      outputIds: [output.outputVersionId],
      outputCount: 1,
      latestOutput: output,
      createdAt: job.createdAt,
      updatedAt: job.createdAt,
    };
    const creations: CreationArtifactsApiClient = {
      list: vi.fn(async () => [artifact]),
      create: vi.fn(),
      rename: vi.fn(),
      save: vi.fn(async (_id, payload) => ({ ...artifact, prompt: payload.prompt, settings: payload.settings ?? artifact.settings, revisionId: "prv_post_preset_history_restore_next", revisionChecksum: "d".repeat(64), revision: 2 })),
    };
    const gallery: CoreGalleryItem = { id: "gal_post_preset_history_restore", outputVersionId: job.outputVersionId, runId: job.id, assetId: job.assetId, checksum, favorite: false, stage: "final", mediaType: "picture", contentUrl: job.output!.assetRoute, createdAt: job.createdAt };
    core.listJobsPage = vi.fn(async () => ({ items: [job], hasMore: false }));
    core.listGallery = vi.fn(async () => ({ items: [gallery], hasMore: false }));
    image.getGeneration = vi.fn(async () => job);
    render(<App {...createSimulationAppProps()} coreApiClient={core} imageGenerationApiClient={image} creationArtifactsApiClient={creations} presetApiClient={presetClient} />);
    const historyButton = await screen.findByRole("button", { name: "Select Post-preset history" });
    fireEvent.contextMenu(historyButton);
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    await waitFor(() => expect(image.getGeneration).toHaveBeenCalledWith(job.id));
    expect(await screen.findByRole("textbox", { name: "Positive Prompt" })).toHaveValue("post-preset draft prompt");
    expect(screen.queryByRole("button", { name: `Remove ${stalePreset.name}` })).not.toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(creations.save).toHaveBeenCalledWith(expect.any(String), expect.objectContaining({ prompt: "post-preset draft prompt" }));
    expect(createGeneration.mock.calls[0]?.[0]).toEqual(expect.objectContaining({
      prompt: "post-preset draft prompt",
      recommendationSwitches: snapshot.recommendationSwitches,
    }));
    expect(createGeneration.mock.calls[0]?.[0]).not.toHaveProperty("presetIds");
    expect(presetClient.resolve).not.toHaveBeenCalled();
  }, 15000);
  it("preserves a successful restore through a late same-revision Assistant hydration", async () => {
    const user = userEvent.setup();
    const backing = createFakeAssistantEditingApiClient();
    const base = await backing.getArtifact("pdr_restore_hydration");
    const assistant = await backing.startOver(base.artifactId, {
      canonicalPrompt: { ...base.currentRevision.canonicalPrompt as Record<string, unknown>, media: "image", positive: "assistant canonical prompt", negative: "" },
      expectedRevisionId: base.currentRevisionId,
      expectedRevisionChecksum: base.currentRevisionChecksum,
    });
    let resolveHydration: ((value: AssistantArtifact) => void) | undefined;
    const pendingHydration = new Promise<AssistantArtifact>((resolve) => { resolveHydration = resolve; });
    const editing: AssistantEditingApiClient = { ...backing, getArtifact: vi.fn(() => pendingHydration) };
    const output = { media: "image" as const, status: "succeeded" as const, runId: "run_restore_hydration", outputVersionId: "outv_restore_hydration", assetId: "ast_restore_hydration", checksum: "1".repeat(64), assetRoute: "/api/v1/assets/ast_restore_hydration/content", createdAt: "2026-10-15T01:00:00Z", updatedAt: "2026-10-15T01:00:00Z" };
    const artifact: CreationArtifact = { id: assistant.artifactId, media: "image", label: "Restore hydration", prompt: "artifact stale prompt", status: "succeeded", revisionId: assistant.currentRevisionId, revisionChecksum: assistant.currentRevisionChecksum, revision: assistant.currentRevision.revision, references: [], settings: {}, outputIds: [output.outputVersionId!], outputCount: 1, latestOutput: output, createdAt: assistant.createdAt, updatedAt: assistant.currentRevision.createdAt };
    const job: Job = {
      id: output.runId!, status: "succeeded", progress: 100, prompt: "provider actual restore hydration", profile: "Image generation", createdAt: output.createdAt, outputKind: "image", assetId: output.assetId, outputVersionId: output.outputVersionId,
      output: { assetRoute: output.assetRoute, width: 1024, height: 1024, label: "Restore hydration output" },
      generationSnapshot: { modelSelectionId: "ims_fake_novelai_v5_full", prompt: "provider actual restore hydration", draftPrompt: "restored prompt before hydration", settings: {}, postprocess: { outputChecksum: output.checksum } },
    };
    const core = createFakeCoreApiClient();
    core.listJobsPage = vi.fn(async () => ({ items: [job], hasMore: false }));
    core.listGallery = vi.fn(async () => ({ items: [{ id: "gal_restore_hydration", outputVersionId: output.outputVersionId!, runId: output.runId!, assetId: output.assetId!, checksum: output.checksum, favorite: false, stage: "final", mediaType: "picture" as const, contentUrl: output.assetRoute, createdAt: output.createdAt }], hasMore: false }));
    const image = createFakeImageGenerationApiClient();
    image.getGeneration = vi.fn(async () => job);
    const creations: CreationArtifactsApiClient = { list: vi.fn(async () => [artifact]), create: vi.fn(), rename: vi.fn(), save: vi.fn() } as unknown as CreationArtifactsApiClient;
    render(<App {...createSimulationAppProps()} assistantArtifactId={artifact.id} assistantArtifactMedia="image" assistantEditingApiClient={editing} creationArtifactsApiClient={creations} coreApiClient={core} imageGenerationApiClient={image} />);
    const historyButton = await screen.findByRole("button", { name: "Select Restore hydration" });
    fireEvent.contextMenu(historyButton);
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    await waitFor(() => expect(image.getGeneration).toHaveBeenCalledWith(job.id));
    const prompt = await screen.findByRole("textbox", { name: "Positive Prompt" });
    await waitFor(() => expect(prompt).toHaveValue("restored prompt before hydration"));
    resolveHydration?.(assistant);
    await pendingHydration;
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("restored prompt before hydration"));
  }, 15000);
  it("cancels a pending History restore when a newer Assistant revision arrives first", async () => {
    const user = userEvent.setup();
    const backing = createFakeAssistantEditingApiClient();
    const base = await backing.getArtifact("pdr_restore_new_revision");
    const oldAssistant = await backing.startOver(base.artifactId, {
      canonicalPrompt: { ...base.currentRevision.canonicalPrompt as Record<string, unknown>, media: "image", positive: "old canonical prompt", negative: "" },
      expectedRevisionId: base.currentRevisionId,
      expectedRevisionChecksum: base.currentRevisionChecksum,
    });
    const newAssistant = await backing.startOver(oldAssistant.artifactId, {
      canonicalPrompt: { ...oldAssistant.currentRevision.canonicalPrompt as Record<string, unknown>, media: "image", positive: "new canonical prompt", negative: "" },
      expectedRevisionId: oldAssistant.currentRevisionId,
      expectedRevisionChecksum: oldAssistant.currentRevisionChecksum,
    });
    let resolveHydration: ((value: AssistantArtifact) => void) | undefined;
    const pendingHydration = new Promise<AssistantArtifact>((resolve) => { resolveHydration = resolve; });
    const editing: AssistantEditingApiClient = { ...backing, getArtifact: vi.fn(() => pendingHydration) };
    const output = { media: "image" as const, status: "succeeded" as const, runId: "run_restore_new_revision", outputVersionId: "outv_restore_new_revision", assetId: "ast_restore_new_revision", checksum: "2".repeat(64), assetRoute: "/api/v1/assets/ast_restore_new_revision/content", createdAt: "2026-10-15T01:00:00Z", updatedAt: "2026-10-15T01:00:00Z" };
    const artifact: CreationArtifact = { id: newAssistant.artifactId, media: "image", label: "Restore new revision", prompt: "old artifact prompt", status: "succeeded", revisionId: oldAssistant.currentRevisionId, revisionChecksum: oldAssistant.currentRevisionChecksum, revision: oldAssistant.currentRevision.revision, references: [], settings: {}, outputIds: [output.outputVersionId!], outputCount: 1, latestOutput: output, createdAt: newAssistant.createdAt, updatedAt: oldAssistant.currentRevision.createdAt };
    const job: Job = {
      id: output.runId!, status: "succeeded", progress: 100, prompt: "provider actual new revision", profile: "Image generation", createdAt: output.createdAt, outputKind: "image", assetId: output.assetId, outputVersionId: output.outputVersionId,
      output: { assetRoute: output.assetRoute, width: 1024, height: 1024, label: "New revision output" },
      generationSnapshot: { modelSelectionId: "ims_fake_novelai_v5_full", presetIds: ["pst_pending_restore_12345678"], prompt: "provider actual new revision", draftPrompt: "stale restored prompt", settings: {}, postprocess: { outputChecksum: output.checksum } },
    };
    const core = createFakeCoreApiClient();
    core.listJobsPage = vi.fn(async () => ({ items: [job], hasMore: false }));
    core.listGallery = vi.fn(async () => ({ items: [{ id: "gal_restore_new_revision", outputVersionId: output.outputVersionId!, runId: output.runId!, assetId: output.assetId!, checksum: output.checksum, favorite: false, stage: "final", mediaType: "picture" as const, contentUrl: output.assetRoute, createdAt: output.createdAt }], hasMore: false }));
    const image = createFakeImageGenerationApiClient();
    let resolveGeneration: ((value: Job) => void) | undefined;
    const pendingGeneration = new Promise<Job>((resolve) => { resolveGeneration = resolve; });
    image.getGeneration = vi.fn(() => pendingGeneration);
    const creations: CreationArtifactsApiClient = { list: vi.fn(async () => [artifact]), create: vi.fn(), rename: vi.fn(), save: vi.fn() } as unknown as CreationArtifactsApiClient;
    render(<App {...createSimulationAppProps()} assistantArtifactId={artifact.id} assistantArtifactMedia="image" assistantEditingApiClient={editing} creationArtifactsApiClient={creations} coreApiClient={core} imageGenerationApiClient={image} />);
    const historyButton = await screen.findByRole("button", { name: "Select Restore new revision" });
    fireEvent.contextMenu(historyButton);
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    await waitFor(() => expect(image.getGeneration).toHaveBeenCalledWith(job.id));
    await act(async () => { resolveHydration?.(newAssistant); await pendingHydration; });
    resolveGeneration?.(job);
    await pendingGeneration;
    await waitFor(() => expect(screen.queryByDisplayValue("stale restored prompt")).not.toBeInTheDocument());
  }, 15000);
  it("restores an ordinary two-LoRA History snapshot with strengths and explicit OFF recommendations", async () => {
    const user = userEvent.setup();
    const core = createFakeCoreApiClient();
    const image = createFakeImageGenerationApiClient();
    const checksum = "c".repeat(64);
    const loraOne = "wad_fake_soft_portrait_12345678";
    const loraTwo = "wad_fake_detail_boost_12345678";
    const job: Job = {
      id: "run_ordinary_lora_restore",
      status: "succeeded",
      progress: 100,
      prompt: "ordinary LoRA history",
      profile: "Image generation",
      createdAt: "2026-10-15T01:10:00Z",
      outputKind: "image",
      assetId: "ast_ordinary_lora_restore",
      outputVersionId: "outv_ordinary_lora_restore",
      output: { assetRoute: "/api/v1/assets/ast_ordinary_lora_restore/content", width: 1024, height: 1024, label: "Ordinary LoRA output" },
      generationSnapshot: {
        modelSelectionId: "ims_fake_sdxl_illustrious",
        prompt: "ordinary LoRA history",
        negativePrompt: "",
        settings: {},
        loraSelections: [
          { adapterId: loraOne, strength: 0.35 },
          { adapterId: loraTwo, strength: 0.8 },
        ],
        recommendationSwitches: {
          model: { settingsEnabled: false, promptEnabled: false },
          loras: {
            [loraOne]: { settingsEnabled: false, promptEnabled: false },
            [loraTwo]: { settingsEnabled: false, promptEnabled: false },
          },
        },
        recommendationPresetRefs: [],
      },
    };
    const gallery: CoreGalleryItem = { id: "gal_ordinary_lora_restore", outputVersionId: job.outputVersionId, runId: job.id, assetId: job.assetId, checksum, favorite: false, stage: "final", mediaType: "picture", contentUrl: job.output!.assetRoute, createdAt: job.createdAt };
    core.listJobsPage = vi.fn(async () => ({ items: [job], hasMore: false }));
    core.listGallery = vi.fn(async () => ({ items: [gallery], hasMore: false }));
    image.getGeneration = vi.fn(async () => job);
    render(<App {...createSimulationAppProps()} coreApiClient={core} imageGenerationApiClient={image} />);
    const historyButton = await screen.findByRole("button", { name: "Preview output 1" });
    fireEvent.contextMenu(historyButton);
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    await waitFor(() => expect(image.getGeneration).toHaveBeenCalledWith(job.id));
    await waitFor(() => {
      expect(screen.getByRole("spinbutton", { name: "LoRA 1 strength" })).toHaveValue(0.35);
      expect(screen.getByRole("spinbutton", { name: "LoRA 2 strength" })).toHaveValue(0.8);
    });
    expect(screen.queryByText(/recommendation Preset pin/i)).not.toBeInTheDocument();
  }, 15000);
  it("restores regional local refine values from History through metadata into Create", async () => {
    const user = userEvent.setup();
    const core = createFakeCoreApiClient();
    const image = createFakeImageGenerationApiClient();
    const catalog = await image.getImageGenerationCatalog!();
    const modelId = "ims_fake_sdxl_illustrious";
    const regionalControls = [
      { id: "regional_local_refine_enabled", label: "Regional local refine", type: "boolean" as const, defaultValue: false },
      { id: "regional_local_refine_denoise", label: "Regional refine denoise", type: "number" as const, min: 0, max: 1, step: 0.05, defaultValue: 0.25 },
    ];
    image.getImageGenerationCatalog = vi.fn(async () => ({ ...catalog, selections: catalog.selections.map((item) => item.imageModelSelectionId === modelId ? { ...item, controls: regionalControls } : item), defaults: { ...catalog.defaults, image_model_selection_id: modelId } }));
    const job: Job = {
      id: "run_regional_history_restore",
      status: "succeeded",
      progress: 100,
      prompt: "regional history",
      profile: "Image generation",
      createdAt: "2026-10-15T01:20:00Z",
      outputKind: "image",
      assetId: "ast_regional_history_restore",
      outputVersionId: "outv_regional_history_restore",
      output: { assetRoute: "/api/v1/assets/ast_regional_history_restore/content", width: 1024, height: 1024, label: "Regional history output" },
      generationSnapshot: { modelSelectionId: modelId, prompt: "regional history", settings: { regional_local_refine_enabled: true, regional_local_refine_denoise: 0.25 } },
    };
    const checksum = "d".repeat(64);
    const gallery: CoreGalleryItem = { id: "gal_regional_history_restore", outputVersionId: job.outputVersionId, runId: job.id, assetId: job.assetId, checksum, favorite: false, stage: "final", mediaType: "picture", contentUrl: job.output!.assetRoute, createdAt: job.createdAt };
    core.listJobsPage = vi.fn(async () => ({ items: [job], hasMore: false }));
    core.listGallery = vi.fn(async () => ({ items: [gallery], hasMore: false }));
    image.getGeneration = vi.fn(async () => job);
    render(<App {...createSimulationAppProps()} coreApiClient={core} imageGenerationApiClient={image} />);
    const historyButton = await screen.findByRole("button", { name: "Preview output 1" });
    fireEvent.contextMenu(historyButton);
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    await waitFor(() => expect(image.getGeneration).toHaveBeenCalledWith(job.id));
    await waitFor(() => expect(screen.getByRole("switch", { name: "Regional local refine" })).toBeChecked());
    expect(screen.getByRole("spinbutton", { name: "Regional refine denoise" })).toHaveValue(0.25);
  }, 15000);
  it("restores structured Image History semantics without flattening character prompts into the common prompt", async () => {
    const user = userEvent.setup();
    const core = createFakeCoreApiClient();
    const image = createFakeImageGenerationApiClient();
    const modelId = "ims_fake_novelai_v5_full";
    const checksum = "e".repeat(64);
    const job: Job = {
      id: "run_structured_history_restore",
      status: "succeeded",
      progress: 100,
      prompt: "shared neutral scene",
      profile: "Image generation",
      createdAt: "2026-10-15T01:30:00Z",
      outputKind: "image",
      assetId: "ast_structured_history_restore",
      outputVersionId: "outv_structured_history_restore",
      output: { assetRoute: "/api/v1/assets/ast_structured_history_restore/content", width: 1024, height: 1024, label: "Structured history output" },
      generationSnapshot: {
        modelSelectionId: modelId,
        prompt: "shared neutral scene",
        negativePrompt: "",
        settings: {},
        imageSemantics: {
          characters: [
            { label: "left", prompt: "left character", negativePrompt: "", position: { x: 0.25, y: 0.5 }, region: { x: 0, y: 0, width: 0.5, height: 1 } },
            { label: "right", prompt: "right character", negativePrompt: "", position: { x: 0.75, y: 0.5 }, region: { x: 0.5, y: 0, width: 0.5, height: 1 } },
          ],
          preserveCharacterOrder: true,
          vibes: [],
        },
        postprocess: { outputChecksum: checksum },
      },
    };
    const gallery: CoreGalleryItem = { id: "gal_structured_history_restore", outputVersionId: job.outputVersionId, runId: job.id, assetId: job.assetId, checksum, favorite: false, stage: "final", mediaType: "picture", contentUrl: job.output!.assetRoute, createdAt: job.createdAt };
    core.listJobsPage = vi.fn(async () => ({ items: [job], hasMore: false }));
    core.listGallery = vi.fn(async () => ({ items: [gallery], hasMore: false }));
    image.getGeneration = vi.fn(async () => job);
    render(<App {...createSimulationAppProps()} coreApiClient={core} imageGenerationApiClient={image} />);
    const historyButton = await screen.findByRole("button", { name: "Preview output 1" });
    fireEvent.contextMenu(historyButton);
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    await waitFor(() => expect(image.getGeneration).toHaveBeenCalledWith(job.id));
    expect(await screen.findByRole("textbox", { name: "Positive Prompt" })).toHaveValue("shared neutral scene");
    expect(await screen.findByText(/Loaded from image metadata:.*Structured image semantics/)).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Character 1 positive prompt" })).toHaveValue("left character"));
    expect(screen.getByRole("textbox", { name: "Character 2 positive prompt" })).toHaveValue("right character");
    expect(screen.getByRole("textbox", { name: "Character 1 name" })).toHaveValue("left");
    expect(screen.getByRole("textbox", { name: "Character 2 name" })).toHaveValue("right");
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).not.toHaveValue(expect.stringContaining("left character"));
  }, 15000);
  it("遅い既存Image一覧がDepth比較・再利用中と再読込後のPrevis URLを上書きしない", async () => {
    const user = userEvent.setup();
    const id = "pvp_hydration_regression";
    const source = { source_type: "asset" as const, source_id: "ast_previs_source", asset_id: "ast_previs_source", checksum: "a".repeat(64), mime_type: "video/mp4" };
    const depth: PrevisStage = { stage_id: "pvs_hydration_depth", session_id: id, stage: "depth", status: "succeeded", run_id: "run_hydration_depth", request_digest: "b".repeat(64), dependency_digest: "c".repeat(64), request_snapshot: { source, depth_settings: {} }, output: { ...source, source_id: "ast_previs_depth", asset_id: "ast_previs_depth", checksum: "d".repeat(64) }, quote: null, can_resume_result: false, cancellation: { studio_cancelled: false, external_stop_confirmed: false, charges_may_apply: false }, created_at: "2026-10-12T00:00:00Z" };
    const saved: PrevisSession = { ...initialPrevisDraft(), session_id: id, revision: 1, source, stages: [depth], created_at: "2026-10-12T00:00:00Z", updated_at: "2026-10-12T00:00:00Z" };
    const previs: PrevisVideoApiClient = {
      getCapabilities: vi.fn(async () => ({ previs: { available: false }, depth: { available: true }, final: { available: false } })),
      listSessions: vi.fn(async () => [saved]), getSession: vi.fn(async () => saved),
      createSession: vi.fn(), updateSession: vi.fn(), preparePrevis: vi.fn(), prepareFinal: vi.fn(), prepareDepth: vi.fn(async () => depth),
      exportAgentWorkOrder: vi.fn(), importAgentCandidate: vi.fn(),
      approveEgress: vi.fn(), approveStage: vi.fn(), adoptStage: vi.fn(), cancelStage: vi.fn(), resumeResult: vi.fn(),
    };
    let resolveList!: (items: CreationArtifact[]) => void;
    const pendingList = new Promise<CreationArtifact[]>(resolve => { resolveList = resolve; });
    const creations: CreationArtifactsApiClient = { list: vi.fn(() => pendingList), create: vi.fn(), rename: vi.fn(), save: vi.fn() };
    const oldFrame: CreationArtifact = { id: "pdr_old_frame", media: "image", label: "以前の動画フレーム", prompt: "以前の画像", status: "draft", revisionId: "prv_old_frame", revisionChecksum: "e".repeat(64), revision: 1, settings: { video_frame_context: { timestamp_ms: 625 } }, references: [], outputIds: [], outputCount: 0, createdAt: "", updatedAt: "" };
    const props = createSimulationAppProps();
    const previousUrl = window.location.href;
    window.history.replaceState(null, "", `/?studio=create&surface=video-generate&video=previs&previs=${id}`);
    const assertPrevisRoute = () => {
      const query = new URLSearchParams(window.location.search);
      expect(query.get("surface")).toBe("video-generate"); expect(query.get("video")).toBe("previs"); expect(query.get("previs")).toBe(id); expect(query.has("artifact")).toBe(false);
      expect(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(動画|Video)$/ })).toHaveAttribute("aria-current", "page");
    };
    try {
      const view = render(<App {...props} persistNavigation previsVideoApiClient={previs} creationArtifactsApiClient={creations} />);
      await waitFor(() => expect(screen.getByRole("tab", { name: "Depth" })).toBeEnabled());
      await user.click(screen.getByRole("tab", { name: "Depth" }));
      await act(async () => { resolveList([oldFrame]); await pendingList; });
      assertPrevisRoute(); expect(screen.getByRole("tab", { name: "Depth" })).toHaveAttribute("aria-selected", "true");
      expect(document.getElementById("video-panel-previs")).toHaveClass("video-host");
      expect(document.getElementById("video-panel-previs")).not.toHaveStyle({ display: "contents" });
      await user.click(screen.getByRole("button", { name: "Depthだけを作成・再利用" }));
      await waitFor(() => expect(previs.prepareDepth).toHaveBeenCalledOnce());
      await waitFor(() => expect(screen.getByRole("button", { name: "Depthだけを作成・再利用" })).toBeEnabled());
      assertPrevisRoute(); expect(previs.approveStage).not.toHaveBeenCalled();
      // 同じURLのApp再mountでも、既存作品一覧よりPrevis sessionの復元を優先する。
      view.unmount();
      render(<App {...props} persistNavigation previsVideoApiClient={previs} creationArtifactsApiClient={creations} />);
      await waitFor(() => expect(creations.list).toHaveBeenCalledTimes(2));
      await waitFor(() => expect(screen.getByRole("tab", { name: "Depth" })).toBeEnabled());
      assertPrevisRoute();
    } finally { window.history.replaceState(null, "", previousUrl); }
  });

  it("keeps an H3 Production deep link while the unrelated artifact list hydrates", async () => {
    const id = `h3prod_${"a".repeat(32)}`;
    const document = { id, title: "Production deep link", revision: 1, profile_id: "", brief: "", scenes: [newScene()], published: false, created_at: "", updated_at: "" };
    const h3 = createFakeH3ApiClient();
    h3.production = createH3ProductionClient({ fetchImpl: vi.fn(async url => new Response(JSON.stringify(String(url).endsWith("/profiles") || String(url).endsWith("/readiness") ? { ready: false, profiles: [], issues: [] } : String(url).endsWith("/references") ? [] : String(url).endsWith(id) ? document : [document]))) });
    const artifacts = createFakeCreationArtifactsApiClient();
    await artifacts.create({ media: "image", label: "Unrelated image", prompt: "Image only", idempotencyKey: "h3-deep-link-image" });
    window.history.replaceState(null, "", `/?studio=create&surface=video-director&h3Production=${id}`);
    try {
      render(<App {...createSimulationAppProps()} persistNavigation h3ApiClient={h3} creationArtifactsApiClient={artifacts} />);
      await waitFor(() => expect(screen.getByLabelText("Production title")).toHaveValue("Production deep link"));
      expect(new URLSearchParams(window.location.search).get("surface")).toBe("video-director");
      expect(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(動画|Video)$/ })).toHaveAttribute("aria-current", "page");
    } finally { window.history.replaceState(null, "", "/"); }
  });
  it("creates and selects a Project-scoped document without browser storage", async () => {
    const user = userEvent.setup();
    render(<App {...createSimulationAppProps({ imageGenerationApiClient: undefined })} creationArtifactsApiClient={createFakeCreationArtifactsApiClient()} />);
    await openCreationDocumentTools(user);
    await user.click(screen.getByRole("button", { name: /New image/i }));
    expect(await screen.findByRole("region", { name: "Current Creation" })).toBeInTheDocument();
    expect(screen.getByText(/Image draft/i)).toBeInTheDocument();
    // Simulation consent alone never creates a Project action. The image
    // adapter must be explicitly owned by this composition root.
    expect(screen.queryByRole("button", { name: "Generate" })).not.toBeInTheDocument();
    expect(screen.getByRole("status", { name: "Image generation capability unavailable" })).toBeInTheDocument();
    expect(screen.getByText("References")).toBeInTheDocument();
    expect(screen.getByText("Server-selected capability")).toBeInTheDocument();
    expect(window.localStorage.getItem("generation-studio:assistant-artifact")).toBeNull();
  });

  it("keeps Video as the primary media choice without exposing component taxonomy", async () => {
    const user = userEvent.setup();
    render(<App {...createSimulationAppProps()} creationArtifactsApiClient={createFakeCreationArtifactsApiClient()} />);
    await openCreationDocumentTools(user);
    await user.click(screen.getByRole("button", { name: /New video/i }));
    expect(await screen.findByRole("region", { name: "Current Creation" })).toBeInTheDocument();
    expect(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(動画|Video)$/ })).toBeInTheDocument();
    expect(screen.getByLabelText("Final video prompt")).toBeInTheDocument();
    expect(screen.queryByLabelText("Current Creative Prompt")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Generate" })).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: /^(詳細設定|Advanced)$/ }).length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("Latest output")).toBeInTheDocument();
    expect(screen.queryByRole("tab", { name: "General Video" })).not.toBeInTheDocument();
    expect(screen.queryByRole("tab", { name: "MiniMax H3" })).not.toBeInTheDocument();
    expect(screen.queryByRole("tab", { name: "Manual Video" })).not.toBeInTheDocument();
  });

  it("allows an unowned image surface to Generate without a Project draft", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const created = vi.spyOn(imageClient, "createGeneration");
    render(<LLMWorkspace apiClient={createFakeLLMApiClient()} h3ApiClient={createFakeH3ApiClient()} creationArtifactsApiClient={createFakeCreationArtifactsApiClient()} creationArtifacts={[]} imageGenerationApiClient={imageClient} subtab="compose" createSurface="image-generate" prompt="Unowned prompt" setPrompt={() => undefined} onManualGenerate={async () => undefined} onOpenLibrary={() => undefined} onOpenGallery={() => undefined} patterns={defaultPatterns()} renderProfiles={[]} allowSimulation />);
    const generate = await screen.findByRole("button", { name: /^Generate$/ });
    await waitFor(() => expect(generate).not.toBeDisabled());
    await user.click(generate);
    await waitFor(() => expect(created).toHaveBeenCalledTimes(1));
    expect(created).toHaveBeenCalledWith(expect.objectContaining({ prompt: "Unowned prompt" }));
  });

  it("disables the Project Generate action while the owned image adapter is unavailable", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const capabilities = await imageClient.getCapabilities();
    vi.spyOn(imageClient, "getCapabilities").mockResolvedValue({ ...capabilities, available: false });
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const artifact: CreationArtifact = { id: "pdr_image_readiness_gate", media: "image", label: "Readiness gate", prompt: "A prompt", status: "edited", revisionId: "prv_image_readiness_gate", revisionChecksum: "a".repeat(64), revision: 1, references: [], settings: {}, outputIds: [], outputCount: 0, createdAt: "2026-08-30T00:00:00Z", updatedAt: "2026-08-30T00:00:00Z" };
    const { container } = render(<LLMWorkspace apiClient={createFakeLLMApiClient()} creationArtifactsApiClient={createFakeCreationArtifactsApiClient()} creationArtifacts={[artifact]} activeCreationArtifact={artifact} imageGenerationApiClient={imageClient} subtab="compose" createSurface="image-generate" prompt="A prompt" setPrompt={vi.fn()} onManualGenerate={async () => undefined} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} patterns={defaultPatterns()} renderProfiles={[]} allowSimulation />);
    const workspace = within(container);
    const previewControls = workspace.getByRole("navigation", { name: "Preview controls" });
    const dialog = await openCreationDocumentTools(user, previewControls);
    await within(dialog).findByRole("region", { name: "Current Creation" });
    await closeCreationDocumentTools(user, dialog);
    const generate = workspace.getByRole("button", { name: "Generate" });
    await waitFor(() => expect(generate).toBeDisabled());
    expect(screen.getAllByText(/画像生成プロバイダー/).length).toBeGreaterThan(0);
    await user.click(generate);
    expect(createGeneration).not.toHaveBeenCalled();
  });

  it("invalidates parent image readiness across an Image → Video → Image remount", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const getCapabilities = imageClient.getCapabilities.bind(imageClient);
    let capabilityCalls = 0;
    let blockRemount = false;
    let remountPending: Promise<void> | undefined;
    let releaseRemount: (() => void) | undefined;
    vi.spyOn(imageClient, "getCapabilities").mockImplementation(async () => {
      capabilityCalls += 1;
      if (blockRemount) {
        remountPending ??= new Promise<void>((resolve) => { releaseRemount = resolve; });
        await remountPending;
      }
      return getCapabilities();
    });
    const artifact: CreationArtifact = { id: "pdr_image_remount", media: "image", label: "Remount image", prompt: "A remount-safe image", status: "edited", revisionId: "prv_image_remount", revisionChecksum: "a".repeat(64), revision: 1, references: [], settings: {}, outputIds: [], outputCount: 0, createdAt: "2026-08-30T00:00:00Z", updatedAt: "2026-08-30T00:00:00Z" };
    function Harness() {
      const [subtab, setSubtab] = useState<"compose" | "video">("compose");
      return <>
        <button type="button" onClick={() => setSubtab((current) => current === "compose" ? "video" : "compose")}>Toggle create media</button>
        <LLMWorkspace apiClient={createFakeLLMApiClient()} h3ApiClient={createFakeH3ApiClient()} creationArtifactsApiClient={createFakeCreationArtifactsApiClient()} creationArtifacts={[artifact]} activeCreationArtifact={artifact} imageGenerationApiClient={imageClient} subtab={subtab} onSubtabChange={(next) => { if (next === "compose" || next === "video") setSubtab(next); }} createSurface="image-generate" prompt={artifact.prompt!} setPrompt={vi.fn()} onManualGenerate={async () => undefined} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} patterns={defaultPatterns()} renderProfiles={[]} allowSimulation />
      </>;
    }
    render(<Harness />);
    await openCreationDocumentTools(user);
    await screen.findByRole("region", { name: "Current Creation" });
    await closeCreationDocumentTools(user);
    const initialGenerate = screen.getByRole("button", { name: "Generate" });
    await waitFor(() => expect(initialGenerate).not.toBeDisabled());
    expect(capabilityCalls).toBeGreaterThanOrEqual(1);

    blockRemount = true;
    await user.click(screen.getByRole("button", { name: "Toggle create media" }));
    await waitFor(() => expect(screen.getByRole("tab", { name: /^(動画|Video)$/ })).toHaveAttribute("aria-selected", "true"));
    await user.click(screen.getByRole("button", { name: "Toggle create media" }));
    await openCreationDocumentTools(user);
    await screen.findByRole("region", { name: "Current Creation" });
    await closeCreationDocumentTools(user);
    const remountedGenerate = screen.getByRole("button", { name: "Generate" });
    await waitFor(() => expect(capabilityCalls).toBeGreaterThanOrEqual(2));
    expect(remountedGenerate).toBeDisabled();
    await user.click(remountedGenerate);
    expect(createGeneration).not.toHaveBeenCalled();

    releaseRemount?.();
    await waitFor(() => expect(remountedGenerate).not.toBeDisabled());
  }, 15000);

  it("does not replace the selected Project Video document when Generate reports back", async () => {
    const user = userEvent.setup();
    render(<App {...createSimulationAppProps()} creationArtifactsApiClient={createFakeCreationArtifactsApiClient()} />);
    await openCreationDocumentTools(user);
    await user.click(screen.getByRole("button", { name: /New video/i }));
    const current = await screen.findByRole("region", { name: "Current Creation" });
    const initialLabel = within(current).getByRole("heading", { level: 2 }).textContent;
    await closeCreationDocumentTools(user);
    await user.click(screen.getByRole("button", { name: /^Generate$/ }));
    await openCreationDocumentTools(user);
    expect(within(screen.getByRole("region", { name: "Current Creation" })).getByRole("heading", { level: 2 })).toHaveTextContent(initialLabel ?? "");
  }, 15000);

  it("CAS-saves an edited Project Video before creating its H3 job", async () => {
    const user = userEvent.setup();
    const h3 = createFakeH3ApiClient();
    const createJob = vi.spyOn(h3, "createJob");
    const assistant = createFakeLLMApiClient();
    assistant.getAssistantCapabilities = h3.getAssistantCapabilities!;
    const sourceChecksum = "c".repeat(64);
    const artifact: CreationArtifact = { id: "pdr_video_cas_save", media: "video", label: "CAS video", prompt: "Prompt A", status: "edited", revisionId: "prv_video_cas_a", revisionChecksum: "a".repeat(64), revision: 1, references: [{ reference_id: "ast_project_video_source", checksum: sourceChecksum, role: "source_asset", source_type: "asset" }], settings: {}, outputIds: [], outputCount: 0, createdAt: "2026-08-30T00:00:00Z", updatedAt: "2026-08-30T00:00:00Z" };
    const save = vi.fn(async () => ({ ...artifact, prompt: "Prompt B", revisionId: "prv_video_cas_b", revisionChecksum: "b".repeat(64), revision: 2 }));

    render(<LLMWorkspace apiClient={assistant} h3ApiClient={h3} h3Assets={[{ assetId: "ast_project_video_source", checksum: sourceChecksum, label: "Project image output", role: "detail", weight: 1, approved: true, traits: [], mediaType: "picture", mimeType: "image/png" }]} creationArtifactsApiClient={createFakeCreationArtifactsApiClient()} creationArtifacts={[artifact]} activeCreationArtifact={artifact} onCreationArtifactSave={save} subtab="video" createSurface="video-director" videoSubtab="h3" prompt="Prompt B" setPrompt={() => undefined} onManualGenerate={async () => undefined} onOpenLibrary={() => undefined} onOpenGallery={() => undefined} patterns={defaultPatterns()} renderProfiles={[]} allowSimulation />);

    await waitFor(() => expect(screen.getAllByRole("option", { name: /H3 Planner/, hidden: true }).length).toBeGreaterThan(0));
    const generate = screen.getByRole("button", { name: /Plan H3/ });
    await waitFor(() => expect(generate).toBeEnabled());
    await user.click(generate);
    await waitFor(() => expect(createJob).toHaveBeenCalledTimes(1));
    expect(save).toHaveBeenCalledWith(artifact, "Prompt B", expect.objectContaining({ references: expect.arrayContaining([expect.objectContaining({ reference_id: "ast_project_video_source", checksum: sourceChecksum })]), settings: expect.objectContaining({ video_input_mode: "I2VA" }) }));
    expect(save.mock.invocationCallOrder[0]).toBeLessThan(createJob.mock.invocationCallOrder[0]);
    expect(createJob).toHaveBeenCalledWith(expect.objectContaining({ naturalRequest: "Prompt B", promptDraftId: artifact.id, mode: "I2VA", assetBindings: [expect.objectContaining({ sourceId: "ast_project_video_source", sourceChecksum, role: "first_frame" })] }));
  });

  it("creates no H3 job when the Project Video CAS save fails", async () => {
    const user = userEvent.setup();
    const h3 = createFakeH3ApiClient();
    const createJob = vi.spyOn(h3, "createJob");
    const assistant = createFakeLLMApiClient();
    assistant.getAssistantCapabilities = h3.getAssistantCapabilities!;
    const artifact: CreationArtifact = { id: "pdr_video_cas_conflict", media: "video", label: "CAS conflict video", prompt: "Prompt A", status: "edited", revisionId: "prv_video_conflict_a", revisionChecksum: "a".repeat(64), revision: 1, references: [], settings: {}, outputIds: [], outputCount: 0, createdAt: "2026-08-30T00:00:00Z", updatedAt: "2026-08-30T00:00:00Z" };
    const save = vi.fn(async () => { throw new Error("stale Project Video revision"); });

    render(<LLMWorkspace apiClient={assistant} h3ApiClient={h3} creationArtifactsApiClient={createFakeCreationArtifactsApiClient()} creationArtifacts={[artifact]} activeCreationArtifact={artifact} onCreationArtifactSave={save} subtab="video" createSurface="video-director" videoSubtab="h3" prompt="Prompt B" setPrompt={() => undefined} onManualGenerate={async () => undefined} onOpenLibrary={() => undefined} onOpenGallery={() => undefined} patterns={defaultPatterns()} renderProfiles={[]} allowSimulation />);

    await waitFor(() => expect(screen.getAllByRole("option", { name: /H3 Planner/, hidden: true }).length).toBeGreaterThan(0));
    const generate = screen.getByRole("button", { name: /Plan H3/ });
    await waitFor(() => expect(generate).toBeEnabled());
    await user.click(generate);
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    expect(createJob).not.toHaveBeenCalled();
  });

  it("ignores a late artifact hydration after the user switches documents", async () => {
    const user = userEvent.setup();
    const backing = createFakeAssistantEditingApiClient();
    const baseA = await backing.getArtifact("pdr_switch_race_a");
    const baseB = await backing.getArtifact("pdr_switch_race_b");
    const artifactA = await backing.startOver(baseA.artifactId, { canonicalPrompt: { ...baseA.currentRevision.canonicalPrompt, media: "image", positive: "Prompt A", negative: "" }, expectedRevisionId: baseA.currentRevisionId, expectedRevisionChecksum: baseA.currentRevisionChecksum });
    const artifactB = await backing.startOver(baseB.artifactId, { canonicalPrompt: { ...baseB.currentRevision.canonicalPrompt, media: "image", positive: "Prompt B", negative: "" }, expectedRevisionId: baseB.currentRevisionId, expectedRevisionChecksum: baseB.currentRevisionChecksum });
    let resolveA: ((value: AssistantArtifact) => void) | undefined;
    const pendingA = new Promise<AssistantArtifact>((resolve) => { resolveA = resolve; });
    const editingClient: AssistantEditingApiClient = { ...backing, getArtifact: vi.fn((id: string) => id === artifactA.artifactId ? pendingA : backing.getArtifact(id)) };
    const toCreation = (artifact: AssistantArtifact, label: string): CreationArtifact => ({ id: artifact.artifactId, media: "image", label, status: "edited", revisionId: artifact.currentRevisionId, revisionChecksum: artifact.currentRevisionChecksum, revision: artifact.currentRevision.revision, references: [], settings: {}, outputIds: [], outputCount: 0, createdAt: artifact.createdAt, updatedAt: artifact.currentRevision.createdAt });
    const creationA = toCreation(artifactA, "Draft A");
    const creationB = toCreation(artifactB, "Draft B");
    const creationClient: CreationArtifactsApiClient = { list: vi.fn(async () => [creationA, creationB]), create: vi.fn(), rename: vi.fn(), save: vi.fn() } as unknown as CreationArtifactsApiClient;
    render(<App {...createSimulationAppProps()} creationArtifactsApiClient={creationClient} assistantEditingApiClient={editingClient} />);
    await openCreationDocumentTools(user);
    await user.click(await screen.findByRole("button", { name: /Draft B/ }));
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("Prompt B"));
    resolveA?.(artifactA);
    await act(async () => { await pendingA; });
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("Prompt B");
    expect(within(screen.getByRole("region", { name: "Current Creation" })).getByRole("heading", { level: 2 })).toHaveTextContent("Draft B");
  }, 15000);

  it("does not let initial artifact-list hydration undo newer navigation", async () => {
    const user = userEvent.setup();
    const backing = createFakeAssistantEditingApiClient();
    const artifact = await backing.getArtifact("pdr_late_list_navigation");
    const creation: CreationArtifact = { id: artifact.artifactId, media: "image", label: "Late list draft", prompt: "Late list prompt", status: "edited", revisionId: artifact.currentRevisionId, revisionChecksum: artifact.currentRevisionChecksum, revision: artifact.currentRevision.revision, references: [], settings: {}, outputIds: [], outputCount: 0, createdAt: artifact.createdAt, updatedAt: artifact.currentRevision.createdAt };
    let resolveList: ((items: CreationArtifact[]) => void) | undefined;
    const pendingList = new Promise<CreationArtifact[]>((resolve) => { resolveList = resolve; });
    const creationClient: CreationArtifactsApiClient = { list: vi.fn(() => pendingList), create: vi.fn(), rename: vi.fn(), save: vi.fn() } as unknown as CreationArtifactsApiClient;

    render(<App {...createSimulationAppProps()} creationArtifactsApiClient={creationClient} assistantEditingApiClient={backing} />);
    await user.click(screen.getAllByRole("button", { name: /^(素材|ライブラリ|Library)$/i })[0]);
    expect(await screen.findByRole("heading", { name: /^(素材|ライブラリ|Library)$/ })).toBeInTheDocument();
    await act(async () => { resolveList?.([creation]); await pendingList; });
    expect(creationClient.list).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("heading", { name: /^(素材|ライブラリ|Library)$/ })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Late list draft" })).not.toBeInTheDocument();
  });

  it("does not let initial artifact-list hydration close the Project Storyboard", async () => {
    const user = userEvent.setup();
    const backing = createFakeAssistantEditingApiClient();
    const artifact = await backing.getArtifact("pdr_late_storyboard_navigation");
    const creation: CreationArtifact = { id: artifact.artifactId, media: "image", label: "Late Storyboard draft", prompt: "Late prompt", status: "edited", revisionId: artifact.currentRevisionId, revisionChecksum: artifact.currentRevisionChecksum, revision: artifact.currentRevision.revision, references: [], settings: {}, outputIds: [], outputCount: 0, createdAt: artifact.createdAt, updatedAt: artifact.currentRevision.createdAt };
    let resolveList: ((items: CreationArtifact[]) => void) | undefined;
    const pendingList = new Promise<CreationArtifact[]>((resolve) => { resolveList = resolve; });
    const creationClient: CreationArtifactsApiClient = { list: vi.fn(() => pendingList), create: vi.fn(), rename: vi.fn(), save: vi.fn() } as unknown as CreationArtifactsApiClient;
    const sequenceClient = { listSequences: vi.fn(async () => []), listTemplates: vi.fn(async () => []) } as unknown as SequenceApiClient;

    render(<App {...createSimulationAppProps()} creationArtifactsApiClient={creationClient} assistantEditingApiClient={backing} sequenceApiClient={sequenceClient} />);
    await user.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(絵コンテ|Storyboard)$/ }));
    expect(await screen.findByRole("heading", { name: "Storyboards" })).toBeInTheDocument();
    await act(async () => { resolveList?.([creation]); await pendingList; });
    expect(screen.getByRole("heading", { name: "Storyboards" })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Late Storyboard draft" })).not.toBeInTheDocument();
  });

  it("does not let same-artifact GET hydration clobber a local prompt edit", async () => {
    const user = userEvent.setup();
    const backing = createFakeAssistantEditingApiClient();
    const artifact = await backing.getArtifact("pdr_same_artifact_hydration");
    const creation: CreationArtifact = { id: artifact.artifactId, media: "image", label: "Same artifact", prompt: "Canonical prompt A", status: "edited", revisionId: artifact.currentRevisionId, revisionChecksum: artifact.currentRevisionChecksum, revision: artifact.currentRevision.revision, references: [], settings: {}, outputIds: [], outputCount: 0, createdAt: artifact.createdAt, updatedAt: artifact.currentRevision.createdAt };
    let resolveHydration: ((value: AssistantArtifact) => void) | undefined;
    const pendingHydration = new Promise<AssistantArtifact>((resolve) => { resolveHydration = resolve; });
    const editingClient: AssistantEditingApiClient = { ...backing, getArtifact: vi.fn(() => pendingHydration) };
    const creationClient: CreationArtifactsApiClient = { list: vi.fn(async () => [creation]), create: vi.fn(), rename: vi.fn(), save: vi.fn() } as unknown as CreationArtifactsApiClient;

    render(<App {...createSimulationAppProps()} creationArtifactsApiClient={creationClient} assistantEditingApiClient={editingClient} />);
    const prompt = await screen.findByRole("textbox", { name: "Positive Prompt" });
    await waitFor(() => expect(prompt).toHaveValue("Canonical prompt A"));
    await waitFor(() => expect(editingClient.getArtifact).toHaveBeenCalledWith(artifact.artifactId));
    await user.clear(prompt);
    await user.type(prompt, "Local prompt B");
    await act(async () => { resolveHydration?.(artifact); await pendingHydration; });
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("Local prompt B");
  });

  it("Assistant接続中も画像の編集欄と設定を一緒に保存し、Editで同じ欄へ戻る", async () => {
    const user = userEvent.setup();
    const backing = createFakeAssistantEditingApiClient();
    const base = await backing.getArtifact("pdr_single_image_editor");
    const assistant = await backing.startOver(base.artifactId, { canonicalPrompt: { ...base.currentRevision.canonicalPrompt, media: "image", positive: "Saved prompt" }, expectedRevisionId: base.currentRevisionId, expectedRevisionChecksum: base.currentRevisionChecksum });
    const artifact: CreationArtifact = {
      id: assistant.artifactId, media: "image", label: "Single image editor", prompt: "Saved prompt",
      status: "edited", revisionId: assistant.currentRevisionId, revisionChecksum: assistant.currentRevisionChecksum,
      revision: assistant.currentRevision.revision, references: [], settings: {}, outputIds: [], outputCount: 0,
      createdAt: assistant.createdAt, updatedAt: assistant.currentRevision.createdAt,
    };
    const save = vi.fn(async (): Promise<CreationArtifact> => artifact);
    const creations: CreationArtifactsApiClient = { list: vi.fn(async () => [artifact]), create: vi.fn(), rename: vi.fn(), save };
    const getArtifact = vi.spyOn(backing, "getArtifact");
    render(<App {...createSimulationAppProps({ creationArtifactsApiClient: creations, assistantEditingApiClient: backing })} />);
    const selector = await openCreationDocumentTools(user);
    await user.click(await within(selector).findByRole("button", { name: /Single image editor/ }));
    await waitFor(() => expect(getArtifact).toHaveBeenCalledWith(artifact.id));
    await closeCreationDocumentTools(user, selector);
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("Saved prompt"));
    const prompt = screen.getByRole("textbox", { name: "Positive Prompt" });
    fireEvent.change(prompt, { target: { value: "New image prompt" } });
    const dialog = await openCreationDocumentTools(user);
    expect(within(dialog).queryByLabelText("Current Creative Prompt")).not.toBeInTheDocument();
    await user.click(within(dialog).getByRole("button", { name: "Save draft" }));
    await waitFor(() => expect(save).toHaveBeenCalledWith(artifact.id, expect.objectContaining({ prompt: "New image prompt", expectedRevisionId: artifact.revisionId })));
    await user.click(within(dialog).getByRole("button", { name: "Edit" }));
    await waitFor(() => expect(prompt).toHaveFocus());
  }, 15000);

  it("waits for the selected Preset before saving its settings and restores the saved revision", async () => {
    const image = createFakeImageGenerationApiClient();
    const catalog = await image.getImageGenerationCatalog!();
    const model = catalog.selections.find((item) => item.imageModelSelectionId === "ims_fake_novelai_v5_full")!;
    const preset: PresetRevision = {
      presetId: "pst_deferred_draft_12345678", revisionId: "psr_deferred_draft_12345678", revision: 1,
      workspaceId: "wsp_fixture", projectId: "prj_fixture", ownerPrincipalId: "prn_fixture",
      name: "Deferred preset", description: "", prompt: "", imageSettings: {}, generationSettings: {}, attachments: [],
      modelId: null, modelFamily: null, metadata: {}, checksum: "a".repeat(64), createdAt: "",
    };
    const backing = createFakeAssistantEditingApiClient();
    const base = await backing.getArtifact("pdr_deferred_preset");
    const assistant = await backing.startOver(base.artifactId, {
      canonicalPrompt: { ...base.currentRevision.canonicalPrompt, media: "image", positive: "Draft positive" },
      expectedRevisionId: base.currentRevisionId, expectedRevisionChecksum: base.currentRevisionChecksum,
    });
    let artifact: CreationArtifact = {
      id: assistant.artifactId, media: "image", label: "Deferred preset draft", prompt: "Draft positive",
      status: "edited", revisionId: assistant.currentRevisionId, revisionChecksum: assistant.currentRevisionChecksum,
      revision: assistant.currentRevision.revision, references: [], settings: {}, outputIds: [], outputCount: 0,
      createdAt: "", updatedAt: "",
    };
    const save = vi.fn<CreationArtifactsApiClient["save"]>(async (_id, payload) => {
      artifact = { ...artifact, prompt: payload.prompt, negative: payload.negative, settings: payload.settings ?? {}, references: payload.references ?? [], revisionId: "prv_preset_saved", revisionChecksum: "c".repeat(64), revision: artifact.revision + 1 };
      return artifact;
    });
    const creations: CreationArtifactsApiClient = { list: vi.fn(async () => [artifact]), create: vi.fn(), rename: vi.fn(), save };
    let finishResolve!: (result: ResolvedPreset) => void;
    const pendingPreset = new Promise<ResolvedPreset>((resolve) => { finishResolve = resolve; });
    const presetApiClient: PresetApiClient = {
      list: vi.fn(async () => ({ items: [preset], total: 1 })), create: vi.fn(), get: vi.fn(), patch: vi.fn(), remove: vi.fn(),
      resolve: vi.fn(() => pendingPreset),
    };
    const props = createSimulationAppProps({ creationArtifactsApiClient: creations, assistantEditingApiClient: backing, imageGenerationApiClient: image, presetApiClient });
    const view = render(<App {...props} />);
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("Draft positive"));
    const tools = await screen.findByText("Prompt Tools / Presets", { selector: "summary" });
    const presetTools = tools.closest("details");
    if (presetTools) presetTools.open = true;
    const picks = screen.getByRole("region", { name: "Generation Preset Quick Picks", hidden: true });
    fireEvent.click(await within(picks).findByRole("button", { name: preset.name, hidden: true }));
    await waitFor(() => expect(presetApiClient.resolve).toHaveBeenCalledWith({ presetIds: [preset.presetId] }));
    fireEvent.click(await screen.findByRole("button", { name: "Creation / Save / Rename" }));
    const dialog = await screen.findByRole("dialog", { name: "Creation / Save / Rename" });
    const saveDraft = within(dialog).getByRole("button", { name: "Save draft" });
    fireEvent.click(saveDraft);
    expect(saveDraft).toBeDisabled();
    expect(save).not.toHaveBeenCalled();
    const resolved: ResolvedPreset = {
      prompt: { positive: "Preset positive", negative: "Preset negative" }, generationSettings: { seed: 83 },
      imageSettings: {}, attachments: [], modelId: model.imageModelSelectionId, modelFamily: null,
      metadata: {}, layers: [preset.presetId], checksum: "a".repeat(64),
    };
    await act(async () => finishResolve(resolved));
    await waitFor(() => expect(saveDraft).toBeEnabled());
    fireEvent.click(saveDraft);
    await waitFor(() => expect(save).toHaveBeenCalledWith(artifact.id, expect.objectContaining({
      prompt: "Draft positive", negative: "Preset negative",
      settings: expect.objectContaining({ preset_ids: [preset.presetId], seed: 83, image_model_selection_id: model.imageModelSelectionId }),
    })));
    view.unmount();
    vi.mocked(presetApiClient.resolve).mockResolvedValue({
      ...resolved, prompt: { positive: "Preset positive", negative: "Updated preset default" },
      generationSettings: { seed: 12 }, modelId: catalog.selections[0].imageModelSelectionId,
    });
    render(<App {...props} assistantEditingApiClient={undefined} />);
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("Draft positive"));
    expect(document.getElementById("image-negative-prompt")).toHaveValue("Preset negative");
    expect(screen.getByRole("spinbutton", { name: "Seed" })).toHaveValue(83);
    expect(screen.getByRole("combobox", { name: /^(画像モデル|Image Model)$/ })).toHaveTextContent(model.label);
  }, 30000);

  it("restores the selected creation from the URL on refresh", async () => {
    const previous = `${window.location.pathname}${window.location.search}`;
    const backing = createFakeAssistantEditingApiClient();
    const artifactA = await backing.getArtifact("pdr_refresh_creation_a");
    const artifactB0 = await backing.getArtifact("pdr_refresh_creation_b");
    const artifactB = await backing.startOver(artifactB0.artifactId, { canonicalPrompt: { ...artifactB0.currentRevision.canonicalPrompt, media: "image", positive: "Restored B", negative: "" }, expectedRevisionId: artifactB0.currentRevisionId, expectedRevisionChecksum: artifactB0.currentRevisionChecksum });
    const toCreation = (artifact: AssistantArtifact, label: string): CreationArtifact => ({ id: artifact.artifactId, media: "image", label, status: "edited", revisionId: artifact.currentRevisionId, revisionChecksum: artifact.currentRevisionChecksum, revision: artifact.currentRevision.revision, references: [], settings: {}, outputIds: [], outputCount: 0, createdAt: artifact.createdAt, updatedAt: artifact.currentRevision.createdAt });
    const creationClient: CreationArtifactsApiClient = { list: vi.fn(async () => [toCreation(artifactA, "Newest A"), toCreation(artifactB, "Restored B")]), create: vi.fn(), rename: vi.fn(), save: vi.fn() } as unknown as CreationArtifactsApiClient;
    window.history.replaceState({}, "", `/?studio=create&surface=image-generate&artifact=${artifactB.artifactId}`);
    render(<App {...createSimulationAppProps()} creationArtifactsApiClient={creationClient} assistantEditingApiClient={backing} persistNavigation />);
    await openCreationDocumentTools();
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("Restored B"));
    expect(within(screen.getByRole("region", { name: "Current Creation" })).getByRole("heading", { level: 2 })).toHaveTextContent("Restored B");
    window.history.replaceState({}, "", previous || "/");
  });

  it("projects an unavailable production Video capability without H3 taxonomy", () => {
    render(<LLMWorkspaceForTest />);
    expect(screen.getByRole("region", { name: "Current Creation" })).toBeInTheDocument();
    expect(screen.getByRole("region", { name: "Video controls" })).toBeInTheDocument();
    expect(screen.queryByText(/Base assistant|Reference assistant|Quick|Directed|MiniMax H3|General Video|Manual Video/)).not.toBeInTheDocument();
  });

  it.each([
    { action: "Use as reference", media: "image", role: "reference" },
    { action: "Create video", media: "video", role: "first_frame" },
  ])("binds $action to canonical output lineage without upload", async ({ action, media, role }) => {
    const user = userEvent.setup();
    const artifact: CreationArtifact = {
      id: "pdr_project_image_output",
      media: "image",
      label: "Source image",
      status: "succeeded",
      revisionId: "prv_project_image_output",
      revisionChecksum: "a".repeat(64),
      revision: 1,
      references: [],
      settings: {},
      outputIds: ["outv_project_image_output"],
      outputCount: 1,
      latestOutput: { runId: "run_project_image_output", outputVersionId: "outv_project_image_output", assetId: "ast_project_image_output", media: "image", status: "succeeded", createdAt: "2026-01-01T00:00:00Z", updatedAt: "2026-01-01T00:00:01Z", assetRoute: "/api/v1/assets/ast_project_image_output/content", checksum: "b".repeat(64) },
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:01Z",
    };
    const asset: LibraryAsset = { assetId: artifact.latestOutput!.assetId!, label: "Source still", checksum: artifact.latestOutput!.checksum!, mediaType: "picture", mimeType: "image/png", state: "ready", contentUrl: artifact.latestOutput!.assetRoute! };
    const core = createFakeCoreApiClient();
    core.listAssetsPage = vi.fn(async () => ({ items: [asset], hasMore: false }));
    const created = vi.fn(async (input: Parameters<CreationArtifactsApiClient["create"]>[0]) => ({ ...artifact, id: "pdr_derived_output", media: input.media, label: "Derived draft", prompt: input.prompt, references: input.references ?? [], outputIds: [], outputCount: 0, latestOutput: undefined, revisionId: "prv_derived_output", revisionChecksum: "c".repeat(64) }));
    const api: CreationArtifactsApiClient = { list: vi.fn(async () => [artifact]), create: created, rename: vi.fn(async (id, label) => ({ ...artifact, id, label })), save: vi.fn(async () => artifact) };
    render(<App {...createSimulationAppProps({ coreApiClient: core })} creationArtifactsApiClient={api} />);
    const toolbar = await screen.findByRole("navigation", { name: "Stage actions" });
    const button = within(toolbar).getByRole("button", { name: new RegExp(`^${action}$`, "i") });
    await waitFor(() => expect(button).toBeEnabled());
    await user.click(button);
    await waitFor(() => expect(created).toHaveBeenCalledTimes(1));
    expect(created.mock.calls[0]?.[0]).toMatchObject({ media, references: [
      { reference_id: "outv_project_image_output", source_type: "output_version", checksum: "b".repeat(64), role: "source" },
      { reference_id: "ast_project_image_output", source_type: "asset", checksum: "b".repeat(64), role },
    ] });
    if (media === "image") expect(await screen.findByRole("button", { name: "Clear selected reference Source still" })).toBeInTheDocument();
  });
});

function LLMWorkspaceForTest() {
  return <LLMWorkspaceShim />;
}

function LLMWorkspaceShim() {
  // Keep this direct production projection test independent from App's large
  // client graph while exercising the same consolidated props.
  return <LLMWorkspace apiClient={createFakeLLMApiClient()} h3ApiClient={createFakeH3ApiClient()} creationArtifactsApiClient={createFakeCreationArtifactsApiClient()} creationArtifacts={[{ id: "pdr_server_00000001", media: "video", label: "Video draft", status: "edited", revisionId: "prv_server_00000001", revisionChecksum: "a".repeat(64), revision: 1, references: [], settings: {}, outputIds: [], outputCount: 0, createdAt: "2026-01-01T00:00:00Z", updatedAt: "2026-01-01T00:00:00Z" }]} activeCreationArtifact={{ id: "pdr_server_00000001", media: "video", label: "Video draft", status: "edited", revisionId: "prv_server_00000001", revisionChecksum: "a".repeat(64), revision: 1, references: [], settings: {}, outputIds: [], outputCount: 0, createdAt: "2026-01-01T00:00:00Z", updatedAt: "2026-01-01T00:00:00Z" }} subtab="video" createSurface="video-generate" prompt="A considered moving scene" setPrompt={() => undefined} onManualGenerate={async () => undefined} onOpenLibrary={() => undefined} onOpenGallery={() => undefined} patterns={defaultPatterns()} renderProfiles={[]} allowSimulation={false} />;
}
