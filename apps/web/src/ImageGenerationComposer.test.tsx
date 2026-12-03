import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { appendReferenceCaptionToPrompt, ImageGenerationComposer, isServerAuthoritativeReadyImageOutput } from "./ImageGenerationComposer";
import "./MediaCreateWorkspace.css";
import type { ImageCurrentCreationState, ImagePromptAssistant, SaveAsPresetPayload } from "./ImageGenerationComposer";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import type { LibraryAsset } from "./api/coreTypes";
import type { ImageGenerationCatalog } from "./api/imageGenerationTypes";
import { createFakeVariationProgramApiClient } from "./api/variationProgramClient";
import type { PresetApiClient, PresetRevision } from "./api/presetTypes";
import { createFakeAssistantEditingApiClient } from "./api/assistantEditingClient";
import { StudioApiError } from "./api/client";
import type { CreationArtifact } from "./api/creationArtifactsClient";
import type { MediaFirstInpaintBridge } from "./MediaCreateWorkspace";
import type { ImageToolsApiClient } from "./api/imageToolsClient";
import type { MossCaptionApiClient, MossCaptionJob } from "./api/mossCaptionTypes";
import type { CanvasImageContextRequest, CanvasImageContextResult } from "./api/canvasTypes";

const assets: LibraryAsset[] = [1, 2, 3, 4].map((index) => ({ assetId: `ast_image_${index}`, label: `Reference ${index}`, mediaType: "picture", mimeType: "image/png", state: "ready", checksum: `${index}`.repeat(64), contentUrl: `/api/v1/assets/ast_image_${index}/content`, thumbnailUrl: `/api/v1/assets/ast_image_${index}/thumbnail` }));
const preset: PresetRevision = { presetId: "pst_editorial", revisionId: "psr_editorial", revision: 2, workspaceId: "wsp_hidden", projectId: "prj_hidden", ownerPrincipalId: "prn_hidden", name: "Editorial light", description: "Soft setup", prompt: { positive: "editorial portrait", negative: "blurry" }, imageSettings: { size_preset_id: "normal_portrait" }, generationSettings: { seed: 17 }, attachments: [], modelId: null, modelFamily: null, metadata: {}, checksum: "c".repeat(64), createdAt: "2026-01-01T00:00:00Z" };
async function chooseStudioMenuOption(user: ReturnType<typeof userEvent.setup>, name: string | RegExp, optionName: string) {
  const trigger = await screen.findByRole("combobox", { name });
  await user.click(trigger);
  await user.click(await screen.findByRole("option", { name: optionName }));
}

// 投入画像は即アップロードされず用途選択モーダルを経由する。既定の用途（画像から画像）で確定する。
async function confirmDefaultInputPurpose(user: ReturnType<typeof userEvent.setup>) {
  await user.click(await screen.findByRole("button", { name: "この用途で使用する" }));
}

const serverOutputNegativeCases: Array<[string, Partial<NonNullable<CreationArtifact["latestOutput"]>>]> = [
  ["validated status", { status: "validated" }],
  ["applied status", { status: "applied" }],
  ["edited status", { status: "edited" }],
  ["running stale status", { status: "running" }],
  ["missing dimensions", { width: undefined, height: undefined }],
  ["fractional width", { width: 1024.5 }],
  ["missing run ID", { runId: undefined }],
  ["missing output version ID", { outputVersionId: undefined }],
  ["missing asset ID", { assetId: undefined }],
  ["invalid checksum", { checksum: "not-a-sha256" }],
  ["non-canonical route", { assetRoute: "/api/v1/assets/ast_inpaint_source_1/thumbnail" }],
  ["video media", { media: "video" }],
];

describe("Tagger model and Asset tags", () => {
  it("selects WD and saves selected tags", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    vi.spyOn(imageClient, "uploadAssetWithMetadata").mockResolvedValue({ assetId: "ast_context_upload_1", checksum: "d".repeat(64), label: "context.png" });
    const requestImageContext = vi.fn(async () => ({ requestedFamilies: ["character"], vision: { status: "not_requested" as const }, tagger: { status: "ok" as const, model: { tagger_id: "wd-eva02-tagger-2026-canary" }, tags: [{ tag: "synthetic_tag", confidence: 0.9, group: "general" }] } }));
    const saveAssetTags = vi.fn(async () => ({ revision: "b".repeat(64) }));
    const getAssetTags = vi.fn(async () => ({ checksum: "d".repeat(64), tags: ["synthetic_tag"], revision: "a".repeat(64) }));
    const view = render(<ImageGenerationComposer apiClient={imageClient} assets={[]} prompt="" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} canvasApiClient={{ requestImageContext, saveAssetTags, getAssetTags }} />);
    await user.selectOptions(await screen.findByRole("combobox", { name: /画像モデル|Image Model/ }), "ims_fake_novelai_v45_full");
    const upload = view.container.querySelector(".inline-attachment-dropzone input[type='file']")!;
    fireEvent.change(upload, { target: { files: [new File(["synthetic"], "context.png", { type: "image/png" })] } });
    await user.click(await screen.findByRole("button", { name: "この用途で使用する" }));
    await user.click(screen.getByRole("button", { name: "タグ・キャプション抽出" }));
    await user.click(await screen.findByText(/Tagger候補をfamily別に選択/));
    await user.click(screen.getByRole("checkbox", { name: /synthetic_tag/ }));
    await user.type(screen.getByRole("textbox", { name: /tag候補を微調整/ }), ", old_draft");
    await user.selectOptions(await screen.findByRole("combobox", { name: "Taggerモデル" }), "wd-eva02-tagger-2026-canary");
    await user.click(screen.getByRole("button", { name: "タグ・キャプション抽出" }));
    await waitFor(() => expect(requestImageContext).toHaveBeenCalledWith(expect.objectContaining({ taggerModelId: "wd-eva02-tagger-2026-canary", taggerLicenseAcknowledged: false })));
    await user.click(await screen.findByText(/Tagger候補をfamily別に選択/));
    expect(screen.getByRole("checkbox", { name: /synthetic_tag/ })).not.toBeChecked();
    expect(screen.getByRole("textbox", { name: /tag候補を微調整/ })).toHaveValue("");
    await user.click(screen.getByRole("checkbox", { name: /synthetic_tag/ }));
    await user.click(screen.getByRole("button", { name: "保存タグを表示" }));
    await waitFor(() => expect(getAssetTags).toHaveBeenCalledWith("ast_context_upload_1"));
    await user.click(screen.getByRole("button", { name: "選択タグをAssetに保存" }));
    await waitFor(() => expect(saveAssetTags).toHaveBeenCalledWith("ast_context_upload_1", "d".repeat(64), ["synthetic_tag"], "a".repeat(64)));
    await user.click(screen.getByRole("button", { name: "保存タグを表示" }));
    await waitFor(() => expect(getAssetTags).toHaveBeenCalledWith("ast_context_upload_1"));
    expect(await screen.findByText(/保存タグ: synthetic_tag/)).toBeInTheDocument();
    await user.selectOptions(screen.getByRole("combobox", { name: "Taggerモデル" }), "cl-tagger-v2-v2_01a");
    expect(screen.getByText(/保存タグ: synthetic_tag/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "タグ・キャプション抽出" }));
    await user.click(await screen.findByText(/Tagger候補をfamily別に選択/));
    expect(screen.getByRole("checkbox", { name: /synthetic_tag/ })).not.toBeChecked();
    expect(screen.getByRole("textbox", { name: /tag候補を微調整/ })).toHaveValue("");
  });
});

describe("ImageGenerationComposer", () => {
  const projectImageArtifact: CreationArtifact = {
    id: "pdr_project_image_1",
    media: "image",
    label: "Project image",
    status: "edited",
    revisionId: "prv_project_image_1",
    revisionChecksum: "a".repeat(64),
    revision: 1,
    references: [],
    settings: {},
    outputIds: [],
    outputCount: 0,
    createdAt: "2026-01-01T00:00:00Z",
    updatedAt: "2026-01-01T00:00:00Z",
  };

  it("keeps inline img2img as the default and only requests pinned context after explicit opt-in", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const uploadAsset = vi.spyOn(imageClient, "uploadAssetWithMetadata").mockResolvedValue({ assetId: "ast_context_upload_1", checksum: "d".repeat(64), label: "context.png" });
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const contextResponse = {
      requestedFamilies: ["character"],
      vision: { status: "queued", jobId: "moss_context_job_1" },
      tagger: { status: "ok", threshold: 0.55, tags: [{ tag: "long_hair", confidence: 0.91, group: "general" }] },
    } as const satisfies CanvasImageContextResult;
    const requestImageContext = vi.fn(async (_input: CanvasImageContextRequest) => contextResponse);
    const checksum = "d".repeat(64);
    const visionJob: MossCaptionJob = {
      jobId: "moss_context_job_1",
      status: "succeeded",
      profileId: "moss-caption-vision",
      promptRevision: "prompt-rev-1",
      modelRevision: "dark-scarlett-27b-v2",
      createdAt: "2026-10-25T00:00:00Z",
      updatedAt: "2026-10-25T00:00:01Z",
      counts: { total: 1, queued: 0, running: 0, succeeded: 1, failed: 0, cancelled: 0 },
      items: [{ itemId: "moss_item_context_1", sourceType: "asset", sourceId: "ast_context_upload_1", assetId: "ast_context_upload_1", outputVersionId: null, checksum, status: "succeeded", result: { long: "A careful portrait of a young woman with red hair, in soft studio light.", medium: "Portrait of a young woman with red hair, soft light.", short: "young woman with red hair" }, errorCode: null, createdAt: "2026-10-25T00:00:00Z", updatedAt: "2026-10-25T00:00:01Z" }],
    };
    const mossCaptionApiClient = { getJob: vi.fn(async () => visionJob) } as unknown as MossCaptionApiClient;
    const setPrompt = vi.fn();
    const props = {
      apiClient: imageClient,
      assets: [],
      prompt: "このキャラを再現",
      setPrompt,
      onJobCreated: vi.fn(),
      onOpenLibrary: vi.fn(),
      canvasApiClient: { requestImageContext },
      mossCaptionApiClient,
    };
    const view = render(<ImageGenerationComposer {...props} />);
    await user.selectOptions(await screen.findByRole("combobox", { name: /画像モデル|Image Model/ }), "ims_fake_novelai_v45_full");
    expect(screen.queryByRole("button", { name: "タグ・キャプション抽出" })).not.toBeInTheDocument();
    const uploadInput = view.container.querySelector(".inline-attachment-dropzone input[type='file']");
    expect(uploadInput).not.toBeNull();
    fireEvent.change(uploadInput!, { target: { files: [new File(["mock image bytes"], "context.png", { type: "image/png" })] } });
    await confirmDefaultInputPurpose(user);
    const extract = await screen.findByRole("button", { name: "タグ・キャプション抽出" });
    await waitFor(() => expect(uploadAsset).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("combobox", { name: "Image role for context.png" })).toHaveTextContent("Base / img2img");
    expect(requestImageContext).not.toHaveBeenCalled();
    expect(createGeneration).not.toHaveBeenCalled();

    await user.click(screen.getByText("CL Tagger v2のlicenseを確認して、この依頼で同意"));
    await user.click(screen.getByRole("checkbox", { name: "CL Tagger v2 licenseへの同意" }));
    await user.click(extract);
    await waitFor(() => expect(requestImageContext).toHaveBeenCalledTimes(1));
    expect(requestImageContext).toHaveBeenCalledWith(expect.objectContaining({
      sourceType: "asset",
      sourceId: "ast_context_upload_1",
      checksum,
      userInstruction: "この画像のタグとキャプションを抽出してください。",
      userOptIn: true,
      taggerLicenseAcknowledged: true,
      idempotencyKey: expect.stringMatching(/^canvas-image-context-/),
    }));
    expect(requestImageContext.mock.calls[0][0]).not.toHaveProperty("file");
    expect(requestImageContext.mock.calls[0][0]).not.toHaveProperty("path");
    expect(screen.getByRole("combobox", { name: "Image role for context.png" })).toHaveTextContent("Base / img2img");
    expect(await screen.findByText(/CL Tagger v2がconfidence付き候補1件/)).toBeInTheDocument();
    expect(await screen.findByRole("note")).toHaveTextContent("young woman with red hair");
    const applyCaption = screen.getByRole("button", { name: "全体captionをプロンプトに反映" });
    expect(applyCaption).toBeInTheDocument();
    expect(extract).toBeDisabled();
    expect(createGeneration).not.toHaveBeenCalled();

    setPrompt.mockClear();
    await user.click(applyCaption);
    await waitFor(() => expect(setPrompt).toHaveBeenCalledWith("このキャラを再現, young woman with red hair"));
    expect(createGeneration).not.toHaveBeenCalled();
    await user.click(applyCaption);
    expect(setPrompt).toHaveBeenCalledTimes(1);
    expect(requestImageContext).toHaveBeenCalledTimes(1);
  });

  it("sends an explicit image-analysis instruction and exposes a backend no-op as retryable failure", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const uploadAsset = vi.spyOn(imageClient, "uploadAssetWithMetadata").mockResolvedValue({ assetId: "ast_context_noop_1", checksum: "b".repeat(64), label: "noop.png" });
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const requestImageContext = vi.fn(async (_input: CanvasImageContextRequest): Promise<CanvasImageContextResult> => ({
      requestedFamilies: [],
      vision: { status: "not_requested" },
      tagger: { status: "not_requested" },
    }));
    const view = render(<ImageGenerationComposer
      apiClient={imageClient}
      assets={[]}
      prompt="draft-only text without an image-analysis request"
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      canvasApiClient={{ requestImageContext }}
    />);

    await user.selectOptions(await screen.findByRole("combobox", { name: /画像モデル|Image Model/ }), "ims_fake_novelai_v45_full");
    const uploadInput = view.container.querySelector(".inline-attachment-dropzone input[type='file']");
    expect(uploadInput).not.toBeNull();
    fireEvent.change(uploadInput!, { target: { files: [new File(["synthetic bytes"], "noop.png", { type: "image/png" })] } });
    await confirmDefaultInputPurpose(user);
    await screen.findByRole("button", { name: "タグ・キャプション抽出" });
    await waitFor(() => expect(uploadAsset).toHaveBeenCalledTimes(1));

    await user.click(screen.getByText("CL Tagger v2のlicenseを確認して、この依頼で同意"));
    await user.click(screen.getByRole("checkbox", { name: "CL Tagger v2 licenseへの同意" }));
    await user.click(screen.getByRole("button", { name: "タグ・キャプション抽出" }));

    await waitFor(() => expect(requestImageContext).toHaveBeenCalledTimes(1));
    expect(requestImageContext.mock.calls[0][0]).toMatchObject({
      sourceType: "asset",
      sourceId: "ast_context_noop_1",
      checksum: "b".repeat(64),
      userInstruction: "この画像のタグとキャプションを抽出してください。",
      userOptIn: true,
      taggerLicenseAcknowledged: true,
    });
    expect(requestImageContext.mock.calls[0][0].idempotencyKey).toMatch(/^canvas-image-context-/);
    await waitFor(() => expect(view.container.querySelector("#image-context-status-ast_context_noop_1")?.textContent)
      .toBe("Tagger と Vision は依頼されませんでした。画像解析は開始されていません。再試行してください。"));
    expect(screen.getByRole("button", { name: "再試行" })).toBeEnabled();
    expect(requestImageContext).toHaveBeenCalledTimes(1);
    expect(createGeneration).not.toHaveBeenCalled();
  });

  it("adds a caption to a prompt deterministically without repeating it", () => {
    expect(appendReferenceCaptionToPrompt("  anime portrait  ", "young woman with red hair")).toBe("anime portrait, young woman with red hair");
    expect(appendReferenceCaptionToPrompt("anime portrait, young woman with red hair", "young woman with red hair")).toBe("anime portrait, young woman with red hair");
    expect(appendReferenceCaptionToPrompt("anime portrait", "  ")).toBe("anime portrait");
  });

  it("refreshes the same caption job after transient status failures and resumes polling without another caption request", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    vi.spyOn(imageClient, "uploadAssetWithMetadata").mockResolvedValue({ assetId: "ast_context_poll_retry", checksum: "f".repeat(64), label: "retry.png" });
    const requestImageContext = vi.fn(async () => ({
      requestedFamilies: ["hair"],
      vision: { status: "queued", jobId: "moss_context_retry_job" },
      tagger: { status: "ok", threshold: 0.55, tags: [] },
    } satisfies CanvasImageContextResult));
    const runningJob: MossCaptionJob = {
      jobId: "moss_context_retry_job",
      status: "running",
      profileId: "moss-caption-vision",
      promptRevision: "prompt-rev-1",
      modelRevision: "dark-scarlett-27b-v2",
      createdAt: "2026-10-25T00:00:00Z",
      updatedAt: "2026-10-25T00:00:01Z",
      counts: { total: 1, queued: 0, running: 1, succeeded: 0, failed: 0, cancelled: 0 },
      items: [{ itemId: "moss_item_retry", sourceType: "asset", sourceId: "ast_context_poll_retry", assetId: "ast_context_poll_retry", outputVersionId: null, checksum: "f".repeat(64), status: "running", result: null, errorCode: null, createdAt: "2026-10-25T00:00:00Z", updatedAt: "2026-10-25T00:00:01Z" }],
    };
    const getJob = vi.fn()
      .mockRejectedValueOnce(new Error("temporary status outage"))
      .mockRejectedValueOnce(new Error("status still unavailable"))
      .mockResolvedValue(runningJob);
    const mossCaptionApiClient = { getJob } as unknown as MossCaptionApiClient;
    const view = render(<ImageGenerationComposer
      apiClient={imageClient}
      assets={[]}
      prompt="この画像の髪型を分析"
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      canvasApiClient={{ requestImageContext }}
      mossCaptionApiClient={mossCaptionApiClient}
    />);
    await user.selectOptions(await screen.findByRole("combobox", { name: /画像モデル|Image Model/ }), "ims_fake_novelai_v45_full");
    const uploadInput = view.container.querySelector(".inline-attachment-dropzone input[type='file']");
    expect(uploadInput).not.toBeNull();
    fireEvent.change(uploadInput!, { target: { files: [new File(["mock image bytes"], "retry.png", { type: "image/png" })] } });
    await confirmDefaultInputPurpose(user);
    await user.click(await screen.findByRole("button", { name: "タグ・キャプション抽出" }));
    await screen.findByText(/Vision jobの状態を確認できませんでした/);
    expect(screen.getByRole("button", { name: "タグ・キャプション抽出" })).toBeDisabled();

    const refresh = screen.getByRole("button", { name: "Vision状態を再確認" });
    await user.click(refresh);
    await waitFor(() => expect(screen.getByRole("button", { name: "Vision状態を再確認" })).toBeEnabled());
    expect(screen.getByText(/Vision jobの状態を確認できませんでした/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Vision状態を再確認" }));
    await waitFor(() => expect(getJob).toHaveBeenCalledTimes(4));
    await waitFor(() => expect(screen.queryByRole("button", { name: "Vision状態を再確認" })).not.toBeInTheDocument());

    expect(getJob.mock.calls.map(([jobId]) => jobId)).toEqual([
      "moss_context_retry_job",
      "moss_context_retry_job",
      "moss_context_retry_job",
      "moss_context_retry_job",
    ]);
    expect(requestImageContext).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("button", { name: "タグ・キャプション抽出" })).toBeDisabled();
    view.unmount();
  });

  it.each(["failed", "cancelled"] as const)("stops status refresh after a recovered %s job", async (status) => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    vi.spyOn(imageClient, "uploadAssetWithMetadata").mockResolvedValue({ assetId: `ast_context_${status}`, checksum: "a".repeat(64), label: "terminal.png" });
    const requestImageContext = vi.fn(async () => ({
      requestedFamilies: [],
      vision: { status: "queued", jobId: `moss_context_${status}_job` },
      tagger: { status: "ok", threshold: 0.55, tags: [] },
    } satisfies CanvasImageContextResult));
    const terminalJob: MossCaptionJob = {
      jobId: `moss_context_${status}_job`,
      status,
      profileId: "moss-caption-vision",
      promptRevision: "prompt-rev-1",
      modelRevision: "dark-scarlett-27b-v2",
      createdAt: "2026-10-25T00:00:00Z",
      updatedAt: "2026-10-25T00:00:01Z",
      counts: { total: 1, queued: 0, running: 0, succeeded: 0, failed: status === "failed" ? 1 : 0, cancelled: status === "cancelled" ? 1 : 0 },
      items: [{ itemId: `moss_item_${status}`, sourceType: "asset", sourceId: `ast_context_${status}`, assetId: `ast_context_${status}`, outputVersionId: null, checksum: "a".repeat(64), status, result: null, errorCode: status, createdAt: "2026-10-25T00:00:00Z", updatedAt: "2026-10-25T00:00:01Z" }],
    };
    const getJob = vi.fn().mockRejectedValueOnce(new Error("temporary status outage")).mockResolvedValue(terminalJob);
    const view = render(<ImageGenerationComposer
      apiClient={imageClient}
      assets={[]}
      prompt="この画像の髪型を分析"
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      canvasApiClient={{ requestImageContext }}
      mossCaptionApiClient={{ getJob } as unknown as MossCaptionApiClient}
    />);
    await user.selectOptions(await screen.findByRole("combobox", { name: /画像モデル|Image Model/ }), "ims_fake_novelai_v45_full");
    const uploadInput = view.container.querySelector(".inline-attachment-dropzone input[type='file']");
    expect(uploadInput).not.toBeNull();
    fireEvent.change(uploadInput!, { target: { files: [new File(["mock image bytes"], "terminal.png", { type: "image/png" })] } });
    await confirmDefaultInputPurpose(user);
    await user.click(await screen.findByRole("button", { name: "タグ・キャプション抽出" }));
    await screen.findByText(/Vision jobの状態を確認できませんでした/);
    await user.click(screen.getByRole("button", { name: "Vision状態を再確認" }));

    await screen.findByText(/MOSS Captionは完了しませんでした/);
    expect(screen.queryByRole("button", { name: "Vision状態を再確認" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "再試行" })).toBeEnabled();
    expect(requestImageContext).toHaveBeenCalledTimes(1);
    expect(getJob).toHaveBeenCalledTimes(2);
  });

  it("ignores a pending caption status refresh after unmount", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    vi.spyOn(imageClient, "uploadAssetWithMetadata").mockResolvedValue({ assetId: "ast_context_unmount", checksum: "b".repeat(64), label: "unmount.png" });
    const requestImageContext = vi.fn(async () => ({
      requestedFamilies: [],
      vision: { status: "queued", jobId: "moss_context_unmount_job" },
      tagger: { status: "ok", threshold: 0.55, tags: [] },
    } satisfies CanvasImageContextResult));
    const runningJob = {
      jobId: "moss_context_unmount_job",
      status: "running",
      profileId: "moss-caption-vision",
      promptRevision: "prompt-rev-1",
      modelRevision: "dark-scarlett-27b-v2",
      createdAt: "2026-10-25T00:00:00Z",
      updatedAt: "2026-10-25T00:00:01Z",
      counts: { total: 1, queued: 0, running: 1, succeeded: 0, failed: 0, cancelled: 0 },
      items: [],
    } satisfies MossCaptionJob;
    let finishRefresh!: (job: MossCaptionJob) => void;
    const pendingRefresh = new Promise<MossCaptionJob>((resolve) => { finishRefresh = resolve; });
    const getJob = vi.fn().mockRejectedValueOnce(new Error("temporary status outage")).mockReturnValueOnce(pendingRefresh);
    const view = render(<ImageGenerationComposer
      apiClient={imageClient}
      assets={[]}
      prompt="unmount check"
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      canvasApiClient={{ requestImageContext }}
      mossCaptionApiClient={{ getJob } as unknown as MossCaptionApiClient}
    />);
    await user.selectOptions(await screen.findByRole("combobox", { name: /画像モデル|Image Model/ }), "ims_fake_novelai_v45_full");
    const uploadInput = view.container.querySelector(".inline-attachment-dropzone input[type='file']");
    expect(uploadInput).not.toBeNull();
    fireEvent.change(uploadInput!, { target: { files: [new File(["mock image bytes"], "unmount.png", { type: "image/png" })] } });
    await confirmDefaultInputPurpose(user);
    await user.click(await screen.findByRole("button", { name: "タグ・キャプション抽出" }));
    await screen.findByText(/Vision jobの状態を確認できませんでした/);
    await user.click(screen.getByRole("button", { name: "Vision状態を再確認" }));
    await screen.findByRole("button", { name: "再確認中…" });
    view.unmount();

    await act(async () => { finishRefresh(runningJob); });
    expect(getJob).toHaveBeenCalledTimes(2);
    expect(requestImageContext).toHaveBeenCalledTimes(1);
  });

  it.each([
    ["unauthorized", "failed"], ["unavailable", "failed"],
    ["unauthorized", "succeeded"], ["unavailable", "succeeded"],
  ] as const)("keeps the existing Vision job pinned while Tagger is %s, including status refresh and %s terminal", async (taggerStatus, terminalStatus) => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const requestImageContext = vi.fn(async () => ({
      requestedFamilies: ["hair"],
      vision: { status: "queued", jobId: "moss_tagger_not_ready" },
      tagger: { status: taggerStatus, reason: "synthetic_tagger_not_ready" },
    } satisfies CanvasImageContextResult));
    let finishRefresh!: (job: MossCaptionJob) => void;
    const pendingRefresh = new Promise<MossCaptionJob>((resolve) => { finishRefresh = resolve; });
    const getJob = vi.fn().mockRejectedValueOnce(new Error("temporary status outage")).mockReturnValueOnce(pendingRefresh);
    render(<ImageGenerationComposer apiClient={imageClient} assets={[assets[0]]} prompt="この画像の髪型を分析" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} canvasApiClient={{ requestImageContext }} mossCaptionApiClient={{ getJob } as unknown as MossCaptionApiClient} />);
    await user.selectOptions(await screen.findByRole("combobox", { name: /画像モデル|Image Model/ }), "ims_fake_novelai_v45_full");
    await user.click(screen.getByRole("button", { name: "Select reference Reference 1" }));
    await user.click(screen.getByRole("button", { name: "タグ・キャプション抽出" }));
    await screen.findByText(/Vision jobの状態を確認できませんでした/);
    const extract = screen.getByRole("button", { name: /^(タグ・キャプション抽出|再試行)$/ });
    expect(extract).toBeDisabled();
    await user.dblClick(extract);
    await user.click(screen.getByRole("button", { name: "Vision状態を再確認" }));
    expect(screen.getByRole("button", { name: "再確認中…" })).toBeDisabled();
    expect(extract).toBeDisabled();
    await user.dblClick(extract);
    expect(requestImageContext).toHaveBeenCalledTimes(1);

    await act(async () => finishRefresh({
      jobId: "moss_tagger_not_ready", status: terminalStatus, profileId: "synthetic", promptRevision: "fixture-1", modelRevision: "fixture-1", createdAt: "2026-10-26T00:00:00Z", updatedAt: "2026-10-26T00:00:01Z",
      counts: { total: 1, queued: 0, running: 0, succeeded: terminalStatus === "succeeded" ? 1 : 0, failed: terminalStatus === "failed" ? 1 : 0, cancelled: 0 },
      items: [{ itemId: "synthetic-item", sourceType: "asset", sourceId: assets[0].assetId, assetId: assets[0].assetId, outputVersionId: null, checksum: assets[0].checksum, status: terminalStatus, result: terminalStatus === "succeeded" ? { long: "synthetic caption", medium: "synthetic caption", short: "synthetic caption" } : null, errorCode: terminalStatus === "failed" ? "synthetic_failure" : null, createdAt: "2026-10-26T00:00:00Z", updatedAt: "2026-10-26T00:00:01Z" }],
    }));
    if (terminalStatus === "failed") {
      await screen.findByText(/MOSS Captionは完了しませんでした/);
      expect(screen.getByRole("button", { name: "再試行" })).toBeEnabled();
    } else {
      await screen.findByRole("button", { name: "全体captionをプロンプトに反映" });
      expect(screen.getByRole("button", { name: "タグ・キャプション抽出" })).toBeDisabled();
    }
    expect(getJob.mock.calls.map(([jobId]) => jobId)).toEqual(["moss_tagger_not_ready", "moss_tagger_not_ready"]);
    expect(requestImageContext).toHaveBeenCalledTimes(1);
  });

  it("lets the user select and refine confidence tags by image family before prompt use", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(client, "createGeneration");
    const setPrompt = vi.fn();
    const requestImageContext = vi.fn(async () => ({
      requestedFamilies: ["hair"],
      vision: { status: "unavailable", reason: "no_verified_image_caption_profile" },
      tagger: {
        status: "ok",
        threshold: 0.55,
        tags: [{ tag: "long_hair", confidence: 0.91, group: "general" }],
        model: { tagger_id: "cl-tagger-v2-v2_01a", variant: "v2_01a", provider: "cpu" },
      },
    } satisfies CanvasImageContextResult));
    render(<ImageGenerationComposer
      apiClient={client}
      assets={[assets[0]]}
      prompt="この画像の髪型を分析"
      setPrompt={setPrompt}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      canvasApiClient={{ requestImageContext }}
    />);
    await user.selectOptions(await screen.findByRole("combobox", { name: /画像モデル|Image Model/ }), "ims_fake_novelai_v45_full");
    await user.click(await screen.findByRole("button", { name: "Select reference Reference 1" }));
    await user.click(screen.getByText("CL Tagger v2のlicenseを確認して、この依頼で同意"));
    await user.click(screen.getByRole("checkbox", { name: "CL Tagger v2 licenseへの同意" }));
    await user.click(screen.getByRole("button", { name: "タグ・キャプション抽出" }));
    await screen.findByText(/confidence付き候補1件/);
    await user.click(screen.getByText(/CL Tagger候補をfamily別に選択・微調整/));
    const candidate = screen.getByLabelText(/long_hair \(0\.91\)/);
    await user.click(candidate);
    const hairDraft = screen.getByRole("textbox", { name: "髪 tag候補を微調整" });
    expect(hairDraft).toHaveValue("long_hair");
    await user.clear(hairDraft);
    await user.type(hairDraft, "long_hair, braided_hair");
    await user.click(screen.getByRole("button", { name: "選択したTagger候補をPositive Promptに反映" }));
    await waitFor(() => expect(setPrompt).toHaveBeenCalledWith("この画像の髪型を分析, long_hair, braided_hair"));
    expect(createGeneration).not.toHaveBeenCalled();
  });

  it("reuses the image-context idempotency key after an ambiguous request failure", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    vi.spyOn(imageClient, "uploadAssetWithMetadata").mockResolvedValue({ assetId: "ast_context_retry_1", checksum: "e".repeat(64), label: "retry.png" });
    let attempts = 0;
    const requestImageContext = vi.fn(async (_input: CanvasImageContextRequest): Promise<CanvasImageContextResult> => {
      attempts += 1;
      if (attempts === 1) throw new Error("ambiguous transport failure");
      return {
        requestedFamilies: ["hair"],
        vision: { status: "unavailable", reason: "no_verified_image_caption_profile" },
        tagger: { status: "unavailable", reason: "model_bundle_missing" },
      };
    });
    const view = render(<ImageGenerationComposer
      apiClient={imageClient}
      assets={[]}
      prompt="髪型だけ引き継いで"
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      canvasApiClient={{ requestImageContext }}
    />);
    await user.selectOptions(await screen.findByRole("combobox", { name: /画像モデル|Image Model/ }), "ims_fake_novelai_v45_full");
    const uploadInput = view.container.querySelector(".inline-attachment-dropzone input[type='file']");
    expect(uploadInput).not.toBeNull();
    fireEvent.change(uploadInput!, { target: { files: [new File(["mock image bytes"], "retry.png", { type: "image/png" })] } });
    await confirmDefaultInputPurpose(user);
    const extract = await screen.findByRole("button", { name: "タグ・キャプション抽出" });
    await user.click(extract);
    await screen.findByText(/抽出を依頼できませんでした/);
    const retry = screen.getByRole("button", { name: "再試行" });
    await user.click(retry);
    await screen.findByText(/Visionは利用できません/);
    expect(requestImageContext).toHaveBeenCalledTimes(2);
    expect(requestImageContext.mock.calls[1][0].idempotencyKey).toBe(requestImageContext.mock.calls[0][0].idempotencyKey);
  });

  it("pins a captured video frame and mask without fabricating a Run or OutputVersion", async () => {
    const user = userEvent.setup();
    const api = createFakeImageGenerationApiClient();
    const frame = { assetId: "ast_frame_local_123", checksum: "f".repeat(64), state: "ready", mediaType: "picture", mimeType: "image/png", width: 768, height: 768, contentUrl: "/api/v1/assets/ast_frame_local_123/content" } as LibraryAsset;
    const video = { assetId: "ast_video_local_123", checksum: "c".repeat(64), state: "ready", mediaType: "video" } as LibraryAsset;
    const artifact = { ...projectImageArtifact, references: [{ source_type: "asset" as const, reference_id: frame.assetId, checksum: frame.checksum, role: "reference" }, { source_type: "output_version" as const, reference_id: "outv_video_local_123", checksum: video.checksum, role: "source_asset" }], settings: { video_frame_context: { version: 1, capture_method: "browser_decoded_frame", edit_scope: "single_frame", source_asset_id: video.assetId, source_output_version_id: "outv_video_local_123", source_checksum: video.checksum, timestamp_ms: 500, frame_asset_id: frame.assetId, frame_checksum: frame.checksum, width: 768, height: 768 } } };
    let bridge: MediaFirstInpaintBridge | undefined;
    const assistantDraftRef: { current: (() => { prompt: string; state: ImageCurrentCreationState; roles: string[] }) | undefined } = { current: undefined };
    const props = { apiClient: api, assets: [frame, video], prompt: "Synthetic frame", setPrompt: vi.fn(), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), activeCreationArtifact: artifact, onInpaintBridgeChange: (value: MediaFirstInpaintBridge | undefined) => { bridge = value; }, assistantDraftRef, mediaFirst: true };
    const view = render(<ImageGenerationComposer {...props} />);
    await chooseStudioMenuOption(user, /画像モデル|Image Model/, "NovelAI V4.5 Full");
    await waitFor(() => expect(bridge?.supported).toBe(true));
    expect(bridge?.applyFocusMask).toBeUndefined();
    await act(async () => { await bridge!.applyMask(new File(["mask"], "mask.png", { type: "image/png" }), frame.assetId); });
    const state = assistantDraftRef.current!().state;
    expect(state.settings).toMatchObject({ width: 768, height: 768, preview_conversation_context: { edit_scope: "masked", target_reference: { reference_id: frame.assetId, checksum: frame.checksum } } });
    expect(state.references).toEqual(expect.arrayContaining([expect.objectContaining({ role: "mask", checksum: "a".repeat(64) })]));
    expect(artifact).not.toHaveProperty("latestOutput");
    let finishUpload!: (value: { assetId: string; checksum: string }) => void;
    vi.spyOn(api, "uploadAssetWithMetadata").mockImplementation(() => new Promise(resolve => { finishUpload = resolve; }));
    const applying = bridge!.applyMask(new File(["mask"], "late-mask.png", { type: "image/png" }), frame.assetId);
    const rejected = expect(applying).rejects.toThrow("マスク保存中");
    view.rerender(<ImageGenerationComposer {...props} activeCreationArtifact={{ ...artifact, id: "pdr_different_project_image", settings: {} }} />);
    finishUpload({ assetId: "ast_late_mask_123", checksum: "b".repeat(64) });
    await rejected;
  });

  it("resolves a natural target through a pinned shared Run and rejects a changed selection", async () => {
    const user = userEvent.setup();
    const api = createFakeImageGenerationApiClient();
    api.cancelGeneration = vi.fn(async () => { throw new Error("test cancellation receipt unavailable"); });
    const output = { media: "image" as const, status: "succeeded" as const, assetId: "ast_natural_source_123", runId: "run_natural_source_123", outputVersionId: "outv_natural_source_123", checksum: "a".repeat(64), width: 768, height: 768, assetRoute: "/api/v1/assets/ast_natural_source_123/content", createdAt: "2026-10-11T00:00:00Z", updatedAt: "2026-10-11T00:00:00Z" };
    const artifact = { ...projectImageArtifact, latestOutput: output };
    let bridge: MediaFirstInpaintBridge | undefined;
    const createRun = vi.fn(async () => ({ runId: "run_semantic_mask_123", status: "queued" }));
    const getRun = vi.fn(async () => ({ status: "succeeded", outputAssetIds: ["ast_detected_mask_123"] }));
    const inspect = vi.fn(async () => ({ assetId: "ast_detected_mask_123", checksum: "b".repeat(64), metadata: { width: 768, height: 768 } }));
    const tools = { createRun, getRun, inspect } as unknown as ImageToolsApiClient;
    const props = { apiClient: api, assets: [], prompt: "Synthetic", setPrompt: vi.fn(), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), activeCreationArtifact: artifact, imageToolsApiClient: tools, onInpaintBridgeChange: (value: MediaFirstInpaintBridge | undefined) => { bridge = value; }, mediaFirst: true };
    const view = render(<ImageGenerationComposer {...props} />);
    await chooseStudioMenuOption(user, /画像モデル|Image Model/, "NovelAI V4.5 Full");
    await waitFor(() => expect(bridge?.supported).toBe(true));
    let state!: import("./api/creationArtifactsClient").CreationArtifactDraftState;
    await act(async () => { state = await bridge!.detectMask!("目を開けて他を保持"); });
    expect(createRun).toHaveBeenCalledWith(expect.objectContaining({ operation: "semantic_mask", sourceId: output.assetId, sourceChecksum: output.checksum, parameters: { target: "eyes" } }));
    expect(state.settings).toMatchObject({ image_semantics: { inpaint: { assetId: output.assetId, maskAssetId: "ast_detected_mask_123", addOriginalImage: true } } });
    let complete!: (value: Awaited<ReturnType<typeof inspect>>) => void;
    inspect.mockImplementationOnce(() => new Promise(resolve => { complete = resolve; }));
    const pending = bridge!.detectMask!("口だけ変えて他を保持");
    const rejected = expect(pending).rejects.toThrow("変更");
    await waitFor(() => expect(inspect).toHaveBeenCalledTimes(2));
    view.rerender(<ImageGenerationComposer {...props} activeCreationArtifact={{ ...artifact, id: "pdr_changed_natural_123" }} />);
    complete({ assetId: "ast_detected_mask_123", checksum: "b".repeat(64), metadata: { width: 768, height: 768 } });
    await rejected;
    expect(api.cancelGeneration).toHaveBeenCalledWith("run_semantic_mask_123");
  });

  it("pins a History precise reference into the real image request and retains metered consent", async () => {
    const user = userEvent.setup(); const api = createFakeImageGenerationApiClient(); const create = vi.spyOn(api, "createGeneration");
    const referencePickerRef: { current?: (assetId?: string, role?: string) => void } = {};
    render(<ImageGenerationComposer apiClient={api} assets={assets} prompt="Precise reference test" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} referencePickerRef={referencePickerRef} mediaFirst />);
    await chooseStudioMenuOption(user, /画像モデル|Image Model/, "NovelAI V4.5 Full");
    act(() => referencePickerRef.current?.(assets[0].assetId, "reference"));
    const consent = await screen.findByRole("checkbox", { name: /consume Anlas/i });
    expect(consent).not.toBeChecked(); expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled();
    await user.click(consent); await user.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
    expect(create.mock.calls[0][0].inputAssetIds).toContain(assets[0].assetId);
    expect(create.mock.calls[0][0].generationSettings).toEqual(expect.objectContaining({ accept_metered_generation: true }));
  });

  it("owns imperative shell bridges through the lifecycle and clears only its handlers", async () => {
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const openVariationRef: { current?: () => void } = {};
    const view = render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} assets={[]} prompt="A prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} primaryGenerateRef={primaryGenerateRef} openVariationRef={openVariationRef} hidePrimaryGenerate />);
    await waitFor(() => {
      expect(primaryGenerateRef.current).toBeTypeOf("function");
      expect(openVariationRef.current).toBeTypeOf("function");
    });
    view.unmount();
    expect(primaryGenerateRef.current).toBeUndefined();
    expect(openVariationRef.current).toBeUndefined();
  });

  it("CAS-saves dirty Project fields before Generate and pins the returned revision", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    let view: ReturnType<typeof render> | undefined;
    const save = vi.fn(async (current: CreationArtifact, nextPrompt: string, state?: ImageCurrentCreationState) => {
      const updated = { ...current, prompt: nextPrompt, negative: state?.negative ?? current.negative, references: state?.references ?? current.references, settings: state?.settings ?? current.settings, revisionId: "prv_project_image_2", revisionChecksum: "b".repeat(64), revision: 2 };
      const receipt = { artifactId: updated.id, previousRevisionId: current.revisionId, previousRevisionChecksum: current.revisionChecksum, nextRevisionId: updated.revisionId, nextRevisionChecksum: updated.revisionChecksum, expectedRestoreEpoch: 2, expectedRestoreKey: `${updated.id}:${updated.revisionId}:${updated.revisionChecksum}:2` };
      window.setTimeout(() => view?.rerender(<ImageGenerationComposer apiClient={imageClient} assets={[]} prompt="Edited Project prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} activeCreationArtifact={updated} creationArtifactRestoreEpoch={2} creationArtifactSaveTransition={receipt} onCreationArtifactSave={save} primaryGenerateRef={primaryGenerateRef} hidePrimaryGenerate />), 0);
      return updated;
    });
    view = render(<ImageGenerationComposer apiClient={imageClient} assets={[]} prompt="Original prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} activeCreationArtifact={projectImageArtifact} creationArtifactRestoreEpoch={1} onCreationArtifactSave={save} primaryGenerateRef={primaryGenerateRef} hidePrimaryGenerate />);
    const positive = await screen.findByRole("textbox", { name: "Positive prompt" });
    await user.clear(positive);
    await user.type(positive, "Edited Project prompt");
    await waitFor(() => expect(primaryGenerateRef.current).toBeTypeOf("function"));
    await primaryGenerateRef.current?.();
    expect(save).toHaveBeenCalledTimes(1);
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(createGeneration.mock.calls[0]?.[0]).toMatchObject({
      prompt: "Edited Project prompt",
      creationArtifactPin: { artifactId: projectImageArtifact.id, revisionId: "prv_project_image_2", revisionChecksum: "b".repeat(64) },
    });
  });

  it("uses only the Project creation pin for a clean Project revision", async () => {
    const assistantClient = createFakeAssistantEditingApiClient();
    const initial = await assistantClient.getArtifact("pdr_clean_project_image");
    const assistantArtifact = await assistantClient.startOver(initial.artifactId, {
      canonicalPrompt: { ...(initial.currentRevision.canonicalPrompt as Record<string, unknown>), media: "image", positive: "Clean Project image", negative: "" },
      expectedRevisionId: initial.currentRevisionId,
      expectedRevisionChecksum: initial.currentRevisionChecksum,
    });
    const activeArtifact: CreationArtifact = {
      ...projectImageArtifact,
      id: assistantArtifact.artifactId,
      revisionId: assistantArtifact.currentRevisionId,
      revisionChecksum: assistantArtifact.currentRevisionChecksum,
      prompt: "Clean Project image",
      negative: "",
    };
    const imageClient = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    render(<ImageGenerationComposer apiClient={imageClient} assets={[]} prompt="Clean Project image" setPrompt={vi.fn()} assistantArtifact={assistantArtifact} assistantEditingEnabled activeCreationArtifact={activeArtifact} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} primaryGenerateRef={primaryGenerateRef} hidePrimaryGenerate />);
    await waitFor(() => expect(primaryGenerateRef.current).toBeTypeOf("function"));
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(createGeneration.mock.calls[0]?.[0]).toMatchObject({
      creationArtifactPin: {
        artifactId: activeArtifact.id,
        revisionId: activeArtifact.revisionId,
        revisionChecksum: activeArtifact.revisionChecksum,
      },
    });
    expect(createGeneration.mock.calls[0]?.[0]).not.toHaveProperty("assistantArtifactId");
  });

  it("drops persisted Assistant-only settings before submitting an image Run", async () => {
    const imageClient = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const activeArtifact: CreationArtifact = {
      ...projectImageArtifact,
      prompt: "Project image prompt",
      settings: { external_egress_approved: false, seed: 17 },
    };
    render(<ImageGenerationComposer apiClient={imageClient} assets={[]} prompt="Project image prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} activeCreationArtifact={activeArtifact} primaryGenerateRef={primaryGenerateRef} hidePrimaryGenerate />);
    await waitFor(() => expect(primaryGenerateRef.current).toBeTypeOf("function"));
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(createGeneration.mock.calls[0]?.[0].generationSettings).not.toHaveProperty("external_egress_approved");
  });

  it("uses the exact current successful output as the Inpaint source, then CAS-saves and pins the returned revision", async () => {
    const user = userEvent.setup();
    const sourceOutput = {
      runId: "run_inpaint_source_1",
      outputVersionId: "outv_inpaint_source_1",
      assetId: "ast_inpaint_source_1",
      media: "image" as const,
      status: "succeeded",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
      assetRoute: "/api/v1/assets/ast_inpaint_source_1/content",
      checksum: "b".repeat(64),
      mimeType: "image/png",
      width: 1024,
      height: 1024,
    };
    const sourceReferences: CreationArtifact["references"] = [
      { reference_id: sourceOutput.outputVersionId, checksum: sourceOutput.checksum, role: "source", source_type: "output_version" },
      { reference_id: sourceOutput.assetId, checksum: sourceOutput.checksum, role: "source_asset", source_type: "asset" },
    ];
    const activeArtifact: CreationArtifact = {
      ...projectImageArtifact,
      references: sourceReferences,
      latestOutput: sourceOutput,
      outputIds: [sourceOutput.outputVersionId, sourceOutput.assetId],
      outputCount: 1,
    };
    const savedArtifact: CreationArtifact = { ...activeArtifact, revisionId: "prv_project_image_inpaint_2", revisionChecksum: "c".repeat(64), revision: 2 };
    const imageClient = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const states: Array<{ ready: boolean; artifactId?: string; revisionId?: string }> = [];
    let inpaintBridge: MediaFirstInpaintBridge | undefined;
    let maskAsset: LibraryAsset | undefined;
    let view: ReturnType<typeof render> | undefined;
    const save = vi.fn(async (current: CreationArtifact, nextPrompt: string, state?: ImageCurrentCreationState) => {
      const updated = { ...savedArtifact, id: current.id, prompt: nextPrompt, negative: state?.negative ?? savedArtifact.negative, references: state?.references ?? [], settings: state?.settings ?? savedArtifact.settings };
      const receipt = { artifactId: updated.id, previousRevisionId: current.revisionId, previousRevisionChecksum: current.revisionChecksum, nextRevisionId: updated.revisionId, nextRevisionChecksum: updated.revisionChecksum, expectedRestoreEpoch: 2, expectedRestoreKey: `${updated.id}:${updated.revisionId}:${updated.revisionChecksum}:2` };
      window.setTimeout(() => view?.rerender(<ImageGenerationComposer {...baseProps} activeCreationArtifact={updated} creationArtifactRestoreEpoch={2} creationArtifactSaveTransition={receipt} assets={maskAsset ? [maskAsset] : []} />), 0);
      return updated;
    });
    const onAssetChange = vi.fn((asset: LibraryAsset) => { maskAsset = asset; });
    const baseProps = {
      apiClient: imageClient,
      assets: [] as LibraryAsset[],
      prompt: "Inpaint source prompt",
      setPrompt: vi.fn(),
      activeCreationArtifact: activeArtifact,
      onCreationArtifactSave: save,
      onJobCreated: vi.fn(),
      onOpenLibrary: vi.fn(),
      primaryGenerateRef,
      onPrimaryGenerateStateChange: (state: { ready: boolean; artifactId?: string; revisionId?: string }) => states.push(state),
      onAssetChange,
      onInpaintBridgeChange: (bridge: MediaFirstInpaintBridge | undefined) => { inpaintBridge = bridge; },
      mediaFirst: true,
    };
    view = render(<ImageGenerationComposer {...baseProps} creationArtifactRestoreEpoch={1} />);
    await chooseStudioMenuOption(user, /画像モデル|Image Model/, "NovelAI V4.5 Full");
    await waitFor(() => expect(inpaintBridge?.supported).toBe(true));

    await inpaintBridge!.applyMask(new File(["mask"], "mask.png", { type: "image/png" }), sourceOutput.assetId);
    expect(onAssetChange).toHaveBeenCalledWith(expect.objectContaining({ state: "ready", mediaType: "picture", checksum: "a".repeat(64) }));
    expect(maskAsset?.assetId).toMatch(/^ast_/);
    view.rerender(<ImageGenerationComposer {...baseProps} assets={maskAsset ? [maskAsset] : []} />);

    await waitFor(() => expect(states.at(-1)).toEqual(expect.objectContaining({ ready: true, artifactId: activeArtifact.id, revisionId: activeArtifact.revisionId })));
    expect(screen.getByRole("button", { name: "Generate" })).not.toBeDisabled();
    await primaryGenerateRef.current?.();

    expect(save).toHaveBeenCalledTimes(1);
    expect(save.mock.calls[0]?.[2]?.settings).toEqual(expect.objectContaining({
      image_semantics: expect.objectContaining({
        inpaint: { assetId: sourceOutput.assetId, maskAssetId: maskAsset?.assetId, addOriginalImage: true },
      }),
    }));
    expect(save.mock.calls[0]?.[2]?.references).toEqual(expect.arrayContaining(sourceReferences));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(createGeneration.mock.calls[0]?.[0]).toMatchObject({
      creationArtifactPin: { artifactId: activeArtifact.id, revisionId: savedArtifact.revisionId, revisionChecksum: savedArtifact.revisionChecksum },
      imageSemantics: { inpaint: { assetId: sourceOutput.assetId, maskAssetId: maskAsset?.assetId, addOriginalImage: true } },
    });
    expect(createGeneration.mock.calls[0]?.[0]).not.toHaveProperty("width");
    expect(createGeneration.mock.calls[0]?.[0]).not.toHaveProperty("height");
    expect(savedArtifact.latestOutput?.outputVersionId).toBe(sourceOutput.outputVersionId);
  });

  it.each(serverOutputNegativeCases)("requires every server-authoritative Inpaint output field (%s)", (_label, patch) => {
    const output = {
      runId: "run_inpaint_source_1",
      outputVersionId: "outv_inpaint_source_1",
      assetId: "ast_inpaint_source_1",
      media: "image" as const,
      status: "succeeded",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
      assetRoute: "/api/v1/assets/ast_inpaint_source_1/content",
      checksum: "b".repeat(64),
      mimeType: "image/png",
      width: 1024,
      height: 1024,
      ...patch,
    } satisfies NonNullable<CreationArtifact["latestOutput"]>;
    expect(isServerAuthoritativeReadyImageOutput(output)).toBe(false);
  });

  it("keeps the imperative Inpaint bridge unready for dimensionless, lineage-incomplete, and stale outputs", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const validOutput = {
      runId: "run_inpaint_bridge_1",
      outputVersionId: "outv_inpaint_bridge_1",
      assetId: "ast_inpaint_bridge_1",
      media: "image" as const,
      status: "succeeded" as const,
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
      assetRoute: "/api/v1/assets/ast_inpaint_bridge_1/content",
      checksum: "b".repeat(64),
      mimeType: "image/png",
      width: 1024,
      height: 1024,
    };
    let inpaintBridge: MediaFirstInpaintBridge | undefined;
    const onAssetChange = vi.fn();
    const baseProps = {
      apiClient: imageClient,
      assets: [] as LibraryAsset[],
      prompt: "Bridge gate prompt",
      setPrompt: vi.fn(),
      onJobCreated: vi.fn(),
      onOpenLibrary: vi.fn(),
      onAssetChange,
      onInpaintBridgeChange: (bridge: MediaFirstInpaintBridge | undefined) => { inpaintBridge = bridge; },
      mediaFirst: true,
    };
    const view = render(<ImageGenerationComposer {...baseProps} activeCreationArtifact={{ ...projectImageArtifact, latestOutput: validOutput }} />);
    await chooseStudioMenuOption(user, /画像モデル|Image Model/, "NovelAI V4.5 Full");
    await waitFor(() => expect(inpaintBridge?.supported).toBe(true));

    const bridgeCases = serverOutputNegativeCases.filter(([label]) => /status|dimensions|run ID|output version/.test(label));
    for (const [, patch] of bridgeCases) {
      view.rerender(<ImageGenerationComposer {...baseProps} activeCreationArtifact={{ ...projectImageArtifact, latestOutput: { ...validOutput, ...patch } }} />);
      await waitFor(() => expect(inpaintBridge?.supported).toBe(false));
      await expect(inpaintBridge!.applyMask(new File(["mask"], "mask.png", { type: "image/png" }), validOutput.assetId)).rejects.toThrow();
    }
    expect(onAssetChange).not.toHaveBeenCalled();
  });

  it("does not treat a fake source ID or requested dimensions as a ready Inpaint source", async () => {
    const user = userEvent.setup();
    const invalidOutput = {
      ...projectImageArtifact,
      latestOutput: {
        runId: "run_inpaint_invalid_1",
        outputVersionId: "outv_inpaint_invalid_1",
        assetId: "fake-source-id",
        media: "image" as const,
        status: "succeeded",
        createdAt: "2026-01-01T00:00:00Z",
        updatedAt: "2026-01-01T00:00:00Z",
        width: 1024,
        height: 1024,
      },
    } satisfies CreationArtifact;
    const imageClient = createFakeImageGenerationApiClient();
    let inpaintBridge: MediaFirstInpaintBridge | undefined;
    const onAssetChange = vi.fn();
    render(<ImageGenerationComposer apiClient={imageClient} assets={[]} prompt="Invalid source prompt" setPrompt={vi.fn()} activeCreationArtifact={invalidOutput} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} onAssetChange={onAssetChange} onInpaintBridgeChange={(bridge) => { inpaintBridge = bridge; }} mediaFirst />);
    await chooseStudioMenuOption(user, /画像モデル|Image Model/, "NovelAI V4.5 Full");
    await waitFor(() => expect(inpaintBridge?.supported).toBe(false));
    await expect(inpaintBridge!.applyMask(new File(["mask"], "mask.png", { type: "image/png" }), "fake-source-id")).rejects.toThrow(/succeeded image output/i);
    expect(onAssetChange).not.toHaveBeenCalled();
  });

  it("does not call Generate when the Project CAS save returns a conflict", async () => {
    const imageClient = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const save = vi.fn(async () => { throw new StudioApiError(409, "conflict", "stale Project revision"); });
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    render(<ImageGenerationComposer apiClient={imageClient} assets={[]} prompt="Original prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} activeCreationArtifact={projectImageArtifact} onCreationArtifactSave={save} primaryGenerateRef={primaryGenerateRef} hidePrimaryGenerate />);
    const positive = await screen.findByRole("textbox", { name: "Positive prompt" });
    fireEvent.change(positive, { target: { value: "Conflicting Project prompt" } });
    await waitFor(() => expect(primaryGenerateRef.current).toBeTypeOf("function"));
    await primaryGenerateRef.current?.();
    expect(save).toHaveBeenCalledTimes(1);
    expect(createGeneration).not.toHaveBeenCalled();
    expect(await screen.findByText(/Project revision changed elsewhere/i)).toBeInTheDocument();
  });

  it("preserves durable output references and omits the old Assistant pin after a settings-only save", async () => {
    const user = userEvent.setup();
    const assistantClient = createFakeAssistantEditingApiClient();
    const initial = await assistantClient.getArtifact("pdr_project_image_refs");
    const assistantArtifact = await assistantClient.startOver(initial.artifactId, {
      canonicalPrompt: { ...(initial.currentRevision.canonicalPrompt as Record<string, unknown>), media: "image", positive: "Pinned Project image", negative: "" },
      expectedRevisionId: initial.currentRevisionId,
      expectedRevisionChecksum: initial.currentRevisionChecksum,
    });
    const sourceReferences: CreationArtifact["references"] = [
      { reference_id: "outv_existing_source", checksum: "b".repeat(64), role: "source", source_type: "output_version" },
      { reference_id: "ast_existing_source", checksum: "b".repeat(64), role: "source_asset", source_type: "asset" },
    ];
    const activeArtifact: CreationArtifact = { ...projectImageArtifact, id: assistantArtifact.artifactId, revisionId: assistantArtifact.currentRevisionId, revisionChecksum: assistantArtifact.currentRevisionChecksum, references: sourceReferences };
    const savedArtifact: CreationArtifact = { ...activeArtifact, revisionId: "prv_project_image_refs_2", revisionChecksum: "c".repeat(64), revision: 2 };
    const imageClient = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    let view: ReturnType<typeof render> | undefined;
    const save = vi.fn(async (current: CreationArtifact, nextPrompt: string, state?: ImageCurrentCreationState) => {
      const updated = { ...savedArtifact, id: current.id, prompt: nextPrompt, negative: state?.negative ?? savedArtifact.negative, references: state?.references ?? [], settings: state?.settings ?? savedArtifact.settings };
      const receipt = { artifactId: updated.id, previousRevisionId: current.revisionId, previousRevisionChecksum: current.revisionChecksum, nextRevisionId: updated.revisionId, nextRevisionChecksum: updated.revisionChecksum, expectedRestoreEpoch: 2, expectedRestoreKey: `${updated.id}:${updated.revisionId}:${updated.revisionChecksum}:2` };
      window.setTimeout(() => view?.rerender(<ImageGenerationComposer apiClient={imageClient} assets={assets} prompt="Pinned Project image" setPrompt={vi.fn()} assistantArtifact={assistantArtifact} assistantEditingEnabled activeCreationArtifact={updated} creationArtifactRestoreEpoch={2} creationArtifactSaveTransition={receipt} onCreationArtifactSave={save} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} primaryGenerateRef={primaryGenerateRef} hidePrimaryGenerate consolidatedPrimary />), 0);
      return updated;
    });
    view = render(<ImageGenerationComposer apiClient={imageClient} assets={assets} prompt="Pinned Project image" setPrompt={vi.fn()} assistantArtifact={assistantArtifact} assistantEditingEnabled activeCreationArtifact={activeArtifact} creationArtifactRestoreEpoch={1} onCreationArtifactSave={save} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} primaryGenerateRef={primaryGenerateRef} hidePrimaryGenerate consolidatedPrimary />);
    await user.selectOptions(await screen.findByRole("combobox", { name: "Image size" }), "normal_landscape");
    await waitFor(() => expect(primaryGenerateRef.current).toBeTypeOf("function"));
    await primaryGenerateRef.current?.();
    expect(save).toHaveBeenCalledTimes(1);
    expect(save.mock.calls[0]?.[2]?.references).toEqual(expect.arrayContaining([
      expect.objectContaining({ source_type: "output_version", reference_id: "outv_existing_source" }),
      expect.objectContaining({ source_type: "asset", reference_id: "ast_existing_source", role: "source_asset" }),
    ]));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(createGeneration.mock.calls[0]?.[0]).toMatchObject({ creationArtifactPin: { artifactId: activeArtifact.id, revisionId: savedArtifact.revisionId, revisionChecksum: savedArtifact.revisionChecksum } });
    expect(createGeneration.mock.calls[0]?.[0]).not.toHaveProperty("assistantArtifactId");
  });

  it("rehydrates both prompt fields from the durable Assistant revision", async () => {
    const assistantClient = createFakeAssistantEditingApiClient();
    const current = await assistantClient.getArtifact("pdr_hydrate_artifact");
    const hydrated = await assistantClient.startOver("pdr_hydrate_artifact", {
      canonicalPrompt: { ...(current.currentRevision.canonicalPrompt as Record<string, unknown>), media: "image", positive: "Server-owned positive", negative: "avoid blur" },
      expectedRevisionId: current.currentRevisionId,
      expectedRevisionChecksum: current.currentRevisionChecksum,
    });
    const setPrompt = vi.fn();
    render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} assets={[]} prompt="stale local prompt" setPrompt={setPrompt} assistantArtifact={hydrated} assistantEditingEnabled onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);
    expect(await screen.findByRole("textbox", { name: "Positive prompt" })).toHaveValue("Server-owned positive");
    expect(screen.getByRole("textbox", { name: "Negative prompt" })).toHaveValue("avoid blur");
    expect(screen.getByRole("textbox", { name: "Prompt" })).toBeDisabled();
    expect(setPrompt).not.toHaveBeenCalled();
  });

  it("keeps Assistant pin provenance exclusive from active preset layers", async () => {
    const assistantClient = createFakeAssistantEditingApiClient();
    const current = await assistantClient.getArtifact("pdr_pin_artifact");
    const hydrated = await assistantClient.startOver("pdr_pin_artifact", {
      canonicalPrompt: { ...(current.currentRevision.canonicalPrompt as Record<string, unknown>), media: "image", positive: "A pinned image", negative: "" },
      expectedRevisionId: current.currentRevisionId,
      expectedRevisionChecksum: current.currentRevisionChecksum,
    });
    const imageClient = createFakeImageGenerationApiClient();
    const created = vi.spyOn(imageClient, "createGeneration");
    const baseProps = { apiClient: imageClient, assets: [], prompt: "stale local", setPrompt: vi.fn(), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), assistantArtifact: hydrated, assistantEditingEnabled: true };
    const first = render(<ImageGenerationComposer {...baseProps} />);
    await userEvent.setup().click(await screen.findByRole("button", { name: /generate preview/i }));
    await waitFor(() => expect(created).toHaveBeenCalledTimes(1));
    expect(created.mock.calls[0]?.[0]).toMatchObject({ assistantArtifactId: hydrated.artifactId, assistantRevisionId: hydrated.currentRevisionId });
    first.unmount();
    created.mockClear();
    render(<ImageGenerationComposer {...baseProps} activePresetIds={["pst_editorial"]} />);
    await userEvent.setup().click(await screen.findByRole("button", { name: /generate preview/i }));
    await waitFor(() => expect(created).toHaveBeenCalledTimes(1));
    expect(created.mock.calls[0]?.[0]).toMatchObject({ presetIds: ["pst_editorial"] });
    expect(created.mock.calls[0]?.[0]).not.toHaveProperty("assistantArtifactId");
  });

  it("routes structured Direct Compose through one preview and one submit while preserving manual text and seed", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const variationClient = createFakeVariationProgramApiClient();
    await variationClient.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "characters/test/alice", label: "Alice", templateSource: "alice", defaultCategory: "positive" });
    await variationClient.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "characters/test/bob", label: "Bob", templateSource: "bob", defaultCategory: "positive" });
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const createPreview = vi.spyOn(variationClient, "createPreview");
    const submitPreview = vi.spyOn(variationClient, "submitPreview");
    const created = vi.fn();
    render(<ImageGenerationComposer apiClient={imageClient} variationProgramApiClient={variationClient} assets={[]} prompt="masterpiece, " setPrompt={vi.fn()} onJobCreated={created} onOpenLibrary={vi.fn()} />);
    const positive = await screen.findByRole("textbox", { name: "Positive prompt" });
    await user.click(positive);
    await user.type(positive, "/party 2");
    await user.keyboard("{Enter}");
    await user.type(positive, "/character");
    await user.keyboard("{Enter}");
    await user.type(positive, "Alice");
    await user.keyboard("{Enter}");
    await user.type(positive, "/character");
    await user.keyboard("{Enter}");
    await user.type(positive, "Bob");
    await user.keyboard("{Enter}");
    await user.type(positive, "/seed 12345");
    await user.keyboard("{Enter}");
    expect(positive).toHaveValue("masterpiece, ");
    await user.click(await screen.findByRole("button", { name: /generate preview/i }));
    await waitFor(() => expect(submitPreview).toHaveBeenCalledTimes(1));
    expect(createGeneration).not.toHaveBeenCalled();
    expect(createPreview).toHaveBeenCalledWith(expect.objectContaining({ sampleCount: 1, requestedPartySize: 2, imageRequest: expect.objectContaining({ seed: 12345 }) }));
    const previewInput = createPreview.mock.calls[0][0];
    expect(previewInput.stageOverrides.filter((item) => item.mode === "fixed")).toHaveLength(2);
    expect(previewInput.stageOverrides.some((item) => item.mode === "random")).toBe(false);
    expect(created).toHaveBeenCalledTimes(1);
    expect(created.mock.calls[0][0].seed).toBe(12345);
  });
  it("supports text-to-image and one Anima reference through one unified image model selector", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const created = vi.fn();
    render(<ImageGenerationComposer apiClient={client} assets={assets} prompt="A quiet room" setPrompt={vi.fn()} onJobCreated={created} onOpenLibrary={vi.fn()} />);
    const picker = await screen.findByRole("group", { name: /参照画像|reference images/i });
    const imageModel = await screen.findByRole("combobox", { name: /画像モデル|Image Model/ });
    expect(imageModel).toBeInTheDocument();
    expect(within(imageModel).getByRole("option", { name: /NovelAI V5 Full/i })).toBeInTheDocument();
    expect(within(imageModel).getByRole("option", { name: /SDXL \/ Illustrious/i })).toBeInTheDocument();
    expect(within(imageModel).getByRole("option", { name: /Anima 3\.8B/i })).toBeInTheDocument();
    expect(screen.queryByLabelText(/provider|executor|workflow/i)).not.toBeInTheDocument();
    await user.selectOptions(imageModel, "ims_fake_anima");
    await user.click(within(picker).getByRole("button", { name: /select reference reference 1/i }));
    expect(screen.getAllByText("Reference 1").length).toBeGreaterThan(0);
    expect(screen.getByText("1 reference image")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /generate preview/i }));
    expect(created).toHaveBeenCalledWith(expect.objectContaining({ prompt: "A quiet room" }));
    expect(created.mock.calls[0][0]).toEqual(expect.objectContaining({ outputKind: "image" }));
  });

  it("keeps a live local ComfyUI catalog executable when the legacy remote capability is unconfigured", async () => {
    const client = createFakeImageGenerationApiClient();
    const legacyCapabilities = await client.getCapabilities();
    client.getCapabilities = async () => ({
      ...legacyCapabilities,
      enabled: false,
      available: false,
      configured: false,
      capabilities: legacyCapabilities.capabilities.map((item) => ({ ...item, enabled: false, configured: false, verification: "unconfigured" })),
    });
    client.getImageGenerationCatalog = async () => ({
      selections: [{
        imageModelSelectionId: "ims_live_comfy",
        label: "Live ComfyUI checkpoint",
        group: "ComfyUI Local / SDXL",
        executorKind: "comfy",
        available: true,
        issues: [],
        controls: [],
        defaults: {},
      }],
      engines: [],
      families: [],
      models: [],
      controls: [],
      defaults: { image_model_selection_id: "ims_live_comfy" },
      available: true,
      issues: [],
      serverTime: "now",
    });

    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A live Comfy scene" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);

    await waitFor(() => expect(screen.getByRole("button", { name: /generate preview/i })).not.toBeDisabled());
    expect(screen.queryByText("Image generation is unavailable")).not.toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: /画像モデル|Image Model/ })).toHaveValue("ims_live_comfy");
  });

  it("adds, tunes, and removes multiple local LoRAs below the image model", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(client, "createGeneration");
    client.getImageGenerationCatalog = async (): Promise<ImageGenerationCatalog> => ({
      selections: [{
        imageModelSelectionId: "ims_live_comfy_lora",
        label: "Live ComfyUI checkpoint",
        group: "ComfyUI Local / SDXL",
        executorKind: "comfy",
        available: true,
        issues: [],
        controls: [],
        defaults: {},
        loraOptions: [
          { adapterId: "wad_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", label: "characters/hero.safetensors", defaultStrength: 1 },
          { adapterId: "wad_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", label: "styles/ink.safetensors", defaultStrength: 0.7 },
        ],
        maxLoras: 4,
      }],
      engines: [], families: [], models: [], controls: [],
      defaults: { image_model_selection_id: "ims_live_comfy_lora" },
      available: true, issues: [], serverTime: "now",
    });

    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A live Comfy scene" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst />);

    await user.click(await screen.findByRole("button", { name: "Add LoRA" }));
    await user.click(screen.getByRole("button", { name: "Add characters/hero.safetensors" }));
    await user.click(screen.getByRole("button", { name: "Add styles/ink.safetensors" }));
    await user.click(screen.getByRole("button", { name: "Close" }));
    expect(screen.getAllByText("characters/hero.safetensors").length).toBeGreaterThan(0);
    expect(screen.getAllByText("styles/ink.safetensors").length).toBeGreaterThan(0);
    const strengths = screen.getAllByRole("spinbutton", { name: /LoRA .* strength/ });
    expect(strengths).toHaveLength(2);
    expect(strengths[0]).toHaveValue(1);
    expect(strengths[1]).toHaveValue(0.7);
    const enabled = screen.getAllByRole("checkbox", { name: /Enable LoRA/ });
    expect(enabled).toHaveLength(2);
    await user.click(enabled[0]);
    expect(enabled[0]).not.toBeChecked();
    await user.clear(strengths[1]);
    await user.type(strengths[1], "0.65");
    expect(strengths[1]).toHaveValue(0.65);
    await user.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalled());
    expect(createGeneration.mock.calls.at(-1)?.[0].generationSettings).toMatchObject({
      lora_1_id: "wad_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      lora_1_strength: 1,
      lora_1_enabled: false,
      lora_2_id: "wad_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
      lora_2_strength: 0.65,
    });
    await user.click(screen.getByRole("button", { name: /Remove LoRA characters\/hero/ }));
    expect(screen.queryByRole("button", { name: /Remove LoRA characters\/hero/ })).not.toBeInTheDocument();
    expect(screen.getByText("1/4")).toBeInTheDocument();
  });

  it("projects an explicit LoRA removal over the artifact settings during CAS save and rehydration", async () => {
    const client = createFakeImageGenerationApiClient();
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const removedId = "wad_fake_soft_portrait_12345678";
    const keptId = "wad_fake_detail_boost_12345678";
    const artifact: CreationArtifact = {
      ...projectImageArtifact,
      settings: {
        image_model_selection_id: "ims_fake_sdxl_illustrious",
        lora_1_id: removedId,
        lora_1_strength: 0.8,
        lora_2_id: keptId,
        lora_2_strength: 0.7,
        lora_2_enabled: false,
      },
    };
    let view: ReturnType<typeof render> | undefined;
    let savedState: ImageCurrentCreationState | undefined;
    const save = vi.fn(async (current: CreationArtifact, nextPrompt: string, state?: ImageCurrentCreationState) => {
      savedState = state;
      const updated = {
        ...current,
        prompt: nextPrompt,
        settings: state?.settings ?? current.settings,
        revisionId: "prv_project_lora_2",
        revisionChecksum: "b".repeat(64),
        revision: 2,
      };
      const receipt = {
        artifactId: updated.id,
        previousRevisionId: current.revisionId,
        previousRevisionChecksum: current.revisionChecksum,
        nextRevisionId: updated.revisionId,
        nextRevisionChecksum: updated.revisionChecksum,
        expectedRestoreEpoch: 2,
        expectedRestoreKey: `${updated.id}:${updated.revisionId}:${updated.revisionChecksum}:2`,
      };
      window.setTimeout(() => view?.rerender(<ImageGenerationComposer apiClient={client} assets={[]} prompt={nextPrompt} setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} activeCreationArtifact={updated} creationArtifactRestoreEpoch={2} creationArtifactSaveTransition={receipt} onCreationArtifactSave={save} primaryGenerateRef={primaryGenerateRef} hidePrimaryGenerate />), 0);
      return updated;
    });
    view = render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="Project image" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} activeCreationArtifact={artifact} onCreationArtifactSave={save} primaryGenerateRef={primaryGenerateRef} hidePrimaryGenerate />);
    await waitFor(() => expect(screen.getAllByRole("button", { name: /Remove LoRA/ })).toHaveLength(2));
    await userEvent.setup().click(screen.getByRole("button", { name: /Remove LoRA styles\/soft_portrait\.safetensors/ }));
    await waitFor(() => expect(screen.getAllByRole("button", { name: /Remove LoRA/ })).toHaveLength(1));
    expect(screen.getByRole("checkbox", { name: "Enable LoRA 1" })).not.toBeChecked();
    await waitFor(() => expect(primaryGenerateRef.current).toBeTypeOf("function"));
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    expect(savedState?.settings).toMatchObject({ lora_1_id: keptId, lora_1_strength: 0.7, lora_1_enabled: false });
    expect(savedState?.settings).not.toHaveProperty("lora_2_id");
    expect(savedState?.settings).not.toHaveProperty("lora_2_strength");
    await waitFor(() => expect(screen.getAllByRole("button", { name: /Remove LoRA/ })).toHaveLength(1));
    expect(screen.getByRole("checkbox", { name: "Enable LoRA 1" })).not.toBeChecked();
  });

  it("locks DMD steps and CFG controls when the catalog fixes min and max", async () => {
    const client = createFakeImageGenerationApiClient();
    client.getImageGenerationCatalog = async (): Promise<ImageGenerationCatalog> => ({
      selections: [{
        imageModelSelectionId: "ims_moss_dmd_fixed",
        label: "MOSS-Image SFT BF16 · DMD 8-step",
        group: "ComfyUI Local / MOSS-Image",
        executorKind: "comfy",
        available: true,
        issues: [],
        controls: [
          { id: "steps", label: "Steps", type: "number", min: 8, max: 8, step: 1, defaultValue: 8 },
          { id: "cfg", label: "CFG", type: "number", min: 1, max: 1, step: 0.1, defaultValue: 1 },
        ],
        defaults: { steps: 8, cfg: 1 },
        loraOptions: [{ adapterId: "wad_moss_dmd_latest_12345678", label: "MOSS-Image DMD · lora_latest.safetensors", defaultStrength: 0.7 }],
        maxLoras: 1,
        loraSelectionRequired: true,
      }],
      engines: [], families: [], models: [], controls: [],
      defaults: { image_model_selection_id: "ims_moss_dmd_fixed" },
      available: true, issues: [], serverTime: "now",
    });
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="DMD prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst />);
    const steps = await screen.findByRole("spinbutton", { name: "Steps" });
    const cfg = screen.getByRole("spinbutton", { name: "CFG" });
    expect(steps).toHaveValue(8);
    expect(cfg).toHaveValue(1);
    expect(steps).toHaveAttribute("readonly");
    expect(cfg).toHaveAttribute("readonly");
    const generate = screen.getByRole("button", { name: "Generate" });
    expect(generate).toBeDisabled();
    expect(screen.getByText("Select one DMD LoRA variant before generating.")).toBeInTheDocument();
    await userEvent.setup().click(screen.getByRole("button", { name: "Add LoRA" }));
    await userEvent.setup().click(await screen.findByRole("button", { name: /Add MOSS-Image DMD/ }));
    await userEvent.setup().click(screen.getByRole("button", { name: "Close" }));
    expect(generate).toBeEnabled();
    const enabled = screen.getByRole("checkbox", { name: "Enable LoRA 1" });
    await userEvent.setup().click(enabled);
    expect(generate).toBeEnabled();
    fireEvent.change(steps, { target: { value: "9" } });
    fireEvent.change(cfg, { target: { value: "0" } });
    expect(steps).toHaveValue(8);
    expect(cfg).toHaveValue(1);
  });

  it("normalizes stale SFT steps and CFG to DMD defaults before submitting", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(client, "createGeneration");
    client.getImageGenerationCatalog = async (): Promise<ImageGenerationCatalog> => ({
      selections: [
        {
          imageModelSelectionId: "ims_moss_sft_base",
          label: "MOSS-Image SFT BF16",
          group: "ComfyUI Local / MOSS-Image",
          executorKind: "comfy",
          available: true,
          issues: [],
          controls: [
            { id: "steps", label: "Steps", type: "number", min: 1, max: 150, step: 1, defaultValue: 50 },
            { id: "cfg", label: "CFG", type: "number", min: 0, max: 30, step: 0.1, defaultValue: 3 },
          ],
          defaults: { steps: 50, cfg: 3 },
          loraOptions: [],
          maxLoras: 0,
        },
        {
          imageModelSelectionId: "ims_moss_dmd_transition",
          label: "MOSS-Image SFT BF16 · DMD 8-step",
          group: "ComfyUI Local / MOSS-Image",
          executorKind: "comfy",
          available: true,
          issues: [],
          controls: [
            { id: "steps", label: "Steps", type: "number", min: 8, max: 8, step: 1, defaultValue: 8 },
            { id: "cfg", label: "CFG", type: "number", min: 1, max: 1, step: 0.1, defaultValue: 1 },
          ],
          defaults: { steps: 8, cfg: 1 },
          loraOptions: [{ adapterId: "wad_moss_dmd_transition", label: "MOSS-Image DMD · lora.safetensors", defaultStrength: 1 }],
          maxLoras: 1,
          loraSelectionRequired: true,
        },
      ],
      engines: [], families: [], models: [], controls: [],
      defaults: { image_model_selection_id: "ims_moss_sft_base" },
      available: true, issues: [], serverTime: "now",
    });
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="DMD transition" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst />);
    const steps = await screen.findByRole("spinbutton", { name: "Steps" });
    const cfg = screen.getByRole("spinbutton", { name: "CFG" });
    expect(steps).toHaveValue(50);
    expect(cfg).toHaveValue(3);
    await chooseStudioMenuOption(user, /画像モデル|Image Model/, "MOSS-Image SFT BF16 · DMD 8-step");
    await waitFor(() => expect(steps).toHaveValue(8));
    expect(cfg).toHaveValue(1);
    await user.click(screen.getByRole("button", { name: "Add LoRA" }));
    await user.click(await screen.findByRole("button", { name: /Add MOSS-Image DMD/ }));
    await user.click(screen.getByRole("button", { name: "Close" }));
    await user.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalled());
    expect(createGeneration.mock.calls.at(-1)?.[0].generationSettings).toMatchObject({ steps: 8, cfg: 1 });
  });

  it("keeps ordinary SFT numeric controls editable when their range is open", async () => {
    const client = createFakeImageGenerationApiClient();
    client.getImageGenerationCatalog = async (): Promise<ImageGenerationCatalog> => ({
      selections: [{
        imageModelSelectionId: "ims_moss_sft_editable",
        label: "MOSS-Image SFT BF16",
        group: "ComfyUI Local / MOSS-Image",
        executorKind: "comfy",
        available: true,
        issues: [],
        controls: [{ id: "steps", label: "Steps", type: "number", min: 1, max: 150, step: 1, defaultValue: 50 }],
        defaults: { steps: 50 },
        loraOptions: [],
        maxLoras: 0,
      }],
      engines: [], families: [], models: [], controls: [],
      defaults: { image_model_selection_id: "ims_moss_sft_editable" },
      available: true, issues: [], serverTime: "now",
    });
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="SFT prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst />);
    const steps = await screen.findByRole("spinbutton", { name: "Steps" });
    expect(steps).not.toHaveAttribute("readonly");
    fireEvent.change(steps, { target: { value: "42" } });
    expect(steps).toHaveValue(42);
  });

  it("saves and reloads the Kaloscope style-only selection with its reference checksum and strength", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const baseCatalog = await client.getImageGenerationCatalog!();
    const selectionId = "ims_kaloscope_reference_style";
    const selection = {
      ...baseCatalog.selections[0],
      imageModelSelectionId: selectionId,
      label: "Kaloscope MOSS · Reference Style Only",
      group: "ComfyUI Local / Kaloscope MOSS",
      engineLabel: "ComfyUI Local",
      familyLabel: "Kaloscope MOSS · Base BF16",
      modelLabel: "Kaloscope MOSS · Reference Style Only",
      providerFamily: "comfy_moss_image",
      defaultForProvider: true,
      familyId: "ifm_kaloscope_moss",
      executorKind: "comfy",
      workflowKey: "builtin_moss_kaloscope_reference",
      available: true,
      issues: [],
      maxInputAssets: 1,
      maxReferenceAssets: 1,
      supportedAttachmentRoles: ["reference"],
      structuredCapabilities: {
        multiCharacter: false,
        maxCharacterPrompts: 1,
        characterPositioning: false,
        perCharacterNegativePrompt: false,
        imageToImage: false,
        inpaintMode: "unsupported" as const,
        vibeTransfer: false,
        maxVibes: 0,
        alphaOutput: false,
      },
      controls: [{ id: "style_strength", label: "Style strength", type: "number" as const, min: 0, max: 1, step: 0.05, defaultValue: 1 }],
      defaults: { image_model_selection_id: selectionId, width: 512, height: 512, seed: 42, steps: 50, cfg: 3, style_strength: 1 },
      loraOptions: [],
      maxLoras: 0,
    };
    const setCatalog = () => client.getImageGenerationCatalog = async () => ({
      ...baseCatalog,
      selections: [selection],
      defaults: { ...baseCatalog.defaults, image_model_selection_id: selectionId },
    });
    setCatalog();
    const createGeneration = vi.spyOn(client, "createGeneration");
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const savedStates: ImageCurrentCreationState[] = [];
    let view: ReturnType<typeof render> | undefined;
    let savedArtifact: CreationArtifact | undefined;
    const save = vi.fn(async (current: CreationArtifact, nextPrompt: string, state?: ImageCurrentCreationState) => {
      if (state) savedStates.push(state);
      const updated = {
        ...current,
        prompt: nextPrompt,
        references: state?.references ?? [],
        settings: state?.settings ?? {},
        revisionId: "prv_kaloscope_ref_saved",
        revisionChecksum: "b".repeat(64),
        revision: 2,
      };
      savedArtifact = updated;
      const receipt = {
        artifactId: updated.id,
        previousRevisionId: current.revisionId,
        previousRevisionChecksum: current.revisionChecksum,
        nextRevisionId: updated.revisionId,
        nextRevisionChecksum: updated.revisionChecksum,
        expectedRestoreEpoch: 2,
        expectedRestoreKey: `${updated.id}:${updated.revisionId}:${updated.revisionChecksum}:2`,
      };
      window.setTimeout(() => view?.rerender(<ImageGenerationComposer
        apiClient={client}
        assets={[assets[0]]}
        prompt="same-seed style sample"
        setPrompt={vi.fn()}
        onJobCreated={vi.fn()}
        onOpenLibrary={vi.fn()}
        activeCreationArtifact={updated}
        creationArtifactRestoreEpoch={2}
        creationArtifactSaveTransition={receipt}
        onCreationArtifactSave={save}
        primaryGenerateRef={primaryGenerateRef}
        hidePrimaryGenerate
      />), 0);
      return updated;
    });
    view = render(<ImageGenerationComposer
      apiClient={client}
      assets={[assets[0]]}
      prompt="same-seed style sample"
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      activeCreationArtifact={projectImageArtifact}
      creationArtifactRestoreEpoch={1}
      onCreationArtifactSave={save}
      primaryGenerateRef={primaryGenerateRef}
      onCurrentCreationStateChange={(state) => savedStates.push(state)}
      hidePrimaryGenerate
    />);
    await user.selectOptions(await screen.findByRole("combobox", { name: /画像モデル|Image Model/ }), selectionId);
    await user.click(await screen.findByRole("button", { name: "Select reference Reference 1" }));
    const styleStrength = await screen.findByRole("spinbutton", { name: "Style strength" });
    fireEvent.change(styleStrength, { target: { value: "0" } });
    await waitFor(() => expect(savedStates.at(-1)?.references).toEqual(expect.arrayContaining([
      expect.objectContaining({ reference_id: assets[0].assetId, checksum: assets[0].checksum, role: "reference", source_type: "asset" }),
    ])));
    await waitFor(() => expect(primaryGenerateRef.current).toBeTypeOf("function"));
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    const persisted = save.mock.calls[0]?.[2];
    expect(persisted).toBeDefined();
    expect(persisted?.settings).toMatchObject({ image_model_selection_id: selectionId, style_strength: 0, seed: 42 });
    expect(persisted?.references).toEqual(expect.arrayContaining([
      expect.objectContaining({ reference_id: assets[0].assetId, checksum: assets[0].checksum, role: "reference", source_type: "asset" }),
    ]));
    expect(createGeneration.mock.calls[0]?.[0]).toMatchObject({
      inputAssetIds: [assets[0].assetId],
      attachmentRoles: { [assets[0].assetId]: "reference" },
      generationSettings: expect.objectContaining({ style_strength: 0, seed: 42 }),
    });

    view?.unmount();
    setCatalog();
    render(<ImageGenerationComposer
      apiClient={client}
      assets={[assets[0]]}
      prompt="same-seed style sample"
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      activeCreationArtifact={savedArtifact}
      creationArtifactRestoreEpoch={3}
      hidePrimaryGenerate
    />);
    await waitFor(() => expect(screen.getByRole("combobox", { name: /画像モデル|Image Model/ })).toHaveValue(selectionId));
    expect(screen.getByRole("button", { name: `Remove from references ${assets[0].label}` })).toBeInTheDocument();
    expect(screen.getByRole("spinbutton", { name: "Style strength" })).toHaveValue(0);
  });

  it.each([
    {
      selectionId: "ims_kaloscope_artist_name",
      label: "Artist-v1",
      controlId: "artist_name",
      controlLabel: "Artist name or alias",
      initialValue: "fkey",
      savedValue: "fkey_alias",
    },
    {
      selectionId: "ims_kaloscope_artist_mix",
      label: "Artist Mix",
      controlId: "artist_tags",
      controlLabel: "Weighted artists",
      initialValue: "fkey, (rolua:0.8)",
      savedValue: "fkey, (rolua:0.8)",
    },
  ])("saves and reloads Kaloscope $label settings", async ({ selectionId, label, controlId, controlLabel, initialValue, savedValue }) => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const baseCatalog = await client.getImageGenerationCatalog!();
    const selection = {
      ...baseCatalog.selections[0],
      imageModelSelectionId: selectionId,
      label: `Kaloscope MOSS · ${label}`,
      group: "ComfyUI Local / Kaloscope MOSS",
      engineLabel: "ComfyUI Local",
      familyLabel: "Kaloscope MOSS · Base BF16",
      modelLabel: `Kaloscope MOSS · ${label}`,
      providerFamily: "comfy_moss_image",
      defaultForProvider: true,
      familyId: "ifm_kaloscope_moss",
      executorKind: "comfy" as const,
      workflowKey: label === "Artist Mix" ? "builtin_moss_kaloscope_mix" : "builtin_moss_kaloscope_artist",
      available: true,
      issues: [],
      maxInputAssets: 0,
      maxReferenceAssets: 0,
      supportedAttachmentRoles: [],
      controls: [{ id: controlId, label: controlLabel, type: "text" as const, defaultValue: initialValue }],
      defaults: { image_model_selection_id: selectionId, width: 512, height: 512, seed: 42, steps: 50, cfg: 3, [controlId]: initialValue },
      loraOptions: [],
      maxLoras: 0,
    };
    client.getImageGenerationCatalog = async () => ({
      ...baseCatalog,
      selections: [selection],
      defaults: { ...baseCatalog.defaults, image_model_selection_id: selectionId },
    });
    const createGeneration = vi.spyOn(client, "createGeneration");
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    let savedArtifact: CreationArtifact | undefined;
    let view: ReturnType<typeof render> | undefined;
    const save = vi.fn(async (current: CreationArtifact, nextPrompt: string, state?: ImageCurrentCreationState) => {
      savedArtifact = {
        ...current,
        prompt: nextPrompt,
        references: state?.references ?? [],
        settings: state?.settings ?? {},
        revisionId: `prv_${selectionId}_saved`,
        revisionChecksum: "b".repeat(64),
        revision: 2,
      };
      const receipt = {
        artifactId: savedArtifact.id,
        previousRevisionId: current.revisionId,
        previousRevisionChecksum: current.revisionChecksum,
        nextRevisionId: savedArtifact.revisionId,
        nextRevisionChecksum: savedArtifact.revisionChecksum,
        expectedRestoreEpoch: 2,
        expectedRestoreKey: `${savedArtifact.id}:${savedArtifact.revisionId}:${savedArtifact.revisionChecksum}:2`,
      };
      window.setTimeout(() => view?.rerender(<ImageGenerationComposer
        apiClient={client}
        assets={[]}
        prompt="Kaloscope sample"
        setPrompt={vi.fn()}
        onJobCreated={vi.fn()}
        onOpenLibrary={vi.fn()}
        activeCreationArtifact={savedArtifact}
        creationArtifactRestoreEpoch={2}
        creationArtifactSaveTransition={receipt}
        onCreationArtifactSave={save}
        primaryGenerateRef={primaryGenerateRef}
        hidePrimaryGenerate
      />), 0);
      return savedArtifact;
    });
    view = render(<ImageGenerationComposer
      apiClient={client}
      assets={[]}
      prompt="Kaloscope sample"
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      activeCreationArtifact={projectImageArtifact}
      creationArtifactRestoreEpoch={1}
      onCreationArtifactSave={save}
      primaryGenerateRef={primaryGenerateRef}
      hidePrimaryGenerate
    />);
    const modelSelector = await screen.findByRole("combobox", { name: /画像モデル|Image Model/ });
    await user.selectOptions(modelSelector, selectionId);
    const control = await screen.findByRole("textbox", { name: controlLabel });
    expect(control).toHaveValue(initialValue);
    if (savedValue !== initialValue) {
      await user.clear(control);
      await user.type(control, savedValue);
    }
    expect(createGeneration).not.toHaveBeenCalled();
    await waitFor(() => expect(primaryGenerateRef.current).toBeTypeOf("function"));
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(savedArtifact?.settings).toMatchObject({ image_model_selection_id: selectionId, [controlId]: savedValue, seed: 42 });

    view?.unmount();
    render(<ImageGenerationComposer
      apiClient={client}
      assets={[]}
      prompt="Kaloscope sample"
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      activeCreationArtifact={savedArtifact}
      creationArtifactRestoreEpoch={3}
      hidePrimaryGenerate
    />);
    await waitFor(() => expect(screen.getByRole("combobox", { name: /画像モデル|Image Model/ })).toHaveValue(selectionId));
    expect(screen.getByRole("textbox", { name: controlLabel })).toHaveValue(savedValue);
  });

  it("keeps the LoRA stack and editable prompt state across same-family Comfy model switches", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const catalog = await client.getImageGenerationCatalog!();
    const loraOptions = [
      { adapterId: "wad_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", label: "characters/hero.safetensors" },
      { adapterId: "wad_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", label: "styles/ink.safetensors" },
    ];
    const model = (imageModelSelectionId: string, label: string) => ({
      ...catalog.selections[0], imageModelSelectionId, label, group: "ComfyUI Local / SDXL", familyId: "family_sdxl", familyLabel: "SDXL", executorKind: "comfy" as const,
      available: true, issues: [], controls: [], defaults: {}, loraOptions, maxLoras: 4,
      recommendation: { available: true, resourceId: imageModelSelectionId, sourceRef: `https://example.test/${imageModelSelectionId}`, revision: "1", settings: { cfg: 5 }, positivePrompt: `${label} recommendation`, negativePrompt: "" },
    });
    const animagine = model("ims_animagine_a", "Animagine A");
    const bluePencil = model("ims_blue_pencil_b", "bluePencil B");
    client.getImageGenerationCatalog = async () => ({ ...catalog, selections: [animagine, bluePencil], defaults: { ...catalog.defaults, image_model_selection_id: animagine.imageModelSelectionId } });
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="Shared prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);
    const modelSelector = await screen.findByRole("combobox", { name: /画像モデル|Image Model/ });
    const positive = screen.getByRole("textbox", { name: /Positive prompt/i });
    const negative = screen.getByRole("textbox", { name: "Negative prompt" });
    await user.clear(positive); await user.type(positive, "Editable shared prompt");
    await user.clear(negative); await user.type(negative, "Editable negative");
    await user.click(screen.getByRole("checkbox", { name: "Animagine A 推奨設定有効化" }));
    await user.click(await screen.findByRole("button", { name: "Add LoRA" }));
    await user.click(screen.getByRole("button", { name: "Add characters/hero.safetensors" }));
    await user.click(screen.getByRole("button", { name: "Add styles/ink.safetensors" }));
    await user.click(screen.getByRole("button", { name: "Close" }));
    const strengths = screen.getAllByRole("spinbutton", { name: /LoRA .* strength/ });
    await user.clear(strengths[0]); await user.type(strengths[0], "0.65");
    await user.clear(strengths[1]); await user.type(strengths[1], "0.85");
    await waitFor(() => expect(screen.getAllByRole("spinbutton", { name: /LoRA .* strength/ }).map((input) => (input as HTMLInputElement).value)).toEqual(["0.65", "0.85"]));
    await user.selectOptions(modelSelector, bluePencil.imageModelSelectionId);
    await waitFor(() => expect(modelSelector).toHaveValue(bluePencil.imageModelSelectionId));
    expect(screen.getAllByRole("spinbutton", { name: /LoRA .* strength/ }).map((input) => (input as HTMLInputElement).value)).toEqual(["0.65", "0.85"]);
    await user.selectOptions(modelSelector, animagine.imageModelSelectionId);
    await waitFor(() => expect(modelSelector).toHaveValue(animagine.imageModelSelectionId));
    expect(screen.getByRole("textbox", { name: /Positive prompt/i })).toHaveValue("Editable shared prompt");
    expect(screen.getByRole("textbox", { name: "Negative prompt" })).toHaveValue("Editable negative");
    expect(screen.getByRole("checkbox", { name: "Animagine A 推奨設定有効化" })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: "Animagine A 推奨プロンプト有効化" })).not.toBeChecked();
    expect(screen.getAllByRole("spinbutton", { name: /LoRA .* strength/ }).map((input) => (input as HTMLInputElement).value)).toEqual(["0.65", "0.85"]);
  });

  it.each([
    ["different family", "family_anima"],
    ["unknown family", undefined],
  ])("clears the LoRA stack when switching to a %s Comfy model", async (_caseName, familyId) => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const catalog = await client.getImageGenerationCatalog!();
    const loraOptions = [
      { adapterId: "wad_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", label: "characters/hero.safetensors" },
      { adapterId: "wad_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", label: "styles/ink.safetensors" },
    ];
    const makeModel = (imageModelSelectionId: string, label: string, nextFamilyId?: string) => ({
      ...catalog.selections[0], imageModelSelectionId, label, group: "ComfyUI Local / SDXL", familyId: nextFamilyId, executorKind: "comfy" as const,
      available: true, issues: [], controls: [], defaults: {}, loraOptions, maxLoras: 4,
    });
    const source = makeModel("ims_animagine_clear", "Animagine clear", "family_sdxl");
    const target = makeModel("ims_target_clear", "Target clear", familyId);
    client.getImageGenerationCatalog = async () => ({ ...catalog, selections: [source, target], defaults: { ...catalog.defaults, image_model_selection_id: source.imageModelSelectionId } });
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="Keep prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);
    const modelSelector = await screen.findByRole("combobox", { name: /画像モデル|Image Model/ });
    await user.click(await screen.findByRole("button", { name: "Add LoRA" }));
    await user.click(screen.getByRole("button", { name: "Add characters/hero.safetensors" }));
    await user.click(screen.getByRole("button", { name: "Add styles/ink.safetensors" }));
    await user.click(screen.getByRole("button", { name: "Close" }));
    expect(screen.getAllByRole("spinbutton", { name: /LoRA .* strength/ })).toHaveLength(2);
    await user.selectOptions(modelSelector, target.imageModelSelectionId);
    await waitFor(() => expect(modelSelector).toHaveValue(target.imageModelSelectionId));
    expect(screen.queryAllByRole("spinbutton", { name: /LoRA .* strength/ })).toHaveLength(0);
    expect(screen.getByRole("textbox", { name: /Positive prompt/i })).toHaveValue("Keep prompt");
  });

  it("keeps the browser default selected when its session is unavailable instead of falling back to API", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const legacyCapabilities = await client.getCapabilities();
    client.getCapabilities = async () => ({
      ...legacyCapabilities,
      enabled: false,
      available: false,
      configured: false,
      capabilities: legacyCapabilities.capabilities.map((item) => ({ ...item, enabled: false, configured: false, verification: "unconfigured" })),
    });
    client.getImageGenerationCatalog = async (): Promise<ImageGenerationCatalog> => ({
      selections: [
        { imageModelSelectionId: "ims_browser_chatgpt", label: "ChatGPT Web · Image generation", group: "ChatGPT", transport: "browser", providerFamily: "chatgpt", defaultForProvider: true, available: false, issues: [{ code: "browser_connection_required", message: "Connect browser" }], controls: [{ id: "aspect_ratio", label: "Aspect ratio", type: "select", defaultValue: "1:1", options: [{ value: "1:1", label: "Square" }] }], defaults: { aspect_ratio: "1:1" }, maxReferenceAssets: 3, maxInputAssets: 3, structuredCapabilities: { multiCharacter: false, maxCharacterPrompts: 0, characterPositioning: false, perCharacterNegativePrompt: false, imageToImage: false, inpaintMode: "unsupported", vibeTransfer: false, maxVibes: 0, alphaOutput: false } },
        { imageModelSelectionId: "ims_api_chatgpt", label: "ChatGPT API · GPT Image 2", group: "ChatGPT", transport: "api", providerFamily: "chatgpt", defaultForProvider: false, available: true, issues: [], controls: [], defaults: {}, maxReferenceAssets: 3, maxInputAssets: 4 },
      ],
      engines: [], families: [], models: [], controls: [], defaults: {}, providerDefaults: { chatgpt: "ims_browser_chatgpt" }, preferredProviderFamily: "chatgpt", available: true, issues: [], serverTime: "now",
    });

    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A browser scene" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);

    await waitFor(() => expect(screen.getByRole("combobox", { name: /画像モデル|Image Model/ })).toHaveValue("ims_browser_chatgpt"));
    await user.click(screen.getByRole("button", { name: /画像モデルの説明|Image Modelの説明/ }));
    expect(screen.getByText(/ログイン中のWebセッションを使用|Browser generation uses the signed-in Web session/i)).toBeInTheDocument();
    expect(screen.getAllByText(/Connect browser/i).length).toBeGreaterThan(0);
    expect(screen.queryByRole("combobox", { name: "Image size" })).not.toBeInTheDocument();
    expect(screen.queryByRole("combobox", { name: "Quality" })).not.toBeInTheDocument();
    expect(screen.queryByRole("spinbutton", { name: "Seed" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /generate preview/i })).toBeDisabled();
  });

  it("surfaces a concrete unavailable reason and keeps the option disabled", async () => {
    const client = createFakeImageGenerationApiClient();
    client.getImageGenerationCatalog = async (): Promise<ImageGenerationCatalog> => ({
      selections: [{ imageModelSelectionId: "ims_missing", label: "ComfyUI Local / Missing", group: "ComfyUI Local", available: false, issues: [{ code: "model_missing", message: "Checkpoint is missing from the live inventory.", action: "Refresh ComfyUI" }], controls: [], defaults: {} }],
      engines: [], families: [], models: [], controls: [], defaults: {}, available: false, issues: [], serverTime: "now",
    });
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);
    const selector = await screen.findByRole("combobox", { name: /画像モデル|Image Model/ });
    expect(within(selector).getByRole("option", { name: /Checkpoint is missing/i })).toBeDisabled();
    expect(screen.getAllByText("Checkpoint is missing from the live inventory.").length).toBeGreaterThan(0);
  });

  it("renders server-declared generation controls without adding an identity dropdown", async () => {
    const client = createFakeImageGenerationApiClient();
    client.getImageGenerationCatalog = async () => ({
      selections: [{ imageModelSelectionId: "ims_controls", label: "ComfyUI Local / SDXL — live", group: "ComfyUI Local / SDXL", available: true, issues: [], defaults: { steps: 24 }, controls: [
        { id: "steps", label: "Steps", type: "number", min: 1, max: 80, defaultValue: 24 },
        { id: "checkpoint", label: "Checkpoint", type: "select", options: [{ value: "should-not-render", label: "Should not render" }] },
      ] }], engines: [], families: [], models: [], controls: [], defaults: {}, available: true, issues: [], serverTime: "now",
    });
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);
    expect(await screen.findByRole("spinbutton", { name: "Steps" })).toHaveValue(24);
    expect(screen.queryByRole("combobox", { name: "Checkpoint" })).not.toBeInTheDocument();
  });

  it("uses selected Anima controls once and resolves raw enum defaults to opaque option IDs", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    client.getImageGenerationCatalog = async (): Promise<ImageGenerationCatalog> => ({
      selections: [
        { imageModelSelectionId: "ims_sdxl", label: "SDXL / Illustrious", group: "ComfyUI Local / SDXL", available: true, issues: [], defaults: { cfg: 7 }, controls: [] },
        {
          imageModelSelectionId: "ims_anima_cat_tower",
          label: "Anima Cat Tower v0.1",
          group: "ComfyUI Local / Anima",
          available: true,
          issues: [],
          defaults: { width: 1536, height: 1280, steps: 30, cfg: 4, denoise: 1, sampler_name: "er_sde", scheduler: "simple" },
          controls: [
            { id: "width", label: "Width", type: "number", defaultValue: 1536 },
            { id: "height", label: "Height", type: "number", defaultValue: 1280 },
            { id: "steps", label: "Steps", type: "number", defaultValue: 30 },
            { id: "cfg", label: "Guidance", type: "number", defaultValue: 4 },
            { id: "denoise", label: "Denoise", type: "number", defaultValue: 1 },
            { id: "sampler_name", label: "Sampler", type: "select", defaultValue: "er_sde", options: [{ value: "sam_anima", label: "er_sde" }] },
            { id: "scheduler", label: "Scheduler", type: "select", defaultValue: "simple", options: [{ value: "sch_anima", label: "simple" }] },
          ],
        },
      ],
      // The legacy catalog projection repeats the generic Comfy controls. A
      // model-specific selection must win so Guidance is not rendered twice.
      controls: [
        { id: "width", label: "Width", type: "number", defaultValue: 1024 },
        { id: "height", label: "Height", type: "number", defaultValue: 1024 },
        { id: "steps", label: "Steps", type: "number", defaultValue: 28 },
        { id: "cfg", label: "Guidance", type: "number", defaultValue: 7 },
      ],
      engines: [], families: [], models: [], defaults: { image_model_selection_id: "ims_anima_cat_tower" }, available: true, issues: [], serverTime: "now",
    });
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A cat tower" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);

    expect(await screen.findByRole("spinbutton", { name: "Width" })).toHaveValue(1536);
    expect(screen.getAllByRole("spinbutton", { name: "Width" })).toHaveLength(1);
    expect(screen.getAllByRole("spinbutton", { name: "Height" })).toHaveLength(1);
    expect(screen.getAllByRole("spinbutton", { name: "Steps" })).toHaveLength(1);
    expect(screen.getAllByRole("spinbutton", { name: "Guidance" })).toHaveLength(1);
    expect(screen.getAllByRole("spinbutton", { name: "Denoise" })).toHaveLength(1);
    expect(screen.getByRole("combobox", { name: "Sampler" })).toHaveValue("sam_anima");
    expect(screen.getByRole("combobox", { name: "Scheduler" })).toHaveValue("sch_anima");

    const modelSelector = screen.getByRole("combobox", { name: /画像モデル|Image Model/ });
    await user.selectOptions(modelSelector, "ims_sdxl");
    expect(screen.getByRole("spinbutton", { name: "Guidance" })).toHaveValue(7);
    await user.selectOptions(modelSelector, "ims_anima_cat_tower");
    expect(screen.getByRole("spinbutton", { name: "Guidance" })).toHaveValue(4);
    expect(screen.getByRole("combobox", { name: "Sampler" })).toHaveValue("sam_anima");
  });

  it("enforces the selected Anima reference capacity and removes selected assets accessibly", async () => {
    const user = userEvent.setup();
    render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} assets={assets} prompt="A prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);
    const picker = await screen.findByRole("group", { name: /参照画像|reference images/i });
    await user.selectOptions(screen.getByRole("combobox", { name: /画像モデル|Image Model/ }), "ims_fake_anima");
    await user.click(within(picker).getByRole("button", { name: /select reference reference 1/i }));
    expect(within(picker).getByRole("button", { name: /select reference reference 2/i })).toBeDisabled();
    await user.click(within(picker).getByRole("button", { name: /clear selected reference reference 1/i }));
    expect(within(picker).getByRole("button", { name: /select reference reference 2/i })).not.toBeDisabled();
  });

  it("offers NovelAI normal presets and gates custom Anlas dimensions behind confirmation", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(client, "createGeneration");
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A custom room" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);

    const size = await screen.findByRole("combobox", { name: "Image size" });
    expect(within(size).getByRole("option", { name: /normal.*square/i })).toBeInTheDocument();
    expect(within(size).getByRole("option", { name: /normal.*landscape/i })).toBeInTheDocument();
    expect(within(size).getByRole("option", { name: /normal.*portrait/i })).toBeInTheDocument();
    await user.selectOptions(size, "custom");
    expect(screen.getByRole("checkbox", { name: /consume Anlas/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /generate preview/i })).toBeDisabled();
    await user.clear(screen.getByRole("spinbutton", { name: "Custom width" }));
    await user.type(screen.getByRole("spinbutton", { name: "Custom width" }), "1216");
    await user.clear(screen.getByRole("spinbutton", { name: "Custom height" }));
    await user.type(screen.getByRole("spinbutton", { name: "Custom height" }), "832");
    await user.click(screen.getByRole("checkbox", { name: /consume Anlas/i }));
    expect(screen.getByRole("button", { name: /generate preview/i })).not.toBeDisabled();
    await user.click(screen.getByRole("button", { name: /generate preview/i }));
    expect(createGeneration).toHaveBeenCalledWith(expect.objectContaining({
      sizePresetId: "custom",
      width: 1216,
      height: 832,
      acceptMeteredGeneration: true,
    }));
  });

  it("reports the same safe readiness gate used by the shell Generate action", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const states: Array<{ ready: boolean; reason?: string }> = [];
    render(<ImageGenerationComposer apiClient={client} assets={assets} prompt="A prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} onPrimaryGenerateStateChange={(state) => states.push(state)} />);
    const model = await screen.findByRole("combobox", { name: /画像モデル|Image Model/ });
    await user.selectOptions(model, "ims_fake_novelai_v45_full");
    await user.click(screen.getByRole("button", { name: /select reference reference 1/i }));
    await waitFor(() => expect(states.at(-1)).toEqual(expect.objectContaining({ ready: false, reason: expect.stringMatching(/Anlas/i) })));
    await user.click(screen.getByRole("checkbox", { name: /understand this may consume Anlas/i }));
    await waitFor(() => expect(states.at(-1)).toEqual(expect.objectContaining({ ready: true, reason: undefined })));
  });

  it("gates normal-size NovelAI V4.5 references behind metered consent and resets consent when references change", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const baseCatalog = await client.getImageGenerationCatalog?.();
    if (!baseCatalog) throw new Error("fake catalog unavailable");
    client.getImageGenerationCatalog = async () => ({
      ...baseCatalog,
      selections: baseCatalog.selections.map((item) => item.imageModelSelectionId === "ims_fake_novelai_v45_full" ? { ...item, maxReferenceAssets: 3 } : item),
    });
    const createGeneration = vi.spyOn(client, "createGeneration");
    render(<ImageGenerationComposer apiClient={client} assets={assets} prompt="A reference portrait" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);

    const model = await screen.findByRole("combobox", { name: /画像モデル|Image Model/ });
    await user.selectOptions(model, "ims_fake_novelai_v45_full");
    const picker = await screen.findByRole("group", { name: /キャラクター＋スタイル参照|reference images/i });
    await user.click(within(picker).getByRole("button", { name: /select reference reference 1/i }));

    const consent = await screen.findByRole("checkbox", { name: /consume Anlas/i });
    const generate = screen.getByRole("button", { name: /generate preview/i });
    expect(generate).toBeDisabled();
    expect(createGeneration).not.toHaveBeenCalled();

    await user.click(consent);
    expect(generate).not.toBeDisabled();
    await user.click(generate);
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    // V4.5 precise references travel in imageSemantics.preciseReferences; attachmentRoles stays empty by design.
    expect(createGeneration.mock.calls[0]?.[0]).toEqual(expect.objectContaining({
      sizePresetId: "normal_square",
      acceptMeteredGeneration: true,
      inputAssetIds: [assets[0]!.assetId],
      attachmentRoles: {},
      imageSemantics: expect.objectContaining({ preciseReferences: [expect.objectContaining({ assetId: assets[0]!.assetId })] }),
      generationSettings: expect.objectContaining({ accept_metered_generation: true }),
    }));

    await user.click(within(picker).getByRole("button", { name: /clear selected reference reference 1/i }));
    expect(screen.queryByRole("checkbox", { name: /consume Anlas/i })).not.toBeInTheDocument();
    await user.click(within(picker).getByRole("button", { name: /select reference reference 1/i }));
    const resetConsent = await screen.findByRole("checkbox", { name: /consume Anlas/i });
    expect(resetConsent).not.toBeChecked();
    expect(generate).toBeDisabled();

    await user.selectOptions(model, "ims_fake_novelai_v5_full");
    await waitFor(() => expect(screen.getByRole("checkbox", { name: /consume Anlas/i })).not.toBeChecked());
    expect(generate).toBeDisabled();
  });

  it("rehydrates Project Image semantic state and drops the previous reference/consent at a document boundary", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(client, "createGeneration");
    const states: Array<{ ready: boolean; artifactId?: string; revisionId?: string; revisionChecksum?: string }> = [];
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const artifactA: CreationArtifact = {
      ...projectImageArtifact,
      id: "pdr_project_boundary_a",
      prompt: "Project prompt A",
      references: [{ reference_id: assets[0]!.assetId, checksum: assets[0]!.checksum, role: "reference", source_type: "asset" }],
      settings: { image_model_selection_id: "ims_fake_novelai_v45_full", size_preset_id: "normal_square" },
    };
    const artifactB: CreationArtifact = {
      ...projectImageArtifact,
      id: "pdr_project_boundary_b",
      prompt: "Project prompt B",
      references: [{ reference_id: assets[1]!.assetId, checksum: assets[1]!.checksum, role: "reference", source_type: "asset" }],
      settings: { image_model_selection_id: "ims_fake_novelai_v45_full", size_preset_id: "normal_square" },
    };
    const baseProps = { apiClient: client, assets, setPrompt: vi.fn(), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), primaryGenerateRef, onPrimaryGenerateStateChange: (state: typeof states[number]) => states.push(state) };
    const view = render(<ImageGenerationComposer {...baseProps} activeCreationArtifact={artifactA} prompt={artifactA.prompt!} />);
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive prompt" })).toHaveValue("Project prompt A"));
    await waitFor(() => expect(screen.getByRole("combobox", { name: /画像モデル|Image Model/ })).toHaveValue("ims_fake_novelai_v45_full"));
    const consent = await screen.findByRole("checkbox", { name: /consume Anlas/i });
    await user.click(consent);
    await waitFor(() => expect(states.at(-1)).toEqual(expect.objectContaining({ ready: true, artifactId: artifactA.id, revisionId: artifactA.revisionId, revisionChecksum: artifactA.revisionChecksum })));

    view.rerender(<ImageGenerationComposer {...baseProps} activeCreationArtifact={artifactB} prompt={artifactB.prompt!} />);
    // The old positive state is not a match for the new document while its
    // semantic fields are being hydrated.
    await waitFor(() => expect(states.some((state) => state.artifactId === artifactB.id && state.ready === false)).toBe(true));
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive prompt" })).toHaveValue("Project prompt B"));
    await waitFor(() => expect(screen.getByRole("combobox", { name: /画像モデル|Image Model/ })).toHaveValue("ims_fake_novelai_v45_full"));
    const nextConsent = await screen.findByRole("checkbox", { name: /consume Anlas/i });
    expect(nextConsent).not.toBeChecked();
    expect(screen.getByRole("button", { name: /generate preview/i })).toBeDisabled();
    await user.click(nextConsent);
    await user.click(screen.getByRole("button", { name: /generate preview/i }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(createGeneration.mock.calls[0]?.[0]).toEqual(expect.objectContaining({ prompt: "Project prompt B", inputAssetIds: [assets[1]!.assetId] }));
    expect(createGeneration.mock.calls[0]?.[0].inputAssetIds).not.toContain(assets[0]!.assetId);
  });

  it("invalidates Project readiness when only the current revision changes", async () => {
    const client = createFakeImageGenerationApiClient();
    const states: Array<{ ready: boolean; artifactId?: string; revisionId?: string; revisionChecksum?: string }> = [];
    const artifactA = { ...projectImageArtifact, id: "pdr_same_project_revision", prompt: "Revision A" };
    const artifactB = { ...artifactA, revisionId: "prv_same_project_revision_b", revisionChecksum: "b".repeat(64), revision: 2, prompt: "Revision B" };
    const baseProps = { apiClient: client, assets: [], setPrompt: vi.fn(), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), onPrimaryGenerateStateChange: (state: typeof states[number]) => states.push(state) };
    const view = render(<ImageGenerationComposer {...baseProps} activeCreationArtifact={artifactA} prompt={artifactA.prompt!} />);
    await waitFor(() => expect(states.at(-1)).toEqual(expect.objectContaining({ artifactId: artifactA.id, revisionId: artifactA.revisionId, revisionChecksum: artifactA.revisionChecksum })));
    view.rerender(<ImageGenerationComposer {...baseProps} activeCreationArtifact={artifactB} prompt={artifactB.prompt!} />);
    await waitFor(() => expect(states.some((state) => state.artifactId === artifactB.id && state.revisionId === artifactB.revisionId && state.revisionChecksum === artifactB.revisionChecksum && state.ready === false)).toBe(true));
  });

  it("keeps source-asset lineage out of the generic reference picker and request", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(client, "createGeneration");
    const states: ImageCurrentCreationState[] = [];
    const artifact: CreationArtifact = {
      ...projectImageArtifact,
      id: "pdr_source_asset_lineage",
      prompt: "Preserve the source image",
      references: [
        { reference_id: assets[0]!.assetId, checksum: assets[0]!.checksum, role: "source_asset", source_type: "asset" },
        { reference_id: assets[1]!.assetId, checksum: assets[1]!.checksum, role: "reference", source_type: "asset" },
      ],
      settings: { image_model_selection_id: "ims_fake_novelai_v45_full", size_preset_id: "normal_square" },
    };
    render(<ImageGenerationComposer apiClient={client} assets={assets} prompt={artifact.prompt!} setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} activeCreationArtifact={artifact} onCurrentCreationStateChange={(state) => states.push(state)} />);
    const picker = await screen.findByRole("group", { name: /参照画像|reference images/i });
    await waitFor(() => expect(within(picker).getByRole("button", { name: /clear selected reference reference 2/i })).toBeInTheDocument());
    expect(within(picker).getByRole("button", { name: /select reference reference 1/i })).toBeInTheDocument();
    await waitFor(() => expect(states.at(-1)?.references).toEqual(expect.arrayContaining([
      expect.objectContaining({ reference_id: assets[0]!.assetId, role: "source_asset" }),
      expect.objectContaining({ reference_id: assets[1]!.assetId, role: "reference" }),
    ])));
    const consent = await screen.findByRole("checkbox", { name: /consume Anlas/i });
    await user.click(consent);
    await user.click(screen.getByRole("button", { name: /generate preview/i }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(createGeneration.mock.calls[0]?.[0].inputAssetIds).toEqual([assets[1]!.assetId]);
    // V4.5 precise references are carried in imageSemantics; attachmentRoles is empty by design.
    expect(createGeneration.mock.calls[0]?.[0].attachmentRoles).toEqual({});
    expect(createGeneration.mock.calls[0]?.[0].imageSemantics?.preciseReferences).toEqual([expect.objectContaining({ assetId: assets[1]!.assetId })]);
  });

  it("keeps instruction separate from editable positive/negative fields and sends the prompt pair", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(client, "createGeneration");
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A quiet room" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);
    await user.clear(screen.getByRole("textbox", { name: "Positive prompt" }));
    await user.type(screen.getByRole("textbox", { name: "Positive prompt" }), "sunlit studio");
    await user.type(screen.getByRole("textbox", { name: "Negative prompt" }), "blurry");
    expect(screen.getByRole("textbox", { name: "Prompt" })).toHaveValue("A quiet room");
    await user.click(screen.getByRole("button", { name: /generate preview/i }));
    expect(createGeneration).toHaveBeenCalledWith(expect.objectContaining({
      prompt: "sunlit studio",
      negativePrompt: "blurry",
      acceptMeteredGeneration: false,
      generationSettings: expect.objectContaining({ accept_metered_generation: false }),
    }));
  });

  it("keeps the Assistant instruction independent from the editable final prompt", async () => {
    const user = userEvent.setup();
    render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} assets={[]} prompt="A quiet room" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);
    const instruction = screen.getByRole("textbox", { name: "Prompt" });
    const positive = screen.getByRole("textbox", { name: "Positive prompt" });
    await user.clear(instruction);
    await user.type(instruction, "brief direction");
    expect(positive).toHaveValue("A quiet room");
    await user.clear(positive);
    await user.type(positive, "explicit override");
    await user.clear(instruction);
    await user.type(instruction, "new brief");
    expect(positive).toHaveValue("explicit override");
  });

  it("uploads only image drops, fails closed for incompatible files, and supports remove/replace", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const composer = render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);
    // Use a model whose default purpose (Base/img2img) is valid; ims_fake_anima has no valid purpose without Tagger/Vision or material.
    await user.selectOptions(await screen.findByRole("combobox", { name: /画像モデル|Image Model/ }), "ims_fake_novelai_v5_full");
    const dropzone = await screen.findByRole("button", { name: "Drop or paste image attachment" });
    const image = new File([new Uint8Array([1, 2, 3])], "first.png", { type: "image/png" });
    fireEvent.drop(dropzone, { dataTransfer: { files: [image], types: ["Files"] } });
    await confirmDefaultInputPurpose(user);
    await waitFor(() => expect(screen.getByText("first.png", { exact: true })).toBeInTheDocument());
    expect(screen.getByRole("button", { name: /remove inline image first\.png|画像を削除 first\.png/i })).toBeInTheDocument();
    const replacement = new File([new Uint8Array([4, 5])], "replacement.jpg", { type: "image/jpeg" });
    const replaceInput = composer.container.querySelector('input[aria-label="Replace inline image first.png"]') as HTMLInputElement;
    fireEvent.change(replaceInput, { target: { files: [replacement] } });
    await waitFor(() => expect(screen.getByText("replacement.jpg", { exact: true })).toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: /remove inline image replacement\.jpg/i }));
    expect(screen.queryByText(/replacement\.jpg/)).not.toBeInTheDocument();
    fireEvent.drop(dropzone, { dataTransfer: { files: [new File(["x"], "bad.txt", { type: "text/plain" })], types: ["Files"] } });
    expect(await screen.findByRole("alert")).toHaveTextContent(/only image attachments|画像ファイルのみ添付できます/i);
  });

  it("defaults a dropped image to Base/img2img when the selected model supports it", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(client, "createGeneration");
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A base prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} consolidatedPrimary />);
    await user.selectOptions(await screen.findByRole("combobox", { name: /画像モデル|Image Model/ }), "ims_fake_novelai_v5_full");
    const image = new File([new Uint8Array([1, 2, 3])], "base.png", { type: "image/png" });
    fireEvent.drop(screen.getByRole("region", { name: "Image generation" }), { dataTransfer: { files: [image], types: ["Files"] } });
    await confirmDefaultInputPurpose(user);
    await screen.findByText("base.png", { exact: true });
    // V5 now exposes both Base and Precise Reference. Base remains the default.
    expect(screen.getByRole("combobox", { name: "Image role for base.png" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    const request = createGeneration.mock.calls[0]?.[0];
    expect(request?.inputAssetIds).toEqual([]);
    expect(request?.attachmentRoles).toEqual({});
    expect(request?.imageSemantics?.imageToImage?.assetId).toMatch(/^ast_fake_upload_/);
  });

  it("uses the Assistant brief as the executable prompt fallback when no final prompt is entered", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(client, "createGeneration");
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} consolidatedPrimary />);
    const instruction = await screen.findByRole("textbox", { name: "Prompt" });
    await user.type(instruction, "A quiet paper boat at golden hour");
    await user.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(createGeneration.mock.calls[0]?.[0].prompt).toBe("A quiet paper boat at golden hour");
  });

  it("素材 binding を保存後の revision から復元し Generate と Optimize に渡す", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const generate = vi.spyOn(imageClient, "createGeneration");
    const variationClient = createFakeVariationProgramApiClient();
    const component = await variationClient.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "characters/test/mina", label: "ミナ", templateSource: "1girl", negativeTemplateSource: "", defaultCategory: "positive" });
    const getComponent = vi.spyOn(variationClient, "getComponent");
    variationClient.searchMentions = vi.fn().mockResolvedValue([{ componentId: component.componentId, latestRevisionId: component.latestRevisionId, checksum: component.latestRevision!.checksum, handle: "ミナ", label: "ミナ", materialCategory: "character" }]);
    const binding = { handle: "ミナ", component_id: component.componentId, component_revision_id: component.latestRevisionId, checksum: component.latestRevision!.checksum };
    const onOptimize = vi.fn().mockResolvedValue(undefined);
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    let view: ReturnType<typeof render> | undefined;
    const save = vi.fn(async (current: CreationArtifact, nextPrompt: string, state?: ImageCurrentCreationState) => {
      const updated = { ...current, prompt: nextPrompt, negative: state?.negative ?? current.negative, references: state?.references ?? current.references, settings: state?.settings ?? current.settings, revisionId: "prv_project_image_2", revisionChecksum: "b".repeat(64), revision: 2 };
      const receipt = { artifactId: updated.id, previousRevisionId: current.revisionId, previousRevisionChecksum: current.revisionChecksum, nextRevisionId: updated.revisionId, nextRevisionChecksum: updated.revisionChecksum, expectedRestoreEpoch: 2, expectedRestoreKey: `${updated.id}:${updated.revisionId}:${updated.revisionChecksum}:2` };
      window.setTimeout(() => view?.rerender(<ImageGenerationComposer apiClient={imageClient} variationProgramApiClient={variationClient} assets={[]} prompt={nextPrompt} setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} promptAssistant={{ onOptimize }} activeCreationArtifact={updated} creationArtifactRestoreEpoch={2} creationArtifactSaveTransition={receipt} onCreationArtifactSave={save} primaryGenerateRef={primaryGenerateRef} mediaFirst />), 0);
      return updated;
    });
    view = render(<ImageGenerationComposer apiClient={imageClient} variationProgramApiClient={variationClient} assets={[]} prompt="Original prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} promptAssistant={{ onOptimize }} activeCreationArtifact={projectImageArtifact} creationArtifactRestoreEpoch={1} onCreationArtifactSave={save} primaryGenerateRef={primaryGenerateRef} mediaFirst />);
    const positive = await screen.findByRole("textbox", { name: "Positive Prompt" });
    await user.clear(positive);
    await user.type(positive, "@ミ");
    await user.click(await screen.findByRole("option", { name: /ミナ/ }));
    await act(async () => { primaryGenerateRef.current?.(); });
    await waitFor(() => expect(save).toHaveBeenCalled());
    expect(save.mock.calls[0][2]?.settings?.material_bindings).toEqual([binding]);
    await waitFor(() => expect(generate).toHaveBeenCalledTimes(1));
    expect(generate.mock.calls[0][0].materialBindings).toEqual([binding]);
    await waitFor(() => expect(getComponent.mock.calls.length).toBeGreaterThanOrEqual(2));
    await user.click(screen.getAllByRole("button", { name: "Optimize prompt" })[0]);
    await waitFor(() => expect(onOptimize).toHaveBeenCalledWith(expect.objectContaining({ materialBindings: [binding] })));
  });

  it("直接生成で素材 binding と編集文面を送る", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const variationClient = createFakeVariationProgramApiClient();
    const component = await variationClient.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "characters/test/mina", label: "ミナ", templateSource: "1girl, solo", negativeTemplateSource: "blurry, extra fingers", defaultCategory: "positive" });
    variationClient.searchMentions = vi.fn().mockResolvedValue([{ componentId: component.componentId, latestRevisionId: component.latestRevisionId, checksum: component.latestRevision!.checksum, handle: "ミナ", label: "ミナ", materialCategory: "character" }]);
    const onOptimize = vi.fn().mockResolvedValue({ positive: "optimized", negative: "" });
    const primaryGenerateRef = { current: undefined as (() => void) | undefined };
    render(<ImageGenerationComposer apiClient={imageClient} variationProgramApiClient={variationClient} assets={[]} prompt="" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} promptAssistant={{ onOptimize }} primaryGenerateRef={primaryGenerateRef} mediaFirst />);
    const positive = await screen.findByRole("textbox", { name: "Positive Prompt" });
    await user.type(positive, "@ミ");
    await user.click(await screen.findByRole("option", { name: /ミナ/ }));
    await waitFor(() => expect(variationClient.getComponent).toBeDefined());
    await user.type(positive, "dance @artist @ミナ");
    await waitFor(() => expect(screen.getByText(/Character 1: ミナ/)).toBeInTheDocument());
    await act(async () => { primaryGenerateRef.current?.(); });
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    const request = createGeneration.mock.calls[0][0];
    expect(request.prompt).toBe("@ミナ dance @artist @ミナ");
    expect(request.materialBindings).toEqual([expect.objectContaining({ handle: "ミナ", component_id: component.componentId, component_revision_id: component.latestRevisionId, checksum: component.latestRevision!.checksum })]);
    expect(positive).toHaveValue("@ミナ dance @artist @ミナ");
    await user.click(screen.getAllByRole("button", { name: "Optimize prompt" })[0]);
    await waitFor(() => expect(onOptimize).toHaveBeenCalledWith(expect.objectContaining({ positive: "@ミナ dance @artist @ミナ" })));
  });

  it("updates the final prompt directly after a successful Assistant turn", async () => {
    const user = userEvent.setup();
    const setPrompt = vi.fn();
    const assistant: ImagePromptAssistant = {
      modelLabel: "Model planner",
      onOptimize: () => ({ positive: "optimized light", negative: "optimized blur", modelLabel: "Model planner" }),
    };
    render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} assets={[]} prompt="A prompt" setPrompt={setPrompt} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} promptAssistant={assistant} />);
    await user.click(screen.getByRole("button", { name: "Optimize prompt" }));
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive prompt" })).toHaveValue("optimized light"));
    expect(screen.getByRole("textbox", { name: "Negative prompt" })).toHaveValue("optimized blur");
    expect(setPrompt).toHaveBeenCalledWith("optimized light");
    expect(screen.queryByRole("button", { name: /Apply|Discard|Propose/i })).not.toBeInTheDocument();
  });

  it("offers Kaloscope style for MOSS and applies the plan by switching models", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const catalog = await client.getImageGenerationCatalog!();
    const base = catalog.selections[0];
    const moss = { ...base, imageModelSelectionId: "ims_moss_sft", label: "MOSS SFT", workflowKey: "builtin_moss_sft", available: true, issues: [], maxReferenceAssets: 1 };
    const kaloscope = {
      ...base, imageModelSelectionId: "ims_kaloscope_style", label: "Kaloscope Reference Style Only",
      workflowKey: "builtin_moss_kaloscope_reference", available: true, issues: [], maxInputAssets: 1, maxReferenceAssets: 1,
      supportedAttachmentRoles: ["reference"],
      controls: [{ id: "style_strength", label: "Style strength", type: "number" as const, min: 0, max: 1, step: 0.05, defaultValue: 1 }],
      defaults: { style_strength: 1 },
    };
    client.getImageGenerationCatalog = async () => ({ ...catalog, selections: [moss, kaloscope], defaults: { ...catalog.defaults, image_model_selection_id: moss.imageModelSelectionId } });
    const onOptimize = vi.fn().mockResolvedValue({ positive: "optimized", negative: "", referencePlan: [{ handle: "Style", componentId: "vpc_style", componentRevisionId: "vpcr_style", assetId: "ast_image_1", mode: "kaloscope_style", strength: 0.6 }] });
    render(<ImageGenerationComposer apiClient={client} assets={assets} prompt="A prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} promptAssistant={{ onOptimize }} />);
    await user.selectOptions(await screen.findByRole("combobox", { name: /画像モデル|Image Model/ }), moss.imageModelSelectionId);
    await user.click(await screen.findByRole("button", { name: "Select reference Reference 2" }));
    await user.click(screen.getByRole("button", { name: "Optimize prompt" }));
    await waitFor(() => expect(onOptimize).toHaveBeenCalledWith(expect.objectContaining({ activeReferenceModes: expect.arrayContaining(["kaloscope_style"]) })));
    const plan = await screen.findByRole("region", { name: "参照計画" });
    await user.click(within(plan).getByRole("button", { name: "参照画像に適用" }));
    await waitFor(() => expect(screen.getByRole("combobox", { name: /画像モデル|Image Model/ })).toHaveValue(kaloscope.imageModelSelectionId));
    await waitFor(() => expect(screen.getByRole("spinbutton", { name: "Style strength" })).toHaveValue(0.6));
    expect(await screen.findByRole("button", { name: "Remove from references Reference 1" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Select reference Reference 2" })).toBeInTheDocument();
  });

  it("pins mentions in the Assistant instruction and applies its reference plan only on request", async () => {
    const user = userEvent.setup();
    const variationClient = createFakeVariationProgramApiClient();
    variationClient.searchMentions = vi.fn().mockResolvedValue([{ componentId: "vpc_test", latestRevisionId: "vpcr_test", checksum: "a".repeat(64), handle: "Alice", label: "Alice", materialCategory: "style", primaryAssetId: "ast_image_1" }]);
    const onOptimize = vi.fn().mockResolvedValue({ positive: "optimized", negative: "", referencePlan: [{ handle: "Alice", componentId: "vpc_test", componentRevisionId: "vpcr_test", assetId: "ast_image_1", mode: "nai_precise_reference", strength: 0.6 }] });
    render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} variationProgramApiClient={variationClient} assets={assets} prompt="" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} promptAssistant={{ onOptimize }} />);
    await user.selectOptions(await screen.findByRole("combobox", { name: /画像モデル|Image Model/ }), "ims_fake_novelai_v45_full");
    await user.type(screen.getByRole("textbox", { name: "Prompt" }), "@Ali");
    await user.click(await screen.findByRole("option", { name: /Alice/ }));
    await user.click(screen.getByRole("button", { name: "Optimize prompt" }));
    await waitFor(() => expect(onOptimize).toHaveBeenCalledWith(expect.objectContaining({ materialBindings: [expect.objectContaining({ handle: "Alice", component_id: "vpc_test" })], activeReferenceModes: expect.arrayContaining(["nai_precise_reference"]) })));
    const plan = await screen.findByRole("region", { name: "参照計画" });
    expect(within(plan).getByText(/Alice.*0.6/)).toBeInTheDocument();
    await user.click(within(plan).getByRole("button", { name: "参照画像に適用" }));
    expect(await screen.findByDisplayValue("0.6")).toBeInTheDocument();
  });

  it.each([[true, "novelai"], [false, undefined]])("Project設定=%sのときPrompt LLMへ選択モデルのProfile IDを渡す", async (enabled, expected) => {
    const user = userEvent.setup();
    const variationClient = createFakeVariationProgramApiClient();
    variationClient.getProjectSettings = vi.fn().mockResolvedValue({ promptProfileRulesEnabled: enabled });
    variationClient.putProjectSettings = vi.fn();
    const onOptimize = vi.fn(() => ({ positive: "optimized", negative: "", modelLabel: "Model planner" }));
    render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} variationProgramApiClient={variationClient} assets={[]} prompt="A prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} promptAssistant={{ modelLabel: "Model planner", onOptimize }} />);
    await user.selectOptions(await screen.findByRole("combobox", { name: /画像モデル|Image Model/ }), "ims_fake_novelai_v5_full");
    const rules = screen.getByRole("checkbox", { name: "モデル系統別のプロンプト規則を適用" });
    await waitFor(() => expect(rules).not.toBeDisabled());
    expect((rules as HTMLInputElement).checked).toBe(enabled);
    await user.click(screen.getByRole("button", { name: "Optimize prompt" }));
    await waitFor(() => expect(onOptimize).toHaveBeenCalledTimes(1));
    const call = (onOptimize.mock.calls[0] as unknown[])[0] as { imageModelSelectionId?: string; targetPromptProfileId?: string };
    expect(call.imageModelSelectionId).toBe("ims_fake_novelai_v5_full");
    expect(call.targetPromptProfileId).toBe(expected);
  });

  it("removes V4.5-only Vibe Transfer state before a V5 request", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(client, "createGeneration");
    render(<ImageGenerationComposer apiClient={client} assets={assets} prompt="A two-person portrait" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);

    const modelSelector = await screen.findByRole("combobox", { name: /画像モデル|Image Model/ });
    await user.selectOptions(modelSelector, "ims_fake_novelai_v45_full");
    const v45Vibes = await screen.findByRole("region", { name: "Vibe Transfer" });
    await user.click(within(v45Vibes).getByRole("button", { name: "Add vibe" }));
    expect(within(v45Vibes).getByText("Vibe 1")).toBeInTheDocument();

    await user.selectOptions(modelSelector, "ims_fake_novelai_v5_full");
    await waitFor(() => expect(screen.queryByRole("region", { name: "Vibe Transfer" })).not.toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: /generate preview/i }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalled());

    const request = createGeneration.mock.calls.at(-1)?.[0];
    expect(request).toEqual(expect.objectContaining({
      imageModelSelectionId: "ims_fake_novelai_v5_full",
      imageSemantics: expect.objectContaining({ vibes: [] }),
    }));
    expect(request?.imageSemantics?.vibes).toEqual([]);
    expect(JSON.stringify(request)).not.toMatch(/provider|executor|workflow|path/i);
  });

  it("keeps pre-existing free-text Positive separate while default fields hydrate from the active preset", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(client, "createGeneration");
    const presetClient: PresetApiClient = {
      list: vi.fn(async () => ({ items: [preset], total: 1 })),
      create: vi.fn(), get: vi.fn(), patch: vi.fn(), remove: vi.fn(),
      resolve: vi.fn(async (stack) => ({ prompt: { positive: "editorial portrait", negative: "blurry" }, imageSettings: { size_preset_id: "normal_portrait" }, generationSettings: { seed: 17 }, attachments: [], modelId: null, modelFamily: null, metadata: {}, layers: stack.presetIds, checksum: "d".repeat(64) })),
    };
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} activePresetIds={[preset.presetId]} presetItems={[preset]} presetApiClient={presetClient} onPresetStackChange={vi.fn()} />);
    await waitFor(() => expect(screen.getByText("Applied 1 generation preset.")).toBeInTheDocument());

    // Existing user text is a distinct layer even though it was present at
    // mount time and therefore was never marked "dirty".
    expect(screen.getByRole("textbox", { name: "Positive prompt" })).toHaveValue("A prompt");

    // Negative started at its explicit default/empty value, so the accepted
    // Preset hydration contract may populate it.
    expect(screen.getByRole("textbox", { name: "Negative prompt" })).toHaveValue("blurry");
    expect(presetClient.resolve).toHaveBeenCalledWith({ presetIds: [preset.presetId] });

    await user.click(screen.getByRole("button", { name: /generate preview/i }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(createGeneration).toHaveBeenCalledWith(expect.objectContaining({
      prompt: "A prompt",
      negativePrompt: "blurry",
      presetIds: [preset.presetId],
    }));
  });

  it("does not carry an old same-family LoRA stack into a Preset-selected model transition", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const catalog = await client.getImageGenerationCatalog!();
    const loraOptions = [
      { adapterId: "wad_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", label: "characters/hero.safetensors" },
      { adapterId: "wad_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", label: "styles/ink.safetensors" },
    ];
    const modelA = { ...catalog.selections[0], imageModelSelectionId: "ims_preset_source_a", label: "Animagine A", group: "ComfyUI Local / SDXL", familyId: "family_sdxl", familyLabel: "SDXL", executorKind: "comfy" as const, controls: [], defaults: {}, loraOptions, maxLoras: 4 };
    const modelB = { ...catalog.selections[0], imageModelSelectionId: "ims_preset_target_b", label: "bluePencil B", group: "ComfyUI Local / SDXL", familyId: "family_sdxl", familyLabel: "SDXL", executorKind: "comfy" as const, controls: [], defaults: {}, loraOptions, maxLoras: 4 };
    client.getImageGenerationCatalog = async () => ({ ...catalog, selections: [modelA, modelB], defaults: { ...catalog.defaults, image_model_selection_id: modelA.imageModelSelectionId } });
    const presetId = "pst_family_transition_12345678";
    const familyPreset: PresetRevision = { ...preset, presetId, revisionId: "psr_family_transition_12345678", name: "Same family target", modelId: modelB.imageModelSelectionId, modelFamily: "family_sdxl", generationSettings: { seed: 22 }, imageSettings: {}, metadata: {} };
    const presetClient: PresetApiClient = {
      list: vi.fn(async () => ({ items: [familyPreset], total: 1 })),
      create: vi.fn(), get: vi.fn(), patch: vi.fn(), remove: vi.fn(),
      resolve: vi.fn(async (stack) => ({ prompt: { positive: "Preset contribution", negative: "preset negative" }, imageSettings: {}, generationSettings: { seed: 22 }, attachments: [], modelId: modelB.imageModelSelectionId, modelFamily: "family_sdxl", metadata: {}, layers: stack.presetIds, checksum: "f".repeat(64) })),
    };
    const baseProps = { apiClient: client, assets: [], prompt: "Keep free prompt", setPrompt: vi.fn(), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), presetItems: [familyPreset], presetApiClient: presetClient, onPresetStackChange: vi.fn() };
    const view = render(<ImageGenerationComposer {...baseProps} activePresetIds={[]} />);
    const modelSelector = await screen.findByRole("combobox", { name: /画像モデル|Image Model/ });
    await user.click(await screen.findByRole("button", { name: "Add LoRA" }));
    await user.click(screen.getByRole("button", { name: "Add characters/hero.safetensors" }));
    await user.click(screen.getByRole("button", { name: "Add styles/ink.safetensors" }));
    await user.click(screen.getByRole("button", { name: "Close" }));
    const strengths = screen.getAllByRole("spinbutton", { name: /LoRA .* strength/ });
    await user.clear(strengths[0]); await user.type(strengths[0], "0.65");
    await user.clear(strengths[1]); await user.type(strengths[1], "0.85");
    await waitFor(() => expect(screen.getAllByRole("spinbutton", { name: /LoRA .* strength/ })).toHaveLength(2));
    view.rerender(<ImageGenerationComposer {...baseProps} activePresetIds={[presetId]} />);
    await waitFor(() => expect(screen.getByText("Applied 1 generation preset.")).toBeInTheDocument());
    await waitFor(() => expect(modelSelector).toHaveValue(modelB.imageModelSelectionId));
    expect(screen.queryAllByRole("spinbutton", { name: /LoRA .* strength/ })).toHaveLength(0);
    expect(screen.getByRole("textbox", { name: /Positive prompt/i })).toHaveValue("Keep free prompt");
    expect(presetClient.resolve).toHaveBeenCalledWith({ presetIds: [presetId] });
  });

  it("allows a resolved preset contribution to back an explicitly empty Positive without rewriting the textarea", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(client, "createGeneration");
    const presetClient: PresetApiClient = {
      list: vi.fn(async () => ({ items: [preset], total: 1 })),
      create: vi.fn(), get: vi.fn(), patch: vi.fn(), remove: vi.fn(),
      resolve: vi.fn(async (stack) => ({
        prompt: { positive: "editorial portrait", negative: "blurry" },
        imageSettings: {},
        generationSettings: {},
        attachments: [],
        modelId: null,
        modelFamily: null,
        metadata: {},
        layers: stack.presetIds,
        checksum: "f".repeat(64),
      })),
    };

    render(
      <ImageGenerationComposer
        apiClient={client}
        assets={[]}
        prompt=""
        setPrompt={vi.fn()}
        onJobCreated={vi.fn()}
        onOpenLibrary={vi.fn()}
        activePresetIds={[preset.presetId]}
        presetItems={[preset]}
        presetApiClient={presetClient}
        onPresetStackChange={vi.fn()}
      />,
    );

    await waitFor(() => expect(screen.getByText("Applied 1 generation preset.")).toBeInTheDocument());
    expect(screen.getByRole("textbox", { name: "Positive prompt" })).toHaveValue("");

    const generate = screen.getByRole("button", { name: /generate preview/i });
    expect(generate).not.toBeDisabled();
    await user.click(generate);

    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(createGeneration).toHaveBeenCalledWith(expect.objectContaining({
      prompt: "",
      presetIds: [preset.presetId],
    }));
  });

  it("keeps an explicit prompt override when a preset is added later", async () => {
    const user = userEvent.setup();
    const presetClient: PresetApiClient = {
      list: vi.fn(async () => ({ items: [preset], total: 1 })),
      create: vi.fn(), get: vi.fn(), patch: vi.fn(), remove: vi.fn(),
      resolve: vi.fn(async (stack) => ({ prompt: { positive: "preset prompt", negative: "preset negative" }, imageSettings: {}, generationSettings: { seed: 17 }, attachments: [], modelId: null, modelFamily: null, metadata: {}, layers: stack.presetIds, checksum: "e".repeat(64) })),
    };
    const props = { apiClient: createFakeImageGenerationApiClient(), assets: [], prompt: "A prompt", setPrompt: vi.fn(), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), presetItems: [preset], presetApiClient: presetClient, onPresetStackChange: vi.fn() };
    const { rerender } = render(<ImageGenerationComposer {...props} activePresetIds={[]} />);
    const positive = await screen.findByRole("textbox", { name: "Positive prompt" });
    await user.clear(positive);
    await user.type(positive, "manual override");
    rerender(<ImageGenerationComposer {...props} activePresetIds={[preset.presetId]} />);
    await waitFor(() => expect(screen.getByText("Applied 1 generation preset.")).toBeInTheDocument());
    expect(screen.getByRole("textbox", { name: "Positive prompt" })).toHaveValue("manual override");
  });

  it("saves the visible Create draft as semantic preset data", async () => {
    const user = userEvent.setup();
    const save = vi.fn<(payload: SaveAsPresetPayload) => Promise<void>>(async () => undefined);
    render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} assets={[]} prompt="A room" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} onSaveAsPreset={save} />);
    await user.click(await screen.findByRole("button", { name: /プリセットとして保存|Save as preset/ }));
    await user.type(screen.getByRole("textbox", { name: /^(名前|Name)$/ }), "Room preset");
    await user.click(screen.getByRole("button", { name: /^(保存|Save preset)$/ }));
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    expect(save.mock.calls[0][0]).toEqual(expect.objectContaining({ name: "Room preset", prompt: expect.objectContaining({ positive: "A room" }), metadata: expect.objectContaining({ source: "create", catalog_recommendation_switches: expect.any(Object) }) }));
  });

  it("keeps image save settings separate from provider quality and sends them through Generate and Preset", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(client, "createGeneration");
    const save = vi.fn<(payload: SaveAsPresetPayload) => Promise<void>>(async () => undefined);
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A room" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} onSaveAsPreset={save} />);
    const format = await screen.findByRole("combobox", { name: "Image save format" });
    await user.selectOptions(format, "jpeg");
    const quality = screen.getByRole("spinbutton", { name: "JPEG quality" });
    fireEvent.change(quality, { target: { value: "72" } });
    expect(screen.getByRole("note")).toHaveTextContent(/does not preserve alpha|JPEGは透過を保持せず/i);
    await user.click(screen.getByRole("button", { name: /generate preview/i }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(createGeneration.mock.calls[0]?.[0]).toMatchObject({ imageSave: { format: "jpeg", quality: 72, jpegBackground: "#ffffff" } });
    expect(createGeneration.mock.calls[0]?.[0].generationSettings).not.toHaveProperty("quality", 72);
    await user.click(screen.getByRole("button", { name: /プリセットとして保存|Save as preset/ }));
    await user.type(screen.getByRole("textbox", { name: /^(名前|Name)$/ }), "JPEG room");
    await user.click(screen.getByRole("button", { name: /^(保存|Save preset)$/ }));
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    expect(save.mock.calls[0]?.[0].imageSettings).toMatchObject({ image_save: { format: "jpeg", quality: 72, jpeg_background: "#ffffff" } });
  });

  it("uses WebP quality 85 by default, keeps explicit overrides, and persists the profile", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(client, "createGeneration");
    const savePreset = vi.fn<(payload: SaveAsPresetPayload) => Promise<void>>(async () => undefined);
    const states: ImageCurrentCreationState[] = [];
    const view = render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A room" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} onSaveAsPreset={savePreset} onCurrentCreationStateChange={(state) => states.push(state)} />);

    const format = await screen.findByRole("combobox", { name: "Image save format" });
    await user.selectOptions(format, "webp");
    const quality = screen.getByRole("spinbutton", { name: "WebP quality" });
    expect(quality).toHaveValue(85);
    expect(screen.queryByLabelText("JPEG background color")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /WebPの説明/ }));
    expect(screen.getByText(/WebPは品質100でも非可逆です。.*元より大きく|WebP is lossy, including at quality 100.*larger than the source/i)).toBeInTheDocument();

    fireEvent.change(quality, { target: { value: "88" } });
    await user.selectOptions(format, "jpeg");
    expect(screen.getByRole("spinbutton", { name: "JPEG quality" })).toHaveValue(88);
    expect(screen.getByLabelText("JPEG background color")).toBeInTheDocument();
    await user.selectOptions(format, "webp");
    expect(screen.getByRole("spinbutton", { name: "WebP quality" })).toHaveValue(88);
    expect(screen.queryByLabelText("JPEG background color")).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /generate preview/i }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(createGeneration.mock.calls[0]?.[0]).toMatchObject({ imageSave: { format: "webp", quality: 88, jpegBackground: "#ffffff" } });

    await user.click(screen.getByRole("button", { name: /プリセットとして保存|Save as preset/ }));
    await user.type(screen.getByRole("textbox", { name: /^(名前|Name)$/ }), "WebP room");
    await user.click(screen.getByRole("button", { name: /^(保存|Save preset)$/ }));
    await waitFor(() => expect(savePreset).toHaveBeenCalledTimes(1));
    expect(savePreset.mock.calls[0]?.[0].imageSettings).toMatchObject({ image_save: { format: "webp", quality: 88, jpeg_background: "#ffffff" } });

    await waitFor(() => expect(states.at(-1)?.settings?.image_save).toEqual({ format: "webp", quality: 88, jpeg_background: "#ffffff" }));
    const savedCreationState = states.at(-1);
    if (!savedCreationState?.settings) throw new Error("saved Creation settings were not captured");
    const savedSettings = savedCreationState.settings;
    view.rerender(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A room" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} onCurrentCreationStateChange={(state) => states.push(state)} activeCreationArtifact={{ ...projectImageArtifact, id: "pdr_webp_restore_1", settings: savedSettings }} />);
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Image save format" })).toHaveValue("webp"));
    expect(screen.getByRole("spinbutton", { name: "WebP quality" })).toHaveValue(88);
    expect(screen.queryByLabelText("JPEG background color")).not.toBeInTheDocument();
  });

  it("restores WebP format and quality from a generation Preset", async () => {
    const client = createFakeImageGenerationApiClient();
    const presetClient: PresetApiClient = {
      list: vi.fn(async () => ({ items: [preset], total: 1 })),
      create: vi.fn(), get: vi.fn(), patch: vi.fn(), remove: vi.fn(),
      resolve: vi.fn(async (stack) => ({ prompt: "", imageSettings: { image_save: { format: "webp", quality: 84 } }, generationSettings: {}, attachments: [], modelId: null, modelFamily: null, metadata: {}, layers: stack.presetIds, checksum: "e".repeat(64) })),
    };
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="A prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} activePresetIds={[preset.presetId]} presetItems={[preset]} presetApiClient={presetClient} onPresetStackChange={vi.fn()} />);
    await waitFor(() => expect(screen.getByText("Applied 1 generation preset.")).toBeInTheDocument());
    expect(screen.getByRole("combobox", { name: "Image save format" })).toHaveValue("webp");
    expect(screen.getByRole("spinbutton", { name: "WebP quality" })).toHaveValue(84);
    expect(screen.queryByLabelText("JPEG background color")).not.toBeInTheDocument();
  });

  it("persists per-model recommendation switches through save/reload and restores model A after visiting model B", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const baseCatalog = await client.getImageGenerationCatalog!();
    const modelA = { ...baseCatalog.selections[0], imageModelSelectionId: "ims_model_a", label: "Model A", recommendation: { available: true, resourceId: "ims_model_a", sourceRef: "https://example.com/model-a", revision: "1", settings: { cfg: 5 }, positivePrompt: "model a prompt", negativePrompt: "" } };
    const modelBBase = baseCatalog.selections[1] ?? baseCatalog.selections[0];
    const modelB = { ...modelBBase, imageModelSelectionId: "ims_model_b", label: "Model B", recommendation: { available: true, resourceId: "ims_model_b", sourceRef: "https://example.com/model-b", revision: "1", settings: { cfg: 6 }, positivePrompt: "model b prompt", negativePrompt: "" } };
    client.getImageGenerationCatalog = async () => ({ ...baseCatalog, selections: [modelA, modelB], defaults: { ...baseCatalog.defaults, image_model_selection_id: modelA.imageModelSelectionId } });
    const states: ImageCurrentCreationState[] = [];
    const baseProps = { apiClient: client, assets: [], prompt: "model switch draft", setPrompt: vi.fn(), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), onCurrentCreationStateChange: (state: ImageCurrentCreationState) => states.push(state) };
    const view = render(<ImageGenerationComposer {...baseProps} />);
    await waitFor(() => expect(screen.getByRole("checkbox", { name: "Model A 推奨設定有効化" })).toBeInTheDocument());
    await user.click(screen.getByRole("checkbox", { name: "Model A 推奨設定有効化" }));
    await user.click(screen.getByRole("checkbox", { name: "Model A 推奨プロンプト有効化" }));
    await user.selectOptions(screen.getByRole("combobox", { name: /画像モデル|Image Model/ }), "ims_model_b");
    await waitFor(() => expect(screen.getByRole("checkbox", { name: "Model B 推奨設定有効化" })).not.toBeChecked());
    await waitFor(() => expect(states.at(-1)?.settings).toEqual(expect.objectContaining({ recommendation_model_switches_by_id: expect.objectContaining({ ims_model_a: { settingsEnabled: true, promptEnabled: true }, ims_model_b: expect.any(Object) }) })));
    const savedSettings = states.at(-1)?.settings ?? {};
    view.rerender(<ImageGenerationComposer {...baseProps} activeCreationArtifact={{ ...projectImageArtifact, id: "pdr_model_switch_reload", settings: savedSettings }} prompt="model switch draft" />);
    await waitFor(() => expect(screen.getByRole("combobox", { name: /画像モデル|Image Model/ })).toHaveValue("ims_model_b"));
    await user.selectOptions(screen.getByRole("combobox", { name: /画像モデル|Image Model/ }), "ims_model_a");
    await waitFor(() => {
      expect(screen.getByRole("checkbox", { name: "Model A 推奨設定有効化" })).toBeChecked();
      expect(screen.getByRole("checkbox", { name: "Model A 推奨プロンプト有効化" })).toBeChecked();
    });
  });

  it("rebuilds saved recommendation availability from pinned refs and resource ownership after reload", async () => {
    const client = createFakeImageGenerationApiClient();
    const baseCatalog = await client.getImageGenerationCatalog!();
    const model = { ...baseCatalog.selections[0], imageModelSelectionId: "ims_model_reload", label: "Reload model", recommendation: null };
    client.getImageGenerationCatalog = async () => ({ ...baseCatalog, selections: [model], defaults: { ...baseCatalog.defaults, image_model_selection_id: model.imageModelSelectionId } });
    const presetId = "pst_reload_rec_12345678";
    const pinnedPreset = { ...preset, presetId, revisionId: "psr_reload_rec_12345678", revision: 1, checksum: "a".repeat(64), metadata: { catalog_recommendations: [{ kind: "catalog_recommendation", resource_kind: "model", resource_id: "ims_model_reload", source_ref: "https://example.com/pinned-recommendation", settings: { cfg: 5 }, positive_prompt: "saved prompt", negative_prompt: "" }] } };
    const pinnedPresetClient = { get: vi.fn(async () => ({ ...pinnedPreset, revision: 99 })), getRevision: vi.fn(async () => pinnedPreset) } as unknown as PresetApiClient;
    const states: ImageCurrentCreationState[] = [];
    render(<ImageGenerationComposer
      apiClient={client}
      assets={[]}
      prompt="reload recommendation"
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      presetApiClient={pinnedPresetClient}
      onCurrentCreationStateChange={(state) => states.push(state)}
      activeCreationArtifact={{ ...projectImageArtifact, id: "pdr_recommendation_reload", settings: {
        image_model_selection_id: model.imageModelSelectionId,
        recommendation_preset_refs: [{ presetId, presetRevision: 1, presetRevisionId: "psr_reload_rec_12345678", presetChecksum: "a".repeat(64) }],
        recommendation_edits: { "model:ims_model_reload": { settings: { cfg: 5 }, positivePrompt: "saved prompt", negativePrompt: "" } },
      } }}
    />);
    await waitFor(() => expect(screen.getByRole("checkbox", { name: "Reload model 推奨設定有効化" })).toBeEnabled());
    expect(pinnedPresetClient.getRevision).toHaveBeenCalledWith(presetId, 1);
    expect(pinnedPresetClient.get).not.toHaveBeenCalled();
    expect(screen.getByRole("checkbox", { name: "Reload model 推奨プロンプト有効化" })).toBeEnabled();
    fireEvent.click(screen.getByRole("button", { name: "[詳細]" }));
    expect(screen.getByRole("link", { name: "出典を見る" })).toHaveAttribute("href", "https://example.com/pinned-recommendation");
    await waitFor(() => expect(states.at(-1)?.settings).toMatchObject({ recommendation_preset_ref_resources: { [presetId]: ["model:ims_model_reload"] } }));
  });

  it("blocks Generate while a recommendation pin is withheld without confirmed resource ownership", async () => {
    const client = createFakeImageGenerationApiClient();
    const user = userEvent.setup();
    render(<ImageGenerationComposer apiClient={client} assets={[]} prompt="withheld recommendation" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} activeCreationArtifact={{ ...projectImageArtifact, id: "pdr_withheld_recommendation", settings: {
      image_model_selection_id: "ims_fake_novelai_v5_full",
      recommendation_preset_refs: [{ presetId: "pst_withheld_12345678", presetRevision: 1, presetRevisionId: "psr_withheld_12345678", presetChecksum: "a".repeat(64) }],
    } }} />);
    await waitFor(() => expect(screen.getByText(/withheld until their model\/LoRA resource ownership is confirmed/i)).toBeInTheDocument());
    expect(screen.getByRole("button", { name: /generate preview/i })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "保存済み推奨参照を外す" }));
    await waitFor(() => expect(screen.getByRole("button", { name: /generate preview/i })).toBeEnabled());
  });

  it("does not treat an ordinary base Preset save as a recommendation pin", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const savedRevision = { presetId: "pst_recommendation", revisionId: "psr_recommendation", revision: 2 } as PresetRevision;
    const save = vi.fn(async () => savedRevision);
    render(<ImageGenerationComposer apiClient={imageClient} assets={[]} prompt="A room" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} onSaveAsPreset={save} />);
    await user.click(await screen.findByRole("button", { name: /プリセットとして保存|Save as preset/ }));
    await user.type(screen.getByRole("textbox", { name: /^(名前|Name)$/ }), "Recommendation preset");
    await user.click(screen.getByRole("button", { name: /^(保存|Save preset)$/ }));
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    await user.click(screen.getByRole("button", { name: /generate preview/i }));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(createGeneration.mock.calls[0][0]).not.toHaveProperty("recommendationPresetRefs");
  });

  it("media-firstのPrompt assistantから最適化し参照計画を表示する", async () => {
    const user = userEvent.setup();
    const onOptimize = vi.fn().mockResolvedValue({ positive: "optimized", negative: "", referencePlan: [{ handle: "Alice", componentId: "vpc_test", componentRevisionId: "vpcr_test", assetId: "ast_image_1", mode: "nai_precise_reference", strength: 0.6 }] });
    render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} assets={assets} prompt="A prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} promptAssistant={{ onOptimize }} mediaFirst />);
    const assistant = document.querySelector<HTMLDetailsElement>("details.media-first-prompt-llm")!;
    await user.click(within(assistant).getByText("Prompt assistant"));
    await user.click(within(assistant).getByRole("button", { name: "Optimize prompt" }));
    await waitFor(() => expect(onOptimize).toHaveBeenCalledTimes(1));
    const plan = await within(assistant).findByRole("region", { name: "参照計画" });
    expect(within(plan).getByText(/Alice.*0.6/)).toBeInTheDocument();
    expect(within(plan).getByRole("button", { name: "参照画像に適用" })).toBeInTheDocument();
    expect(within(assistant).getByText(/Prompt LLM updated the editable image prompt/)).toBeInTheDocument();
  });

  it("media-first dock Generate uses the same primaryGenerateRef handler", async () => {
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const imageClient = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    render(<ImageGenerationComposer apiClient={imageClient} assets={[]} prompt="Media first prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} primaryGenerateRef={primaryGenerateRef} mediaFirst />);
    const generate = await screen.findByRole("button", { name: "Generate" });
    await waitFor(() => expect(primaryGenerateRef.current).toBeTypeOf("function"));
    const handler = primaryGenerateRef.current;
    generate.click();
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    createGeneration.mockClear();
    await handler?.();
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toBeInTheDocument();
    expect(document.getElementById("image-seed")?.closest("[data-inspector-section]")).toHaveAttribute("data-inspector-section", "settings");
  });

  it("switches inspector tabs without scrolling and preserves the prompt draft", async () => {
    const user = userEvent.setup();
    render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} assets={[]} prompt="Inspector seed" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst />);
    await screen.findByRole("combobox", { name: /画像モデル|Image Model/ });
    const basic = document.querySelector<HTMLDetailsElement>('[data-image-section="basic"]')!;
    basic.scrollIntoView = vi.fn();
    expect(basic.open).toBe(false);
    await user.click(screen.getByRole("tab", { name: /^(設定|Settings)$/ }));
    expect(basic.open).toBe(true);
    expect(screen.getByRole("spinbutton", { name: "Seed" })).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: /^(プロンプト|Prompt)$/ }));
    expect(screen.getByRole("tab", { name: /^(プロンプト|Prompt)$/ })).toHaveFocus();
    expect(basic.scrollIntoView).not.toHaveBeenCalled();
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("Inspector seed");
    expect(screen.getByRole("button", { name: "Generate" }).closest(".media-first-inspector")).toBeNull();
  });

  it("keeps Positive and Negative visible with generation fixed outside the scrolling inspector", async () => {
    render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} assets={[]} prompt="Workbench prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst />);
    const workbench = await screen.findByTestId("prompt-workbench");
    expect(workbench.querySelector(".prompt-workbench-composition")).toBeTruthy();
    const editor = workbench.querySelector(".prompt-workbench-editor");
    expect(editor?.querySelector(".prompt-workbench-positive")).toBeTruthy();
    expect(editor?.querySelector(".prompt-workbench-negative")).toBeTruthy();
    expect(document.querySelector(".image-generation-composer > .prompt-workbench-actions")).toBeTruthy();
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toBeVisible();
    expect(screen.getByRole("textbox", { name: "Negative prompt" })).toBeVisible();
    expect(screen.getByRole("button", { name: "Generate" })).toHaveTextContent("Generate");
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveAttribute("aria-keyshortcuts", expect.stringMatching(/Control\+J/));
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveAttribute("aria-keyshortcuts", expect.stringMatching(/Control\+Enter/));
    expect(workbench.className).toMatch(/prompt-workbench/);
    expect(workbench.closest(".media-first-inspector")).toBeInTheDocument();
  });

  it("keeps Prompt and model together in the left controls with optional tools collapsed", async () => {
    const user = userEvent.setup();
    render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} assets={[]} prompt="Workbench prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst />);
    const workbench = await screen.findByTestId("prompt-workbench");
    expect(workbench.closest(".media-first-inspector")).toContainElement(screen.getByRole("combobox", { name: /画像モデル|Image Model/ }));
    const tools = workbench.querySelector("details")!;
    expect(tools).not.toHaveAttribute("open");
    await user.click(screen.getByRole("tab", { name: /プロンプトツール|Prompt Tools/ }));
    expect(tools).toHaveAttribute("open");
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toBeVisible();
  });

  it("shows category slots, ghosts, and generation preset candidates separately from the active stack", async () => {
    const user = userEvent.setup();
    const onPresetStackChange = vi.fn();
    const secondPreset: PresetRevision = { ...preset, presetId: "pst_night", revisionId: "psr_night", name: "Night editorial", revision: 1 };
    const variationClient = createFakeVariationProgramApiClient();
    await variationClient.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "characters/test/alice", label: "Alice", templateSource: "alice", defaultCategory: "positive" });
    render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} variationProgramApiClient={variationClient} assets={[]} prompt="keep this prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst activePresetIds={[preset.presetId]} presetItems={[preset, secondPreset]} onPresetStackChange={onPresetStackChange} />);
    await user.click(screen.getByRole("tab", { name: /プリセット|Presets/ }));
    expect(screen.getByLabelText("Composition Strip")).toBeInTheDocument();
    for (const role of ["character", "pose", "outfit", "expression", "situation", "composition", "background", "camera", "lighting", "snippet"]) {
      expect(document.querySelector(`.prompt-workbench-slot[data-role="${role}"]`)).toBeTruthy();
    }
    expect(document.querySelectorAll(".prompt-workbench-slot.is-ghost[data-role='character']").length).toBeGreaterThan(0);
    const presetPicks = document.querySelector(".prompt-workbench-quick-picks[data-category='preset']");
    expect(presetPicks?.querySelector('[data-preset-id="pst_editorial"]')).toBeTruthy();
    expect(presetPicks?.querySelector('[data-preset-id="pst_night"]')).toBeTruthy();
    expect(document.querySelector(".prompt-workbench-preset-chip[data-preset-id='pst_editorial']")).toBeTruthy();
    expect(document.querySelector(".prompt-workbench-preset-chip[data-preset-id='pst_night']")).toBeNull();
    await user.click(screen.getByRole("button", { name: "Night editorial" }));
    expect(onPresetStackChange).toHaveBeenCalledWith([preset.presetId, secondPreset.presetId]);
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("keep this prompt");
  });

  it("refreshes the component shelf after a Canvas Agent success", async () => {
    const user = userEvent.setup();
    const variationClient = createFakeVariationProgramApiClient();
    const list = vi.spyOn(variationClient, "listComponents");
    const catalog = vi.spyOn(variationClient, "listComponentCatalog");
    render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} variationProgramApiClient={variationClient} assets={[]} prompt="" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst />);
    await waitFor(() => expect(list).toHaveBeenCalledTimes(1));
    const created = await variationClient.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "characters/test/new", label: "Synthetic new component", templateSource: "new", defaultCategory: "positive" });
    act(() => window.dispatchEvent(new Event("studio:components-changed")));
    await user.click(document.getElementById("image-inspector-tab-inputs")!);
    const pick = await screen.findByRole("button", { name: "Synthetic new component" });
    expect(pick).toHaveAttribute("data-component-id", created.componentId);
    expect(pick).toHaveAttribute("data-component-revision-id", created.latestRevisionId);
    expect(list).toHaveBeenCalledTimes(1);
    expect(catalog).toHaveBeenCalledTimes(1);
  });

  it("retains Pose compatibility when Agent events precede the initial component response", async () => {
    const user = userEvent.setup();
    const client = createFakeVariationProgramApiClient();
    const initial = await client.listComponents({ status: "active", includeRevisions: true });
    let resolveInitial!: (value: typeof initial) => void;
    vi.spyOn(client, "listComponents").mockReturnValue(new Promise((resolve) => { resolveInitial = resolve; }));
    const catalog = vi.spyOn(client, "listComponentCatalog");
    render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} variationProgramApiClient={client} assets={[]} prompt="" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst />);
    const created = await client.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "characters/test/race", label: "Race material", templateSource: "synthetic", defaultCategory: "positive" });
    act(() => { window.dispatchEvent(new Event("studio:components-changed")); });
    act(() => { window.dispatchEvent(new Event("studio:components-changed")); });
    expect(catalog).not.toHaveBeenCalled();
    await act(async () => { resolveInitial(initial); });
    await user.click(document.getElementById("image-inspector-tab-inputs")!);
    const pick = await screen.findByRole("button", { name: "Race material" });
    expect(pick).toHaveAttribute("data-component-id", created.componentId);
    expect(pick).toHaveAttribute("data-component-revision-id", created.latestRevisionId);
    await waitFor(() => expect(catalog).toHaveBeenCalledTimes(1));
    const poses = document.querySelector(".prompt-workbench-quick-picks[data-category='pose']");
    expect(poses?.textContent).toMatch(/One person standing/);
    expect(poses?.textContent).not.toMatch(/Two people standing/);
  });

  it("refreshes after the initial component request fails", async () => {
    const user = userEvent.setup();
    const client = createFakeVariationProgramApiClient();
    let rejectInitial!: (reason: Error) => void;
    vi.spyOn(client, "listComponents").mockReturnValue(new Promise((_, reject) => { rejectInitial = reject; }));
    const catalog = vi.spyOn(client, "listComponentCatalog");
    render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} variationProgramApiClient={client} assets={[]} prompt="" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst />);
    const created = await client.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "characters/test/recovery", label: "Recovery material", templateSource: "synthetic", defaultCategory: "positive" });
    act(() => { window.dispatchEvent(new Event("studio:components-changed")); });
    await act(async () => { rejectInitial(new Error("synthetic failure")); });
    await user.click(document.getElementById("image-inspector-tab-inputs")!);
    expect(await screen.findByRole("button", { name: "Recovery material" })).toHaveAttribute("data-component-revision-id", created.latestRevisionId);
    expect(catalog).toHaveBeenCalledTimes(1);
  });

  it("applies visual Quick Picks with component/revision identity and excludes incompatible Pose in both Slash and visual pickers", async () => {
    const user = userEvent.setup();
    const variationClient = createFakeVariationProgramApiClient();
    const alice = await variationClient.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "characters/test/alice", label: "Alice", templateSource: "alice standing", defaultCategory: "positive" });
    render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} variationProgramApiClient={variationClient} assets={[]} prompt="masterpiece, " setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst />);
    await user.click(screen.getByRole("tab", { name: /プロンプトツール|Prompt Tools/ }));
    const alicePick = await screen.findByRole("button", { name: "Alice" });
    expect(alicePick).toHaveAttribute("data-component-id", alice.componentId);
    expect(alicePick).toHaveAttribute("data-component-revision-id", alice.latestRevisionId);
    await user.click(alicePick);
    const selected = document.querySelector('.prompt-workbench-slot.is-selected[data-role="character"]') as HTMLElement;
    expect(selected).toHaveAttribute("data-component-id", alice.componentId);
    expect(selected).toHaveAttribute("data-component-revision-id", alice.latestRevisionId);
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("masterpiece, ");
    const posePicks = document.querySelector(".prompt-workbench-quick-picks[data-category='pose']");
    expect(posePicks?.textContent).toMatch(/One person standing/);
    expect(posePicks?.textContent).not.toMatch(/Two people standing/);
    const positive = screen.getByRole("textbox", { name: "Positive Prompt" });
    await user.click(positive);
    await user.type(positive, "/pose");
    expect(screen.getByRole("option", { name: /One person standing/ })).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /Two people standing/ })).not.toBeInTheDocument();
  });

  it("filters a long Prompt Workbench picker list by label and namespace", async () => {
    const user = userEvent.setup();
    const variationClient = createFakeVariationProgramApiClient();
    await variationClient.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "builtin/character/set-alpha/alice", label: "Alice Alpha", templateSource: "alice", defaultCategory: "positive" });
    await variationClient.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "builtin/character/set-beta/bruno", label: "Bruno Beta", templateSource: "bruno", defaultCategory: "positive" });
    for (let index = 0; index < 8; index += 1) {
      await variationClient.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: `builtin/character/set-extra/item-${index}`, label: `Extra ${index}`, templateSource: `extra ${index}`, defaultCategory: "positive" });
    }
    render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} variationProgramApiClient={variationClient} assets={[]} prompt="workbench search" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst />);
    await user.click(screen.getByRole("tab", { name: /プロンプトツール|Prompt Tools/ }));
    const picks = document.querySelector(".prompt-workbench-quick-picks[data-category='character']") as HTMLElement;
    await user.click(within(picks).getByRole("button", { name: "Add Character" }));
    const picker = await screen.findByRole("listbox", { name: "Character components" });
    expect(within(picker).getByRole("option", { name: "Alice Alpha" })).toBeInTheDocument();
    expect(within(picker).getByRole("option", { name: "Bruno Beta" })).toBeInTheDocument();
    const headings = Array.from(picker.querySelectorAll(".prompt-workbench-picker-heading")).map((item) => item.textContent);
    expect(headings).toEqual(expect.arrayContaining(["set-alpha", "set-beta"]));
    await user.type(within(picker).getByRole("textbox", { name: "Filter Character components" }), "alice");
    expect(within(picker).getByRole("option", { name: "Alice Alpha" })).toBeInTheDocument();
    expect(within(picker).queryByRole("option", { name: "Bruno Beta" })).not.toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "Alice Alpha" }).length).toBeGreaterThan(0);
  });
});


describe("ImageGenerationComposer Prompt LLM separation", () => {
  it("keeps Prompt LLM selection independent from the image generation model", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    let selectedKey = "llp_local_openai:lmd_qwen3_8_27b";
    const onSelectionChange = vi.fn((key: string) => { selectedKey = key; });
    const { rerender } = render(
      <ImageGenerationComposer
        apiClient={client}
        assets={[]}
        prompt="A cinematic portrait"
        setPrompt={vi.fn()}
        onJobCreated={vi.fn()}
        onOpenLibrary={vi.fn()}
        promptAssistant={{
          available: true,
          selectedKey,
          onSelectionChange,
          options: [
            {
              key: "llp_local_openai:lmd_qwen3_8_27b",
              providerId: "llp_local_openai",
              modelId: "lmd_qwen3_8_27b",
              label: "Qwen3.8 27B",
              providerLabel: "Local LLM",
              available: true,
              verification: "verified",
            },
            {
              key: "llp_deepinfra_cloud:lmd_deepseek_v4_flash_0731",
              providerId: "llp_deepinfra_cloud",
              modelId: "lmd_deepseek_v4_flash_0731",
              label: "DeepSeek V4 Flash 0731",
              providerLabel: "DeepInfra",
              available: true,
              verification: "configured",
              requiresExternalEgress: true,
              defaultMaxCostMicros: 10_000,
            },
            {
              key: "llp_unavailable:lmd_unavailable",
              providerId: "llp_unavailable",
              modelId: "lmd_unavailable",
              label: "Unavailable Prompt Model",
              providerLabel: "Offline Provider",
              available: false,
              verification: "fake",
            },
          ],
        }}
      />,
    );

    const imageModel = await screen.findByRole("combobox", { name: /画像モデル|Image Model/ });
    const originalImageModel = (imageModel as HTMLSelectElement).value;
    const promptModel = screen.getByRole("combobox", { name: "Image Prompt LLM" });
    expect(promptModel.tagName).toBe("BUTTON");
    expect(promptModel).toHaveTextContent("Qwen3.8 27B · Local LLM");

    await user.click(promptModel);
    const unavailableOption = await screen.findByRole("option", { name: "Unavailable Prompt Model · Offline Provider · simulation" });
    expect(unavailableOption).toHaveAttribute("data-disabled");
    await user.click(screen.getByRole("option", { name: "DeepSeek V4 Flash 0731 · DeepInfra · configured" }));
    expect(onSelectionChange).toHaveBeenCalledWith("llp_deepinfra_cloud:lmd_deepseek_v4_flash_0731");
    expect(imageModel).toHaveValue(originalImageModel);

    rerender(
      <ImageGenerationComposer
        apiClient={client}
        assets={[]}
        prompt="A cinematic portrait"
        setPrompt={vi.fn()}
        onJobCreated={vi.fn()}
        onOpenLibrary={vi.fn()}
        promptAssistant={{
          available: false,
          selectedKey,
          onSelectionChange,
          externalEgressApproved: false,
          onExternalEgressApprovedChange: vi.fn(),
          options: [
            {
              key: "llp_local_openai:lmd_qwen3_8_27b",
              providerId: "llp_local_openai",
              modelId: "lmd_qwen3_8_27b",
              label: "Qwen3.8 27B",
              providerLabel: "Local LLM",
              available: true,
              verification: "verified",
            },
            {
              key: "llp_deepinfra_cloud:lmd_deepseek_v4_flash_0731",
              providerId: "llp_deepinfra_cloud",
              modelId: "lmd_deepseek_v4_flash_0731",
              label: "DeepSeek V4 Flash 0731",
              providerLabel: "DeepInfra",
              available: true,
              verification: "configured",
              requiresExternalEgress: true,
              defaultMaxCostMicros: 10_000,
            },
          ],
        }}
      />,
    );
    expect(screen.getByRole("combobox", { name: "Image Prompt LLM" })).toHaveTextContent("DeepSeek V4 Flash 0731 · DeepInfra · configured");
    expect(screen.getByRole("checkbox", { name: /configured remote provider/i })).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: /画像モデル|Image Model/ })).toHaveValue(originalImageModel);
  });

  it("renders model controls first, followed by recommendations and quality controls with layout classification", async () => {
    const user = userEvent.setup();
    const api = createFakeImageGenerationApiClient();
    const originalCatalog = await api.getImageGenerationCatalog!();
    api.getImageGenerationCatalog = vi.fn(async () => ({
      ...originalCatalog,
      selections: originalCatalog.selections.map((sel) => (sel.imageModelSelectionId === "ims_fake_novelai_v45_full" ? {
        ...sel,
        controls: [
          { id: "steps", label: "Steps", type: "number" as const, min: 1, max: 100, defaultValue: 20 },
          { id: "cfg", label: "CFG Scale", type: "range" as const, min: 1, max: 20, step: 0.5, defaultValue: 7 },
          { id: "sampler", label: "Sampler", type: "select" as const, options: [{ value: "euler", label: "Euler" }], defaultValue: "euler" },
          { id: "hires_enabled", label: "Latent Hires", type: "boolean" as const, defaultValue: false },
          { id: "custom_notes", label: "Custom Notes", type: "text" as const, defaultValue: "" },
        ],
      } : sel)),
    }));

    render(
      <ImageGenerationComposer
        apiClient={api}
        assets={assets}
        prompt="Density layout test"
        setPrompt={vi.fn()}
        onJobCreated={vi.fn()}
        onOpenLibrary={vi.fn()}
        mediaFirst
      />,
    );

    await chooseStudioMenuOption(user, /画像モデル|Image Model/, "NovelAI V4.5 Full");

    // Switch to Settings inspector tab if in media-first
    const settingsTab = screen.getByRole("tab", { name: /^(設定|Settings)$/ });
    fireEvent.click(settingsTab);

    const advancedSection = document.querySelector('[data-image-section="advanced"]');
    expect(advancedSection).not.toBeNull();

    const modelControls = advancedSection!.querySelector(".image-model-controls");
    const recommendationsPanel = advancedSection!.querySelector(".image-recommendations-panel");
    const qualityControls = advancedSection!.querySelector(".image-quality-controls");

    expect(modelControls).not.toBeNull();
    expect(recommendationsPanel).not.toBeNull();
    expect(qualityControls).not.toBeNull();

    // Verify DOM order: modelControls -> recommendationsPanel -> qualityControls
    expect(modelControls!.compareDocumentPosition(recommendationsPanel!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(recommendationsPanel!.compareDocumentPosition(qualityControls!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();

    // Verify numeric / fullwidth layout categorization
    const numericLabels = modelControls!.querySelectorAll('label[data-control-layout="numeric"]');
    const fullwidthLabels = modelControls!.querySelectorAll('label[data-control-layout="fullwidth"]');

    expect(numericLabels.length).toBeGreaterThan(0);
    numericLabels.forEach((label) => {
      const type = label.getAttribute("data-control-type");
      expect(["number", "range"]).toContain(type);
    });

    expect(fullwidthLabels.length).toBeGreaterThan(0);
    fullwidthLabels.forEach((label) => {
      const type = label.getAttribute("data-control-type");
      expect(["select", "text", "boolean"]).toContain(type);
    });
  });

  it("enforces CSS contract: Generate button min-height 44px, fine 32px controls, and coarse 44px tap targets", async () => {
    const api = createFakeImageGenerationApiClient();
    render(
      <ImageGenerationComposer
        apiClient={api}
        assets={assets}
        prompt="CSS contract test"
        setPrompt={vi.fn()}
        onJobCreated={vi.fn()}
        onOpenLibrary={vi.fn()}
        mediaFirst
      />,
    );

    const generateBtn = screen.getByRole("button", { name: "Generate" });
    expect(generateBtn).toHaveAttribute("data-studio-shortcut-action", "generate");
    expect(generateBtn.classList.contains("primary-button")).toBe(true);

    const path = await import("node:path");
    const fs = await import("node:fs");
    const dir = path.resolve(__dirname);
    const inspectorCss = fs.readFileSync(path.join(dir, "ImageInspector.css"), "utf8");
    const qualityCss = fs.readFileSync(path.join(dir, "ImageQualityControls.css"), "utf8");
    const recommendationCss = fs.readFileSync(path.join(dir, "ImageRecommendationsPanel.css"), "utf8");

    // Generate button explicitly guaranteed min-height 44px, bypassing --control-height: 32px
    expect(inspectorCss).toMatch(/button\[data-studio-shortcut-action="generate"\][\s\S]*?min-height:\s*44px/);

    // Fine pointer uses 32px controls
    expect(inspectorCss).toMatch(/@media\s*\(hover:\s*hover\)\s*and\s*\(pointer:\s*fine\)/);
    expect(inspectorCss).toMatch(/--control-height:\s*32px/);

    // Coarse pointer enforces 44px tap targets
    expect(inspectorCss).toMatch(/@media\s*\(max-width:\s*720px\),\s*\(pointer:\s*coarse\)[\s\S]*?min-height:\s*44px/);
    expect(qualityCss).toMatch(/@media\s*\(max-width:\s*720px\),\s*\(pointer:\s*coarse\)[\s\S]*?min-height:\s*44px/);
    expect(recommendationCss).toMatch(/@media\s*\(max-width:\s*720px\),\s*\(pointer:\s*coarse\)[\s\S]*?min-height:\s*44px/);

    // Font size contract: labels, inputs, body at least 13px, meta at least 11px
    expect(recommendationCss).not.toMatch(/font-size:\s*10px/);
    expect(recommendationCss).toMatch(/\.image-recommendation-resource-info[\s\S]*?font-size:\s*13px/);
    expect(recommendationCss).toMatch(/\.image-recommendation-editor\s+label[\s\S]*?font-size:\s*13px/);
    expect(recommendationCss).toMatch(/\.image-recommendation-editor\s+:is\(input,textarea\)[\s\S]*?font-size:\s*13px/);
    expect(qualityCss).toMatch(/\.image-quality-field\s*>\s*span[\s\S]*?font-size:\s*13px/);
    expect(qualityCss).toMatch(/\.image-quality-status[\s\S]*?font-size:\s*13px/);

    // Hidden state contract: explicit display:none prevents .image-recommendation-details-body { display:grid } from overriding UA display:none
    expect(recommendationCss).toMatch(/\.image-recommendation-details-body\[hidden\]\s*\{\s*display:\s*none;?\s*\}/);
  });
});

