import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import LibraryWorkspace, { parsePromptLibraryImport, serializePromptLibrary } from "./LibraryWorkspace";
import type { LibraryAsset } from "./api/coreTypes";
import { createFakeVariationProgramApiClient } from "./api/variationProgramClient";
import { createFakeImageToolsApiClient } from "./api/imageToolsClient";
import { MossCaptionApiError } from "./api/mossCaptionClient";
import type { MossCaptionApiClient, MossCaptionCapabilities, MossCaptionJob, MossCaptionJobSummary } from "./api/mossCaptionTypes";
import { MossCaptionPanel } from "./MossCaptionPanel";

const asset: LibraryAsset = {
  assetId: "ast_test_library",
  label: "Reference portrait",
  mediaType: "picture",
  mimeType: "image/png",
  state: "ready",
  checksum: "a".repeat(64),
  contentUrl: "/api/v1/assets/ast_test_library/content",
  thumbnailUrl: "/api/v1/assets/ast_test_library/thumbnail",
};

const mossCaptions = { long: "A portrait in a bright room.\nSoft window light.", medium: "Portrait in soft window light.", short: "Bright portrait" };
const mossCapabilities: MossCaptionCapabilities = {
  enabled: true,
  profiles: [{ profileId: "server_profile_caption", label: "Verified caption profile", modelRevision: "model-revision-3" }],
  reason: null,
  promptRevision: "caption-prompt-4",
  maxSources: 8,
};

function mossJob(overrides: Partial<MossCaptionJob> = {}): MossCaptionJob {
  return {
    jobId: "mcp_job_saved_123456789",
    status: "succeeded",
    profileId: "server_profile_caption",
    promptRevision: "caption-prompt-4",
    modelRevision: "model-revision-3",
    createdAt: "2026-10-20T00:00:00.000Z",
    updatedAt: "2026-10-20T00:00:03.000Z",
    counts: { total: 1, queued: 0, running: 0, succeeded: 1, failed: 0, cancelled: 0 },
    items: [{ itemId: "mci_item_123456789", sourceType: "output_version", sourceId: "outv_moss_caption_123456", assetId: "ast_moss_caption_123456", outputVersionId: "outv_moss_caption_123456", checksum: "b".repeat(64), status: "succeeded", result: mossCaptions, errorCode: null, createdAt: "2026-10-20T00:00:00.000Z", updatedAt: "2026-10-20T00:00:03.000Z" }],
    ...overrides,
  };
}

function mossJobSummary(overrides: Partial<MossCaptionJobSummary> = {}): MossCaptionJobSummary {
  const job = mossJob();
  return { jobId: job.jobId, status: job.status, profileId: job.profileId, promptRevision: job.promptRevision, modelRevision: job.modelRevision, createdAt: job.createdAt, updatedAt: job.updatedAt, counts: job.counts, ...overrides };
}

function createMossClient(overrides: Partial<MossCaptionApiClient> = {}) {
  const client: MossCaptionApiClient = {
    capabilities: vi.fn().mockResolvedValue(mossCapabilities),
    createJob: vi.fn().mockResolvedValue({ jobId: "mcp_job_saved_123456789" }),
    listJobs: vi.fn().mockResolvedValue([]),
    getJob: vi.fn().mockResolvedValue(mossJob()),
    resumeJob: vi.fn().mockResolvedValue(mossJob({ status: "running" })),
    cancelJob: vi.fn().mockResolvedValue(mossJob({ status: "cancel_requested" })),
    exportJob: vi.fn().mockResolvedValue(new Blob(["zip"], { type: "application/zip" })),
    ...overrides,
  };
  return client;
}

describe("Library consolidated workspace", () => {
  it("uses an explicitly selected saved caption as a replacement prompt and closes", async () => {
    const client = createMossClient({ listJobs: vi.fn().mockResolvedValue([mossJobSummary()]) });
    const onUsePrompt = vi.fn();
    render(<LibraryWorkspace mossCaptionApiClient={client} onImageToolUsePrompt={onUsePrompt} generated={[{
      id: "out_moss_a", outputVersionId: "outv_moss_caption_123456", assetId: "ast_moss_caption_123456",
      title: "MOSS portrait", mediaType: "picture", backingAssetChecksum: "B".repeat(64),
    }]} />);
    fireEvent.click(screen.getByRole("button", { name: "Select" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select MOSS portrait" }));
    fireEvent.click(screen.getByRole("button", { name: "Caption images with MOSS" }));
    fireEvent.click(screen.getByRole("button", { name: "Saved jobs" }));
    fireEvent.click(await screen.findByRole("button", { name: "Open results" }));
    const result = await screen.findByRole("region", { name: "Saved caption results" });
    expect(onUsePrompt).not.toHaveBeenCalled();
    fireEvent.click(within(result).getByRole("button", { name: "短文でプロンプトを置換" }));
    expect(onUsePrompt).toHaveBeenCalledOnce();
    expect(onUsePrompt).toHaveBeenCalledWith(mossCaptions.short);
    expect(screen.queryByRole("dialog", { name: "MOSS Caption" })).not.toBeInTheDocument();
    expect(client.createJob).not.toHaveBeenCalled();
    expect(client.resumeJob).not.toHaveBeenCalled();
    expect(client.exportJob).not.toHaveBeenCalled();
  });

  it.each([
    ["different source type", mossJob(), { sourceType: "asset" as const, sourceId: "outv_moss_caption_123456", checksum: "b".repeat(64), label: "Other" }],
    ["different source id", mossJob(), { sourceType: "output_version" as const, sourceId: "other", checksum: "b".repeat(64), label: "Other" }],
    ["different checksum", mossJob(), { sourceType: "output_version" as const, sourceId: "outv_moss_caption_123456", checksum: "c".repeat(64), label: "Other" }],
    ["partial", mossJob({ status: "partial_failed" }), null],
    ["incomplete", mossJob({ counts: { ...mossJob().counts, total: 2 } }), null],
    ["queued", mossJob({ status: "queued" }), null],
    ["failed", mossJob({ status: "failed" }), null],
    ["empty short", mossJob({ items: [{ ...mossJob().items[0]!, result: { ...mossCaptions, short: "  " } }] }), null],
  ])("does not apply a saved caption for %s", async (_case, job, overrideSource) => {
    const client = createMossClient({ listJobs: vi.fn().mockResolvedValue([mossJobSummary()]), getJob: vi.fn().mockResolvedValue(job) });
    const onUsePrompt = vi.fn();
    const source = overrideSource ?? { sourceType: "output_version" as const, sourceId: "outv_moss_caption_123456", checksum: "b".repeat(64), label: "Portrait" };
    render(<MossCaptionPanel sources={[source]} apiClient={client} onClose={vi.fn()} onUsePrompt={onUsePrompt} />);
    fireEvent.click(screen.getByRole("button", { name: "Saved jobs" }));
    fireEvent.click(await screen.findByRole("button", { name: "Open results" }));
    await screen.findByRole("region", { name: "Saved caption results" });
    expect(screen.queryByRole("button", { name: "短文でプロンプトを置換" })).not.toBeInTheDocument();
    expect(onUsePrompt).not.toHaveBeenCalled();
    expect(client.createJob).not.toHaveBeenCalled();
    expect(client.resumeJob).not.toHaveBeenCalled();
    expect(client.exportJob).not.toHaveBeenCalled();
  });

  it("labels each matching result and keeps the action optional", async () => {
    const first = mossJob().items[0]!;
    const second = { ...first, itemId: "second", sourceId: "second", result: { ...mossCaptions, short: "Second caption" } };
    const job = mossJob({ items: [first, second], counts: { ...mossJob().counts, total: 2, succeeded: 2 } });
    const client = createMossClient({ listJobs: vi.fn().mockResolvedValue([mossJobSummary()]), getJob: vi.fn().mockResolvedValue(job) });
    const sources = [first, second].map((item, index) => ({ sourceType: item.sourceType, sourceId: item.sourceId, checksum: item.checksum, label: `Portrait ${index + 1}` }));
    const usePrompt = vi.fn();
    const close = vi.fn();
    const panel = render(<MossCaptionPanel sources={sources} apiClient={client} onClose={close} onUsePrompt={usePrompt} />);
    fireEvent.click(screen.getByRole("button", { name: "Saved jobs" }));
    fireEvent.click(await screen.findByRole("button", { name: "Open results" }));
    const article = (await screen.findByText("Portrait 2")).closest("article")!;
    const button = within(article).getByRole("button", { name: "短文でプロンプトを置換" });
    fireEvent.click(button);
    fireEvent.click(button);
    expect(usePrompt).toHaveBeenCalledTimes(1);
    expect(usePrompt).toHaveBeenCalledWith("Second caption");
    expect(close).toHaveBeenCalledOnce();
    panel.rerender(<MossCaptionPanel sources={sources} apiClient={client} onClose={close} />);
    expect(screen.queryByRole("button", { name: "短文でプロンプトを置換" })).not.toBeInTheDocument();
  });
  it("keeps Generated output and old Gallery DTOs in the Library", () => {
    render(<LibraryWorkspace generated={[{ id: "run_old", title: "Old output", mediaType: "picture", thumbnailUrl: "/api/v1/assets/ast_old/thumbnail" }]} />);
    expect(screen.getByRole("tab", { name: /Generated/i })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByText("Old output")).toBeInTheDocument();
    expect(screen.queryByRole("tab", { name: /Gallery/i })).not.toBeInTheDocument();
  });

  it("keeps review actions separate from the image-first Generated projection", async () => {
    render(
      <LibraryWorkspace
        generated={[
          {
            id: "run_duplicate_guard",
            title: "Searchable local output",
            mediaType: "picture",
            thumbnailUrl: "/api/v1/assets/ast_duplicate_guard/thumbnail",
          },
        ]}
        generatedDetail={
          <section data-testid="canonical-generated-detail">
            <article>Canonical Gallery output</article>
          </section>
        }
      />,
    );

    expect(screen.queryByTestId("canonical-generated-detail")).not.toBeInTheDocument();
    const review = screen.getByText("Review / Compare / Output actions").closest("details")!;
    review.open = true;
    fireEvent(review, new Event("toggle"));
    await screen.findByTestId("canonical-generated-detail");
    expect(screen.getByTestId("canonical-generated-detail")).toBeInTheDocument();
    expect(screen.getByText("Canonical Gallery output")).toBeInTheDocument();
    expect(screen.getByText("Searchable local output")).toBeInTheDocument();

    fireEvent.change(screen.getByRole("searchbox"), {
      target: { value: "Searchable local" },
    });

    expect(screen.getByTestId("canonical-generated-detail")).toBeInTheDocument();
    expect(screen.getByText("Searchable local output")).toBeInTheDocument();

    fireEvent.change(screen.getByRole("searchbox"), {
      target: { value: "no matching output" },
    });

    expect(screen.getByTestId("canonical-generated-detail")).toBeInTheDocument();
    expect(screen.queryByText("Searchable local output")).not.toBeInTheDocument();
  });

  it("opens durable Batch Tools for an explicit Generated multi-selection", async () => {
    const imageTools = createFakeImageToolsApiClient();
    const createBatch = vi.spyOn(imageTools, "createBatch");
    render(
      <LibraryWorkspace
        imageToolsApiClient={imageTools}
        generated={[
          {
            id: "out_a",
            outputVersionId: "outv_image_a1234",
            assetId: "ast_image_a12345",
            title: "Image A",
            mediaType: "picture",
            contentUrl: "/api/v1/assets/ast_image_a12345/content",
          },
          {
            id: "out_b",
            outputVersionId: "outv_image_b1234",
            assetId: "ast_image_b12345",
            title: "Image B",
            mediaType: "picture",
            contentUrl: "/api/v1/assets/ast_image_b12345/content",
          },
        ]}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Select" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select Image A" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select Image B" }));
    expect(screen.getByText("2 selected")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Batch Tools" }));
    expect(screen.getByRole("dialog", { name: "Batch Image Tools" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Run batch" }));
    await waitFor(() => expect(createBatch).toHaveBeenCalledTimes(1));
    expect(await screen.findByText("Batch queued.")).toBeInTheDocument();
  });

  it("sends selected Generated images to the LoRA dataset inbox without tag editing", async () => {
    const imageTools = createFakeImageToolsApiClient();
    const createDatasetHandoff = vi.spyOn(imageTools as Required<typeof imageTools>, "createDatasetHandoff");
    render(
      <LibraryWorkspace
        imageToolsApiClient={imageTools}
        generated={[
          { id: "out_a", outputVersionId: "outv_image_a1234", assetId: "ast_image_a12345", title: "Image A", label: "Hero A", mediaType: "picture", contentUrl: "/api/v1/assets/ast_image_a12345/content" },
          { id: "out_v", outputVersionId: "outv_video_v1234", title: "Video", mediaType: "video", contentUrl: "/api/v1/assets/ast_video_v12345/content" },
        ]}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Select" }));
    expect(screen.getByRole("button", { name: "Send to LoRA Dataset" })).toBeDisabled();
    fireEvent.click(screen.getByRole("checkbox", { name: "Select Hero A" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select Video" }));
    fireEvent.click(screen.getByRole("button", { name: "Send to LoRA Dataset" }));
    const dialog = screen.getByRole("dialog", { name: "Send to LoRA Dataset" });
    expect(dialog).toHaveTextContent("1 images");
    fireEvent.click(await screen.findByRole("button", { name: "Send to LoRA inbox" }));
    await waitFor(() => expect(createDatasetHandoff).toHaveBeenCalledTimes(1));
    expect(createDatasetHandoff.mock.calls[0][0]).toMatchObject({
      sources: [{ sourceType: "output_version", sourceId: "outv_image_a1234", label: "Hero A" }],
      includeGenerationMetadata: true,
    });
    expect(await screen.findByText(/dsh_simulation_handoff.zip/)).toBeInTheDocument();
  });

  it("limits MOSS caption Asset selection to PNG, JPEG and WebP and explains the rest", () => {
    const base = { ...asset, thumbnailUrl: undefined };
    render(<LibraryWorkspace mossCaptionApiClient={createMossClient()} assets={[
      { ...base, assetId: "ast_cap_png", label: "Cap png" },
      { ...base, assetId: "ast_cap_jpg", label: "Cap jpg", mimeType: "image/jpeg" },
      { ...base, assetId: "ast_cap_webp", label: "Cap webp", mimeType: "image/webp" },
      { ...base, assetId: "ast_cap_gif", label: "Cap gif", mimeType: "image/gif" },
      { ...base, assetId: "ast_cap_avif", label: "Cap avif", mimeType: "image/avif" },
    ]} />);
    fireEvent.click(screen.getByRole("tab", { name: /Assets/i }));
    for (const label of ["Cap png", "Cap jpg", "Cap webp"]) expect(screen.getByRole("checkbox", { name: `Select ${label} for MOSS captions` })).toBeInTheDocument();
    for (const label of ["Cap gif", "Cap avif"]) expect(screen.queryByRole("checkbox", { name: `Select ${label} for MOSS captions` })).not.toBeInTheDocument();
    expect(screen.getByText(/PNG, JPEG and WebP only\. Animated WebP is captioned from its first frame\. 2 other image formats are not selectable\./)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Select visible" }));
    expect(screen.getByText("3 images selected")).toBeInTheDocument();
  });

  it("creates a separate MOSS caption job from explicitly selected Generated image pins", async () => {
    const mossClient = createMossClient();
    const createJob = vi.spyOn(mossClient, "createJob");
    render(<LibraryWorkspace mossCaptionApiClient={mossClient} generated={[{
      id: "out_moss_a",
      outputVersionId: "outv_moss_caption_123456",
      assetId: "ast_moss_caption_123456",
      title: "MOSS portrait",
      mediaType: "picture",
      checksum: "c".repeat(64),
      backingAssetChecksum: "b".repeat(64),
      contentUrl: "/api/v1/assets/ast_moss_caption_123456/content",
    }]} />);

    fireEvent.click(screen.getByRole("button", { name: "Select" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select MOSS portrait" }));
    fireEvent.click(screen.getByRole("button", { name: "Caption images with MOSS" }));
    expect(await screen.findByRole("dialog", { name: "MOSS Caption" })).toBeInTheDocument();
    expect(within(screen.getByRole("dialog", { name: "MOSS Caption" })).getByText("MOSS portrait")).toBeInTheDocument();
    expect(screen.queryByRole("dialog", { name: "Send to LoRA Dataset" })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Check server caption capability" }));
    expect(await screen.findByText("Verified caption profile")).toBeInTheDocument();
    expect(screen.getByText(/never replace an existing caption/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Create caption job" }));
    await waitFor(() => expect(createJob).toHaveBeenCalledTimes(1));
    expect(createJob.mock.calls[0]?.[0]).toMatchObject({
      profileId: "server_profile_caption",
      sources: [{ sourceType: "output_version", sourceId: "outv_moss_caption_123456", checksum: "b".repeat(64) }],
    });
    expect(await screen.findByText("A portrait in a bright room.", { exact: false })).toBeInTheDocument();
  });

  it("keeps MOSS caption dialog focus inside, closes on Escape and restores the opener", async () => {
    render(<LibraryWorkspace mossCaptionApiClient={createMossClient()} generated={[{
      id: "out_moss_focus",
      outputVersionId: "outv_moss_focus_123456",
      assetId: "ast_moss_focus_123456",
      title: "MOSS focus",
      mediaType: "picture",
      checksum: "c".repeat(64),
      backingAssetChecksum: "b".repeat(64),
      contentUrl: "/api/v1/assets/ast_moss_focus_123456/content",
    }]} />);

    fireEvent.click(screen.getByRole("button", { name: "Select" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select MOSS focus" }));
    const opener = screen.getByRole("button", { name: "Caption images with MOSS" });
    opener.focus();
    fireEvent.click(opener);
    const dialog = await screen.findByRole("dialog", { name: "MOSS Caption" });
    await waitFor(() => expect(dialog.contains(document.activeElement)).toBe(true));
    const last = Array.from(dialog.querySelectorAll<HTMLElement>("button:not(:disabled), input:not(:disabled)")).at(-1)!;
    last.focus();
    fireEvent.keyDown(window, { key: "Tab" });
    expect(dialog.contains(document.activeElement)).toBe(true);

    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "MOSS Caption" })).not.toBeInTheDocument());
    await waitFor(() => expect(document.activeElement).toBe(opener));
  });

  it("wraps MOSS caption dialog Tab through summary and skips the closed sidecar file input", async () => {
    const generated = ["a", "b"].map((key, index) => ({
      id: `out_moss_tab_${key}`,
      outputVersionId: `outv_moss_tab_${key}_123456`,
      assetId: `ast_moss_tab_${key}_123456`,
      title: `MOSS tab ${key}`,
      mediaType: "picture" as const,
      checksum: String(index).repeat(64),
      backingAssetChecksum: "b".repeat(64),
      contentUrl: `/api/v1/assets/ast_moss_tab_${key}_123456/content`,
    }));
    render(<LibraryWorkspace mossCaptionApiClient={createMossClient()} generated={generated} />);
    fireEvent.click(screen.getByRole("button", { name: "Select" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select MOSS tab a" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select MOSS tab b" }));
    fireEvent.click(screen.getByRole("button", { name: "Caption images with MOSS" }));
    const dialog = await screen.findByRole("dialog", { name: "MOSS Caption" });
    const details = dialog.querySelector("details")!;
    const summary = details.querySelector("summary")!;
    const fileInput = details.querySelector<HTMLInputElement>("input[type=file]")!;
    expect(details.open).toBe(false);
    const visible = () => Array.from(dialog.querySelectorAll<HTMLElement>("button:not(:disabled), input:not(:disabled), select:not(:disabled), summary")).filter((el) => el !== fileInput || details.open);
    const last = visible().at(-1)!;
    last.focus();
    fireEvent.keyDown(window, { key: "Tab" });
    expect(document.activeElement).toBe(visible()[0]);
    expect(document.activeElement).not.toBe(fileInput);
    visible()[0].focus();
    fireEvent.keyDown(window, { key: "Tab", shiftKey: true });
    expect(document.activeElement).toBe(last);
    expect(visible()).toContain(summary);
  });

  it("reuses the same idempotency key when retrying an uncertain job creation", async () => {
    const createJob = vi.fn()
      .mockRejectedValueOnce(new MossCaptionApiError(502, "transport_error", "The caption request could not be completed."))
      .mockResolvedValueOnce({ jobId: "mcp_job_saved_123456789" });
    const mossClient = createMossClient({ createJob });
    render(<LibraryWorkspace mossCaptionApiClient={mossClient} generated={[{
      id: "out_moss_retry",
      outputVersionId: "outv_moss_retry_123456",
      assetId: "ast_moss_retry_123456",
      title: "Retry portrait",
      mediaType: "picture",
      checksum: "c".repeat(64),
      backingAssetChecksum: "b".repeat(64),
    }]} />);
    fireEvent.click(screen.getByRole("button", { name: "Select" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select Retry portrait" }));
    fireEvent.click(screen.getByRole("button", { name: "Caption images with MOSS" }));
    fireEvent.click(screen.getByRole("button", { name: "Check server caption capability" }));
    await screen.findByText("Verified caption profile");

    fireEvent.click(screen.getByRole("button", { name: "Create caption job" }));
    await screen.findByRole("alert");
    fireEvent.click(screen.getByRole("button", { name: "Create caption job" }));
    await waitFor(() => expect(createJob).toHaveBeenCalledTimes(2));
    expect(createJob.mock.calls[1]?.[0].idempotencyKey).toBe(createJob.mock.calls[0]?.[0].idempotencyKey);
  });

  it("keeps the created job id when its first detail read fails", async () => {
    const mossClient = createMossClient({
      getJob: vi.fn()
        .mockRejectedValueOnce(new MossCaptionApiError(503, "temporarily_unavailable", "The caption request could not be completed."))
        .mockResolvedValueOnce(mossJob()),
    });
    render(<LibraryWorkspace mossCaptionApiClient={mossClient} generated={[{
      id: "out_moss_detail_retry",
      outputVersionId: "outv_moss_detail_retry_123456",
      assetId: "ast_moss_detail_retry_123456",
      title: "Status retry portrait",
      mediaType: "picture",
      checksum: "c".repeat(64),
      backingAssetChecksum: "b".repeat(64),
    }]} />);
    fireEvent.click(screen.getByRole("button", { name: "Select" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select Status retry portrait" }));
    fireEvent.click(screen.getByRole("button", { name: "Caption images with MOSS" }));
    fireEvent.click(screen.getByRole("button", { name: "Check server caption capability" }));
    await screen.findByText("Verified caption profile");
    fireEvent.click(screen.getByRole("button", { name: "Create caption job" }));
    const retry = await screen.findByRole("button", { name: "Retry loading its status" });
    expect(mossClient.createJob).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/mcp_job_saved_123456789/)).toBeInTheDocument();
    fireEvent.click(retry);
    expect(await screen.findByRole("region", { name: "Saved caption results" })).toBeInTheDocument();
    expect(mossClient.createJob).toHaveBeenCalledTimes(1);
  });

  it("shows unavailable when no server caption profile is configured", async () => {
    const unavailable = createMossClient({ capabilities: vi.fn().mockResolvedValue({ enabled: false, profiles: [], reason: "No verified caption profile is available.", promptRevision: "", maxSources: 4 }) });
    render(<LibraryWorkspace mossCaptionApiClient={unavailable} generated={[{
      id: "out_moss_unavailable",
      outputVersionId: "outv_moss_unavailable_123456",
      title: "Unavailable portrait",
      mediaType: "picture",
      checksum: "c".repeat(64),
      backingAssetChecksum: "b".repeat(64),
      contentUrl: "/api/v1/assets/ast_moss_unavailable/content",
    }]} />);
    fireEvent.click(screen.getByRole("button", { name: "Select" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select Unavailable portrait" }));
    fireEvent.click(screen.getByRole("button", { name: "Caption images with MOSS" }));
    fireEvent.click(screen.getByRole("button", { name: "Check server caption capability" }));
    expect(await screen.findByText("No verified caption profile is available.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Create caption job" })).not.toBeInTheDocument();
    expect(unavailable.createJob).not.toHaveBeenCalled();
  });

  it("requires generated video selections to be cleared before captioning", async () => {
    const mossClient = createMossClient();
    render(<LibraryWorkspace mossCaptionApiClient={mossClient} generated={[
      { id: "out_moss_image", outputVersionId: "outv_moss_image_123456", title: "Still image", mediaType: "picture", checksum: "a".repeat(64), backingAssetChecksum: "b".repeat(64) },
      { id: "out_moss_video", outputVersionId: "outv_moss_video_123456", title: "Motion clip", mediaType: "video", checksum: "b".repeat(64) },
    ]} />);
    fireEvent.click(screen.getByRole("button", { name: "Select" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select Still image" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select Motion clip" }));
    expect(screen.getByRole("button", { name: "Caption images with MOSS" })).toBeDisabled();
    expect(screen.getByText(/Clear selected videos or audio/)).toBeInTheDocument();
    expect(mossClient.createJob).not.toHaveBeenCalled();
  });

  it("shows saved partial caption jobs without reporting full success", async () => {
    const partial = mossJob({
      status: "partial_failed",
      counts: { total: 2, queued: 0, running: 0, succeeded: 1, failed: 1, cancelled: 0 },
      items: [
        mossJob().items[0]!,
        { ...mossJob().items[0]!, itemId: "mci_item_failed_123456789", sourceId: "ast_moss_caption_failed", status: "failed", result: null, errorCode: "caption_unavailable" },
      ],
    });
    const mossClient = createMossClient({ listJobs: vi.fn().mockResolvedValue([mossJobSummary({ status: "partial_failed", counts: partial.counts })]), getJob: vi.fn().mockResolvedValue(partial) });
    render(<LibraryWorkspace mossCaptionApiClient={mossClient} generated={[{
      id: "out_moss_history",
      outputVersionId: "outv_moss_history_123456",
      title: "History portrait",
      mediaType: "picture",
      checksum: "d".repeat(64),
      backingAssetChecksum: "b".repeat(64),
      contentUrl: "/api/v1/assets/ast_moss_history/content",
    }]} />);
    fireEvent.click(screen.getByRole("button", { name: "Select" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select History portrait" }));
    fireEvent.click(screen.getByRole("button", { name: "Caption images with MOSS" }));
    fireEvent.click(await screen.findByRole("button", { name: "Saved jobs" }));
    fireEvent.click(await screen.findByRole("button", { name: "Open results" }));
    const detail = await screen.findByRole("region", { name: "Saved caption results" });
    expect(detail.querySelector("header p")).toHaveTextContent("Partially failed");
    expect(detail).toHaveTextContent("Failed");
    expect(detail).not.toHaveTextContent("Partially failed · 2/2 images");
  });

  it("resumes, cancels, and exports persisted caption job results", async () => {
    const partial = mossJob({
      status: "partial_failed",
      counts: { total: 2, queued: 0, running: 0, succeeded: 1, failed: 1, cancelled: 0 },
      items: [mossJob().items[0]!, { ...mossJob().items[0]!, itemId: "mci_item_failed_123456789", status: "failed", result: null }],
    });
    const mossClient = createMossClient({
      listJobs: vi.fn().mockResolvedValue([mossJobSummary({ status: "partial_failed", counts: partial.counts })]),
      getJob: vi.fn().mockResolvedValue(partial),
      resumeJob: vi.fn().mockResolvedValue(mossJob({ status: "running", counts: { total: 2, queued: 0, running: 1, succeeded: 1, failed: 0, cancelled: 0 }, items: partial.items.map((item) => item.status === "failed" ? { ...item, status: "running" as const } : item) })),
      cancelJob: vi.fn().mockResolvedValue(mossJob({ status: "cancel_requested", counts: { total: 2, queued: 0, running: 1, succeeded: 1, failed: 0, cancelled: 0 }, items: partial.items })),
    });
    const originalCreate = Object.getOwnPropertyDescriptor(URL, "createObjectURL");
    const originalRevoke = Object.getOwnPropertyDescriptor(URL, "revokeObjectURL");
    Object.defineProperty(URL, "createObjectURL", { configurable: true, value: vi.fn().mockReturnValue("blob:moss-caption-export") });
    Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: vi.fn() });
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
    try {
      render(<MossCaptionPanel sources={[{ sourceType: "asset", sourceId: "ast_moss_caption_123456", checksum: "b".repeat(64), label: "Portrait" }]} apiClient={mossClient} onClose={vi.fn()} />);
      fireEvent.click(await screen.findByRole("button", { name: "Saved jobs" }));
      fireEvent.click(await screen.findByRole("button", { name: "Open results" }));
      const detail = await screen.findByRole("region", { name: "Saved caption results" });
      expect(detail.querySelector("header p")).toHaveTextContent("Partially failed");
      fireEvent.click(screen.getByRole("button", { name: "sd-scripts ZIP" }));
      await waitFor(() => expect(mossClient.exportJob).toHaveBeenCalledWith(partial.jobId, "sd_scripts"));
      fireEvent.click(screen.getByRole("button", { name: "Resume failed items" }));
      await waitFor(() => expect(mossClient.resumeJob).toHaveBeenCalledWith(partial.jobId));
      fireEvent.click(await screen.findByRole("button", { name: "Cancel job" }));
      await waitFor(() => expect(mossClient.cancelJob).toHaveBeenCalledWith(partial.jobId));
      expect(click).toHaveBeenCalledTimes(1);
    } finally {
      click.mockRestore();
      if (originalCreate) Object.defineProperty(URL, "createObjectURL", originalCreate); else Reflect.deleteProperty(URL, "createObjectURL");
      if (originalRevoke) Object.defineProperty(URL, "revokeObjectURL", originalRevoke); else Reflect.deleteProperty(URL, "revokeObjectURL");
    }
  });

  it("imports a checksum-matched local sidecar and re-exports it without more client calls", async () => {
    const mossClient = createMossClient();
    const localSidecar = {
      schema: "generation-studio.moss-image-caption",
      schemaVersion: 1,
      source: { sha256: asset.checksum },
      model: { profileId: "caption_profile_1", modelRevision: "model_rev_8" },
      promptRevision: "prompt_rev_8",
      captions: mossCaptions,
    };
    const file = new File([JSON.stringify(localSidecar)], "portrait.json", { type: "application/json" });
    const originalCreate = Object.getOwnPropertyDescriptor(URL, "createObjectURL");
    const originalRevoke = Object.getOwnPropertyDescriptor(URL, "revokeObjectURL");
    const createObjectURL = vi.fn().mockReturnValue("blob:moss-caption-test");
    Object.defineProperty(URL, "createObjectURL", { configurable: true, value: createObjectURL });
    Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: vi.fn() });
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
    try {
      render(<LibraryWorkspace mossCaptionApiClient={mossClient} assets={[asset]} />);
      fireEvent.click(screen.getByRole("tab", { name: /Assets/i }));
      fireEvent.click(screen.getByRole("checkbox", { name: "Select Reference portrait for MOSS captions" }));
      fireEvent.click(screen.getByRole("button", { name: "Caption selected" }));
      expect(await screen.findByRole("dialog", { name: "MOSS Caption" })).toBeInTheDocument();
      const input = screen.getByLabelText("Choose JSON sidecar") as HTMLInputElement;
      fireEvent.change(input, { target: { files: [file] } });
      expect(await screen.findByText("Validated sidecar for Reference portrait")).toBeInTheDocument();
      const callsBeforeExport = [mossClient.capabilities, mossClient.createJob, mossClient.listJobs, mossClient.getJob, mossClient.resumeJob, mossClient.cancelJob, mossClient.exportJob].reduce((total, method) => total + vi.mocked(method).mock.calls.length, 0);
      expect(callsBeforeExport).toBe(0);

      fireEvent.click(screen.getByRole("button", { name: "Download .txt" }));
      fireEvent.click(screen.getByRole("button", { name: "Download JSON" }));
      expect(createObjectURL).toHaveBeenCalledTimes(2);
      expect(click).toHaveBeenCalledTimes(2);
      const callsAfterExport = [mossClient.capabilities, mossClient.createJob, mossClient.listJobs, mossClient.getJob, mossClient.resumeJob, mossClient.cancelJob, mossClient.exportJob].reduce((total, method) => total + vi.mocked(method).mock.calls.length, 0);
      expect(callsAfterExport).toBe(0);
      expect(mossClient.createJob).not.toHaveBeenCalled();
    } finally {
      click.mockRestore();
      if (originalCreate) Object.defineProperty(URL, "createObjectURL", originalCreate); else Reflect.deleteProperty(URL, "createObjectURL");
      if (originalRevoke) Object.defineProperty(URL, "revokeObjectURL", originalRevoke); else Reflect.deleteProperty(URL, "revokeObjectURL");
    }
  });

  it("bootstraps the authenticated IIB session only when Browser is opened", async () => {
    const openSession = vi.fn().mockResolvedValue({ enabled: true, available: true, path: "/iib" });
    render(<LibraryWorkspace iibApiClient={{ status: vi.fn(), openSession }} />);
    expect(openSession).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("tab", { name: "画像ブラウザ" }));
    await waitFor(() => expect(openSession).toHaveBeenCalledTimes(1));
    const frame = await screen.findByTitle("画像・動画ブラウザ");
    expect(frame).toHaveAttribute("src", "/iib");
  });

  it("switches among Assets, Presets, and Templates without exposing ids", () => {
    const onAsset = vi.fn();
    render(<LibraryWorkspace assets={[asset]} presets={[{ id: "preset_1", label: "Editorial light" }]} templates={[{ id: "template_1", label: "Portrait sequence" }]} onSelectAsset={onAsset} />);
    fireEvent.click(screen.getByRole("tab", { name: /Assets/i }));
    expect(screen.getByText("Reference portrait")).toBeInTheDocument();
    expect(screen.queryByText("ast_test_library")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: /Presets/i }));
    expect(screen.getByText("Editorial light")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: /Templates/i }));
    expect(screen.getByText("Portrait sequence")).toBeInTheDocument();
  });

  it("reports an upload failure and recovers on a retry", async () => {
    const upload = vi.fn().mockRejectedValueOnce(new Error("offline")).mockResolvedValueOnce(undefined);
    render(<LibraryWorkspace onUploadAsset={upload} />);
    fireEvent.click(screen.getByRole("tab", { name: /Assets/i }));
    const input = document.querySelector("input[type='file']") as HTMLInputElement;
    fireEvent.change(input, { target: { files: [new File(["x"], "reference.png", { type: "image/png" })] } });
    expect(await screen.findByRole("alert")).toBeInTheDocument();
    fireEvent.change(input, { target: { files: [new File(["x"], "reference.png", { type: "image/png" })] } });
    expect(upload).toHaveBeenCalledTimes(2);
  });

  it("素材カードと素材のみの件数を表示し、テキストも閲覧できる", async () => {
    const client = createFakeVariationProgramApiClient();
    await client.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "characters/mina", label: "ミナ（青ジャケット）", handle: "ミナ", materialCategory: "character", templateSource: "blue jacket, portrait", referenceAssets: [{ assetId: asset.assetId, checksum: asset.checksum, role: "primary" }] });
    await client.createComponent({ componentKind: "fragment", namespacePath: "snippets/text", label: "テキスト素材の検証", templateSource: "soft light" });
    render(<LibraryWorkspace assets={[asset]} variationProgramApiClient={client} />);
    const tab = screen.getByRole("tab", { name: /Materials|素材/i });
    await waitFor(() => expect(tab).toHaveTextContent("1"));
    fireEvent.click(tab);
    const card = document.querySelector(".material-card") as HTMLElement;
    expect(within(card).getByRole("heading", { name: "ミナ（青ジャケット）" })).toBeInTheDocument();
    expect(within(card).getByText("@ミナ")).toBeInTheDocument();
    expect(within(card).getByText("キャラ")).toBeInTheDocument();
    expect(within(card).queryByRole("button", { name: /Mark viewed|Download/ })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: "テキスト" }));
    expect(screen.getAllByRole("heading", { name: "テキスト素材の検証" }).some(heading => heading.closest(".material-card"))).toBe(true);
  });

  it("keeps Generation Presets and Prompt Library as distinct simple surfaces", async () => {
    const onComponent = vi.fn();
    render(<LibraryWorkspace presets={[{ id: "preset_visible", label: "Editorial light" }]} variationProgramApiClient={createFakeVariationProgramApiClient()} onSelectPromptComponent={onComponent} />);
    fireEvent.click(screen.getByRole("tab", { name: /Presets/i }));
    expect(screen.getByRole("heading", { name: "Generation Presets" })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Prompt Library" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: /Materials|素材/i }));
    fireEvent.click(screen.getByText("Prompt Library の作成・Import / Export"));
    expect(await screen.findByRole("heading", { name: "Prompt Library" })).toBeInTheDocument();
    expect(screen.getByText("Snippet")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Type"), { target: { value: "snippet" } });
    fireEvent.change(screen.getByPlaceholderText("e.g. Warm smile"), { target: { value: "Warm light" } });
    fireEvent.change(screen.getByPlaceholderText("Describe the reusable prompt part"), { target: { value: "warm window light" } });
    fireEvent.click(screen.getByRole("button", { name: "Save Prompt Library item" }));
    await waitFor(() => expect(screen.getByText("Prompt Library item saved.")).toBeInTheDocument());
    expect(screen.getByText("Warm light")).toBeInTheDocument();
  });

  it("round-trips a server-safe one-of-lines export without double-wrapping", () => {
    const parsed = parsePromptLibraryImport(JSON.stringify({
      schema: "generation-studio-prompt-library/v1",
      components: [{ label: "Choice", namespacePath: "snippets/choice", componentKind: "fragment", templateSource: "{red|blue}", metadata: { kind: "generic", mode: "one-of-lines" } }],
    }));
    expect(parsed.valid).toBe(true);
    expect(parsed.items[0]?.templateSource).toBe("{red|blue}");
  });

  it("drops unknown imported metadata with a visible warning", () => {
    const parsed = parsePromptLibraryImport(JSON.stringify({
      schema: "generation-studio-prompt-library/v1",
      components: [{ label: "Legacy", namespacePath: "snippets/legacy", componentKind: "fragment", templateSource: "soft light", metadata: { kind: "generic", mode: "literal", unexpected: "ignored" } }],
    }));
    expect(parsed.valid).toBe(true);
    expect(parsed.items[0]?.metadata).toEqual({ kind: "generic", mode: "literal" });
    expect(parsed.warnings.join(" ")).toMatch(/unsupported metadata fields/i);
  });

  it("imports NovelAI Prompt Preset Manager maps as safe snippets", () => {
    const parsed = parsePromptLibraryImport(JSON.stringify({
      "Soft tags": "masterpiece, cinematic light",
      "Hair choices": "red hair\nblue hair",
    }));
    expect(parsed.valid).toBe(true);
    expect(parsed.warnings.join(" ")).toMatch(/NovelAI Prompt Preset/i);
    expect(parsed.items).toHaveLength(2);
    expect(parsed.items[0]).toMatchObject({ componentKind: "fragment", namespacePath: "imports/novelai/soft-tags", templateSource: "masterpiece, cinematic light" });
    expect(parsed.items[1]).toMatchObject({ componentKind: "fragment", namespacePath: "imports/novelai/hair-choices", templateSource: "{red hair|blue hair}", metadata: { mode: "one-of-lines" } });
  });

  it("rejects prompt imports that contain URLs or filesystem model paths", () => {
    const parsed = parsePromptLibraryImport(JSON.stringify({
      schema: "generation-studio-prompt-library/v1",
      components: [{ label: "Unsafe", namespacePath: "snippets/unsafe", componentKind: "fragment", templateSource: "https://example.invalid/model.safetensors" }],
    }));
    expect(parsed.valid).toBe(false);
    expect(parsed.errors.join(" ")).toMatch(/secret, URL, or filesystem path/i);
  });

  it("rejects duplicate namespaces before any import mutation", () => {
    const parsed = parsePromptLibraryImport(JSON.stringify({
      schema: "generation-studio-prompt-library/v1",
      components: [
        { label: "One", namespacePath: "snippets/same", componentKind: "fragment", templateSource: "one" },
        { label: "Two", namespacePath: "snippets/same", componentKind: "fragment", templateSource: "two" },
      ],
    }));
    expect(parsed.valid).toBe(false);
    expect(parsed.errors.join(" ")).toMatch(/duplicate folder or namespace/i);
  });

  it("omits legacy Prompt Library rows with unsafe source text on export", () => {
    const exported = serializePromptLibrary([{
      componentId: "vpc_unsafe01",
      namespacePath: "snippets/unsafe",
      componentKind: "fragment",
      status: "active",
      latestRevisionId: "vpcr_unsafe01",
      latestRevision: {
        componentRevisionId: "vpcr_unsafe01",
        componentId: "vpc_unsafe01",
        revision: 1,
        label: "Legacy",
        templateSource: "C:/models/secret.safetensors",
        positiveSegments: [],
        negativeTemplateSource: "",
        parameters: {},
        exports: {},
        compatibility: { provides: [], requiresAll: [], requiresAny: [], excludes: [] },
        metadata: {},
        baseWeight: 1,
        qualityScore: 0.5,
        checksum: "a".repeat(64),
        immutable: true,
        createdAt: new Date().toISOString(),
      },
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    }]);
    expect(exported).not.toContain("safetensors");
    expect(JSON.parse(exported).components).toEqual([]);
  });
});
