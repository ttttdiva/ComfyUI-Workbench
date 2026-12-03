import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import App from "./App";
import { createFakeCoreApiClient } from "./api/coreClient";
import type { CoreGalleryItem } from "./api/coreTypes";
import type { CreationArtifact, CreationArtifactsApiClient } from "./api/creationArtifactsClient";
import { createFakeImageGenerationApiClient, createHttpImageGenerationApiClient } from "./api/imageGenerationClient";
import type { Job } from "./api/types";
import { createSimulationAppProps } from "./test/createSimulationAppProps";

const response = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

describe("image History restore through the App boundary", () => {
  it("maps a backend Run DTO and restores the raw Gallery image in the normal Create UI", async () => {
    const user = userEvent.setup();
    const runId = "run_history_restore_12345678";
    const outputVersionId = "outv_history_restore_12345678";
    const assetId = "ast_history_restore_12345678";
    const checksum = "a".repeat(64);
    const modelId = "ims_history_restore_12345678";
    const loraId = "wad_history_restore_12345678";
    const calls: string[] = [];
    let responseChecksum = checksum;
    let responsePrompt = "History restored positive";
    let pendingResponse: Promise<void> | undefined;
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const url = String(input);
      calls.push(url);
      if (url.endsWith("/api/v1/image-generation/capabilities")) {
        return response({ enabled: true, available: true, configured: true, capabilities: [{ capability_id: "imgcap_history_restore", label: "History image", enabled: true, configured: true, verification: "verified", max_input_assets: 3 }] });
      }
      if (url.endsWith("/api/v1/image-generation/catalog")) {
        return response({ available: true, selections: [{ image_model_selection_id: modelId, label: "History model", available: true, issues: [], executor_kind: "comfy", controls: [{ id: "negative_prompt", label: "Negative prompt", type: "text" }], lora_options: [{ adapter_id: loraId, label: "History LoRA" }], max_loras: 4 }], defaults: { image_model_selection_id: modelId } });
      }
      if (url.endsWith(`/api/v1/jobs/${runId}`)) {
        await pendingResponse;
        return response({
          job_id: runId,
          status: "succeeded",
          progress: 1,
          prompt: "execution prompt",
          output_kind: "image",
          output_asset_ids: [assetId],
          output_asset_urls: [`/api/v1/assets/${assetId}/content`],
          output_version_ids: [outputVersionId],
          created_at: "2026-10-18T00:00:00Z",
          generation_snapshot: {
            model_selection_id: modelId,
            prompt: responsePrompt,
            negative_prompt: "History restored negative",
            settings: { seed: 73031003, steps: 28, cfg: 5.5, width: 1024, height: 1024 },
            lora_selections: [{ adapter_id: loraId, strength: 0.65, enabled: true }],
            image_save: { format: "jpeg", quality: 84, jpeg_background: "#c0d8ee" },
            postprocess: { status: "applied", output_checksum: responseChecksum },
          },
        });
      }
      return response({});
    });
    const imageGenerationApiClient = createHttpImageGenerationApiClient({ fetchImpl });
    const coreApiClient = createFakeCoreApiClient();
    coreApiClient.listJobsPage = vi.fn(async () => ({ items: [], hasMore: false }));
    coreApiClient.listGallery = vi.fn(async (): Promise<{ items: CoreGalleryItem[]; hasMore: boolean }> => ({ items: [{
      id: "gal_history_restore_12345678",
      outputVersionId,
      assetId,
      runId,
      checksum,
      favorite: false,
      stage: "final",
      mediaType: "picture" as const,
      mimeType: "image/jpeg",
      contentUrl: `/api/v1/assets/${assetId}/content`,
      createdAt: "2026-10-18T00:00:00Z",
    }], hasMore: false }));
    const creationArtifactsApiClient: CreationArtifactsApiClient = {
      list: vi.fn(async () => []),
      create: vi.fn(),
      rename: vi.fn(),
      save: vi.fn(),
    };

    render(<App {...createSimulationAppProps({ coreApiClient, imageGenerationApiClient, creationArtifactsApiClient })} />);
    await waitFor(() => expect(coreApiClient.listGallery).toHaveBeenCalled());

    const thumbnail = await screen.findByRole("button", { name: "Preview output 1" });
    fireEvent.contextMenu(thumbnail);
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));

    await waitFor(() => expect(calls).toContain(`/api/v1/jobs/${runId}`));
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("History restored positive"));
    expect(document.getElementById("image-negative-prompt")).toHaveValue("History restored negative");
    expect(screen.getAllByText("History model").length).toBeGreaterThan(0);
    expect(screen.getByRole("spinbutton", { name: "JPEG quality" })).toHaveValue(84);
    expect(screen.getByRole("spinbutton", { name: "Seed" })).toHaveValue(73031003);
    expect(screen.getAllByText("History LoRA").length).toBeGreaterThan(0);

    responseChecksum = "b".repeat(64);
    responsePrompt = "Sibling output must not restore";
    fireEvent.contextMenu(thumbnail);
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    await waitFor(() => expect(calls.filter((url) => url.endsWith(`/api/v1/jobs/${runId}`))).toHaveLength(2));
    await screen.findByText(/OutputVersion.*Asset.*checksum/);
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("History restored positive");

    responseChecksum = checksum;
    responsePrompt = "Delayed history prompt";
    let releaseHistory!: () => void;
    pendingResponse = new Promise<void>(resolve => { releaseHistory = resolve; });
    fireEvent.contextMenu(thumbnail);
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    await waitFor(() => expect(calls.filter(url => url.endsWith(`/api/v1/jobs/${runId}`))).toHaveLength(3));
    fireEvent.change(screen.getByRole("textbox", { name: "Positive Prompt" }), { target: { value: "Newer prompt edit" } });
    await act(async () => { releaseHistory(); });
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("Newer prompt edit");
  }, 30000);

  it("rejects a Creation restore when the fetched Run points at another immutable output", async () => {
    const user = userEvent.setup();
    const runId = "run_creation_identity_12345678";
    const artifact: CreationArtifact = {
      id: "pdr_creation_identity_12345678",
      media: "image",
      label: "Saved creation",
      prompt: "Keep current prompt",
      negative: "Keep current negative",
      status: "succeeded",
      revisionId: "prv_creation_identity_12345678",
      revisionChecksum: "a".repeat(64),
      revision: 1,
      references: [],
      settings: {},
      outputIds: ["outv_expected_12345678"],
      outputCount: 1,
      latestOutput: { media: "image", status: "succeeded", runId, outputVersionId: "outv_expected_12345678", assetId: "ast_expected_12345678", checksum: "a".repeat(64), createdAt: "2026-10-18T00:00:00Z", updatedAt: "2026-10-18T00:00:00Z" },
      createdAt: "2026-10-18T00:00:00Z",
      updatedAt: "2026-10-18T00:00:00Z",
    };
    const creationArtifactsApiClient: CreationArtifactsApiClient = {
      list: vi.fn(async () => [artifact]),
      create: vi.fn(),
      rename: vi.fn(),
      save: vi.fn(),
    };
    const imageGenerationApiClient = createFakeImageGenerationApiClient();
    imageGenerationApiClient.getGeneration = vi.fn(async (): Promise<Job> => ({
      id: runId,
      status: "succeeded" as const,
      progress: 100,
      prompt: "Sibling output",
      profile: "Image generation",
      createdAt: "2026-10-18T00:00:00Z",
      outputKind: "image" as const,
      outputVersionId: "outv_sibling_12345678",
      assetId: "ast_sibling_12345678",
      generationSnapshot: { modelSelectionId: "ims_fake_novelai_v45_full", settings: { seed: 1 }, prompt: "Sibling output" },
    }));
    const coreApiClient = createFakeCoreApiClient();
    coreApiClient.listJobsPage = vi.fn(async () => ({ items: [], hasMore: false }));
    coreApiClient.listGallery = vi.fn(async () => ({ items: [], hasMore: false }));

    render(<App {...createSimulationAppProps({ coreApiClient, imageGenerationApiClient, creationArtifactsApiClient, assistantArtifactId: artifact.id, assistantArtifactMedia: "image" })} />);
    await waitFor(() => expect(creationArtifactsApiClient.list).toHaveBeenCalled());
    const thumbnail = await screen.findByRole("button", { name: "Select Saved creation" });
    fireEvent.contextMenu(thumbnail);
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    await waitFor(() => expect(imageGenerationApiClient.getGeneration).toHaveBeenCalledWith(runId));
    await screen.findByText(/実行時設定snapshotがありません/);
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).not.toHaveValue("Sibling output");
  }, 30000);

  it("keeps shared-Asset image History rows when Run and OutputVersion differ", async () => {
    const user = userEvent.setup();
    const assetId = "ast_shared_history_12345678";
    const oldOutputVersionId = "outv_shared_old_12345678";
    const newOutputVersionId = "outv_shared_new_12345678";
    const readyJob: Job = {
      id: "run_shared_new_12345678",
      status: "succeeded",
      progress: 100,
      prompt: "New shared asset output",
      profile: "Image generation",
      createdAt: "2026-10-18T00:01:00Z",
      outputKind: "image",
      outputVersionId: newOutputVersionId,
      assetId,
      output: { assetRoute: `/api/v1/assets/${assetId}/content`, width: 1024, height: 1024, label: "New shared asset output" },
    };
    const coreApiClient = createFakeCoreApiClient();
    coreApiClient.listJobsPage = vi.fn(async () => ({ items: [readyJob], hasMore: false }));
    coreApiClient.listGallery = vi.fn(async (): Promise<{ items: CoreGalleryItem[]; hasMore: boolean }> => ({ items: [{
      id: "gal_shared_old_12345678",
      outputVersionId: oldOutputVersionId,
      runId: "run_shared_old_12345678",
      assetId,
      checksum: "a".repeat(64),
      favorite: false,
      stage: "final",
      mediaType: "picture",
      mimeType: "image/png",
      contentUrl: `/api/v1/assets/${assetId}/content`,
      createdAt: "2026-10-18T00:00:00Z",
    }], hasMore: false }));

    render(<App {...createSimulationAppProps({ coreApiClient })} />);
    await waitFor(() => expect(coreApiClient.listGallery).toHaveBeenCalled());
    await waitFor(() => {
      const outputVersions = Array.from(document.querySelectorAll(".workbench-thumbnail"))
        .map((item) => item.getAttribute("data-output-version-id"));
      expect(outputVersions).toEqual(expect.arrayContaining([oldOutputVersionId, newOutputVersionId]));
    });
    await user.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(素材|ライブラリ|Library)$/ }));
    expect(await screen.findByRole("tab", { name: /Generated/i })).toHaveTextContent("2");
  }, 30000);
});
