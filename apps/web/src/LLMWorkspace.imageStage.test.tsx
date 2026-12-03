import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LLMWorkspace, type LLMWorkspaceProps } from "./LLMWorkspace";
import * as imageComposerModule from "./ImageGenerationComposer";
import { createFakeImageGenerationApiClient, normalizeImageGenerationJob } from "./api/imageGenerationClient";
import { createFakeLLMApiClient } from "./api/llmClient";
import { resolveImageRunOutput } from "./useImageGenerationStage";
import type { Job } from "./api/types";
import { useState } from "react";
import { createHttpAssistantEditingApiClient } from "./api/assistantEditingClient";
import type { CreationArtifact, CreationArtifactDraftState } from "./api/creationArtifactsClient";
import type { PreviewConversationBinding } from "./conversation/previewAdapter";

const queued: Job = { id: "run_regular", status: "queued", progress: 0, prompt: "A quiet park", profile: "Image generation", createdAt: "2026-10-04T00:00:00Z" };
const completed = normalizeImageGenerationJob({ job_id: queued.id, status: "succeeded", output_asset_ids: ["ast_regular"], output_version_ids: ["outv_regular"] });
const older = resolveImageRunOutput(normalizeImageGenerationJob({ job_id: "run_history", status: "succeeded", output_asset_ids: ["ast_history"], output_version_ids: ["outv_history"] }), [])!;
function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(done => { resolve = done; }); return { promise, resolve }; }
function props(): LLMWorkspaceProps & { imageGenerationApiClient: ReturnType<typeof createFakeImageGenerationApiClient> } {
  return { apiClient: createFakeLLMApiClient(), imageGenerationApiClient: createFakeImageGenerationApiClient(), projectScopeKey: "wsp_one:prj_one", prompt: "A quiet park", setPrompt: vi.fn(), onManualGenerate: vi.fn(), onOpenLibrary: vi.fn(), onOpenGallery: vi.fn(), patterns: [], renderProfiles: [], createSurface: "image-generate", subtab: "compose", onImageJobChange: vi.fn(), allowSimulation: true };
}
async function generate() {
  await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
  fireEvent.click(screen.getByRole("button", { name: "Generate" }));
}
afterEach(() => { localStorage.clear(); });

describe("LLMWorkspace → 実Composer poll → MediaStage", () => {
  it("実PromptDraft応答とcontrol復元でRetry準備が同じCAS revisionを再利用する", async () => {
    const p = props();
    let stored: CreationArtifact = { id: "pdr_real_settings", media: "image", label: "Settings fixture", prompt: p.prompt, status: "edited", revisionId: "prv_settings_1", revisionChecksum: "a".repeat(64), revision: 1, references: [], settings: { provider_id: "manual", model_id: "manual", external_egress_approved: false, image_model_selection_id: "ims_fake_novelai_v5_full", width: 768, height: 1024, seed: 23 }, outputIds: [], outputCount: 0, createdAt: "", updatedAt: "" };
    const editing = createHttpAssistantEditingApiClient({ fetchImpl: async () => new Response(JSON.stringify({ artifact_id: stored.id, media: "image", current_revision_id: stored.revisionId, current_revision_checksum: stored.revisionChecksum, current_revision: { revision_id: stored.revisionId, media: "image", revision: stored.revision, checksum: stored.revisionChecksum, canonical_prompt: { media: "image", positive: stored.prompt, negative: "", subject: "", composition: "", lighting: "", constraints: [] }, settings: {}, references: stored.references }, settings: stored.settings, references: stored.references, revisions: [], output_ids: [] }), { status: 200 }) });
    let binding: PreviewConversationBinding | undefined;
    let update: (artifact: CreationArtifact) => void = () => undefined;
    const save = vi.fn(async (_artifact: CreationArtifact, prompt: string, state?: CreationArtifactDraftState) => {
      stored = { ...stored, ...state, prompt, references: state?.references ?? [], settings: state?.settings ?? {}, revision: stored.revision + 1, revisionId: `prv_settings_${stored.revision + 1}`, revisionChecksum: "b".repeat(64) };
      update(stored); return stored;
    });
    const initial = await editing.getArtifact(stored.id);
    function Harness() {
      const [artifact, setArtifact] = useState(stored); update = setArtifact;
      return <LLMWorkspace {...p} activeCreationArtifact={artifact} assistantArtifact={initial} assistantEditingApiClient={editing} onCreationArtifactSave={save} onPreviewConversationChange={value => { binding = value; }} />;
    }
    render(<Harness />);
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue(p.prompt));
    await waitFor(() => expect(binding).toBeDefined());
    let first!: Awaited<ReturnType<PreviewConversationBinding["prepare"]>>;
    await act(async () => { first = await binding!.prepare(); });
    const savedCount = save.mock.calls.length;
    expect(savedCount).toBeGreaterThan(0);
    expect(stored.settings).toMatchObject({ provider_id: "manual", model_id: "manual", external_egress_approved: false, width: 768, height: 1024 });
    let replay!: typeof first;
    await act(async () => { replay = await binding!.prepare(); });
    expect(save).toHaveBeenCalledTimes(savedCount);
    expect(replay.currentRevisionId).toBe(first.currentRevisionId);
    expect(replay.currentRevisionChecksum).toBe(first.currentRevisionChecksum);
  });
  it("Creationが無くても通常Generate後にクリック不要で中央へ正規画像を表示する", async () => {
    const p = props();
    const create = vi.spyOn(p.imageGenerationApiClient!, "createGeneration").mockResolvedValue(queued);
    p.imageGenerationApiClient.getGeneration = vi.fn(async () => completed);
    render(<LLMWorkspace {...p} />);
    const stage = screen.getByRole("region", { name: "Generated media stage" });
    expect(within(stage).getByText(/No image yet|画像はまだありません/)).toBeInTheDocument();
    await generate();
    await waitFor(() => expect(stage).toHaveAttribute("data-output-version-id", "outv_regular"), { timeout: 3000 });
    expect(create.mock.calls[0][0].creationArtifactPin).toBeUndefined();
    expect(within(stage).getByRole("img")).toHaveAttribute("src", "/api/v1/assets/ast_regular/content");
    expect(within(stage).queryByText(/No image yet|画像はまだありません/)).not.toBeInTheDocument();
    expect(p.onImageJobChange).toHaveBeenLastCalledWith(completed, { origin: "poll" });
  });
  it("自動Stage出力をComposerの明示選択として扱わない", async () => {
    const explicitFlags: boolean[] = [];
    const previewVersions: Array<string | undefined> = [];
    const originalComposer = imageComposerModule.ImageGenerationComposer;
    const spy = vi.spyOn(imageComposerModule, "ImageGenerationComposer").mockImplementation((composerProps) => {
      explicitFlags.push(composerProps.previewOutputIsExplicit === true);
      previewVersions.push(composerProps.previewOutput?.outputVersionId);
      return originalComposer(composerProps);
    });
    try {
      const p = props();
      vi.spyOn(p.imageGenerationApiClient!, "createGeneration").mockResolvedValue(queued);
      p.imageGenerationApiClient!.getGeneration = vi.fn(async () => completed);
      render(<LLMWorkspace {...p} />);
      await generate();
      await waitFor(() => expect(screen.getByRole("region", { name: "Generated media stage" })).toHaveAttribute("data-output-version-id", "outv_regular"), { timeout: 3000 });
      await waitFor(() => expect(previewVersions.at(-1)).toBe("outv_regular"));
      expect(explicitFlags.at(-1)).toBe(false);
    } finally {
      spy.mockRestore();
    }
  });
  it("未紐付けの新しいGenerate開始で明示Historyのoriginを解除する", async () => {
    const explicitFlags: boolean[] = [];
    const originalComposer = imageComposerModule.ImageGenerationComposer;
    const spy = vi.spyOn(imageComposerModule, "ImageGenerationComposer").mockImplementation((composerProps) => {
      explicitFlags.push(composerProps.previewOutputIsExplicit === true);
      return originalComposer(composerProps);
    });
    try {
      const p = props();
      vi.spyOn(p.imageGenerationApiClient!, "createGeneration").mockResolvedValue(queued);
      render(<LLMWorkspace {...p} historyOutputs={[older]} />);
      fireEvent.click(screen.getByRole("button", { name: "Preview output 1" }));
      expect(explicitFlags.at(-1)).toBe(true);
      await generate();
      await waitFor(() => expect(explicitFlags.at(-1)).toBe(false));
    } finally {
      spy.mockRestore();
    }
  });
  it("実Historyボタンの選択は後から完了したRunより優先する", async () => {
    const explicitFlags: boolean[] = [];
    const originalComposer = imageComposerModule.ImageGenerationComposer;
    const spy = vi.spyOn(imageComposerModule, "ImageGenerationComposer").mockImplementation((composerProps) => {
      explicitFlags.push(composerProps.previewOutputIsExplicit === true);
      return originalComposer(composerProps);
    });
    try {
      const p = props(); const pending = deferred<Job>();
      vi.spyOn(p.imageGenerationApiClient!, "createGeneration").mockResolvedValue(queued);
      const poll = vi.fn(async () => pending.promise);
      p.imageGenerationApiClient.getGeneration = poll;
      render(<LLMWorkspace {...p} historyOutputs={[older]} />);
      await generate();
      fireEvent.click(screen.getByRole("button", { name: "Preview output 1" }));
      const stage = screen.getByRole("region", { name: "Generated media stage" });
      expect(stage).toHaveAttribute("data-output-version-id", "outv_history");
      expect(explicitFlags.at(-1)).toBe(true);
      await waitFor(() => expect(poll).toHaveBeenCalled());
      await act(async () => pending.resolve(completed));
      expect(stage).toHaveAttribute("data-output-version-id", "outv_history");
      expect(within(stage).getByRole("img")).toHaveAttribute("src", "/api/v1/assets/ast_history/content");
    } finally {
      spy.mockRestore();
    }
  });
  it("同じAssetでも異なるOutputVersionのHistory選択をStageへ反映し、画像設定callbackを渡す", async () => {
    const p = props();
    const oldOutput = { ...older, runId: "run_shared_old", outputVersionId: "outv_shared_old", assetId: "ast_shared", checksum: "a".repeat(64), assetRoute: "/api/v1/assets/ast_shared/content", createdAt: "2026-10-04T00:00:00Z" };
    const newOutput = { ...oldOutput, runId: "run_shared_new", outputVersionId: "outv_shared_new", createdAt: "2026-10-05T00:00:00Z" };
    const load = vi.fn();
    const { container } = render(<LLMWorkspace {...p} historyOutputs={[oldOutput, newOutput]} onLoadImageOutputSettings={load} />);
    const stage = screen.getByRole("region", { name: "Generated media stage" });
    const oldButton = container.querySelector('[data-output-version-id="outv_shared_old"]') as HTMLElement;
    const newButton = container.querySelector('[data-output-version-id="outv_shared_new"]') as HTMLElement;
    expect(oldButton).toBeTruthy(); expect(newButton).toBeTruthy();
    fireEvent.click(oldButton);
    expect(stage).toHaveAttribute("data-asset-id", "ast_shared");
    expect(stage).toHaveAttribute("data-output-version-id", "outv_shared_old");
    fireEvent.click(newButton);
    expect(stage).toHaveAttribute("data-asset-id", "ast_shared");
    expect(stage).toHaveAttribute("data-output-version-id", "outv_shared_new");
    fireEvent.contextMenu(oldButton);
    fireEvent.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    expect(load).toHaveBeenCalledWith(oldOutput);
  });
});
