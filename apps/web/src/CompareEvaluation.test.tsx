import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CompareEvaluationPanel, COMPARE_STORAGE_KEY, galleryItemToCompareSource } from "./CompareEvaluation";
import type { CoreCompareSet, CoreGalleryItem } from "./api/coreTypes";
import type { CreativeMemoryApiClient, CreativeMemoryGoal } from "./api/creativeMemoryTypes";

const gallery: CoreGalleryItem[] = [
  { id: "gal_compare_a", outputVersionId: "outv_compare_a", assetId: "ast_compare_a", checksum: "a".repeat(64), stage: "final", favorite: false, thumbnailUrl: "/api/v1/assets/ast_compare_a/thumbnail", contentUrl: "/api/v1/assets/ast_compare_a/content", mediaType: "picture", createdAt: "2026-09-02T00:00:00Z" },
  { id: "gal_compare_b", outputVersionId: "outv_compare_b", assetId: "ast_compare_b", checksum: "b".repeat(64), stage: "final", favorite: false, thumbnailUrl: "/api/v1/assets/ast_compare_b/thumbnail", contentUrl: "/api/v1/assets/ast_compare_b/content", mediaType: "picture", createdAt: "2026-09-02T00:00:01Z" },
  { id: "gal_compare_c", assetId: "ast_compare_c", checksum: "c".repeat(64), stage: "draft", favorite: false, thumbnailUrl: "/api/v1/assets/ast_compare_c/thumbnail", contentUrl: "/api/v1/assets/ast_compare_c/content", mediaType: "picture", createdAt: "2026-09-02T00:00:02Z" },
];

function compareSet(winnerGalleryId?: string): CoreCompareSet {
  return {
    compareId: "cpr_compare_test",
    comparisonChecksum: "comparison-checksum-authority",
    sourceSnapshots: gallery.slice(0, 2).map((item) => ({ galleryId: item.id, sourceType: item.outputVersionId ? "output_version" : "asset", sourceId: item.outputVersionId ?? item.assetId!, checksum: item.checksum!, backingAssetId: item.assetId, outputVersionId: item.outputVersionId, stage: item.stage })),
    winnerGalleryId,
    winner: winnerGalleryId ? { galleryId: winnerGalleryId, sourceType: "output_version", sourceId: winnerGalleryId === gallery[0].id ? "outv_compare_a" : "outv_compare_b", checksum: winnerGalleryId === gallery[0].id ? "a".repeat(64) : "b".repeat(64) } : undefined,
    createdAt: "2026-09-02T00:00:03Z",
  };
}

beforeEach(() => window.localStorage.clear());
afterEach(() => window.localStorage.clear());

describe("CompareEvaluationPanel", () => {
  it("比較と評価の静的説明をクリック式ヘルプへまとめ、Escapeで操作元へ戻す", async () => {
    const user = userEvent.setup();
    const api = { createCompare: vi.fn(), getCompare: vi.fn().mockResolvedValue(compareSet()), saveCompareWinner: vi.fn() };
    render(<CompareEvaluationPanel galleryItems={gallery} apiClient={api} initialCompareId="cpr_compare_test" />);
    await screen.findByText("Comparison restored from the authenticated Studio scope.");
    expect(screen.queryByText(/Select two or more Gallery sources\./)).not.toBeInTheDocument();
    expect(screen.queryByText("Drag to pan · wheel or +/- to zoom")).not.toBeInTheDocument();

    const comparisonHelp = screen.getByRole("button", { name: "比較の説明" });
    await user.click(comparisonHelp);
    expect(await screen.findByText(/Select two or more Gallery sources\./)).toBeVisible();
    expect(screen.getByText("Drag to pan · wheel or +/- to zoom")).toBeVisible();
    await user.keyboard("{Escape}");
    expect(comparisonHelp).toHaveFocus();
    expect(screen.queryByText(/Select two or more Gallery sources\./)).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "評価の記録の説明" }));
    expect(await screen.findByText("Decision, notes, and dimensions are sent with the checksum-fenced winner receipt.")).toBeVisible();
    expect(screen.getByText("Comparison restored from the authenticated Studio scope.")).toBeVisible();
    expect(api.saveCompareWinner).not.toHaveBeenCalled();
  });

  it("carries authenticated Gallery scope into a direct compare source snapshot", () => {
    expect(galleryItemToCompareSource({ ...gallery[0], workspaceId: "wsp_compare_scope", projectId: "prj_compare_scope" })).toMatchObject({ workspaceId: "wsp_compare_scope", projectId: "prj_compare_scope" });
  });

  it("opens the requested comparison instead of an unrelated stored selection", async () => {
    window.localStorage.setItem(COMPARE_STORAGE_KEY, "cpr_unrelated");
    const api = { createCompare: vi.fn(), getCompare: vi.fn().mockResolvedValue(compareSet()), saveCompareWinner: vi.fn() };
    render(<CompareEvaluationPanel galleryItems={gallery} apiClient={api} initialCompareId="cpr_compare_test" />);
    expect(await screen.findByText("Comparison restored from the authenticated Studio scope.")).toBeInTheDocument();
    expect(api.getCompare).toHaveBeenCalledWith("cpr_compare_test");
    expect(api.createCompare).not.toHaveBeenCalled();
  });
  it("requires two canonical sources and saves a checksum-fenced winner", async () => {
    const created = compareSet();
    const saved = compareSet("gal_compare_b");
    const api = {
      createCompare: vi.fn().mockResolvedValue(created),
      getCompare: vi.fn().mockResolvedValue(created),
      saveCompareWinner: vi.fn().mockResolvedValue(saved),
    };
    render(<CompareEvaluationPanel galleryItems={gallery} apiClient={api} />);

    const openButton = screen.getByRole("button", { name: "Open two-up compare" });
    expect(openButton).toBeDisabled();
    fireEvent.click(screen.getByRole("checkbox", { name: /gal_compare_a/i }));
    expect(openButton).toBeDisabled();
    fireEvent.click(screen.getByRole("checkbox", { name: /gal_compare_b/i }));
    expect(openButton).toBeEnabled();
    fireEvent.click(openButton);

    expect(await screen.findByText("Comparison saved with immutable source snapshots.")).toBeInTheDocument();
    expect(screen.getAllByTestId("compare-viewport")).toHaveLength(2);
    expect(screen.getAllByText(/Server checksum/)).toHaveLength(2);
    expect(screen.getByText("comparison-checksum-authority")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Zoom in" }));
    expect(screen.getAllByTestId("compare-viewport").every((element) => element.getAttribute("data-compare-zoom") === "1.25")).toBe(true);
    fireEvent.click(screen.getByRole("radio", { name: /Choose .*gal_compare_b.*winner/i }));
    fireEvent.click(screen.getByRole("button", { name: "Save winner to Evaluation" }));
    await waitFor(() => expect(api.saveCompareWinner).toHaveBeenCalledWith("cpr_compare_test", expect.objectContaining({ galleryId: "gal_compare_b", expectedComparisonChecksum: "comparison-checksum-authority" })));
    expect(await screen.findByText("Winner saved to Evaluation with the server checksum fence.")).toBeInTheDocument();
    expect(screen.getByText("A winner is saved for this immutable comparison.")).toBeInTheDocument();
    expect(window.localStorage.getItem(COMPARE_STORAGE_KEY)).toBe("cpr_compare_test");
  });

  it("restores the durable comparison after reload and leaves viewport local", async () => {
    window.localStorage.setItem(COMPARE_STORAGE_KEY, "cpr_compare_test");
    const loaded = compareSet("gal_compare_a");
    const api = { createCompare: vi.fn(), getCompare: vi.fn().mockResolvedValue(loaded), saveCompareWinner: vi.fn() };
    render(<CompareEvaluationPanel galleryItems={gallery} apiClient={api} />);
    expect(await screen.findByText("Comparison restored from the authenticated Studio scope.")).toBeInTheDocument();
    expect(api.getCompare).toHaveBeenCalledWith("cpr_compare_test");
    expect(screen.getAllByTestId("compare-pane")).toHaveLength(2);
    expect(screen.getAllByTestId("compare-viewport").every((element) => element.getAttribute("data-compare-zoom") === "1")).toBe(true);
    expect(screen.getByRole("radio", { name: /Choose .*gal_compare_a.*winner/i })).toBeChecked();
  });

  it("hydrates verified image generation facts for each compare source without accepting a mismatched Run", async () => {
    const loaded = compareSet();
    loaded.sourceSnapshots = loaded.sourceSnapshots.map((source, index) => ({ ...source, runId: `run_compare_${index}`, outputVersionId: source.outputVersionId }));
    const api = { createCompare: vi.fn(), getCompare: vi.fn().mockResolvedValue(loaded), saveCompareWinner: vi.fn() };
    const imageApi = {
      getGeneration: vi.fn(async (runId: string) => ({ id: runId, status: "succeeded", progress: 100, prompt: "actual studio prompt", profile: "SDXL", seed: 42, createdAt: "2026-09-02T00:00:00Z", outputVersionId: runId === "run_compare_0" ? "outv_compare_a" : "outv_compare_b", generationSnapshot: { modelSelectionId: "ims_public_sdxl", prompt: "actual studio prompt", negativePrompt: "actual negative", settings: { seed: 123, hires_enabled: true, hires_steps: 24, lora_1_enabled: false }, loraSelections: [{ adapterId: "wad_public_style", strength: 0.8, enabled: false }] } })) ,
    } as never;
    render(<CompareEvaluationPanel galleryItems={gallery} apiClient={api} imageGenerationApiClient={imageApi} initialCompareId="cpr_compare_test" />);
    expect(await screen.findByText("Comparison restored from the authenticated Studio scope.")).toBeInTheDocument();
    expect(await screen.findAllByText("actual studio prompt")).toHaveLength(2);
    expect(screen.getAllByText("actual negative")).toHaveLength(2);
    expect(screen.getAllByText("ims_public_sdxl")).toHaveLength(2);
    expect(screen.getAllByText("123")).toHaveLength(2);
    expect(screen.getAllByText("42")).toHaveLength(2);
    expect(screen.getAllByText(/hires_enabled=true/)).toHaveLength(2);
    expect(screen.getAllByText(/wad_public_style × 0.8 · disabled/)).toHaveLength(2);
    expect(screen.queryByText(/lora_1_enabled/)).not.toBeInTheDocument();
  });

  it("renders an explicitly empty verified negative prompt as なし", async () => {
    const loaded = compareSet();
    loaded.sourceSnapshots = loaded.sourceSnapshots.map((source, index) => ({ ...source, runId: `run_empty_negative_${index}`, outputVersionId: source.outputVersionId }));
    const api = { createCompare: vi.fn(), getCompare: vi.fn().mockResolvedValue(loaded), saveCompareWinner: vi.fn() };
    const imageApi = { getGeneration: vi.fn(async (runId: string) => ({ id: runId, status: "succeeded", progress: 100, prompt: "actual studio prompt", profile: "SDXL", createdAt: "2026-09-02T00:00:00Z", outputVersionId: runId === "run_empty_negative_0" ? "outv_compare_a" : "outv_compare_b", generationSnapshot: { prompt: "actual studio prompt", negativePrompt: "", settings: {} } })) } as never;
    render(<CompareEvaluationPanel galleryItems={gallery} apiClient={api} imageGenerationApiClient={imageApi} initialCompareId="cpr_compare_test" />);
    expect(await screen.findByText("Comparison restored from the authenticated Studio scope.")).toBeInTheDocument();
    expect(await screen.findAllByText("actual studio prompt")).toHaveLength(2);
    expect(screen.getAllByText("なし")).toHaveLength(2);
  });

  it("renders persisted postprocess step order without filling the compare Stage metadata", async () => {
    const loaded = compareSet();
    loaded.sourceSnapshots = loaded.sourceSnapshots.map((source, index) => ({ ...source, runId: `run_step_order_${index}`, stage: undefined, stageId: undefined }));
    const api = { createCompare: vi.fn(), getCompare: vi.fn().mockResolvedValue(loaded), saveCompareWinner: vi.fn() };
    const imageApi = {
      getGeneration: vi.fn(async (runId: string) => ({
        id: runId,
        status: "succeeded",
        progress: 100,
        prompt: "actual studio prompt",
        profile: "SDXL",
        createdAt: "2026-09-02T00:00:00Z",
        outputVersionId: runId === "run_step_order_0" ? "outv_compare_a" : "outv_compare_b",
        generationSnapshot: {
          prompt: "actual studio prompt",
          settings: {},
          postprocess: { operation: "image_quality", status: "no_mask", stepOrder: ["generate", "auto_mosaic"] },
        },
      })),
    } as never;
    render(<CompareEvaluationPanel galleryItems={gallery} apiClient={api} imageGenerationApiClient={imageApi} initialCompareId="cpr_compare_test" />);
    expect(await screen.findByText("Comparison restored from the authenticated Studio scope.")).toBeInTheDocument();
    const facts = screen.getAllByRole("region", { name: "Verified image generation facts" });
    expect(facts).toHaveLength(2);
    facts.forEach((fact) => {
      expect(within(fact).getByText(/step_order=generate → auto_mosaic/)).toBeInTheDocument();
      expect(within(fact).getByText("no_mask")).toBeInTheDocument();
    });
    const panes = screen.getAllByTestId("compare-pane");
    panes.forEach((pane) => {
      const stageLabel = within(pane).getByText("Stage", { selector: "dt" });
      expect(stageLabel.parentElement?.querySelector("dd")).toHaveTextContent("Unavailable");
    });
  });

  it("renders persisted regional local refine switches and denoise values", async () => {
    const loaded = compareSet();
    loaded.sourceSnapshots = loaded.sourceSnapshots.map((source, index) => ({ ...source, runId: `run_regional_refine_${index}` }));
    const api = { createCompare: vi.fn(), getCompare: vi.fn().mockResolvedValue(loaded), saveCompareWinner: vi.fn() };
    const imageApi = {
      getGeneration: vi.fn(async (runId: string) => ({
        id: runId,
        status: "succeeded",
        progress: 100,
        prompt: "regional refine prompt",
        profile: "SDXL",
        createdAt: "2026-09-02T00:00:00Z",
        outputVersionId: runId === "run_regional_refine_0" ? "outv_compare_a" : "outv_compare_b",
        generationSnapshot: {
          settings: runId === "run_regional_refine_0"
            ? { regional_local_refine_enabled: true, regional_local_refine_denoise: 0.25 }
            : { regional_local_refine_enabled: false, regional_local_refine_denoise: 0 },
        },
      })),
    } as never;
    render(<CompareEvaluationPanel galleryItems={gallery} apiClient={api} imageGenerationApiClient={imageApi} initialCompareId="cpr_compare_test" />);
    expect(await screen.findByText("Comparison restored from the authenticated Studio scope.")).toBeInTheDocument();
    const facts = screen.getAllByRole("region", { name: "Verified image generation facts" });
    expect(facts).toHaveLength(2);
    expect(facts[0]).toHaveTextContent(/regional_local_refine_enabled=true/);
    expect(facts[0]).toHaveTextContent(/regional_local_refine_denoise=0\.25/);
    expect(facts[1]).toHaveTextContent(/regional_local_refine_enabled=false/);
    expect(facts[1]).toHaveTextContent(/regional_local_refine_denoise=0/);
  });

  it("synchronizes pan with pointer drag and keyboard viewport shortcuts", async () => {
    const api = { createCompare: vi.fn().mockResolvedValue(compareSet()), getCompare: vi.fn(), saveCompareWinner: vi.fn() };
    render(<CompareEvaluationPanel galleryItems={gallery} apiClient={api} />);
    fireEvent.click(screen.getByRole("checkbox", { name: /gal_compare_a/i }));
    fireEvent.click(screen.getByRole("checkbox", { name: /gal_compare_b/i }));
    fireEvent.click(screen.getByRole("button", { name: "Open two-up compare" }));
    await screen.findByText("Comparison saved with immutable source snapshots.");
    const workspace = screen.getByRole("region", { name: "Compare and Evaluation workspace" });
    fireEvent.keyDown(workspace, { key: "+" });
    expect(screen.getAllByTestId("compare-viewport").every((element) => element.getAttribute("data-compare-zoom") === "1.25")).toBe(true);
    fireEvent.keyDown(workspace, { key: "ArrowRight" });
    fireEvent.keyDown(workspace, { key: "ArrowDown" });
    expect(screen.getAllByTestId("compare-viewport").every((element) => element.getAttribute("data-compare-pan") === "20,20")).toBe(true);
    const first = screen.getAllByTestId("compare-viewport")[0];
    fireEvent.pointerDown(first, { pointerId: 1, button: 0, clientX: 10, clientY: 20 });
    fireEvent.pointerMove(first, { pointerId: 1, clientX: 30, clientY: 45 });
    fireEvent.pointerUp(first, { pointerId: 1 });
    await waitFor(() => expect(screen.getAllByTestId("compare-viewport").every((element) => element.getAttribute("data-compare-pan") !== "NaN,NaN")).toBe(true));
  });

  it("captures decision, notes, dimensions and renders the persisted receipt after save", async () => {
    const created = compareSet();
    const saved: CoreCompareSet = {
      ...compareSet("gal_compare_b"),
      receiptId: "cwr_compare_test",
      decisionSequence: 1,
      evaluation: {
        jobId: "outv_compare_b",
        evaluationId: "eva_compare_test",
        decision: "good",
        transportDecision: "Good",
        notes: "clean silhouette",
        reason: "clear subject",
        dimensions: { identity: 0.9, composition: 0.8, lighting: 0.7 },
        favorite: false,
        winner: true,
        sourceType: "output_version",
        sourceId: "outv_compare_b",
        sourceChecksum: "b".repeat(64),
        sourceSnapshots: created.sourceSnapshots,
        compareId: "cpr_compare_test",
        comparisonChecksum: created.comparisonChecksum,
        receiptId: "cwr_compare_test",
        evaluator: "usr_compare_test",
        stage: "final",
      },
    };
    const api = {
      createCompare: vi.fn().mockResolvedValue(created),
      getCompare: vi.fn().mockResolvedValue(created),
      saveCompareWinner: vi.fn().mockResolvedValue(saved),
    };
    render(<CompareEvaluationPanel galleryItems={gallery} apiClient={api} />);
    fireEvent.click(screen.getByRole("checkbox", { name: /gal_compare_a/i }));
    fireEvent.click(screen.getByRole("checkbox", { name: /gal_compare_b/i }));
    fireEvent.click(screen.getByRole("button", { name: "Open two-up compare" }));
    await screen.findByText("Comparison saved with immutable source snapshots.");

    fireEvent.change(screen.getByLabelText("Decision"), { target: { value: "good" } });
    fireEvent.change(screen.getByLabelText("Notes"), { target: { value: "clean silhouette" } });
    fireEvent.change(screen.getByLabelText("Reason"), { target: { value: "clear subject" } });
    fireEvent.change(screen.getByLabelText("Dimension identity"), { target: { value: "0.9" } });
    fireEvent.change(screen.getByLabelText("Dimension composition"), { target: { value: "0.8" } });
    fireEvent.change(screen.getByLabelText("Dimension lighting"), { target: { value: "0.7" } });
    fireEvent.click(screen.getByRole("radio", { name: /Choose .*gal_compare_b.*winner/i }));
    fireEvent.click(screen.getByRole("button", { name: "Save winner to Evaluation" }));
    await waitFor(() => expect(api.saveCompareWinner).toHaveBeenCalledWith("cpr_compare_test", expect.objectContaining({
      galleryId: "gal_compare_b",
      decision: "good",
      notes: "clean silhouette",
      reason: "clear subject",
      dimensions: { identity: 0.9, composition: 0.8, lighting: 0.7 },
    })));
    expect(await screen.findByText("Saved notes")).toBeInTheDocument();
    const receipt = screen.getByTestId("compare-evaluation-receipt");
    expect(receipt).toHaveTextContent("clean silhouette");
    expect(receipt).toHaveTextContent(/identity: 0.90/);
    expect(receipt).toHaveTextContent(/final/);
    expect(receipt).toHaveTextContent(/2 immutable snapshot/);
  });
  it("stores Overall B, Hair B, and Background A as separate Creative Memory pairwise preferences", async () => {
    const api = {
      createCompare: vi.fn().mockResolvedValue(compareSet()),
      getCompare: vi.fn(),
      saveCompareWinner: vi.fn(),
    };
    const linkAttempt = vi.fn()
      .mockResolvedValueOnce({ attempt_id: "gatt_compare_a_12345678", goal_id: "goal_compare_12345678", modality: "image", final_prompt_snapshot: "", negative_prompt_snapshot: "", context: {}, intervention_ids: [], used_memory_ids: [], exploration_intervention_ids: [] })
      .mockResolvedValueOnce({ attempt_id: "gatt_compare_b_12345678", goal_id: "goal_compare_12345678", modality: "image", final_prompt_snapshot: "", negative_prompt_snapshot: "", context: {}, intervention_ids: [], used_memory_ids: [], exploration_intervention_ids: [] });
    const recordPairwise = vi.fn(async (input: Record<string, unknown>) => input);
    const memoryClient = { linkAttempt, recordPairwise } as unknown as CreativeMemoryApiClient;
    const memoryGoal: CreativeMemoryGoal = {
      goal_id: "goal_compare_12345678",
      title: "Character review",
      description: "Compare hair and background quality",
      modality: "image",
      status: "active",
      revision: 1,
      facets: [
        { label: "Hair", canonical: "hair" },
        { label: "Background", canonical: "background" },
      ],
      created_at: "2026-09-18T00:00:00Z",
      updated_at: "2026-09-18T00:00:00Z",
    };

    render(<CompareEvaluationPanel galleryItems={gallery} apiClient={api} creativeMemoryApiClient={memoryClient} creativeMemoryGoal={memoryGoal} />);
    fireEvent.click(screen.getByRole("checkbox", { name: /gal_compare_a/i }));
    fireEvent.click(screen.getByRole("checkbox", { name: /gal_compare_b/i }));
    fireEvent.click(screen.getByRole("button", { name: "Open two-up compare" }));
    await screen.findByText("Comparison saved with immutable source snapshots.");

    fireEvent.change(screen.getByLabelText("Creative Memory Overall preference"), { target: { value: "b" } });
    fireEvent.change(screen.getByLabelText("Creative Memory Hair preference"), { target: { value: "b" } });
    fireEvent.change(screen.getByLabelText("Creative Memory Background preference"), { target: { value: "a" } });
    fireEvent.change(screen.getByLabelText("Free-form feedback"), { target: { value: "Bの方が髪は自然。でも背景はA" } });
    fireEvent.click(screen.getByRole("button", { name: "Save facet pairwise to Creative Memory" }));

    await waitFor(() => expect(recordPairwise).toHaveBeenCalledTimes(1));
    expect(recordPairwise).toHaveBeenCalledWith(expect.objectContaining({
      overall: "b",
      free_text: "Bの方が髪は自然。でも背景はA",
      facets: [
        expect.objectContaining({ facet: expect.objectContaining({ canonical: "hair" }), preference: "b" }),
        expect.objectContaining({ facet: expect.objectContaining({ canonical: "background" }), preference: "a" }),
      ],
    }));
    expect(linkAttempt).toHaveBeenCalledTimes(2);
  });

});
