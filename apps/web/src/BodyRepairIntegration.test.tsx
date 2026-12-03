import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { createFakeCoreApiClient } from "./api/coreClient";
import { createFakeApiClient } from "./api/fakeClient";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import { createFakeCreationArtifactsApiClient } from "./api/creationArtifactsClient";
import { BodyRepairWorkspace } from "./BodyRepairWorkspace";
import type { BodyRepairCapability, BodyRepairPlan } from "./api/imageGenerationTypes";
import type { CreationArtifact } from "./api/creationArtifactsClient";
import type { Job } from "./api/types";
import { createSimulationAppProps } from "./test/createSimulationAppProps";

const stage = () => within(screen.getByRole("navigation", { name: "Stage actions" }));
const preview = () => within(screen.getByRole("navigation", { name: "Preview controls" }));
const docs = () => within(screen.getByRole("dialog", { name: "Creation / Save / Rename" }));

const sourcePlan: BodyRepairPlan = {
  planId: "brp_body_repair_1",
  status: "awaiting_target",
  revision: 1,
  sourceOutputVersionId: "outv_source_1",
  sourceOutputId: "out_source_1",
  sourceAssetId: "ast_source_1",
  sourceChecksum: "a".repeat(64),
  sourceContentUrl: "/api/v1/assets/ast_source_1/content",
  sourceWidth: 640,
  sourceHeight: 832,
  persons: [{ personIndex: 0, maskAssetId: "ast_person_1", maskChecksum: "b".repeat(64), maskContentUrl: "/api/v1/assets/ast_person_1/content", bboxXyxy: [10, 10, 400, 800], areaRatio: 0.24 }],
  warnings: [],
};

const readyImage = (overrides: Partial<Job> = {}): Job => ({
  id: "run_body_repair_source",
  status: "succeeded",
  progress: 100,
  prompt: "A full body portrait",
  profile: "Image generation",
  seed: 42,
  createdAt: "2026-08-29T00:00:00Z",
  outputKind: "image",
  outputVersionId: "outv_source_1",
  assetId: "ast_source_1",
  output: { assetRoute: "/api/v1/assets/ast_source_1/content", width: 640, height: 832, label: "Generated image" },
  ...overrides,
});

const stageArtifact = (runId = "run_body_repair_source", options: { id?: string; label?: string; outputVersionId?: string; omitOutputVersionId?: boolean; assetId?: string } = {}): CreationArtifact => {
  const outputVersionId = options.omitOutputVersionId ? undefined : options.outputVersionId ?? "outv_source_1";
  const assetId = options.assetId ?? "ast_source_1";
  return ({
    id: options.id ?? "pdr_body_repair_stage",
    media: "image",
    label: options.label ?? "Body Repair stage source",
    prompt: "A full body portrait",
    status: "succeeded",
    revisionId: "prv_body_repair_stage",
    revisionChecksum: "c".repeat(64),
    revision: 1,
    references: [],
    settings: {},
    outputIds: outputVersionId ? [outputVersionId] : [],
    outputCount: outputVersionId ? 1 : 0,
    latestOutput: {
      runId,
      ...(outputVersionId ? { outputVersionId } : {}),
      assetId,
      media: "image",
      status: "succeeded",
      createdAt: "2026-08-29T00:00:00Z",
      updatedAt: "2026-08-29T00:00:00Z",
      assetRoute: `/api/v1/assets/${assetId}/content`,
      checksum: "a".repeat(64),
      width: 640,
      height: 832,
    },
    createdAt: "2026-08-29T00:00:00Z",
    updatedAt: "2026-08-29T00:00:00Z",
  });
};

describe("Gallery Body Repair entry", () => {
  beforeEach(() => window.sessionStorage.clear());

  it("offers Body Repair only for succeeded image outputs with an output version and opens the authenticated workspace", async () => {
    const user = userEvent.setup();
    const core = createFakeCoreApiClient();
    const jobs: Job[] = [
      readyImage(),
      readyImage({ id: "run_body_repair_without_version", outputVersionId: undefined, assetId: "ast_without_version" }),
      readyImage({ id: "run_body_repair_video", outputKind: "video", outputVersionId: "outv_video_1", output: { assetRoute: "/api/v1/assets/ast_video_1/content", width: 640, height: 360, label: "Generated video" } }),
    ];
    core.listJobsPage = vi.fn(async () => ({ items: jobs, hasMore: false }));
    core.listGallery = vi.fn(async () => ({ items: [], hasMore: false }));
    const image = createFakeImageGenerationApiClient();
    const capability: BodyRepairCapability = { enabled: true, sam31Ready: true, sam3dReady: true, animaInpaintReady: true, structureGuideReady: false, sam3dModelId: "sam_3d_body_dinov3_int8_convrot.safetensors", issues: [] };
    image.getBodyRepairCapability = vi.fn(async () => capability);
    image.createBodyRepair = vi.fn(async () => sourcePlan);
    image.getBodyRepair = vi.fn(async () => sourcePlan);
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} imageGenerationApiClient={image} />);
    await waitFor(() => expect(core.listJobsPage).toHaveBeenCalled());
    await user.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(素材|ライブラリ|Library)$/i }));
    await user.click(screen.getByText("Review / Compare / Output actions", { selector: "summary" }));
    const bodyRepairActions = screen.getAllByRole("button", { name: "Body Repair" });
    expect(bodyRepairActions).toHaveLength(1);
    await user.click(bodyRepairActions[0]);
    expect(await screen.findByRole("dialog", { name: "Body Repair" })).toBeInTheDocument();
    await waitFor(() => expect(image.getBodyRepairCapability).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(image.createBodyRepair).toHaveBeenCalledWith("outv_source_1", expect.stringMatching(/^body-repair-/)));
  });

  it("opens Body Repair from the Media Stage only after App resolves an eligible canonical Job", async () => {
    const user = userEvent.setup();
    const sourceJob = readyImage();
    const core = createFakeCoreApiClient();
    core.listJobsPage = vi.fn(async () => ({ items: [sourceJob], hasMore: false }));
    core.listGallery = vi.fn(async () => ({ items: [], hasMore: false }));
    const creation = createFakeCreationArtifactsApiClient();
    creation.list = vi.fn(async () => [stageArtifact(sourceJob.id)]);
    const image = createFakeImageGenerationApiClient();
    image.getBodyRepairCapability = vi.fn(async () => ({ enabled: true, sam31Ready: true, sam3dReady: true, animaInpaintReady: true, structureGuideReady: false, issues: [] }));
    image.createBodyRepair = vi.fn(async () => sourcePlan);

    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} creationArtifactsApiClient={creation} imageGenerationApiClient={image} />);
    const action = await stage().findByRole("button", { name: "Body Repair" });
    await waitFor(() => expect(action).not.toBeDisabled());
    expect(action).toHaveAttribute("title", "Body Repair");
    await user.click(action);
    expect(await screen.findByRole("dialog", { name: "Body Repair" })).toBeInTheDocument();
    expect(image.getBodyRepairCapability).toHaveBeenCalledTimes(1);
  });

  it("shows the canonical Job ineligibility reason on the Media Stage", async () => {
    const core = createFakeCoreApiClient();
    const ineligible = readyImage({ id: "run_body_repair_queued", status: "running", outputVersionId: undefined });
    core.listJobsPage = vi.fn(async () => ({ items: [ineligible], hasMore: false }));
    core.listGallery = vi.fn(async () => ({ items: [], hasMore: false }));
    const creation = createFakeCreationArtifactsApiClient();
    creation.list = vi.fn(async () => [stageArtifact(ineligible.id)]);
    const image = createFakeImageGenerationApiClient();
    const getGeneration = vi.spyOn(image, "getGeneration");

    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} creationArtifactsApiClient={creation} imageGenerationApiClient={image} />);
    const action = await stage().findByRole("button", { name: "Body Repair" });
    expect(action).toBeDisabled();
    expect(action).toHaveAttribute("title", expect.stringContaining("succeeded image output"));
    expect(getGeneration).not.toHaveBeenCalled();
  });

  it("keeps Body Repair disabled when the Stage output version does not match the canonical Job", async () => {
    const runId = "run_body_repair_version_mismatch";
    const canonical = readyImage({ id: runId, outputVersionId: "outv_canonical_1" });
    const core = createFakeCoreApiClient();
    core.listJobsPage = vi.fn(async () => ({ items: [canonical], hasMore: false }));
    core.listGallery = vi.fn(async () => ({ items: [], hasMore: false }));
    const creation = createFakeCreationArtifactsApiClient();
    creation.list = vi.fn(async () => [stageArtifact(runId, { outputVersionId: "outv_stage_1" })]);
    const image = createFakeImageGenerationApiClient();
    const getGeneration = vi.spyOn(image, "getGeneration");

    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} creationArtifactsApiClient={creation} imageGenerationApiClient={image} />);
    const action = await stage().findByRole("button", { name: "Body Repair" });
    await waitFor(() => expect(action).toHaveAttribute("title", expect.stringContaining("does not match")));
    expect(action).toBeDisabled();
    expect(getGeneration).not.toHaveBeenCalled();
  });

  it("keeps Body Repair disabled when the active Stage output has no output version", async () => {
    const runId = "run_body_repair_missing_output_version";
    const canonical = readyImage({ id: runId });
    const core = createFakeCoreApiClient();
    core.listJobsPage = vi.fn(async () => ({ items: [canonical], hasMore: false }));
    core.listGallery = vi.fn(async () => ({ items: [], hasMore: false }));
    const creation = createFakeCreationArtifactsApiClient();
    creation.list = vi.fn(async () => [stageArtifact(runId, { omitOutputVersionId: true })]);
    const image = createFakeImageGenerationApiClient();
    const getGeneration = vi.spyOn(image, "getGeneration");

    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} creationArtifactsApiClient={creation} imageGenerationApiClient={image} />);
    const action = await stage().findByRole("button", { name: "Body Repair" });
    await waitFor(() => expect(action).toHaveAttribute("title", expect.stringContaining("immutable output version")));
    expect(action).toBeDisabled();
    expect(getGeneration).not.toHaveBeenCalled();
  });

  it("reloads the missing Job projection through image-generation getGeneration before enabling Body Repair", async () => {
    const user = userEvent.setup();
    const runId = "run_body_repair_after_reload";
    const sourceJob = readyImage({ id: runId });
    const core = createFakeCoreApiClient();
    core.listJobsPage = vi.fn(async () => ({ items: [], hasMore: false }));
    core.listGallery = vi.fn(async () => ({ items: [], hasMore: false }));
    const creation = createFakeCreationArtifactsApiClient();
    creation.list = vi.fn(async () => [stageArtifact(runId)]);
    const image = createFakeImageGenerationApiClient();
    image.getGeneration = vi.fn(async (requestedRunId: string) => {
      expect(requestedRunId).toBe(runId);
      return sourceJob;
    });
    image.getBodyRepairCapability = vi.fn(async () => ({ enabled: true, sam31Ready: true, sam3dReady: true, animaInpaintReady: true, structureGuideReady: false, issues: [] }));
    image.createBodyRepair = vi.fn(async () => sourcePlan);

    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} creationArtifactsApiClient={creation} imageGenerationApiClient={image} />);
    await waitFor(() => expect(image.getGeneration).toHaveBeenCalledWith(runId));
    const action = await stage().findByRole("button", { name: "Body Repair" });
    await waitFor(() => expect(action).not.toBeDisabled());
    await user.click(action);
    expect(await screen.findByRole("dialog", { name: "Body Repair" })).toBeInTheDocument();
  });

  it("does not open the old Stage output when a deferred canonical resolution finishes after switching artifacts", async () => {
    const runA = "run_body_repair_race_a";
    const runB = "run_body_repair_race_b";
    const sourceA = readyImage({ id: runA, outputVersionId: "outv_race_a", assetId: "ast_race_a" });
    const sourceB = readyImage({ id: runB, outputVersionId: "outv_race_b", assetId: "ast_race_b" });
    const initialCore = createFakeCoreApiClient();
    initialCore.listJobsPage = vi.fn(async () => ({ items: [], hasMore: false }));
    initialCore.listGallery = vi.fn(async () => ({ items: [], hasMore: false }));
    const hydratedCore = createFakeCoreApiClient();
    const projectedJobs: Job[] = [sourceA];
    hydratedCore.listJobsPage = vi.fn(async () => ({ items: projectedJobs, hasMore: false }));
    hydratedCore.listGallery = vi.fn(async () => ({ items: [], hasMore: false }));
    const creation = createFakeCreationArtifactsApiClient();
    creation.list = vi.fn(async () => [
      stageArtifact(runA, { id: "pdr_body_repair_race_a", label: "Body Repair stage A", outputVersionId: "outv_race_a", assetId: "ast_race_a" }),
      stageArtifact(runB, { id: "pdr_body_repair_race_b", label: "Body Repair stage B", outputVersionId: "outv_race_b", assetId: "ast_race_b" }),
    ]);
    let resolveA!: (job: Job) => void;
    const deferredA = new Promise<Job>((resolve) => { resolveA = resolve; });
    const image = createFakeImageGenerationApiClient();
    image.getGeneration = vi.fn(async (requestedRunId: string) => requestedRunId === runA ? deferredA : sourceB);
    image.getBodyRepairCapability = vi.fn(async () => ({ enabled: true, sam31Ready: true, sam3dReady: true, animaInpaintReady: true, structureGuideReady: false, issues: [] }));
    const appProps = createSimulationAppProps({ apiClient: createFakeApiClient(), coreApiClient: initialCore, creationArtifactsApiClient: creation, imageGenerationApiClient: image });
    const { rerender } = render(<App {...appProps} />);

    await waitFor(() => expect(image.getGeneration).toHaveBeenCalledWith(runA));
    rerender(<App {...appProps} coreApiClient={hydratedCore} />);
    const action = await stage().findByRole("button", { name: "Body Repair" });
    await waitFor(() => expect(action).not.toBeDisabled());

    // Keep the rendered A action enabled, but make the current projection
    // stale before invoking it so the click must await the deferred canonical
    // resolution rather than opening from an in-memory projection.
    projectedJobs.splice(0, projectedJobs.length);
    fireEvent.click(action);
    fireEvent.click(await preview().findByRole("button", { name: "Creation / Save / Rename" }));
    await screen.findByRole("dialog", { name: "Creation / Save / Rename" });
    const stageB = await docs().findByRole("button", { name: /^Body Repair stage B Image draft/ });
    fireEvent.click(stageB);
    await waitFor(() => expect(stageB).toHaveAttribute("aria-pressed", "true"));
    resolveA(sourceA);

    await waitFor(() => expect(image.getGeneration).toHaveBeenCalledWith(runB));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Body Repair" })).not.toBeInTheDocument());
    expect(image.getBodyRepairCapability).not.toHaveBeenCalled();
  });

  it("remounts Body Repair and drops the old plan immediately when the source changes", async () => {
    const sourceA = readyImage({ id: "run_body_repair_mount_a", outputVersionId: "outv_mount_a", assetId: "ast_mount_a" });
    const sourceB = readyImage({ id: "run_body_repair_mount_b", outputVersionId: "outv_mount_b", assetId: "ast_mount_b" });
    const planA: BodyRepairPlan = {
      ...sourcePlan,
      planId: "brp_body_repair_mount_a",
      sourceOutputVersionId: "outv_mount_a",
      sourceAssetId: "ast_mount_a",
      sourceContentUrl: "/api/v1/assets/ast_mount_a/content",
      warnings: ["PLAN A"],
    };
    const planB: BodyRepairPlan = {
      ...sourcePlan,
      planId: "brp_body_repair_mount_b",
      sourceOutputVersionId: "outv_mount_b",
      sourceAssetId: "ast_mount_b",
      sourceContentUrl: "/api/v1/assets/ast_mount_b/content",
      warnings: ["PLAN B"],
    };
    const core = createFakeCoreApiClient();
    core.listJobsPage = vi.fn(async () => ({ items: [sourceA, sourceB], hasMore: false }));
    core.listGallery = vi.fn(async () => ({ items: [], hasMore: false }));
    const creation = createFakeCreationArtifactsApiClient();
    creation.list = vi.fn(async () => [
      stageArtifact(sourceA.id, { id: "pdr_body_repair_mount_a", label: "Body Repair stage A", outputVersionId: "outv_mount_a", assetId: "ast_mount_a" }),
      stageArtifact(sourceB.id, { id: "pdr_body_repair_mount_b", label: "Body Repair stage B", outputVersionId: "outv_mount_b", assetId: "ast_mount_b" }),
    ]);
    let resolvePlanB!: (plan: BodyRepairPlan) => void;
    const deferredPlanB = new Promise<BodyRepairPlan>((resolve) => { resolvePlanB = resolve; });
    const image = createFakeImageGenerationApiClient();
    image.getBodyRepairCapability = vi.fn(async () => ({ enabled: true, sam31Ready: true, sam3dReady: true, animaInpaintReady: true, structureGuideReady: false, issues: [] }));
    image.createBodyRepair = vi.fn(async (outputVersionId: string) => outputVersionId === "outv_mount_a" ? planA : deferredPlanB);
    const user = userEvent.setup();

    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} coreApiClient={core} creationArtifactsApiClient={creation} imageGenerationApiClient={image} />);
    const initialAction = await stage().findByRole("button", { name: "Body Repair" });
    await waitFor(() => expect(initialAction).not.toBeDisabled());
    await user.click(initialAction);
    expect(await screen.findByText("PLAN A")).toBeInTheDocument();

    fireEvent.click(preview().getByRole("button", { name: "Creation / Save / Rename" }));
    await screen.findByRole("dialog", { name: "Creation / Save / Rename" });
    const stageB = docs().getByRole("button", { name: /^Body Repair stage B Image draft/ });
    fireEvent.click(stageB);
    await waitFor(() => expect(stageB).toHaveAttribute("aria-pressed", "true"));
    const nextAction = stage().getByRole("button", { name: "Body Repair" });
    await waitFor(() => expect(nextAction).not.toBeDisabled());
    fireEvent.click(nextAction);

    await waitFor(() => expect(image.createBodyRepair).toHaveBeenCalledWith("outv_mount_b", expect.stringMatching(/^body-repair-/)));
    expect(screen.queryByText("PLAN A")).not.toBeInTheDocument();
    expect(screen.queryByText("PLAN B")).not.toBeInTheDocument();
    resolvePlanB(planB);
    expect(await screen.findByText("PLAN B")).toBeInTheDocument();
  });

  it("requires the Kawai inpaint path before starting Body Repair", async () => {
    const image = createFakeImageGenerationApiClient();
    image.getBodyRepairCapability = vi.fn(async () => ({ enabled: false, sam31Ready: true, sam3dReady: true, animaInpaintReady: false, structureGuideReady: false, issues: [] }));
    image.createBodyRepair = vi.fn();
    render(<BodyRepairWorkspace sourceJob={readyImage()} apiClient={image} onJobCreated={vi.fn()} onClose={vi.fn()} />);
    expect(await screen.findByText(/Anima Kawai inpaint path/)).toBeInTheDocument();
    expect(image.createBodyRepair).not.toHaveBeenCalled();
  });

  it("revokes the protected source media object URL when the workspace unmounts", async () => {
    const createObjectURL = vi.fn(() => "blob:body-repair-source");
    const revokeObjectURL = vi.fn();
    const originalCreateObjectURL = URL.createObjectURL;
    const originalRevokeObjectURL = URL.revokeObjectURL;
    Object.defineProperty(URL, "createObjectURL", { configurable: true, value: createObjectURL });
    Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: revokeObjectURL });
    const loadAssetMedia = vi.fn(async (url: string) => {
      if (url !== sourcePlan.sourceContentUrl) throw new Error("unexpected media route");
      return new Blob(["source"], { type: "image/png" });
    });
    const image = createFakeImageGenerationApiClient();
    const capability: BodyRepairCapability = { enabled: true, sam31Ready: true, sam3dReady: true, animaInpaintReady: true, structureGuideReady: false, sam3dModelId: "sam_3d_body_dinov3_int8_convrot.safetensors", issues: [] };
    image.getBodyRepairCapability = vi.fn(async () => capability);
    image.createBodyRepair = vi.fn(async () => sourcePlan);
    try {
      const { unmount } = render(<BodyRepairWorkspace sourceJob={readyImage()} apiClient={image} loadAssetMedia={loadAssetMedia} onJobCreated={vi.fn()} onClose={vi.fn()} />);
      await waitFor(() => expect(screen.getByAltText("Source image")).toHaveAttribute("src", "blob:body-repair-source"));
      unmount();
      expect(revokeObjectURL).toHaveBeenCalledWith("blob:body-repair-source");
    } finally {
      Object.defineProperty(URL, "createObjectURL", { configurable: true, value: originalCreateObjectURL });
      Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: originalRevokeObjectURL });
    }
  });
});
