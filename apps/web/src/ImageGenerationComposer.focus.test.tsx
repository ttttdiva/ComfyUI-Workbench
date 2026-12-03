import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ImageGenerationComposer } from "./ImageGenerationComposer";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import { createFakeImageToolsApiClient } from "./api/imageToolsClient";
import type { FocusInpaintPrepareInput } from "./api/imageToolsClient";
import type { LibraryAsset } from "./api/coreTypes";
import type { CreationArtifact } from "./api/creationArtifactsClient";
import type { MediaFirstInpaintBridge } from "./MediaCreateWorkspace";
import type { Job } from "./api/types";
import { createHttpRepairSequenceApiClient, type RepairSequenceApiClient, type RepairSequenceSnapshot } from "./api/repairSequenceClient";
import type { BodyRepairPlan, ImageGenerationCapabilities, ImageGenerationCatalog } from "./api/imageGenerationTypes";

async function chooseModel(user: ReturnType<typeof userEvent.setup>, label: string) {
  await user.click(screen.getByRole("combobox", { name: "画像モデル" }));
  await user.click(await screen.findByRole("option", { name: new RegExp(label) }));
}

const sourceOutput = {
  runId: "run_focus_source_1",
  outputVersionId: "outv_focus_source_1",
  assetId: "ast_focus_source_1",
  media: "image" as const,
  status: "succeeded",
  createdAt: "2026-01-01T00:00:00Z",
  updatedAt: "2026-01-01T00:00:00Z",
  assetRoute: "/api/v1/assets/ast_focus_source_1/content",
  checksum: "b".repeat(64),
  mimeType: "image/png",
  width: 1024,
  height: 1024,
};

const artifact: CreationArtifact = {
  id: "pdr_focus_project",
  media: "image",
  label: "Focus draft",
  prompt: "portrait",
  status: "succeeded",
  revisionId: "prv_focus_1",
  revisionChecksum: "a".repeat(64),
  revision: 1,
  references: [],
  settings: {},
  outputIds: [sourceOutput.outputVersionId],
  outputCount: 1,
  latestOutput: sourceOutput,
  createdAt: "2026-01-01T00:00:00Z",
  updatedAt: "2026-01-01T00:00:00Z",
};

function savedFocusArtifact(id: string, prompt: string): CreationArtifact {
  const focusPlan = {
    sourceType: "output_version" as const,
    sourceId: sourceOutput.outputVersionId,
    sourceAssetId: sourceOutput.assetId,
    sourceChecksum: sourceOutput.checksum,
    maskAssetId: "ast_focus_mask_saved_error",
    box: { x: 96, y: 112, width: 320, height: 320 },
    targetWidth: 1024,
    targetHeight: 1024,
    cropAsset: { assetId: "ast_focus_crop_saved_error", checksum: "a".repeat(64), width: 1024, height: 1024 },
    cropMaskAsset: { assetId: "ast_focus_crop_mask_saved_error", checksum: "b".repeat(64), width: 1024, height: 1024 },
    feather: 12,
    maskExpand: 8,
    maskChecksum: "c".repeat(64),
  };
  const snapshot = {
    schemaVersion: "1.0" as const,
    status: "focus_prepare" as const,
    sourceOutputVersionId: sourceOutput.outputVersionId,
    sourceOutputId: sourceOutput.runId,
    sourceAssetId: sourceOutput.assetId,
    sourceChecksum: sourceOutput.checksum,
    maskAssetId: focusPlan.maskAssetId,
    maskChecksum: focusPlan.maskChecksum,
  };
  return {
    ...artifact,
    id,
    prompt,
    latestOutput: undefined,
    settings: {
      image_model_selection_id: "ims_fake_novelai_v45_full",
      image_semantics: { characters: [], preserveCharacterOrder: true, inpaint: { assetId: focusPlan.cropAsset.assetId, maskAssetId: focusPlan.cropMaskAsset.assetId, addOriginalImage: true }, vibes: [] },
      repair_sequence: { enabled: true, idempotencyKey: `repair-sequence-${id}`, sourceOutputVersionId: sourceOutput.outputVersionId, sourceAssetId: sourceOutput.assetId, sourceChecksum: sourceOutput.checksum, maskAssetId: focusPlan.maskAssetId, maskChecksum: focusPlan.maskChecksum, focusPlan, snapshot },
    },
  };
}

describe("Focus Inpaint in the image composer", () => {
  it.each([[576, 384, true], [8192, 512, false]] as const)("validates local Focus dimensions %i × %i before submission", async (width, height, valid) => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const originalCatalog = imageClient.getImageGenerationCatalog!;
    imageClient.getImageGenerationCatalog = async () => {
      const catalog = await originalCatalog();
      const source = catalog.selections.find((item) => item.imageModelSelectionId === "ims_fake_novelai_v45_full")!;
      const local = { ...source, label: "Local Focus", transport: "local" as const, executorKind: "remote_image" as const,
        controls: ["width", "height"].map((id) => ({ id, label: id, type: "number" as const, min: 64, max: 4096, step: 64, defaultValue: 1024 })),
        defaults: { width: 1024, height: 1024 } };
      return { ...catalog, selections: [local], defaults: { ...catalog.defaults, image_model_selection_id: local.imageModelSelectionId } };
    };
    const tools = createFakeImageToolsApiClient();
    (vi.spyOn(tools, "prepareFocusInpaint" as never) as unknown as ReturnType<typeof vi.fn>).mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, sourceAssetId: sourceOutput.assetId, sourceChecksum: sourceOutput.checksum, maskAssetId: "ast_mask", box: { x: 0, y: 0, width: 288, height: 192 }, targetWidth: width, targetHeight: height, cropAsset: { assetId: "ast_crop", checksum: "c".repeat(64), width, height }, cropMaskAsset: { assetId: "ast_crop_mask", checksum: "d".repeat(64), width, height } });
    const create = vi.spyOn(imageClient, "createGeneration");
    let bridge: MediaFirstInpaintBridge | undefined;
    let assets: LibraryAsset[] = [];
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const props = { apiClient: imageClient, imageToolsApiClient: tools, prompt: "portrait", setPrompt: vi.fn(), activeCreationArtifact: artifact, onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), onAssetChange: (asset: LibraryAsset) => { assets = [...assets, asset]; }, onInpaintBridgeChange: (value: MediaFirstInpaintBridge | undefined) => { bridge = value; }, primaryGenerateRef, mediaFirst: true };
    const view = render(<ImageGenerationComposer {...props} assets={assets} />);
    await chooseModel(user, "Local Focus");
    await waitFor(() => expect(bridge?.applyFocusMask).toBeTypeOf("function"));
    const apply = () => bridge!.applyFocusMask!(new File(["mask"], "mask.png", { type: "image/png" }), sourceOutput.assetId, { contextMargin: 0.25, targetMegapixels: 1, scaleFactor: 2, maskExpand: 8, feather: 12 });
    if (!valid) { await expect(apply()).rejects.toThrow(/dimension/i); expect(assets).toHaveLength(0); return; }
    await apply();
    view.rerender(<ImageGenerationComposer {...props} assets={assets} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
    expect(create.mock.calls[0][0]).toMatchObject({ generationSettings: { width, height }, imageSemantics: { inpaint: { assetId: "ast_crop", maskAssetId: "ast_crop_mask" } } });
  });

  it("rejects a prepared crop with a different source checksum", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const tools = createFakeImageToolsApiClient();
    const prepare = vi.spyOn(tools, "prepareFocusInpaint" as never) as unknown as ReturnType<typeof vi.fn>;
    prepare.mockImplementation(async (input: FocusInpaintPrepareInput) => ({
      sourceType: "output_version", sourceId: sourceOutput.outputVersionId,
      sourceAssetId: sourceOutput.assetId, sourceChecksum: "e".repeat(64), maskAssetId: input.maskAssetId,
      box: { x: 100, y: 120, width: 256, height: 256 }, targetWidth: 1024, targetHeight: 1024,
      cropAsset: { assetId: "ast_crop", checksum: "c".repeat(64), width: 1024, height: 1024 },
      cropMaskAsset: { assetId: "ast_crop_mask", checksum: "d".repeat(64), width: 1024, height: 1024 },
    }));
    let bridge: MediaFirstInpaintBridge | undefined;
    const onAssetChange = vi.fn();
    render(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={tools} assets={[]} prompt="portrait" setPrompt={vi.fn()} activeCreationArtifact={artifact} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} onAssetChange={onAssetChange} onInpaintBridgeChange={(value) => { bridge = value; }} mediaFirst />);
    await chooseModel(user, "NovelAI V4.5 Full");
    await waitFor(() => expect(bridge?.applyFocusMask).toBeTypeOf("function"));
    await expect(bridge!.applyFocusMask!(new File(["mask"], "mask.png", { type: "image/png" }), sourceOutput.assetId, { contextMargin: 0.25, targetMegapixels: 1, maskExpand: 8, feather: 12 })).rejects.toThrow(/does not belong/);
    expect(onAssetChange).not.toHaveBeenCalled();
  });

  it("inpaints the enlarged crop, then queues one focus_composite Run on the original output", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const originalCatalog = imageClient.getImageGenerationCatalog!;
    imageClient.getImageGenerationCatalog = async () => {
      const catalog = await originalCatalog();
      return { ...catalog, selections: catalog.selections.map((selection) => selection.imageModelSelectionId === "ims_fake_novelai_v45_full" ? { ...selection, structuredCapabilities: { ...selection.structuredCapabilities!, inpaintStrength: true } } : selection) };
    };
    const tools = createFakeImageToolsApiClient();
    const prepare = vi.spyOn(tools, "prepareFocusInpaint" as never) as unknown as ReturnType<typeof vi.fn>;
    const createRun = vi.spyOn(tools, "createRun");
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    let finished: Job | undefined;
    imageClient.getGeneration = async (runId: string) => {
      const created = await (createGeneration.mock.results[0]?.value as Promise<Job>);
      finished = { ...created, id: runId, status: "succeeded", progress: 100, assetId: "ast_focus_patch_1", ...(runId === "run_sim_image_tool_focus_composite" ? { outputVersionId: "outv_sim_image_tool_output", assetId: "ast_sim_image_tool_output" } : {}) } as Job;
      return finished;
    };
    let bridge: MediaFirstInpaintBridge | undefined;
    let assets: LibraryAsset[] = [];
    const onAssetChange = vi.fn((asset: LibraryAsset) => { assets = [...assets.filter((item) => item.assetId !== asset.assetId), asset]; });
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const onCurrentCreationStateChange = vi.fn();
    const props = {
      apiClient: imageClient,
      imageToolsApiClient: tools,
      prompt: "fix the hand",
      setPrompt: vi.fn(),
      activeCreationArtifact: artifact,
      onCreationArtifactSave: vi.fn(async (value: CreationArtifact) => value),
      onJobCreated: vi.fn(),
      onOpenLibrary: vi.fn(),
      onAssetChange,
      onInpaintBridgeChange: (value: MediaFirstInpaintBridge | undefined) => { bridge = value; },
      primaryGenerateRef,
      onCurrentCreationStateChange,
      mediaFirst: true,
    };
    const view = render(<ImageGenerationComposer {...props} assets={assets} />);
    await chooseModel(user, "NovelAI V4.5 Full");
    await waitFor(() => expect(bridge?.applyFocusMask).toBeTypeOf("function"));
    await bridge!.applyFocusMask!(new File(["mask"], "mask.png", { type: "image/png" }), "ast_sim_focus_source", { contextMargin: 0.25, targetMegapixels: 1, maskExpand: 8, feather: 12 }).catch((error) => { expect(String(error)).toMatch(/stale|unavailable/); });
    // The fake prepare returns ast_sim_focus_source for an output source; use the real source id.
    prepare.mockResolvedValueOnce({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, sourceAssetId: sourceOutput.assetId, sourceChecksum: sourceOutput.checksum, maskAssetId: "ast_focus_mask_full", box: { x: 100, y: 120, width: 256, height: 256 }, targetWidth: 1024, targetHeight: 1024, cropAsset: { assetId: "ast_focus_crop_1", checksum: "c".repeat(64), width: 1024, height: 1024 }, cropMaskAsset: { assetId: "ast_focus_crop_mask_1", checksum: "d".repeat(64), width: 1024, height: 1024 } });
    await bridge!.applyFocusMask!(new File(["mask"], "mask.png", { type: "image/png" }), sourceOutput.assetId, { contextMargin: 0.25, targetMegapixels: 1, scaleFactor: 2, maskExpand: 8, feather: 12, strength: 0.45 });
    expect(prepare).toHaveBeenLastCalledWith(expect.objectContaining({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, contextMargin: 0.25, targetMegapixels: 1, scaleFactor: 2, maskExpand: 8 }));
    await waitFor(() => expect(onCurrentCreationStateChange).toHaveBeenLastCalledWith(expect.objectContaining({ settings: expect.objectContaining({ repair_sequence: expect.objectContaining({ enabled: false, focusPlan: expect.objectContaining({ sourceChecksum: sourceOutput.checksum, box: { x: 100, y: 120, width: 256, height: 256 }, targetWidth: 1024, targetHeight: 1024, requestedSettings: expect.objectContaining({ scaleFactor: 2, feather: 12 }) }) }) }) })));
    expect(assets.map((asset) => asset.assetId)).toEqual(expect.arrayContaining(["ast_focus_crop_1", "ast_focus_crop_mask_1"]));
    view.rerender(<ImageGenerationComposer {...props} assets={assets} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).not.toBeDisabled());
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(createGeneration.mock.calls[0]?.[0]).toMatchObject({ imageSemantics: { inpaint: { assetId: "ast_focus_crop_1", maskAssetId: "ast_focus_crop_mask_1", strength: 0.45 } } });
    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1), { timeout: 4000 });
    expect(createRun.mock.calls[0]?.[0]).toEqual({
      sourceType: "output_version",
      sourceId: sourceOutput.outputVersionId,
      sourceChecksum: sourceOutput.checksum,
      operation: "focus_composite",
      maskAssetId: "ast_focus_mask_full",
      overlayAssetId: "ast_focus_patch_1",
      parameters: { box: { x: 100, y: 120, width: 256, height: 256 }, feather: 12, mask_expand: 8 },
      idempotencyKey: expect.stringMatching(/^focus-composite-/),
    });
    await waitFor(() => expect(props.onJobCreated).toHaveBeenCalledWith(expect.objectContaining({ id: "run_sim_image_tool_focus_composite" })));
    expect(finished?.status).toBe("succeeded");
  });

  it.each(["cancelled", "failed", "quarantined"] as const)("projects an externally terminal Focus Run (%s) into a terminal sequence snapshot", async (terminalStatus) => {
    const imageClient = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const cancelGeneration = vi.fn(async (runId: string) => ({ id: runId, status: "cancelled", progress: 0 } as unknown as Job));
    imageClient.cancelGeneration = cancelGeneration;
    const sourceJob = {
      id: sourceOutput.runId,
      status: "succeeded" as const,
      progress: 100,
      prompt: "source output",
      profile: "Image generation",
      createdAt: sourceOutput.createdAt,
      outputVersionId: sourceOutput.outputVersionId,
      assetId: sourceOutput.assetId,
      output: { assetRoute: sourceOutput.assetRoute, width: sourceOutput.width, height: sourceOutput.height, label: "Source output" },
    } as Job;
    imageClient.getGeneration = vi.fn(async (runId: string) => {
      if (runId === sourceOutput.runId) return sourceJob;
      const created = await (createGeneration.mock.results[0]?.value as Promise<Job>);
      return {
        ...created,
        id: runId,
        status: terminalStatus,
        progress: terminalStatus === "cancelled" ? 0 : 100,
        ...(terminalStatus === "cancelled" ? {} : { errorCode: "generation_failed" as const }),
      } as Job;
    });
    const imageTools = createFakeImageToolsApiClient();
    vi.spyOn(imageTools, "inspect").mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, checksum: sourceOutput.checksum, parentAvailable: false, metadata: { width: sourceOutput.width, height: sourceOutput.height } });
    const createRun = vi.spyOn(imageTools, "createRun");
    const continueSequence = vi.fn();
    const repairApi: RepairSequenceApiClient = { continueSequence, getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() };
    const snapshots: RepairSequenceSnapshot[] = [];
    const creationStates: Array<{ settings?: Record<string, unknown> }> = [];
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const restored = savedFocusArtifact(`pdr_focus_external_${terminalStatus}`, `terminal ${terminalStatus}`);
    const restoredWithSeed = { ...restored, latestOutput: sourceOutput, settings: { ...restored.settings, seed: 7302 } };

    const view = render(<ImageGenerationComposer
      apiClient={imageClient}
      imageToolsApiClient={imageTools}
      repairSequenceApiClient={repairApi}
      activeCreationArtifact={restoredWithSeed}
      previewOutput={sourceOutput}
      prompt={`terminal ${terminalStatus}`}
      setPrompt={vi.fn()}
      onRepairSequenceSnapshotChange={(snapshot) => { if (snapshot) snapshots.push(snapshot); }}
      onCurrentCreationStateChange={(state) => { creationStates.push(state as { settings?: Record<string, unknown> }); }}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      assets={[]}
      primaryGenerateRef={primaryGenerateRef}
      mediaFirst
    />);

    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(snapshots.some((snapshot) => snapshot.status === (terminalStatus === "cancelled" ? "cancelled" : "failed"))).toBe(true), { timeout: 5000 });

    const terminal = snapshots.at(-1);
    expect(terminal).toEqual(expect.objectContaining({
      status: terminalStatus === "cancelled" ? "cancelled" : "failed",
      sourceOutputVersionId: sourceOutput.outputVersionId,
      sourceAssetId: sourceOutput.assetId,
      sourceChecksum: sourceOutput.checksum,
      maskAssetId: "ast_focus_mask_saved_error",
      maskChecksum: "c".repeat(64),
      focusRunId: expect.any(String),
    }));
    expect(terminal?.errorCode).toBe(terminalStatus === "cancelled" ? "cancelled" : "generation_failed");
    expect(terminal?.errorMessage).toEqual(expect.any(String));
    await waitFor(() => expect(creationStates.some((state) => {
      const sequence = state.settings?.repair_sequence as { snapshot?: RepairSequenceSnapshot } | undefined;
      return sequence?.snapshot?.status === (terminalStatus === "cancelled" ? "cancelled" : "failed");
    })).toBe(true));
    const persistedSettings = creationStates.find((state) => {
      const sequence = state.settings?.repair_sequence as { snapshot?: RepairSequenceSnapshot } | undefined;
      return sequence?.snapshot?.status === (terminalStatus === "cancelled" ? "cancelled" : "failed");
    })?.settings;
    expect(persistedSettings).toBeDefined();
    view.unmount();
    render(<ImageGenerationComposer
      apiClient={imageClient}
      imageToolsApiClient={imageTools}
      repairSequenceApiClient={repairApi}
      activeCreationArtifact={{ ...restoredWithSeed, settings: persistedSettings! }}
      previewOutput={sourceOutput}
      prompt={`terminal ${terminalStatus}`}
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      assets={[]}
      mediaFirst
    />);
    await waitFor(() => expect(screen.getByText(terminalStatus === "cancelled" ? "Repair sequence cancelled" : "Repair sequence needs attention")).toBeInTheDocument());
    expect(screen.queryByText("Focus Inpaint is running")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Cancel sequence" })).not.toBeInTheDocument();
    expect(screen.queryByText("Focus Inpaint is running")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Cancel sequence" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled();
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue(`terminal ${terminalStatus}`);
    expect(createGeneration.mock.calls[0]?.[0]).toMatchObject({ prompt: `terminal ${terminalStatus}`, generationSettings: expect.objectContaining({ seed: 7302 }) });
    expect(createRun).not.toHaveBeenCalled();
    expect(continueSequence).not.toHaveBeenCalled();
    expect(cancelGeneration).not.toHaveBeenCalled();
  }, 15000);

  it("does not project a late terminal Focus poll into a different Creation", async () => {
    const imageClient = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const cancelGeneration = vi.fn();
    imageClient.cancelGeneration = cancelGeneration;
    let resolveTerminal: ((job: Job) => void) | undefined;
    const terminalPoll = new Promise<Job>((resolve) => { resolveTerminal = resolve; });
    const sourceJob = {
      id: sourceOutput.runId,
      status: "succeeded" as const,
      progress: 100,
      prompt: "source output",
      profile: "Image generation",
      createdAt: sourceOutput.createdAt,
      outputVersionId: sourceOutput.outputVersionId,
      assetId: sourceOutput.assetId,
      output: { assetRoute: sourceOutput.assetRoute, width: sourceOutput.width, height: sourceOutput.height, label: "Source output" },
    } as Job;
    imageClient.getGeneration = vi.fn(async (runId: string) => {
      if (runId === sourceOutput.runId) return sourceJob;
      await (createGeneration.mock.results[0]?.value as Promise<Job>);
      return terminalPoll;
    });
    const imageTools = createFakeImageToolsApiClient();
    vi.spyOn(imageTools, "inspect").mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, checksum: sourceOutput.checksum, parentAvailable: false, metadata: { width: sourceOutput.width, height: sourceOutput.height } });
    const createRun = vi.spyOn(imageTools, "createRun");
    const continueSequence = vi.fn();
    const repairApi: RepairSequenceApiClient = { continueSequence, getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() };
    const snapshots: RepairSequenceSnapshot[] = [];
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const restored = savedFocusArtifact("pdr_focus_external_boundary", "old Focus creation");
    const view = render(<ImageGenerationComposer
      apiClient={imageClient}
      imageToolsApiClient={imageTools}
      repairSequenceApiClient={repairApi}
      activeCreationArtifact={{ ...restored, latestOutput: sourceOutput, settings: { ...restored.settings, seed: 7302 } }}
      previewOutput={sourceOutput}
      prompt="old Focus creation"
      setPrompt={vi.fn()}
      onRepairSequenceSnapshotChange={(snapshot) => { if (snapshot) snapshots.push(snapshot); }}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      assets={[]}
      primaryGenerateRef={primaryGenerateRef}
      mediaFirst
    />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(snapshots.at(-1)?.status).toBe("focus_generation"));

    const nextArtifact: CreationArtifact = { ...artifact, id: "pdr_focus_external_next", prompt: "next Creation", latestOutput: undefined };
    view.rerender(<ImageGenerationComposer
      apiClient={imageClient}
      imageToolsApiClient={imageTools}
      repairSequenceApiClient={repairApi}
      activeCreationArtifact={nextArtifact}
      prompt="next Creation"
      setPrompt={vi.fn()}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      assets={[]}
      mediaFirst
    />);
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("next Creation"));
    resolveTerminal?.({ id: "run_focus_external_boundary", status: "cancelled", progress: 0, prompt: "old Focus creation", profile: "Image generation", createdAt: sourceOutput.createdAt } as Job);
    await waitFor(() => expect(screen.queryByText("Focus Inpaint is running")).not.toBeInTheDocument());
    expect(snapshots.at(-1)?.status).toBe("focus_generation");
    expect(createRun).not.toHaveBeenCalled();
    expect(continueSequence).not.toHaveBeenCalled();
    expect(cancelGeneration).not.toHaveBeenCalled();
  }, 15000);

  it.each(["cancelled", "failed", "quarantined"] as const)("hydrates an in-flight saved Focus snapshot and projects the existing terminal Run (%s)", async (terminalStatus) => {
    const focusRunId = "run_focus_restore_" + terminalStatus;
    const imageClient = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const cancelGeneration = vi.fn();
    imageClient.cancelGeneration = cancelGeneration;
    const sourceJob = {
      id: sourceOutput.runId,
      status: "succeeded" as const,
      progress: 100,
      prompt: "source output",
      profile: "Image generation",
      createdAt: sourceOutput.createdAt,
      outputVersionId: sourceOutput.outputVersionId,
      assetId: sourceOutput.assetId,
      output: { assetRoute: sourceOutput.assetRoute, width: sourceOutput.width, height: sourceOutput.height, label: "Source output" },
    } as Job;
    const getGeneration = vi.fn(async (runId: string) => {
      if (runId === sourceOutput.runId) return sourceJob;
      if (runId === focusRunId) return {
        id: focusRunId,
        status: terminalStatus,
        progress: terminalStatus === "cancelled" ? 0 : 100,
        prompt: "restored Focus",
        profile: "Image generation",
        createdAt: sourceOutput.createdAt,
        ...(terminalStatus === "cancelled" ? {} : { errorCode: "generation_failed" as const }),
      } as Job;
      throw new Error("unexpected restored Focus Run");
    });
    imageClient.getGeneration = getGeneration;
    const imageTools = createFakeImageToolsApiClient();
    vi.spyOn(imageTools, "inspect").mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, checksum: sourceOutput.checksum, parentAvailable: false, metadata: { width: sourceOutput.width, height: sourceOutput.height } });
    const createRun = vi.spyOn(imageTools, "createRun");
    const continueSequence = vi.fn();
    const cancelSequence = vi.fn();
    const repairApi: RepairSequenceApiClient = { continueSequence, cancelSequence, getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() };
    const base = savedFocusArtifact("pdr_focus_restore_terminal_" + terminalStatus, "restored Focus " + terminalStatus);
    const savedSettings = base.settings as Record<string, unknown>;
    const savedSequence = savedSettings.repair_sequence as Record<string, unknown>;
    const savedSnapshot = savedSequence.snapshot as RepairSequenceSnapshot;
    const persistedSnapshot: RepairSequenceSnapshot = { ...savedSnapshot, status: "focus_generation", focusRunId };
    const restored: CreationArtifact = {
      ...base,
      latestOutput: sourceOutput,
      settings: {
        ...savedSettings,
        seed: 7302,
        repair_sequence: { ...savedSequence, snapshot: persistedSnapshot, focusRunId },
      },
    };
    const snapshots: RepairSequenceSnapshot[] = [];
    const states: Array<{ settings?: Record<string, unknown> }> = [];

    render(<ImageGenerationComposer
      apiClient={imageClient}
      imageToolsApiClient={imageTools}
      repairSequenceApiClient={repairApi}
      activeCreationArtifact={restored}
      previewOutput={sourceOutput}
      prompt={restored.prompt ?? ""}
      setPrompt={vi.fn()}
      onRepairSequenceSnapshotChange={(snapshot) => { if (snapshot) snapshots.push(snapshot); }}
      onCurrentCreationStateChange={(state) => { states.push(state as { settings?: Record<string, unknown> }); }}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      assets={[]}
      mediaFirst
    />);

    await waitFor(() => expect(getGeneration).toHaveBeenCalledWith(focusRunId));
    await waitFor(() => expect(snapshots.some((snapshot) => snapshot.status === (terminalStatus === "cancelled" ? "cancelled" : "failed"))).toBe(true), { timeout: 5000 });
    const terminal = snapshots.at(-1);
    expect(terminal).toEqual(expect.objectContaining({
      status: terminalStatus === "cancelled" ? "cancelled" : "failed",
      sourceOutputVersionId: sourceOutput.outputVersionId,
      sourceAssetId: sourceOutput.assetId,
      sourceChecksum: sourceOutput.checksum,
      maskAssetId: persistedSnapshot.maskAssetId,
      maskChecksum: persistedSnapshot.maskChecksum,
      focusRunId,
    }));
    expect(terminal?.errorCode).toBe(terminalStatus === "cancelled" ? "cancelled" : "generation_failed");
    expect(terminal?.errorMessage).toEqual(expect.any(String));
    await waitFor(() => expect(states.some((state) => state.settings?.seed === 7302)).toBe(true));
    expect(screen.queryByText("Focus Inpaint is running")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Cancel sequence" })).not.toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue(restored.prompt);
    expect(createGeneration).not.toHaveBeenCalled();
    expect(createRun).not.toHaveBeenCalled();
    expect(continueSequence).not.toHaveBeenCalled();
    expect(cancelSequence).not.toHaveBeenCalled();
    expect(cancelGeneration).not.toHaveBeenCalled();
  }, 15000);

  it("keeps the verified Focus source when an own Focus output becomes the Creation latest output", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const tools = createFakeImageToolsApiClient();
    const prepare = vi.spyOn(tools, "prepareFocusInpaint" as never) as unknown as ReturnType<typeof vi.fn>;
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    let resolveComposite: ((value: unknown) => void) | undefined;
    const createRun = vi.spyOn(tools, "createRun").mockImplementation(() => new Promise((resolve) => { resolveComposite = resolve as (value: unknown) => void; }) as never);
    const cancelGeneration = vi.fn(async (runId: string) => ({ id: runId, status: "cancelled", progress: 0, outputKind: "image" } as unknown as Job));
    imageClient.cancelGeneration = cancelGeneration;
    imageClient.getGeneration = async (runId: string) => ({ ...(await (createGeneration.mock.results[0]?.value as Promise<Job>)), id: runId, status: "succeeded", progress: 100, outputVersionId: "outv_focus_owned_1", assetId: "ast_focus_owned_1", output: { assetRoute: "/api/v1/assets/ast_focus_owned_1/content", width: 1024, height: 1024, label: "Focus output" } } as Job);
    prepare.mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, sourceAssetId: sourceOutput.assetId, sourceChecksum: sourceOutput.checksum, maskAssetId: "ast_focus_mask_owned", box: { x: 100, y: 120, width: 256, height: 256 }, targetWidth: 1024, targetHeight: 1024, cropAsset: { assetId: "ast_focus_crop_owned", checksum: "c".repeat(64), width: 1024, height: 1024 }, cropMaskAsset: { assetId: "ast_focus_crop_mask_owned", checksum: "d".repeat(64), width: 1024, height: 1024 } });
    let bridge: MediaFirstInpaintBridge | undefined;
    let assets: LibraryAsset[] = [];
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const props = { apiClient: imageClient, imageToolsApiClient: tools, prompt: "fix the hand", setPrompt: vi.fn(), activeCreationArtifact: artifact, onCreationArtifactSave: vi.fn(async (value: CreationArtifact) => value), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), assets, onAssetChange: (asset: LibraryAsset) => { assets = [...assets.filter((item) => item.assetId !== asset.assetId), asset]; }, onInpaintBridgeChange: (value: MediaFirstInpaintBridge | undefined) => { bridge = value; }, primaryGenerateRef, mediaFirst: true };
    const view = render(<ImageGenerationComposer {...props} assets={assets} />);
    await chooseModel(user, "NovelAI V4.5 Full");
    await waitFor(() => expect(bridge?.applyFocusMask).toBeTypeOf("function"));
    await bridge!.applyFocusMask!(new File(["mask"], "mask.png", { type: "image/png" }), sourceOutput.assetId, { contextMargin: 0.25, targetMegapixels: 1, maskExpand: 8, feather: 12 });
    view.rerender(<ImageGenerationComposer {...props} assets={assets} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    const focusJob = await (createGeneration.mock.results[0]?.value as Promise<Job>);
    const ownFocusOutput: CreationArtifact["latestOutput"] = { ...sourceOutput, runId: focusJob.id, outputVersionId: "outv_focus_owned_1", assetId: "ast_focus_owned_1", checksum: "e".repeat(64), label: "Focus output" };
    view.rerender(<ImageGenerationComposer {...props} assets={assets} activeCreationArtifact={{ ...artifact, latestOutput: ownFocusOutput }} />);
    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1));
    resolveComposite?.({ runId: "run_focus_composite_owned", status: "queued", purpose: "image_tool", outputKind: "image" });
    await waitFor(() => expect(screen.getByText("Focus Inpaint composite queued. The new version appears in History; the original output is unchanged.")).toBeInTheDocument());
    expect(cancelGeneration).not.toHaveBeenCalled();
  }, 15000);

  it("keeps a late Focus composite cancel failure visible and retryable", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const tools = createFakeImageToolsApiClient();
    const prepare = vi.spyOn(tools, "prepareFocusInpaint" as never) as unknown as ReturnType<typeof vi.fn>;
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    let resolveComposite: ((value: unknown) => void) | undefined;
    const createRun = vi.spyOn(tools, "createRun").mockImplementation(() => new Promise((resolve) => { resolveComposite = resolve as (value: unknown) => void; }) as never);
    const cancelGeneration = vi.fn(async (runId: string) => {
      if (runId === "run_focus_composite_late") throw new Error("composite cancel rejected");
      return { id: runId, status: "cancelled", progress: 0, outputKind: "image" } as unknown as Job;
    });
    imageClient.cancelGeneration = cancelGeneration;
    imageClient.getGeneration = async (runId: string) => ({ ...(await (createGeneration.mock.results[0]?.value as Promise<Job>)), id: runId, status: "succeeded", progress: 100, assetId: "ast_focus_patch_late" } as Job);
    prepare.mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, sourceAssetId: sourceOutput.assetId, sourceChecksum: sourceOutput.checksum, maskAssetId: "ast_focus_mask_late", box: { x: 100, y: 120, width: 256, height: 256 }, targetWidth: 1024, targetHeight: 1024, cropAsset: { assetId: "ast_focus_crop_late", checksum: "c".repeat(64), width: 1024, height: 1024 }, cropMaskAsset: { assetId: "ast_focus_crop_mask_late", checksum: "d".repeat(64), width: 1024, height: 1024 } });
    const repairApi = { continueSequence: vi.fn(), cancelSequence: vi.fn(async () => ({ planId: "brp_late_cancel", status: "cancelled", revision: 2 } as never)), getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() } as never;
    let bridge: MediaFirstInpaintBridge | undefined;
    let assets: LibraryAsset[] = [];
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const props = { apiClient: imageClient, imageToolsApiClient: tools, repairSequenceApiClient: repairApi, previewOutput: sourceOutput, prompt: "fix the hand", setPrompt: vi.fn(), activeCreationArtifact: artifact, onCreationArtifactSave: vi.fn(async (value: CreationArtifact) => value), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), assets, onAssetChange: (asset: LibraryAsset) => { assets = [...assets.filter((item) => item.assetId !== asset.assetId), asset]; }, onInpaintBridgeChange: (value: MediaFirstInpaintBridge | undefined) => { bridge = value; }, primaryGenerateRef, mediaFirst: true };
    const view = render(<ImageGenerationComposer {...props} />);
    await chooseModel(user, "NovelAI V4.5 Full");
    await waitFor(() => expect(bridge?.applyFocusMask).toBeTypeOf("function"));
    await bridge!.applyFocusMask!(new File(["mask"], "mask.png", { type: "image/png" }), sourceOutput.assetId, { contextMargin: 0.25, targetMegapixels: 1, maskExpand: 8, feather: 12 });
    view.rerender(<ImageGenerationComposer {...props} assets={assets} />);
    await user.click(screen.getByRole("checkbox", { name: "部分修正後にBody Repairを続行" }));
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(screen.getByRole("button", { name: "Cancel sequence" })).toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: "Cancel sequence" }));
    resolveComposite?.({ runId: "run_focus_composite_late", status: "queued", purpose: "image_tool", outputKind: "image" });
    await waitFor(() => expect(cancelGeneration).toHaveBeenCalledWith("run_focus_composite_late"));
    expect(await screen.findByText(/late Focus Inpaint composite could not be cancelled/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Cancel sequence" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Cancel sequence" }));
    await waitFor(() => expect(cancelGeneration.mock.calls.filter(([runId]) => runId === "run_focus_composite_late")).toHaveLength(2));
  }, 15000);

  it("does not continue Body Repair when a cleared Focus sequence resolves its composite late", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const tools = createFakeImageToolsApiClient();
    const prepare = vi.spyOn(tools, "prepareFocusInpaint" as never) as unknown as ReturnType<typeof vi.fn>;
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    let resolveComposite: ((value: unknown) => void) | undefined;
    const createRun = vi.spyOn(tools, "createRun").mockImplementation(() => new Promise((resolve) => { resolveComposite = resolve as (value: unknown) => void; }) as never);
    const cancelGeneration = vi.fn(async (runId: string) => ({ id: runId, status: "cancelled", progress: 0, outputKind: "image" } as unknown as Job));
    imageClient.cancelGeneration = cancelGeneration;
    imageClient.getGeneration = async (runId: string) => ({ ...(await (createGeneration.mock.results[0]?.value as Promise<Job>)), id: runId, status: "succeeded", progress: 100, assetId: "ast_focus_patch_clear_late" } as Job);
    prepare.mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, sourceAssetId: sourceOutput.assetId, sourceChecksum: sourceOutput.checksum, maskAssetId: "ast_focus_mask_clear_late", box: { x: 100, y: 120, width: 256, height: 256 }, targetWidth: 1024, targetHeight: 1024, cropAsset: { assetId: "ast_focus_crop_clear_late", checksum: "c".repeat(64), width: 1024, height: 1024 }, cropMaskAsset: { assetId: "ast_focus_crop_mask_clear_late", checksum: "d".repeat(64), width: 1024, height: 1024 } });
    const continueSequence = vi.fn();
    const repairApi: RepairSequenceApiClient = { continueSequence, cancelSequence: vi.fn(async () => ({ planId: "brp_clear_late", status: "failed", errorCode: "cancelled" } as never)), getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() };
    let bridge: MediaFirstInpaintBridge | undefined;
    let assets: LibraryAsset[] = [];
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const props = { apiClient: imageClient, imageToolsApiClient: tools, repairSequenceApiClient: repairApi, previewOutput: sourceOutput, prompt: "fix the hand", setPrompt: vi.fn(), activeCreationArtifact: artifact, onCreationArtifactSave: vi.fn(async (value: CreationArtifact) => value), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), assets, onAssetChange: (asset: LibraryAsset) => { assets = [...assets.filter((item) => item.assetId !== asset.assetId), asset]; }, onInpaintBridgeChange: (value: MediaFirstInpaintBridge | undefined) => { bridge = value; }, primaryGenerateRef, mediaFirst: true };
    const view = render(<ImageGenerationComposer {...props} />);
    await chooseModel(user, "NovelAI V4.5 Full");
    await waitFor(() => expect(bridge?.applyFocusMask).toBeTypeOf("function"));
    await bridge!.applyFocusMask!(new File(["mask"], "mask.png", { type: "image/png" }), sourceOutput.assetId, { contextMargin: 0.25, targetMegapixels: 1, maskExpand: 8, feather: 12 });
    view.rerender(<ImageGenerationComposer {...props} assets={assets} />);
    await user.click(screen.getByRole("checkbox", { name: "部分修正後にBody Repairを続行" }));
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1));
    await user.click(screen.getByRole("button", { name: "テキストから画像" }));
    resolveComposite?.({ runId: "run_focus_composite_clear_late", status: "succeeded", purpose: "image_tool", outputKind: "image", outputVersionIds: ["outv_focus_composite_clear_late"] });
    await waitFor(() => expect(cancelGeneration).toHaveBeenCalledWith("run_focus_composite_clear_late"));
    expect(continueSequence).not.toHaveBeenCalled();
    expect(screen.queryByText("Focus Inpaint composite succeeded; Body Repair was started automatically.")).not.toBeInTheDocument();
  }, 15000);

  it.each([false, true])("does not continue a late Focus composite after switching Creation boundaries (cancel failure: %s)", async (cancellationFails) => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const tools = createFakeImageToolsApiClient();
    const prepare = vi.spyOn(tools, "prepareFocusInpaint" as never) as unknown as ReturnType<typeof vi.fn>;
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    let resolveComposite: ((value: unknown) => void) | undefined;
    const createRun = vi.spyOn(tools, "createRun").mockImplementation(() => new Promise((resolve) => { resolveComposite = resolve as (value: unknown) => void; }) as never);
    let lateCancelAttempts = 0;
    const cancelGeneration = vi.fn(async (runId: string) => {
      if (runId === "run_focus_composite_boundary_late" && cancellationFails && lateCancelAttempts++ === 0) throw new Error("private cancellation body");
      return { id: runId, status: "cancelled", progress: 0, outputKind: "image" } as unknown as Job;
    });
    const nextClient = createFakeImageGenerationApiClient();
    const nextCancelGeneration = vi.fn();
    nextClient.cancelGeneration = nextCancelGeneration;
    imageClient.cancelGeneration = cancelGeneration;
    imageClient.getGeneration = async (runId: string) => ({ ...(await (createGeneration.mock.results[0]?.value as Promise<Job>)), id: runId, status: "succeeded", progress: 100, assetId: "ast_focus_patch_boundary_late" } as Job);
    prepare.mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, sourceAssetId: sourceOutput.assetId, sourceChecksum: sourceOutput.checksum, maskAssetId: "ast_focus_mask_boundary_late", box: { x: 100, y: 120, width: 256, height: 256 }, targetWidth: 1024, targetHeight: 1024, cropAsset: { assetId: "ast_focus_crop_boundary_late", checksum: "c".repeat(64), width: 1024, height: 1024 }, cropMaskAsset: { assetId: "ast_focus_crop_mask_boundary_late", checksum: "d".repeat(64), width: 1024, height: 1024 } });
    const continueSequence = vi.fn();
    const repairApi: RepairSequenceApiClient = { continueSequence, cancelSequence: vi.fn(async () => ({ planId: "brp_boundary_late", status: "failed", errorCode: "cancelled" } as never)), getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() };
    let bridge: MediaFirstInpaintBridge | undefined;
    let assets: LibraryAsset[] = [];
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const nextArtifact: CreationArtifact = { ...artifact, id: "pdr_focus_project_next", label: "Next draft", prompt: "next document", revisionId: "prv_focus_2", revision: 2, updatedAt: "2026-01-02T00:00:00Z" };
    const props = { apiClient: imageClient, imageToolsApiClient: tools, repairSequenceApiClient: repairApi, previewOutput: sourceOutput, prompt: "fix the hand", setPrompt: vi.fn(), activeCreationArtifact: artifact, onCreationArtifactSave: vi.fn(async (value: CreationArtifact) => value), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), assets, onAssetChange: (asset: LibraryAsset) => { assets = [...assets.filter((item) => item.assetId !== asset.assetId), asset]; }, onInpaintBridgeChange: (value: MediaFirstInpaintBridge | undefined) => { bridge = value; }, primaryGenerateRef, mediaFirst: true };
    const view = render(<ImageGenerationComposer {...props} />);
    await chooseModel(user, "NovelAI V4.5 Full");
    await waitFor(() => expect(bridge?.applyFocusMask).toBeTypeOf("function"));
    await bridge!.applyFocusMask!(new File(["mask"], "mask.png", { type: "image/png" }), sourceOutput.assetId, { contextMargin: 0.25, targetMegapixels: 1, maskExpand: 8, feather: 12 });
    view.rerender(<ImageGenerationComposer {...props} assets={assets} />);
    await user.click(screen.getByRole("checkbox", { name: "部分修正後にBody Repairを続行" }));
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1));
    view.rerender(<ImageGenerationComposer {...props} activeCreationArtifact={undefined} assets={assets} />);
    await waitFor(() => expect(screen.queryByRole("button", { name: "Cancel sequence" })).not.toBeInTheDocument());
    view.rerender(<ImageGenerationComposer {...props} apiClient={nextClient} activeCreationArtifact={nextArtifact} assets={assets} />);
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("next document"));
    resolveComposite?.({ runId: "run_focus_composite_boundary_late", status: "succeeded", purpose: "image_tool", outputKind: "image", outputVersionIds: ["outv_focus_composite_boundary_late"] });
    await waitFor(() => expect(cancelGeneration).toHaveBeenCalledWith("run_focus_composite_boundary_late"));
    if (cancellationFails) {
      expect(await screen.findByText(/late Focus Inpaint composite could not be cancelled/)).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled();
      await user.click(screen.getByRole("button", { name: "Cancel sequence" }));
      await waitFor(() => expect(cancelGeneration.mock.calls.filter(([id]) => id === "run_focus_composite_boundary_late")).toHaveLength(2));
      await waitFor(() => expect(screen.queryByRole("button", { name: "Cancel sequence" })).not.toBeInTheDocument());
      expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("next document");
      expect(screen.queryByText("private cancellation body")).not.toBeInTheDocument();
    }
    expect(nextCancelGeneration).not.toHaveBeenCalled();
    expect(continueSequence).not.toHaveBeenCalled();
    expect(screen.queryByText("Focus Inpaint composite succeeded; Body Repair was started automatically.")).not.toBeInTheDocument();
  }, 15000);

  it("clears a restored Focus plan through the real Reference command before normal Generate", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const tools = createFakeImageToolsApiClient();
    const createRun = vi.spyOn(tools, "createRun");
    const cancelSequence = vi.fn(async () => ({ planId: "brp_focus_clear_command", status: "failed", errorCode: "cancelled" } as never));
    const focusPlan = { sourceType: "output_version" as const, sourceId: sourceOutput.outputVersionId, sourceAssetId: sourceOutput.assetId, sourceChecksum: sourceOutput.checksum, maskAssetId: "ast_focus_mask_command", box: { x: 100, y: 120, width: 256, height: 256 }, targetWidth: 1024, targetHeight: 1024, cropAsset: { assetId: "ast_focus_crop_command", checksum: "c".repeat(64), width: 1024, height: 1024 }, cropMaskAsset: { assetId: "ast_focus_crop_mask_command", checksum: "d".repeat(64), width: 1024, height: 1024 }, feather: 12, maskExpand: 8, maskChecksum: "e".repeat(64) };
    const snapshot = { schemaVersion: "1.0" as const, status: "failed" as const, sourceOutputVersionId: sourceOutput.outputVersionId, sourceOutputId: sourceOutput.runId, sourceAssetId: sourceOutput.assetId, sourceChecksum: sourceOutput.checksum, maskAssetId: focusPlan.maskAssetId, maskChecksum: focusPlan.maskChecksum, focusCompositeRunId: "run_focus_composite_command", focusOutputVersionId: "outv_focus_command", bodyRepairPlanId: "brp_focus_clear_command", errorMessage: "Repair sequence request failed (422)" };
    const repairApi: RepairSequenceApiClient = { continueSequence: vi.fn(), cancelSequence, getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() };
    const restoredArtifact = { ...artifact, settings: { repair_sequence: { enabled: true, idempotencyKey: "repair-sequence-clear-command", focusPlan, snapshot }, image_semantics: { inpaint: { assetId: focusPlan.cropAsset.assetId, maskAssetId: focusPlan.cropMaskAsset.assetId, addOriginalImage: true } } } };
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    render(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={tools} repairSequenceApiClient={repairApi} previewOutput={sourceOutput} activeCreationArtifact={restoredArtifact} prompt="portrait" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} primaryGenerateRef={primaryGenerateRef} mediaFirst />);
    await waitFor(() => expect(screen.getByRole("button", { name: "修正を再開" })).toBeInTheDocument());
    const prompt = screen.getByRole("textbox", { name: "Positive Prompt" });
    await user.click(prompt);
    await user.clear(prompt);
    await user.type(prompt, "/reference");
    await user.keyboard("{Enter}");
    await waitFor(() => expect(cancelSequence).toHaveBeenCalledWith({ idempotencyKey: "repair-sequence-clear-command" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).not.toBeDisabled());
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(createRun).not.toHaveBeenCalled();
  });

  it("retains cancellation targets and retry after Reference clear and a Creation/client switch", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const tools = createFakeImageToolsApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    imageClient.getGeneration = async (runId: string) => ({
      ...await (createGeneration.mock.results[0]?.value as Promise<Job>), id: runId, status: "queued", progress: 0,
    } as Job);
    let rejectCancellation: ((reason: Error) => void) | undefined;
    const firstCancellation = new Promise<Job>((_resolve, reject) => { rejectCancellation = reject; });
    let cancelAttempt = 0;
    const cancelGeneration = vi.fn(async (runId: string) => {
      if (cancelAttempt++ === 0) return firstCancellation;
      return { id: runId, status: "cancelled", progress: 0 } as Job;
    });
    imageClient.cancelGeneration = cancelGeneration;
    const cancelSequence = vi.fn(async () => ({ status: "cancelled" } as never));
    const repairApi: RepairSequenceApiClient = { continueSequence: vi.fn(), cancelSequence, getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() };
    const prepare = vi.spyOn(tools, "prepareFocusInpaint" as never) as unknown as ReturnType<typeof vi.fn>;
    prepare.mockResolvedValue({
      sourceType: "output_version", sourceId: sourceOutput.outputVersionId, sourceAssetId: sourceOutput.assetId,
      sourceChecksum: sourceOutput.checksum, maskAssetId: "ast_focus_cancel_boundary_mask",
      box: { x: 100, y: 120, width: 256, height: 256 }, targetWidth: 1024, targetHeight: 1024,
      cropAsset: { assetId: "ast_focus_cancel_boundary_crop", checksum: "c".repeat(64), width: 1024, height: 1024 },
      cropMaskAsset: { assetId: "ast_focus_cancel_boundary_cropmask", checksum: "d".repeat(64), width: 1024, height: 1024 },
    });
    let bridge: MediaFirstInpaintBridge | undefined;
    let assets: LibraryAsset[] = [];
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const props = {
      apiClient: imageClient, imageToolsApiClient: tools, repairSequenceApiClient: repairApi,
      activeCreationArtifact: artifact, prompt: "portrait", setPrompt: vi.fn(), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(),
      onInpaintBridgeChange: (value: MediaFirstInpaintBridge | undefined) => { bridge = value; },
      onAssetChange: (asset: LibraryAsset) => { assets = [...assets.filter((item) => item.assetId !== asset.assetId), asset]; },
      primaryGenerateRef, mediaFirst: true,
    };
    const view = render(<ImageGenerationComposer {...props} assets={assets} />);
    await chooseModel(user, "NovelAI V4.5 Full");
    await waitFor(() => expect(bridge?.applyFocusMask).toBeTypeOf("function"));
    await bridge!.applyFocusMask!(new File(["mask"], "mask.png", { type: "image/png" }), sourceOutput.assetId, { contextMargin: 0.25, targetMegapixels: 1, maskExpand: 8, feather: 12 });
    view.rerender(<ImageGenerationComposer {...props} assets={assets} />);
    await user.click(screen.getByRole("checkbox", { name: "部分修正後にBody Repairを続行" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    const focusRunId = (await (createGeneration.mock.results[0]?.value as Promise<Job>)).id;
    const promptInput = screen.getByRole("textbox", { name: "Positive Prompt" });
    await user.clear(promptInput);
    await user.type(promptInput, "/reference");
    await user.keyboard("{Enter}");
    await waitFor(() => expect(cancelGeneration).toHaveBeenCalledWith(focusRunId));
    await waitFor(() => expect(cancelSequence).toHaveBeenCalledTimes(1));
    const originalCancellation = cancelSequence.mock.calls[0];
    expect(screen.getByRole("button", { name: "Cancel sequence" })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Cancel sequence" }));
    expect(cancelGeneration).toHaveBeenCalledTimes(1);
    const nextClient = createFakeImageGenerationApiClient();
    const nextCancelGeneration = vi.fn();
    nextClient.cancelGeneration = nextCancelGeneration;
    const nextCancelSequence = vi.fn();
    const nextArtifact: CreationArtifact = { ...artifact, id: "pdr_focus_cancel_next_document", prompt: "next document", latestOutput: undefined, settings: {} };
    view.rerender(<ImageGenerationComposer {...props} apiClient={nextClient} repairSequenceApiClient={{ ...repairApi, cancelSequence: nextCancelSequence }} activeCreationArtifact={nextArtifact} prompt="next document" assets={[]} />);
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("next document"));
    expect(screen.getByRole("checkbox", { name: "部分修正後にBody Repairを続行" })).not.toBeChecked();
    expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled();
    rejectCancellation!(new Error("private cancellation response"));
    expect(await screen.findByText("Cancellation could not be confirmed; check the queue status.")).toBeInTheDocument();
    expect(screen.queryByText("private cancellation response")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Cancel sequence" }));
    await waitFor(() => expect(cancelGeneration).toHaveBeenCalledTimes(2));
    expect(cancelGeneration.mock.calls[1]).toEqual([focusRunId]);
    expect(cancelSequence.mock.calls[1]).toEqual(originalCancellation);
    expect(nextCancelGeneration).not.toHaveBeenCalled();
    expect(nextCancelSequence).not.toHaveBeenCalled();
    await waitFor(() => expect(screen.queryByRole("button", { name: "Cancel sequence" })).not.toBeInTheDocument());
    expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("next document");
    expect(screen.getByRole("checkbox", { name: "部分修正後にBody Repairを続行" })).not.toBeChecked();
  }, 15000);

  it("restores the saved Focus sequence and crop Inpaint binding from the server Creation shape", async () => {
    const imageClient = createFakeImageGenerationApiClient();
    const imageTools = createFakeImageToolsApiClient();
    imageClient.getGeneration = vi.fn(async () => ({ id: sourceOutput.runId, status: "succeeded", progress: 100, prompt: "source output", profile: "Image generation", createdAt: "2026-10-15T00:00:00Z", outputVersionId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, output: { assetRoute: `/api/v1/assets/${sourceOutput.assetId}/content`, width: 0, height: 0, label: "Source output" } } as Job));
    const inspect = vi.spyOn(imageTools, "inspect").mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, checksum: sourceOutput.checksum, parentAvailable: false, metadata: { width: sourceOutput.width, height: sourceOutput.height } });
    const originalGetCapabilities = imageClient.getCapabilities.bind(imageClient);
    imageClient.getCapabilities = async (): Promise<ImageGenerationCapabilities> => {
      const capabilities = await originalGetCapabilities();
      return { ...capabilities, capabilities: capabilities.capabilities.map((item, index) => index === 0 ? { ...item, capabilityId: "ims_fake_novelai_v45_full", structuredCapabilities: undefined } : item) };
    };
    const originalGetCatalog = imageClient.getImageGenerationCatalog!;
    let releaseCatalog: ((catalog: ImageGenerationCatalog) => void) | undefined;
    imageClient.getImageGenerationCatalog = () => new Promise<ImageGenerationCatalog>((resolve) => { releaseCatalog = resolve; });
    const focusPlan = {
      sourceType: "output_version" as const,
      sourceId: sourceOutput.outputVersionId,
      sourceAssetId: sourceOutput.assetId,
      sourceChecksum: sourceOutput.checksum,
      maskAssetId: "ast_focus_mask_saved_shape",
      box: { x: 96, y: 112, width: 320, height: 320 },
      targetWidth: 1024,
      targetHeight: 1024,
      cropAsset: { assetId: "ast_focus_crop_saved_shape", checksum: "a".repeat(64), width: 1024, height: 1024 },
      cropMaskAsset: { assetId: "ast_focus_crop_mask_saved_shape", checksum: "b".repeat(64), width: 1024, height: 1024 },
      feather: 12,
      maskExpand: 8,
      maskChecksum: "c".repeat(64),
    };
    const snapshot = {
      schemaVersion: "1.0" as const,
      status: "focus_prepare" as const,
      sourceOutputVersionId: sourceOutput.outputVersionId,
      sourceOutputId: sourceOutput.runId,
      sourceAssetId: sourceOutput.assetId,
      sourceChecksum: sourceOutput.checksum,
      maskAssetId: focusPlan.maskAssetId,
      maskChecksum: focusPlan.maskChecksum,
    };
    const restoredArtifact = {
      ...artifact,
      latestOutput: undefined,
      settings: {
        image_model_selection_id: "ims_fake_novelai_v45_full",
        image_semantics: { characters: [], preserveCharacterOrder: true, inpaint: { assetId: focusPlan.cropAsset.assetId, maskAssetId: focusPlan.cropMaskAsset.assetId, addOriginalImage: true }, vibes: [] },
        repair_sequence: {
          enabled: true,
          idempotencyKey: "repair-sequence-saved-shape",
          sourceOutputVersionId: sourceOutput.outputVersionId,
          sourceAssetId: sourceOutput.assetId,
          sourceChecksum: sourceOutput.checksum,
          maskAssetId: focusPlan.maskAssetId,
          maskChecksum: focusPlan.maskChecksum,
          focusPlan,
          snapshot,
        },
      },
    };
    const view = render(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={imageTools} repairSequenceApiClient={{ continueSequence: vi.fn(), getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() }} activeCreationArtifact={restoredArtifact} prompt="portrait" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
    const checkbox = await screen.findByRole("checkbox", { name: "部分修正後にBody Repairを続行" });
    await waitFor(() => expect(checkbox).toBeChecked());
    releaseCatalog?.(await originalGetCatalog());
    await waitFor(() => expect(screen.getByRole("button", { name: "部分修正" })).toHaveAttribute("aria-pressed", "true"));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    view.rerender(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={imageTools} repairSequenceSnapshot={{ ...snapshot, status: "focus_generation" }} repairSequenceApiClient={{ continueSequence: vi.fn(), getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() }} activeCreationArtifact={restoredArtifact} prompt="portrait" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    expect(inspect).toHaveBeenCalledTimes(1);
  });

  it("re-attests and pins the persisted original through Focus composite and Body Repair after a remounted latest output", async () => {
    const imageClient = createFakeImageGenerationApiClient();
    const imageTools = createFakeImageToolsApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const sourceJob = {
      id: sourceOutput.runId,
      status: "succeeded" as const,
      progress: 100,
      prompt: "source output",
      profile: "Image generation",
      createdAt: "2026-10-15T00:00:00Z",
      outputVersionId: sourceOutput.outputVersionId,
      assetId: sourceOutput.assetId,
      output: { assetRoute: sourceOutput.assetRoute, width: 0, height: 0, label: "Source output" },
    } as Job;
    const ownFocusOutput = {
      ...sourceOutput,
      runId: "run_focus_own_remount",
      outputVersionId: "outv_focus_own_remount",
      assetId: "ast_focus_own_remount",
      checksum: "d".repeat(64),
      assetRoute: "/api/v1/assets/ast_focus_own_remount/content",
      label: "Focus output",
    };
    const ownCompositeOutput = {
      ...ownFocusOutput,
      runId: "run_sim_image_tool_focus_composite",
      outputVersionId: "outv_composite_own_remount",
      assetId: "ast_composite_own_remount",
      checksum: "e".repeat(64),
      assetRoute: "/api/v1/assets/ast_composite_own_remount/content",
    };
    const getGeneration = vi.fn(async (runId: string) => {
      if (runId === sourceOutput.runId) return sourceJob;
      const created = await (createGeneration.mock.results[0]?.value as Promise<Job>);
      if (runId !== created.id) return { ...created, id: runId, status: "succeeded", progress: 100 } as Job;
      return {
        ...created,
        id: runId,
        status: "succeeded" as const,
        progress: 100,
        outputVersionId: ownFocusOutput.outputVersionId,
        assetId: ownFocusOutput.assetId,
        output: { assetRoute: ownFocusOutput.assetRoute, width: ownFocusOutput.width, height: ownFocusOutput.height, label: ownFocusOutput.label },
      } as Job;
    });
    imageClient.getGeneration = getGeneration;
    const inspect = vi.spyOn(imageTools, "inspect").mockResolvedValue({
      sourceType: "output_version",
      sourceId: sourceOutput.outputVersionId,
      assetId: sourceOutput.assetId,
      checksum: sourceOutput.checksum,
      parentAvailable: false,
      metadata: { width: sourceOutput.width, height: sourceOutput.height },
    });
    const cancelGeneration = vi.fn(async (runId: string) => ({ id: runId, status: "cancelled", progress: 0 } as unknown as Job));
    imageClient.cancelGeneration = cancelGeneration;
    const createRun = vi.spyOn(imageTools, "createRun");
    const getCompositeRun = vi.spyOn(imageTools, "getRun" as never) as unknown as ReturnType<typeof vi.fn>;
    getCompositeRun.mockResolvedValue({ runId: ownCompositeOutput.runId, status: "succeeded", outputAssetIds: [ownCompositeOutput.assetId], outputAssetUrls: [ownCompositeOutput.assetRoute], outputVersionIds: [ownCompositeOutput.outputVersionId] });
    const planBase = { planId: "brp_focus_remount", status: "awaiting_target" as const, revision: 1, sourceOutputVersionId: ownCompositeOutput.outputVersionId, sourceOutputId: ownCompositeOutput.runId, sourceAssetId: ownCompositeOutput.assetId, sourceChecksum: ownCompositeOutput.checksum, sourceContentUrl: ownCompositeOutput.assetRoute, sourceWidth: ownCompositeOutput.width, sourceHeight: ownCompositeOutput.height, persons: [], warnings: [] };
    const readyPlan = { ...planBase, status: "ready" as const, revision: 2, finalMaskAssetId: "ast_final_mask_remount" } as never;
    const completedPlan = { ...planBase, status: "completed" as const, revision: 3, resultOutputVersionId: "outv_body_repair_remount", repairRunId: "run_body_repair_remount" } as never;
    const continueSequence = vi.fn(async (input) => ({
      sequence: { schemaVersion: "1.0", status: "body_repair", sourceOutputVersionId: input.sourceOutputVersionId, sourceOutputId: "out_sourcelegacy", sourceAssetId: sourceOutput.assetId, sourceChecksum: sourceOutput.checksum, maskAssetId: input.maskAssetId, maskChecksum: input.maskChecksum, focusRunId: input.focusRunId, focusCompositeRunId: input.focusCompositeRunId, focusOutputVersionId: input.focusOutputVersionId },
      plan: planBase as never,
    } as never));
    const cancelSequence = vi.fn(async () => ({ ...planBase, status: "failed", errorCode: "cancelled" } as never));
    const repairApi: RepairSequenceApiClient = {
      continueSequence,
      cancelSequence,
      getBodyRepairPlan: vi.fn(),
      autoSelectTarget: vi.fn(async () => readyPlan),
    };
    const generateBodyRepair = vi.fn(async () => ({ plan: completedPlan, job: { id: "run_body_repair_remount", status: "queued", progress: 0, prompt: "repair", profile: "Body Repair", createdAt: "2026-01-01T00:00:00Z" } as Job }));
    imageClient.generateBodyRepair = generateBodyRepair;
    const persisted = savedFocusArtifact("pdr_focus_own_remount", "own Focus remount");
    const repairSettings = persisted.settings.repair_sequence as Record<string, unknown>;
    const sequence = { ...(repairSettings.snapshot as RepairSequenceSnapshot), sourceOutputId: "out_sourcelegacy", sourceRunId: sourceOutput.runId };
    const restoredArtifact: CreationArtifact = {
      ...persisted,
      latestOutput: ownFocusOutput,
      settings: {
        ...persisted.settings,
        repair_sequence: {
          ...repairSettings,
          snapshot: sequence,
        },
      },
    };
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    let bridge: MediaFirstInpaintBridge | undefined;
    const bridgeSources: Array<{ runId?: string; outputVersionId?: string; assetId?: string; checksum?: string }> = [];
    const onJobCreated = vi.fn();
    const onInpaintBridgeChange = (value: MediaFirstInpaintBridge | undefined) => { bridge = value; if (value?.sourceOutput) bridgeSources.push(value.sourceOutput); };
    const view = render(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={imageTools} repairSequenceApiClient={repairApi} activeCreationArtifact={restoredArtifact} previewOutput={ownFocusOutput} previewOutputIsExplicit={false} prompt="own Focus remount" setPrompt={vi.fn()} onJobCreated={onJobCreated} onOpenLibrary={vi.fn()} assets={[]} primaryGenerateRef={primaryGenerateRef} onInpaintBridgeChange={onInpaintBridgeChange} mediaFirst />);
    await screen.findByRole("checkbox", { name: "部分修正後にBody Repairを続行" });
    await waitFor(() => expect(getGeneration).toHaveBeenCalledWith(sourceOutput.runId));
    await waitFor(() => expect(inspect).toHaveBeenCalledWith({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId }));
    await waitFor(() => expect(bridge?.sourceOutput).toEqual(expect.objectContaining({ runId: sourceOutput.runId, outputVersionId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, checksum: sourceOutput.checksum })));
    expect(cancelGeneration).not.toHaveBeenCalled();
    expect(await screen.findByRole("button", { name: "Generate" })).toBeEnabled();
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(createGeneration.mock.calls[0]?.[0].imageSemantics).toMatchObject({ inpaint: { assetId: "ast_focus_crop_saved_error", maskAssetId: "ast_focus_crop_mask_saved_error" } });
    const focusJob = await (createGeneration.mock.results[0]?.value as Promise<Job>);
    view.rerender(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={imageTools} repairSequenceApiClient={repairApi} activeCreationArtifact={{ ...restoredArtifact, latestOutput: { ...ownFocusOutput, runId: focusJob.id } }} previewOutput={ownFocusOutput} previewOutputIsExplicit={false} prompt="own Focus remount" setPrompt={vi.fn()} onJobCreated={onJobCreated} onOpenLibrary={vi.fn()} assets={[]} primaryGenerateRef={primaryGenerateRef} onInpaintBridgeChange={onInpaintBridgeChange} mediaFirst />);
    await waitFor(() => expect(getGeneration).toHaveBeenCalledWith(focusJob.id), { timeout: 4000 });
    await waitFor(() => expect(onJobCreated).toHaveBeenCalledWith(expect.objectContaining({ id: focusJob.id, outputVersionId: ownFocusOutput.outputVersionId, assetId: ownFocusOutput.assetId })), { timeout: 4000 });
    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1), { timeout: 5000 });
    await waitFor(() => expect(continueSequence).toHaveBeenCalledWith(expect.objectContaining({ sourceOutputVersionId: sourceOutput.outputVersionId, sourceChecksum: sourceOutput.checksum, focusRunId: focusJob.id, focusCompositeRunId: ownCompositeOutput.runId, focusOutputVersionId: ownCompositeOutput.outputVersionId })), { timeout: 5000 });
    await waitFor(() => expect(generateBodyRepair).toHaveBeenCalledTimes(1), { timeout: 5000 });
    expect(bridgeSources.length).toBeGreaterThan(0);
    expect(bridgeSources.some((value) => value.outputVersionId === ownFocusOutput.outputVersionId && value.assetId === ownFocusOutput.assetId && value.checksum === ownFocusOutput.checksum)).toBe(true);
    expect(bridgeSources.at(-1)).toEqual(expect.objectContaining({ runId: sourceOutput.runId, outputVersionId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, checksum: sourceOutput.checksum }));
    expect(cancelGeneration).not.toHaveBeenCalled();
    expect(cancelSequence).not.toHaveBeenCalled();
  }, 15000);

  it("rejects a latest output that reuses the persisted OutputVersion with another Run", async () => {
    const imageClient = createFakeImageGenerationApiClient();
    imageClient.getGeneration = vi.fn(async (runId: string) => ({
      id: runId,
      status: "succeeded",
      progress: 100,
      prompt: "source output",
      profile: "Image generation",
      createdAt: "2026-10-15T00:00:00Z",
      outputVersionId: sourceOutput.outputVersionId,
      assetId: sourceOutput.assetId,
      output: { assetRoute: sourceOutput.assetRoute, width: 0, height: 0, label: "Source output" },
    } as Job));
    const imageTools = createFakeImageToolsApiClient();
    vi.spyOn(imageTools, "inspect").mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, checksum: sourceOutput.checksum, parentAvailable: false, metadata: { width: sourceOutput.width, height: sourceOutput.height } });
    const cancelSequence = vi.fn(async () => ({ planId: "brp_focus_lineage_latest", status: "failed" } as never));
    const lineageArtifact = savedFocusArtifact("pdr_focus_lineage_latest", "lineage latest");
    const lineageRepairSettings = lineageArtifact.settings.repair_sequence as Record<string, unknown>;
    const restoredArtifact: CreationArtifact = {
      ...lineageArtifact,
      latestOutput: { ...sourceOutput, runId: "run_focus_contradictory_latest" },
      settings: {
        ...lineageArtifact.settings,
        repair_sequence: {
          ...lineageRepairSettings,
          snapshot: { ...(lineageRepairSettings.snapshot as RepairSequenceSnapshot), sourceOutputId: "out_sourcelegacy", sourceRunId: sourceOutput.runId },
        },
      },
    };
    render(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={imageTools} repairSequenceApiClient={{ continueSequence: vi.fn(), cancelSequence, getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() }} activeCreationArtifact={restoredArtifact} prompt="lineage latest" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
    await waitFor(() => expect(cancelSequence).toHaveBeenCalledWith({ idempotencyKey: "repair-sequence-pdr_focus_lineage_latest" }), { timeout: 3000 });
    await new Promise((resolve) => window.setTimeout(resolve, 20));
    expect(cancelSequence).toHaveBeenCalledTimes(1);
  });

  it("rejects an explicit preview that reuses the persisted source with another Run", async () => {
    const imageClient = createFakeImageGenerationApiClient();
    const imageTools = createFakeImageToolsApiClient();
    imageClient.getGeneration = vi.fn(async (runId: string) => ({ id: runId, status: "succeeded", progress: 100, prompt: "source output", profile: "Image generation", createdAt: "2026-10-15T00:00:00Z", outputVersionId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, output: { assetRoute: sourceOutput.assetRoute, width: 0, height: 0, label: "Source output" } } as Job));
    vi.spyOn(imageTools, "inspect").mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, checksum: sourceOutput.checksum, parentAvailable: false, metadata: { width: sourceOutput.width, height: sourceOutput.height } });
    const cancelSequence = vi.fn(async () => ({ planId: "brp_focus_lineage_preview", status: "failed" } as never));
    const restoredArtifact = savedFocusArtifact("pdr_focus_lineage_preview", "lineage preview");
    render(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={imageTools} repairSequenceApiClient={{ continueSequence: vi.fn(), cancelSequence, getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() }} activeCreationArtifact={{ ...restoredArtifact, latestOutput: sourceOutput }} previewOutput={{ ...sourceOutput, runId: "run_focus_contradictory_preview" }} prompt="lineage preview" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
    await waitFor(() => expect(cancelSequence).toHaveBeenCalledWith({ idempotencyKey: "repair-sequence-pdr_focus_lineage_preview" }), { timeout: 3000 });
  });

  it("rejects a latest output that contradicts the active Run's OutputVersion", async () => {
    const imageClient = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration").mockResolvedValue({
      id: "run_focus_active_lineage",
      status: "queued",
      progress: 0,
      prompt: "lineage active",
      profile: "Image generation",
      createdAt: "2026-10-15T00:00:00Z",
      outputVersionId: "outv_focus_active_lineage",
      assetId: "ast_focus_active_lineage",
    } as Job);
    imageClient.getGeneration = vi.fn(async (runId: string) => ({
      id: runId,
      status: "succeeded",
      progress: 100,
      prompt: "source output",
      profile: "Image generation",
      createdAt: "2026-10-15T00:00:00Z",
      outputVersionId: sourceOutput.outputVersionId,
      assetId: sourceOutput.assetId,
      output: { assetRoute: sourceOutput.assetRoute, width: 0, height: 0, label: "Source output" },
    } as Job));
    const imageTools = createFakeImageToolsApiClient();
    vi.spyOn(imageTools, "inspect").mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, checksum: sourceOutput.checksum, parentAvailable: false, metadata: { width: sourceOutput.width, height: sourceOutput.height } });
    const cancelSequence = vi.fn(async () => ({ planId: "brp_focus_lineage_active", status: "failed" } as never));
    const restoredArtifact = savedFocusArtifact("pdr_focus_lineage_active", "lineage active");
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    let view: ReturnType<typeof render> | undefined;
    const props = { apiClient: imageClient, imageToolsApiClient: imageTools, repairSequenceApiClient: { continueSequence: vi.fn(), cancelSequence, getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() } as RepairSequenceApiClient, activeCreationArtifact: restoredArtifact, prompt: "lineage active", setPrompt: vi.fn(), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), assets: [], primaryGenerateRef, mediaFirst: true };
    view = render(<ImageGenerationComposer {...props} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    view.rerender(<ImageGenerationComposer {...props} activeCreationArtifact={{ ...restoredArtifact, latestOutput: { ...sourceOutput, runId: "run_focus_contradictory_latest_active", outputVersionId: "outv_focus_active_lineage", assetId: "ast_focus_active_lineage", checksum: "e".repeat(64), label: "Active lineage output" } }} />);
    await waitFor(() => expect(cancelSequence).toHaveBeenCalledWith({ idempotencyKey: "repair-sequence-pdr_focus_lineage_active" }), { timeout: 3000 });
  });

  it("rejects a reused immutable Asset with another checksum and Run without repeating cancellation", async () => {
    const imageClient = createFakeImageGenerationApiClient();
    imageClient.getGeneration = vi.fn(async () => ({
      id: sourceOutput.runId,
      status: "succeeded",
      progress: 100,
      prompt: "source output",
      profile: "Image generation",
      createdAt: "2026-10-15T00:00:00Z",
      outputVersionId: sourceOutput.outputVersionId,
      assetId: sourceOutput.assetId,
      output: { assetRoute: sourceOutput.assetRoute, width: 0, height: 0, label: "Source output" },
    } as Job));
    const imageTools = createFakeImageToolsApiClient();
    vi.spyOn(imageTools, "inspect").mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, checksum: sourceOutput.checksum, parentAvailable: false, metadata: { width: sourceOutput.width, height: sourceOutput.height } });
    const cancelSequence = vi.fn(async () => ({ planId: "brp_focus_lineage_asset", status: "failed" } as never));
    const restoredArtifact = savedFocusArtifact("pdr_focus_lineage_asset", "lineage asset");
    render(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={imageTools} repairSequenceApiClient={{ continueSequence: vi.fn(), cancelSequence, getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() }} activeCreationArtifact={{ ...restoredArtifact, latestOutput: { ...sourceOutput, runId: "run_focus_reused_asset", checksum: "f".repeat(64) } }} prompt="lineage asset" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
    await waitFor(() => expect(cancelSequence).toHaveBeenCalledWith({ idempotencyKey: "repair-sequence-pdr_focus_lineage_asset" }), { timeout: 3000 });
    await new Promise((resolve) => window.setTimeout(resolve, 20));
    expect(cancelSequence).toHaveBeenCalledTimes(1);
  });

  it("keeps a guard cancellation failure visible and retryable without clearing Focus", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    imageClient.getGeneration = vi.fn(async () => ({
      id: sourceOutput.runId,
      status: "succeeded",
      progress: 100,
      prompt: "source output",
      profile: "Image generation",
      createdAt: "2026-10-15T00:00:00Z",
      outputVersionId: sourceOutput.outputVersionId,
      assetId: sourceOutput.assetId,
      output: { assetRoute: sourceOutput.assetRoute, width: 0, height: 0, label: "Source output" },
    } as Job));
    const imageTools = createFakeImageToolsApiClient();
    vi.spyOn(imageTools, "inspect").mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, checksum: sourceOutput.checksum, parentAvailable: false, metadata: { width: sourceOutput.width, height: sourceOutput.height } });
    const cancelGeneration = vi.fn(async (runId: string) => ({ id: runId, status: "cancelled", progress: 0 } as unknown as Job));
    imageClient.cancelGeneration = cancelGeneration;
    const cancelSequence = vi.fn(async () => { throw new Error("cancel rejected"); });
    const restoredArtifact = savedFocusArtifact("pdr_focus_guard_cancel_failure", "guard cancel failure");
    render(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={imageTools} repairSequenceApiClient={{ continueSequence: vi.fn(), cancelSequence, getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() }} activeCreationArtifact={{ ...restoredArtifact, latestOutput: { ...sourceOutput, runId: "run_focus_guard_contradiction" } }} prompt="guard cancel failure" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
    await waitFor(() => expect(cancelSequence).toHaveBeenCalledWith({ idempotencyKey: "repair-sequence-pdr_focus_guard_cancel_failure" }), { timeout: 3000 });
    expect(await screen.findByText("Cancellation could not be confirmed; check the queue status.")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "部分修正後にBody Repairを続行" })).toBeChecked();
    expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled();
    const cancelButton = screen.getByRole("button", { name: "Cancel sequence" });
    expect(cancelButton).toBeInTheDocument();
    await user.click(cancelButton);
    await waitFor(() => expect(cancelSequence).toHaveBeenCalledTimes(2));
    expect(screen.getByRole("button", { name: "Cancel sequence" })).toBeInTheDocument();
    expect(cancelGeneration).not.toHaveBeenCalled();
  });

  it("clears the Focus pin only after guard cancellation succeeds", async () => {
    const imageClient = createFakeImageGenerationApiClient();
    imageClient.getGeneration = vi.fn(async () => ({
      id: sourceOutput.runId,
      status: "succeeded",
      progress: 100,
      prompt: "source output",
      profile: "Image generation",
      createdAt: "2026-10-15T00:00:00Z",
      outputVersionId: sourceOutput.outputVersionId,
      assetId: sourceOutput.assetId,
      output: { assetRoute: sourceOutput.assetRoute, width: 0, height: 0, label: "Source output" },
    } as Job));
    const imageTools = createFakeImageToolsApiClient();
    vi.spyOn(imageTools, "inspect").mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, checksum: sourceOutput.checksum, parentAvailable: false, metadata: { width: sourceOutput.width, height: sourceOutput.height } });
    const cancelSequence = vi.fn(async () => ({ planId: "brp_focus_guard_cancel_success", status: "cancelled" } as never));
    const restoredArtifact = savedFocusArtifact("pdr_focus_guard_cancel_success", "guard cancel success");
    render(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={imageTools} repairSequenceApiClient={{ continueSequence: vi.fn(), cancelSequence, getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() }} activeCreationArtifact={{ ...restoredArtifact, latestOutput: { ...sourceOutput, runId: "run_focus_guard_success_contradiction" } }} prompt="guard cancel success" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
    await waitFor(() => expect(cancelSequence).toHaveBeenCalledWith({ idempotencyKey: "repair-sequence-pdr_focus_guard_cancel_success" }), { timeout: 3000 });
    await waitFor(() => expect(screen.getByRole("checkbox", { name: "部分修正後にBody Repairを続行" })).not.toBeChecked());
    expect(screen.queryByRole("button", { name: "Cancel sequence" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled();
  });

  it("can disable and re-enable a prepared Focus when the HTTP plan does not exist yet", async () => {
    const user = userEvent.setup();
    const fetchImpl = vi.fn().mockImplementation(async () => new Response(JSON.stringify({ detail: "Body Repair plan not found" }), { status: 404 }));
    const repairApi = createHttpRepairSequenceApiClient({ fetchImpl });
    render(<ImageGenerationComposer apiClient={createFakeImageGenerationApiClient()} imageToolsApiClient={createFakeImageToolsApiClient()} repairSequenceApiClient={repairApi} activeCreationArtifact={{ ...savedFocusArtifact("pdr_focus_http_not_created", "prepared Focus"), latestOutput: sourceOutput }} prompt="prepared Focus" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);

    const enabled = await screen.findByRole("checkbox", { name: "部分修正後にBody Repairを続行" });
    await waitFor(() => expect(enabled).toBeEnabled());
    await user.click(enabled);
    await waitFor(() => expect(screen.getByText("Repair sequence cancelled")).toBeInTheDocument());
    expect(enabled).not.toBeChecked();
    expect(enabled).toBeEnabled();
    expect(screen.queryByText("Cancellation could not be confirmed; check the queue status.")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled();
    expect(fetchImpl.mock.calls.some(([url]) => url === "/api/v1/body-repairs/sequence/cancel")).toBe(true);

    await user.click(enabled);
    expect(enabled).toBeChecked();
    expect(screen.queryByText("Repair sequence cancelled.", { exact: true })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled();
  });

  it("releases a cancelled Focus on preview change without cancelling the terminal sequence again", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const cancelGeneration = vi.fn();
    imageClient.cancelGeneration = cancelGeneration;
    const cancelSequence = vi.fn(async () => ({ status: "cancelled" } as never));
    const restored = { ...savedFocusArtifact("pdr_focus_terminal_cancel", "terminal cancellation"), latestOutput: sourceOutput };
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const props = { apiClient: imageClient, imageToolsApiClient: createFakeImageToolsApiClient(), repairSequenceApiClient: { continueSequence: vi.fn(), cancelSequence, getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() } as RepairSequenceApiClient, activeCreationArtifact: restored, prompt: "terminal cancellation", setPrompt: vi.fn(), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), assets: [], primaryGenerateRef, mediaFirst: true };
    const view = render(<ImageGenerationComposer {...props} />);
    await user.click(await screen.findByRole("button", { name: "Cancel sequence" }));
    await waitFor(() => expect(cancelSequence).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(screen.getByRole("checkbox", { name: "部分修正後にBody Repairを続行" })).not.toBeChecked());
    expect(await screen.findByText("Repair sequence cancelled")).toBeInTheDocument();
    view.rerender(<ImageGenerationComposer {...props} previewOutput={{ ...sourceOutput, runId: "run_focus_terminal_other", outputVersionId: "outv_focus_terminal_other", assetId: "ast_focus_terminal_other", assetRoute: "/api/v1/assets/ast_focus_terminal_other/content", checksum: "c".repeat(64) }} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(createGeneration.mock.calls[0][0].imageSemantics?.inpaint).toBeUndefined();
    expect(cancelSequence).toHaveBeenCalledTimes(1);
    expect(cancelGeneration).not.toHaveBeenCalled();
  });

  it("rejects a same OutputVersion with another Asset when Run identity is missing", async () => {
    const imageClient = createFakeImageGenerationApiClient();
    imageClient.getGeneration = vi.fn(async () => ({
      id: sourceOutput.runId,
      status: "succeeded",
      progress: 100,
      prompt: "source output",
      profile: "Image generation",
      createdAt: "2026-10-15T00:00:00Z",
      outputVersionId: sourceOutput.outputVersionId,
      assetId: sourceOutput.assetId,
      output: { assetRoute: sourceOutput.assetRoute, width: 0, height: 0, label: "Source output" },
    } as Job));
    const imageTools = createFakeImageToolsApiClient();
    vi.spyOn(imageTools, "inspect").mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, checksum: sourceOutput.checksum, parentAvailable: false, metadata: { width: sourceOutput.width, height: sourceOutput.height } });
    const cancelSequence = vi.fn(async () => ({ planId: "brp_focus_lineage_missing_run", status: "failed" } as never));
    const restoredArtifact = savedFocusArtifact("pdr_focus_lineage_missing_run", "lineage missing run");
    render(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={imageTools} repairSequenceApiClient={{ continueSequence: vi.fn(), cancelSequence, getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() }} activeCreationArtifact={{ ...restoredArtifact, latestOutput: { ...sourceOutput, runId: undefined, assetId: "ast_focus_other_asset", assetRoute: "/api/v1/assets/ast_focus_other_asset/content" } }} prompt="lineage missing run" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
    await waitFor(() => expect(cancelSequence).toHaveBeenCalledWith({ idempotencyKey: "repair-sequence-pdr_focus_lineage_missing_run" }), { timeout: 3000 });
    await new Promise((resolve) => window.setTimeout(resolve, 20));
    expect(cancelSequence).toHaveBeenCalledTimes(1);
  });

  it("shows a bounded restore error when the saved Focus source cannot be verified", async () => {
    const imageClient = createFakeImageGenerationApiClient();
    imageClient.getGeneration = vi.fn(async () => { throw new Error("raw server body must stay hidden"); });
    const imageTools = createFakeImageToolsApiClient();
    render(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={imageTools} repairSequenceApiClient={{ continueSequence: vi.fn(), getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() }} activeCreationArtifact={savedFocusArtifact("pdr_focus_restore_error", "restore error") } prompt="restore error" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
    await screen.findByRole("checkbox", { name: "部分修正後にBody Repairを続行" });
    expect(await screen.findByText("The saved Focus source could not be verified after reload. Select the original image again before generating.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled();
    expect(screen.queryByText("raw server body must stay hidden")).not.toBeInTheDocument();
  });

  it("rehydrates persisted character action tags and normalized character regions", async () => {
    const imageClient = createFakeImageGenerationApiClient();
    const onCurrentCreationStateChange = vi.fn();
    const restoredArtifact: CreationArtifact = {
      ...artifact,
      latestOutput: undefined,
      settings: {
        image_model_selection_id: "ims_fake_novelai_v45_full",
        image_semantics: {
          characters: [{ prompt: "red hair", negativePrompt: "blurry", actionTags: ["source#smile", "target#face"], region: { x: 0.1, y: 0.2, width: 0.4, height: 0.5 } }],
          preserveCharacterOrder: true,
          vibes: [],
        },
      },
    };
    render(<ImageGenerationComposer apiClient={imageClient} activeCreationArtifact={restoredArtifact} prompt="portrait" setPrompt={vi.fn()} onCurrentCreationStateChange={onCurrentCreationStateChange} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
    await waitFor(() => {
      const states = onCurrentCreationStateChange.mock.calls.map(([state]) => state as { settings?: { image_semantics?: { characters?: Array<{ actionTags?: string[]; region?: { x: number; y: number; width: number; height: number } }> } } });
      expect(states.some((state) => state.settings?.image_semantics?.characters?.[0]?.actionTags?.join(",") === "source#smile,target#face")).toBe(true);
    });
    const latest = onCurrentCreationStateChange.mock.calls.at(-1)?.[0] as { settings?: { image_semantics?: { characters?: Array<{ region?: { x: number; y: number; width: number; height: number } }> } } };
    expect(latest.settings?.image_semantics?.characters?.[0]?.region).toEqual({ x: 0.1, y: 0.2, width: 0.4, height: 0.5 });
  });

  it("keeps the restored Focus source through a dirty CAS save and Focus submission", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const imageTools = createFakeImageToolsApiClient();
    const sourceJob = { id: sourceOutput.runId, status: "succeeded" as const, progress: 100, prompt: "source output", profile: "Image generation", createdAt: "2026-10-15T00:00:00Z", outputVersionId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, output: { assetRoute: `/api/v1/assets/${sourceOutput.assetId}/content`, width: 0, height: 0, label: "Source output" } } as Job;
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    imageClient.getGeneration = vi.fn(async (runId: string) => {
      if (runId === sourceOutput.runId) return sourceJob;
      const created = await (createGeneration.mock.results[0]?.value as Promise<Job>);
      return { ...created, id: runId, status: "succeeded", progress: 100, assetId: "ast_focus_patch_dirty" } as Job;
    });
    vi.spyOn(imageTools, "inspect").mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, checksum: sourceOutput.checksum, parentAvailable: false, metadata: { width: sourceOutput.width, height: sourceOutput.height } });
    const cancelGeneration = vi.fn(async () => ({ ...sourceJob, status: "cancelled" as const }));
    imageClient.cancelGeneration = cancelGeneration;
    const repairApi: RepairSequenceApiClient = { continueSequence: vi.fn(), getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() };
    const snapshots: Array<{ status: string; sourceOutputVersionId: string; sourceAssetId: string; sourceChecksum: string }> = [];
    const onJobCreated = vi.fn();
    let view: ReturnType<typeof render> | undefined;
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const initialArtifact = savedFocusArtifact("pdr_focus_dirty_save", "dirty Focus draft");
    const save = vi.fn(async (current: CreationArtifact, prompt: string, state?: { settings?: Record<string, unknown> }) => {
      const updated: CreationArtifact = { ...current, prompt, revisionId: "prv_focus_dirty_save_2", revisionChecksum: "d".repeat(64), revision: 2, settings: { ...(state?.settings ?? current.settings), seed: 7303 }, latestOutput: undefined };
      const receipt = { artifactId: updated.id, previousRevisionId: current.revisionId, previousRevisionChecksum: current.revisionChecksum, nextRevisionId: updated.revisionId, nextRevisionChecksum: updated.revisionChecksum, expectedRestoreEpoch: 2, expectedRestoreKey: `${updated.id}:${updated.revisionId}:${updated.revisionChecksum}:2` };
      view?.rerender(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={imageTools} repairSequenceApiClient={repairApi} creationArtifactRestoreEpoch={2} creationArtifactSaveTransition={receipt} onRepairSequenceSnapshotChange={(snapshot) => { if (snapshot) snapshots.push({ status: snapshot.status, sourceOutputVersionId: snapshot.sourceOutputVersionId, sourceAssetId: snapshot.sourceAssetId, sourceChecksum: snapshot.sourceChecksum }); }} activeCreationArtifact={updated} prompt={prompt} setPrompt={vi.fn()} onCreationArtifactSave={save} primaryGenerateRef={primaryGenerateRef} onJobCreated={onJobCreated} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
      return updated;
    });
    view = render(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={imageTools} repairSequenceApiClient={repairApi} creationArtifactRestoreEpoch={1} onRepairSequenceSnapshotChange={(snapshot) => { if (snapshot) snapshots.push({ status: snapshot.status, sourceOutputVersionId: snapshot.sourceOutputVersionId, sourceAssetId: snapshot.sourceAssetId, sourceChecksum: snapshot.sourceChecksum }); }} activeCreationArtifact={initialArtifact} prompt="dirty Focus draft" setPrompt={vi.fn()} onCreationArtifactSave={save} primaryGenerateRef={primaryGenerateRef} onJobCreated={onJobCreated} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    await user.click(screen.getByRole("tab", { name: "設定" }));
    const seed = screen.getByRole("spinbutton", { name: "Seed" });
    await user.clear(seed);
    await user.type(seed, "7303");
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(createGeneration.mock.calls[0]?.[0]).toMatchObject({ imageSemantics: { inpaint: { assetId: "ast_focus_crop_saved_error", maskAssetId: "ast_focus_crop_mask_saved_error" } } });
    await waitFor(() => expect(snapshots.some((snapshot) => snapshot.status === "focus_generation")).toBe(true));
    expect(snapshots.at(-1)).toMatchObject({ sourceOutputVersionId: sourceOutput.outputVersionId, sourceAssetId: sourceOutput.assetId, sourceChecksum: sourceOutput.checksum });
    expect(cancelGeneration).not.toHaveBeenCalled();
  }, 15000);

  it("does not queue a dirty Generate when the returned revision has no owner receipt", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const imageTools = createFakeImageToolsApiClient();
    const sourceJob = { id: sourceOutput.runId, status: "succeeded" as const, progress: 100, prompt: "source output", profile: "Image generation", createdAt: "2026-10-15T00:00:00Z", outputVersionId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, output: { assetRoute: `/api/v1/assets/${sourceOutput.assetId}/content`, width: 0, height: 0, label: "Source output" } } as Job;
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    imageClient.getGeneration = vi.fn(async () => sourceJob);
    vi.spyOn(imageTools, "inspect").mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, checksum: sourceOutput.checksum, parentAvailable: false, metadata: { width: sourceOutput.width, height: sourceOutput.height } });
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    let view: ReturnType<typeof render> | undefined;
    const initialArtifact = savedFocusArtifact("pdr_focus_missing_receipt", "missing receipt Focus draft");
    const save = vi.fn(async (current: CreationArtifact, prompt: string, state?: { settings?: Record<string, unknown> }) => {
      const updated: CreationArtifact = { ...current, prompt, revisionId: "prv_focus_missing_receipt_2", revisionChecksum: "e".repeat(64), revision: 2, settings: { ...(state?.settings ?? current.settings), seed: 7304 }, latestOutput: undefined };
      view?.rerender(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={imageTools} repairSequenceApiClient={{ continueSequence: vi.fn(), getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() }} creationArtifactRestoreEpoch={2} activeCreationArtifact={updated} prompt={prompt} setPrompt={vi.fn()} onCreationArtifactSave={save} primaryGenerateRef={primaryGenerateRef} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
      return updated;
    });
    view = render(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={imageTools} repairSequenceApiClient={{ continueSequence: vi.fn(), getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() }} creationArtifactRestoreEpoch={1} activeCreationArtifact={initialArtifact} prompt="missing receipt Focus draft" setPrompt={vi.fn()} onCreationArtifactSave={save} primaryGenerateRef={primaryGenerateRef} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    await user.click(screen.getByRole("tab", { name: "設定" }));
    const seed = screen.getByRole("spinbutton", { name: "Seed" });
    await user.clear(seed);
    await user.type(seed, "7304");
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(screen.getByText("The saved Project revision has no matching owner restore receipt; Generate was not queued.")).toBeInTheDocument(), { timeout: 6000 });
    expect(createGeneration).not.toHaveBeenCalled();
  });

  it("releases a pending Generate when the saved revision never rehydrates its input assets", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const inputAsset: LibraryAsset = { assetId: "ast_owner_timeout_input", label: "Timeout input", mediaType: "picture", mimeType: "image/png", state: "ready", checksum: "c".repeat(64), contentUrl: "/api/v1/assets/ast_owner_timeout_input/content", width: 1024, height: 1024 };
    const initialArtifact: CreationArtifact = {
      ...artifact,
      id: "pdr_focus_owner_timeout",
      revisionId: "prv_focus_owner_timeout_1",
      revisionChecksum: "e".repeat(64),
      latestOutput: undefined,
      settings: {
        image_model_selection_id: "ims_fake_novelai_v45_full",
        image_semantics: { characters: [], imageToImage: { assetId: inputAsset.assetId, strength: 0.7, noise: 0 }, vibes: [] },
      },
    };
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    let view: ReturnType<typeof render> | undefined;
    const save = vi.fn(async (current: CreationArtifact, prompt: string, state?: { settings?: Record<string, unknown> }) => {
      const updated: CreationArtifact = { ...current, prompt, revisionId: "prv_focus_owner_timeout_2", revisionChecksum: "f".repeat(64), revision: 2, settings: state?.settings ?? current.settings, latestOutput: undefined };
      const receipt = { artifactId: updated.id, previousRevisionId: current.revisionId, previousRevisionChecksum: current.revisionChecksum, nextRevisionId: updated.revisionId, nextRevisionChecksum: updated.revisionChecksum, expectedRestoreEpoch: 2, expectedRestoreKey: `${updated.id}:${updated.revisionId}:${updated.revisionChecksum}:2` };
      window.setTimeout(() => view?.rerender(<ImageGenerationComposer apiClient={imageClient} creationArtifactRestoreEpoch={2} creationArtifactSaveTransition={receipt} activeCreationArtifact={updated} prompt={prompt} setPrompt={vi.fn()} onCreationArtifactSave={save} primaryGenerateRef={primaryGenerateRef} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />), 0);
      return updated;
    });
    view = render(<ImageGenerationComposer apiClient={imageClient} creationArtifactRestoreEpoch={1} activeCreationArtifact={initialArtifact} prompt="owner timeout draft" setPrompt={vi.fn()} onCreationArtifactSave={save} primaryGenerateRef={primaryGenerateRef} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[inputAsset]} mediaFirst />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    await user.click(screen.getByRole("tab", { name: "設定" }));
    const seed = screen.getByRole("spinbutton", { name: "Seed" });
    await user.clear(seed);
    await user.type(seed, "7306");
    void primaryGenerateRef.current?.();
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(screen.getByText("The saved Project revision was not selected by the owner; Generate was not queued.")).toBeInTheDocument(), { timeout: 7000 });
    expect(createGeneration).not.toHaveBeenCalled();
  }, 10000);

  it("cancels while the owner boundary is still loading when the draft changes, then allows a new Generate", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const imageTools = createFakeImageToolsApiClient();
    const sourceJob = { id: sourceOutput.runId, status: "succeeded" as const, progress: 100, prompt: "source output", profile: "Image generation", createdAt: "2026-10-15T00:00:00Z", outputVersionId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, output: { assetRoute: `/api/v1/assets/${sourceOutput.assetId}/content`, width: 0, height: 0, label: "Source output" } } as Job;
    imageClient.getGeneration = vi.fn(async () => sourceJob);
    vi.spyOn(imageTools, "inspect").mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, checksum: sourceOutput.checksum, parentAvailable: false, metadata: { width: sourceOutput.width, height: sourceOutput.height } });
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const initialArtifact = savedFocusArtifact("pdr_focus_owner_wait", "owner wait draft");
    const updatedArtifact: CreationArtifact = { ...initialArtifact, revisionId: "prv_focus_owner_wait_2", revisionChecksum: "f".repeat(64), revision: 2, latestOutput: undefined };
    let saveCount = 0;
    const save = vi.fn(async (current: CreationArtifact, prompt: string, state?: { settings?: Record<string, unknown> }) => {
      saveCount += 1;
      if (saveCount === 1) return { ...updatedArtifact, prompt, settings: state?.settings ?? current.settings };
      return { ...current, prompt, settings: state?.settings ?? current.settings };
    });
    render(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={imageTools} repairSequenceApiClient={{ continueSequence: vi.fn(), getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() }} activeCreationArtifact={initialArtifact} prompt="owner wait draft" setPrompt={vi.fn()} onCreationArtifactSave={save} primaryGenerateRef={primaryGenerateRef} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
    await chooseModel(user, "NovelAI V4.5 Full");
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    await user.click(screen.getByRole("tab", { name: "設定" }));
    const seed = screen.getByRole("spinbutton", { name: "Seed" });
    await user.clear(seed);
    await user.type(seed, "7305");
    void primaryGenerateRef.current?.();
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(screen.getByText("Waiting for the saved Project revision before Generate…")).toBeInTheDocument());
    await user.click(screen.getByRole("tab", { name: "プロンプト" }));
    const positive = screen.getByRole("textbox", { name: "Positive Prompt" });
    await user.clear(positive);
    await user.type(positive, "edited while owner restore is pending");
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(save).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
  });

  it("ignores a late saved Focus source response after switching Creation documents", async () => {
    let resolveGeneration: ((job: Job) => void) | undefined;
    const imageClient = createFakeImageGenerationApiClient();
    imageClient.getGeneration = vi.fn(() => new Promise<Job>((resolve) => { resolveGeneration = resolve; }));
    const imageTools = createFakeImageToolsApiClient();
    const inspect = vi.spyOn(imageTools, "inspect");
    const oldArtifact = savedFocusArtifact("pdr_focus_restore_stale", "old restore");
    const nextArtifact = { ...artifact, id: "pdr_focus_restore_next", prompt: "next document", latestOutput: undefined };
    const view = render(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={imageTools} repairSequenceApiClient={{ continueSequence: vi.fn(), getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() }} activeCreationArtifact={oldArtifact} prompt="old restore" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
    await screen.findByRole("checkbox", { name: "部分修正後にBody Repairを続行" });
    view.rerender(<ImageGenerationComposer apiClient={imageClient} imageToolsApiClient={imageTools} repairSequenceApiClient={{ continueSequence: vi.fn(), getBodyRepairPlan: vi.fn(), autoSelectTarget: vi.fn() }} activeCreationArtifact={nextArtifact} prompt="next document" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("next document"));
    resolveGeneration?.({ id: sourceOutput.runId, status: "succeeded", progress: 100, prompt: "old source", profile: "Image generation", createdAt: "2026-10-15T00:00:00Z", outputVersionId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, output: { assetRoute: `/api/v1/assets/${sourceOutput.assetId}/content`, width: 0, height: 0, label: "Old source" } } as Job);
    await Promise.resolve();
    expect(inspect).not.toHaveBeenCalled();
    expect(screen.queryByText("The saved Focus source could not be verified after reload. Select the original image again before generating.")).not.toBeInTheDocument();
  });

  it("continues a successful Focus composite into the existing Body Repair API", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const tools = createFakeImageToolsApiClient();
    const prepare = vi.spyOn(tools, "prepareFocusInpaint" as never) as unknown as ReturnType<typeof vi.fn>;
    const createGeneration = vi.spyOn(imageClient, "createGeneration");
    const cancelGeneration = vi.fn(async (runId: string) => ({ id: runId, status: "cancelled", progress: 0, outputKind: "image" } as unknown as Job));
    imageClient.cancelGeneration = cancelGeneration;
    imageClient.getGeneration = async (runId: string) => {
      if (runId === sourceOutput.runId) return { id: runId, status: "succeeded", progress: 100, prompt: "source output", profile: "Image generation", createdAt: sourceOutput.createdAt, outputVersionId: sourceOutput.outputVersionId, assetId: sourceOutput.assetId, output: { assetRoute: sourceOutput.assetRoute, width: sourceOutput.width, height: sourceOutput.height, label: "Source output" } } as Job;
      const created = await (createGeneration.mock.results[0]?.value as Promise<Job>);
      if (runId !== created.id) return { ...created, id: runId, status: "succeeded", progress: 100 } as Job;
      return { ...created, id: runId, status: "succeeded", progress: 100, outputVersionId: "outv_focus_auto_owned", assetId: "ast_focus_auto_owned", output: { assetRoute: "/api/v1/assets/ast_focus_auto_owned/content", width: 1024, height: 1024, label: "Focus output" } } as Job;
    };
    const compositeOutput = { ...sourceOutput, runId: "run_sim_image_tool_focus_composite", outputVersionId: "outv_composite_auto_owned", assetId: "ast_composite_auto_owned", checksum: "f".repeat(64), assetRoute: "/api/v1/assets/ast_composite_auto_owned/content" };
    const getCompositeRun = vi.spyOn(tools, "getRun" as never) as unknown as ReturnType<typeof vi.fn>;
    getCompositeRun.mockResolvedValue({ runId: compositeOutput.runId, status: "succeeded", outputAssetIds: [compositeOutput.assetId], outputAssetUrls: [compositeOutput.assetRoute], outputVersionIds: [compositeOutput.outputVersionId] });
    prepare.mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, sourceAssetId: sourceOutput.assetId, sourceChecksum: sourceOutput.checksum, maskAssetId: "ast_focus_mask_auto", box: { x: 100, y: 120, width: 256, height: 256 }, targetWidth: 1024, targetHeight: 1024, cropAsset: { assetId: "ast_focus_crop_auto", checksum: "c".repeat(64), width: 1024, height: 1024 }, cropMaskAsset: { assetId: "ast_focus_crop_mask_auto", checksum: "d".repeat(64), width: 1024, height: 1024 } });
    const planBase = { planId: "brp_focus_auto", status: "awaiting_target", revision: 1, sourceOutputVersionId: compositeOutput.outputVersionId, sourceOutputId: "out_composite_auto", sourceAssetId: compositeOutput.assetId, sourceChecksum: compositeOutput.checksum, sourceContentUrl: compositeOutput.assetRoute, sourceWidth: 1024, sourceHeight: 1024, persons: [], warnings: [] };
    const readyPlan = { ...planBase, status: "ready", revision: 2, finalMaskAssetId: "ast_final_mask_auto" } as never;
    const completedPlan = { ...planBase, status: "completed", revision: 3, resultOutputVersionId: "outv_repair_result", repairRunId: "run_body_repair_auto" } as never;
    const persistedSnapshots: RepairSequenceSnapshot[] = [];
    const repairApi: RepairSequenceApiClient = {
      continueSequence: vi.fn(async (input) => ({ sequence: { schemaVersion: "1.0", status: "body_repair", sourceOutputVersionId: input.sourceOutputVersionId, sourceOutputId: "out_sourcelegacy", sourceAssetId: sourceOutput.assetId, sourceChecksum: sourceOutput.checksum, maskAssetId: input.maskAssetId, maskChecksum: input.maskChecksum ?? "a".repeat(64), focusRunId: input.focusRunId, focusCompositeRunId: input.focusCompositeRunId, focusOutputVersionId: input.focusOutputVersionId }, plan: planBase as never } as never)),
      getBodyRepairPlan: vi.fn(async () => readyPlan),
      autoSelectTarget: vi.fn(async () => readyPlan),
    };
    const generateBodyRepair = vi.fn(async () => ({ plan: completedPlan, job: { id: "run_body_repair_auto", status: "queued", progress: 0, prompt: "repair", profile: "Body Repair", createdAt: "2026-01-01T00:00:00Z" } as Job }));
    imageClient.generateBodyRepair = generateBodyRepair;
    let bridge: MediaFirstInpaintBridge | undefined;
    let assets: LibraryAsset[] = [];
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const props = { apiClient: imageClient, imageToolsApiClient: tools, repairSequenceApiClient: repairApi, prompt: "fix the hand", setPrompt: vi.fn(), activeCreationArtifact: artifact, onCreationArtifactSave: vi.fn(async (value: CreationArtifact) => value), onRepairSequenceSnapshotChange: (snapshot: RepairSequenceSnapshot | undefined) => { if (snapshot) persistedSnapshots.push(snapshot); }, onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), onAssetChange: (asset: LibraryAsset) => { assets = [...assets.filter((item) => item.assetId !== asset.assetId), asset]; }, onInpaintBridgeChange: (value: MediaFirstInpaintBridge | undefined) => { bridge = value; }, primaryGenerateRef, mediaFirst: true };
    const view = render(<ImageGenerationComposer {...props} assets={assets} />);
    await chooseModel(user, "NovelAI V4.5 Full");
    await waitFor(() => expect(bridge?.applyFocusMask).toBeTypeOf("function"));
    await bridge!.applyFocusMask!(new File(["mask"], "mask.png", { type: "image/png" }), sourceOutput.assetId, { contextMargin: 0.25, targetMegapixels: 1, maskExpand: 8, feather: 12 });
    view.rerender(<ImageGenerationComposer {...props} assets={assets} />);
    await user.click(screen.getByRole("checkbox", { name: "部分修正後にBody Repairを続行" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).not.toBeDisabled());
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
    expect(persistedSnapshots.at(-1)).toEqual(expect.objectContaining({ sourceRunId: sourceOutput.runId }));
    expect(persistedSnapshots.at(-1)?.sourceOutputId).toBeUndefined();
    const focusJob = await (createGeneration.mock.results[0]?.value as Promise<Job>);
    view.rerender(<ImageGenerationComposer {...props} assets={assets} activeCreationArtifact={{ ...artifact, latestOutput: { ...sourceOutput, runId: focusJob.id, outputVersionId: "outv_focus_auto_owned", assetId: "ast_focus_auto_owned", checksum: "e".repeat(64), label: "Focus output" } }} />);
    await waitFor(() => expect(repairApi.continueSequence).toHaveBeenCalledTimes(1), { timeout: 5000 });
    await waitFor(() => expect(generateBodyRepair).toHaveBeenCalledTimes(1), { timeout: 5000 });
    expect(repairApi.autoSelectTarget).toHaveBeenCalledWith(expect.objectContaining({ planId: "brp_focus_auto", maskAssetId: "ast_focus_mask_auto" }));
    expect(generateBodyRepair).toHaveBeenCalledWith("brp_focus_auto", 2, expect.objectContaining({ prompt: "portrait" }));
    expect(persistedSnapshots.at(-1)).toEqual(expect.objectContaining({ sourceOutputId: "out_sourcelegacy", sourceRunId: sourceOutput.runId }));
    expect(cancelGeneration).not.toHaveBeenCalled();
  }, 15000);

  it("loads server mask phrase presets and pastes the selected phrase into the existing instruction", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const tools = createFakeImageToolsApiClient();
    const prepare = vi.spyOn(tools, "prepareFocusInpaint" as never) as unknown as ReturnType<typeof vi.fn>;
    prepare.mockResolvedValue({ sourceType: "output_version", sourceId: sourceOutput.outputVersionId, sourceAssetId: sourceOutput.assetId, sourceChecksum: sourceOutput.checksum, maskAssetId: "ast_focus_mask_phrase", box: { x: 100, y: 120, width: 256, height: 256 }, targetWidth: 1024, targetHeight: 1024, cropAsset: { assetId: "ast_focus_crop_phrase", checksum: "c".repeat(64), width: 1024, height: 1024 }, cropMaskAsset: { assetId: "ast_focus_crop_mask_phrase", checksum: "d".repeat(64), width: 1024, height: 1024 } });
    const repairApi: RepairSequenceApiClient = {
      continueSequence: vi.fn(),
      getBodyRepairPlan: vi.fn(),
      autoSelectTarget: vi.fn(),
      listMaskPresets: vi.fn(async () => ({
        schema: "repair-mask-presets/v1" as const,
        available: true,
        reason: "ok" as const,
        presets: [{ id: "neutral-area", label: "Neutral area", phrase: "a neutral repair area" }],
      })),
    };
    let bridge: MediaFirstInpaintBridge | undefined;
    const view = render(<ImageGenerationComposer
      apiClient={imageClient}
      imageToolsApiClient={tools}
      repairSequenceApiClient={repairApi}
      prompt="keep the free instruction"
      setPrompt={vi.fn()}
      previewOutput={sourceOutput}
      activeCreationArtifact={artifact}
      onCreationArtifactSave={vi.fn(async (value: CreationArtifact) => value)}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      assets={[]}
      onInpaintBridgeChange={(value) => { bridge = value; }}
    />);
    await waitFor(() => expect(bridge?.applyFocusMask).toBeTypeOf("function"));
    await bridge!.applyFocusMask!(new File(["mask"], "mask.png", { type: "image/png" }), sourceOutput.assetId, { contextMargin: 0.25, targetMegapixels: 1, maskExpand: 8, feather: 12 });
    view.rerender(<ImageGenerationComposer
      apiClient={imageClient}
      imageToolsApiClient={tools}
      repairSequenceApiClient={repairApi}
      prompt="keep the free instruction"
      setPrompt={vi.fn()}
      previewOutput={sourceOutput}
      activeCreationArtifact={artifact}
      onCreationArtifactSave={vi.fn(async (value: CreationArtifact) => value)}
      onJobCreated={vi.fn()}
      onOpenLibrary={vi.fn()}
      assets={[]}
      onInpaintBridgeChange={(value) => { bridge = value; }}
    />);
    await waitFor(() => expect(repairApi.listMaskPresets).toHaveBeenCalledTimes(1));
    await user.click(screen.getByRole("checkbox", { name: "部分修正後にBody Repairを続行" }));
    await user.selectOptions(await screen.findByRole("combobox", { name: "Mask phrase preset" }), "neutral-area");
    expect(screen.getByRole("textbox", { name: "Prompt" })).toHaveValue("a neutral repair area");
    expect(screen.getByText(/Mask phrase pasted into Prompt \/ Instruction/)).toBeInTheDocument();
  });

  it("resumes a failed persisted Body Repair plan without recreating Focus or the sequence", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const continueSequence = vi.fn();
    const getBodyRepairPlan = vi.fn(async () => readyPlan);
    const generateBodyRepair = vi.fn(async () => ({
      plan: completedPlan,
      job: { id: "run_body_repair_resume", status: "queued", progress: 0, prompt: "repair", profile: "Body Repair", createdAt: "2026-01-01T00:00:00Z" } as Job,
    }));
    imageClient.generateBodyRepair = generateBodyRepair;
    const focusPlan = {
      sourceType: "output_version" as const,
      sourceId: sourceOutput.outputVersionId,
      sourceAssetId: sourceOutput.assetId,
      sourceChecksum: sourceOutput.checksum,
      maskAssetId: "ast_focus_mask_resume",
      box: { x: 100, y: 120, width: 256, height: 256 },
      targetWidth: 1024,
      targetHeight: 1024,
      cropAsset: { assetId: "ast_focus_crop_resume", checksum: "c".repeat(64), width: 1024, height: 1024 },
      cropMaskAsset: { assetId: "ast_focus_crop_mask_resume", checksum: "d".repeat(64), width: 1024, height: 1024 },
      feather: 12,
      maskExpand: 8,
      maskChecksum: "e".repeat(64),
    };
    const snapshot = {
      schemaVersion: "1.0" as const,
      status: "failed" as const,
      sourceOutputVersionId: sourceOutput.outputVersionId,
      sourceOutputId: sourceOutput.runId,
      sourceAssetId: sourceOutput.assetId,
      sourceChecksum: sourceOutput.checksum,
      maskAssetId: focusPlan.maskAssetId,
      maskChecksum: focusPlan.maskChecksum,
      focusCompositeRunId: "run_focus_composite_resume",
      focusOutputVersionId: "outv_focus_resume",
      bodyRepairPlanId: "brp_focus_resume",
      bodyRepairStatus: "awaiting_target",
      errorCode: "resume_failed",
      errorMessage: "Repair sequence request failed (422)",
    };
    const planBase = {
      planId: "brp_focus_resume",
      sourceOutputVersionId: "outv_focus_resume",
      sourceOutputId: "out_focus_resume",
      sourceAssetId: "ast_focus_resume",
      sourceChecksum: "f".repeat(64),
      sourceContentUrl: "/api/v1/assets/ast_focus_resume/content",
      sourceWidth: 1024,
      sourceHeight: 1024,
      persons: [],
      warnings: [],
    };
    const readyPlan = { ...planBase, status: "ready", revision: 2, finalMaskAssetId: "ast_final_mask_resume" } as never;
    const completedPlan = { ...planBase, status: "completed", revision: 3, resultOutputVersionId: "outv_body_repair_resume", repairRunId: "run_body_repair_resume" } as never;
    const repairApi: RepairSequenceApiClient = {
      continueSequence,
      getBodyRepairPlan,
      autoSelectTarget: vi.fn(),
    };
    const restoredArtifact = { ...artifact, settings: { repair_sequence: { enabled: true, idempotencyKey: "repair-sequence-resume", focusPlan, snapshot } } };
    render(<ImageGenerationComposer apiClient={imageClient} repairSequenceApiClient={repairApi} previewOutput={sourceOutput} activeCreationArtifact={restoredArtifact} prompt="portrait" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
    const resumeButton = await screen.findByRole("button", { name: "修正を再開" });
    await waitFor(() => expect(resumeButton).toBeEnabled());
    await user.click(resumeButton);
    await waitFor(() => expect(getBodyRepairPlan).toHaveBeenCalledWith("brp_focus_resume"));
    await waitFor(() => expect(generateBodyRepair).toHaveBeenCalledWith("brp_focus_resume", 2, expect.objectContaining({ prompt: "portrait" })));
    expect(continueSequence).not.toHaveBeenCalled();
    expect(repairApi.autoSelectTarget).not.toHaveBeenCalled();
  });

  it("does not publish or generate from a late resume plan after source cancellation", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const continueSequence = vi.fn();
    let resolvePlan: ((plan: BodyRepairPlan) => void) | undefined;
    const getBodyRepairPlan = vi.fn<() => Promise<BodyRepairPlan>>(() => new Promise((resolve) => { resolvePlan = resolve; }));
    const generateBodyRepair = vi.fn();
    imageClient.generateBodyRepair = generateBodyRepair as never;
    const focusPlan = {
      sourceType: "output_version" as const,
      sourceId: sourceOutput.outputVersionId,
      sourceAssetId: sourceOutput.assetId,
      sourceChecksum: sourceOutput.checksum,
      maskAssetId: "ast_focus_mask_resume_race",
      box: { x: 100, y: 120, width: 256, height: 256 },
      targetWidth: 1024,
      targetHeight: 1024,
      cropAsset: { assetId: "ast_focus_crop_resume_race", checksum: "c".repeat(64), width: 1024, height: 1024 },
      cropMaskAsset: { assetId: "ast_focus_crop_mask_resume_race", checksum: "d".repeat(64), width: 1024, height: 1024 },
      feather: 12,
      maskExpand: 8,
      maskChecksum: "e".repeat(64),
    };
    const snapshot = {
      schemaVersion: "1.0" as const,
      status: "failed" as const,
      sourceOutputVersionId: sourceOutput.outputVersionId,
      sourceOutputId: sourceOutput.runId,
      sourceAssetId: sourceOutput.assetId,
      sourceChecksum: sourceOutput.checksum,
      maskAssetId: focusPlan.maskAssetId,
      maskChecksum: focusPlan.maskChecksum,
      focusCompositeRunId: "run_focus_composite_resume_race",
      focusOutputVersionId: "outv_focus_resume_race",
      bodyRepairPlanId: "brp_focus_resume_race",
      errorMessage: "Repair sequence request failed (422)",
    };
    const repairApi: RepairSequenceApiClient = {
      continueSequence,
      getBodyRepairPlan,
      autoSelectTarget: vi.fn(),
      cancelSequence: vi.fn(async () => ({ planId: "brp_focus_resume_race", status: "failed" } as never)),
    };
    const restoredArtifact = { ...artifact, settings: { repair_sequence: { enabled: true, idempotencyKey: "repair-sequence-resume-race", focusPlan, snapshot } } };
    render(<ImageGenerationComposer apiClient={imageClient} repairSequenceApiClient={repairApi} previewOutput={sourceOutput} activeCreationArtifact={restoredArtifact} prompt="portrait" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
    const resumeButton = await screen.findByRole("button", { name: "修正を再開" });
    await waitFor(() => expect(resumeButton).toBeEnabled());
    await user.click(resumeButton);
    await waitFor(() => expect(getBodyRepairPlan).toHaveBeenCalledWith("brp_focus_resume_race"));
    await user.click(screen.getByRole("checkbox", { name: "部分修正後にBody Repairを続行" }));
    await waitFor(() => expect(repairApi.cancelSequence).toHaveBeenCalledWith({ idempotencyKey: "repair-sequence-resume-race" }));
    resolvePlan?.({ planId: "brp_focus_resume_race", sourceOutputVersionId: "outv_focus_resume_race", status: "ready", revision: 2 } as BodyRepairPlan);
    await Promise.resolve();
    expect(generateBodyRepair).not.toHaveBeenCalled();
    expect(continueSequence).not.toHaveBeenCalled();
  });

  it("durably cancels Focus, composite, and Body Repair ids from a restored sequence snapshot", async () => {
    const user = userEvent.setup();
    const imageClient = createFakeImageGenerationApiClient();
    const cancelGeneration = vi.fn(async (runId: string) => ({ id: runId, status: "cancelled", progress: 0, outputKind: "image" } as unknown as Job));
    imageClient.cancelGeneration = cancelGeneration;
    const cancelSequence = vi.fn(async () => ({ planId: "brp_cancel", status: "failed", revision: 4, sourceOutputVersionId: sourceOutput.outputVersionId, sourceOutputId: "out_focus_cancel", sourceAssetId: sourceOutput.assetId, sourceChecksum: sourceOutput.checksum, sourceContentUrl: sourceOutput.assetRoute, sourceWidth: sourceOutput.width, sourceHeight: sourceOutput.height, persons: [], warnings: [], errorCode: "cancelled", errorMessage: "Body Repair cancelled by user" } as never));
    const focusPlan = {
      sourceType: "output_version" as const,
      sourceId: sourceOutput.outputVersionId,
      sourceAssetId: sourceOutput.assetId,
      sourceChecksum: sourceOutput.checksum,
      maskAssetId: "ast_focus_mask_cancel",
      box: { x: 100, y: 120, width: 256, height: 256 },
      targetWidth: 1024,
      targetHeight: 1024,
      cropAsset: { assetId: "ast_focus_crop_cancel", checksum: "c".repeat(64), width: 1024, height: 1024 },
      cropMaskAsset: { assetId: "ast_focus_crop_mask_cancel", checksum: "d".repeat(64), width: 1024, height: 1024 },
      feather: 12,
      maskExpand: 8,
      maskChecksum: "e".repeat(64),
    };
    const snapshot = {
      schemaVersion: "1.0" as const,
      status: "focus_generation" as const,
      sourceOutputVersionId: sourceOutput.outputVersionId,
      sourceOutputId: "out_focus_cancel",
      sourceAssetId: sourceOutput.assetId,
      sourceChecksum: sourceOutput.checksum,
      maskAssetId: focusPlan.maskAssetId,
      maskChecksum: focusPlan.maskChecksum,
      focusRunId: "run_focus_cancel",
      focusCompositeRunId: "run_composite_cancel",
      bodyRepairPlanId: "brp_cancel",
      bodyRepairRunId: "run_body_cancel",
    };
    const repairApi: RepairSequenceApiClient = {
      continueSequence: vi.fn(),
      cancelSequence,
      getBodyRepairPlan: vi.fn(),
      autoSelectTarget: vi.fn(),
    };
    const restoredArtifact = { ...artifact, settings: { repair_sequence: { enabled: true, idempotencyKey: "repair-sequence-cancel", focusPlan, snapshot } } };
    render(<ImageGenerationComposer apiClient={imageClient} repairSequenceApiClient={repairApi} activeCreationArtifact={restoredArtifact} prompt="portrait" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} assets={[]} mediaFirst />);
    await user.click(await screen.findByRole("button", { name: "Cancel sequence" }));
    await waitFor(() => expect(cancelSequence).toHaveBeenCalledWith({ idempotencyKey: "repair-sequence-cancel" }));
    // Restored snapshot IDs are display/recovery metadata until the server
    // re-attests them; they must never be blindly sent to the shared cancel route.
    expect(cancelGeneration).not.toHaveBeenCalled();
    expect(await screen.findByText("Repair sequence cancelled")).toBeInTheDocument();
  });
});
