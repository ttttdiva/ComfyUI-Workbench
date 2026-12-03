import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { useCallback, useState } from "react";
import { StoryboardWorkspace } from "./StoryboardWorkspace";
import type { ImageGenerationCatalog } from "./api/imageGenerationTypes";
import type { SequenceApiClient, SequenceItem, SequenceSnapshot, SequenceTemplate } from "./api/sequenceTypes";
import { SequenceApiError, type SequenceStoryboardApiClient, type SequenceStoryboardApplyInput, type SequenceStoryboardProposal } from "./api/sequenceClient";
import type { PromptComponent } from "./api/variationProgramTypes";
import { STORYBOARD_PLANNER_CONTRACT_VERSION, type StoryboardPlannerClient, type StoryboardPlannerProposal } from "./storyboardPlannerTypes";

const scene = (ordinal: number, patch: Partial<SequenceItem> = {}): SequenceItem => ({
  itemId: `sqi_scene_${ordinal}aaaaaaaa`,
  ordinal,
  title: `Scene ${ordinal}`,
  description: `Description ${ordinal}`,
  visualPrompt: `Prompt ${ordinal}`,
  negativePrompt: "",
  speaker: "",
  dialogue: "",
  placement: "bottom",
  presets: {},
  overrides: {},
  durationSeconds: ordinal * 3,
  referenceBindings: [],
  runs: [],
  ...patch,
});

const storyboard = (id = "seq_storyboard_aaaaaaaa", patch: Partial<SequenceSnapshot> = {}): SequenceSnapshot => ({
  id,
  title: id.includes("other") ? "Other Storyboard" : "Opening Storyboard",
  summary: "Three-scene visual story",
  character: {},
  status: "draft",
  imageModelSelectionId: "imgsel_storyboard_aaaaaaaa",
  commonPresets: {},
  commonOverrides: {},
  variables: {},
  revision: 1,
  items: [scene(1), scene(2), scene(3)],
  ...patch,
});

function client(rows = [storyboard(), storyboard("seq_other_aaaaaaaa")]) {
  let current = rows[0];
  const replace = (next: SequenceSnapshot) => { current = next; return Promise.resolve(next); };
  const api: SequenceApiClient = {
    listSequences: vi.fn(async () => rows),
    getSequence: vi.fn(async (id) => {
      const found = rows.find((row) => row.id === id);
      if (!found) throw new Error("Storyboard not found");
      current = found;
      return found;
    }),
    createSequence: vi.fn(async (input) => replace(storyboard("seq_created_aaaaaaaa", { title: input.title, items: [scene(1)] }))),
    updateSequence: vi.fn(async (_id, input) => replace({ ...current, ...input, items: (input.items as SequenceItem[] | undefined) ?? current.items, revision: (current.revision ?? 1) + 1 })),
    addItem: vi.fn(async () => replace({ ...current, items: [...current.items, scene(current.items.length + 1)] })),
    deleteItem: vi.fn(async (_id, itemId) => replace({ ...current, items: current.items.filter((item) => item.itemId !== itemId).map((item, index) => ({ ...item, ordinal: index + 1 })) })),
    duplicateItem: vi.fn(async (_id, itemId, index) => {
      const source = current.items.find((item) => item.itemId === itemId)!;
      const items = [...current.items];
      items.splice(index ?? items.length, 0, { ...source, itemId: "sqi_duplicate_aaaaaaaa" });
      return replace({ ...current, items: items.map((item, itemIndex) => ({ ...item, ordinal: itemIndex + 1 })) });
    }),
    reorderItem: vi.fn(async (_id, itemId, index) => {
      const items = [...current.items];
      const from = items.findIndex((item) => item.itemId === itemId);
      const [moved] = items.splice(from, 1);
      items.splice(index, 0, moved);
      return replace({ ...current, items: items.map((item, itemIndex) => ({ ...item, ordinal: itemIndex + 1 })) });
    }),
    generateItem: vi.fn(async (_id, itemId) => replace({ ...current, items: current.items.map((item) => item.itemId === itemId ? { ...item, runs: [{ runId: "run_selected_aaaaaaaa", itemId, ordinal: item.ordinal, status: "queued", outputs: [] }] } : item) })),
    regenerateItem: vi.fn(async (_id, itemId) => replace({ ...current, items: current.items.map((item) => item.itemId === itemId ? { ...item, runs: [...item.runs, { runId: "run_new_aaaaaaaa", itemId, ordinal: item.ordinal, status: "completed", regenerationOfRunId: item.runs.at(-1)?.runId, outputs: [{ outputVersionId: "out_new_aaaaaaaa", runId: "run_new_aaaaaaaa", assetId: "ast_new_aaaaaaaa" }] }] } : item) })),
    generateAll: vi.fn(async () => replace({ ...current, status: "queued" })),
    saveAsTemplate: vi.fn(async () => ({ id: "sqt_saved_aaaaaaaa", name: current.title, summary: "", character: {}, commonPresets: {}, commonOverrides: {}, variables: {}, items: current.items })),
    listTemplates: vi.fn(async (): Promise<SequenceTemplate[]> => [{ id: "sqt_template_aaaaaaaa", name: "Three beats", summary: "", character: {}, commonPresets: {}, commonOverrides: {}, variables: {}, items: [scene(1)] }]),
    getTemplate: vi.fn(async () => { throw new Error("unused"); }),
    instantiateTemplate: vi.fn(async (_id, input) => replace(storyboard("seq_from_template_aaaaaaaa", { title: input?.title ?? "From template", items: [scene(1)] }))),
    duplicateSequence: vi.fn(async () => replace(storyboard("seq_copy_aaaaaaaa", { title: `${current.title} copy`, items: current.items }))),
    archiveSequence: vi.fn(async () => undefined),
    adoptItemOutput: vi.fn(async (_id, itemId, outputVersionId) => replace({ ...current, items: current.items.map((item) => item.itemId === itemId ? { ...item, adoptedOutputVersionId: outputVersionId } : item) })),
  };
  return api;
}

describe("StoryboardWorkspace", () => {
  it("uses the canonical Sequence planner routes for the real Workspace Apply flow", async () => {
    const user = userEvent.setup();
    const initial = storyboard("seq_canonical_aaaaaaaa");
    const initialRevision = initial.revision ?? 1;
    const api = client([initial]) as SequenceApiClient & SequenceStoryboardApiClient;
    const proposal: SequenceStoryboardProposal = {
      proposalId: "sbp_canonical_aaaaaaaa",
      proposalChecksum: "a".repeat(64),
      contractVersion: STORYBOARD_PLANNER_CONTRACT_VERSION,
      storyboardId: initial.id,
      baseRevision: initialRevision,
      requestedSceneCount: 1,
      direction: "A canonical arrival",
      context: { characterName: "Aoi", identityComponentRefs: [] },
      scenes: [{
        itemId: initial.items[0].itemId,
        ordinal: 1,
        title: "Canonical arrival",
        description: "The reviewed arrival",
        dynamicTags: ["station"],
        poseAction: "walking",
        expression: "calm",
        compositionCamera: "wide",
        environmentBackground: "station",
        clothingReinforcement: [],
        negativeDelta: ["text"],
        constraints: [],
        speaker: "",
        dialogue: "",
        placement: "bottom",
      }],
    };
    const appliedInput: { sequenceId?: string; proposalId?: string; input?: SequenceStoryboardApplyInput } = {};
    api.planStoryboard = vi.fn(async () => proposal);
    api.getStoryboardPlan = vi.fn(async () => proposal);
    api.cancelStoryboardPlan = vi.fn(async (_sequenceId, proposalId) => ({ status: "cancelled", proposalId, storyboardId: initial.id }));
    api.applyStoryboardPlan = vi.fn(async (sequenceId: string, proposalId: string, input: SequenceStoryboardApplyInput = {}) => {
      appliedInput.sequenceId = sequenceId;
      appliedInput.proposalId = proposalId;
      appliedInput.input = input;
      return { proposal, proposalChecksum: proposal.proposalChecksum, sequence: { ...initial, revision: initialRevision + 1 } };
    }) as unknown as SequenceStoryboardApiClient["applyStoryboardPlan"];

    render(<StoryboardWorkspace apiClient={api} initialStoryboard={initial} />);
    await screen.findByRole("heading", { name: "Opening Storyboard" });
    await user.click(screen.getByRole("button", { name: "Plan scenes with Assistant" }));
    await user.type(screen.getByRole("textbox", { name: "Storyboard planning direction" }), "A canonical arrival");
    const plannerCount = screen.getByRole("spinbutton", { name: "Requested scene count" });
    await user.clear(plannerCount);
    await user.type(plannerCount, "1");
    await user.click(screen.getByRole("button", { name: "Plan scenes" }));
    await waitFor(() => expect(api.planStoryboard).toHaveBeenCalledWith(initial.id, expect.objectContaining({ sceneCount: 1 })));
    await screen.findByRole("region", { name: "Storyboard plan review" });
    expect(api.updateSequence).not.toHaveBeenCalled();

    const reviewedTitle = screen.getByRole("textbox", { name: "Plan scene 1 title" });
    await user.clear(reviewedTitle);
    await user.type(reviewedTitle, "Reviewed canonical arrival");

    await user.click(screen.getByRole("button", { name: "Apply reviewed plan" }));
    await waitFor(() => expect(api.applyStoryboardPlan).toHaveBeenCalled());
    expect(api.updateSequence).not.toHaveBeenCalled();
    expect(api.cancelStoryboardPlan).not.toHaveBeenCalled();
    expect(appliedInput).toMatchObject({
      sequenceId: initial.id,
      proposalId: proposal.proposalId,
      input: expect.objectContaining({
        proposalId: proposal.proposalId,
        expectedProposalChecksum: proposal.proposalChecksum,
        baseRevision: proposal.baseRevision,
        revision: proposal.baseRevision,
        operationIdempotencyKey: expect.any(String),
        proposal: expect.objectContaining({
          baseRevision: proposal.baseRevision,
          scenes: [expect.objectContaining({ title: "Reviewed canonical arrival" })],
        }),
      }),
    });
  });

  it("cancels a reviewed canonical proposal through the server cancel route", async () => {
    const user = userEvent.setup();
    const initial = storyboard("seq_cancel_aaaaaaaa");
    const api = client([initial]) as SequenceApiClient & SequenceStoryboardApiClient;
    const proposal: SequenceStoryboardProposal = {
      proposalId: "sbp_cancel_aaaaaaaa",
      proposalChecksum: "b".repeat(64),
      contractVersion: STORYBOARD_PLANNER_CONTRACT_VERSION,
      storyboardId: initial.id,
      baseRevision: initial.revision ?? 1,
      requestedSceneCount: 1,
      direction: "A cancellable plan",
      context: { characterName: "Aoi", identityComponentRefs: [] },
      scenes: [{ itemId: initial.items[0].itemId, ordinal: 1, title: "Cancellable", description: "Review only", dynamicTags: [], poseAction: "", expression: "", compositionCamera: "", environmentBackground: "", clothingReinforcement: [], negativeDelta: [], constraints: [], speaker: "", dialogue: "", placement: "bottom" }],
    };
    api.planStoryboard = vi.fn(async () => proposal);
    api.getStoryboardPlan = vi.fn(async () => proposal);
    api.applyStoryboardPlan = vi.fn(async () => ({ proposal, sequence: initial }));
    api.cancelStoryboardPlan = vi.fn(async () => ({ status: "cancelled", proposalId: proposal.proposalId, storyboardId: initial.id, proposal }));

    render(<StoryboardWorkspace apiClient={api} initialStoryboard={initial} />);
    await screen.findByRole("heading", { name: "Opening Storyboard" });
    await user.click(screen.getByRole("button", { name: "Plan scenes with Assistant" }));
    await user.type(screen.getByRole("textbox", { name: "Storyboard planning direction" }), "A cancellable plan");
    await user.clear(screen.getByRole("spinbutton", { name: "Requested scene count" }));
    await user.type(screen.getByRole("spinbutton", { name: "Requested scene count" }), "1");
    await user.click(screen.getByRole("button", { name: "Plan scenes" }));
    await screen.findByRole("region", { name: "Storyboard plan review" });
    await user.click(screen.getAllByRole("button", { name: "Cancel" })[0]);

    await waitFor(() => expect(api.cancelStoryboardPlan).toHaveBeenCalledWith(initial.id, proposal.proposalId));
    expect(api.updateSequence).not.toHaveBeenCalled();
  });

  it("surfaces stale canonical Apply as actionable re-plan feedback without legacy mutations", async () => {
    const user = userEvent.setup();
    const initial = storyboard("seq_stale_aaaaaaaa");
    const api = client([initial]) as SequenceApiClient & SequenceStoryboardApiClient;
    const proposal: SequenceStoryboardProposal = {
      proposalId: "sbp_stale_aaaaaaaa",
      proposalChecksum: "c".repeat(64),
      contractVersion: STORYBOARD_PLANNER_CONTRACT_VERSION,
      storyboardId: initial.id,
      baseRevision: initial.revision ?? 1,
      requestedSceneCount: 1,
      direction: "A stale plan",
      context: { characterName: "Aoi", identityComponentRefs: [] },
      scenes: [{ itemId: initial.items[0].itemId, ordinal: 1, title: "Stale", description: "Review only", dynamicTags: [], poseAction: "", expression: "", compositionCamera: "", environmentBackground: "", clothingReinforcement: [], negativeDelta: [], constraints: [], speaker: "", dialogue: "", placement: "bottom" }],
    };
    const createScenarioDraft = vi.fn();
    api.planStoryboard = vi.fn(async () => proposal);
    api.getStoryboardPlan = vi.fn(async () => proposal);
    api.cancelStoryboardPlan = vi.fn(async () => ({ status: "cancelled", proposalId: proposal.proposalId, storyboardId: initial.id, proposal }));
    api.applyStoryboardPlan = vi.fn(async () => { throw new SequenceApiError(409, "storyboard_revision_conflict", "sequence changed"); });
    const imageGenerationApiClient = { getImageGenerationCatalog: vi.fn(async () => ({ selections: [], engines: [], families: [], models: [], controls: [], defaults: {}, available: true, issues: [], serverTime: new Date().toISOString() })), createScenarioDraft };

    render(<StoryboardWorkspace apiClient={api} initialStoryboard={initial} imageGenerationApiClient={imageGenerationApiClient} />);
    await screen.findByRole("heading", { name: "Opening Storyboard" });
    await user.click(screen.getByRole("button", { name: "Plan scenes with Assistant" }));
    await user.type(screen.getByRole("textbox", { name: "Storyboard planning direction" }), "A stale plan");
    await user.clear(screen.getByRole("spinbutton", { name: "Requested scene count" }));
    await user.type(screen.getByRole("spinbutton", { name: "Requested scene count" }), "1");
    await user.click(screen.getByRole("button", { name: "Plan scenes" }));
    await screen.findByRole("region", { name: "Storyboard plan review" });
    await user.click(screen.getByRole("button", { name: "Apply reviewed plan" }));

    await waitFor(() => expect(screen.getAllByRole("alert").some((alert) => alert.textContent?.includes("Plan again"))).toBe(true));
    expect(api.updateSequence).not.toHaveBeenCalled();
    expect(createScenarioDraft).not.toHaveBeenCalled();
  });

  it("uses an explicitly injected canonical planner with an old Sequence client", async () => {
    const user = userEvent.setup();
    const initial = storyboard("seq_injected_canonical_aaaaaaaa");
    const api = client([initial]);
    const proposal: SequenceStoryboardProposal = {
      proposalId: "sbp_injected_canonical_aaaaaaaa",
      proposalChecksum: "d".repeat(64),
      contractVersion: STORYBOARD_PLANNER_CONTRACT_VERSION,
      storyboardId: initial.id,
      baseRevision: initial.revision ?? 1,
      requestedSceneCount: 1,
      direction: "Injected canonical plan",
      context: { characterName: "Aoi", identityComponentRefs: [] },
      scenes: [{ itemId: initial.items[0].itemId, ordinal: 1, title: "Injected", description: "Server-owned review", dynamicTags: [], poseAction: "", expression: "", compositionCamera: "", environmentBackground: "", clothingReinforcement: [], negativeDelta: [], constraints: [], speaker: "", dialogue: "", placement: "bottom" }],
    };
    const createScenarioDraft = vi.fn();
    const canonicalPlanner: StoryboardPlannerClient = {
      planScenes: vi.fn(async () => proposal),
      applyPlan: vi.fn(async (input) => ({ proposal: input.proposal, proposalChecksum: input.expectedProposalChecksum, sequence: { ...initial, revision: (initial.revision ?? 1) + 1 } })),
      cancelPlan: vi.fn(async () => ({ status: "cancelled", proposalId: proposal.proposalId, storyboardId: initial.id, proposal })),
    };
    const imageGenerationApiClient = { getImageGenerationCatalog: vi.fn(async () => ({ selections: [], engines: [], families: [], models: [], controls: [], defaults: {}, available: true, issues: [], serverTime: new Date().toISOString() })), createScenarioDraft };

    render(<StoryboardWorkspace apiClient={api} initialStoryboard={initial} storyboardPlannerClient={canonicalPlanner} imageGenerationApiClient={imageGenerationApiClient} />);
    await screen.findByRole("heading", { name: "Opening Storyboard" });
    await user.click(screen.getByRole("button", { name: "Plan scenes with Assistant" }));
    await user.type(screen.getByRole("textbox", { name: "Storyboard planning direction" }), "Injected canonical plan");
    await user.clear(screen.getByRole("spinbutton", { name: "Requested scene count" }));
    await user.type(screen.getByRole("spinbutton", { name: "Requested scene count" }), "1");
    await user.click(screen.getByRole("button", { name: "Plan scenes" }));
    await screen.findByRole("region", { name: "Storyboard plan review" });
    await user.click(screen.getByRole("button", { name: "Apply reviewed plan" }));

    await waitFor(() => expect(canonicalPlanner.applyPlan).toHaveBeenCalledWith(expect.objectContaining({ proposalId: proposal.proposalId, baseRevision: proposal.baseRevision })));
    expect(api.updateSequence).not.toHaveBeenCalled();
    expect(createScenarioDraft).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: "Plan scenes with Assistant" }));
    await user.type(screen.getByRole("textbox", { name: "Storyboard planning direction" }), "Injected canonical plan");
    await user.clear(screen.getByRole("spinbutton", { name: "Requested scene count" }));
    await user.type(screen.getByRole("spinbutton", { name: "Requested scene count" }), "1");
    await user.click(screen.getByRole("button", { name: "Plan scenes" }));
    await screen.findByRole("region", { name: "Storyboard plan review" });
    await user.click(screen.getAllByRole("button", { name: "Cancel" })[0]);
    await waitFor(() => expect(canonicalPlanner.cancelPlan).toHaveBeenCalledWith(initial.id, proposal.proposalId));
    expect(api.updateSequence).not.toHaveBeenCalled();
    expect(createScenarioDraft).not.toHaveBeenCalled();
  });

  it("plans typed whole-Storyboard scenes, reviews them, and applies through Sequence CAS", async () => {
    const user = userEvent.setup();
    const api = client([storyboard("seq_planner_aaaaaaaa")]);
    const plannerProposal: StoryboardPlannerProposal = {
      proposalId: "sbp_workspace_aaaaaaaa",
      contractVersion: STORYBOARD_PLANNER_CONTRACT_VERSION,
      storyboardId: "seq_planner_aaaaaaaa",
      baseRevision: 1,
      requestedSceneCount: 2,
      direction: "Warm progression",
      context: { characterName: "Aoi", identityComponentRefs: [] },
      scenes: [1, 2].map((ordinal) => ({ ordinal, title: `Planned ${ordinal}`, description: `Intent ${ordinal}`, dynamicTags: ["dynamic"], poseAction: "turning", expression: "calm", compositionCamera: "medium shot", environmentBackground: "room", clothingReinforcement: ordinal === 1 ? [{ region: "upper_body", tags: ["linen"] }] : [], negativeDelta: ordinal === 2 ? ["text"] : [] })),
    };
    const planner = { planScenes: vi.fn(async () => plannerProposal) };
    render(<StoryboardWorkspace apiClient={api} initialStoryboard={storyboard("seq_planner_aaaaaaaa")} storyboardPlannerClient={planner} />);
    await screen.findByRole("heading", { name: "Opening Storyboard" });
    await user.click(screen.getByRole("button", { name: "Plan scenes with Assistant" }));
    await user.type(screen.getByRole("textbox", { name: "Storyboard planning direction" }), "Warm progression");
    const count = screen.getByRole("spinbutton", { name: "Requested scene count" });
    await user.clear(count);
    await user.type(count, "2");
    const planButton = screen.getByRole("button", { name: "Plan scenes" });
    expect(planButton).toBeEnabled();
    await user.click(planButton);
    await waitFor(() => expect(planner.planScenes).toHaveBeenCalled());
    await screen.findByRole("region", { name: "Storyboard plan review" });
    expect(api.updateSequence).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: "Apply reviewed plan" }));
    await waitFor(() => expect(api.updateSequence).toHaveBeenCalled());
    const payload = vi.mocked(api.updateSequence).mock.calls.at(-1)?.[1];
    expect(payload?.revision).toBe(1);
    expect((payload?.items?.[0] as SequenceItem).itemId).toBe("sqi_scene_1aaaaaaaa");
    expect((payload?.items?.[0] as SequenceItem).visualPrompt).toContain("turning");
    expect((payload?.items?.[0] as SequenceItem).visualPrompt).not.toContain("identity");
    expect(payload?.provenance).toMatchObject({ storyboard_planner: { proposalId: "sbp_workspace_aaaaaaaa" } });
  });

  it("keeps global Prompt Component bindings structured and scene overrides local", async () => {
    const user = userEvent.setup();
    const api = client([storyboard("seq_binding_aaaaaaaa", { variables: { hero: "normal outfit" } })]);
    const component: PromptComponent = {
      componentId: "cmp_hero_aaaaaaaa",
      componentKind: "selectable",
      roleId: "character",
      namespacePath: "characters/hero",
      status: "active",
      latestRevisionId: "crv_hero_aaaaaaaa",
      latestRevision: {
        componentRevisionId: "crv_hero_aaaaaaaa",
        componentId: "cmp_hero_aaaaaaaa",
        revision: 1,
        label: "Character A",
        templateSource: "Alice",
        positiveSegments: [],
        negativeTemplateSource: "",
        parameters: {},
        exports: {},
        compatibility: { provides: [], requiresAll: [], requiresAny: [], excludes: [] },
        metadata: {},
        baseWeight: 1,
        qualityScore: 1,
        checksum: "a".repeat(64),
        immutable: true,
        createdAt: new Date().toISOString(),
      },
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    };
    render(<StoryboardWorkspace apiClient={api} initialStoryboard={storyboard("seq_binding_aaaaaaaa", { variables: { hero: "normal outfit" } })} promptComponents={[component]} />);
    await screen.findByRole("heading", { name: "Opening Storyboard" });
    await user.selectOptions(screen.getByRole("combobox", { name: "Prompt Component for variable hero" }), "crv_hero_aaaaaaaa");
    expect(screen.getAllByText("Character A").length).toBeGreaterThan(0);
    await user.type(screen.getByRole("combobox", { name: "Scene override variable name" }), "hero");
    await user.type(screen.getByRole("textbox", { name: "Scene override variable value" }), "coat outfit");
    await user.click(screen.getByRole("button", { name: "Override variable" }));
    await user.click(screen.getByRole("button", { name: "Save scene" }));
    await waitFor(() => expect(api.updateSequence).toHaveBeenCalled());
    const payload = vi.mocked(api.updateSequence).mock.calls.at(-1)?.[1];
    expect(payload?.variables?.hero).toEqual(expect.objectContaining({ component_id: component.componentId, component_revision_id: component.latestRevisionId }));
    expect((payload?.items?.[0] as SequenceItem).overrides?.variables).toEqual({ hero: "coat outfit" });
  });

  it("lists Storyboards without auto-opening the first record", async () => {
    const api = client();
    render(<StoryboardWorkspace apiClient={api} />);
    expect(await screen.findByRole("heading", { name: "Opening Storyboard" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Other Storyboard" })).toBeInTheDocument();
    expect(screen.queryByLabelText("Selected scene editor")).not.toBeInTheDocument();
    expect(api.getSequence).not.toHaveBeenCalled();
  });

  it("restores only an explicit selection and never falls back when it is missing", async () => {
    const api = client();
    const { rerender } = render(<StoryboardWorkspace apiClient={api} selectedStoryboardId="seq_other_aaaaaaaa" />);
    expect(await screen.findByRole("heading", { name: "Other Storyboard" })).toBeInTheDocument();
    expect(api.getSequence).toHaveBeenCalledWith("seq_other_aaaaaaaa");
    rerender(<StoryboardWorkspace apiClient={api} selectedStoryboardId="seq_missing_aaaaaaaa" />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Storyboard not found");
    expect(screen.queryByLabelText("Storyboard editor")).not.toBeInTheDocument();
  });

  it("opens an explicit deep link without waiting for the slow Storyboard list", async () => {
    const api = client();
    api.listSequences = vi.fn(() => new Promise<SequenceSnapshot[]>(() => undefined));
    api.listTemplates = vi.fn(() => new Promise<SequenceTemplate[]>(() => undefined));
    render(<StoryboardWorkspace apiClient={api} selectedStoryboardId="seq_other_aaaaaaaa" />);
    expect(await screen.findByLabelText("Storyboard editor")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Other Storyboard" })).toBeInTheDocument();
    expect(api.getSequence).toHaveBeenCalledWith("seq_other_aaaaaaaa");
  });

  it("keeps an opened deep-linked Storyboard when the list request fails", async () => {
    const api = client();
    api.listSequences = vi.fn(async () => { throw new Error("list timed out"); });
    render(<StoryboardWorkspace apiClient={api} selectedStoryboardId="seq_other_aaaaaaaa" />);
    expect(await screen.findByRole("alert")).toHaveTextContent("list timed out");
    expect(screen.getByLabelText("Storyboard editor")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Other Storyboard" })).toBeInTheDocument();
  });

  it("creates a blank Storyboard or instantiates an explicitly chosen template", async () => {
    const api = client([]);
    const imageGenerationApiClient = { getImageGenerationCatalog: vi.fn(async () => ({
      selections: [{ imageModelSelectionId: "imgsel_catalog_aaaaaaaa", label: "Studio Image", available: true, issues: [], controls: [], defaults: {} }],
      engines: [], families: [], models: [], controls: [], defaults: { image_model_selection_id: "imgsel_catalog_aaaaaaaa" }, available: true, issues: [], serverTime: new Date().toISOString(),
    })) };
    const user = userEvent.setup();
    const { unmount } = render(<StoryboardWorkspace apiClient={api} imageGenerationApiClient={imageGenerationApiClient} />);
    await screen.findByText("No Storyboards yet");
    await user.click(screen.getAllByRole("button", { name: "New Storyboard" })[0]);
    await user.clear(screen.getByLabelText("Storyboard title"));
    await user.type(screen.getByLabelText("Storyboard title"), "Moon route");
    expect(screen.getByLabelText("Storyboard model")).toHaveValue("imgsel_catalog_aaaaaaaa");
    await user.click(screen.getByRole("button", { name: "Create Storyboard" }));
    await waitFor(() => expect(api.createSequence).toHaveBeenCalledWith(expect.objectContaining({ title: "Moon route", imageModelSelectionId: "imgsel_catalog_aaaaaaaa" })));
    unmount();

    const templateApi = client([]);
    render(<StoryboardWorkspace apiClient={templateApi} />);
    await screen.findByText("No Storyboards yet");
    await user.click(screen.getByRole("button", { name: "Start from template" }));
    await user.selectOptions(screen.getByLabelText("Storyboard template"), "sqt_template_aaaaaaaa");
    await user.click(screen.getByRole("button", { name: "Create from template" }));
    await waitFor(() => expect(templateApi.instantiateTemplate).toHaveBeenCalledWith("sqt_template_aaaaaaaa", expect.any(Object)));
  });

  it("reuses a failed template instantiation key and rotates it when the body changes", async () => {
    const api = client([]);
    const instantiateTemplate = vi.fn()
      .mockRejectedValueOnce(new Error("response lost"))
      .mockResolvedValueOnce(storyboard("seq_template_first_aaaaaaaa"))
      .mockRejectedValueOnce(new Error("response lost"))
      .mockResolvedValueOnce(storyboard("seq_template_second_aaaaaaaa"));
    api.instantiateTemplate = instantiateTemplate;
    const user = userEvent.setup();
    render(<StoryboardWorkspace apiClient={api} />);
    await screen.findByText("No Storyboards yet");

    await user.click(screen.getByRole("button", { name: "Start from template" }));
    await user.selectOptions(screen.getByLabelText("Storyboard template"), "sqt_template_aaaaaaaa");
    const title = screen.getByLabelText("Storyboard title");
    await user.clear(title);
    await user.type(title, "First template title");
    await user.click(screen.getByRole("button", { name: "Create from template" }));
    await screen.findByRole("alert");
    const firstKey = instantiateTemplate.mock.calls[0][1].operationIdempotencyKey;
    await user.click(screen.getByRole("button", { name: "Create from template" }));
    await waitFor(() => expect(instantiateTemplate).toHaveBeenCalledTimes(2));
    expect(instantiateTemplate.mock.calls[1][1].operationIdempotencyKey).toBe(firstKey);

    await user.click(screen.getByRole("button", { name: /All Storyboards/ }));
    await screen.findByRole("heading", { name: "Storyboards" });
    await user.click(screen.getByRole("button", { name: "Start from template" }));
    await user.selectOptions(screen.getByLabelText("Storyboard template"), "sqt_template_aaaaaaaa");
    const changedTitle = screen.getByLabelText("Storyboard title");
    await user.clear(changedTitle);
    await user.type(changedTitle, "Second template title");
    await user.click(screen.getByRole("button", { name: "Create from template" }));
    await screen.findByRole("alert");
    await user.click(screen.getByRole("button", { name: "Create from template" }));
    await waitFor(() => expect(instantiateTemplate).toHaveBeenCalledTimes(4));
    expect(instantiateTemplate.mock.calls[3][1].operationIdempotencyKey).not.toBe(firstKey);
  });

  it("shows media-first scene cards without raw IDs or run counts", async () => {
    const outputScene = scene(1, { runs: [{ runId: "run_secret_aaaaaaaa", itemId: "sqi_scene_1aaaaaaaa", ordinal: 1, status: "completed", outputs: [{ outputVersionId: "out_secret_aaaaaaaa", runId: "run_secret_aaaaaaaa", assetId: "ast_secret_aaaaaaaa" }] }] });
    render(<StoryboardWorkspace apiClient={client()} initialStoryboard={storyboard(undefined, { items: [outputScene] })} />);
    expect((await screen.findAllByText("Preview ready")).length).toBeGreaterThan(0);
    expect(screen.getByText("3s")).toBeInTheDocument();
    expect(screen.queryByText(/sqi_|run_secret|out_secret|1 run/)).not.toBeInTheDocument();
  });

  it("renames, duplicates, and archives the explicitly open Storyboard", async () => {
    const api = client();
    const onStoryboardSelection = vi.fn();
    const user = userEvent.setup();
    render(<StoryboardWorkspace apiClient={api} initialStoryboard={storyboard()} onStoryboardSelection={onStoryboardSelection} />);
    await user.click(await screen.findByRole("button", { name: "Rename" }));
    await user.clear(screen.getByLabelText("Storyboard title"));
    await user.type(screen.getByLabelText("Storyboard title"), "Renamed Storyboard");
    await user.click(screen.getByRole("button", { name: "Save name" }));
    await waitFor(() => expect(api.updateSequence).toHaveBeenCalledWith(expect.any(String), expect.objectContaining({ title: "Renamed Storyboard", revision: 1 })));
    await user.click(screen.getByRole("button", { name: "Duplicate" }));
    await waitFor(() => expect(api.duplicateSequence).toHaveBeenCalledWith(expect.any(String), expect.objectContaining({ revision: expect.any(Number), operationIdempotencyKey: expect.stringMatching(/^storyboard-ui-/) })));
    await user.click(screen.getByRole("button", { name: "Archive" }));
    await waitFor(() => expect(api.archiveSequence).toHaveBeenCalledWith("seq_copy_aaaaaaaa", expect.any(Number)));
    expect(onStoryboardSelection).toHaveBeenLastCalledWith(undefined);
    expect(screen.getByRole("heading", { name: "Storyboards" })).toBeInTheDocument();
  });

  it("keeps the legacy duplicate fallback on a fresh output and Assistant branch", async () => {
    const api = client();
    api.duplicateSequence = undefined;
    const source = storyboard(undefined, { items: [scene(1, { overrides: {
      adopted_output_version_id: "out_old_aaaaaaaa",
      assistant_artifact_id: "pdr_scene_aaaaaaaa",
      assistant_revision_id: "prv_scene_aaaaaaaa",
      assistant_revision_checksum: "a".repeat(64),
      denoise: 0.4,
    } })] });
    const user = userEvent.setup();
    render(<StoryboardWorkspace apiClient={api} initialStoryboard={source} />);

    await user.click(await screen.findByRole("button", { name: "Duplicate" }));

    await waitFor(() => expect(api.createSequence).toHaveBeenCalledWith(expect.objectContaining({
      items: [expect.objectContaining({ overrides: { denoise: 0.4 } })],
      operationIdempotencyKey: expect.stringMatching(/^storyboard-ui-/),
    })));
  });

  it("edits, binds a server asset, saves, reorders, duplicates, deletes, and generates by stable scene identity", async () => {
    const api = client();
    const user = userEvent.setup();
    render(<StoryboardWorkspace apiClient={api} initialStoryboard={storyboard()} availableAssets={[{ assetId: "ast_library_aaaaaaaa", outputVersionId: "outv_create_aaaaaaaa", label: "Warm window reference", checksum: "a".repeat(64) }]} />);
    await user.click(await screen.findByRole("button", { name: /Open scene 2/ }));
    const editor = screen.getByLabelText("Selected scene editor");
    await user.clear(within(editor).getByLabelText("Creative Prompt"));
    await user.type(within(editor).getByLabelText("Creative Prompt"), "A quiet train at sunrise");
    await user.selectOptions(within(editor).getByLabelText("Library reference"), "ast_library_aaaaaaaa");
    await user.click(within(editor).getByRole("button", { name: "Bind reference" }));
    await user.click(within(editor).getByRole("button", { name: "Save scene" }));
    await waitFor(() => expect(api.updateSequence).toHaveBeenCalledWith(expect.any(String), expect.objectContaining({ revision: 1, items: expect.arrayContaining([expect.objectContaining({ visualPrompt: "A quiet train at sunrise", referenceBindings: [expect.objectContaining({ sourceType: "output_version", sourceId: "outv_create_aaaaaaaa", outputVersionId: "outv_create_aaaaaaaa", assetId: "ast_library_aaaaaaaa" })] })]) })));

    await user.click(screen.getByRole("button", { name: "Move scene 2 earlier" }));
    await waitFor(() => expect(api.reorderItem).toHaveBeenCalledWith(expect.any(String), "sqi_scene_2aaaaaaaa", 0, expect.any(Number)));
    await user.click(within(editor).getByRole("button", { name: "Duplicate scene" }));
    await waitFor(() => expect(api.duplicateItem).toHaveBeenCalled());
    await user.click(within(editor).getByRole("button", { name: "Delete scene" }));
    await waitFor(() => expect(api.deleteItem).toHaveBeenCalled());

    const firstCard = screen.getByRole("button", { name: /Open scene 1/ });
    await user.click(firstCard);
    await user.click(screen.getByRole("button", { name: "Generate selected" }));
    await waitFor(() => expect(api.generateItem).toHaveBeenCalledWith(expect.any(String), expect.stringMatching(/^sqi_/), expect.objectContaining({ inputAssetIds: ["ast_library_aaaaaaaa"], revision: expect.any(Number), operationIdempotencyKey: expect.stringMatching(/^storyboard-ui-/) })));
    expect(vi.mocked(api.updateSequence).mock.invocationCallOrder.at(-1)).toBeLessThan(vi.mocked(api.generateItem).mock.invocationCallOrder[0]);
    await user.click(screen.getByRole("button", { name: "Generate all" }));
    await waitFor(() => expect(api.generateAll).toHaveBeenCalled());
  });

  it("reports newly allocated scene Runs before publishing the generation snapshot", async () => {
    const api = client();
    const onRunStarted = vi.fn();
    const user = userEvent.setup();
    render(<StoryboardWorkspace apiClient={api} initialStoryboard={storyboard()} onRunStarted={onRunStarted} />);
    await user.click(await screen.findByRole("button", { name: /Open scene 1/ }));
    await user.click(screen.getByRole("button", { name: "Generate selected" }));
    await waitFor(() => expect(onRunStarted).toHaveBeenCalledWith("run_selected_aaaaaaaa"));
  });

  it("reuses a failed template-save key and rotates it for a changed source snapshot", async () => {
    const api = client();
    const saveAsTemplate = vi.fn()
      .mockRejectedValueOnce(new Error("response lost"))
      .mockResolvedValueOnce({ id: "sqt_saved_first_aaaaaaaa", name: "Opening Storyboard", summary: "", character: {}, commonPresets: {}, commonOverrides: {}, variables: {}, items: [] })
      .mockRejectedValueOnce(new Error("response lost"))
      .mockResolvedValueOnce({ id: "sqt_saved_second_aaaaaaaa", name: "Updated Storyboard", summary: "Updated summary", character: {}, commonPresets: {}, commonOverrides: {}, variables: {}, items: [] });
    api.saveAsTemplate = saveAsTemplate;
    const initial = storyboard();
    const user = userEvent.setup();
    const { rerender } = render(<StoryboardWorkspace apiClient={api} initialStoryboard={initial} />);

    await user.click(await screen.findByRole("button", { name: "Save as template" }));
    await screen.findByRole("alert");
    const firstKey = saveAsTemplate.mock.calls[0][1]?.operationIdempotencyKey;
    await user.click(screen.getByRole("button", { name: "Save as template" }));
    await waitFor(() => expect(saveAsTemplate).toHaveBeenCalledTimes(2));
    expect(saveAsTemplate.mock.calls[1][1]?.operationIdempotencyKey).toBe(firstKey);

    const changed = storyboard(initial.id, { title: "Updated Storyboard", summary: "Updated summary", revision: 2 });
    rerender(<StoryboardWorkspace apiClient={api} initialStoryboard={changed} />);
    await waitFor(() => expect(screen.getByRole("heading", { name: "Updated Storyboard" })).toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: "Save as template" }));
    await waitFor(() => expect(saveAsTemplate).toHaveBeenCalledTimes(3));
    await screen.findByRole("alert");
    const changedKey = saveAsTemplate.mock.calls[2][1]?.operationIdempotencyKey;
    const changedAgain = storyboard(initial.id, { title: "Updated Again", summary: "Updated summary again", revision: 3 });
    rerender(<StoryboardWorkspace apiClient={api} initialStoryboard={changedAgain} />);
    await waitFor(() => expect(screen.getByRole("heading", { name: "Updated Again" })).toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: "Save as template" }));
    await waitFor(() => expect(saveAsTemplate).toHaveBeenCalledTimes(4));
    expect(changedKey).not.toBe(firstKey);
    expect(saveAsTemplate.mock.calls[3][1]?.operationIdempotencyKey).not.toBe(changedKey);
    expect(saveAsTemplate.mock.calls[3][0]).toBe(initial.id);
    expect(saveAsTemplate.mock.calls[3][1]).toEqual(expect.objectContaining({ name: "Updated Again" }));
  });

  it("rebases a partial Generate all failure before retrying with the same operation key", async () => {
    const initial = storyboard(undefined, { revision: 1, items: [scene(1), scene(2)] });
    const partial = storyboard(undefined, {
      revision: 2,
      status: "queued",
      items: [
        scene(1, { runs: [{ runId: "run_partial_aaaaaaaa", itemId: "sqi_scene_1aaaaaaaa", ordinal: 1, status: "queued", outputs: [] }] }),
        scene(2),
      ],
    });
    const api = client([initial]);
    const getSequence = vi.fn(async () => partial);
    api.getSequence = getSequence;
    vi.mocked(api.generateAll)
      .mockRejectedValueOnce(new Error("second scene queue failed"))
      .mockResolvedValueOnce({ ...partial, status: "queued" });
    const user = userEvent.setup();
    render(<StoryboardWorkspace apiClient={api} initialStoryboard={initial} />);

    await user.click(await screen.findByRole("button", { name: "Generate all" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("second scene queue failed");
    await waitFor(() => expect(getSequence).toHaveBeenCalledWith(initial.id));
    await user.click(screen.getByRole("button", { name: "Generate all" }));
    await waitFor(() => expect(api.generateAll).toHaveBeenCalledTimes(2));

    const firstInput = vi.mocked(api.generateAll).mock.calls[0][1];
    const retryInput = vi.mocked(api.generateAll).mock.calls[1][1];
    expect(firstInput).toEqual(expect.objectContaining({ revision: 1 }));
    expect(retryInput).toEqual(expect.objectContaining({ revision: 2 }));
    expect(retryInput?.operationIdempotencyKey).toBe(firstInput?.operationIdempotencyKey);
  });

  it("saves a dirty scene before reorder and passes the saved revision", async () => {
    const api = client();
    const user = userEvent.setup();
    render(<StoryboardWorkspace apiClient={api} initialStoryboard={storyboard()} />);

    await user.click(await screen.findByRole("button", { name: /Open scene 2/ }));
    const editor = screen.getByLabelText("Selected scene editor");
    await user.clear(within(editor).getByLabelText("Creative Prompt"));
    await user.type(within(editor).getByLabelText("Creative Prompt"), "Unsaved reorder prompt");
    await user.click(screen.getByRole("button", { name: "Move scene 2 earlier" }));

    await waitFor(() => expect(api.updateSequence).toHaveBeenCalledWith(expect.any(String), expect.objectContaining({
      revision: 1,
      items: expect.arrayContaining([expect.objectContaining({ itemId: "sqi_scene_2aaaaaaaa", visualPrompt: "Unsaved reorder prompt" })]),
    })));
    await waitFor(() => expect(api.reorderItem).toHaveBeenCalledWith(expect.any(String), "sqi_scene_2aaaaaaaa", 0, 2));
    expect(vi.mocked(api.updateSequence).mock.invocationCallOrder[0]).toBeLessThan(vi.mocked(api.reorderItem).mock.invocationCallOrder[0]);
    expect(within(screen.getByLabelText("Selected scene editor")).getByLabelText("Creative Prompt")).toHaveValue("Unsaved reorder prompt");
  });

  it("does not let an active-run poll clobber a dirty prompt", async () => {
    const api = client();
    let resolvePoll!: (value: SequenceSnapshot) => void;
    const pendingPoll = new Promise<SequenceSnapshot>((resolve) => { resolvePoll = resolve; });
    api.getSequence = vi.fn(async () => pendingPoll);
    const activeBoard = storyboard(undefined, { items: [scene(1, { runs: [{ runId: "run_active_aaaaaaaa", itemId: "sqi_scene_1aaaaaaaa", ordinal: 1, status: "running", outputs: [] }] })] });
    const user = userEvent.setup();
    render(<StoryboardWorkspace apiClient={api} initialStoryboard={activeBoard} />);

    await waitFor(() => expect(api.getSequence).toHaveBeenCalledWith(activeBoard.id), { timeout: 3000 });
    const editor = screen.getByLabelText("Selected scene editor");
    await user.clear(within(editor).getByLabelText("Creative Prompt"));
    await user.type(within(editor).getByLabelText("Creative Prompt"), "Keep this local draft");
    resolvePoll({ ...activeBoard, items: activeBoard.items.map((item) => item.itemId === "sqi_scene_1aaaaaaaa" ? { ...item, visualPrompt: "server poll prompt" } : item) });
    await act(async () => { await pendingPoll; });
    expect(within(editor).getByLabelText("Creative Prompt")).toHaveValue("Keep this local draft");
  });

  it("rejects a deferred lower-revision poll after a same-tick external acceptance", async () => {
    const initial = storyboard(undefined, {
      revision: 7,
      items: [scene(1, {
        visualPrompt: "Before Assistant",
        runs: [{ runId: "run_active_revision_race", itemId: "sqi_scene_1aaaaaaaa", ordinal: 1, status: "running", outputs: [] }],
      })],
    });
    const external = storyboard(initial.id, {
      revision: 8,
      items: initial.items.map((item) => ({ ...item, visualPrompt: "Assistant applied prompt" })),
    });
    const ledger = { epoch: 1, activeStoryboardId: initial.id as string | null, acceptedById: new Map([[initial.id, initial]]) };
    const getAcceptedStoryboardState = (id: string) => ({
      epoch: ledger.epoch,
      activeStoryboardId: ledger.activeStoryboardId,
      acceptedSnapshot: ledger.acceptedById.get(id),
    });
    let resolvePoll!: (value: SequenceSnapshot) => void;
    const pendingPoll = new Promise<SequenceSnapshot>((resolve) => { resolvePoll = resolve; });
    const api = client([initial]);
    api.getSequence = vi.fn(async () => pendingPoll);
    const onStoryboardChange = vi.fn();
    const onStoryboardSelection = vi.fn();
    const user = userEvent.setup();
    const view = render(
      <StoryboardWorkspace
        apiClient={api}
        initialStoryboard={initial}
        getAcceptedStoryboardState={getAcceptedStoryboardState}
        onStoryboardChange={onStoryboardChange}
        onStoryboardSelection={onStoryboardSelection}
      />,
    );

    await waitFor(() => expect(api.getSequence).toHaveBeenCalledWith(initial.id), { timeout: 3000 });
    await act(async () => {
      ledger.epoch = 2;
      ledger.acceptedById.set(initial.id, external);
      resolvePoll(initial);
      await pendingPoll;
      await Promise.resolve();
    });

    expect(onStoryboardChange.mock.calls.map(([snapshot]) => snapshot.revision)).not.toContain(7);
    expect(onStoryboardSelection.mock.calls.filter(([snapshot]) => snapshot).map(([snapshot]) => snapshot.revision)).not.toContain(7);
    view.rerender(
      <StoryboardWorkspace
        apiClient={api}
        initialStoryboard={external}
        getAcceptedStoryboardState={getAcceptedStoryboardState}
        onStoryboardChange={onStoryboardChange}
        onStoryboardSelection={onStoryboardSelection}
      />,
    );

    const editor = screen.getByLabelText("Selected scene editor");
    await waitFor(() => expect(within(editor).getByLabelText("Creative Prompt")).toHaveValue("Assistant applied prompt"));

    const prompt = within(editor).getByLabelText("Creative Prompt");
    await user.clear(prompt);
    await user.type(prompt, "Save from revision eight");
    await user.click(within(editor).getByRole("button", { name: "Save scene" }));
    await waitFor(() => expect(api.updateSequence).toHaveBeenCalledWith(initial.id, expect.objectContaining({ revision: 8 })));
  });

  it("invalidates a deferred poll when the active Storyboard identity changes in the same tick", async () => {
    const first = storyboard(undefined, {
      revision: 7,
      items: [scene(1, {
        runs: [{ runId: "run_active_identity_race", itemId: "sqi_scene_1aaaaaaaa", ordinal: 1, status: "running", outputs: [] }],
      })],
    });
    const second = storyboard("seq_other_aaaaaaaa", { revision: 3, items: [scene(1, { visualPrompt: "Second Storyboard prompt" })] });
    const ledger = { epoch: 1, activeStoryboardId: first.id as string | null, acceptedById: new Map([[first.id, first]]) };
    const getAcceptedStoryboardState = (id: string) => ({
      epoch: ledger.epoch,
      activeStoryboardId: ledger.activeStoryboardId,
      acceptedSnapshot: ledger.acceptedById.get(id),
    });
    let resolvePoll!: (value: SequenceSnapshot) => void;
    const pendingPoll = new Promise<SequenceSnapshot>((resolve) => { resolvePoll = resolve; });
    const api = client([first, second]);
    api.getSequence = vi.fn(async () => pendingPoll);
    const onStoryboardChange = vi.fn();
    const onStoryboardSelection = vi.fn();
    const view = render(
      <StoryboardWorkspace
        apiClient={api}
        initialStoryboard={first}
        getAcceptedStoryboardState={getAcceptedStoryboardState}
        onStoryboardChange={onStoryboardChange}
        onStoryboardSelection={onStoryboardSelection}
      />,
    );

    await waitFor(() => expect(api.getSequence).toHaveBeenCalledWith(first.id), { timeout: 3000 });
    await act(async () => {
      ledger.epoch = 2;
      ledger.activeStoryboardId = second.id;
      ledger.acceptedById.set(second.id, second);
      resolvePoll(first);
      await pendingPoll;
      await Promise.resolve();
    });

    expect(onStoryboardChange.mock.calls.some(([snapshot]) => snapshot.id === first.id && snapshot.revision === 7)).toBe(false);
    expect(onStoryboardSelection.mock.calls.filter(([snapshot]) => snapshot).some(([snapshot]) => snapshot.id === first.id && snapshot.revision === 7)).toBe(false);
    view.rerender(
      <StoryboardWorkspace
        apiClient={api}
        initialStoryboard={second}
        getAcceptedStoryboardState={getAcceptedStoryboardState}
        onStoryboardChange={onStoryboardChange}
        onStoryboardSelection={onStoryboardSelection}
      />,
    );

    expect(await screen.findByRole("heading", { name: "Other Storyboard" })).toBeInTheDocument();
    expect(within(screen.getByLabelText("Selected scene editor")).getByLabelText("Creative Prompt")).toHaveValue("Second Storyboard prompt");
  });

  it("saves a dirty draft directly from the latest accepted canonical revision", async () => {
    const first = scene(1, { visualPrompt: "Initial prompt", overrides: { assistant_revision_id: "prv_old" } });
    const second = scene(2);
    const initial = storyboard(undefined, { revision: 7, items: [first, second] });
    const accepted = storyboard(initial.id, {
      revision: 9,
      items: [
        { ...second, ordinal: 1, runs: [{ runId: "run_server_nine", itemId: second.itemId, ordinal: 1, status: "completed", outputs: [] }], adoptedOutputVersionId: "outv_server_nine" },
        { ...first, ordinal: 2, visualPrompt: "Assistant prompt", overrides: { assistant_revision_id: "prv_server_nine", assistant_revision_checksum: "9".repeat(64) }, presets: { server_style: "kept" } },
      ],
    });
    const ledger = { epoch: 1, activeStoryboardId: initial.id as string | null, acceptedById: new Map([[initial.id, initial]]) };
    const getAcceptedStoryboardState = (id: string) => ({ epoch: ledger.epoch, activeStoryboardId: ledger.activeStoryboardId, acceptedSnapshot: ledger.acceptedById.get(id) });
    const api = client([initial]);
    api.updateSequence = vi.fn(async (_id, input) => ({
      ...accepted,
      ...input,
      items: (input.items as SequenceSnapshot["items"] | undefined) ?? accepted.items,
      revision: 10,
    }));
    const user = userEvent.setup();
    render(<StoryboardWorkspace apiClient={api} initialStoryboard={initial} getAcceptedStoryboardState={getAcceptedStoryboardState} />);
    const editor = screen.getByLabelText("Selected scene editor");
    const prompt = within(editor).getByLabelText("Creative Prompt");
    await user.clear(prompt);
    await user.type(prompt, "Local prompt wins");

    ledger.epoch = 2;
    ledger.acceptedById.set(initial.id, accepted);
    await user.click(within(editor).getByRole("button", { name: "Save scene" }));

    await waitFor(() => expect(api.updateSequence).toHaveBeenCalledTimes(1));
    const input = vi.mocked(api.updateSequence).mock.calls[0][1];
    expect(input.revision).toBe(9);
    expect((input.items as SequenceSnapshot["items"]).map((item) => item.itemId)).toEqual([second.itemId, first.itemId]);
    expect(input.items).toEqual(expect.arrayContaining([
      expect.objectContaining({ itemId: first.itemId, visualPrompt: "Local prompt wins", overrides: accepted.items[1].overrides, presets: accepted.items[1].presets }),
      expect.objectContaining({ itemId: second.itemId, runs: accepted.items[0].runs, adoptedOutputVersionId: "outv_server_nine" }),
    ]));
  });

  it("rebases a late mutation response onto a newer accepted snapshot without publishing the stale revision", async () => {
    const first = scene(1, { visualPrompt: "Initial prompt" });
    const second = scene(2);
    const initial = storyboard(undefined, { revision: 7, items: [first, second] });
    const saved = storyboard(initial.id, { revision: 8, items: [first, second] });
    const actionResponse = storyboard(initial.id, { revision: 9, items: [{ ...second, ordinal: 1 }, { ...first, ordinal: 2, visualPrompt: "Saved before action" }] });
    const accepted = storyboard(initial.id, {
      revision: 10,
      items: [
        { ...second, ordinal: 1, runs: [{ runId: "run_server_ten", itemId: second.itemId, ordinal: 1, status: "completed", outputs: [] }] },
        { ...first, ordinal: 2, visualPrompt: "Assistant ten", overrides: { assistant_revision_id: "prv_server_ten", assistant_revision_checksum: "a".repeat(64) } },
      ],
    });
    const ledger = { epoch: 1, activeStoryboardId: initial.id as string | null, acceptedById: new Map([[initial.id, initial]]) };
    const getAcceptedStoryboardState = (id: string) => ({ epoch: ledger.epoch, activeStoryboardId: ledger.activeStoryboardId, acceptedSnapshot: ledger.acceptedById.get(id) });
    const api = client([initial]);
    let saveCount = 0;
    api.updateSequence = vi.fn(async (_id, input) => {
      saveCount += 1;
      const base = saveCount === 1 ? saved : accepted;
      return { ...base, ...input, items: (input.items as SequenceSnapshot["items"] | undefined) ?? base.items, revision: saveCount === 1 ? 8 : 11 };
    });
    let resolveAction!: (value: SequenceSnapshot) => void;
    const pendingAction = new Promise<SequenceSnapshot>((resolve) => { resolveAction = resolve; });
    api.reorderItem = vi.fn(async () => pendingAction);
    const onStoryboardChange = vi.fn();
    const user = userEvent.setup();
    render(<StoryboardWorkspace apiClient={api} initialStoryboard={initial} getAcceptedStoryboardState={getAcceptedStoryboardState} onStoryboardChange={onStoryboardChange} />);
    const editor = screen.getByLabelText("Selected scene editor");
    const prompt = within(editor).getByLabelText("Creative Prompt");
    await user.clear(prompt);
    await user.type(prompt, "Saved before action");
    await user.click(screen.getByRole("button", { name: "Move scene 2 earlier" }));
    await waitFor(() => expect(api.reorderItem).toHaveBeenCalledWith(initial.id, second.itemId, 0, 8));

    await user.clear(prompt);
    await user.type(prompt, "Late local prompt");
    ledger.epoch = 3;
    ledger.acceptedById.set(initial.id, accepted);
    await act(async () => { resolveAction(actionResponse); await pendingAction; });

    expect(await screen.findByRole("alert")).toHaveTextContent("Save the draft before retrying");
    expect(onStoryboardChange.mock.calls.map(([snapshot]) => snapshot.revision)).not.toContain(9);
    expect(within(screen.getByLabelText("Selected scene editor")).getByLabelText("Creative Prompt")).toHaveValue("Late local prompt");
    await user.click(within(screen.getByLabelText("Selected scene editor")).getByRole("button", { name: "Save scene" }));
    await waitFor(() => expect(api.updateSequence).toHaveBeenCalledTimes(2));
    const retryInput = vi.mocked(api.updateSequence).mock.calls[1][1];
    expect(retryInput.revision).toBe(10);
    expect(retryInput.items).toEqual(expect.arrayContaining([
      expect.objectContaining({ itemId: first.itemId, visualPrompt: "Late local prompt", overrides: accepted.items[1].overrides }),
      expect.objectContaining({ itemId: second.itemId, runs: accepted.items[0].runs }),
    ]));
  });

  it("keeps a dirty deleted scene visible and blocks a stale structural save", async () => {
    const initial = storyboard(undefined, { revision: 7, items: [scene(1, { visualPrompt: "Initial prompt" })] });
    const accepted = storyboard(initial.id, { revision: 9, items: [] });
    const ledger = { epoch: 1, activeStoryboardId: initial.id as string | null, acceptedById: new Map([[initial.id, initial]]) };
    const getAcceptedStoryboardState = (id: string) => ({ epoch: ledger.epoch, activeStoryboardId: ledger.activeStoryboardId, acceptedSnapshot: ledger.acceptedById.get(id) });
    const api = client([initial]);
    const user = userEvent.setup();
    render(<StoryboardWorkspace apiClient={api} initialStoryboard={initial} getAcceptedStoryboardState={getAcceptedStoryboardState} />);
    const editor = screen.getByLabelText("Selected scene editor");
    const prompt = within(editor).getByLabelText("Creative Prompt");
    await user.clear(prompt);
    await user.type(prompt, "Unsaved deleted scene text");

    ledger.epoch = 2;
    ledger.acceptedById.set(initial.id, accepted);
    await user.click(within(editor).getByRole("button", { name: "Save scene" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(/changed structure elsewhere/i);
    expect(api.updateSequence).not.toHaveBeenCalled();
    expect(screen.getByLabelText("Storyboard editor")).toHaveAttribute("data-draft-dirty", "true");
    expect(within(screen.getByLabelText("Selected scene editor")).getByLabelText("Creative Prompt")).toHaveValue("Unsaved deleted scene text");
  });

  it("saves a dirty scene before duplication and passes the saved revision", async () => {
    const api = client();
    const user = userEvent.setup();
    render(<StoryboardWorkspace apiClient={api} initialStoryboard={storyboard()} />);

    await user.click(await screen.findByRole("button", { name: /Open scene 2/ }));
    const editor = screen.getByLabelText("Selected scene editor");
    await user.clear(within(editor).getByLabelText("Scene title"));
    await user.type(within(editor).getByLabelText("Scene title"), "Saved before duplicate");
    await user.click(within(editor).getByRole("button", { name: "Duplicate scene" }));

    await waitFor(() => expect(api.updateSequence).toHaveBeenCalledWith(expect.any(String), expect.objectContaining({
      revision: 1,
      items: expect.arrayContaining([expect.objectContaining({ itemId: "sqi_scene_2aaaaaaaa", title: "Saved before duplicate" })]),
    })));
    await waitFor(() => expect(api.duplicateItem).toHaveBeenCalledWith(expect.any(String), "sqi_scene_2aaaaaaaa", 2, 2));
    expect(vi.mocked(api.updateSequence).mock.invocationCallOrder[0]).toBeLessThan(vi.mocked(api.duplicateItem).mock.invocationCallOrder[0]);
  });

  it("regenerates without hiding history, adopts a prior version, and sends canonical output bindings to Create and Canvas", async () => {
    const oldItem = scene(1, { runs: [
      { runId: "run_old_aaaaaaaa", itemId: "sqi_scene_1aaaaaaaa", ordinal: 1, status: "completed", outputs: [{ outputVersionId: "out_old_aaaaaaaa", runId: "run_old_aaaaaaaa", assetId: "ast_old_aaaaaaaa" }] },
      { runId: "run_current_aaaaaaaa", itemId: "sqi_scene_1aaaaaaaa", ordinal: 1, status: "completed", regenerationOfRunId: "run_old_aaaaaaaa", outputs: [{ outputVersionId: "out_current_aaaaaaaa", runId: "run_current_aaaaaaaa", assetId: "ast_current_aaaaaaaa" }] },
    ] });
    const api = client([storyboard(undefined, { items: [oldItem] })]);
    const onOpenCreate = vi.fn();
    const onPlaceOnCanvas = vi.fn();
    const user = userEvent.setup();
    render(<StoryboardWorkspace apiClient={api} initialStoryboard={storyboard(undefined, { items: [oldItem] })} onOpenCreate={onOpenCreate} onPlaceOnCanvas={onPlaceOnCanvas} />);
    await user.click(await screen.findByRole("button", { name: "Regenerate" }));
    await waitFor(() => expect(api.regenerateItem).toHaveBeenCalled());
    await user.click(screen.getByText(/Output history/));
    expect(screen.getByText("Version 3")).toBeInTheDocument();
    expect(screen.getByText("Version 2")).toBeInTheDocument();
    expect(screen.getByText("Version 1")).toBeInTheDocument();
    const oldVersion = screen.getByText("Version 1").closest("li")!;
    await user.click(within(oldVersion).getByRole("button", { name: "Adopt" }));
    await waitFor(() => expect(api.adoptItemOutput).toHaveBeenCalledWith(expect.any(String), "sqi_scene_1aaaaaaaa", "out_old_aaaaaaaa", expect.any(Number)));
    await user.click(screen.getByRole("button", { name: "Edit in Create" }));
    await user.click(screen.getByRole("button", { name: "Place on Canvas" }));
    expect(onOpenCreate).toHaveBeenCalledWith(expect.objectContaining({ output: expect.objectContaining({ outputVersionId: "out_old_aaaaaaaa", assetId: "ast_old_aaaaaaaa" }) }));
    expect(onPlaceOnCanvas).toHaveBeenCalledWith(expect.objectContaining({ output: expect.objectContaining({ outputVersionId: "out_old_aaaaaaaa" }) }));
  });

  it("requires one explicit native-cloud acknowledgement for scene generation", async () => {
    const user = userEvent.setup();
    const initial = storyboard("seq_native_aaaaaaaa", { imageModelSelectionId: "ims_native_openai", items: [scene(1, { negativePrompt: "avoid blur" })] });
    const api = client([initial]);
    const baseCatalog: ImageGenerationCatalog = {
      selections: [{ imageModelSelectionId: "ims_native_openai", label: "GPT Image 2", available: true, issues: [], controls: [], defaults: {}, requiresMeteredConfirmation: true }],
      engines: [], families: [], models: [], controls: [], defaults: {}, available: true, issues: [], serverTime: new Date().toISOString(),
    };
    const imageGenerationApiClient = { getImageGenerationCatalog: vi.fn(async () => baseCatalog) };
    render(<StoryboardWorkspace apiClient={api} initialStoryboard={initial} imageGenerationApiClient={imageGenerationApiClient} />);

    await screen.findByRole("checkbox", { name: "Confirm metered generation" });
    expect(screen.getByRole("textbox", { name: "Negative constraints" })).toBeDisabled();
    const generate = screen.getByRole("button", { name: "Generate selected" });
    expect(generate).toBeDisabled();
    await user.click(screen.getByRole("checkbox", { name: "Confirm metered generation" }));
    expect(generate).toBeEnabled();
    await user.click(generate);

    await waitFor(() => expect(api.generateItem).toHaveBeenCalledWith(expect.any(String), expect.any(String), expect.objectContaining({ acceptMeteredGeneration: true })));
    expect(vi.mocked(api.generateItem).mock.calls[0][2]).not.toHaveProperty("seed");
    expect(screen.getByRole("checkbox", { name: "Confirm metered generation" })).not.toBeChecked();
  });

  it("shows a repeated legacy OutputVersion receipt only once in history", async () => {
    const repeated = { outputVersionId: "outv_repeated_aaaaaaaa", runId: "run_first_aaaaaaaa", assetId: "ast_repeated_aaaaaaaa" };
    const legacyItem = scene(1, { runs: [
      { runId: "run_first_aaaaaaaa", itemId: "sqi_scene_1aaaaaaaa", ordinal: 1, status: "completed", outputs: [repeated] },
      { runId: "run_reconciled_aaaaaaaa", itemId: "sqi_scene_1aaaaaaaa", ordinal: 1, status: "completed", outputs: [{ ...repeated, runId: "run_reconciled_aaaaaaaa" }] },
    ] });
    render(<StoryboardWorkspace apiClient={client()} initialStoryboard={storyboard(undefined, { items: [legacyItem] })} />);

    await userEvent.setup().click(await screen.findByText(/Output history/));
    expect(screen.getAllByText("Version 1")).toHaveLength(1);
    expect(screen.getAllByRole("button", { name: "Current" })).toHaveLength(1);
  });

  it("supports keyboard scene selection and accessible reorder alternatives", async () => {
    const user = userEvent.setup();
    render(<StoryboardWorkspace apiClient={client()} initialStoryboard={storyboard()} />);
    const sceneButton = await screen.findByRole("button", { name: /Open scene 3/ });
    sceneButton.focus();
    await user.keyboard("{Enter}");
    expect(screen.getByLabelText("Scene title")).toHaveValue("Scene 3");
    expect(screen.getByRole("button", { name: "Move scene 3 earlier" })).toBeEnabled();
  });

  it("keeps legacy audio scenes readable without silently routing them to image generation", async () => {
    const audioScene = scene(1, {
      mediaKind: "audio",
      overrides: { media_kind: "audio" },
      runs: [{ runId: "run_audio_aaaaaaaa", itemId: "sqi_scene_1aaaaaaaa", ordinal: 1, status: "completed", outputs: [{ outputVersionId: "outv_audio_aaaaaaaa", runId: "run_audio_aaaaaaaa", assetId: "ast_audio_aaaaaaaa" }] }],
    });
    render(<StoryboardWorkspace apiClient={client()} initialStoryboard={storyboard(undefined, { items: [audioScene] })} onOpenCreate={vi.fn()} />);

    expect(await screen.findByText(/legacy Audio scene is readable/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Regenerate" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Generate all" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Edit in Create" })).toBeDisabled();
  });

  it("opens the shared Assistant boundary for the exact selected scene without embedding another Assistant sheet", async () => {
    const onOpenAssistant = vi.fn();
    const onAssistantContextChange = vi.fn();
    const board = storyboard();
    const user = userEvent.setup();
    render(<StoryboardWorkspace apiClient={client()} initialStoryboard={board} onOpenAssistant={onOpenAssistant} onAssistantContextChange={onAssistantContextChange} />);
    await user.click(await screen.findByRole("button", { name: /Open scene 2/ }));
    await user.click(screen.getByRole("button", { name: "Assistant" }));
    expect(onOpenAssistant).toHaveBeenCalledWith({ storyboard: expect.objectContaining({ id: board.id }), scene: expect.objectContaining({ itemId: "sqi_scene_2aaaaaaaa" }) });
    expect(onAssistantContextChange).toHaveBeenLastCalledWith({ storyboard: expect.objectContaining({ id: board.id }), scene: expect.objectContaining({ itemId: "sqi_scene_2aaaaaaaa" }) });
    expect(screen.getAllByText("Assistant")).toHaveLength(1);
    expect(screen.queryByRole("dialog", { name: /Assistant/ })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /All Storyboards/ }));
    expect(onAssistantContextChange).toHaveBeenLastCalledWith(undefined);
  });

  it("hydrates a clean same-id canonical update and refreshes Assistant context", async () => {
    const api = client();
    const onAssistantContextChange = vi.fn();
    const initial = storyboard();
    const user = userEvent.setup();
    const { rerender } = render(<StoryboardWorkspace apiClient={api} initialStoryboard={initial} onAssistantContextChange={onAssistantContextChange} />);
    await user.click(await screen.findByRole("button", { name: /Open scene 2/ }));

    const applied = storyboard(initial.id, {
      revision: 2,
      items: initial.items.map((item) => item.itemId === "sqi_scene_2aaaaaaaa" ? {
        ...item,
        visualPrompt: "Assistant applied prompt",
        overrides: { assistant_artifact_id: "pdr_assistant_aaaaaaaa", assistant_revision_id: "prv_assistant_aaaaaaaa", assistant_revision_checksum: "b".repeat(64) },
      } : item),
    });
    rerender(<StoryboardWorkspace apiClient={api} initialStoryboard={applied} onAssistantContextChange={onAssistantContextChange} />);

    const editor = screen.getByLabelText("Selected scene editor");
    await waitFor(() => expect(within(editor).getByLabelText("Creative Prompt")).toHaveValue("Assistant applied prompt"));
    expect(onAssistantContextChange).toHaveBeenLastCalledWith({
      storyboard: expect.objectContaining({ id: initial.id, revision: 2 }),
      scene: expect.objectContaining({ itemId: "sqi_scene_2aaaaaaaa", visualPrompt: "Assistant applied prompt" }),
    });
  });

  it("protects a dirty local draft from a same-id canonical update", async () => {
    const api = client();
    const initial = storyboard();
    const user = userEvent.setup();
    const { rerender } = render(<StoryboardWorkspace apiClient={api} initialStoryboard={initial} />);
    await user.click(await screen.findByRole("button", { name: /Open scene 2/ }));
    const editor = screen.getByLabelText("Selected scene editor");
    const prompt = within(editor).getByLabelText("Creative Prompt");
    await user.clear(prompt);
    await user.type(prompt, "Keep local draft");

    const canonical = storyboard(initial.id, {
      revision: 2,
      items: initial.items.map((item) => item.itemId === "sqi_scene_2aaaaaaaa" ? { ...item, visualPrompt: "Assistant canonical prompt" } : item),
    });
    rerender(<StoryboardWorkspace apiClient={api} initialStoryboard={canonical} />);

    await waitFor(() => expect(within(editor).getByLabelText("Creative Prompt")).toHaveValue("Keep local draft"));
    expect(screen.getByLabelText("Storyboard editor")).toHaveAttribute("data-draft-dirty", "true");
  });

  it("reuses a failed New Storyboard intent key and rotates it after success", async () => {
    const api = client([]);
    const createSequence = vi.fn()
      .mockRejectedValueOnce(new Error("response lost"))
      .mockResolvedValueOnce(storyboard("seq_created_first_aaaaaaaa"))
      .mockResolvedValueOnce(storyboard("seq_created_second_aaaaaaaa"));
    api.createSequence = createSequence;
    const user = userEvent.setup();
    render(<StoryboardWorkspace apiClient={api} />);
    await screen.findByText("No Storyboards yet");

    await user.click(screen.getAllByRole("button", { name: "New Storyboard" })[0]);
    await user.click(screen.getByRole("button", { name: "Create Storyboard" }));
    await screen.findByRole("alert");
    await user.click(screen.getByRole("button", { name: "Create Storyboard" }));
    await waitFor(() => expect(createSequence).toHaveBeenCalledTimes(2));
    const firstKey = createSequence.mock.calls[0][0].operationIdempotencyKey;
    const retryKey = createSequence.mock.calls[1][0].operationIdempotencyKey;
    expect(firstKey).toBeTruthy();
    expect(retryKey).toBe(firstKey);

    await user.click(screen.getByRole("button", { name: /All Storyboards/ }));
    await screen.findByRole("heading", { name: "Storyboards" });
    await user.click(screen.getAllByRole("button", { name: "New Storyboard" })[0]);
    await user.click(screen.getByRole("button", { name: "Create Storyboard" }));
    await waitFor(() => expect(createSequence).toHaveBeenCalledTimes(3));
    expect(createSequence.mock.calls[2][0].operationIdempotencyKey).toBeTruthy();
    expect(createSequence.mock.calls[2][0].operationIdempotencyKey).not.toBe(firstKey);
  });

  it("rotates a failed New Storyboard key when its body changes", async () => {
    const api = client([]);
    const createSequence = vi.fn()
      .mockRejectedValueOnce(new Error("response lost"))
      .mockResolvedValueOnce(storyboard("seq_created_changed_aaaaaaaa"));
    api.createSequence = createSequence;
    const user = userEvent.setup();
    render(<StoryboardWorkspace apiClient={api} />);
    await screen.findByText("No Storyboards yet");

    await user.click(screen.getAllByRole("button", { name: "New Storyboard" })[0]);
    const title = screen.getByLabelText("Storyboard title");
    await user.clear(title);
    await user.type(title, "Original title");
    await user.click(screen.getByRole("button", { name: "Create Storyboard" }));
    await screen.findByRole("alert");
    const firstKey = createSequence.mock.calls[0][0].operationIdempotencyKey;
    await user.clear(title);
    await user.type(title, "Changed title");
    await user.click(screen.getByRole("button", { name: "Create Storyboard" }));
    await waitFor(() => expect(createSequence).toHaveBeenCalledTimes(2));
    expect(createSequence.mock.calls[1][0].operationIdempotencyKey).not.toBe(firstKey);
  });

  it("scene cards show title and story text, not the visual prompt, and regenerate from the card", async () => {
    const outputItem = scene(1, {
      title: "駅前",
      description: "朝のプラットホーム",
      visualPrompt: "secret visual prompt",
      runs: [{ runId: "run_old_aaaaaaaa", itemId: "sqi_scene_1aaaaaaaa", ordinal: 1, status: "completed", outputs: [{ outputVersionId: "out_old_aaaaaaaa", runId: "run_old_aaaaaaaa", assetId: "ast_old_aaaaaaaa" }] }],
    });
    const api = client([storyboard(undefined, { items: [outputItem] })]);
    const user = userEvent.setup();
    render(<StoryboardWorkspace apiClient={api} initialStoryboard={storyboard(undefined, { items: [outputItem] })} />);
    const cardButton = await screen.findByRole("button", { name: "Open scene 1: 駅前" });
    const card = cardButton.closest(".storyboard-scene-card") as HTMLElement;
    expect(within(card).getByText("朝のプラットホーム")).toBeInTheDocument();
    expect(within(card).queryByText("secret visual prompt")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Creative Prompt")).toHaveValue("secret visual prompt");
    await user.click(within(card).getByRole("button", { name: "Regenerate scene 1" }));
    await waitFor(() => expect(api.regenerateItem).toHaveBeenCalled());
    await user.click(within(card).getByRole("button", { name: "編集" }));
    expect(screen.getByLabelText("Selected scene editor")).toBeInTheDocument();
  });

  it("shows automation progress on incomplete scene cards instead of the image", async () => {
    const initial = storyboard("seq_progress_aaaaaaaa", {
      provenance: {
        storyboard_planner: { story_text: "全体の物語本文" },
        storyboard_automation: {
          sequence_id: "seq_progress_aaaaaaaa",
          stage: "generating",
          scenes: [{ item_id: "sqi_scene_1aaaaaaaa", status: "rendering", title: "Scene 1" }],
        },
      },
    });
    render(<StoryboardWorkspace apiClient={client([initial])} initialStoryboard={initial} />);
    expect(await screen.findByText("全体の物語本文")).toBeInTheDocument();
    expect(screen.getByText("進捗: rendering / generating")).toBeInTheDocument();
    expect(screen.queryByLabelText("Latest output available")).not.toBeInTheDocument();
  });

  it("creates a Storyboard from landing quick start with local Comfy and local LLM", async () => {
    const api = client([]);
    const automation = {
      get: vi.fn(async () => null),
      start: vi.fn(async (id: string) => ({ sequence_id: id, stage: "generating" })),
      resume: vi.fn(async (id: string) => ({ sequence_id: id, stage: "generating" })),
      schedule: vi.fn(async (id: string) => ({ sequence_id: id, stage: "scheduled" })),
    };
    const imageGenerationApiClient = { getImageGenerationCatalog: vi.fn(async () => ({
      selections: [
        { imageModelSelectionId: "paid", label: "Paid", available: true, issues: [], controls: [], defaults: {}, executorKind: "comfy", transport: "api" as const, requiresMeteredConfirmation: true },
        { imageModelSelectionId: "local_comfy", label: "Local Comfy", available: true, issues: [], controls: [], defaults: {}, executorKind: "comfy", transport: "local" as const, requiresMeteredConfirmation: false },
      ],
      engines: [], families: [], models: [], controls: [], defaults: {}, available: true, issues: [], serverTime: new Date().toISOString(),
    })) };
    const assistantCapabilitiesClient = { getCapabilities: vi.fn(async () => [{ key: "local", label: "Local LLM", enabled: true, verification: "configured" as const, providerId: "llp_local", modelId: "lmd_local", configured: true, available: true, providerKind: "local_openai" as const, requiresExternalEgress: false }]) };
    const user = userEvent.setup();
    api.createSequence = vi.fn(async (input) => storyboard("seq_created_aaaaaaaa", { title: input.title, imageModelSelectionId: input.imageModelSelectionId, items: [scene(1)] }));
    api.getSequence = vi.fn(async (id) => storyboard(id, { title: "夜の港で待つ", imageModelSelectionId: "local_comfy", items: [scene(1)] }));
    render(<StoryboardWorkspace apiClient={api} automationClient={automation} imageGenerationApiClient={imageGenerationApiClient} assistantCapabilitiesClient={assistantCapabilitiesClient} />);
    await screen.findByText("No Storyboards yet");
    await user.type(screen.getByLabelText("指示"), "夜の港で待つ");
    await screen.findByRole("option", { name: "Local LLM" });
    await screen.findByRole("option", { name: "Local Comfy" });
    await user.click(screen.getByRole("button", { name: "生成を開始" }));
    await waitFor(() => expect(api.createSequence).toHaveBeenCalledWith(expect.objectContaining({ title: "夜の港で待つ", imageModelSelectionId: "local_comfy" })));
    await waitFor(() => expect(automation.start).toHaveBeenCalledWith("seq_created_aaaaaaaa", expect.objectContaining({
      planner_direction: "夜の港で待つ",
      planner_scene_count: 6,
      planner_provider_id: "llp_local",
      image_model_selection_id: "local_comfy",
    })));
  });
});
describe("StoryboardWorkspace active-run polling", () => {
  const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
  const activeBoard = () => storyboard(undefined, { items: [scene(1, { runs: [{ runId: "run_poll_active_aaaaaaaa", itemId: "sqi_scene_1aaaaaaaa", ordinal: 1, status: "running", outputs: [] }] })] });

  it("does not issue an overlapping getSequence while the previous poll is in flight", async () => {
    const api = client();
    api.getSequence = vi.fn(() => new Promise<SequenceSnapshot>(() => undefined));
    const board = activeBoard();
    const view = render(<StoryboardWorkspace apiClient={api} initialStoryboard={board} />);
    await waitFor(() => expect(api.getSequence).toHaveBeenCalledWith(board.id), { timeout: 3000 });
    await act(async () => { await sleep(5000); });
    expect(api.getSequence).toHaveBeenCalledTimes(1);
    view.unmount();
  }, 15000);

  it("backs off exponentially while getSequence keeps failing", async () => {
    const api = client();
    api.getSequence = vi.fn(async () => { throw new Error("502 Bad Gateway"); });
    const board = activeBoard();
    const view = render(<StoryboardWorkspace apiClient={api} initialStoryboard={board} />);
    await waitFor(() => expect(api.getSequence).toHaveBeenCalled(), { timeout: 3000 });
    await act(async () => { await sleep(8000); });
    // A fixed 1.5s interval issues ~6 reads here; 1.5s/3s/6s backoff issues at most 3.
    expect(vi.mocked(api.getSequence).mock.calls.length).toBeLessThanOrEqual(3);
    view.unmount();
  }, 20000);

  it("stops polling once every run is terminal", async () => {
    const api = client();
    const board = activeBoard();
    const finished = { ...board, revision: (board.revision ?? 1) + 1, items: board.items.map((item) => ({ ...item, runs: item.runs.map((run) => ({ ...run, status: "succeeded" })) })) };
    api.getSequence = vi.fn(async () => finished);
    const view = render(<StoryboardWorkspace apiClient={api} initialStoryboard={board} />);
    await waitFor(() => expect(api.getSequence).toHaveBeenCalled(), { timeout: 3000 });
    const calls = vi.mocked(api.getSequence).mock.calls.length;
    await act(async () => { await sleep(4000); });
    expect(vi.mocked(api.getSequence).mock.calls.length).toBe(calls);
    view.unmount();
  }, 15000);
});
describe("StoryboardWorkspace deep-link load", () => {
  it("does not reload the list after the parent echoes the deep-linked board back as initialStoryboard", async () => {
    const api = client();
    let releaseList: () => void = () => undefined;
    const listGate = new Promise<void>((resolve) => { releaseList = resolve; });
    const rows = [storyboard(), storyboard("seq_other_aaaaaaaa")];
    api.listSequences = vi.fn(async () => { await listGate; return rows; });
    // Mirrors App: the selection callback is stable and the parent passes the
    // accepted board back as initialStoryboard once it matches the deep link.
    function Parent() {
      const [active, setActive] = useState<SequenceSnapshot>();
      const onSelection = useCallback((next: SequenceSnapshot | undefined) => setActive(next), []);
      return <StoryboardWorkspace apiClient={api} selectedStoryboardId="seq_other_aaaaaaaa" initialStoryboard={active?.id === "seq_other_aaaaaaaa" ? active : undefined} onStoryboardSelection={onSelection} />;
    }
    render(<Parent />);
    await waitFor(() => expect(api.getSequence).toHaveBeenCalledWith("seq_other_aaaaaaaa"));
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 50)); });
    releaseList();
    await waitFor(() => expect(screen.queryByText("Loading Storyboards…")).not.toBeInTheDocument());
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 200)); });
    expect(api.listSequences).toHaveBeenCalledTimes(1);
    expect(api.listTemplates).toHaveBeenCalledTimes(1);
    expect(api.getSequence).toHaveBeenCalledTimes(1);
    expect(screen.queryByText("Loading Storyboards…")).not.toBeInTheDocument();
  });
});
