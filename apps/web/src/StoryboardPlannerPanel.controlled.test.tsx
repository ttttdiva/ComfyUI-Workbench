import { useState } from "react";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import {
  type StoryboardCharacterCandidate,
  type StoryboardPlannerProposal,
  type StoryboardPlannerClient,
  type StoryboardPlannerProviderOption,
} from "./api/storyboardPlannerTypes";
import { StoryboardPlannerPanel, type ControlledStoryboardPlannerPanelProps } from "./StoryboardPlannerPanel";

const providers: StoryboardPlannerProviderOption[] = [{
  providerId: "provider-test",
  label: "Test Assistant",
  models: [{ modelId: "model-test", label: "Test model" }],
}];

const createProposal = (overrides: Partial<StoryboardPlannerProposal> = {}): StoryboardPlannerProposal => ({
  proposalId: "proposal-test",
  proposalChecksum: "a".repeat(64),
  contractVersion: "storyboard-planner.v1",
  storyboardId: "seq_storyboard_test",
  baseRevision: 4,
  requestedSceneCount: 1,
  direction: "A quiet arrival with visual continuity",
  context: { identityComponentRefs: [] },
  scenes: [{
    itemId: "sqi_scene_test_1",
    ordinal: 1,
    title: "Arrival",
    description: "The character arrives at the station.",
    dynamicTags: ["station", "arrival"],
    poseAction: "steps off the train",
    expression: "quietly hopeful",
    compositionCamera: "medium wide shot",
    environmentBackground: "rainy station platform",
    clothingReinforcement: [],
    negativeDelta: ["no duplicate limbs"],
  }],
  ...overrides,
});

function ControlledHarness({
  initialProposal = null,
  onPlan = vi.fn(),
  onCancel = vi.fn(),
  onApply = vi.fn(),
}: {
  initialProposal?: StoryboardPlannerProposal | null;
  onPlan?: ControlledStoryboardPlannerPanelProps["onPlan"];
  onCancel?: ControlledStoryboardPlannerPanelProps["onCancel"];
  onApply?: ControlledStoryboardPlannerPanelProps["onApply"];
}) {
  const [direction, setDirection] = useState("A quiet arrival with visual continuity");
  const [sceneCount, setSceneCount] = useState<number | "">(1);
  const [proposal, setProposal] = useState<StoryboardPlannerProposal | null>(initialProposal);
  const [assistantSelection, setAssistantSelection] = useState({ providerId: "provider-test", modelId: "model-test" });
  return <StoryboardPlannerPanel
    assistantProviders={providers}
    assistantSelection={assistantSelection}
    onAssistantSelectionChange={setAssistantSelection}
    direction={direction}
    onDirectionChange={setDirection}
    requestedSceneCount={sceneCount}
    onRequestedSceneCountChange={setSceneCount}
    proposal={proposal}
    onProposalChange={setProposal}
    onPlan={onPlan}
    onCancel={onCancel}
    onApply={onApply}
    applyIdempotencyKey="apply-key-test"
  />;
}

function directProps(overrides: Partial<ControlledStoryboardPlannerPanelProps> = {}): ControlledStoryboardPlannerPanelProps {
  return {
    assistantProviders: providers,
    assistantSelection: { providerId: "provider-test", modelId: "model-test" },
    onAssistantSelectionChange: vi.fn(),
    direction: "A quiet arrival with visual continuity",
    onDirectionChange: vi.fn(),
    requestedSceneCount: 1,
    onRequestedSceneCountChange: vi.fn(),
    proposal: null,
    onProposalChange: vi.fn(),
    onPlan: vi.fn(),
    onCancel: vi.fn(),
    onApply: vi.fn(),
    ...overrides,
  };
}

describe("StoryboardPlannerPanel controlled surface", () => {
  it("sends a typed plan request and keeps planning callback-only", async () => {
    const user = userEvent.setup();
    const onPlan = vi.fn();
    render(<StoryboardPlannerPanel {...directProps({ onPlan })} />);
    await user.click(screen.getByRole("button", { name: "Plan scenes with Assistant" }));
    expect(onPlan).toHaveBeenCalledWith({
      direction: "A quiet arrival with visual continuity",
      requestedSceneCount: 1,
      providerId: "provider-test",
      modelId: "model-test",
    });
  });

  it("does not render an editor or Apply action for empty or malformed proposals", () => {
    const { rerender } = render(<StoryboardPlannerPanel {...directProps({ proposal: null })} />);
    expect(screen.getByText("No proposal yet")).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Assistant scene proposal" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Apply to Sequence" })).not.toBeInTheDocument();

    rerender(<StoryboardPlannerPanel {...directProps({ proposal: {} as StoryboardPlannerProposal })} />);
    expect(screen.getByText("Proposal unavailable for review.")).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Assistant scene proposal" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Apply to Sequence" })).not.toBeInTheDocument();
  });

  it("reviews human edits and retains explicit edited fields", async () => {
    const user = userEvent.setup();
    render(<ControlledHarness initialProposal={createProposal()} />);
    const title = screen.getByRole("textbox", { name: "Scene 1 title" });
    await user.clear(title);
    await user.type(title, "Edited arrival");
    const tags = screen.getByRole("textbox", { name: "Scene 1 dynamic scene tags" });
    await user.clear(tags);
    await user.type(tags, "station, wet pavement");
    expect(title).toHaveValue("Edited arrival");
    expect(tags).toHaveValue("station, wet pavement");
    expect(screen.getByText("Edited")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Apply to Sequence" })).toBeEnabled();
  });

  it("reviews a proposed Character identity before Apply", () => {
    const proposedCharacter = {
      name: "New heroine",
      aliases: ["heroine"],
      canonicalTag: "new_heroine",
      positivePrompt: "new heroine, silver hair",
      negativePrompt: "text, watermark",
      globalStyle: "clean illustration",
    };
    render(<StoryboardPlannerPanel {...directProps({ proposal: createProposal({ characterResolution: { status: "missing", query: "New heroine", candidates: [], proposedCharacter }, characterProposal: proposedCharacter }) })} />);
    expect(screen.getByRole("region", { name: "Character resolution" })).toBeInTheDocument();
    expect(screen.getByText("Proposed Character: New heroine")).toBeInTheDocument();
    expect(screen.getByText("Positive identity: new heroine, silver hair")).toBeInTheDocument();
  });

  it("shows ambiguous Character candidates and retries planning with the selected id", async () => {
    const user = userEvent.setup();
    const candidates: StoryboardCharacterCandidate[] = [
      { characterId: "char_aoi", name: "Aoi", canonicalTag: "aoi", aliases: [], works: ["Work A"], identityComponentRefs: [] },
      { characterId: "char_aoi_alt", name: "Aoi", canonicalTag: "aoi_alt", aliases: ["葵・別"], works: ["Work B"], identityComponentRefs: [] },
    ];
    const planScenes = vi.fn(async (input: Parameters<StoryboardPlannerClient["planScenes"]>[0]) => {
      if (planScenes.mock.calls.length === 1) {
        throw Object.assign(new Error("Choose a Character"), { characterCandidates: candidates, characterQuery: "Aoi" });
      }
      return createProposal({
        characterId: input.characterId,
        characterResolution: { status: "selected", query: input.characterQuery ?? "Aoi", characterId: input.characterId, candidates: [candidates[1]] },
      });
    });
    const plannerClient: StoryboardPlannerClient = { planScenes };
    render(<StoryboardPlannerPanel
      storyboardId="seq_storyboard_test"
      baseRevision={4}
      context={{ identityComponentRefs: [] }}
      plannerClient={plannerClient}
      onApply={vi.fn()}
      onCancel={vi.fn()}
      initialDirection="Aoi arrives"
      initialSceneCount={1}
    />);
    await user.click(screen.getByRole("button", { name: "Plan scenes" }));
    await screen.findByRole("region", { name: "Character resolution" });
    const candidate = screen.getByRole("combobox", { name: "Character candidate" });
    await user.selectOptions(candidate, "char_aoi_alt");
    await user.click(screen.getByRole("button", { name: "Plan with selected Character" }));
    await waitFor(() => expect(planScenes).toHaveBeenCalledTimes(2));
    expect(planScenes).toHaveBeenLastCalledWith(expect.objectContaining({ characterId: "char_aoi_alt", characterQuery: "Aoi" }));
    expect(screen.getByText("selected")).toBeInTheDocument();
  });

  it("shows zero reinforcement separately from region-specific clothing entries", () => {
    const zero = render(<StoryboardPlannerPanel {...directProps({ proposal: createProposal() })} />);
    expect(screen.getByText("No clothing reinforcement requested for this scene.")).toBeInTheDocument();
    expect(screen.queryByRole("textbox", { name: /clothing reinforcement region/i })).not.toBeInTheDocument();
    zero.unmount();

    render(<StoryboardPlannerPanel {...directProps({ proposal: createProposal({ scenes: [{ ...createProposal().scenes[0], clothingReinforcement: [{ region: "upper body", tags: ["blue jacket"] }] }] }) })} />);
    expect(screen.getByRole("textbox", { name: "Scene 1 clothing reinforcement region 1" })).toHaveValue("upper body");
    expect(screen.getByRole("textbox", { name: "Scene 1 clothing reinforcement tags 1" })).toHaveValue("blue jacket");
  });

  it("calls Cancel without an Apply or Sequence mutation", async () => {
    const user = userEvent.setup();
    const onCancel = vi.fn();
      const onApply = vi.fn();
    render(<StoryboardPlannerPanel {...directProps({ proposal: createProposal(), onCancel, onApply })} />);
    await user.click(screen.getAllByRole("button", { name: "Cancel" })[0]);
    expect(onCancel).toHaveBeenCalledTimes(1);
    expect(onApply).not.toHaveBeenCalled();
  });

  it("keeps Cancel available while planning so the host can abort its request", async () => {
    const user = userEvent.setup();
    const onCancel = vi.fn();
    render(<StoryboardPlannerPanel {...directProps({ planning: true, onCancel })} />);
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(onCancel).toHaveBeenCalledTimes(1);
  });

  it("passes edited proposal and revision/checksum/idempotency fences to Apply", async () => {
    const user = userEvent.setup();
    const onApply = vi.fn();
    render(<ControlledHarness initialProposal={createProposal()} onApply={onApply} />);
    const negative = screen.getByRole("textbox", { name: "Scene 1 negative delta" });
    await user.clear(negative);
    await user.type(negative, "avoid-duplicate-hands");
    await user.click(screen.getByRole("button", { name: "Apply to Sequence" }));
      expect(onApply).toHaveBeenCalledWith(expect.objectContaining({
        proposalId: "proposal-test",
      baseRevision: 4,
      revision: 4,
      expectedProposalChecksum: "a".repeat(64),
      operationIdempotencyKey: "apply-key-test",
        proposal: expect.objectContaining({
          scenes: [expect.objectContaining({
          negativeDelta: ["avoid-duplicate-hands"],
          editedFields: expect.arrayContaining(["negativeDelta"]),
        })],
      }),
    }));
  });
});
