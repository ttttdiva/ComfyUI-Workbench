import { describe, expect, it } from "vitest";
import type { SequenceItem, SequenceSnapshot } from "./api/sequenceTypes";
import {
  STORYBOARD_PLANNER_CONTRACT_VERSION,
  applyStoryboardPlannerProposal,
  compileStoryboardScene,
  markStoryboardItemHumanEdited,
  normalizeStoryboardPlannerProposal,
  validateStoryboardPlannerProposal,
} from "./storyboardPlannerTypes";

const item = (ordinal: number, patch: Partial<SequenceItem> = {}): SequenceItem => ({
  itemId: `sqi_story_${ordinal}aaaaaaaa`,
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
  runs: [],
  ...patch,
});

const snapshot = (patch: Partial<SequenceSnapshot> = {}): SequenceSnapshot => ({
  id: "seq_storyboard_planner",
  title: "Planner story",
  summary: "",
  character: { name: "Aoi", positive_prompt: "identity tags" },
  imageModelSelectionId: "imgsel_storyboard",
  status: "draft",
  commonPresets: {},
  commonOverrides: {},
  variables: { hero: { component_id: "cmp_hero", component_revision_id: "crv_hero" } },
  revision: 4,
  items: [item(1), item(2)],
  ...patch,
});

const plan = (sceneCount = 2) => ({
  proposalId: "sbp_reviewed_1",
  contractVersion: STORYBOARD_PLANNER_CONTRACT_VERSION,
  storyboardId: "seq_storyboard_planner",
  baseRevision: 4,
  requestedSceneCount: sceneCount,
  direction: "A quiet beginning with a warm final beat",
  context: { characterName: "Aoi", basePositive: "identity tags", identityComponentRefs: [{ componentId: "cmp_hero", componentRevisionId: "crv_hero" }] },
  scenes: Array.from({ length: sceneCount }, (_, index) => ({
    ordinal: index + 1,
    title: `Planned ${index + 1}`,
    description: `Planned description ${index + 1}`,
    dynamicTags: ["dynamic tag"],
    poseAction: "turning toward camera",
    expression: "soft smile",
    compositionCamera: "medium shot",
    environmentBackground: "sunlit room",
    clothingReinforcement: index === 0 ? [{ region: "upper_body", tags: ["linen shirt"] }] : [],
    negativeDelta: index === 1 ? ["text", "watermark"] : [],
  })),
});

describe("Storyboard planner typed contract", () => {
  it("validates bounded typed scenes and compiles dynamic material only", () => {
    const proposal = validateStoryboardPlannerProposal(plan());
    expect(proposal.scenes[0].clothingReinforcement).toEqual([{ region: "upper_body", tags: ["linen shirt"] }]);
    const compiled = compileStoryboardScene(proposal.scenes[0]);
    expect(compiled.visualPrompt).toContain("upper body: linen shirt");
    expect(compiled.visualPrompt).not.toContain("identity tags");
    expect(compiled.negativePrompt).toBe("");
  });

  it("rejects wrong counts and oversized fields before Apply", () => {
    expect(() => validateStoryboardPlannerProposal(plan(2), { storyboardId: "seq_storyboard_planner", sceneCount: 3 })).toThrow(/scene count/i);
    expect(() => validateStoryboardPlannerProposal({ ...plan(1), scenes: [{ ...plan(1).scenes[0], dynamicTags: ["x".repeat(161)] }] })).toThrow(/too long/i);
  });

  it("normalizes selected and ambiguous Character resolution candidates from the backend wire shape", () => {
    const proposal = normalizeStoryboardPlannerProposal({
      ...plan(1),
      character_id: "char_aoi",
      context: {
        character_id: "char_aoi",
        character_name: "Aoi",
        identity_component_refs: [{ component_id: "cmp_aoi", component_revision_id: "cmpr_aoi_1" }],
      },
      character_resolution: {
        status: "ambiguous",
        query: "Aoi",
        candidates: [
          {
            character_id: "char_aoi",
            name: "Aoi",
            canonical_tag: "aoi",
            ja_aliases: ["葵"],
            workNames: ["Work A"],
            prompt_component_refs: [{ component_id: "cmp_aoi", component_revision_id: "cmpr_aoi_1" }],
          },
          {
            characterId: "char_aoi_alt",
            name: "Aoi",
            canonicalTag: "aoi_alt",
            aliases: ["葵・別"],
            works: ["Work B"],
            identityComponentRefs: [{ componentId: "cmp_aoi_alt", componentRevisionId: "cmpr_aoi_alt_1" }],
          },
        ],
      },
    });
    expect(proposal.characterId).toBe("char_aoi");
    expect(proposal.context.characterId).toBe("char_aoi");
    expect(proposal.characterResolution).toMatchObject({ status: "ambiguous", query: "Aoi" });
    expect(proposal.characterResolution?.candidates).toEqual([
      expect.objectContaining({ characterId: "char_aoi", canonicalTag: "aoi", aliases: ["葵"], works: ["Work A"] }),
      expect.objectContaining({ characterId: "char_aoi_alt", canonicalTag: "aoi_alt", aliases: ["葵・別"], works: ["Work B"] }),
    ]);
  });

  it("keeps a missing Character proposal available for explicit review and Apply", () => {
    const proposal = normalizeStoryboardPlannerProposal({
      ...plan(1),
      character_resolution: {
        resolutionStatus: "missing",
        characterQuery: "New heroine",
        proposedCharacter: {
          characterName: "New heroine",
          canonicalTag: "new_heroine",
          positivePrompt: "new heroine, silver hair",
          negativePrompt: "text, watermark",
          globalStyle: "clean anime illustration",
        },
      },
    });
    expect(proposal.characterResolution).toMatchObject({ status: "missing", query: "New heroine" });
    expect(proposal.characterProposal).toMatchObject({
      name: "New heroine",
      canonicalTag: "new_heroine",
      positivePrompt: "new heroine, silver hair",
      negativePrompt: "text, watermark",
      globalStyle: "clean anime illustration",
    });
    expect(proposal.characterResolution?.proposedCharacter).toEqual(proposal.characterProposal);
  });

  it("rejects an ambiguous Character response without at least two selectable candidates", () => {
    expect(() => normalizeStoryboardPlannerProposal({
      ...plan(1),
      character_resolution: {
        status: "ambiguous",
        query: "Aoi",
        candidates: [{ character_id: "char_aoi", name: "Aoi" }],
      },
    })).toThrow(/at least two/i);
  });

  it("preserves existing item identities/history and reusable context on Apply", () => {
    const existing = snapshot({ items: [item(1, { runs: [{ runId: "run_history", itemId: "sqi_story_1aaaaaaaa", ordinal: 1, status: "completed", outputs: [{ outputVersionId: "out_history", runId: "run_history" }] }] }), item(2)] });
    const result = applyStoryboardPlannerProposal(existing, plan());
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.snapshot.items[0].itemId).toBe(existing.items[0].itemId);
    expect(result.snapshot.items[0].runs[0].runId).toBe("run_history");
    expect(result.snapshot.character).toEqual(existing.character);
    expect(result.snapshot.variables).toEqual(existing.variables);
    expect(result.snapshot.provenance?.storyboard_planner).toMatchObject({ proposalId: "sbp_reviewed_1", plannedItemIds: existing.items.map((entry) => entry.itemId) });
  });

  it("keeps a human-edited scene authoritative on a later replan", () => {
    const humanProvenance = markStoryboardItemHumanEdited(undefined, "sqi_story_1aaaaaaaa");
    const result = applyStoryboardPlannerProposal(snapshot({ provenance: humanProvenance }), plan());
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.preservedHumanItemIds).toEqual(["sqi_story_1aaaaaaaa"]);
    expect(result.snapshot.items[0].visualPrompt).toBe("Prompt 1");
    expect(result.snapshot.items[1].visualPrompt).toContain("turning toward camera");
  });

  it("fails closed on a stale Sequence revision", () => {
    const result = applyStoryboardPlannerProposal(snapshot({ revision: 5 }), plan());
    expect(result).toMatchObject({ ok: false, code: "stale_revision" });
  });
});
