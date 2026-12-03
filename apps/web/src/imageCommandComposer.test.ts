import { describe, expect, it } from "vitest";
import type { PromptProgramStage } from "./api/variationProgramTypes";
import {
  EMPTY_IMAGE_COMMAND_DRAFT,
  IMAGE_COMMAND_REGISTRY,
  buildDirectComposeStageOverrides,
  clearImageCommandDraft,
  clearImageCommandRole,
  findActiveSlashQuery,
  imageCommandReducer,
  normalizeImageCommandDraft,
  parseImageCommandTrigger,
  promptComponentPartySizes,
  addImageCommandFragment,
  removeImageCommandQuery,
  resolveImageCommandAlias,
  setImageCommandPartySize,
  swapImageCommandSlots,
  toImageCommandComponentRef,
  toImageCommandFragmentRef,
  upsertImageCommandDirective,
  eligibleImageCommandCandidate,
  isEligibleImageCommandCandidate,
  normalizeImageCommandCandidate,
  selectEligibleImageCommandCandidates,
  IMAGE_COMMAND_WORKBENCH_SLOTS,
  type ImageCommandCandidateProjection,
  type ImageCommandComponentRef,
  type ImageCommandDraft,
} from "./imageCommandComposer.ts";

const ref = (roleId: ImageCommandComponentRef["roleId"], id: string, partySizes?: number[]): ImageCommandComponentRef => ({
  roleId,
  componentId: `component-${id}`,
  componentRevisionId: `revision-${id}`,
  label: id,
  namespacePath: `${roleId}/default`,
  ...(partySizes ? { partySizes } : {}),
});

const stage = (roleId: string, options: Partial<PromptProgramStage> = {}): PromptProgramStage => ({
  stageId: roleId,
  roleId,
  label: roleId,
  ...options,
});

describe("Image Command slash trigger", () => {
  it("triggers at the prompt start, after whitespace, and after a newline", () => {
    expect(parseImageCommandTrigger("/party 2")?.raw).toBe("/party 2");
    expect(parseImageCommandTrigger("masterpiece /party 2")?.start).toBe(12);
    expect(parseImageCommandTrigger("masterpiece\n/party 2")?.start).toBe(12);
  });

  it.each(["https://example.com", "http://example.com", "artist/foo", "foo/bar", "C:/path", "D:/path", "/tmp/path", "/tmp\\path"])("does not trigger for path-like text %s", (text) => {
    expect(parseImageCommandTrigger(text)).toBeUndefined();
  });

  it("resolves every formal alias through the data registry", () => {
    const aliases = IMAGE_COMMAND_REGISTRY.flatMap((definition) => definition.aliases);
    aliases.forEach((alias) => expect(resolveImageCommandAlias(alias)?.aliases).toContain(alias));
    expect(resolveImageCommandAlias("/character")?.id).toBe("character");
    expect(resolveImageCommandAlias("/char")?.id).toBe("character");
    expect(resolveImageCommandAlias("/キャラ")?.id).toBe("character");
    expect(resolveImageCommandAlias("/キャラクター")?.id).toBe("character");
    expect(resolveImageCommandAlias("/人数")?.id).toBe("party");
    expect(resolveImageCommandAlias("/構図")?.id).toBe("composition");
    expect(resolveImageCommandAlias("/シチュ")?.id).toBe("situation");
  });

  it("removes only the active query range and preserves surrounding prompt bytes", () => {
    const prompt = "masterpiece, /character Alice, dramatic light";
    const trigger = parseImageCommandTrigger(prompt)!;
    expect(findActiveSlashQuery(prompt)).toEqual(trigger);
    expect(trigger.raw).toBe("/character Alice");
    expect(removeImageCommandQuery(prompt, trigger)).toBe("masterpiece, , dramatic light");
    expect(removeImageCommandQuery("before /pose", parseImageCommandTrigger("before /pose")!)).toBe("before ");
  });

  it("keeps query text until an explicit commit (Escape can therefore leave it literal)", () => {
    const prompt = "before /character Alice";
    const trigger = parseImageCommandTrigger(prompt)!;
    expect(prompt.slice(trigger.start, trigger.end)).toBe("/character Alice");
    expect(prompt).toBe("before /character Alice");
  });
});

describe("Image Command draft reducer", () => {
  it("replaces a component at the same role and slot without mutating the source", () => {
    const first = upsertImageCommandDirective(EMPTY_IMAGE_COMMAND_DRAFT, { roleId: "character", slotIndex: 0, component: ref("character", "Alice") });
    const second = upsertImageCommandDirective(first, { roleId: "character", slotIndex: 0, component: ref("character", "Bob") });
    expect(first.directives).toHaveLength(1);
    expect(first.directives[0].component.label).toBe("Alice");
    expect(second.directives).toHaveLength(1);
    expect(second.directives[0].component.label).toBe("Bob");
  });

  it("shrinks party slots and drops an incompatible selected pose", () => {
    const draft: ImageCommandDraft = {
      partySize: 3,
      directives: [
        { roleId: "pose", component: ref("pose", "two-shot", [2]) },
        { roleId: "character", slotIndex: 0, component: ref("character", "Alice") },
        { roleId: "character", slotIndex: 1, component: ref("character", "Bob") },
        { roleId: "character", slotIndex: 2, component: ref("character", "Cara") },
        { roleId: "outfit", slotIndex: 2, component: ref("outfit", "coat") },
        { roleId: "expression", slotIndex: 1, component: ref("expression", "smile") },
      ],
    };
    const next = setImageCommandPartySize(draft, 1);
    expect(next.partySize).toBe(1);
    expect(next.directives.map((item) => `${item.roleId}:${item.slotIndex ?? "common"}`)).toEqual(["character:0"]);
    expect(draft.directives).toHaveLength(6);
  });

  it("swaps only slot-aware roles and leaves common directives intact", () => {
    const draft: ImageCommandDraft = {
      partySize: 2,
      directives: [
        { roleId: "character", slotIndex: 0, component: ref("character", "Alice") },
        { roleId: "character", slotIndex: 1, component: ref("character", "Bob") },
        { roleId: "outfit", slotIndex: 0, component: ref("outfit", "dress") },
        { roleId: "expression", slotIndex: 1, component: ref("expression", "smile") },
        { roleId: "pose", component: ref("pose", "two-shot", [2]) },
        { roleId: "situation", component: ref("situation", "interruption") },
      ],
    };
    const swapped = swapImageCommandSlots(draft, 0, 1);
    expect(swapped.directives.find((item) => item.roleId === "character" && item.slotIndex === 0)?.component.label).toBe("Bob");
    expect(swapped.directives.find((item) => item.roleId === "character" && item.slotIndex === 1)?.component.label).toBe("Alice");
    expect(swapped.directives.find((item) => item.roleId === "outfit" && item.slotIndex === 1)?.component.label).toBe("dress");
    expect(swapped.directives.find((item) => item.roleId === "expression" && item.slotIndex === 0)?.component.label).toBe("smile");
    expect(swapped.directives.find((item) => item.roleId === "pose")?.component.label).toBe("two-shot");
    expect(swapped.directives.find((item) => item.roleId === "situation")?.component.label).toBe("interruption");
  });

  it("clears a role, a role slot, or all structured state", () => {
    const draft: ImageCommandDraft = {
      partySize: 2,
      directives: [
        { roleId: "character", slotIndex: 0, component: ref("character", "Alice") },
        { roleId: "character", slotIndex: 1, component: ref("character", "Bob") },
        { roleId: "pose", component: ref("pose", "standing", [1]) },
      ],
    };
    expect(clearImageCommandRole(draft, "character", 0).directives.map((item) => item.component.label)).toEqual(["Bob", "standing"]);
    expect(clearImageCommandRole(draft, "character").directives.map((item) => item.component.label)).toEqual(["standing"]);
    expect(clearImageCommandDraft(draft, "all")).toEqual(EMPTY_IMAGE_COMMAND_DRAFT);
    expect(imageCommandReducer(draft, { type: "clear", roleId: "pose" }).directives).toHaveLength(2);
  });

  it("normalizes duplicate and invalid slot directives immutably", () => {
    const draft = normalizeImageCommandDraft({
      partySize: 1,
      directives: [
        { roleId: "character", slotIndex: 0, component: ref("character", "Alice") },
        { roleId: "character", slotIndex: 0, component: ref("character", "Bob") },
        { roleId: "character", slotIndex: 2, component: ref("character", "Cara") },
      ],
    });
    expect(draft.directives).toHaveLength(1);
    expect(draft.directives[0].component.label).toBe("Bob");
  });
});

describe("Direct Compose stage overrides", () => {
  it("emits fixed exact revision IDs for selected directives and off for every other stage/slot", () => {
    const draft: ImageCommandDraft = {
      partySize: 2,
      directives: [
        { roleId: "pose", component: ref("pose", "two-shot", [2]) },
        { roleId: "character", slotIndex: 0, component: ref("character", "Alice") },
        { roleId: "character", slotIndex: 1, component: ref("character", "Bob") },
        { roleId: "situation", component: ref("situation", "interruption") },
        { roleId: "composition", component: ref("composition", "two-shot") },
      ],
    };
    const overrides = buildDirectComposeStageOverrides(draft, [
      stage("pose"),
      stage("character", { kind: "for_each_slot_select_one", repeat: "slot" }),
      stage("outfit", { repeat: "slot" }),
      stage("expression", { repeat: "slot" }),
      stage("situation"),
      stage("composition"),
      stage("background"),
      stage("camera"),
      stage("lighting"),
    ]);
    expect(overrides).toEqual([
      { stageId: "pose", mode: "fixed", fixedComponentRevisionId: "revision-two-shot" },
      { stageId: "character", slotIndex: 0, mode: "fixed", fixedComponentRevisionId: "revision-Alice" },
      { stageId: "character", slotIndex: 1, mode: "fixed", fixedComponentRevisionId: "revision-Bob" },
      { stageId: "outfit", slotIndex: 0, mode: "off" },
      { stageId: "outfit", slotIndex: 1, mode: "off" },
      { stageId: "expression", slotIndex: 0, mode: "off" },
      { stageId: "expression", slotIndex: 1, mode: "off" },
      { stageId: "situation", mode: "fixed", fixedComponentRevisionId: "revision-interruption" },
      { stageId: "composition", mode: "fixed", fixedComponentRevisionId: "revision-two-shot" },
      { stageId: "background", mode: "off" },
      { stageId: "camera", mode: "off" },
      { stageId: "lighting", mode: "off" },
    ]);
    expect(overrides.some((item) => item.mode === "random")).toBe(false);
  });
});

describe("Public component projection", () => {
  it("normalizes pose party metadata and snapshots only stable identity", () => {
    const component = {
      componentId: "pose-component",
      componentKind: "selectable" as const,
      roleId: "pose",
      namespacePath: "poses/two",
      status: "active" as const,
      latestRevisionId: "pose-revision-7",
      latestRevision: {
        componentRevisionId: "pose-revision-7",
        componentId: "pose-component",
        revision: 7,
        label: "Two shot",
        templateSource: "should not be copied",
        positiveSegments: [],
        negativeTemplateSource: "",
        parameters: {},
        exports: {},
        compatibility: { provides: [], requiresAll: [], requiresAny: [], excludes: [] },
        metadata: { party_size: 2 },
        baseWeight: 1,
        qualityScore: 1,
        checksum: "checksum",
        immutable: true as const,
        createdAt: "2026-01-01T00:00:00Z",
      },
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    };
    expect(promptComponentPartySizes(component)).toEqual([2]);
    expect(toImageCommandComponentRef(component)?.componentRevisionId).toBe("pose-revision-7");
    expect(toImageCommandComponentRef(component)).not.toHaveProperty("templateSource");
  });

  it("registers human-readable preset and snippet commands", () => {
    expect(resolveImageCommandAlias("/preset")?.id).toBe("preset");
    expect(resolveImageCommandAlias("/プリセット")?.id).toBe("preset");
    expect(resolveImageCommandAlias("/snippet")?.id).toBe("snippet");
    expect(resolveImageCommandAlias("/fragment")?.id).toBe("snippet");
    expect(resolveImageCommandAlias("/スニペット")?.id).toBe("snippet");
    for (const id of ["preset", "snippet"] as const) {
      const definition = IMAGE_COMMAND_REGISTRY.find((item) => item.id === id);
      expect(definition?.description).toBeTruthy();
      expect(definition?.category).toBeTruthy();
    }
  });

  it("keeps fragment identity and insertion order without template expansion", () => {
    const fragment = {
      componentId: "fragment-1",
      componentKind: "fragment" as const,
      namespacePath: "snippets/test",
      status: "active" as const,
      latestRevisionId: "fragment-revision-2",
      latestRevision: {
        componentRevisionId: "fragment-revision-2",
        componentId: "fragment-1",
        revision: 2,
        label: "Warm light",
        templateSource: "should stay server-owned",
        positiveSegments: [],
        negativeTemplateSource: "",
        parameters: {},
        exports: {},
        compatibility: { provides: [], requiresAll: [], requiresAny: [], excludes: [] },
        metadata: {},
        baseWeight: 1,
        qualityScore: 1,
        checksum: "checksum",
        immutable: true as const,
        createdAt: "2026-01-01T00:00:00Z",
      },
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    };
    const ref = toImageCommandFragmentRef(fragment);
    expect(ref).toMatchObject({ componentId: "fragment-1", componentRevisionId: "fragment-revision-2", label: "Warm light", namespacePath: "snippets/test", componentKind: "fragment" });
    expect(ref).not.toHaveProperty("templateSource");
    const draft = addImageCommandFragment(addImageCommandFragment(EMPTY_IMAGE_COMMAND_DRAFT, ref!), ref!);
    expect(draft.fragments?.map((item) => item.componentRevisionId)).toEqual(["fragment-revision-2", "fragment-revision-2"]);
  });
});

describe("Shared image command candidate eligibility", () => {
  const projection = (overrides: Partial<ImageCommandCandidateProjection>): ImageCommandCandidateProjection => ({
    componentId: "vpc_pose_two",
    componentRevisionId: "vpcr_pose_two_r3",
    label: "Two people standing",
    namespacePath: "poses/portrait/two_person",
    componentKind: "selectable",
    roleId: "pose",
    status: "active",
    partySizes: [2],
    ...overrides,
  });

  it("keeps component and revision identity through normalize", () => {
    const candidate = normalizeImageCommandCandidate(projection({}));
    expect(candidate).toMatchObject({ componentId: "vpc_pose_two", componentRevisionId: "vpcr_pose_two_r3", label: "Two people standing", roleId: "pose" });
  });

  it("rejects archived, wrong kind, wrong role, and incompatible pose party size", () => {
    const eligibility = { componentKind: "selectable" as const, roleId: "pose" as const, partySize: 1 };
    expect(isEligibleImageCommandCandidate(projection({}), eligibility)).toBe(false);
    expect(isEligibleImageCommandCandidate(projection({ partySizes: [1] }), eligibility)).toBe(true);
    expect(eligibleImageCommandCandidate(projection({ status: "archived", partySizes: [1] }), eligibility)).toBeUndefined();
    expect(eligibleImageCommandCandidate(projection({ componentKind: "fragment", partySizes: [1] }), eligibility)).toBeUndefined();
    expect(eligibleImageCommandCandidate(projection({ roleId: "character", partySizes: [1] }), eligibility)).toBeUndefined();
  });

  it("selects only eligible identities for both Slash and visual picker sources", () => {
    const values = [
      projection({ componentId: "vpc_pose_one", componentRevisionId: "vpcr_pose_one_r1", label: "One person standing", partySizes: [1] }),
      projection({}),
      projection({ componentId: "vpc_pose_archived", componentRevisionId: "vpcr_pose_archived_r1", label: "Archived pose", status: "archived", partySizes: [1] }),
      projection({ componentId: "vpc_char", componentRevisionId: "vpcr_char_r1", label: "Alice", roleId: "character", partySizes: undefined }),
    ];
    const selected = selectEligibleImageCommandCandidates(values, { componentKind: "selectable", roleId: "pose", partySize: 1 });
    expect(selected).toEqual([expect.objectContaining({ componentId: "vpc_pose_one", componentRevisionId: "vpcr_pose_one_r1" })]);
    expect(IMAGE_COMMAND_WORKBENCH_SLOTS).toEqual(["character", "pose", "outfit", "expression", "situation", "composition", "background", "camera", "lighting", "snippet"]);
  });

  it("surfaces high qualityScore candidates before alphabetical order", () => {
    const selected = selectEligibleImageCommandCandidates([
      projection({ componentId: "vpc_alpha", componentRevisionId: "vpcr_alpha", label: "Alpha pose", partySizes: [1], qualityScore: 0.2 }),
      projection({ componentId: "vpc_habitual", componentRevisionId: "vpcr_habitual", label: "Pinned pose", partySizes: [1], qualityScore: 1 }),
    ], { componentKind: "selectable", roleId: "pose", partySize: 1 });
    expect(selected.map((item) => item.componentId)).toEqual(["vpc_habitual", "vpc_alpha"]);
  });
});
