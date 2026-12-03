import { describe, expect, it } from "vitest";
import { promptBundleToDirectComposeDraft } from "./promptBundleComposer";
import type { PromptBundle } from "./api/variationProgramTypes";

const bundle: PromptBundle = {
  id: "bundle-test",
  label: "Bundle Test",
  partySize: 2,
  available: true,
  unavailableReasons: [],
  roleOverrides: [{
    stageId: "character",
    roleId: "character",
    slotIndex: 0,
    mode: "fixed",
    fixedComponentRevisionId: "vpcr_character_v1",
    component: {
      componentId: "vpc_character",
      componentRevisionId: "vpcr_character_v1",
      revision: 1,
      componentKind: "selectable",
      roleId: "character",
      namespacePath: "builtin/character/bundle-test",
      label: "Bundle Character",
    },
  }],
  fragments: [],
};

const quietStandingFilmBundle: PromptBundle = {
  id: "bundle-quiet-standing-portrait-film-v1",
  label: "静かな立ち姿・フィルム調",
  partySize: 1,
  available: true,
  unavailableReasons: [],
  roleOverrides: [
    {
      stageId: "pose",
      roleId: "pose",
      mode: "fixed",
      fixedComponentRevisionId: "vpcr_a4I9ZrCLK06DuLoawDzxfT7l",
      component: {
        componentId: "vpc_aDjR5PwKrKfPuaUcelrt1Lg7",
        componentRevisionId: "vpcr_a4I9ZrCLK06DuLoawDzxfT7l",
        revision: 1,
        componentKind: "selectable",
        roleId: "pose",
        namespacePath: "builtin/pose/1-person/standing",
        label: "立つ",
      },
    },
    {
      stageId: "situation",
      roleId: "situation",
      mode: "fixed",
      fixedComponentRevisionId: "vpcr_HcMKUYOh7UIOmpQpYe-v1uX_",
      component: {
        componentId: "vpc_DotHKqhpC59sgInmuVN7wOO1",
        componentRevisionId: "vpcr_HcMKUYOh7UIOmpQpYe-v1uX_",
        revision: 1,
        componentKind: "selectable",
        roleId: "situation",
        namespacePath: "builtin/situation/quiet",
        label: "静かな時間",
      },
    },
    {
      stageId: "camera",
      roleId: "camera",
      mode: "fixed",
      fixedComponentRevisionId: "vpcr_uC6YV0xx_60U46ChNLM3Ac3Y",
      component: {
        componentId: "vpc_CI-0dOXpf8LMfVafxF0YcIbc",
        componentRevisionId: "vpcr_uC6YV0xx_60U46ChNLM3Ac3Y",
        revision: 1,
        componentKind: "selectable",
        roleId: "camera",
        namespacePath: "builtin/camera/portrait",
        label: "顔のアップ",
      },
    },
    {
      stageId: "expression",
      roleId: "expression",
      slotIndex: 0,
      mode: "fixed",
      fixedComponentRevisionId: "vpcr_634AQRZwxMCDNLlOEU_cqZOX",
      component: {
        componentId: "vpc_AlO0AhTFqVxB6d4DE2t8EST6",
        componentRevisionId: "vpcr_634AQRZwxMCDNLlOEU_cqZOX",
        revision: 1,
        componentKind: "selectable",
        roleId: "expression",
        namespacePath: "builtin/expression/neutral",
        label: "自然な表情",
      },
    },
  ],
  fragments: [{
    componentId: "vpc_LiEMx6rtv5oZizHYBgw_k_7P",
    componentRevisionId: "vpcr_8uK_JJ72uxXkATR7guEiLttm",
    revision: 1,
    componentKind: "fragment",
    namespacePath: "builtin/snippet/quality/analog-film",
    label: "アナログフィルム",
  }],
};

describe("promptBundleToDirectComposeDraft", () => {
  it("keeps only resolved component and revision identities", () => {
    const draft = promptBundleToDirectComposeDraft(bundle);
    expect(draft).toEqual({
      partySize: 2,
      directives: [{
        roleId: "character",
        slotIndex: 0,
        component: {
          roleId: "character",
          componentId: "vpc_character",
          componentRevisionId: "vpcr_character_v1",
          label: "Bundle Character",
          namespacePath: "builtin/character/bundle-test",
        },
      }],
      fragments: [],
    });
  });

  it("returns an empty result for an unavailable bundle", () => {
    expect(promptBundleToDirectComposeDraft({ ...bundle, available: false, unavailableReasons: ["component_not_found"], roleOverrides: [] })).toBeUndefined();
  });

  it("rejects a partially malformed available projection instead of applying a partial draft", () => {
    const malformed = {
      ...bundle,
      roleOverrides: [{ ...bundle.roleOverrides[0], roleId: "unknown-role" }],
    } as unknown as PromptBundle;
    expect(promptBundleToDirectComposeDraft(malformed)).toBeUndefined();
  });

  it("projects the approved E02 bundle into four directives and one fragment", () => {
    expect(promptBundleToDirectComposeDraft(quietStandingFilmBundle)).toEqual({
      partySize: 1,
      directives: [
        {
          roleId: "pose",
          component: {
            roleId: "pose",
            componentId: "vpc_aDjR5PwKrKfPuaUcelrt1Lg7",
            componentRevisionId: "vpcr_a4I9ZrCLK06DuLoawDzxfT7l",
            label: "立つ",
            namespacePath: "builtin/pose/1-person/standing",
          },
        },
        {
          roleId: "situation",
          component: {
            roleId: "situation",
            componentId: "vpc_DotHKqhpC59sgInmuVN7wOO1",
            componentRevisionId: "vpcr_HcMKUYOh7UIOmpQpYe-v1uX_",
            label: "静かな時間",
            namespacePath: "builtin/situation/quiet",
          },
        },
        {
          roleId: "camera",
          component: {
            roleId: "camera",
            componentId: "vpc_CI-0dOXpf8LMfVafxF0YcIbc",
            componentRevisionId: "vpcr_uC6YV0xx_60U46ChNLM3Ac3Y",
            label: "顔のアップ",
            namespacePath: "builtin/camera/portrait",
          },
        },
        {
          roleId: "expression",
          slotIndex: 0,
          component: {
            roleId: "expression",
            componentId: "vpc_AlO0AhTFqVxB6d4DE2t8EST6",
            componentRevisionId: "vpcr_634AQRZwxMCDNLlOEU_cqZOX",
            label: "自然な表情",
            namespacePath: "builtin/expression/neutral",
          },
        },
      ],
      fragments: [{
        componentId: "vpc_LiEMx6rtv5oZizHYBgw_k_7P",
        componentRevisionId: "vpcr_8uK_JJ72uxXkATR7guEiLttm",
        label: "アナログフィルム",
        namespacePath: "builtin/snippet/quality/analog-film",
        componentKind: "fragment",
      }],
    });
  });

  it("rejects a wrong fixed revision pin without applying any directive", () => {
    const wrongRevision = {
      ...quietStandingFilmBundle,
      roleOverrides: quietStandingFilmBundle.roleOverrides.map((override) => override.roleId === "camera"
        ? { ...override, fixedComponentRevisionId: "vpcr_wrong_revision" }
        : override),
    };
    expect(promptBundleToDirectComposeDraft(wrongRevision)).toBeUndefined();
  });

  it("rejects an unavailable server projection without a partial draft", () => {
    expect(promptBundleToDirectComposeDraft({
      ...quietStandingFilmBundle,
      available: false,
      unavailableReasons: ["component_not_in_project"],
      roleOverrides: [],
      fragments: [],
    })).toBeUndefined();
  });

  it("rejects a slot outside party size one", () => {
    const slotOne = {
      ...quietStandingFilmBundle,
      roleOverrides: quietStandingFilmBundle.roleOverrides.map((override) => override.roleId === "expression"
        ? { ...override, slotIndex: 1 }
        : override),
    };
    expect(promptBundleToDirectComposeDraft(slotOne)).toBeUndefined();
  });

  it("rejects duplicate role and slot even when the stage id differs", () => {
    const duplicateRoleSlot = {
      ...quietStandingFilmBundle,
      roleOverrides: [
        ...quietStandingFilmBundle.roleOverrides,
        { ...quietStandingFilmBundle.roleOverrides[3], stageId: "expression-alternate" },
      ],
    };
    expect(promptBundleToDirectComposeDraft(duplicateRoleSlot)).toBeUndefined();
  });

  it("rejects duplicate fragments instead of relying on fragment insertion behavior", () => {
    const duplicateFragment = {
      ...quietStandingFilmBundle,
      fragments: [...quietStandingFilmBundle.fragments, { ...quietStandingFilmBundle.fragments[0] }],
    };
    expect(promptBundleToDirectComposeDraft(duplicateFragment)).toBeUndefined();
  });
});
