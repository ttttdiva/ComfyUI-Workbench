import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { PromptBundleQuickSelect } from "./PromptBundleQuickSelect";
import { createFakeVariationProgramApiClient } from "./api/variationProgramClient";
import type { PromptBundle } from "./api/variationProgramTypes";
import type { ImageCommandDraft } from "./imageCommandComposer";

const available: PromptBundle = {
  id: "bundle-quiet-standing-portrait-film-v1",
  label: "静かな立ち姿・フィルム調",
  description: "E02 identity-only bundle",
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

describe("PromptBundleQuickSelect", () => {
  it("applies the approved E02 bundle with one click and does not submit", async () => {
    const user = userEvent.setup();
    const client = createFakeVariationProgramApiClient();
    client.listPromptBundles = async () => [available];
    const onApply = vi.fn();
    const createPreview = vi.spyOn(client, "createPreview");
    const submitPreview = vi.spyOn(client, "submitPreview");
    render(<PromptBundleQuickSelect apiClient={client} onApply={onApply} />);

    await user.click(await screen.findByRole("button", { name: "Apply prompt bundle 静かな立ち姿・フィルム調" }));
    await waitFor(() => expect(onApply).toHaveBeenCalledTimes(1));
    const draft = onApply.mock.calls[0][0] as ImageCommandDraft;
    expect(draft.partySize).toBe(1);
    expect(draft.directives).toHaveLength(4);
    expect(draft.directives.map((item) => `${item.roleId}:${item.slotIndex ?? "common"}`)).toEqual(["pose:common", "situation:common", "camera:common", "expression:0"]);
    expect(draft.directives.map((item) => item.component.componentRevisionId)).toEqual([
      "vpcr_a4I9ZrCLK06DuLoawDzxfT7l",
      "vpcr_HcMKUYOh7UIOmpQpYe-v1uX_",
      "vpcr_uC6YV0xx_60U46ChNLM3Ac3Y",
      "vpcr_634AQRZwxMCDNLlOEU_cqZOX",
    ]);
    expect(draft.fragments).toEqual([{ componentId: "vpc_LiEMx6rtv5oZizHYBgw_k_7P", componentRevisionId: "vpcr_8uK_JJ72uxXkATR7guEiLttm", label: "アナログフィルム", namespacePath: "builtin/snippet/quality/analog-film", componentKind: "fragment" }]);
    expect(onApply.mock.calls[0][1]).toBe(available);
    expect(createPreview).not.toHaveBeenCalled();
    expect(submitPreview).not.toHaveBeenCalled();
    expect(screen.getByRole("status")).toHaveTextContent(/静かな立ち姿・フィルム調 applied/i);
  });

  it("shows an unavailable bundle and disables its apply action", async () => {
    const client = createFakeVariationProgramApiClient();
    const unavailable: PromptBundle = { ...available, id: "bundle-unavailable", label: "Unavailable Bundle", available: false, unavailableReasons: ["component_revision_not_found"], roleOverrides: [], fragments: [] };
    client.listPromptBundles = async () => [unavailable];
    const onApply = vi.fn();
    render(<PromptBundleQuickSelect apiClient={client} onApply={onApply} />);
    const button = await screen.findByRole("button", { name: "Apply prompt bundle Unavailable Bundle" });
    expect(button).toBeDisabled();
    expect(screen.getByRole("status")).toHaveTextContent(/component_revision_not_found/i);
    expect(onApply).not.toHaveBeenCalled();
  });

  it("keeps a failed candidate from clearing or partially updating the existing draft", async () => {
    const user = userEvent.setup();
    const client = createFakeVariationProgramApiClient();
    const duplicateFragment: PromptBundle = {
      ...available,
      id: "bundle-duplicate-fragment",
      label: "Duplicate Fragment Bundle",
      fragments: [...available.fragments, { ...available.fragments[0] }],
    };
    client.listPromptBundles = async () => [duplicateFragment];
    const existingDraft = {
      partySize: 1 as const,
      directives: [{
        roleId: "camera" as const,
        component: {
          roleId: "camera" as const,
          componentId: "vpc_existing",
          componentRevisionId: "vpcr_existing",
          label: "既存",
          namespacePath: "builtin/camera/existing",
        },
      }],
      fragments: [],
    };
    let currentDraft: ImageCommandDraft = existingDraft;
    const onApply = vi.fn((draft: ImageCommandDraft) => { currentDraft = draft; });
    render(<PromptBundleQuickSelect apiClient={client} onApply={onApply} />);
    const button = await screen.findByRole("button", { name: "Apply prompt bundle Duplicate Fragment Bundle" });
    expect(button).toBeDisabled();
    expect(screen.getByRole("status")).toHaveTextContent(/invalid_bundle_projection/i);
    expect(onApply).not.toHaveBeenCalled();
    expect(currentDraft).toBe(existingDraft);
    await user.click(button);
    expect(onApply).not.toHaveBeenCalled();
  });
});
