import type { CSSProperties, ReactNode } from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { CanvasNode } from "../api/canvasTypes";

vi.mock("@xyflow/react", () => {
  function NodeToolbar({ children, isVisible, className, style }: { children?: ReactNode; isVisible?: boolean; className?: string; style?: CSSProperties }) {
    if (!isVisible) return null;
    return <div data-testid="node-toolbar" className={className} style={style}>{children}</div>;
  }
  return { NodeToolbar, Position: { Top: "top" }, useViewport: () => ({ x: 0, y: 0, zoom: 1 }) };
});

import {
  CanvasSelectionToolbar,
  getCanvasSelectionToolbarCapabilities,
  type CanvasSelectionToolbarAction,
} from "./CanvasSelectionToolbar";

function node(overrides: Partial<CanvasNode> = {}): CanvasNode {
  return {
    nodeId: "cvn_toolbar",
    kind: "image",
    title: "Key image",
    instruction: "Choose the look",
    status: "ready",
    candidates: [],
    currentOutput: {
      bindingId: "cvb_toolbar",
      sourceType: "asset",
      sourceId: "ast_toolbar_source",
      assetId: "ast_toolbar_source",
      sourceChecksum: "a".repeat(64),
      label: "Adopted image",
    },
    staleInputs: [],
    ...overrides,
  };
}

describe("CanvasSelectionToolbar", () => {
  it("derives single selection capabilities without constructing a semantic action", () => {
    const capabilities = getCanvasSelectionToolbarCapabilities([node()]);

    expect(capabilities.selectionMode).toBe("single");
    expect(capabilities.isMultiSelect).toBe(false);
    expect(capabilities.candidateOnly).toBe(false);
    expect(capabilities.actions.edit).toEqual({ enabled: true });
    expect(capabilities.actions["image-tools"]).toEqual({ enabled: true });
    expect(capabilities.actions["create-video"]).toEqual({ enabled: true });
    expect(capabilities.history).toEqual({ enabled: true });
    expect(capabilities.more).toEqual({ enabled: true });
  });

  it("fails closed for single-node actions in a multi-selection and keeps the aggregate reference action", () => {
    const capabilities = getCanvasSelectionToolbarCapabilities([node(), node({ nodeId: "cvn_toolbar_two" })]);

    expect(capabilities.selectionMode).toBe("multiple");
    expect(capabilities.isMultiSelect).toBe(true);
    expect(capabilities.actions.edit).toEqual({ enabled: false, reason: "Select one node for Edit or Variation." });
    expect(capabilities.actions["image-tools"]).toEqual({ enabled: false, reason: "Select one image node for Image Tools." });
    expect(capabilities.actions.variation).toEqual({ enabled: false, reason: "Select one node for Edit or Variation." });
    expect(capabilities.actions["create-video"]).toEqual({ enabled: false, reason: "Create video is available for one node at a time." });
    expect(capabilities.actions["open-in-create"]).toEqual({ enabled: false, reason: "Open in Create is available for one node at a time." });
    expect(capabilities.actions["add-to-storyboard"]).toEqual({ enabled: false, reason: "Select one node for Add to Storyboard." });
    expect(capabilities.actions["use-as-reference"]).toEqual({ enabled: true });
  });

  it("explains candidate-only, read-only, archived, and missing-handler states", () => {
    const candidateOnly = node({
      currentOutput: null,
      candidates: [{ bindingId: "cvb_candidate", sourceType: "output_version", sourceId: "outv_candidate", label: "Candidate" }],
      status: "review",
    });
    const candidateCapabilities = getCanvasSelectionToolbarCapabilities([candidateOnly]);
    expect(candidateCapabilities.candidateOnly).toBe(true);
    expect(candidateCapabilities.actions["create-video"]).toEqual({ enabled: false, reason: "Candidate only · not adopted — adopt the candidate before using actions that require an adopted output." });
    expect(candidateCapabilities.disabledReasons).toContain("Candidate only · not adopted — adopt the candidate before using actions that require an adopted output.");

    const readOnly = getCanvasSelectionToolbarCapabilities([node()], { readOnly: true });
    expect(readOnly.actions.edit).toEqual({ enabled: false, reason: "Read-only Canvas — editing and generation actions are disabled." });
    expect(readOnly.history.enabled).toBe(true);

    const archived = getCanvasSelectionToolbarCapabilities([node()], { archived: true });
    expect(archived.actions.edit).toEqual({ enabled: false, reason: "Archived Canvas — restore it before using editing or generation actions." });

    const noHandler = getCanvasSelectionToolbarCapabilities([node()], { hasActionHandler: false, hasHistoryHandler: false, hasMoreHandler: false });
    expect(noHandler.actions.edit.reason).toBe("No action handler is available for this selection.");
    expect(noHandler.history.reason).toBe("History is unavailable in this workspace.");
    expect(noHandler.more.reason).toBe("More actions are unavailable in this workspace.");
  });

  it("renders an accessible NodeToolbar and routes only presentation callbacks", () => {
    const onAction = vi.fn<(action: CanvasSelectionToolbarAction) => void>();
    const onOpenHistory = vi.fn();
    const onMore = vi.fn();
    render(<CanvasSelectionToolbar selectedNodes={[node()]} selectedProjectedNodeIds={["projected-cvn-toolbar"]} onAction={onAction} onOpenHistory={onOpenHistory} onMore={onMore} />);

    const toolbar = screen.getByRole("toolbar", { name: "Canvas selection actions" });
    expect(toolbar).toHaveAttribute("data-selection-mode", "single");
    expect(toolbar).toHaveAttribute("data-candidate-only", "false");
    const labels = ["Edit", "Variation", "Create video", "Use as reference", "Open in Create", "Add to Storyboard", "History", "More"];
    labels.forEach((label) => expect(screen.getByRole("button", { name: label })).toBeEnabled());
    screen.getByRole("button", { name: "Edit" }).click();
    screen.getByRole("button", { name: "Variation" }).click();
    screen.getByRole("button", { name: "Create video" }).click();
    screen.getByRole("button", { name: "Use as reference" }).click();
    screen.getByRole("button", { name: "Open in Create" }).click();
    screen.getByRole("button", { name: "Add to Storyboard" }).click();
    screen.getByRole("button", { name: "History" }).click();
    screen.getByRole("button", { name: "More" }).click();
    expect(onAction.mock.calls.map(([action]) => action)).toEqual([
      "edit",
      "variation",
      "create-video",
      "use-as-reference",
      "open-in-create",
      "add-to-storyboard",
    ]);
    expect(onOpenHistory).toHaveBeenCalledTimes(1);
    expect(onMore).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("node-toolbar")).toHaveAttribute("class", "canvas-selection-node-toolbar");
    expect(screen.getAllByRole("button")).toHaveLength(8);
    screen.getAllByRole("button").forEach((button) => expect(button).toHaveStyle({ minHeight: "44px" }));
  });

  it("exposes the image branch Mask / Inpaint action only when requested by Primary", () => {
    const onAction = vi.fn<(action: CanvasSelectionToolbarAction) => void>();
    render(<CanvasSelectionToolbar selectedNodes={[node()]} selectedProjectedNodeIds={["projected-cvn-toolbar"]} showImageBranchActions onAction={onAction} />);

    const inpaint = screen.getByRole("button", { name: "Mask / Inpaint" });
    const imageTools = screen.getByRole("button", { name: "Image Tools" });
    expect(inpaint).toBeEnabled();
    expect(imageTools).toBeEnabled();
    inpaint.click();
    imageTools.click();
    expect(onAction).toHaveBeenCalledWith("inpaint");
    expect(onAction).toHaveBeenCalledWith("image-tools");
    expect(getCanvasSelectionToolbarCapabilities([node()]).actions.inpaint).toEqual({ enabled: true });
    expect(getCanvasSelectionToolbarCapabilities([node()]).actions["image-tools"]).toEqual({ enabled: true });
  });

  it("keeps disabled reasons visible and supports arrow-key focus movement", () => {
    render(<CanvasSelectionToolbar selectedNodes={[node()]} selectedProjectedNodeIds={["projected-cvn-toolbar"]} archived onOpenHistory={vi.fn()} onMore={vi.fn()} />);

    const toolbar = screen.getByRole("toolbar");
    expect(screen.getByRole("status")).toHaveTextContent(/Archived Canvas/);
    expect(screen.getByRole("button", { name: "Edit" })).toBeDisabled();
    const history = screen.getByRole("button", { name: "History" });
    history.focus();
    fireEvent.keyDown(toolbar, { key: "ArrowRight" });
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "More" }));
  });

  it("does not render a toolbar when no projected node is supplied", () => {
    render(<CanvasSelectionToolbar selectedNodes={[]} onAction={vi.fn()} />);
    expect(screen.queryByRole("toolbar")).not.toBeInTheDocument();
  });
});
