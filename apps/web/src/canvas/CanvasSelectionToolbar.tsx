import { StudioIcon, type StudioIconName } from "../StudioIcon";
import { NodeToolbar, Position, useViewport } from "@xyflow/react";
import type { CSSProperties, KeyboardEvent as ReactKeyboardEvent } from "react";
import { useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Button } from "../StudioPrimitives";
import type { CanvasNode, CanvasPresentation } from "../api/canvasTypes";

/**
 * Actions exposed by the selection toolbar are intentionally presentation
 * events.  The Canvas workspace decides how (or whether) an event maps to a
 * semantic action; this component never constructs or submits one itself.
 */
export type CanvasSelectionToolbarAction =
  | "inpaint"
  | "edit"
  | "image-tools"
  | "variation"
  | "create-video"
  | "use-as-reference"
  | "open-in-create"
  | "add-to-storyboard";

export type CanvasSelectionMode = "none" | "single" | "multiple";

export interface CanvasSelectionToolbarActionCapability {
  enabled: boolean;
  reason?: string;
}

export interface CanvasSelectionToolbarCapabilities {
  presentation: CanvasPresentation;
  /** No selection, one selected node, or an aggregate selection. */
  selectionMode: CanvasSelectionMode;
  /** Convenience flag for callers rendering aggregate actions. */
  isMultiSelect: boolean;
  /** At least one selected node has a candidate but no adopted output. */
  candidateOnly: boolean;
  /** Mutating actions are blocked by the parent workspace. */
  readOnly: boolean;
  /** Mutating actions are blocked because the Canvas is archived. */
  archived: boolean;
  /** The whole toolbar is temporarily unavailable (for example while busy). */
  disabled: boolean;
  /** Semantic selection actions with an explicit reason. */
  actions: Record<CanvasSelectionToolbarAction, CanvasSelectionToolbarActionCapability>;
  history: CanvasSelectionToolbarActionCapability;
  more: CanvasSelectionToolbarActionCapability;
  /** Reasons are rendered visibly by CanvasSelectionToolbar. */
  disabledReasons: string[];
  /** Top-level aliases make the pure helper convenient for consumers. */
  canInpaint: boolean;
  canEdit: boolean;
  canImageTools: boolean;
  canVariation: boolean;
  canCreateVideo: boolean;
  canUseAsReference: boolean;
  canOpenInCreate: boolean;
  canAddToStoryboard: boolean;
  canOpenHistory: boolean;
  canMore: boolean;
}

export interface CanvasSelectionToolbarCapabilityOptions {
  presentation?: CanvasPresentation;
  readOnly?: boolean;
  archived?: boolean;
  disabled?: boolean;
  /** Optional caller-provided reason for a temporary disabled state. */
  disabledReason?: string;
  /** Whether each presentation callback is available. */
  hasActionHandler?: boolean;
  hasHistoryHandler?: boolean;
  hasMoreHandler?: boolean;
  /** Parent-owned capability gates for services outside Canvas. */
  actionOverrides?: Partial<Record<CanvasSelectionToolbarAction, CanvasSelectionToolbarActionCapability>>;
}

const ACTION_KEYS: readonly CanvasSelectionToolbarAction[] = [
  "inpaint",
  "edit",
  "image-tools",
  "variation",
  "create-video",
  "use-as-reference",
  "open-in-create",
  "add-to-storyboard",
];

const ACTION_LABELS: Record<CanvasSelectionToolbarAction, string> = {
  inpaint: "Mask / Inpaint",
  edit: "Edit",
  "image-tools": "Image Tools",
  variation: "Variation",
  "create-video": "Create video",
  "use-as-reference": "Use as reference",
  "open-in-create": "Open in Create",
  "add-to-storyboard": "Add to Storyboard",
};

const MULTI_ACTION_LABELS: Partial<Record<CanvasSelectionToolbarAction, string>> = {
  inpaint: "Inpaint selection",
  edit: "Edit selection",
  "image-tools": "Image Tools for selection",
  variation: "Variation for selection",
  "create-video": "Create video from selection",
  "use-as-reference": "Use selection as reference",
  "open-in-create": "Open selection in Create",
  "add-to-storyboard": "Add selection to Storyboard",
};

const REQUIRES_ADOPTED_OUTPUT = new Set<CanvasSelectionToolbarAction>([
  "inpaint",
  "image-tools",
  "variation",
  "create-video",
  "use-as-reference",
  "open-in-create",
  "add-to-storyboard",
]);
const CANONICAL_ID = /^[a-z][a-z0-9]{1,15}_[A-Za-z0-9_-]{8,160}$/;
const CANONICAL_CHECKSUM = /^[0-9a-f]{64}$/;

/** A toolbar action may consume only an adopted, server-resolvable source. */
export function hasCanonicalCanvasOutput(node: CanvasNode): boolean {
  const binding = node.currentOutput;
  if (!binding || !CANONICAL_CHECKSUM.test(binding.sourceChecksum ?? "")) return false;
  if (binding.sourceType === "asset") {
    const assetId = binding.assetId ?? binding.sourceId;
    return CANONICAL_ID.test(assetId) && assetId.startsWith("ast_");
  }
  if (binding.sourceType === "output_version") {
    const outputVersionId = binding.outputVersionId ?? binding.sourceId;
    return CANONICAL_ID.test(outputVersionId) && outputVersionId.startsWith("outv_");
  }
  return false;
}

function capability(enabled: boolean, reason?: string): CanvasSelectionToolbarActionCapability {
  return enabled ? { enabled: true } : { enabled: false, reason: reason ?? "This action is unavailable for the current selection." };
}

function uniqueReasons(capabilities: Record<CanvasSelectionToolbarAction, CanvasSelectionToolbarActionCapability>): string[] {
  return Array.from(new Set(Object.values(capabilities).map((item) => item.reason).filter((reason): reason is string => Boolean(reason))));
}

/**
 * Derive toolbar capabilities without touching the API or mutating a node.
 *
 * The helper only uses durable Canvas fields already present on CanvasNode.
 * It deliberately fails closed for candidate-only output and for multi-node
 * actions that would otherwise imply a single-node edit/variation operation.
 */
export function getCanvasSelectionToolbarCapabilities(
  selectedNodes: readonly CanvasNode[],
  options: CanvasSelectionToolbarCapabilityOptions = {},
): CanvasSelectionToolbarCapabilities {
  const selectionMode: CanvasSelectionMode = selectedNodes.length === 0 ? "none" : selectedNodes.length === 1 ? "single" : "multiple";
  const presentation = options.presentation ?? "primary";
  const isMultiSelect = selectionMode === "multiple";
  const candidateOnly = selectedNodes.some((node) => !node.currentOutput && (node.candidates?.length ?? 0) > 0);
  const readOnly = options.readOnly === true;
  const archived = options.archived === true;
  const disabled = options.disabled === true;
  const hasActionHandler = options.hasActionHandler !== false;
  const hasHistoryHandler = options.hasHistoryHandler !== false;
  const hasMoreHandler = options.hasMoreHandler !== false;
  const noSelectionReason = selectionMode === "none" ? "Select a Canvas node to use these actions." : undefined;
  const workspaceReason = archived
    ? "Archived Canvas — restore it before using editing or generation actions."
    : readOnly
      ? "Read-only Canvas — editing and generation actions are disabled."
      : disabled
        ? options.disabledReason ?? "Actions are temporarily disabled while the Canvas is busy."
        : undefined;
  const candidateReason = candidateOnly
    ? "Candidate only · not adopted — adopt the candidate before using actions that require an adopted output."
    : undefined;
  const actionUnavailableReason = !hasActionHandler ? "No action handler is available for this selection." : undefined;
  const baseMutationEnabled = selectedNodes.length > 0 && !readOnly && !archived && !disabled && hasActionHandler;
  const actions = {} as Record<CanvasSelectionToolbarAction, CanvasSelectionToolbarActionCapability>;

  ACTION_KEYS.forEach((action) => {
    let reason: string | undefined;
    let enabled = baseMutationEnabled;
    if (noSelectionReason) {
      enabled = false;
      reason = noSelectionReason;
    } else if (workspaceReason) {
      enabled = false;
      reason = workspaceReason;
    } else if (actionUnavailableReason) {
      enabled = false;
      reason = actionUnavailableReason;
    } else if (isMultiSelect && (action === "inpaint" || action === "edit" || action === "image-tools" || action === "variation" || action === "create-video" || action === "open-in-create" || action === "add-to-storyboard")) {
      // These events are defined for one semantic node.  Aggregate actions
      // remain available below without inventing a new Canvas action type.
      enabled = false;
      reason = action === "add-to-storyboard" ? "Select one node for Add to Storyboard." : action === "create-video" ? "Create video is available for one node at a time." : action === "open-in-create" ? "Open in Create is available for one node at a time." : action === "inpaint" ? "Select one node for Inpaint." : action === "image-tools" ? "Select one image node for Image Tools." : "Select one node for Edit or Variation.";
    } else if (candidateOnly && REQUIRES_ADOPTED_OUTPUT.has(action)) {
      enabled = false;
      reason = candidateReason;
    } else if (REQUIRES_ADOPTED_OUTPUT.has(action) && !selectedNodes.every(hasCanonicalCanvasOutput)) {
      enabled = false;
      reason = "A canonical adopted Asset/OutputVersion with checksum is required for this action.";
    }
    actions[action] = capability(enabled, reason);
  });
  Object.entries(options.actionOverrides ?? {}).forEach(([rawAction, override]) => {
    const action = rawAction as CanvasSelectionToolbarAction;
    if (!override || override.enabled || !actions[action]) return;
    actions[action] = capability(false, override.reason);
  });

  // History and More are navigation/presentation callbacks, so they stay
  // usable on read-only or archived Canvases.  They are still disabled when
  // there is no selection, the parent is busy, or a callback is absent.
  const navigationReason = noSelectionReason ?? (disabled ? workspaceReason : undefined);
  const history = capability(Boolean(selectedNodes.length && !disabled && hasHistoryHandler), navigationReason ?? (!hasHistoryHandler ? "History is unavailable in this workspace." : undefined));
  const more = capability(Boolean(selectedNodes.length && !disabled && hasMoreHandler), navigationReason ?? (!hasMoreHandler ? "More actions are unavailable in this workspace." : undefined));
  const allReasons = uniqueReasons(actions);
  if (candidateReason && !allReasons.includes(candidateReason)) allReasons.push(candidateReason);
  if (!history.enabled && history.reason && !allReasons.includes(history.reason)) allReasons.push(history.reason);
  if (!more.enabled && more.reason && !allReasons.includes(more.reason)) allReasons.push(more.reason);

  return {
    presentation,
    selectionMode,
    isMultiSelect,
    candidateOnly,
    readOnly,
    archived,
    disabled,
    actions,
    history,
    more,
    disabledReasons: allReasons,
    canInpaint: actions.inpaint.enabled,
    canEdit: actions.edit.enabled,
    canImageTools: actions["image-tools"].enabled,
    canVariation: actions.variation.enabled,
    canCreateVideo: actions["create-video"].enabled,
    canUseAsReference: actions["use-as-reference"].enabled,
    canOpenInCreate: actions["open-in-create"].enabled,
    canAddToStoryboard: actions["add-to-storyboard"].enabled,
    canOpenHistory: history.enabled,
    canMore: more.enabled,
    // Keep navigation capabilities available to future consumers through the
    // same record without widening the action event union.
  };
}

/** Short alias for callers that do not need the component-specific prefix. */
export const getSelectionToolbarCapabilities = getCanvasSelectionToolbarCapabilities;
/** Compatibility alias for consumers that call this a Canvas capability map. */
export const getCanvasSelectionCapabilities = getCanvasSelectionToolbarCapabilities;

export interface CanvasSelectionToolbarProps {
  /** Durable semantic nodes selected by React Flow projection. */
  selectedNodes: readonly CanvasNode[];
  /** Opaque React Flow projection IDs used by NodeToolbar. */
  selectedProjectedNodeIds?: readonly string[];
  /** Explicit NodeToolbar anchor; useful when a primary projection has one ID. */
  nodeId?: string | string[];
  presentation?: CanvasPresentation;
  readOnly?: boolean;
  archived?: boolean;
  disabled?: boolean;
  disabledReason?: string;
  onAction?: (action: CanvasSelectionToolbarAction) => void;
  actionCapabilities?: Partial<Record<CanvasSelectionToolbarAction, CanvasSelectionToolbarActionCapability>>;
  onOpenHistory?: () => void;
  onMore?: () => void;
  className?: string;
  /** Render the image-only Mask / Inpaint action in the Primary toolbar. */
  showImageBranchActions?: boolean;
}

const toolbarStyle: CSSProperties = {
  display: "flex",
  flexDirection: "column",
  alignItems: "stretch",
  gap: "var(--space-2)",
  maxWidth: "min(760px, calc(100vw - (2 * var(--space-3))))",
  padding: "var(--space-2)",
  border: "1px solid var(--border-default)",
  borderRadius: "var(--radius-md)",
  color: "var(--text-primary)",
  background: "var(--surface-2)",
  boxShadow: "var(--shadow-panel)",
};

const actionRowStyle: CSSProperties = {
  display: "flex",
  flexWrap: "wrap",
  alignItems: "center",
  gap: "var(--space-1)",
};

const actionIcons: Record<CanvasSelectionToolbarAction, StudioIconName> = { inpaint: "inpaint", edit: "create", "image-tools": "canvas", variation: "variation", "create-video": "video", "use-as-reference": "reference", "open-in-create": "create", "add-to-storyboard": "storyboard" };

const buttonStyle: CSSProperties = {
  minWidth: 44,
  minHeight: 44,
  whiteSpace: "nowrap",
};

function actionLabel(action: CanvasSelectionToolbarAction, selectionMode: CanvasSelectionMode): string {
  return selectionMode === "multiple" ? MULTI_ACTION_LABELS[action] ?? ACTION_LABELS[action] : ACTION_LABELS[action];
}

function focusableToolbarButtons(container: HTMLDivElement): HTMLButtonElement[] {
  return Array.from(container.querySelectorAll<HTMLButtonElement>("button:not(:disabled)"));
}

export function CanvasSelectionToolbar({
  selectedNodes,
  selectedProjectedNodeIds = [],
  nodeId,
  presentation = "primary",
  readOnly = false,
  archived = false,
  disabled = false,
  disabledReason,
  onAction,
  actionCapabilities,
  onOpenHistory,
  onMore,
  className,
  showImageBranchActions = false,
}: CanvasSelectionToolbarProps) {
  const toolbarRef = useRef<HTMLDivElement>(null);
  const toolbarOffsetRef = useRef({ x: 0, y: 0 });
  const [toolbarOffset, setToolbarOffset] = useState({ x: 0, y: 0 });
  const viewport = useViewport();
  const capabilities = useMemo(() => getCanvasSelectionToolbarCapabilities(selectedNodes, {
    presentation,
    readOnly,
    archived,
    disabled,
    disabledReason,
    hasActionHandler: Boolean(onAction),
    hasHistoryHandler: Boolean(onOpenHistory),
    hasMoreHandler: Boolean(onMore),
    actionOverrides: actionCapabilities,
  }), [actionCapabilities, archived, disabled, disabledReason, onAction, onMore, onOpenHistory, presentation, readOnly, selectedNodes]);
  const toolbarNodeId = nodeId ?? (selectedProjectedNodeIds.length === 1 ? selectedProjectedNodeIds[0] : [...selectedProjectedNodeIds]);
  const visible = selectedProjectedNodeIds.length > 0 || typeof nodeId === "string" || (Array.isArray(nodeId) && nodeId.length > 0);
  const selectedProjectionKey = selectedProjectedNodeIds.join(",");
  const reasonId = `canvas-selection-toolbar-reasons-${useId().replace(/:/g, "")}`;

  // NodeToolbar is deliberately rendered in the React Flow renderer so it
  // follows the selected node, but the renderer clips overflow at the board
  // edge.  Keep the toolbar content inside that edge by applying a small
  // screen-space correction.  The correction is recomputed on pan/zoom and
  // never changes the durable Canvas layout.
  useLayoutEffect(() => {
    if (!visible) {
      toolbarOffsetRef.current = { x: 0, y: 0 };
      setToolbarOffset((current) => current.x === 0 && current.y === 0 ? current : { x: 0, y: 0 });
      return;
    }
    const toolbar = toolbarRef.current;
    if (!toolbar) return;
    const board = toolbar.closest(".react-flow") ?? toolbar.closest(".canvas-flow-shell");
    if (!board) return;
    const toolbarRect = toolbar.getBoundingClientRect();
    const boardRect = board.getBoundingClientRect();
    const minimapRect = board.querySelector<HTMLElement>(".react-flow__minimap")?.getBoundingClientRect();
    const selectedNodeRects = selectedProjectedNodeIds
      .map((id) => Array.from(board.querySelectorAll<HTMLElement>(".react-flow__node")).find((node) => node.getAttribute("data-id") === id)?.getBoundingClientRect())
      .filter((rect): rect is DOMRect => Boolean(rect));
    const selectedBounds = selectedNodeRects.length > 0 ? {
      left: Math.min(...selectedNodeRects.map((rect) => rect.left)),
      right: Math.max(...selectedNodeRects.map((rect) => rect.right)),
      top: Math.min(...selectedNodeRects.map((rect) => rect.top)),
      bottom: Math.max(...selectedNodeRects.map((rect) => rect.bottom)),
    } : undefined;
    const baseLeft = toolbarRect.left - toolbarOffsetRef.current.x;
    const baseTop = toolbarRect.top - toolbarOffsetRef.current.y;
    const minLeft = boardRect.left + 8;
    const maxLeft = Math.max(minLeft, boardRect.right - 8 - toolbarRect.width);
    const minTop = boardRect.top + 8;
    const maxTop = Math.max(minTop, boardRect.bottom - 8 - toolbarRect.height);
    const nextX = baseLeft < minLeft ? minLeft - baseLeft : baseLeft > maxLeft ? maxLeft - baseLeft : 0;
    const clampedTop = Math.min(maxTop, Math.max(minTop, baseTop));
    const actualLeft = baseLeft + nextX;
    const overlaps = (top: number, rect: { left: number; right: number; top: number; bottom: number } | undefined) => Boolean(rect
      && actualLeft + toolbarRect.width > rect.left
      && actualLeft < rect.right
      && top + toolbarRect.height > rect.top
      && top < rect.bottom);
    const blocked = (top: number) => overlaps(top, minimapRect) || overlaps(top, selectedBounds);
    const candidateTops = [
      clampedTop,
      ...(selectedBounds ? [selectedBounds.bottom + 8, selectedBounds.top - 8 - toolbarRect.height] : []),
      ...(minimapRect ? [minimapRect.bottom + 8, minimapRect.top - 8 - toolbarRect.height] : []),
    ];
    const nextTop = candidateTops.find((top) => top >= minTop && top <= maxTop && !blocked(top)) ?? clampedTop;
    const next = {
      x: nextX,
      y: nextTop - baseTop,
    };
    toolbarOffsetRef.current = next;
    setToolbarOffset((current) => current.x === next.x && current.y === next.y ? current : next);
  }, [selectedProjectedNodeIds, selectedProjectionKey, visible, viewport.x, viewport.y, viewport.zoom]);
  const focusNextButton = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft" && event.key !== "Home" && event.key !== "End") return;
    const container = toolbarRef.current;
    if (!container) return;
    const buttons = focusableToolbarButtons(container);
    if (!buttons.length) return;
    const currentIndex = buttons.indexOf(document.activeElement as HTMLButtonElement);
    const nextIndex = event.key === "Home"
      ? 0
      : event.key === "End"
        ? buttons.length - 1
        : (currentIndex + (event.key === "ArrowRight" ? 1 : -1) + buttons.length) % buttons.length;
    event.preventDefault();
    buttons[nextIndex]?.focus();
  };

  const invokeAction = (action: CanvasSelectionToolbarAction) => {
    if (!capabilities.actions[action].enabled) return;
    onAction?.(action);
  };

  return (
    <NodeToolbar
      nodeId={toolbarNodeId}
      isVisible={visible}
      position={presentation === "primary" ? Position.Bottom : Position.Top}
      offset={12}
      className={`canvas-selection-node-toolbar ${className ?? ""}`.trim()}
      style={toolbarStyle}
      data-selection-mode={capabilities.selectionMode}
      data-presentation={presentation}
    >
      <div
        ref={toolbarRef}
        role="toolbar"
        aria-label={capabilities.isMultiSelect ? `Canvas selection actions for ${selectedNodes.length} nodes` : "Canvas selection actions"}
        aria-orientation="horizontal"
        aria-keyshortcuts="ArrowLeft ArrowRight Home End"
        tabIndex={-1}
        aria-describedby={capabilities.disabledReasons.length ? reasonId : undefined}
        data-canvas-selection-toolbar="true"
        data-selection-mode={capabilities.selectionMode}
        data-candidate-only={capabilities.candidateOnly ? "true" : "false"}
        data-read-only={capabilities.readOnly ? "true" : "false"}
        data-archived={capabilities.archived ? "true" : "false"}
        style={{ transform: `translate(${toolbarOffset.x}px, ${toolbarOffset.y}px)` }}
        onKeyDown={focusNextButton}
      >
        <div style={actionRowStyle}>
          {ACTION_KEYS.filter((action) => (action !== "inpaint" && action !== "image-tools") || showImageBranchActions).map((action) => {
            const item = capabilities.actions[action];
            const label = actionLabel(action, capabilities.selectionMode);
            return (
              <Button
                key={action}
                variant="quiet"
                style={buttonStyle}
                disabled={!item.enabled}
                aria-label={label}
                title={item.reason ? `${label}: ${item.reason}` : label}
                aria-describedby={capabilities.disabledReasons.length ? reasonId : undefined}
                data-canvas-toolbar-action={action}
                data-capability-enabled={item.enabled ? "true" : "false"}
                onClick={() => invokeAction(action)}
              >
                <StudioIcon name={actionIcons[action]} />
              </Button>
            );
          })}
          <Button
            variant="quiet"
            style={buttonStyle}
            disabled={!capabilities.history.enabled}
            aria-label="History" title="History"
            aria-describedby={capabilities.disabledReasons.length ? reasonId : undefined}
            data-canvas-toolbar-action="history"
            data-capability-enabled={capabilities.history.enabled ? "true" : "false"}
            onClick={() => { if (capabilities.history.enabled) onOpenHistory?.(); }}
          >
            <StudioIcon name="history" />
          </Button>
          <Button
            variant="quiet"
            style={buttonStyle}
            disabled={!capabilities.more.enabled}
            aria-label="More" title="More"
            aria-describedby={capabilities.disabledReasons.length ? reasonId : undefined}
            data-canvas-toolbar-action="more"
            data-capability-enabled={capabilities.more.enabled ? "true" : "false"}
            onClick={() => { if (capabilities.more.enabled) onMore?.(); }}
          >
            <StudioIcon name="advanced" />
          </Button>
        </div>
        {capabilities.disabledReasons.length > 0 && (
            <div className="sr-only" id={reasonId} role="status" aria-live="polite" style={{ fontSize: 11, lineHeight: 1.35, color: "var(--text-secondary)" }}>
            <strong>Action availability</strong>
            <ul style={{ margin: "4px 0 0", paddingInlineStart: 18 }}>
              {capabilities.disabledReasons.map((reason) => <li key={reason}>{reason}</li>)}
            </ul>
          </div>
        )}
      </div>
    </NodeToolbar>
  );
}

export default CanvasSelectionToolbar;
