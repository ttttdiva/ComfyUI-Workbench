import type { Edge, Node, XYPosition } from "@xyflow/react";
import { MarkerType } from "@xyflow/react";
import type { CanvasAction, CanvasEdge, CanvasGraph, CanvasGroup, CanvasGroupLayout, CanvasLayout, CanvasNode, CanvasPresentation } from "../api/canvasTypes";
import type { ProtectedMediaLoader } from "../Gallery";

export interface CanvasNodeResizeGeometry {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface CanvasNodeSelectOptions {
  toggle?: boolean;
}

export interface CanvasFlowNodeData {
  /** Semantic node data for ordinary Canvas tiles. Group frames carry a small
   * synthetic node as a compatibility shim for React Flow's generic node map. */
  canvasNode: CanvasNode;
  canvasGroup?: CanvasGroup;
  presentation?: CanvasPresentation;
  onSelect?: (nodeId: string, options?: CanvasNodeSelectOptions) => void;
  onSelectGroup?: (groupId: string) => void;
  onAction?: (action: CanvasAction) => void;
  onResizeEnd?: (nodeId: string, geometry: CanvasNodeResizeGeometry) => void;
  onGroupResizeEnd?: (groupId: string, geometry: CanvasNodeResizeGeometry) => void;
  onGroupAction?: (groupId: string, action: CanvasGroupFrameAction) => void;
  onRenameGroup?: (groupId: string, title: string) => void;
  canConvertGroupToStoryboard?: boolean;
  loadAssetMedia?: ProtectedMediaLoader;
  resizable?: boolean;
  [key: string]: unknown;
}

export type CanvasGroupFrameAction = "rename" | "ungroup" | "convert-storyboard";

export interface CanvasFlowEdgeData {
  canvasEdge: CanvasEdge;
  [key: string]: unknown;
}

export type CanvasFlowNode = Node<CanvasFlowNodeData, "canvas" | "group-frame">;
export type CanvasFlowEdge = Edge<CanvasFlowEdgeData>;

const GRAPH_DEFAULT_WIDTH = 248;
const GRAPH_DEFAULT_HEIGHT = 156;
const PRIMARY_MEDIA_WIDTH = 336;
const PRIMARY_MEDIA_HEIGHT = 252;
const PRIMARY_TEXT_WIDTH = 280;
const PRIMARY_TEXT_HEIGHT = 180;
const X_GAP = 280;
const Y_GAP = 190;

export interface CanvasProjectionOptions {
  onSelect?: (nodeId: string, options?: CanvasNodeSelectOptions) => void;
  onAction?: (action: CanvasAction) => void;
  onResizeEnd?: (nodeId: string, geometry: CanvasNodeResizeGeometry) => void;
  loadAssetMedia?: ProtectedMediaLoader;
  presentation?: CanvasPresentation;
  resizable?: boolean;
  selectedGroupId?: string;
  onSelectGroup?: (groupId: string) => void;
  onGroupResizeEnd?: (groupId: string, geometry: CanvasNodeResizeGeometry) => void;
  onGroupAction?: (groupId: string, action: CanvasGroupFrameAction) => void;
  onRenameGroup?: (groupId: string, title: string) => void;
  canConvertGroupToStoryboard?: boolean;
}

function primaryDefaultSize(node: CanvasNode): { width: number; height: number } {
  return ["image", "video", "audio", "asset", "edit"].includes(node.kind)
    ? { width: PRIMARY_MEDIA_WIDTH, height: PRIMARY_MEDIA_HEIGHT }
    : { width: PRIMARY_TEXT_WIDTH, height: PRIMARY_TEXT_HEIGHT };
}

function accessibleStatus(node: CanvasNode): string {
  if (node.status === "stale" || node.staleInputs?.length) return "Stale";
  if (node.status === "failed") return "Needs attention";
  return `${node.status.slice(0, 1).toUpperCase()}${node.status.slice(1)}`;
}

function fallbackPosition(index: number, presentation: CanvasPresentation): XYPosition {
  const xGap = presentation === "primary" ? 376 : X_GAP;
  const yGap = presentation === "primary" ? 292 : Y_GAP;
  return { x: (index % 3) * xGap, y: Math.floor(index / 3) * yGap };
}

function finitePositive(value: number | undefined, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : fallback;
}

function groupLayoutFromMembers(group: CanvasGroup, nodeLayouts: Map<string, CanvasFlowNode>, persisted?: CanvasGroupLayout): CanvasGroupLayout {
  if (persisted && Number.isFinite(persisted.x) && Number.isFinite(persisted.y) && persisted.width > 0 && persisted.height > 0) return persisted;
  const members = group.nodeIds.map((nodeId) => nodeLayouts.get(nodeId)).filter((node): node is CanvasFlowNode => Boolean(node));
  if (!members.length) return { x: 0, y: 0, width: 320, height: 220 };
  const minX = Math.min(...members.map((node) => node.position.x));
  const minY = Math.min(...members.map((node) => node.position.y));
  const maxX = Math.max(...members.map((node) => node.position.x + finitePositive(node.width, GRAPH_DEFAULT_WIDTH)));
  const maxY = Math.max(...members.map((node) => node.position.y + finitePositive(node.height, GRAPH_DEFAULT_HEIGHT)));
  const paddingX = 28;
  const paddingTop = 42;
  const paddingBottom = 28;
  return {
    x: minX - paddingX,
    y: minY - paddingTop,
    width: Math.max(280, maxX - minX + paddingX * 2),
    height: Math.max(180, maxY - minY + paddingTop + paddingBottom),
  };
}

/** Project semantic Canvas state to React Flow's temporary editor model. */
export function projectCanvasGraph(graph: CanvasGraph, layout: CanvasLayout | undefined, options: CanvasProjectionOptions = {}): { nodes: CanvasFlowNode[]; edges: CanvasFlowEdge[] } {
  const presentation = options.presentation ?? "production-graph";
  const staleNodeIds = new Set(graph.nodes.filter((node) => node.status === "stale" || Boolean(node.staleInputs?.length)).map((node) => node.nodeId));
  const nodesById = new Map(graph.nodes.map((node) => [node.nodeId, node]));
  const projectedIds = new Map(graph.nodes.map((node, index) => [node.nodeId, presentation === "primary" ? `primary-node-${index + 1}` : node.nodeId]));
  const nodes = graph.nodes.map((canvasNode, index) => {
    const nodeLayout = layout?.nodes[canvasNode.nodeId];
    const position = nodeLayout ? { x: nodeLayout.x, y: nodeLayout.y } : fallbackPosition(index, presentation);
    const defaultSize = presentation === "primary" ? primaryDefaultSize(canvasNode) : { width: GRAPH_DEFAULT_WIDTH, height: GRAPH_DEFAULT_HEIGHT };
    return {
      id: projectedIds.get(canvasNode.nodeId)!,
      type: "canvas",
      position,
      ariaLabel: `${canvasNode.title}. ${accessibleStatus(canvasNode)}. Canvas tile`,
      data: {
        canvasNode,
        onSelect: options.onSelect,
        onAction: options.onAction,
        onResizeEnd: options.onResizeEnd,
        loadAssetMedia: options.loadAssetMedia,
        presentation,
        resizable: presentation === "primary" && options.resizable !== false,
      },
      draggable: true,
      deletable: false,
      width: nodeLayout?.width ?? defaultSize.width,
      height: nodeLayout?.height ?? defaultSize.height,
    } satisfies CanvasFlowNode;
  });
  const nodeMap = new Map(nodes.map((node) => [node.data.canvasNode.nodeId, node]));
  const groupFrames = graph.groups.map((group) => {
    const groupLayout = groupLayoutFromMembers(group, nodeMap, layout?.groups?.[group.groupId]);
    const syntheticNode: CanvasNode = {
      nodeId: `canvas-group-frame-${group.groupId}`,
      kind: "text",
      title: group.title,
      status: "ready",
      candidates: [],
      currentOutput: null,
      staleInputs: [],
      groupId: group.groupId,
      orderIndex: group.orderIndex,
    };
    return {
      id: `canvas-group-frame-${group.groupId}`,
      type: "group-frame",
      position: { x: groupLayout.x, y: groupLayout.y },
      width: groupLayout.width,
      height: groupLayout.height,
      zIndex: -1,
      selectable: false,
      draggable: true,
      deletable: false,
      ariaLabel: `${group.title}. Canvas group frame`,
      selected: options.selectedGroupId === group.groupId,
      data: {
        canvasNode: syntheticNode,
        canvasGroup: group,
        presentation,
        onSelectGroup: options.onSelectGroup,
        onGroupResizeEnd: options.onGroupResizeEnd,
        onGroupAction: options.onGroupAction,
        onRenameGroup: options.onRenameGroup,
        canConvertGroupToStoryboard: options.canConvertGroupToStoryboard,
        resizable: options.resizable !== false,
      },
    } satisfies CanvasFlowNode;
  });
  const edges = graph.edges.map((canvasEdge, index) => ({
    id: presentation === "primary" ? `primary-edge-${index + 1}` : canvasEdge.edgeId,
    source: projectedIds.get(canvasEdge.sourceNodeId) ?? canvasEdge.sourceNodeId,
    target: projectedIds.get(canvasEdge.targetNodeId) ?? canvasEdge.targetNodeId,
    sourceHandle: presentation === "primary" ? "output" : canvasEdge.sourceSlot ?? "output",
    targetHandle: presentation === "primary" ? "input" : canvasEdge.targetSlot ?? "input",
    markerEnd: presentation === "primary" ? { type: MarkerType.ArrowClosed, width: 18, height: 18, color: "var(--text-secondary)" } : undefined,
    label: (() => {
      const operation = nodesById.get(canvasEdge.targetNodeId)?.payload?.branch_operation;
      const operationLabel = operation === "inpaint" || operation === "ai_edit" || operation === "variation" || operation === "region_edit"
        ? operation === "ai_edit" ? "AI edit" : operation === "inpaint" ? "Inpaint" : operation === "region_edit" ? "Region edit" : "Variation"
        : undefined;
      return operationLabel ? `${canvasEdge.relation.replace(/_/g, " ")} · ${operationLabel}` : canvasEdge.relation.replace(/_/g, " ");
    })(),
    className: canvasEdge.stale || staleNodeIds.has(canvasEdge.targetNodeId) || Boolean(canvasEdge.boundSourceChecksum && nodesById.get(canvasEdge.sourceNodeId)?.currentOutput?.sourceChecksum && canvasEdge.boundSourceChecksum !== nodesById.get(canvasEdge.sourceNodeId)?.currentOutput?.sourceChecksum) ? "canvas-edge-stale" : undefined,
    data: { canvasEdge },
  } satisfies CanvasFlowEdge));
  return { nodes: [...groupFrames, ...nodes], edges };
}

export function layoutFromFlowNodes(nodes: Array<Pick<CanvasFlowNode, "id" | "position" | "width" | "height" | "data">>, current: CanvasLayout, viewport = current.viewport): CanvasLayout {
  const groups = { ...(current.groups ?? {}) };
  nodes.forEach((node) => {
    const group = node.data.canvasGroup;
    if (!group) return;
    groups[group.groupId] = { x: node.position.x, y: node.position.y, width: node.width ?? groups[group.groupId]?.width ?? 320, height: node.height ?? groups[group.groupId]?.height ?? 220 };
  });
  return {
    ...current,
    nodes: Object.fromEntries(nodes.filter((node) => !node.data.canvasGroup).map((node) => [node.data.canvasNode.nodeId, { x: node.position.x, y: node.position.y, width: node.width ?? null, height: node.height ?? null }])),
    groups,
    viewport,
  };
}

export function canvasNodeLabel(node: CanvasNode): string {
  return `${node.kind} · ${node.title}`;
}
