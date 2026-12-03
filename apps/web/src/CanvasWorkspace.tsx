import { snakeImageRegionPlan } from "./api/imageRegionSemantics";
import { StudioIcon } from "./StudioIcon";
import { CanvasViewportToolbar } from "./canvas/CanvasViewportToolbar";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { DragEvent } from "react";
import { Background, Controls, MiniMap, ReactFlow, applyNodeChanges, type NodeChange, type OnNodeDrag, type Viewport } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import "./CanvasPrimary.css";
import "./CanvasSelection.css";
import { StudioApiError } from "./api/client";
import type { CanvasAction, CanvasActionInput, CanvasActionResult, CanvasApiClient, CanvasDocument, CanvasGroupStoryboardConversion, CanvasHydration, CanvasImageBranchOperation, CanvasImageBranchSubmit, CanvasLayout, CanvasNode, CanvasPresentation, CanvasRevision, CanvasSourceType, CanvasVideoBranchSubmit } from "./api/canvasTypes";
import { CanvasAgentPanel } from "./canvas/CanvasAgentPanel";
import { CanvasConversationOutputs } from "./conversation/CanvasConversationOutputs";
import type { LLMApiClient } from "./api/llmTypes";
import { CanvasInspector } from "./canvas/CanvasInspector";
import { CanvasNode as CanvasNodeCard } from "./canvas/CanvasNode";
import { CanvasReferencesPanel } from "./canvas/CanvasReferencesPanel";
import { CanvasSelectionToolbar, type CanvasSelectionToolbarAction, type CanvasSelectionToolbarActionCapability } from "./canvas/CanvasSelectionToolbar";
import { CanvasImageBranchPanel } from "./canvas/CanvasImageBranchPanel";
import { CanvasVideoBranchPanel } from "./canvas/CanvasVideoBranchPanel";
import { CanvasGroupFrame } from "./CanvasGroupFrame";
import { ProjectMaterialsTray, type ProjectMaterialsTrayTab } from "./canvas/ProjectMaterialsTray";
import type { CanvasMaterial } from "./canvas/canvasMaterials";
import { projectCanvasGraph, type CanvasFlowEdge, type CanvasFlowNode, type CanvasGroupFrameAction, type CanvasNodeResizeGeometry } from "./canvas/canvasProjection";
import { CANVAS_REFERENCE_UI_MAX, canvasReferenceActionKey, canvasReferenceConnectAction, canvasReferenceDisconnectAction, canvasReferenceEdges, getCanvasReferenceSelection } from "./canvas/canvasReferences";
import { adjacentCanvasNodePosition } from "./canvas/canvasPlacement";
import { Button, Dialog, Field, Input, Notice, Textarea } from "./components/ui";
import type { GalleryMediaItem, ProtectedMediaLoader } from "./Gallery";
import type { LibraryAsset } from "./api/coreTypes";
import type { ImageGenerationApiClient, ImageGenerationCatalog } from "./api/imageGenerationTypes";
import type { ImageToolsApiClient } from "./api/imageToolsClient";
import { ImageToolsWorkspace } from "./ImageToolsWorkspace";
import type { VideoApiClient, VideoCapabilities, VideoProfile } from "./api/videoTypes";

const nodeTypes = { canvas: CanvasNodeCard, "group-frame": CanvasGroupFrame };

// React Flow measures nodes with ResizeObserver. Keep Canvas tests and older
// embedded browsers usable without changing the semantic projection contract.
if (typeof globalThis.ResizeObserver === "undefined") {
  class NoopResizeObserver implements ResizeObserver {
    readonly #callback: ResizeObserverCallback;
    constructor(callback: ResizeObserverCallback) { this.#callback = callback; }
    observe(_target: Element): void { void this.#callback; }
    unobserve(_target: Element): void { /* no-op fallback */ }
    disconnect(): void { /* no-op fallback */ }
  }
  globalThis.ResizeObserver = NoopResizeObserver;
}

export interface CanvasWorkspaceProps {
  /** Server-owned Canvas client. Simulation is injected by the explicit
   * simulation runtime; this component never constructs a fallback. */
  apiClient: CanvasApiClient;
  canvasId?: string;
  initialHydration?: CanvasHydration;
  onOpen?: (target: "image" | "h3" | "video" | "pipeline" | "asset" | "gallery") => void;
  onHandoff?: (node: CanvasNode) => void;
  onCanvasChange?: (hydration: CanvasHydration, navigation?: { history: "push" | "replace" }) => void;
  onCanvasExit?: (navigation?: { history: "push" | "replace" }) => void;
  onOpenProductionGraph?: (canvasId: string) => void;
  onConvertGroupToStoryboard?: (conversion: CanvasGroupStoryboardConversion) => void | Promise<void>;
  /** Reports a Run allocated by an explicit user Generate/Regenerate action. */
  onRunStarted?: (runId: string) => void;
  onOpenRuns?: () => void;
  capabilityClient?: LLMApiClient;
  onSelectionAction?: (action: CanvasSelectionToolbarAction, nodes: CanvasNode[]) => void | Promise<void>;
  selectionActionCapabilities?: Partial<Record<CanvasSelectionToolbarAction, CanvasSelectionToolbarActionCapability>>;
  projectScopeReady?: boolean;
  presentation?: CanvasPresentation;
  loadAssetMedia?: ProtectedMediaLoader;
  materials?: readonly CanvasMaterial[];
  /** Optional image catalog used only for exact Canvas billing gates. */
  imageGenerationApiClient?: ImageGenerationApiClient;
  /** Shared post-processing service used by the Canvas Image Tools action. */
  imageToolsApiClient?: ImageToolsApiClient;
  imageToolAssets?: LibraryAsset[];
  /** Existing Video registry client used by the Canvas I2VA branch picker. */
  videoApiClient?: VideoApiClient;
}

type CanvasDialogMode = "create" | "rename" | "duplicate" | "archive";

type CanvasImageCatalogState =
  | { status: "idle" | "loading" | "unavailable" | "error"; catalog?: undefined; reason?: string }
  | { status: "ready"; catalog: ImageGenerationCatalog };

type CanvasVideoCatalogState =
  | { status: "idle" | "loading" | "unavailable" | "error"; capabilities?: undefined; profiles?: undefined; reason?: string }
  | { status: "ready"; capabilities: VideoCapabilities; profiles: VideoProfile[] };

function isHydration(value: CanvasHydration | unknown): value is CanvasHydration {
  return Boolean(value && typeof value === "object" && "canvas" in value && "revision" in value && "layout" in value);
}

function hydrationFromAction(result: CanvasActionResult | CanvasHydration, current: CanvasHydration): CanvasHydration {
  if (isHydration(result)) return result;
  const actionResult = result as CanvasActionResult;
  if (actionResult.hydration) return actionResult.hydration;
  if (actionResult.revision) return {
    canvas: actionResult.canvas ?? current.canvas,
    revision: actionResult.revision,
    layout: current.layout,
  };
  return current;
}

function nestedRunId(value: unknown, depth = 0): string | undefined {
  if (depth > 2 || !value || typeof value !== "object") return undefined;
  const record = value as Record<string, unknown>;
  for (const key of ["runId", "run_id", "jobId", "job_id"]) {
    const candidate = record[key];
    if (typeof candidate === "string" && candidate.trim()) return candidate.trim();
  }
  for (const key of ["run", "result", "output", "currentOutput", "current_output"]) {
    const nested = nestedRunId(record[key], depth + 1);
    if (nested) return nested;
  }
  return undefined;
}

function runIdFromCanvasAction(action: CanvasAction, result: CanvasActionResult | CanvasHydration, next: CanvasHydration): string | undefined {
  if (action.actionType !== "generate" && action.actionType !== "regenerate") return undefined;
  if (!isHydration(result)) {
    const fromResult = nestedRunId(result.result);
    if (fromResult) return fromResult;
  }
  const node = action.nodeId ? next.revision.graph.nodes.find((candidate) => candidate.nodeId === action.nodeId) : undefined;
  // Production Canvas dispatches expose the newly allocated Run through the
  // semantic node payload before an output is published; currentOutput may
  // still point at the prior immutable candidate during that window.
  return nestedRunId(node?.payload)
    ?? nestedRunId(node?.currentOutput)
    ?? node?.candidates?.map((candidate) => nestedRunId(candidate)).find((candidate): candidate is string => Boolean(candidate));
}

function wireExecution(execution: NonNullable<CanvasNode["execution"]>): Record<string, unknown> {
  return {
    kind: execution.kind,
    ...(execution.workflowSelectorId ? { workflow_selector_id: execution.workflowSelectorId } : {}),
    ...(execution.workflowVersionId ? { workflow_version_id: execution.workflowVersionId } : {}),
    ...(execution.renderProfileId ? { render_profile_id: execution.renderProfileId } : {}),
    ...(execution.providerId ? { provider_id: execution.providerId } : {}),
    ...(execution.modelId ? { model_id: execution.modelId } : {}),
    ...(execution.h3Mode ? { h3_mode: execution.h3Mode } : {}),
  };
}

function branchNodeKind(action: CanvasSelectionToolbarAction, parent: CanvasNode): CanvasNode["kind"] {
  if (action === "create-video") return "video";
  if (["video", "audio", "pipeline"].includes(parent.kind)) return parent.kind;
  return "image";
}

function imageBranchNodeTitle(parentTitle: string, operation: CanvasImageBranchOperation): string {
  const suffix = operation === "inpaint" ? " · Inpaint branch" : operation === "ai_edit" ? " · AI edit branch" : operation === "region_edit" ? " · Region edit branch" : " · Variation branch";
  const suffixLength = Array.from(suffix).length;
  const baseLength = Math.max(0, CANVAS_NODE_TITLE_LIMIT - suffixLength);
  return `${Array.from(parentTitle).slice(0, baseLength).join("")}${suffix}`;
}

const CANVAS_NODE_TITLE_LIMIT = 240;

/** Keep the action-specific suffix while respecting the server title bound. */
export function branchNodeTitle(parentTitle: string, action: CanvasSelectionToolbarAction): string {
  const suffix = action === "edit" ? " · Edit branch" : action === "variation" ? " · Variation" : " · Video branch";
  const suffixLength = Array.from(suffix).length;
  const baseLength = Math.max(0, CANVAS_NODE_TITLE_LIMIT - suffixLength);
  return `${Array.from(parentTitle).slice(0, baseLength).join("")}${suffix}`;
}

function branchRelation(action: CanvasSelectionToolbarAction): "depends_on" | "reference" | "edit_input" {
  if (action === "edit") return "edit_input";
  if (action === "variation") return "reference";
  return "depends_on";
}

function isBranchAction(action: CanvasSelectionToolbarAction): action is Extract<CanvasSelectionToolbarAction, "edit" | "variation" | "create-video"> {
  return action === "edit" || action === "variation" || action === "create-video";
}

function canStartCanvasBranch(action: Extract<CanvasSelectionToolbarAction, "edit" | "variation" | "create-video">, parent: CanvasNode): boolean {
  const execution = parent.execution;
  const supportsVideoBranch = execution && ["video", "h3", "pipeline", "workflow"].includes(execution.kind);
  return Boolean(parent.currentOutput && parent.status !== "stale" && !(parent.staleInputs?.length) && execution && execution.kind !== "manual" && (action !== "create-video" || supportsVideoBranch));
}

/** Image branch UI is reserved for image Canvas nodes and image Assets. */
function isImageBranchParent(node: CanvasNode): boolean {
  if (node.kind === "image") return true;
  if (node.kind !== "asset") return false;
  return node.currentOutput?.mimeType?.toLowerCase().startsWith("image/") === true;
}

async function maskContentDigest(file: File | undefined): Promise<string | undefined> {
  if (!file) return undefined;
  const bytes = new Uint8Array(await file.arrayBuffer());
  if (typeof crypto !== "undefined" && crypto.subtle) {
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(digest), (value) => value.toString(16).padStart(2, "0")).join("");
  }
  // Older embedded browsers may not expose SubtleCrypto. This deterministic
  // fallback still fences same-content retries without using File metadata.
  let first = 2166136261;
  let second = 2246822519;
  bytes.forEach((value) => {
    first = Math.imul(first ^ value, 16777619);
    second = Math.imul(second ^ value, 3266489917);
  });
  return `${(first >>> 0).toString(16)}${(second >>> 0).toString(16)}`;
}

async function imageBranchDraftFingerprint(draft: CanvasImageBranchSubmit, parent: CanvasNode): Promise<string> {
  const output = parent.currentOutput;
  const settings = Object.fromEntries(Object.entries(safeRecoverySettings(draft.generationSettings)).sort(([left], [right]) => left.localeCompare(right)));
  const maskDigest = await maskContentDigest(draft.maskFile);
  return JSON.stringify({
    parentNodeId: parent.nodeId,
    sourceBindingId: output?.bindingId,
    sourceType: output?.sourceType,
    sourceId: output?.sourceId,
    assetId: output?.assetId,
    outputVersionId: output?.outputVersionId,
    sourceChecksum: output?.sourceChecksum,
    operation: draft.operation,
    instruction: draft.instruction,
    selectionId: draft.selectionId,
    generationSettings: settings,
    acceptMeteredGeneration: draft.acceptMeteredGeneration,
    maskDigest,
    regionPlan: draft.regionPlan,
  });
}

type LayoutSnapshot = {
  canvasId: string;
  generation: number;
  layout: CanvasLayout;
};

type CanvasBranchIntent = {
  canvasId: string;
  action: Extract<CanvasSelectionToolbarAction, "edit" | "variation" | "create-video">;
  parentNodeId: string;
  intentId: string;
  baseNodeIds: string[];
  childNodeId?: string;
  addRevisionId?: string;
  addRevisionChecksum?: string;
};

type CanvasImageBranchIntent = {
  canvasId: string;
  parentNodeId: string;
  operation: CanvasImageBranchOperation;
  intentId: string;
  sourceBindingId?: string;
  sourceType?: CanvasSourceType;
  sourceId?: string;
  assetId?: string | null;
  outputVersionId?: string | null;
  sourceChecksum?: string | null;
  draftFingerprint: string;
  childNodeId?: string;
  addRevisionId?: string;
  addRevisionChecksum?: string;
  maskAssetId?: string;
  pendingRecovery?: CanvasBranchRecoveryRecord;
};

type CanvasVideoBranchIntent = {
  canvasId: string;
  parentNodeId: string;
  sourceBindingId?: string;
  sourceType?: CanvasSourceType;
  sourceId?: string;
  assetId?: string | null;
  outputVersionId?: string | null;
  sourceChecksum?: string | null;
  workflowSelectorId: string;
  instruction: string;
  generationSettings: Record<string, string | number | boolean>;
  intentId: string;
  childNodeId?: string;
  addRevisionId?: string;
  addRevisionChecksum?: string;
  pendingRecovery?: CanvasBranchRecoveryRecord;
};

type CanvasBranchRecoveryRecord = {
  version: 1;
  kind: "image" | "video";
  canvasId: string;
  projectId?: string;
  parentNodeId: string;
  operation: CanvasImageBranchOperation | "video_i2va";
  intentId: string;
  sourceBindingId?: string;
  sourceType?: CanvasSourceType;
  sourceId?: string;
  assetId?: string | null;
  outputVersionId?: string | null;
  sourceChecksum?: string | null;
  fingerprint: string;
  instruction: string;
  selectionId?: string;
  workflowSelectorId?: string;
  generationSettings: Record<string, string | number | boolean>;
  acceptMeteredGeneration?: boolean;
  maskAssetId?: string;
  childNodeId?: string;
  addRequest: CanvasActionInput;
  generateRequest?: CanvasActionInput;
  createdAt: string;
};

const CANVAS_BRANCH_RECOVERY_PREFIX = "canvas-branch-recovery:v1:";
const RECOVERY_SENSITIVE_KEY = /(?:token|secret|password|credential|api[_-]?key)/i;

function recoveryStorage(): Storage | undefined {
  if (typeof window === "undefined") return undefined;
  try { return window.sessionStorage; } catch { return undefined; }
}

function recoveryScopeKey(projectId: string | undefined, canvasId: string): string {
  return `${CANVAS_BRANCH_RECOVERY_PREFIX}${encodeURIComponent(projectId ?? "")}:${encodeURIComponent(canvasId)}:`;
}

function recoveryKey(record: CanvasBranchRecoveryRecord): string {
  return `${recoveryScopeKey(record.projectId, record.canvasId)}${record.kind}:${encodeURIComponent(record.intentId)}`;
}

function safeRecoverySettings(value: unknown): Record<string, string | number | boolean> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  return Object.fromEntries(Object.entries(value as Record<string, unknown>).filter(([key, item]) => !RECOVERY_SENSITIVE_KEY.test(key) && ((typeof item === "string" && item.length <= 4096) || (typeof item === "number" && Number.isFinite(item)) || typeof item === "boolean"))) as Record<string, string | number | boolean>;
}

function validRecoverySettings(value: unknown): value is Record<string, string | number | boolean> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  return Object.entries(value as Record<string, unknown>).every(([key, item]) => !RECOVERY_SENSITIVE_KEY.test(key)
    && ((typeof item === "string" && item.length <= 4096) || (typeof item === "number" && Number.isFinite(item)) || typeof item === "boolean"));
}

function recoveryRecordValid(value: unknown): value is CanvasBranchRecoveryRecord {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const record = value as Record<string, unknown>;
  const operation = record.operation;
  const sourceType = record.sourceType;
  const kind = record.kind;
  const action = record.addRequest;
  const actionEnvelope = action && typeof action === "object" && !Array.isArray(action) ? action as Record<string, unknown> : undefined;
  const actionRecord = actionEnvelope?.action && typeof actionEnvelope.action === "object" && !Array.isArray(actionEnvelope.action) ? actionEnvelope.action as Record<string, unknown> : undefined;
  const generate = record.generateRequest;
  const generateEnvelope = generate && typeof generate === "object" && !Array.isArray(generate) ? generate as Record<string, unknown> : undefined;
  const generateRecord = generateEnvelope?.action && typeof generateEnvelope.action === "object" && !Array.isArray(generateEnvelope.action) ? generateEnvelope.action as Record<string, unknown> : undefined;
  return record.version === 1
    && (kind === "image" || kind === "video")
    && typeof record.canvasId === "string" && /^cvs_[A-Za-z0-9_-]{8,160}$/.test(record.canvasId)
    && (record.projectId === undefined || (typeof record.projectId === "string" && /^prj_[A-Za-z0-9_-]{8,160}$/.test(record.projectId)))
    && typeof record.parentNodeId === "string" && /^cvn_[A-Za-z0-9_-]{8,160}$/.test(record.parentNodeId)
    && (operation === "inpaint" || operation === "ai_edit" || operation === "variation" || operation === "region_edit" || operation === "video_i2va")
    && ((kind === "video" && operation === "video_i2va") || (kind === "image" && operation !== "video_i2va"))
    && typeof record.intentId === "string" && record.intentId.length >= 8 && record.intentId.length <= 255
    && (sourceType === undefined || sourceType === "asset" || sourceType === "output_version" || sourceType === "run" || sourceType === "prompt_revision" || sourceType === "h3_revision" || sourceType === "h3_application" || sourceType === "video_application" || sourceType === "pipeline_run")
    && (record.sourceId === undefined || (typeof record.sourceId === "string" && record.sourceId.length <= 255))
    && (record.sourceChecksum === undefined || record.sourceChecksum === null || (typeof record.sourceChecksum === "string" && /^[a-f0-9]{64}$/i.test(record.sourceChecksum)))
    && (record.assetId === undefined || record.assetId === null || (typeof record.assetId === "string" && /^ast_[A-Za-z0-9_-]{8,160}$/.test(record.assetId)))
    && (record.outputVersionId === undefined || record.outputVersionId === null || (typeof record.outputVersionId === "string" && /^outv_[A-Za-z0-9_-]{8,160}$/.test(record.outputVersionId)))
    && typeof record.fingerprint === "string" && record.fingerprint.length <= 32_000
    && typeof record.instruction === "string" && record.instruction.length <= 32_000
    && (record.selectionId === undefined || (typeof record.selectionId === "string" && record.selectionId.length <= 255))
    && (record.workflowSelectorId === undefined || (typeof record.workflowSelectorId === "string" && /^wsl_[A-Za-z0-9_-]{8,160}$/.test(record.workflowSelectorId)))
    && validRecoverySettings(record.generationSettings)
    && actionRecord?.actionType === "add_node"
    && (generate === undefined || (generateRecord?.actionType === "generate" || generateRecord?.actionType === "regenerate"))
    && (record.maskAssetId === undefined || (typeof record.maskAssetId === "string" && /^ast_[A-Za-z0-9_-]{8,160}$/.test(record.maskAssetId)))
    && (record.childNodeId === undefined || (typeof record.childNodeId === "string" && /^cvn_[A-Za-z0-9_-]{8,160}$/.test(record.childNodeId)))
    && typeof record.createdAt === "string";
}

function saveBranchRecovery(record: CanvasBranchRecoveryRecord): boolean {
  const storage = recoveryStorage();
  if (!storage) return false;
  try {
    storage.setItem(recoveryKey(record), JSON.stringify({ ...record, generationSettings: safeRecoverySettings(record.generationSettings) }));
    return storage.getItem(recoveryKey(record)) !== null;
  } catch { return false; }
}

function removeBranchRecovery(record: CanvasBranchRecoveryRecord): void {
  try { recoveryStorage()?.removeItem(recoveryKey(record)); } catch { /* optional storage */ }
}

function readBranchRecoveries(canvasId: string, projectId?: string): CanvasBranchRecoveryRecord[] {
  const storage = recoveryStorage();
  if (!storage) return [];
  const prefix = recoveryScopeKey(projectId, canvasId);
  const rows: CanvasBranchRecoveryRecord[] = [];
  try {
    const keys = Array.from({ length: storage.length }, (_, index) => storage.key(index));
    for (const key of keys) {
      if (!key?.startsWith(prefix)) continue;
      const raw = storage.getItem(key);
      if (!raw) continue;
      try {
        const parsed: unknown = JSON.parse(raw);
        if (recoveryRecordValid(parsed) && parsed.canvasId === canvasId && parsed.projectId === projectId) rows.push(parsed);
        else storage.removeItem(key);
      } catch { storage.removeItem(key); }
    }
  } catch { return []; }
  return rows.sort((left, right) => right.createdAt.localeCompare(left.createdAt));
}

function sameBranchSource(record: CanvasBranchRecoveryRecord, parent: CanvasNode): boolean {
  const output = parent.currentOutput;
  return Boolean(output)
    && record.sourceBindingId === output?.bindingId
    && record.sourceType === output?.sourceType
    && record.sourceId === output?.sourceId
    && (record.assetId ?? null) === (output?.assetId ?? null)
    && (record.outputVersionId ?? null) === (output?.outputVersionId ?? null)
    && record.sourceChecksum === (output?.sourceChecksum ?? null);
}

type CanvasBranchReconcileTarget = {
  canvasId: string;
  projectId?: string;
  nodeId: string;
  generation: number;
  attempts: number;
};

const CANVAS_BRANCH_RECONCILE_INTERVAL_MS = 500;
// Local H3 generation takes minutes; retain a bounded one-hour recovery
// window while stopping immediately on terminal state or Canvas navigation.
const CANVAS_BRANCH_RECONCILE_MAX_ATTEMPTS = 7200;

type LayoutResize = {
  nodeId?: string;
  groupId?: string;
  geometry: CanvasNodeResizeGeometry;
};

/**
 * Layout writes are intentionally compared without server metadata.  A PUT
 * increments the layout revision and updates its timestamp, neither of which
 * changes the user's spatial intent.
 */
function sameLayout(left: CanvasLayout | undefined, right: CanvasLayout | undefined): boolean {
  if (!left || !right || left.canvasId !== right.canvasId) return false;
  if (left.viewport.x !== right.viewport.x || left.viewport.y !== right.viewport.y || left.viewport.zoom !== right.viewport.zoom) return false;
  const leftIds = Object.keys(left.nodes).sort();
  const rightIds = Object.keys(right.nodes).sort();
  if (leftIds.length !== rightIds.length || leftIds.some((id, index) => id !== rightIds[index])) return false;
  if (!leftIds.every((id) => {
    const a = left.nodes[id];
    const b = right.nodes[id];
    return a.x === b.x && a.y === b.y && (a.width ?? null) === (b.width ?? null) && (a.height ?? null) === (b.height ?? null);
  })) return false;
  const leftGroups = left.groups ?? {};
  const rightGroups = right.groups ?? {};
  const leftGroupIds = Object.keys(leftGroups).sort();
  const rightGroupIds = Object.keys(rightGroups).sort();
  return leftGroupIds.length === rightGroupIds.length && leftGroupIds.every((id, index) => {
    if (id !== rightGroupIds[index]) return false;
    const a = leftGroups[id];
    const b = rightGroups[id];
    return a.x === b.x && a.y === b.y && a.width === b.width && a.height === b.height;
  });
}

/**
 * Build a layout for an explicit gesture. ResizeObserver measurements remain
 * local; only the explicit resize-end geometry may replace durable size.
 */
function layoutForGesture(nodes: CanvasFlowNode[], current: CanvasLayout, viewport = current.viewport, resized?: LayoutResize): CanvasLayout {
  const nextNodes: CanvasLayout["nodes"] = {};
  const nextGroups: NonNullable<CanvasLayout["groups"]> = { ...(current.groups ?? {}) };
  nodes.forEach((node) => {
    const group = node.data.canvasGroup;
    if (group) {
      const previous = nextGroups[group.groupId];
      const geometry = resized?.groupId === group.groupId ? resized.geometry : undefined;
      nextGroups[group.groupId] = {
        x: geometry?.x ?? node.position.x,
        y: geometry?.y ?? node.position.y,
        width: geometry?.width ?? node.width ?? previous?.width ?? 320,
        height: geometry?.height ?? node.height ?? previous?.height ?? 220,
      };
      return;
    }
    const durableNodeId = node.data.canvasNode.nodeId;
    const previous = current.nodes[durableNodeId];
    const geometry = resized?.nodeId === durableNodeId ? resized.geometry : undefined;
    nextNodes[durableNodeId] = {
      x: geometry?.x ?? node.position.x,
      y: geometry?.y ?? node.position.y,
      width: geometry?.width ?? previous?.width ?? null,
      height: geometry?.height ?? previous?.height ?? null,
    };
  });
  return { ...current, nodes: nextNodes, groups: nextGroups, viewport };
}

function markSelectedNodes(nodes: CanvasFlowNode[], selectedIds: readonly string[], selectedGroupId = ""): CanvasFlowNode[] {
  const selected = new Set(selectedIds);
  return nodes.map((node) => ({ ...node, selected: node.data.canvasGroup?.groupId === selectedGroupId || selected.has(node.data.canvasNode.nodeId) }));
}


function canvasImageToolsItem(node: CanvasNode): GalleryMediaItem | undefined {
  const output = node.currentOutput;
  if (!output || !output.sourceChecksum) return undefined;
  const assetCandidate = output.assetId ?? (output.sourceType === "asset" ? output.sourceId : undefined);
  const assetId = assetCandidate && /^ast_[A-Za-z0-9_-]{8,160}$/.test(assetCandidate) ? assetCandidate : undefined;
  const outputVersionCandidate = output.outputVersionId ?? (output.sourceType === "output_version" ? output.sourceId : undefined);
  const outputVersionId = outputVersionCandidate && /^outv_[A-Za-z0-9_-]{8,160}$/.test(outputVersionCandidate) ? outputVersionCandidate : undefined;
  if (!assetId && !outputVersionId) return undefined;
  return {
    id: "canvas-image-tools:" + node.nodeId,
    outputVersionId,
    assetId,
    title: node.title,
    label: output.label ?? node.title,
    mediaType: "picture",
    mimeType: output.mimeType ?? undefined,
    checksum: output.sourceChecksum,
    contentUrl: assetId ? "/api/v1/assets/" + assetId + "/content" : output.previewUrl ?? undefined,
  };
}

function canvasMaterialNodeKind(material: CanvasMaterial): CanvasNode["kind"] {
  if (material.mediaType === "video") return "video";
  if (material.mediaType === "audio") return "audio";
  if (material.mediaType === "picture") return "image";
  return "asset";
}

function freeMaterialPosition(nodes: readonly CanvasFlowNode[], excludedNodeId?: string): { x: number; y: number } {
  const occupied = nodes
    .filter((node) => node.data.canvasNode.nodeId !== excludedNodeId)
    .map((node) => ({ x: node.position.x, y: node.position.y, width: node.width ?? 336, height: node.height ?? 252 }));
  for (let row = 0; row < 100; row += 1) {
    for (let column = 0; column < 3; column += 1) {
      const candidate = { x: 48 + column * 376, y: 48 + row * 292 };
      const overlaps = occupied.some((entry) => candidate.x < entry.x + entry.width + 24 && candidate.x + 336 + 24 > entry.x && candidate.y < entry.y + entry.height + 24 && candidate.y + 252 + 24 > entry.y);
      if (!overlaps) return candidate;
    }
  }
  return { x: 48, y: 48 + nodes.length * 292 };
}

function isLayoutConflict(error: unknown): boolean {
  if (error instanceof StudioApiError) return error.status === 409 || error.code === "conflict";
  if (!error || typeof error !== "object") return false;
  const record = error as { status?: unknown; code?: unknown };
  return record.status === 409 || record.code === "conflict";
}

function isNotFoundError(error: unknown): boolean {
  if (error instanceof StudioApiError) return error.status === 404 || error.code === "not_found";
  if (!error || typeof error !== "object") return false;
  const record = error as { status?: unknown; code?: unknown };
  return record.status === 404 || record.code === "not_found";
}

/**
 * Durable semantic Canvas editor. React Flow is used only as a projection:
 * semantic mutations go through `/actions`, while drag/viewport changes go
 * through the independent `/layout` CAS endpoint.
 */
export function CanvasWorkspace({ apiClient, canvasId: requestedCanvasId, initialHydration, onOpen, onHandoff, onCanvasChange, onCanvasExit, onOpenProductionGraph, onConvertGroupToStoryboard, onRunStarted, onOpenRuns, capabilityClient, onSelectionAction, selectionActionCapabilities, projectScopeReady = true, presentation = "production-graph", loadAssetMedia, materials = [], imageGenerationApiClient, imageToolsApiClient, imageToolAssets = [], videoApiClient }: CanvasWorkspaceProps) {
  const [hydration, setHydration] = useState<CanvasHydration | undefined>(initialHydration);
  const [canvasChoices, setCanvasChoices] = useState<CanvasDocument[]>([]);
  const [selectedNodeId, setSelectedNodeId] = useState<string>();
  const [selectedNodeIds, setSelectedNodeIds] = useState<string[]>([]);
  const selectedNodeIdsRef = useRef<string[]>([]);
  const [selectedGroupId, setSelectedGroupId] = useState("");
  const selectedGroupIdRef = useRef("");
  selectedGroupIdRef.current = selectedGroupId;
  const [busy, setBusy] = useState(false);
  const [convertingGroup, setConvertingGroup] = useState(false);
  const [loading, setLoading] = useState(!initialHydration);
  const [imageCatalogState, setImageCatalogState] = useState<CanvasImageCatalogState>({ status: "idle" });
  const [videoCatalogState, setVideoCatalogState] = useState<CanvasVideoCatalogState>({ status: "idle" });
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();
  const [history, setHistory] = useState<CanvasRevision[]>([]);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [materialsOpen, setMaterialsOpen] = useState(true);
  const [materialsTab, setMaterialsTab] = useState<ProjectMaterialsTrayTab>("materials");
  const [agentPlanOpen, setAgentPlanOpen] = useState(presentation !== "primary");
  const [agentEditInstruction, setAgentEditInstruction] = useState<string>();
  const [imageBranchPanel, setImageBranchPanel] = useState<{ canvasId: string; projectId?: string; parent: CanvasNode; operation: CanvasImageBranchOperation }>();
  const [imageToolsNode, setImageToolsNode] = useState<CanvasNode>();
  const [videoBranchPanel, setVideoBranchPanel] = useState<{ canvasId: string; projectId?: string; parent: CanvasNode }>();
  const [pendingBranchRecovery, setPendingBranchRecovery] = useState<CanvasBranchRecoveryRecord>();
  const [dialog, setDialog] = useState<CanvasDialogMode>();
  const [draftTitle, setDraftTitle] = useState("");
  const [draftBrief, setDraftBrief] = useState("");
  const [notFound, setNotFound] = useState(false);
  useEffect(() => {
    let active = true;
    const loadCatalog = imageGenerationApiClient?.getImageGenerationCatalog;
    if (!loadCatalog) {
      setImageCatalogState({ status: "unavailable", reason: "Image model catalog is not connected." });
      return () => { active = false; };
    }
    setImageCatalogState({ status: "loading" });
    void Promise.resolve()
      .then(() => loadCatalog())
      .then((catalog) => {
        if (active) setImageCatalogState({ status: "ready", catalog });
      })
      .catch(() => {
        if (active) setImageCatalogState({ status: "error", reason: "Image model catalog could not be loaded." });
      });
    return () => { active = false; };
  }, [imageGenerationApiClient]);
  useEffect(() => {
    let active = true;
    if (!videoApiClient) {
      setVideoCatalogState({ status: "unavailable", reason: "Video registry is not connected." });
      return () => { active = false; };
    }
    setVideoCatalogState({ status: "loading" });
    void Promise.all([videoApiClient.getCapabilities(), videoApiClient.listProfiles()])
      .then(([capabilities, profiles]) => {
        if (active) setVideoCatalogState({ status: "ready", capabilities, profiles });
      })
      .catch(() => {
        if (active) setVideoCatalogState({ status: "error", reason: "Video workflow catalog could not be loaded." });
      });
    return () => { active = false; };
  }, [videoApiClient]);
  const selectNode = useCallback((nodeId: string, options: { toggle?: boolean } = {}) => {
    const current = selectedNodeIdsRef.current;
    const next = options.toggle
      ? current.includes(nodeId) ? current.filter((id) => id !== nodeId) : [...current, nodeId]
      : [nodeId];
    selectedNodeIdsRef.current = next;
    setSelectedNodeIds(next);
    setSelectedNodeId(next.at(-1));
    const selected = new Set(next);
    const projected = flowNodesRef.current.map((node) => ({ ...node, selected: selected.has(node.data.canvasNode.nodeId) }));
    flowNodesRef.current = projected;
    setFlowNodes(projected);
  }, []);
  const selectGroup = useCallback((groupId: string) => {
    selectedGroupIdRef.current = groupId;
    setSelectedGroupId(groupId);
    selectedNodeIdsRef.current = [];
    setSelectedNodeIds([]);
    setSelectedNodeId(undefined);
    const projected = flowNodesRef.current.map((node) => ({ ...node, selected: node.data.canvasGroup?.groupId === groupId }));
    flowNodesRef.current = projected;
    setFlowNodes(projected);
  }, []);
  const nodeActionRef = useRef<(action: CanvasAction) => void>();
  const nodeActionBridge = useCallback((action: CanvasAction) => { nodeActionRef.current?.(action); }, []);
  const groupActionRef = useRef<(groupId: string, action: CanvasGroupFrameAction) => void>();
  const groupActionBridge = useCallback((groupId: string, action: CanvasGroupFrameAction) => { groupActionRef.current?.(groupId, action); }, []);
  const renameGroupRef = useRef<(groupId: string, title: string) => void>();
  const renameGroupBridge = useCallback((groupId: string, title: string) => { renameGroupRef.current?.(groupId, title); }, []);
  const branchIntentRef = useRef<CanvasBranchIntent>();
  const imageBranchIntentRef = useRef<CanvasImageBranchIntent>();
  const videoBranchIntentRef = useRef<CanvasVideoBranchIntent>();
  const branchBusyRef = useRef(false);
  const branchReconcileTargetRef = useRef<CanvasBranchReconcileTarget>();
  const branchReconcileTimerRef = useRef<ReturnType<typeof setTimeout>>();
  const branchReconcileInFlightRef = useRef(false);
  const clearBranchReconcile = useCallback(() => {
    if (branchReconcileTimerRef.current) clearTimeout(branchReconcileTimerRef.current);
    branchReconcileTimerRef.current = undefined;
    branchReconcileTargetRef.current = undefined;
    branchReconcileInFlightRef.current = false;
  }, []);
  const resizeEndHandlerRef = useRef<(nodeId: string, geometry: CanvasNodeResizeGeometry) => void>();
  const resizeEndBridge = useCallback((nodeId: string, geometry: CanvasNodeResizeGeometry) => resizeEndHandlerRef.current?.(nodeId, geometry), []);
  const groupResizeEndHandlerRef = useRef<(groupId: string, geometry: CanvasNodeResizeGeometry) => void>();
  const groupResizeEndBridge = useCallback((groupId: string, geometry: CanvasNodeResizeGeometry) => groupResizeEndHandlerRef.current?.(groupId, geometry), []);
  const layoutEnqueueRef = useRef<(nodes: CanvasFlowNode[], viewport?: Viewport, resized?: LayoutResize) => void>();
  const initialProjection = initialHydration ? projectCanvasGraph(initialHydration.revision.graph, initialHydration.layout, {
    onSelect: selectNode,
    onSelectGroup: selectGroup,
    onAction: nodeActionBridge,
    onGroupAction: groupActionBridge,
    onGroupResizeEnd: groupResizeEndBridge,
    onRenameGroup: renameGroupBridge,
    onResizeEnd: resizeEndBridge,
    selectedGroupId: selectedGroupIdRef.current,
      canConvertGroupToStoryboard: Boolean(onConvertGroupToStoryboard),
    loadAssetMedia,
    presentation,
    resizable: presentation === "primary" && initialHydration.canvas.status !== "archived",
  }) : undefined;
  const [flowNodes, setFlowNodes] = useState<CanvasFlowNode[]>(() => initialProjection?.nodes ?? []);
  const [flowEdges, setFlowEdges] = useState(() => initialProjection?.edges ?? []);
  const [flowResetKey, setFlowResetKey] = useState(0);
  const flowNodesRef = useRef<CanvasFlowNode[]>(initialProjection?.nodes ?? []);
  /** Last server-acknowledged layout.  Its revision is the only CAS base. */
  const layoutAckRef = useRef<CanvasLayout | undefined>(initialHydration?.layout);
  /** Latest explicit gesture waiting for the serial writer. */
  const pendingLayoutRef = useRef<LayoutSnapshot>();
  /** At most one PUT is in flight for a Canvas identity. */
  const layoutWriteInFlightRef = useRef<LayoutSnapshot>();
  /** Original frame position used to move member tiles by the same delta. */
  const groupDragStartRef = useRef<{ groupId: string; x: number; y: number }>();
  /** A transient transport failure pauses the queue until the next gesture. */
  const layoutWritePausedRef = useRef(false);
  /** Coalesces React Flow keyboard position steps into one durable boundary. */
  const keyboardLayoutTimerRef = useRef<ReturnType<typeof setTimeout>>();
  /** Invalidates late responses after unmount or Canvas identity changes. */
  const canvasGenerationRef = useRef(0);
  const mountedRef = useRef(true);
  const conflictRefreshRef = useRef<string>();
  const hydrationRef = useRef(hydration);
  const initialHydrationRef = useRef(initialHydration);
  const createIntentRef = useRef<string>();
  const duplicateIntentRef = useRef<string>();
  const placementBusyRef = useRef(false);
  const placementIntentRef = useRef<{ materialKey: string; intentId: string; baseNodeIds: string[]; addedNodeId?: string; addedRevisionId?: string; addedRevisionChecksum?: string }>();
  const placementLayoutNodeRef = useRef<string>();
  const branchLayoutNodeRef = useRef<string>();
  const handleNodeResizeEnd = useCallback((nodeId: string, geometry: CanvasNodeResizeGeometry) => {
    if (hydrationRef.current?.canvas.status === "archived") return;
    const next = flowNodesRef.current.map((node) => node.data.canvasNode.nodeId === nodeId ? {
      ...node,
      position: { x: geometry.x, y: geometry.y },
      width: geometry.width,
      height: geometry.height,
      measured: { width: geometry.width, height: geometry.height },
    } : node);
    flowNodesRef.current = next;
    setFlowNodes(next);
    layoutEnqueueRef.current?.(next, undefined, { nodeId, geometry });
  }, []);
  resizeEndHandlerRef.current = handleNodeResizeEnd;
  const handleGroupResizeEnd = useCallback((groupId: string, geometry: CanvasNodeResizeGeometry) => {
    if (hydrationRef.current?.canvas.status === "archived") return;
    const next = flowNodesRef.current.map((node) => node.data.canvasGroup?.groupId === groupId ? {
      ...node,
      position: { x: geometry.x, y: geometry.y },
      width: geometry.width,
      height: geometry.height,
      measured: { width: geometry.width, height: geometry.height },
    } : node);
    flowNodesRef.current = next;
    setFlowNodes(next);
    layoutEnqueueRef.current?.(next, undefined, { groupId, geometry });
  }, []);
  groupResizeEndHandlerRef.current = handleGroupResizeEnd;
  hydrationRef.current = hydration;
  initialHydrationRef.current = initialHydration;

  useEffect(() => {
    const active = imageBranchPanel;
    if (!active || !hydration) return;
    const currentParent = hydration.revision.graph.nodes.find((node) => node.nodeId === active.parent.nodeId);
    const previousOutput = active.parent.currentOutput;
    const nextOutput = currentParent?.currentOutput;
    const sourceChanged = previousOutput?.bindingId !== nextOutput?.bindingId
      || previousOutput?.sourceType !== nextOutput?.sourceType
      || previousOutput?.sourceId !== nextOutput?.sourceId
      || previousOutput?.assetId !== nextOutput?.assetId
      || previousOutput?.outputVersionId !== nextOutput?.outputVersionId
      || previousOutput?.sourceChecksum !== nextOutput?.sourceChecksum;
    const canvasChanged = active.canvasId !== hydration.canvas.canvasId || active.projectId !== hydration.canvas.projectId;
    if (!currentParent || sourceChanged || canvasChanged) {
      setImageBranchPanel(undefined);
      imageBranchIntentRef.current = undefined;
    }
  }, [hydration, imageBranchPanel]);

  useEffect(() => {
    const active = videoBranchPanel;
    if (!active || !hydration) return;
    const currentParent = hydration.revision.graph.nodes.find((node) => node.nodeId === active.parent.nodeId);
    const previousOutput = active.parent.currentOutput;
    const nextOutput = currentParent?.currentOutput;
    const sourceChanged = previousOutput?.bindingId !== nextOutput?.bindingId
      || previousOutput?.sourceType !== nextOutput?.sourceType
      || previousOutput?.sourceId !== nextOutput?.sourceId
      || previousOutput?.assetId !== nextOutput?.assetId
      || previousOutput?.outputVersionId !== nextOutput?.outputVersionId
      || previousOutput?.sourceChecksum !== nextOutput?.sourceChecksum;
    const canvasChanged = active.canvasId !== hydration.canvas.canvasId || active.projectId !== hydration.canvas.projectId;
    if (!currentParent || sourceChanged || canvasChanged) {
      setVideoBranchPanel(undefined);
      videoBranchIntentRef.current = undefined;
    }
  }, [hydration, videoBranchPanel]);

  useEffect(() => {
    if (!hydration) {
      setPendingBranchRecovery(undefined);
      return;
    }
    const rows = readBranchRecoveries(hydration.canvas.canvasId, hydration.canvas.projectId);
    let winner: CanvasBranchRecoveryRecord | undefined;
    rows.forEach((row) => {
      const parent = hydration.revision.graph.nodes.find((node) => node.nodeId === row.parentNodeId);
      if (!parent) return;
      if (!sameBranchSource(row, parent)) {
        removeBranchRecovery(row);
        return;
      }
      if (!winner) winner = row;
    });
    setPendingBranchRecovery(winner);
  }, [hydration]);

  const publishHydration = useCallback((next: CanvasHydration, options: { resetLayout?: boolean; resetFlowViewport?: boolean; history?: "push" | "replace" } = {}) => {
    const current = hydrationRef.current;
    const canvasChanged = current?.canvas.canvasId !== next.canvas.canvasId;
    if (canvasChanged) {
      selectedNodeIdsRef.current = [];
      setSelectedNodeIds([]);
      setSelectedNodeId(undefined);
      selectedGroupIdRef.current = "";
      setSelectedGroupId("");
    } else {
      const validIds = new Set(next.revision.graph.nodes.map((node) => node.nodeId));
      const retained = selectedNodeIdsRef.current.filter((id) => validIds.has(id));
      if (retained.length !== selectedNodeIdsRef.current.length) {
        selectedNodeIdsRef.current = retained;
        setSelectedNodeIds(retained);
        setSelectedNodeId(retained.at(-1));
      }
      const validGroupIds = new Set(next.revision.graph.groups.map((group) => group.groupId));
      if (selectedGroupIdRef.current && !validGroupIds.has(selectedGroupIdRef.current)) {
        selectedGroupIdRef.current = "";
        setSelectedGroupId("");
      }
    }
    const resetLayout = options.resetLayout !== false || canvasChanged;
    if (resetLayout) {
      layoutAckRef.current = next.layout;
      pendingLayoutRef.current = undefined;
      layoutWritePausedRef.current = false;
      conflictRefreshRef.current = undefined;
    }
    if (options.resetFlowViewport) setFlowResetKey((key) => key + 1);
    const projectedLayout = resetLayout
      ? next.layout
      : pendingLayoutRef.current?.layout ?? layoutWriteInFlightRef.current?.layout ?? layoutAckRef.current ?? next.layout;
    const hydrated = projectedLayout === next.layout ? next : { ...next, layout: projectedLayout };
    hydrationRef.current = hydrated;
    setHydration(hydrated);
    const projection = projectCanvasGraph(next.revision.graph, projectedLayout, {
      onSelect: selectNode,
      onSelectGroup: selectGroup,
      onAction: nodeActionBridge,
      onGroupAction: groupActionBridge,
      onGroupResizeEnd: groupResizeEndBridge,
      onRenameGroup: renameGroupBridge,
      onResizeEnd: resizeEndBridge,
      selectedGroupId: selectedGroupIdRef.current,
      canConvertGroupToStoryboard: Boolean(onConvertGroupToStoryboard),
      loadAssetMedia,
      presentation,
      resizable: presentation === "primary" && next.canvas.status !== "archived",
    });
    const selectedProjection = markSelectedNodes(projection.nodes, selectedNodeIdsRef.current, selectedGroupIdRef.current);
    flowNodesRef.current = selectedProjection;
    setFlowNodes(selectedProjection);
    setFlowEdges(projection.edges);
    onCanvasChange?.(hydrated, { history: options.history ?? "replace" });
  }, [groupActionBridge, groupResizeEndBridge, loadAssetMedia, nodeActionBridge, onCanvasChange, onConvertGroupToStoryboard, presentation, renameGroupBridge, resizeEndBridge, selectGroup, selectNode]);

  const beginCanvasTransition = useCallback(() => {
    if (keyboardLayoutTimerRef.current) clearTimeout(keyboardLayoutTimerRef.current);
    keyboardLayoutTimerRef.current = undefined;
    canvasGenerationRef.current += 1;
    pendingLayoutRef.current = undefined;
    // A request belonging to the previous identity may still settle.  Clear
    // the active marker so the new identity can write immediately; the late
    // response is ignored by the generation check in the writer.
    layoutWriteInFlightRef.current = undefined;
    groupDragStartRef.current = undefined;
    layoutWritePausedRef.current = false;
    layoutAckRef.current = undefined;
    conflictRefreshRef.current = undefined;
    selectedNodeIdsRef.current = [];
    setSelectedNodeIds([]);
    setSelectedNodeId(undefined);
    placementIntentRef.current = undefined;
    placementLayoutNodeRef.current = undefined;
    branchIntentRef.current = undefined;
    imageBranchIntentRef.current = undefined;
    videoBranchIntentRef.current = undefined;
    branchLayoutNodeRef.current = undefined;
    setImageBranchPanel(undefined);
    setVideoBranchPanel(undefined);
    setPendingBranchRecovery(undefined);
    clearBranchReconcile();
    setBusy(false);
    return canvasGenerationRef.current;
  }, [clearBranchReconcile]);

  const clearHydration = useCallback(() => {
    hydrationRef.current = undefined;
    setHydration(undefined);
    setSelectedNodeId(undefined);
    selectedNodeIdsRef.current = [];
    setSelectedNodeIds([]);
    placementIntentRef.current = undefined;
    placementLayoutNodeRef.current = undefined;
    branchIntentRef.current = undefined;
    imageBranchIntentRef.current = undefined;
    videoBranchIntentRef.current = undefined;
    branchLayoutNodeRef.current = undefined;
    setImageBranchPanel(undefined);
    setVideoBranchPanel(undefined);
    setPendingBranchRecovery(undefined);
    clearBranchReconcile();
    selectedGroupIdRef.current = "";
    setSelectedGroupId("");
    flowNodesRef.current = [];
    setFlowNodes([]);
    setFlowEdges([]);
  }, [clearBranchReconcile]);

  const loadCanvas = useCallback(async () => {
    const generation = beginCanvasTransition();
    const providedHydration = initialHydrationRef.current;
    if (providedHydration && (!requestedCanvasId || providedHydration.canvas.canvasId === requestedCanvasId)) {
      if (!mountedRef.current || canvasGenerationRef.current !== generation) return;
      publishHydration(providedHydration);
      setCanvasChoices([]);
      setLoading(false);
      return;
    }
    setLoading(true); setError(undefined); setNotFound(false);
    try {
      if (requestedCanvasId) {
        const loaded = await apiClient.getCanvas(requestedCanvasId);
        if (!mountedRef.current || canvasGenerationRef.current !== generation) return;
        publishHydration(loaded);
        setCanvasChoices([]);
      } else {
        clearHydration();
        const choices = apiClient.listCanvases ? await apiClient.listCanvases() : [];
        if (!mountedRef.current || canvasGenerationRef.current !== generation) return;
        setCanvasChoices(choices);
      }
    } catch (reason: unknown) {
      if (mountedRef.current && canvasGenerationRef.current === generation) {
        clearHydration();
        if (requestedCanvasId && isNotFoundError(reason)) setNotFound(true);
        else setError("Canvas could not be loaded. Check the API and try again.");
      }
    }
    finally {
      if (mountedRef.current && canvasGenerationRef.current === generation) setLoading(false);
    }
  }, [apiClient, beginCanvasTransition, clearHydration, publishHydration, requestedCanvasId]);

  // Parent state is updated with the acknowledged layout after every PUT.  Do
  // not treat that same-Canvas hydration object as a new load request (which
  // would clear an overlapping pending gesture); only a Canvas/revision
  // identity change re-runs the loader.
  const loadIdentity = `${requestedCanvasId ?? ""}:${initialHydration?.canvas.canvasId ?? ""}:${initialHydration?.revision.revisionId ?? ""}`;
  const previousLoadIdentityRef = useRef<string>();
  useEffect(() => {
    const provided = initialHydrationRef.current;
    const current = hydrationRef.current;
    const sameCurrentHydration = Boolean(provided && current
      && (!requestedCanvasId || provided.canvas.canvasId === requestedCanvasId)
      && current.canvas.canvasId === provided.canvas.canvasId
      && current.revision.revisionId === provided.revision.revisionId);
    // The component already published this exact semantic revision (including
    // the layout acknowledgement) and only received a parent rerender.
    if (sameCurrentHydration) {
      previousLoadIdentityRef.current = loadIdentity;
      return;
    }
    if (previousLoadIdentityRef.current === loadIdentity && hydrationRef.current) return;
    previousLoadIdentityRef.current = loadIdentity;
    void loadCanvas();
  }, [loadCanvas, loadIdentity, requestedCanvasId]);

  useEffect(() => {
    const current = hydrationRef.current;
    if (!current) return;
    const projection = projectCanvasGraph(current.revision.graph, current.layout, {
      onSelect: selectNode,
      onSelectGroup: selectGroup,
      onGroupAction: groupActionBridge,
      onGroupResizeEnd: groupResizeEndBridge,
      onRenameGroup: renameGroupBridge,
      onAction: nodeActionBridge,
      onResizeEnd: resizeEndBridge,
      selectedGroupId: selectedGroupIdRef.current,
      canConvertGroupToStoryboard: Boolean(onConvertGroupToStoryboard),
      loadAssetMedia,
      presentation,
      resizable: presentation === "primary" && current.canvas.status !== "archived",
    });
    const selectedProjection = markSelectedNodes(projection.nodes, selectedNodeIdsRef.current, selectedGroupIdRef.current);
    flowNodesRef.current = selectedProjection;
    setFlowNodes(selectedProjection);
    setFlowEdges(projection.edges);
  }, [groupActionBridge, groupResizeEndBridge, loadAssetMedia, nodeActionBridge, onConvertGroupToStoryboard, presentation, renameGroupBridge, resizeEndBridge, selectGroup, selectNode]);

  const openCanvas = useCallback(async (canvasId: string) => {
    const generation = beginCanvasTransition();
    setLoading(true); setError(undefined); setNotFound(false);
    try {
      const loaded = await apiClient.getCanvas(canvasId);
      if (!mountedRef.current || canvasGenerationRef.current !== generation) return;
      publishHydration(loaded, { history: "push" });
      setCanvasChoices([]);
    } catch {
      if (mountedRef.current && canvasGenerationRef.current === generation) setError("Canvas could not be loaded. Check the API and try again.");
    }
    finally {
      if (mountedRef.current && canvasGenerationRef.current === generation) setLoading(false);
    }
  }, [apiClient, beginCanvasTransition, publishHydration]);

  const createCanvas = useCallback(async () => {
    const title = draftTitle.trim();
    if (!title) return;
    const generation = beginCanvasTransition();
    setBusy(true); setError(undefined); setNotice(undefined); setNotFound(false);
    try {
      const idempotencyKey = createIntentRef.current ?? `canvas-create-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
      createIntentRef.current = idempotencyKey;
      const created = await apiClient.createCanvas({ title, brief: draftBrief.trim(), idempotencyKey });
      if (!mountedRef.current || canvasGenerationRef.current !== generation) return;
      if (isHydration(created)) publishHydration(created, { history: "push" });
      else {
        const loaded = await apiClient.getCanvas(created.canvasId);
        if (!mountedRef.current || canvasGenerationRef.current !== generation) return;
        publishHydration(loaded, { history: "push" });
      }
      createIntentRef.current = undefined;
      setDialog(undefined);
      setCanvasChoices([]);
    } catch {
      if (mountedRef.current && canvasGenerationRef.current === generation) setError("Canvas could not be created. Check the API and try again.");
    }
    finally {
      if (mountedRef.current && canvasGenerationRef.current === generation) setBusy(false);
    }
  }, [apiClient, beginCanvasTransition, draftBrief, draftTitle, publishHydration]);

  const refreshAfterLayoutConflict = useCallback(async (write: LayoutSnapshot) => {
    const refreshKey = `${write.canvasId}:${write.generation}`;
    if (conflictRefreshRef.current === refreshKey) return;
    conflictRefreshRef.current = refreshKey;
    pendingLayoutRef.current = undefined;
    try {
      const latest = await apiClient.getCanvas(write.canvasId);
      if (!mountedRef.current || canvasGenerationRef.current !== write.generation || hydrationRef.current?.canvas.canvasId !== write.canvasId) return;
      // A stale layout must never be replayed over the server winner.  The
      // authoritative hydration is shown and the local pending snapshot is
      // discarded, leaving the next gesture to start from this revision.
      publishHydration(latest, { resetFlowViewport: true });
      setNotice("Canvas layout changed elsewhere; the latest layout was loaded. Local changes were not overwritten.");
    } catch {
      if (mountedRef.current && canvasGenerationRef.current === write.generation && hydrationRef.current?.canvas.canvasId === write.canvasId) setNotice("Canvas layout changed elsewhere; reload before trying again.");
    }
    finally {
      if (conflictRefreshRef.current === refreshKey) conflictRefreshRef.current = undefined;
    }
  }, [apiClient, publishHydration]);

  /** Rehydrate a queued/running branch until its canonical terminal state is
   * visible. Layout CAS state stays client-owned through resetLayout:false. */
  const reconcileCanvasBranch = useCallback((canvasId: string, nodeId: string, generation: number, projectId?: string) => {
    const existing = branchReconcileTargetRef.current;
    if (existing && existing.canvasId === canvasId && existing.projectId === projectId && existing.nodeId === nodeId && existing.generation === generation && (branchReconcileTimerRef.current || branchReconcileInFlightRef.current)) return;
    if (branchReconcileTimerRef.current) clearTimeout(branchReconcileTimerRef.current);
    branchReconcileTimerRef.current = undefined;
    branchReconcileTargetRef.current = { canvasId, projectId, nodeId, generation, attempts: 0 };

    const poll = async (): Promise<void> => {
      const target = branchReconcileTargetRef.current;
      if (!target || target.canvasId !== canvasId || target.projectId !== projectId || target.nodeId !== nodeId || target.generation !== generation) return;
      if (!mountedRef.current || canvasGenerationRef.current !== generation || hydrationRef.current?.canvas.canvasId !== canvasId || hydrationRef.current?.canvas.projectId !== projectId) {
        clearBranchReconcile();
        return;
      }
      if (branchReconcileInFlightRef.current) return;
      branchReconcileInFlightRef.current = true;
      let next: CanvasHydration | undefined;
      try {
        next = await apiClient.getCanvas(canvasId);
      } catch {
        // A transient read failure consumes one bounded attempt. The next
        // scheduled read is the explicit recovery boundary.
      } finally {
        branchReconcileInFlightRef.current = false;
      }
      const currentTarget = branchReconcileTargetRef.current;
      if (!currentTarget || currentTarget.canvasId !== canvasId || currentTarget.projectId !== projectId || currentTarget.nodeId !== nodeId || currentTarget.generation !== generation) return;
      if (!mountedRef.current || canvasGenerationRef.current !== generation || hydrationRef.current?.canvas.canvasId !== canvasId || hydrationRef.current?.canvas.projectId !== projectId) {
        clearBranchReconcile();
        return;
      }
      currentTarget.attempts += 1;
      if (next) {
        const current = hydrationRef.current;
        if (!current || current.canvas.canvasId !== canvasId || current.revision.revision <= next.revision.revision) {
          publishHydration(next, { resetLayout: false });
        }
        const child = next.revision.graph.nodes.find((node) => node.nodeId === nodeId);
        if (child && (child.status === "queued" || child.status === "running")) {
          if (currentTarget.attempts >= CANVAS_BRANCH_RECONCILE_MAX_ATTEMPTS) {
            clearBranchReconcile();
            return;
          }
          branchReconcileTimerRef.current = setTimeout(() => {
            branchReconcileTimerRef.current = undefined;
            void poll();
          }, CANVAS_BRANCH_RECONCILE_INTERVAL_MS);
          return;
        }
        // Terminal success, review, failed, cancelled, or quarantined state
        // is now represented by the canonical Canvas snapshot.
        const terminalChild = next.revision.graph.nodes.find((node) => node.nodeId === nodeId);
        const terminalOperation = terminalChild?.payload?.branch_operation;
        const sourceEdge = next.revision.graph.edges.find((edge) => edge.targetNodeId === nodeId && edge.relation === "edit_input");
        const recoveredRows = readBranchRecoveries(canvasId, next.canvas.projectId).filter((row) => row.childNodeId === nodeId
          || (row.childNodeId === undefined && row.operation === terminalOperation && row.parentNodeId === sourceEdge?.sourceNodeId));
        recoveredRows.forEach(removeBranchRecovery);
        if (recoveredRows.length > 0) setPendingBranchRecovery((currentRecovery) => currentRecovery && recoveredRows.some((row) => row.intentId === currentRecovery.intentId) ? undefined : currentRecovery);
        clearBranchReconcile();
        return;
      }
      if (currentTarget.attempts >= CANVAS_BRANCH_RECONCILE_MAX_ATTEMPTS) {
        clearBranchReconcile();
        return;
      }
      branchReconcileTimerRef.current = setTimeout(() => {
        branchReconcileTimerRef.current = undefined;
        void poll();
      }, CANVAS_BRANCH_RECONCILE_INTERVAL_MS);
    };
    void poll();
  }, [apiClient, clearBranchReconcile, publishHydration]);

  useEffect(() => {
    const current = hydration;
    if (!current) {
      clearBranchReconcile();
      return;
    }
    const activeBranch = current.revision.graph.nodes.find((node) => {
      const operation = node.payload?.branch_operation;
      const branchTitle = [" · Inpaint branch", " · AI edit branch", " · Variation branch", " · Edit branch", " · Video branch"].some((suffix) => node.title.endsWith(suffix));
      return (operation === "inpaint" || operation === "ai_edit" || operation === "variation" || operation === "region_edit" || operation === "video_i2va" || branchTitle || (agentPlanOpen && node.execution && node.execution.kind !== "manual")) && (node.status === "queued" || node.status === "running");
    });
    if (activeBranch) reconcileCanvasBranch(current.canvas.canvasId, activeBranch.nodeId, canvasGenerationRef.current, current.canvas.projectId);
    else if (branchReconcileTargetRef.current?.canvasId === current.canvas.canvasId && branchReconcileTargetRef.current?.projectId === current.canvas.projectId) clearBranchReconcile();
  }, [agentPlanOpen, clearBranchReconcile, hydration, reconcileCanvasBranch]);

  // Primary tiles use this bridge for explicit candidate review actions while
  // the workspace keeps the semantic CAS and idempotency authority.
  nodeActionRef.current = (action) => { void commitAction(action); };

  /**
   * Create an adjacent semantic child for an adopted/executable parent. The
   * branch is intentionally a small orchestration over existing Canvas
   * actions; no provider or queue is created here.
   */
  const branchFromSelection = useCallback(async (action: Extract<CanvasSelectionToolbarAction, "edit" | "variation" | "create-video">, parent: CanvasNode) => {
    if (branchBusyRef.current) return true;
    const current = hydrationRef.current;
    if (!current) return true;
    if (!projectScopeReady) {
      setNotice("Current Project scope is unavailable; reconnect before branching.");
      return true;
    }
    if (current.canvas.status === "archived") {
      setNotice("Archived Canvas — restore it before creating a branch.");
      return true;
    }
    const execution = parent.execution;
    if (!execution || !canStartCanvasBranch(action, parent)) {
      // A node without a verified execution binding remains available to the
      // existing Create surface; do not fabricate a Canvas execution here.
      return false;
    }

    branchBusyRef.current = true;
    const generation = canvasGenerationRef.current;
    const canvasId = current.canvas.canvasId;
    const projectId = current.canvas.projectId;
    const retained = branchIntentRef.current?.canvasId === canvasId && branchIntentRef.current.parentNodeId === parent.nodeId && branchIntentRef.current.action === action
      ? branchIntentRef.current
      : undefined;
    const intent: CanvasBranchIntent = retained ?? {
      canvasId,
      action,
      parentNodeId: parent.nodeId,
      intentId: typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? crypto.randomUUID()
        : `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`,
      baseNodeIds: current.revision.graph.nodes.map((node) => node.nodeId),
    };
    branchIntentRef.current = intent;
    const isCurrent = () => mountedRef.current
      && canvasGenerationRef.current === generation
      && hydrationRef.current?.canvas.canvasId === canvasId;
    const publishAction = (result: CanvasActionResult | CanvasHydration, base: CanvasHydration, actionForRun?: CanvasAction): CanvasHydration => {
      const next = hydrationFromAction(result, base);
      const startedRunId = actionForRun ? runIdFromCanvasAction(actionForRun, result, next) : undefined;
      if (startedRunId) onRunStarted?.(startedRunId);
      publishHydration(next, { resetLayout: false });
      return next;
    };
    const actionKey = (step: "add" | "connect" | "generate") => `canvas-branch:${intent.intentId}:${step}`;
    const childKind = branchNodeKind(action, parent);
    const childTitle = branchNodeTitle(parent.title, action);
    setBusy(true);
    setError(undefined);
    setNotice(undefined);
    try {
      let state = hydrationRef.current ?? current;
      let childId = intent.childNodeId;
      if (childId) {
        state = await apiClient.getCanvas(canvasId);
        if (!isCurrent()) return true;
        if (!state.revision.graph.nodes.some((node) => node.nodeId === childId)) {
          branchIntentRef.current = { ...intent, childNodeId: undefined, addRevisionId: undefined, addRevisionChecksum: undefined, baseNodeIds: state.revision.graph.nodes.map((node) => node.nodeId) };
          childId = undefined;
        }
      }
      if (!childId) {
        const baseNodeIds = new Set(intent.baseNodeIds);
        const addInput = {
          action: {
            actionType: "add_node" as const,
            payload: {
              node: {
                kind: childKind,
                title: childTitle,
                instruction: parent.instruction ?? parent.title,
                execution: wireExecution(execution),
              },
            },
          },
          expectedRevisionId: state.revision.revisionId,
          expectedRevisionChecksum: state.revision.checksum,
          idempotencyKey: actionKey("add"),
        };
        // A transport response can be lost after the server commits the add.
        // Replay the exact body, pins, and idempotency key first; the durable
        // winner response is the only authority from which to derive child ID.
        let addResult: CanvasActionResult | CanvasHydration;
        try {
          addResult = await apiClient.createAction(canvasId, addInput);
        } catch {
          addResult = await apiClient.createAction(canvasId, addInput);
        }
        if (!isCurrent()) return true;
        if (!childId) {
          const addedState = hydrationFromAction(addResult!, state);
          const addedIds = addedState.revision.graph.nodes.map((node) => node.nodeId).filter((nodeId) => !baseNodeIds.has(nodeId));
          if (addedIds.length !== 1) throw new StudioApiError(409, "conflict", "Canvas did not return exactly one branch node winner.");
          childId = addedIds[0];
          intent.childNodeId = childId;
          intent.addRevisionId = addedState.revision.revisionId;
          intent.addRevisionChecksum = addedState.revision.checksum;
          branchIntentRef.current = intent;
          state = publishAction(addResult!, state);
        }
      }
      if (!childId || !isCurrent()) return true;

      const child = state.revision.graph.nodes.find((node) => node.nodeId === childId);
      if (!child) throw new StudioApiError(409, "conflict", "Canvas branch node is no longer available.");
      const linked = state.revision.graph.edges.some((edge) => edge.sourceNodeId === parent.nodeId && edge.targetNodeId === childId && edge.relation === branchRelation(action));
      if (!linked) {
        try {
          const connectResult = await apiClient.createAction(canvasId, {
            action: { actionType: "connect", nodeId: parent.nodeId, targetNodeId: childId, payload: { relation: branchRelation(action), sourceSlot: "output", targetSlot: "input" } },
            expectedRevisionId: state.revision.revisionId,
            expectedRevisionChecksum: state.revision.checksum,
            idempotencyKey: actionKey("connect"),
          });
          if (!isCurrent()) return true;
          state = publishAction(connectResult, state);
        } catch (error: unknown) {
          const recovered = await apiClient.getCanvas(canvasId).catch(() => undefined);
          const recoveredLinked = recovered?.revision.graph.edges.some((edge) => edge.sourceNodeId === parent.nodeId && edge.targetNodeId === childId && edge.relation === branchRelation(action));
          if (recovered && recoveredLinked) state = publishAction(recovered, state);
          else throw error;
        }
      }

      const latestChild = state.revision.graph.nodes.find((node) => node.nodeId === childId);
      if (!latestChild) throw new StudioApiError(409, "conflict", "Canvas branch node is no longer available.");
      if (latestChild.status !== "queued" && latestChild.status !== "running") {
        const generateInput = {
          action: { actionType: "generate" as const, nodeId: childId, payload: { request: latestChild.instruction || childTitle, purpose: childKind } },
          expectedRevisionId: state.revision.revisionId,
          expectedRevisionChecksum: state.revision.checksum,
          idempotencyKey: actionKey("generate"),
        };
        try {
          const generateResult = await apiClient.createAction(canvasId, generateInput);
          if (!isCurrent()) return true;
          state = publishAction(generateResult, state, generateInput.action);
        } catch {
          // A lost response must be resolved through the durable action
          // receipt, never by inferring success from mutable child status.
          const replayed = await apiClient.createAction(canvasId, generateInput);
          if (!isCurrent()) return true;
          state = publishAction(replayed, state, generateInput.action);
        }
      }

      const projection = projectCanvasGraph(state.revision.graph, state.layout, {
        onSelect: selectNode,
        onSelectGroup: selectGroup,
        onGroupAction: groupActionBridge,
        onGroupResizeEnd: groupResizeEndBridge,
        onRenameGroup: renameGroupBridge,
        onAction: nodeActionBridge,
        onResizeEnd: resizeEndBridge,
        selectedGroupId: selectedGroupIdRef.current,
      canConvertGroupToStoryboard: Boolean(onConvertGroupToStoryboard),
        loadAssetMedia,
        presentation,
        resizable: presentation === "primary" && state.canvas.status !== "archived",
      });
      const childProjection = projection.nodes.find((node) => node.data.canvasNode.nodeId === childId);
      if (!childProjection) throw new StudioApiError(409, "conflict", "Canvas branch projection is unavailable.");
      const placementNodes = projection.nodes.map((node) => ({
        nodeId: node.data.canvasNode.nodeId,
        position: node.position,
        width: node.width,
        height: node.height,
      }));
      const position = adjacentCanvasNodePosition(placementNodes, parent.nodeId, childId, { width: childProjection.width ?? undefined, height: childProjection.height ?? undefined });
      if (!position) {
        setNotice("No safe adjacent Canvas slot is available. The child branch remains reviewable; move a node and retry placement.");
        return true;
      }
      const positioned = markSelectedNodes(projection.nodes.map((node) => node.data.canvasNode.nodeId === childId ? { ...node, position } : node), selectedNodeIdsRef.current, selectedGroupIdRef.current);
      flowNodesRef.current = positioned;
      setFlowNodes(positioned);
      setFlowEdges(projection.edges);
      branchLayoutNodeRef.current = childId;
      layoutEnqueueRef.current?.(positioned);
      selectNode(childId);
      const finalChild = state.revision.graph.nodes.find((node) => node.nodeId === childId);
      if (finalChild && (finalChild.status === "queued" || finalChild.status === "running")) reconcileCanvasBranch(canvasId, childId, generation, projectId);
      setNotice(`${childTitle} created beside ${parent.title}. Review the candidate before adopting it.`);
      return true;
    } catch (reason: unknown) {
      if (!isCurrent()) return true;
      if (isLayoutConflict(reason)) {
        try {
          const latest = await apiClient.getCanvas(canvasId);
          if (isCurrent()) {
            const intentNow = branchIntentRef.current;
            if (intentNow && !intentNow.childNodeId) intentNow.baseNodeIds = latest.revision.graph.nodes.map((node) => node.nodeId);
            publishHydration(latest, { resetFlowViewport: true });
          }
        } catch { /* keep the conflict notice */ }
        setNotice("Branch paused because the Canvas changed. Review the latest Canvas and retry.");
      } else if (reason instanceof StudioApiError && reason.status >= 500) {
        setNotice("The existing generation service is unavailable. The child branch remains a draft; no fallback provider was used.");
      } else {
        setError("The child branch could not be created. No unapproved output was adopted.");
      }
      return true;
    } finally {
      if (isCurrent()) setBusy(false);
      branchBusyRef.current = false;
    }
  }, [apiClient, groupActionBridge, groupResizeEndBridge, loadAssetMedia, nodeActionBridge, onConvertGroupToStoryboard, onRunStarted, presentation, projectScopeReady, publishHydration, reconcileCanvasBranch, renameGroupBridge, resizeEndBridge, selectGroup, selectNode]);

  /**
   * Submit a Primary image branch. The panel returns a semantic draft; this
   * orchestration owns upload, Canvas add/generate actions, response-loss
   * replay, child identity, and durable placement.
   */
  const branchFromImageDraft = useCallback(async (draft: CanvasImageBranchSubmit, parent: CanvasNode) => {
    if (branchBusyRef.current) return;
    const current = hydrationRef.current;
    if (!current) throw new Error("Canvas is unavailable.");
    if (!projectScopeReady) throw new Error("Current Project scope is unavailable; reconnect before branching.");
    if (current.canvas.status === "archived") throw new Error("Archived Canvas — restore it before creating a branch.");
    if (!isImageBranchParent(parent)) throw new Error("Image branches are available only for image Canvas sources.");
    if (!parent.currentOutput || parent.status === "stale" || parent.staleInputs?.length) throw new Error("The selected source is stale or has no adopted output.");
    if (!imageGenerationApiClient) throw new Error("The image generation service is unavailable.");
    const pendingImageRecovery = imageBranchIntentRef.current?.pendingRecovery;
    if (draft.operation === "inpaint" && !draft.maskFile && !pendingImageRecovery?.maskAssetId) throw new Error("An inpaint mask is required.");

    branchBusyRef.current = true;
    const generation = canvasGenerationRef.current;
    const canvasId = current.canvas.canvasId;
    const projectId = current.canvas.projectId;
    const parentBindingId = parent.currentOutput.bindingId;
    const parentSourceType = parent.currentOutput.sourceType;
    const parentSourceId = parent.currentOutput.sourceId;
    const parentAssetId = parent.currentOutput.assetId;
    const parentOutputVersionId = parent.currentOutput.outputVersionId;
    const parentSourceChecksum = parent.currentOutput.sourceChecksum;
    const retained = imageBranchIntentRef.current;
    let draftFingerprint: string;
    try {
      draftFingerprint = await imageBranchDraftFingerprint(draft, parent);
      // A recovered inpaint intent cannot retain mask bytes in sessionStorage.
      // Its server-owned mask Asset identity and stored digest remain the
      // exact replay fence when the user resumes after reload.
      if (!draft.maskFile && retained?.pendingRecovery?.maskAssetId && retained.draftFingerprint) draftFingerprint = retained.draftFingerprint;
    } catch (reason: unknown) {
      branchBusyRef.current = false;
      throw reason instanceof Error ? reason : new Error("The image mask could not be fingerprinted.");
    }
    const intent: CanvasImageBranchIntent = retained
      && retained.canvasId === canvasId
      && retained.parentNodeId === parent.nodeId
      && retained.operation === draft.operation
      && retained.sourceBindingId === parentBindingId
      && retained.sourceType === parentSourceType
      && retained.sourceId === parentSourceId
      && retained.assetId === parentAssetId
      && retained.outputVersionId === parentOutputVersionId
      && retained.sourceChecksum === parentSourceChecksum
      && retained.draftFingerprint === draftFingerprint
      ? retained
      : {
        canvasId,
        parentNodeId: parent.nodeId,
      operation: draft.operation,
      sourceBindingId: parentBindingId,
      sourceType: parentSourceType,
      sourceId: parentSourceId,
      assetId: parentAssetId,
      outputVersionId: parentOutputVersionId,
      sourceChecksum: parentSourceChecksum,
        draftFingerprint,
        intentId: typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
          ? crypto.randomUUID()
          : `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`,
      };
    imageBranchIntentRef.current = intent;
    const isCurrent = () => mountedRef.current
      && canvasGenerationRef.current === generation
      && hydrationRef.current?.canvas.canvasId === canvasId
      && hydrationRef.current.canvas.projectId === projectId
      && hydrationRef.current.revision.graph.nodes.find((node) => node.nodeId === parent.nodeId)?.currentOutput?.bindingId === parentBindingId
      && hydrationRef.current.revision.graph.nodes.find((node) => node.nodeId === parent.nodeId)?.currentOutput?.sourceType === parentSourceType
      && hydrationRef.current.revision.graph.nodes.find((node) => node.nodeId === parent.nodeId)?.currentOutput?.sourceId === parentSourceId
      && hydrationRef.current.revision.graph.nodes.find((node) => node.nodeId === parent.nodeId)?.currentOutput?.assetId === parentAssetId
      && hydrationRef.current.revision.graph.nodes.find((node) => node.nodeId === parent.nodeId)?.currentOutput?.outputVersionId === parentOutputVersionId
      && hydrationRef.current.revision.graph.nodes.find((node) => node.nodeId === parent.nodeId)?.currentOutput?.sourceChecksum === parentSourceChecksum;
    const actionKey = (step: "add" | "generate") => `canvas-image-branch:${intent.intentId}:${step}`;
    const childTitle = imageBranchNodeTitle(parent.title, draft.operation);
    const publishAction = (result: CanvasActionResult | CanvasHydration, base: CanvasHydration, actionForRun?: CanvasAction): CanvasHydration => {
      const next = hydrationFromAction(result, base);
      const startedRunId = actionForRun ? runIdFromCanvasAction(actionForRun, result, next) : undefined;
      if (startedRunId) onRunStarted?.(startedRunId);
      publishHydration(next, { resetLayout: false });
      return next;
    };
    const childIdFromResult = (result: CanvasActionResult | CanvasHydration, state: CanvasHydration, baseNodeIds: Set<string>): string | undefined => {
      const candidateResult = !isHydration(result) ? result.result : undefined;
      const resultRecord = candidateResult && typeof candidateResult === "object" ? candidateResult as Record<string, unknown> : {};
      const explicit = [resultRecord.child_node_id, resultRecord.childNodeId, resultRecord.node_id, resultRecord.nodeId]
        .find((value): value is string => typeof value === "string" && value.length > 0);
      const graph = hydrationFromAction(result, state).revision.graph;
      if (explicit && explicit !== parent.nodeId && graph.nodes.some((node) => node.nodeId === explicit)) return explicit;
      const added = graph.nodes.filter((node) => !baseNodeIds.has(node.nodeId) && node.nodeId !== parent.nodeId);
      const branchMarked = added.filter((node) => node.payload?.branch_operation === draft.operation);
      if (branchMarked.length === 1) return branchMarked[0].nodeId;
      if (intent.pendingRecovery) {
        const recovered = graph.nodes.filter((node) => node.nodeId !== parent.nodeId
          && node.payload?.branch_operation === draft.operation
          && node.payload?.branch_source_node_id === parent.nodeId
          && node.instruction === draft.instruction
          && node.kind === "image");
        if (recovered.length === 1) return recovered[0].nodeId;
      }
      if (added.length === 1) return added[0].nodeId;
      return undefined;
    };
    const generationSettings = { ...draft.generationSettings };
    const generationParams: Record<string, unknown> = {
      request: draft.instruction,
      generation_settings: generationSettings,
      accept_metered_generation: draft.acceptMeteredGeneration,
    };
    // Dedicated fields are sent only when the selected server control exposed
    // those semantic IDs. Unknown/provider controls stay in the safe settings
    // envelope and are validated by the server catalog.
    if (typeof generationSettings.negative_prompt === "string") generationParams.negative_prompt = generationSettings.negative_prompt;
    if (typeof generationSettings.seed === "number" && Number.isFinite(generationSettings.seed)) generationParams.seed = generationSettings.seed;
    const makeRecoveryRecord = (addRequest: CanvasActionInput, generateRequest?: CanvasActionInput, childNodeId?: string): CanvasBranchRecoveryRecord => ({
      version: 1,
      kind: "image",
      canvasId,
      projectId,
      parentNodeId: parent.nodeId,
      operation: draft.operation,
      intentId: intent.intentId,
      sourceBindingId: parentBindingId,
      sourceType: parentSourceType,
      sourceId: parentSourceId,
      assetId: parentAssetId,
      outputVersionId: parentOutputVersionId,
      sourceChecksum: parentSourceChecksum,
      fingerprint: draftFingerprint,
      instruction: draft.instruction,
      selectionId: draft.selectionId,
      generationSettings: safeRecoverySettings(generationSettings),
      acceptMeteredGeneration: draft.acceptMeteredGeneration,
      ...(intent.maskAssetId ? { maskAssetId: intent.maskAssetId } : {}),
      ...(childNodeId ? { childNodeId } : {}),
      addRequest,
      ...(generateRequest ? { generateRequest } : {}),
      createdAt: intent.pendingRecovery?.createdAt ?? new Date().toISOString(),
    });
    setBusy(true);
    setError(undefined);
    setNotice(undefined);
    try {
      let maskAssetId: string | undefined = intent.maskAssetId;
      if (draft.maskFile && !maskAssetId) {
        if (!imageGenerationApiClient.uploadAsset && !imageGenerationApiClient.uploadAssetWithMetadata) throw new Error("Image mask upload is unavailable.");
        if (imageGenerationApiClient.uploadAsset) {
          maskAssetId = await imageGenerationApiClient.uploadAsset(draft.maskFile, `${childTitle} mask`);
        } else {
          maskAssetId = (await imageGenerationApiClient.uploadAssetWithMetadata!(draft.maskFile, `${childTitle} mask`)).assetId;
        }
        if (!isCurrent()) return;
        if (!maskAssetId) throw new Error("The image mask upload did not return an Asset identity.");
        intent.maskAssetId = maskAssetId;
        imageBranchIntentRef.current = intent;
      }
      if (draft.operation === "inpaint" && !maskAssetId) throw new Error("The image mask upload did not return an Asset identity.");
      let state = hydrationRef.current ?? current;
      let childId = intent.childNodeId;
      if (childId) {
        // A prior add/generate may have committed before its response was
        // lost. Rehydrate the exact winner before considering another add.
        state = await apiClient.getCanvas(canvasId);
        if (!isCurrent()) return;
        if (!state.revision.graph.nodes.some((node) => node.nodeId === childId)) {
          childId = undefined;
          intent.childNodeId = undefined;
          intent.addRevisionId = undefined;
          intent.addRevisionChecksum = undefined;
          imageBranchIntentRef.current = intent;
        }
      }
      if (!childId) {
        const baseNodeIds = new Set(state.revision.graph.nodes.map((node) => node.nodeId));
        const addAction: CanvasAction = {
          actionType: "add_node",
          payload: {
            node: {
              kind: "image",
              title: childTitle,
              instruction: draft.instruction,
              execution: { kind: "image", model_id: draft.selectionId },
            },
            branch_source: {
              source_node_id: parent.nodeId,
              operation: draft.operation,
              ...(maskAssetId ? { mask_asset_id: maskAssetId } : {}),
              ...(draft.regionPlan ? { region_plan: snakeImageRegionPlan(draft.regionPlan) } : {}),
            },
          },
        };
        const addInput: CanvasActionInput = intent.pendingRecovery?.addRequest ?? {
          action: addAction,
          expectedRevisionId: state.revision.revisionId,
          expectedRevisionChecksum: state.revision.checksum,
          idempotencyKey: actionKey("add"),
        };
        const recovery = makeRecoveryRecord(addInput);
        intent.pendingRecovery = recovery;
        imageBranchIntentRef.current = intent;
        // Save the exact semantic request before the first transport call.
        // The mask bytes never enter sessionStorage; only its Asset identity
        // and the content digest in the fingerprint are retained.
        if (!saveBranchRecovery(recovery)) throw new Error("This browser cannot save the pending branch receipt. Reconnect or enable session storage before generating.");
        let addResult: CanvasActionResult | CanvasHydration;
        try {
          addResult = await apiClient.createAction(canvasId, addInput);
        } catch (reason: unknown) {
          if (reason instanceof StudioApiError && reason.status >= 400 && reason.status < 500) throw reason;
          addResult = await apiClient.createAction(canvasId, addInput);
        }
        if (!isCurrent()) return;
        childId = childIdFromResult(addResult, state, baseNodeIds);
        if (!childId) throw new StudioApiError(409, "conflict", "Canvas did not return the image branch child winner.");
        intent.childNodeId = childId;
        const addedState = hydrationFromAction(addResult, state);
        intent.addRevisionId = addedState.revision.revisionId;
        intent.addRevisionChecksum = addedState.revision.checksum;
        imageBranchIntentRef.current = intent;
        const addedRecovery = makeRecoveryRecord(addInput, undefined, childId);
        intent.pendingRecovery = addedRecovery;
        saveBranchRecovery(addedRecovery);
        state = publishAction(addResult, state);
      }

      if (!childId) throw new StudioApiError(409, "conflict", "Canvas image branch child winner is unavailable.");
      let child = state.revision.graph.nodes.find((node) => node.nodeId === childId);
      if (!child) throw new StudioApiError(409, "conflict", "Canvas image branch child is no longer available.");
      if (child.status !== "queued" && child.status !== "running") {
        const generatedAction: CanvasAction = { actionType: "generate", nodeId: childId, payload: generationParams };
        const generateInput: CanvasActionInput = intent.pendingRecovery?.generateRequest ?? {
          action: generatedAction,
          expectedRevisionId: state.revision.revisionId,
          expectedRevisionChecksum: state.revision.checksum,
          idempotencyKey: actionKey("generate"),
        };
        const generateAction = generateInput.action;
        const generateRecovery = makeRecoveryRecord(intent.pendingRecovery?.addRequest ?? {
          action: generatedAction,
          expectedRevisionId: state.revision.revisionId,
          expectedRevisionChecksum: state.revision.checksum,
          idempotencyKey: actionKey("add"),
        }, generateInput, childId);
        intent.pendingRecovery = generateRecovery;
        imageBranchIntentRef.current = intent;
        // Persist the exact Generate request before dispatch so a reload can
        // replay its action receipt instead of allocating another Run.
        if (!saveBranchRecovery(generateRecovery)) throw new Error("This browser cannot save the pending branch receipt. Reconnect or enable session storage before generating.");
        let generateResult: CanvasActionResult | CanvasHydration;
        try {
          generateResult = await apiClient.createAction(canvasId, generateInput);
        } catch (reason: unknown) {
          if (reason instanceof StudioApiError && reason.status >= 400 && reason.status < 500) throw reason;
          generateResult = await apiClient.createAction(canvasId, generateInput);
        }
        if (!isCurrent()) return;
        state = publishAction(generateResult, state, generateAction);
        child = state.revision.graph.nodes.find((node) => node.nodeId === childId);
      }

      const projection = projectCanvasGraph(state.revision.graph, state.layout, {
        onSelect: selectNode,
        onSelectGroup: selectGroup,
        onGroupAction: groupActionBridge,
        onGroupResizeEnd: groupResizeEndBridge,
        onRenameGroup: renameGroupBridge,
        onAction: nodeActionBridge,
        onResizeEnd: resizeEndBridge,
        selectedGroupId: selectedGroupIdRef.current,
        canConvertGroupToStoryboard: Boolean(onConvertGroupToStoryboard),
        loadAssetMedia,
        presentation,
        resizable: presentation === "primary" && state.canvas.status !== "archived",
      });
      const childProjection = projection.nodes.find((node) => node.data.canvasNode.nodeId === childId);
      if (!childProjection) throw new StudioApiError(409, "conflict", "Canvas image branch projection is unavailable.");
      const placementNodes = projection.nodes.map((node) => ({ nodeId: node.data.canvasNode.nodeId, position: node.position, width: node.width, height: node.height }));
      const position = adjacentCanvasNodePosition(placementNodes, parent.nodeId, childId, { width: childProjection.width ?? undefined, height: childProjection.height ?? undefined });
      if (!position) {
        setNotice("No safe adjacent Canvas slot is available. The child branch remains reviewable; move a node and retry placement.");
        return;
      }
      const positioned = markSelectedNodes(projection.nodes.map((node) => node.data.canvasNode.nodeId === childId ? { ...node, position } : node), selectedNodeIdsRef.current, selectedGroupIdRef.current);
      flowNodesRef.current = positioned;
      setFlowNodes(positioned);
      setFlowEdges(projection.edges);
      branchLayoutNodeRef.current = childId;
      layoutEnqueueRef.current?.(positioned);
      selectNode(childId);
      const finalChild = state.revision.graph.nodes.find((node) => node.nodeId === childId);
      if (finalChild && (finalChild.status === "queued" || finalChild.status === "running")) reconcileCanvasBranch(canvasId, childId, generation, projectId);
      if (intent.pendingRecovery) removeBranchRecovery(intent.pendingRecovery);
      intent.pendingRecovery = undefined;
      setPendingBranchRecovery(undefined);
      imageBranchIntentRef.current = undefined;
      setImageBranchPanel(undefined);
      setNotice(`${childTitle} created beside ${parent.title}. The first image result is adopted automatically when it is ready.`);
    } catch (reason: unknown) {
      if (!isCurrent()) return;
      if (isLayoutConflict(reason)) {
        setNotice("Branch paused because the Canvas changed. Review the latest Canvas and retry.");
      } else if (reason instanceof StudioApiError && reason.status >= 500) {
        setNotice("The existing generation service is unavailable. The child branch remains reviewable; no fallback provider was used.");
      }
      throw reason instanceof Error ? reason : new Error("The image branch could not be created.");
    } finally {
      if (mountedRef.current && canvasGenerationRef.current === generation) setBusy(false);
      branchBusyRef.current = false;
    }
  }, [apiClient, groupActionBridge, groupResizeEndBridge, imageGenerationApiClient, loadAssetMedia, nodeActionBridge, onConvertGroupToStoryboard, onRunStarted, presentation, projectScopeReady, publishHydration, reconcileCanvasBranch, renameGroupBridge, resizeEndBridge, selectGroup, selectNode]);

  /**
   * Create a Canvas video child from a protected image output. The Video
   * registry only supplies the verified selector; the Canvas server resolves
   * the live source and runs the existing Video lifecycle behind this action.
   */
  const branchFromVideoDraft = useCallback(async (draft: CanvasVideoBranchSubmit, parent: CanvasNode) => {
    if (branchBusyRef.current) return;
    const current = hydrationRef.current;
    if (!current) throw new Error("Canvas is unavailable.");
    if (!projectScopeReady) throw new Error("Current Project scope is unavailable; reconnect before branching.");
    if (current.canvas.status === "archived") throw new Error("Archived Canvas — restore it before creating a branch.");
    if (!isImageBranchParent(parent)) throw new Error("Video branches require an adopted image Canvas source.");
    if (!parent.currentOutput || parent.status === "stale" || parent.staleInputs?.length) throw new Error("The selected source is stale or has no adopted output.");
    if (!videoApiClient) throw new Error("The Video workflow registry is unavailable.");
    if (!draft.workflowSelectorId || draft.operation !== "video_i2va") throw new Error("A verified local I2VA workflow is required.");

    branchBusyRef.current = true;
    const generation = canvasGenerationRef.current;
    const canvasId = current.canvas.canvasId;
    const projectId = current.canvas.projectId;
    const parentOutput = parent.currentOutput;
    const retained = videoBranchIntentRef.current;
    const sameIntent = retained
      && retained.canvasId === canvasId
      && retained.parentNodeId === parent.nodeId
      && retained.sourceBindingId === parentOutput.bindingId
      && retained.sourceType === parentOutput.sourceType
      && retained.sourceId === parentOutput.sourceId
      && retained.assetId === parentOutput.assetId
      && retained.outputVersionId === parentOutput.outputVersionId
      && retained.sourceChecksum === parentOutput.sourceChecksum
      && retained.workflowSelectorId === draft.workflowSelectorId
      && retained.instruction === draft.instruction
      && JSON.stringify(retained.generationSettings) === JSON.stringify(draft.generationSettings);
    const intent: CanvasVideoBranchIntent = sameIntent ? retained : {
      canvasId,
      parentNodeId: parent.nodeId,
      sourceBindingId: parentOutput.bindingId,
      sourceType: parentOutput.sourceType,
      sourceId: parentOutput.sourceId,
      assetId: parentOutput.assetId,
      outputVersionId: parentOutput.outputVersionId,
      sourceChecksum: parentOutput.sourceChecksum,
      workflowSelectorId: draft.workflowSelectorId,
      instruction: draft.instruction,
      generationSettings: { ...draft.generationSettings },
      intentId: typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? crypto.randomUUID()
        : `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`,
    };
    videoBranchIntentRef.current = intent;
    const isCurrent = () => {
      const latestParent = hydrationRef.current?.revision.graph.nodes.find((node) => node.nodeId === parent.nodeId);
      const latestOutput = latestParent?.currentOutput;
      return mountedRef.current
        && canvasGenerationRef.current === generation
        && hydrationRef.current?.canvas.canvasId === canvasId
        && hydrationRef.current.canvas.projectId === projectId
        && latestOutput?.bindingId === parentOutput.bindingId
        && latestOutput?.sourceType === parentOutput.sourceType
        && latestOutput?.sourceId === parentOutput.sourceId
        && latestOutput?.assetId === parentOutput.assetId
        && latestOutput?.outputVersionId === parentOutput.outputVersionId
        && latestOutput?.sourceChecksum === parentOutput.sourceChecksum;
    };
    const actionKey = (step: "add" | "generate") => `canvas-video-branch:${intent.intentId}:${step}`;
    const childTitle = branchNodeTitle(parent.title, "create-video");
    const videoFingerprint = JSON.stringify({
      parentNodeId: parent.nodeId,
      sourceBindingId: parentOutput.bindingId,
      sourceType: parentOutput.sourceType,
      sourceId: parentOutput.sourceId,
      assetId: parentOutput.assetId,
      outputVersionId: parentOutput.outputVersionId,
      sourceChecksum: parentOutput.sourceChecksum,
      operation: draft.operation,
      instruction: draft.instruction,
      workflowSelectorId: draft.workflowSelectorId,
      generationSettings: Object.fromEntries(Object.entries(draft.generationSettings).sort(([left], [right]) => left.localeCompare(right))),
    });
    const makeRecoveryRecord = (addRequest: CanvasActionInput, generateRequest?: CanvasActionInput, childNodeId?: string): CanvasBranchRecoveryRecord => ({
      version: 1,
      kind: "video",
      canvasId,
      projectId,
      parentNodeId: parent.nodeId,
      operation: "video_i2va",
      intentId: intent.intentId,
      sourceBindingId: parentOutput.bindingId,
      sourceType: parentOutput.sourceType,
      sourceId: parentOutput.sourceId,
      assetId: parentOutput.assetId,
      outputVersionId: parentOutput.outputVersionId,
      sourceChecksum: parentOutput.sourceChecksum,
      fingerprint: videoFingerprint,
      instruction: draft.instruction,
      workflowSelectorId: draft.workflowSelectorId,
      generationSettings: safeRecoverySettings(draft.generationSettings),
      ...(childNodeId ? { childNodeId } : {}),
      addRequest,
      ...(generateRequest ? { generateRequest } : {}),
      createdAt: intent.pendingRecovery?.createdAt ?? new Date().toISOString(),
    });
    const publishAction = (result: CanvasActionResult | CanvasHydration, base: CanvasHydration, actionForRun?: CanvasAction): CanvasHydration => {
      const next = hydrationFromAction(result, base);
      const startedRunId = actionForRun ? runIdFromCanvasAction(actionForRun, result, next) : undefined;
      if (startedRunId) onRunStarted?.(startedRunId);
      publishHydration(next, { resetLayout: false });
      return next;
    };
    const childIdFromResult = (result: CanvasActionResult | CanvasHydration, state: CanvasHydration, baseNodeIds: Set<string>): string | undefined => {
      const candidateResult = !isHydration(result) ? result.result : undefined;
      const resultRecord = candidateResult && typeof candidateResult === "object" ? candidateResult as Record<string, unknown> : {};
      const explicit = [resultRecord.child_node_id, resultRecord.childNodeId, resultRecord.node_id, resultRecord.nodeId]
        .find((value): value is string => typeof value === "string" && value.length > 0);
      const graph = hydrationFromAction(result, state).revision.graph;
      if (explicit && explicit !== parent.nodeId && graph.nodes.some((node) => node.nodeId === explicit)) return explicit;
      const added = graph.nodes.filter((node) => !baseNodeIds.has(node.nodeId) && node.nodeId !== parent.nodeId);
      const branchMarked = added.filter((node) => node.payload?.branch_operation === draft.operation);
      if (branchMarked.length === 1) return branchMarked[0].nodeId;
      if (intent.pendingRecovery) {
        const recovered = graph.nodes.filter((node) => node.nodeId !== parent.nodeId
          && node.payload?.branch_operation === draft.operation
          && node.payload?.branch_source_node_id === parent.nodeId
          && node.instruction === draft.instruction
          && node.kind === "video");
        if (recovered.length === 1) return recovered[0].nodeId;
      }
      return added.length === 1 ? added[0].nodeId : undefined;
    };

    setBusy(true);
    setError(undefined);
    setNotice(undefined);
    try {
      let state = hydrationRef.current ?? current;
      let childId = intent.childNodeId;
      if (childId) {
        state = await apiClient.getCanvas(canvasId);
        if (!isCurrent()) return;
        if (!state.revision.graph.nodes.some((node) => node.nodeId === childId)) {
          childId = undefined;
          intent.childNodeId = undefined;
          intent.addRevisionId = undefined;
          intent.addRevisionChecksum = undefined;
          videoBranchIntentRef.current = intent;
        }
      }
      if (!childId) {
        const baseNodeIds = new Set(state.revision.graph.nodes.map((node) => node.nodeId));
        const addAction: CanvasAction = {
          actionType: "add_node",
          payload: {
            node: {
              kind: "video",
              title: childTitle,
              instruction: draft.instruction,
              execution: { kind: "video", workflow_selector_id: draft.workflowSelectorId },
            },
            branch_source: { source_node_id: parent.nodeId, operation: "video_i2va" },
          },
        };
        const addInput: CanvasActionInput = intent.pendingRecovery?.addRequest ?? {
          action: addAction,
          expectedRevisionId: state.revision.revisionId,
          expectedRevisionChecksum: state.revision.checksum,
          idempotencyKey: actionKey("add"),
        };
        const recovery = makeRecoveryRecord(addInput);
        intent.pendingRecovery = recovery;
        videoBranchIntentRef.current = intent;
        if (!saveBranchRecovery(recovery)) throw new Error("This browser cannot save the pending branch receipt. Reconnect or enable session storage before generating.");
        let addResult: CanvasActionResult | CanvasHydration;
        try {
          addResult = await apiClient.createAction(canvasId, addInput);
        } catch (reason: unknown) {
          if (reason instanceof StudioApiError && reason.status >= 400 && reason.status < 500) throw reason;
          addResult = await apiClient.createAction(canvasId, addInput);
        }
        if (!isCurrent()) return;
        childId = childIdFromResult(addResult, state, baseNodeIds);
        if (!childId) throw new StudioApiError(409, "conflict", "Canvas did not return the video branch child winner.");
        intent.childNodeId = childId;
        const addedState = hydrationFromAction(addResult, state);
        intent.addRevisionId = addedState.revision.revisionId;
        intent.addRevisionChecksum = addedState.revision.checksum;
        videoBranchIntentRef.current = intent;
        const addedRecovery = makeRecoveryRecord(addInput, undefined, childId);
        intent.pendingRecovery = addedRecovery;
        saveBranchRecovery(addedRecovery);
        state = publishAction(addResult, state);
      }
      if (!childId) throw new StudioApiError(409, "conflict", "Canvas video branch child winner is unavailable.");
      let child = state.revision.graph.nodes.find((node) => node.nodeId === childId);
      if (!child) throw new StudioApiError(409, "conflict", "Canvas video branch child is no longer available.");
      const finished = Boolean(child.currentOutput) && (child.status === "accepted" || child.status === "review");
      if (child.status !== "queued" && child.status !== "running" && !finished) {
        const generatedAction: CanvasAction = {
          actionType: "generate",
          nodeId: childId,
          payload: { request: draft.instruction, generation_settings: { ...draft.generationSettings } },
        };
        let generateInput: CanvasActionInput = intent.pendingRecovery?.generateRequest ?? {
          action: generatedAction,
          expectedRevisionId: state.revision.revisionId,
          expectedRevisionChecksum: state.revision.checksum,
          idempotencyKey: actionKey("generate"),
        };
        const generateAction = generateInput.action;
        const generateRecovery = makeRecoveryRecord(intent.pendingRecovery?.addRequest ?? {
          action: generatedAction,
          expectedRevisionId: state.revision.revisionId,
          expectedRevisionChecksum: state.revision.checksum,
          idempotencyKey: actionKey("add"),
        }, generateInput, childId);
        intent.pendingRecovery = generateRecovery;
        videoBranchIntentRef.current = intent;
        if (!saveBranchRecovery(generateRecovery)) throw new Error("This browser cannot save the pending branch receipt. Reconnect or enable session storage before generating.");
        const submitExact = async (input: CanvasActionInput): Promise<CanvasActionResult | CanvasHydration> => {
          try { return await apiClient.createAction(canvasId, input); }
          catch (reason: unknown) {
            if (reason instanceof StudioApiError && reason.status >= 400 && reason.status < 500) throw reason;
            return apiClient.createAction(canvasId, input);
          }
        };
        let generateResult: CanvasActionResult | CanvasHydration;
        try { generateResult = await submitExact(generateInput); }
        catch (reason: unknown) {
          const savedSettings = safeRecoverySettings(generateInput.action.payload?.generation_settings);
          // この専用応答だけが旧payloadの確定拒否とlifecycle/Run未作成を保証する。
          // 409・通信失敗・部分commitは元payload/keyの照合を維持する。
          if (!(reason instanceof StudioApiError) || reason.status !== 422 || reason.code !== "canvas_video_legacy_settings_rejected" || savedSettings.denoise !== 1 || !isCurrent()) throw reason;
          const normalizedSettings = Object.fromEntries(Object.entries(savedSettings).filter(([key]) => key !== "denoise"));
          generateInput = { ...generateInput, action: { ...generateInput.action, payload: { ...generateInput.action.payload, generation_settings: normalizedSettings } } };
          const repairedRecovery: CanvasBranchRecoveryRecord = { ...generateRecovery, generationSettings: normalizedSettings, generateRequest: generateInput, fingerprint: JSON.stringify({ ...JSON.parse(videoFingerprint), generationSettings: normalizedSettings }) };
          intent.generationSettings = normalizedSettings;
          intent.pendingRecovery = repairedRecovery;
          videoBranchIntentRef.current = intent;
          if (!saveBranchRecovery(repairedRecovery)) throw new Error("This browser cannot save the repaired branch receipt. Reconnect before generating.");
          setPendingBranchRecovery(repairedRecovery);
          generateResult = await submitExact(generateInput);
        }
        if (!isCurrent()) return;
        state = publishAction(generateResult, state, generateAction);
        child = state.revision.graph.nodes.find((node) => node.nodeId === childId);
      }

      const projection = projectCanvasGraph(state.revision.graph, state.layout, {
        onSelect: selectNode,
        onSelectGroup: selectGroup,
        onGroupAction: groupActionBridge,
        onGroupResizeEnd: groupResizeEndBridge,
        onRenameGroup: renameGroupBridge,
        onAction: nodeActionBridge,
        onResizeEnd: resizeEndBridge,
        selectedGroupId: selectedGroupIdRef.current,
        canConvertGroupToStoryboard: Boolean(onConvertGroupToStoryboard),
        loadAssetMedia,
        presentation,
        resizable: presentation === "primary" && state.canvas.status !== "archived",
      });
      const childProjection = projection.nodes.find((node) => node.data.canvasNode.nodeId === childId);
      if (!childProjection) throw new StudioApiError(409, "conflict", "Canvas video branch projection is unavailable.");
      const placementNodes = projection.nodes.map((node) => ({ nodeId: node.data.canvasNode.nodeId, position: node.position, width: node.width, height: node.height }));
      const position = adjacentCanvasNodePosition(placementNodes, parent.nodeId, childId, { width: childProjection.width ?? undefined, height: childProjection.height ?? undefined });
      if (!position) {
        setNotice("No safe adjacent Canvas slot is available. The video child remains reviewable; move a node and retry placement.");
        return;
      }
      const positioned = markSelectedNodes(projection.nodes.map((node) => node.data.canvasNode.nodeId === childId ? { ...node, position } : node), selectedNodeIdsRef.current, selectedGroupIdRef.current);
      flowNodesRef.current = positioned;
      setFlowNodes(positioned);
      setFlowEdges(projection.edges);
      branchLayoutNodeRef.current = childId;
      layoutEnqueueRef.current?.(positioned);
      selectNode(childId);
      const finalChild = state.revision.graph.nodes.find((node) => node.nodeId === childId);
      if (finalChild && (finalChild.status === "queued" || finalChild.status === "running")) reconcileCanvasBranch(canvasId, childId, generation, projectId);
      if (intent.pendingRecovery) removeBranchRecovery(intent.pendingRecovery);
      intent.pendingRecovery = undefined;
      setPendingBranchRecovery(undefined);
      videoBranchIntentRef.current = undefined;
      setVideoBranchPanel(undefined);
      setNotice(`${childTitle} created beside ${parent.title}. The Canvas will show the playable canonical video output when it is ready.`);
    } catch (reason: unknown) {
      if (!isCurrent()) return;
      if (isLayoutConflict(reason)) {
        setNotice("Video branch paused because the Canvas changed. Review the latest Canvas and retry.");
      } else if (reason instanceof StudioApiError && reason.status >= 500) {
        setNotice("The existing Video service is unavailable. The child branch remains reviewable; no fallback provider was used.");
      }
      throw reason instanceof Error ? reason : new Error("The Canvas video branch could not be created.");
    } finally {
      if (mountedRef.current && canvasGenerationRef.current === generation) setBusy(false);
      branchBusyRef.current = false;
    }
  }, [apiClient, groupActionBridge, groupResizeEndBridge, loadAssetMedia, nodeActionBridge, onConvertGroupToStoryboard, onRunStarted, presentation, projectScopeReady, publishHydration, reconcileCanvasBranch, renameGroupBridge, resizeEndBridge, selectGroup, selectNode, videoApiClient]);

  /**
   * Single-flight layout writer.  Every request uses the revision from the
   * last server acknowledgement; a later gesture waits for that response.
   */
  const pumpLayoutWrites = useCallback(() => {
    if (!mountedRef.current || layoutWriteInFlightRef.current || layoutWritePausedRef.current) return;
    const pending = pendingLayoutRef.current;
    const acknowledged = layoutAckRef.current;
    const current = hydrationRef.current;
    if (!pending || !acknowledged || !current || current.canvas.canvasId !== pending.canvasId || acknowledged.canvasId !== pending.canvasId || pending.generation !== canvasGenerationRef.current) {
      if (pending && pending.generation !== canvasGenerationRef.current) pendingLayoutRef.current = undefined;
      return;
    }
    if (sameLayout(pending.layout, acknowledged)) {
      pendingLayoutRef.current = undefined;
      return;
    }

    pendingLayoutRef.current = undefined;
    const write: LayoutSnapshot = {
      ...pending,
      // Keep the request snapshot immutable, while always taking the expected
      // revision from the most recent server acknowledgement.
      layout: { ...pending.layout, revision: acknowledged.revision },
    };
    layoutWriteInFlightRef.current = write;
    void apiClient.updateLayout(write.canvasId, {
      revision: acknowledged.revision,
      nodes: write.layout.nodes,
      groups: write.layout.groups ?? {},
      viewport: write.layout.viewport,
    }).then((saved) => {
      if (!mountedRef.current || canvasGenerationRef.current !== write.generation || hydrationRef.current?.canvas.canvasId !== write.canvasId) return;
      layoutAckRef.current = saved;
      if (placementLayoutNodeRef.current && saved.nodes[placementLayoutNodeRef.current]) {
        placementLayoutNodeRef.current = undefined;
        placementIntentRef.current = undefined;
      }
      if (branchLayoutNodeRef.current && saved.nodes[branchLayoutNodeRef.current]) {
        branchLayoutNodeRef.current = undefined;
        branchIntentRef.current = undefined;
      }
      const latest = hydrationRef.current;
      if (latest?.canvas.canvasId === write.canvasId) {
        const next = { ...latest, layout: saved };
        hydrationRef.current = next;
        setHydration(next);
        onCanvasChange?.(next);
      }
    }).catch((reason: unknown) => {
      if (!mountedRef.current || canvasGenerationRef.current !== write.generation || hydrationRef.current?.canvas.canvasId !== write.canvasId) return;
      if (isLayoutConflict(reason)) {
        pendingLayoutRef.current = undefined;
        layoutWritePausedRef.current = false;
        void refreshAfterLayoutConflict(write);
      } else {
        // Keep a newer pending gesture for the next explicit boundary, but do
        // not immediately replay it in a tight retry loop after a transport
        // failure.  The next drag-stop/move-end clears the pause safely.
        layoutWritePausedRef.current = true;
        setNotice("Layout save is pending; retry when the Canvas reconnects.");
      }
    }).finally(() => {
      // A Canvas switch/unmount may have replaced this marker.  Never let a
      // late response pump a write belonging to another Canvas identity.
      if (layoutWriteInFlightRef.current !== write) return;
      layoutWriteInFlightRef.current = undefined;
      groupDragStartRef.current = undefined;
      if (mountedRef.current && canvasGenerationRef.current === write.generation && !layoutWritePausedRef.current) pumpLayoutWrites();
    });
  }, [apiClient, onCanvasChange, refreshAfterLayoutConflict]);

  const enqueueLayout = useCallback((nodes: CanvasFlowNode[], viewport?: Viewport, resized?: LayoutResize) => {
    const current = hydrationRef.current;
    const acknowledged = layoutAckRef.current;
    if (!current || !acknowledged || current.canvas.canvasId !== acknowledged.canvasId) return;
    const inFlight = layoutWriteInFlightRef.current;
    const pending = pendingLayoutRef.current;
    const base = pending?.layout ?? inFlight?.layout ?? acknowledged;
    const nextLayout = layoutForGesture(nodes, base, viewport ?? base.viewport, resized);
    // An explicit gesture is the retry boundary after a non-conflict failure.
    // If it repeats the retained pending snapshot, resume it rather than
    // returning early as a no-op.
    const wasPaused = layoutWritePausedRef.current;
    if (wasPaused) layoutWritePausedRef.current = false;
    // Repeating an already acknowledged gesture is a client-side no-op.  A
    // gesture that matches the in-flight snapshot also needs no second PUT.
    if (!inFlight && !pending && sameLayout(nextLayout, acknowledged)) return;
    if (inFlight && !pending && sameLayout(nextLayout, inFlight.layout)) return;
    if (pending && sameLayout(nextLayout, pending.layout)) {
      if (wasPaused) pumpLayoutWrites();
      return;
    }
    pendingLayoutRef.current = { canvasId: current.canvas.canvasId, generation: canvasGenerationRef.current, layout: nextLayout };
    pumpLayoutWrites();
  }, [pumpLayoutWrites]);
  layoutEnqueueRef.current = enqueueLayout;

  const scheduleKeyboardLayoutWrite = useCallback(() => {
    if (keyboardLayoutTimerRef.current) clearTimeout(keyboardLayoutTimerRef.current);
    keyboardLayoutTimerRef.current = setTimeout(() => {
      keyboardLayoutTimerRef.current = undefined;
      enqueueLayout(flowNodesRef.current);
    }, 120);
  }, [enqueueLayout]);

  useEffect(() => {
    // React 18 StrictMode runs effect setup → cleanup → setup on mount.  The
    // setup assignment is required so the second setup can accept writes.
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      canvasGenerationRef.current += 1;
      pendingLayoutRef.current = undefined;
      layoutWriteInFlightRef.current = undefined;
      groupDragStartRef.current = undefined;
      layoutWritePausedRef.current = false;
      placementIntentRef.current = undefined;
      placementLayoutNodeRef.current = undefined;
      branchIntentRef.current = undefined;
      imageBranchIntentRef.current = undefined;
      videoBranchIntentRef.current = undefined;
      branchLayoutNodeRef.current = undefined;
      setImageBranchPanel(undefined);
      setVideoBranchPanel(undefined);
      setPendingBranchRecovery(undefined);
      clearBranchReconcile();
      if (keyboardLayoutTimerRef.current) clearTimeout(keyboardLayoutTimerRef.current);
      keyboardLayoutTimerRef.current = undefined;
    };
  }, [clearBranchReconcile]);

  const commitAction = useCallback(async (action: CanvasAction): Promise<CanvasHydration | undefined> => {
    const current = hydrationRef.current;
    if (!current) return undefined;
    const generation = canvasGenerationRef.current;
    const canvasId = current.canvas.canvasId;
    const isCurrent = () => mountedRef.current
      && canvasGenerationRef.current === generation
      && hydrationRef.current?.canvas.canvasId === canvasId;
    if (!isCurrent()) return undefined;
    setBusy(true); setError(undefined); setNotice(undefined);
    try {
      const payload = action.payload ?? {};
      const binding = payload.binding;
      const bindingId = binding && typeof binding === "object" && "bindingId" in binding && typeof binding.bindingId === "string" ? binding.bindingId : undefined;
      const candidateId = typeof payload.candidateId === "string" ? payload.candidateId : typeof payload.candidate_id === "string" ? payload.candidate_id : undefined;
      const decision = typeof payload.decision === "string" ? payload.decision : undefined;
      const stableAdoptId = candidateId ?? bindingId;
      const stableKey = action.actionType === "adopt_output" && action.nodeId && stableAdoptId
        ? `canvas-adopt:${action.nodeId}:${stableAdoptId}`
        : action.actionType === "submit_review" && action.nodeId && decision
          ? `canvas-review:${action.nodeId}:${decision}`
          : undefined;
      const result = await apiClient.createAction(canvasId, { action, expectedRevisionId: current.revision.revisionId, expectedRevisionChecksum: current.revision.checksum, idempotencyKey: stableKey ?? `${action.actionType}-${action.nodeId ?? "canvas"}-${Date.now()}` });
      if (!isCurrent()) return undefined;
      // The action response is the first canonical place where a user-started
      // Run identity can appear. Arm it before publishing the resulting
      // hydration so an immediate queued/running snapshot cannot be treated
      // as restored history.
      const responseHydration = hydrationFromAction(result, current);
      const responseRunId = runIdFromCanvasAction(action, result, responseHydration);
      if (responseRunId) onRunStarted?.(responseRunId);
      let nextState: CanvasHydration;
      if (isHydration(result)) { nextState = result; publishHydration(result, { resetLayout: false }); }
      else if (result.hydration) { nextState = result.hydration; publishHydration(result.hydration, { resetLayout: false }); }
      else if (result.revision) {
        const layout = hydrationRef.current?.layout ?? layoutAckRef.current;
        nextState = { canvas: result.canvas ?? current.canvas, revision: result.revision, layout: layout ?? { canvasId: current.canvas.canvasId, revision: result.revision.revision, nodes: {}, groups: {}, viewport: { x: 0, y: 0, zoom: 1 }, updatedAt: new Date().toISOString() } };
        publishHydration(nextState, { resetLayout: false });
      } else {
        const loaded = await apiClient.getCanvas(canvasId);
        if (!isCurrent()) return undefined;
        nextState = loaded;
        const loadedRunId = runIdFromCanvasAction(action, loaded, loaded);
        if (loadedRunId) onRunStarted?.(loadedRunId);
        publishHydration(loaded);
      }
      if (isCurrent()) setNotice(`${action.actionType.replace(/_/g, " ")} recorded in a new Canvas revision.`);
      return nextState;
    } catch {
      if (isCurrent()) setError("Canvas changed before this action could be applied. Reload and review the current revision.");
      return undefined;
    }
    finally {
      if (isCurrent()) setBusy(false);
    }
  }, [apiClient, onRunStarted, publishHydration]);

  /**
   * Reference edges use the existing semantic action/CAS path, but retain one
   * immutable request envelope for an exact response-loss retry. A stale 409
   * is surfaced to the user and is never silently rebased onto a newer graph.
   */
  const commitReferenceAction = useCallback(async (action: CanvasAction, idempotencyKey: string): Promise<CanvasHydration | undefined> => {
    const current = hydrationRef.current;
    if (!current) return undefined;
    const generation = canvasGenerationRef.current;
    const canvasId = current.canvas.canvasId;
    const request = {
      action,
      expectedRevisionId: current.revision.revisionId,
      expectedRevisionChecksum: current.revision.checksum,
      idempotencyKey,
    };
    const isCurrent = () => mountedRef.current
      && canvasGenerationRef.current === generation
      && hydrationRef.current?.canvas.canvasId === canvasId;
    if (!isCurrent()) return undefined;
    setBusy(true); setError(undefined); setNotice(undefined);
    let result: CanvasActionResult | CanvasHydration;
    try {
      result = await apiClient.createAction(canvasId, request);
    } catch (reason: unknown) {
      if (!isCurrent()) return undefined;
      // Revision conflicts and ordinary client errors are not response-loss
      // signals. Retry only a transport/transient server failure with the
      // exact same request object and idempotency key.
      const retryable = !isLayoutConflict(reason)
        && (!(reason instanceof StudioApiError) || reason.retryable || reason.status >= 500);
      if (!retryable) {
        setError(isLayoutConflict(reason)
          ? "Reference set changed elsewhere. Reload the Canvas before trying again; no references were silently rebased."
          : "The reference action was not accepted. No reference was added or removed.");
        setBusy(false);
        return undefined;
      }
      try {
        result = await apiClient.createAction(canvasId, request);
      } catch (retryReason: unknown) {
        if (isCurrent()) setError(isLayoutConflict(retryReason)
          ? "Reference set changed elsewhere. Reload the Canvas before trying again; no references were silently rebased."
          : "The reference action could not be confirmed. Retry the same action when the Canvas reconnects.");
        if (isCurrent()) setBusy(false);
        return undefined;
      }
    }
    if (!isCurrent()) return undefined;
    let nextState: CanvasHydration;
    if (isHydration(result)) {
      nextState = result;
      publishHydration(result, { resetLayout: false });
    } else if (result.hydration) {
      nextState = result.hydration;
      publishHydration(result.hydration, { resetLayout: false });
    } else if (result.revision) {
      const layout = hydrationRef.current?.layout ?? layoutAckRef.current;
      nextState = {
        canvas: result.canvas ?? current.canvas,
        revision: result.revision,
        layout: layout ?? { canvasId: current.canvas.canvasId, revision: result.revision.revision, nodes: {}, groups: {}, viewport: { x: 0, y: 0, zoom: 1 }, updatedAt: new Date().toISOString() },
      };
      publishHydration(nextState, { resetLayout: false });
    } else {
      // A successful action without a hydration envelope is still read back
      // through the semantic Canvas route; this is not used for stale 409s.
      nextState = await apiClient.getCanvas(canvasId);
      if (!isCurrent()) return undefined;
      publishHydration(nextState);
    }
    if (isCurrent()) {
      setNotice(action.actionType === "connect" ? "Reference added to the image target." : "Reference removed from the image target.");
      setBusy(false);
    }
    return nextState;
  }, [apiClient, publishHydration]);

  const addCanvasReference = useCallback((sourceNodeId: string, targetNodeId: string) => {
    const current = hydrationRef.current;
    if (!current || current.canvas.status === "archived") return;
    const target = current.revision.graph.nodes.find((node) => node.nodeId === targetNodeId);
    const catalog = imageCatalogState.status === "ready" ? imageCatalogState.catalog : undefined;
    const exact = target?.execution?.modelId ? catalog?.selections.find((item) => item.imageModelSelectionId === target.execution?.modelId) : undefined;
    const max = typeof exact?.maxReferenceAssets === "number" && Number.isFinite(exact.maxReferenceAssets)
      ? Math.max(0, Math.floor(exact.maxReferenceAssets))
      : CANVAS_REFERENCE_UI_MAX;
    const selection = getCanvasReferenceSelection(current.revision.graph, targetNodeId, max);
    const candidate = selection.candidates.find((entry) => entry.sourceNodeId === sourceNodeId);
    if (!selection.targetSupported || !candidate || candidate.state !== "eligible") {
      setNotice(candidate?.reason ?? selection.targetReason ?? "This source cannot be used as a reference.");
      return;
    }
    const key = canvasReferenceActionKey("add", current.canvas.canvasId, targetNodeId, sourceNodeId, current.revision.checksum);
    void commitReferenceAction(canvasReferenceConnectAction(sourceNodeId, targetNodeId), key);
  }, [commitReferenceAction, imageCatalogState]);

  const removeCanvasReference = useCallback((edgeId: string) => {
    const current = hydrationRef.current;
    if (!current || current.canvas.status === "archived") return;
    const edge = canvasReferenceEdges(current.revision.graph).find((entry) => entry.edgeId === edgeId);
    if (!edge) {
      setNotice("This reference is no longer present in the current Canvas revision. Reload before continuing.");
      return;
    }
    const key = canvasReferenceActionKey("remove", current.canvas.canvasId, edge.targetNodeId, edgeId, current.revision.checksum);
    void commitReferenceAction(canvasReferenceDisconnectAction(edgeId), key);
  }, [commitReferenceAction]);

  const groupSelectedNodes = useCallback(async () => {
    const current = hydrationRef.current;
    const nodeIds = [...selectedNodeIdsRef.current];
    if (!current || nodeIds.length < 2) return;
    const selected = current.revision.graph.nodes.filter((node) => nodeIds.includes(node.nodeId));
    if (selected.length !== nodeIds.length || selected.some((node) => node.groupId)) {
      setNotice("Only ungrouped Canvas nodes can be grouped together.");
      return;
    }
    const title = `${selected[0]?.title ?? "Canvas"} group`.slice(0, 240);
    const next = await commitAction({
      actionType: "group",
      payload: { group: { title, nodeIds, orderIndex: current.revision.graph.groups.length } },
    });
    const group = next?.revision.graph.groups.find((entry) => entry.nodeIds.length === nodeIds.length && nodeIds.every((nodeId) => entry.nodeIds.includes(nodeId)) && entry.title === title);
    if (group) selectGroup(group.groupId);
  }, [commitAction, selectGroup]);

  const renameGroup = useCallback((groupId: string, title: string) => {
    if (!title.trim()) return;
    void commitAction({ actionType: "reorder", payload: { groupId, title: title.trim().slice(0, 240) } });
  }, [commitAction]);

  const ungroup = useCallback((groupId: string) => {
    void commitAction({ actionType: "ungroup", payload: { groupId } });
  }, [commitAction]);

  const updateGroupMembership = useCallback((groupId: string, add: boolean) => {
    const current = hydrationRef.current;
    const group = current?.revision.graph.groups.find((entry) => entry.groupId === groupId);
    if (!current || !group) return;
    const selected = [...selectedNodeIdsRef.current];
    const currentIds = [...group.nodeIds];
    const nextIds = add
      ? [...currentIds, ...selected.filter((nodeId) => !currentIds.includes(nodeId))]
      : currentIds.filter((nodeId) => !selected.includes(nodeId));
    if (!nextIds.length) { ungroup(groupId); return; }
    const foreign = current.revision.graph.nodes.find((node) => nextIds.includes(node.nodeId) && node.groupId && node.groupId !== groupId);
    if (foreign) {
      setNotice("A node already belongs to another group. Move it out explicitly before adding it here.");
      return;
    }
    void commitAction({ actionType: "reorder", payload: { groupId, nodeIds: nextIds } });
  }, [commitAction, ungroup]);

  renameGroupRef.current = renameGroup;

  /**
   * Place an existing scoped Asset/OutputVersion without copying media bytes.
   * The semantic node and binding are separate CAS actions; only the final
   * coordinates flow through the event-free CanvasLayout writer.
   */
  const placeExistingMaterial = useCallback(async (material: CanvasMaterial, requestedPosition?: { x: number; y: number }) => {
    if (placementBusyRef.current) return;
    const current = hydrationRef.current;
    if (!current) return;
    if (!projectScopeReady) {
      setNotice("Current Project scope is unavailable; reconnect before placing materials.");
      return;
    }
    if (current.canvas.status === "archived") {
      setNotice("Archived Canvas — restore it before placing materials.");
      return;
    }
    if (!material.placeable || !material.sourceType || !material.sourceId) {
      setNotice(material.disabledReason ?? "This material cannot be placed in the current Project scope.");
      return;
    }
    placementBusyRef.current = true;
    const generation = canvasGenerationRef.current;
    const canvasId = current.canvas.canvasId;
    const retainedIntent = placementIntentRef.current?.materialKey === material.key ? placementIntentRef.current : undefined;
    const intentId = retainedIntent?.intentId ?? (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`);
    placementIntentRef.current = retainedIntent ?? { materialKey: material.key, intentId, baseNodeIds: current.revision.graph.nodes.map((node) => node.nodeId) };
    const isCurrent = () => mountedRef.current
      && canvasGenerationRef.current === generation
      && hydrationRef.current?.canvas.canvasId === canvasId;
    setBusy(true);
    setError(undefined);
    setNotice(undefined);
    try {
      let afterAdd: CanvasHydration | undefined;
      let winnerRevision: CanvasRevision | undefined;
      const retainedNodeId = placementIntentRef.current?.addedNodeId;
      if (retainedNodeId && placementIntentRef.current?.addedRevisionId && placementIntentRef.current.addedRevisionChecksum) {
        const retained = await apiClient.getCanvas(canvasId);
        if (!isCurrent()) return;
        if (retained.revision.graph.nodes.some((node) => node.nodeId === retainedNodeId)) afterAdd = retained;
        else {
          placementIntentRef.current = { materialKey: material.key, intentId, baseNodeIds: placementIntentRef.current?.baseNodeIds ?? current.revision.graph.nodes.map((node) => node.nodeId) };
          afterAdd = retained;
        }
        winnerRevision = afterAdd.revision;
      } else {
        const baseNodeIds = new Set(placementIntentRef.current?.baseNodeIds ?? current.revision.graph.nodes.map((node) => node.nodeId));
        const addResult = await apiClient.createAction(canvasId, {
          action: { actionType: "add_node", payload: { kind: canvasMaterialNodeKind(material), title: material.title } },
          expectedRevisionId: current.revision.revisionId,
          expectedRevisionChecksum: current.revision.checksum,
          idempotencyKey: `canvas-placement:${intentId}:add`,
        });
        if (!isCurrent()) return;
        winnerRevision = isHydration(addResult) ? addResult.revision : addResult.hydration?.revision ?? addResult.revision;
        if (!winnerRevision) throw new StudioApiError(409, "conflict", "Canvas did not return the immutable add winner.");
        const winnerAddedIds = winnerRevision.graph.nodes.map((node) => node.nodeId).filter((nodeId) => !baseNodeIds.has(nodeId));
        const addedNode = winnerAddedIds.length === 1 ? winnerRevision.graph.nodes.find((node) => node.nodeId === winnerAddedIds[0]) : undefined;
        if (!addedNode || winnerAddedIds.length !== 1) throw new StudioApiError(409, "conflict", "Canvas did not return exactly one immutable add winner.");
        placementIntentRef.current = { materialKey: material.key, intentId, baseNodeIds: [...baseNodeIds], addedNodeId: addedNode.nodeId, addedRevisionId: winnerRevision.revisionId, addedRevisionChecksum: winnerRevision.checksum };
        afterAdd = isHydration(addResult) ? addResult : addResult.hydration;
      }
      if (!isCurrent()) return;
      const addedNode = winnerRevision?.graph.nodes.find((node) => node.nodeId === placementIntentRef.current?.addedNodeId)
        ?? afterAdd?.revision.graph.nodes.find((node) => node.nodeId === placementIntentRef.current?.addedNodeId);
      if (!addedNode) throw new StudioApiError(409, "conflict", "Canvas did not return the placed semantic node.");
      const currentBinding = addedNode.currentOutput;
      const bindingAlreadyPresent = Boolean(currentBinding
        && currentBinding.sourceType === material.sourceType
        && currentBinding.sourceId === material.sourceId);
      if (!bindingAlreadyPresent) {
        await apiClient.createAction(canvasId, {
          action: {
            actionType: "bind",
            nodeId: addedNode.nodeId,
            payload: {
              binding: {
                sourceType: material.sourceType,
                sourceId: material.sourceId,
                sourceChecksum: material.sourceChecksum,
                assetId: material.assetId,
                outputVersionId: material.outputVersionId,
                label: material.title,
              },
            },
          },
          // A retry after another semantic revision keeps the same server-
          // issued node identity but explicitly re-pins bind to the refreshed
          // current revision.  The initial bind still uses the immutable
          // add-winner revision; no silent merge or second add is performed.
          expectedRevisionId: retainedNodeId && afterAdd ? afterAdd.revision.revisionId : placementIntentRef.current?.addedRevisionId ?? winnerRevision?.revisionId ?? afterAdd?.revision.revisionId,
          expectedRevisionChecksum: retainedNodeId && afterAdd ? afterAdd.revision.checksum : placementIntentRef.current?.addedRevisionChecksum ?? winnerRevision?.checksum ?? afterAdd?.revision.checksum,
          idempotencyKey: `canvas-placement:${intentId}:bind`,
        });
      }
      if (!isCurrent()) return;
      const afterBind = bindingAlreadyPresent && afterAdd ? afterAdd : await apiClient.getCanvas(canvasId);
      if (!isCurrent()) return;
      publishHydration(afterBind, { resetLayout: false });
      const projection = projectCanvasGraph(afterBind.revision.graph, afterBind.layout, {
        onSelect: selectNode,
        onSelectGroup: selectGroup,
        onGroupAction: groupActionBridge,
        onGroupResizeEnd: groupResizeEndBridge,
        onRenameGroup: renameGroupBridge,
        onAction: nodeActionBridge,
        onResizeEnd: resizeEndBridge,
        selectedGroupId: selectedGroupIdRef.current,
      canConvertGroupToStoryboard: Boolean(onConvertGroupToStoryboard),
        loadAssetMedia,
        presentation,
        resizable: presentation === "primary" && afterBind.canvas.status !== "archived",
      });
      const index = projection.nodes.findIndex((node) => node.data.canvasNode.nodeId === addedNode.nodeId);
      const position = requestedPosition ?? freeMaterialPosition(projection.nodes, addedNode.nodeId);
      const positioned = markSelectedNodes(projection.nodes.map((node, nodeIndex) => nodeIndex === index ? { ...node, position } : node), selectedNodeIdsRef.current, selectedGroupIdRef.current);
      flowNodesRef.current = positioned;
      setFlowNodes(positioned);
      setFlowEdges(projection.edges);
      placementLayoutNodeRef.current = addedNode.nodeId;
      enqueueLayout(positioned);
      selectNode(addedNode.nodeId);
      setNotice(`${material.title} placed on the Canvas. Existing media was reused without re-upload.`);
    } catch (reason: unknown) {
      if (!isCurrent()) return;
      if (isLayoutConflict(reason)) {
        try {
          const latest = await apiClient.getCanvas(canvasId);
          if (isCurrent()) publishHydration(latest, { resetFlowViewport: true });
        } catch { /* retain the original conflict notice */ }
        setNotice("Placement paused because the Canvas changed. Review the latest Canvas and try again.");
      } else {
        setError("The material could not be placed. No media was uploaded or duplicated.");
      }
    } finally {
      if (isCurrent()) setBusy(false);
      placementBusyRef.current = false;
    }
  }, [apiClient, enqueueLayout, groupActionBridge, groupResizeEndBridge, loadAssetMedia, nodeActionBridge, onConvertGroupToStoryboard, presentation, projectScopeReady, publishHydration, renameGroupBridge, resizeEndBridge, selectGroup, selectNode]);

  const handleCanvasDragOver = useCallback((event: DragEvent<HTMLDivElement>) => {
    if (Array.from(event.dataTransfer.types).includes("application/x-canvas-material")) event.preventDefault();
  }, []);
  const handleCanvasDrop = useCallback((event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (!projectScopeReady) {
      setNotice("Current Project scope is unavailable; reconnect before placing materials.");
      return;
    }
    const key = event.dataTransfer.getData("application/x-canvas-material") || event.dataTransfer.getData("text/plain");
    const material = materials.find((item) => item.key === key);
    if (!material) {
      setNotice("This material is no longer available in the current Project scope.");
      return;
    }
    const host = event.currentTarget.querySelector<HTMLElement>(".react-flow");
    const viewport = hydrationRef.current?.layout.viewport;
    const bounds = host?.getBoundingClientRect();
    const position = bounds && viewport && viewport.zoom > 0
      ? { x: (event.clientX - bounds.left - viewport.x) / viewport.zoom, y: (event.clientY - bounds.top - viewport.y) / viewport.zoom }
      : undefined;
    void placeExistingMaterial(material, position);
  }, [materials, placeExistingMaterial, projectScopeReady]);

  const openMaterials = useCallback((tab: ProjectMaterialsTrayTab = "materials") => {
    setMaterialsTab(tab);
    setMaterialsOpen(true);
  }, []);

  const onNodesChange = useCallback((changes: NodeChange<CanvasFlowNode>[]) => {
    // React Flow changes are a local projection.  In particular, measurement,
    // selection and drag-frame updates must not write the durable layout until
    // an explicit gesture boundary (drag stop or move end) is reached.
    // Selection is owned by the semantic Canvas tile controls above. React
    // Flow can emit a stale select=false change while it reconciles the
    // projection (especially in Advanced), which would immediately undo a
    // valid mouse selection. Ignore those transient changes here; position,
    // dimensions, and removal remain projection-only until their explicit
    // gesture boundaries below.
    const projectionOnly = changes.filter((change) => change.type !== "remove" && change.type !== "select");
    const settledPosition = projectionOnly.some((change) => change.type === "position" && change.dragging === false && Boolean(change.position));
    setFlowNodes((current) => {
      const next = applyNodeChanges<CanvasFlowNode>(projectionOnly, current) as CanvasFlowNode[];
      flowNodesRef.current = next;
      return next;
    });
    if (settledPosition) scheduleKeyboardLayoutWrite();
  }, [scheduleKeyboardLayoutWrite]);

  const onNodeDragStart = useCallback<OnNodeDrag<CanvasFlowNode>>((_, node) => {
    const group = node.data.canvasGroup;
    if (group) groupDragStartRef.current = { groupId: group.groupId, x: node.position.x, y: node.position.y };
  }, []);

  const onNodeDragStop = useCallback<OnNodeDrag<CanvasFlowNode>>((_, node, draggedNodes) => {
    if (keyboardLayoutTimerRef.current) clearTimeout(keyboardLayoutTimerRef.current);
    keyboardLayoutTimerRef.current = undefined;
    const changedNodes = draggedNodes.length > 0 ? draggedNodes : [node];
    const changedById = new Map(changedNodes.map((entry) => [entry.id, entry]));
    const movedGroup = node.data.canvasGroup;
    const groupDragStart = movedGroup && groupDragStartRef.current?.groupId === movedGroup.groupId
      ? groupDragStartRef.current
      : undefined;
    const groupLayout = movedGroup
      ? (pendingLayoutRef.current?.layout.groups ?? layoutWriteInFlightRef.current?.layout.groups ?? layoutAckRef.current?.groups ?? {})[movedGroup.groupId]
      : undefined;
    const previousGroupX = groupDragStart?.x ?? groupLayout?.x ?? node.position.x;
    const previousGroupY = groupDragStart?.y ?? groupLayout?.y ?? node.position.y;
    const dx = movedGroup ? node.position.x - previousGroupX : 0;
    const dy = movedGroup ? node.position.y - previousGroupY : 0;
    const next = flowNodesRef.current.map((entry) => {
      const changed = changedById.get(entry.id);
      if (movedGroup && entry.data.canvasNode.groupId === movedGroup.groupId && !entry.data.canvasGroup) {
        return { ...entry, position: { x: entry.position.x + dx, y: entry.position.y + dy } };
      }
      return changed ? { ...entry, position: { ...changed.position } } : entry;
    });
    flowNodesRef.current = next;
    setFlowNodes(next);
    groupDragStartRef.current = undefined;
    enqueueLayout(next);
  }, [enqueueLayout]);

  const onMoveEnd = useCallback((_: unknown, viewport: Viewport) => enqueueLayout(flowNodesRef.current, viewport), [enqueueLayout]);

  const selectedNode = useMemo<CanvasNode | undefined>(() => hydration?.revision.graph.nodes.find((node) => node.nodeId === selectedNodeId), [hydration?.revision.graph.nodes, selectedNodeId]);
  const selectedNodeReferenceCount = useMemo(
    () => selectedNode && hydration ? canvasReferenceEdges(hydration.revision.graph, selectedNode.nodeId).length : 0,
    [hydration, selectedNode],
  );
  const selectedNodeReferenceMax = useMemo(() => {
    const modelId = selectedNode?.execution?.modelId;
    const catalog = imageCatalogState.status === "ready" ? imageCatalogState.catalog : undefined;
    const selection = modelId ? catalog?.selections.find((item) => item.imageModelSelectionId === modelId) : undefined;
    return typeof selection?.maxReferenceAssets === "number" && Number.isFinite(selection.maxReferenceAssets)
      ? Math.max(0, Math.floor(selection.maxReferenceAssets))
      : CANVAS_REFERENCE_UI_MAX;
  }, [imageCatalogState, selectedNode?.execution?.modelId]);
  const meteredReferenceGate = useMemo(() => {
    // The server-owned selection flag applies to every image operation. This
    // matters for a failed native cloud child with zero reference edges: the
    // retry still needs a fresh acknowledgement. The older generic-reference
    // flag remains the compatibility policy when reference edges are present.
    if (selectedNode?.kind !== "image" || selectedNode.execution?.kind !== "image" || !imageGenerationApiClient) return { required: false, blocked: false };
    const catalogState = imageCatalogState;
    if (catalogState.status !== "ready" || !catalogState.catalog) {
      return {
        required: false,
        blocked: true,
        reason: catalogState.reason ?? "Image model catalog is not ready; reload before generating.",
      };
    }
    if (catalogState.catalog.available !== true) {
      return { required: false, blocked: true, reason: "Image model catalog is unavailable; reload before generating." };
    }
    const modelId = selectedNode?.execution?.modelId;
    if (!modelId) {
      // Older image nodes may rely on the server default when they have no
      // reference edges. Preserve that compatibility path while still
      // failing closed for a referenced request whose exact selection is
      // required to resolve capacity and billing policy.
      return selectedNodeReferenceCount === 0
        ? { required: false, blocked: false }
        : { required: false, blocked: true, reason: "This image node has no registered image model selection." };
    }
    const selections = Array.isArray(catalogState.catalog.selections) ? catalogState.catalog.selections : [];
    const matches = selections.filter((selection) => selection && typeof selection === "object" && selection.imageModelSelectionId === modelId);
    if (matches.length !== 1) {
      return { required: false, blocked: true, reason: "The Canvas image model selection is unavailable or ambiguous; refresh the catalog." };
    }
    const selection = matches[0];
    if (selection.available !== true || !Array.isArray(selection.issues) || selection.issues.length > 0) {
      return { required: false, blocked: true, reason: "The selected image model is unavailable; refresh the catalog before generating." };
    }
    const selectionRequiresMetered = selection.requiresMeteredConfirmation === true;
    const catalogRequiresMetered = catalogState.catalog.requiresMeteredConfirmation === true;
    if (selectedNodeReferenceCount === 0) {
      return { required: selectionRequiresMetered || catalogRequiresMetered, blocked: false };
    }
    const maxReferences = selection.maxReferenceAssets;
    if (typeof maxReferences !== "number" || !Number.isInteger(maxReferences) || maxReferences < 0) {
      return { required: false, blocked: true, reason: "The selected image model reference capacity is unknown; refresh the catalog." };
    }
    if (selectedNodeReferenceCount > maxReferences) {
      return { required: false, blocked: true, reason: `This image model supports up to ${maxReferences} Canvas references.` };
    }
    if (typeof selection.genericReferenceRequiresMeteredConfirmation !== "boolean") {
      if (selectionRequiresMetered || catalogRequiresMetered) return { required: true, blocked: false };
      return { required: false, blocked: true, reason: "The selected image model billing policy is unknown; refresh the catalog." };
    }
    return { required: selection.genericReferenceRequiresMeteredConfirmation || selectionRequiresMetered || catalogRequiresMetered, blocked: false };
  }, [imageCatalogState, imageGenerationApiClient, selectedNode, selectedNodeReferenceCount]);
  const selectedNodes = useMemo<CanvasNode[]>(() => {
    if (!hydration) return [];
    const selected = new Set(selectedNodeIds);
    return hydration.revision.graph.nodes.filter((node) => selected.has(node.nodeId));
  }, [hydration, selectedNodeIds]);
  const selectedProjectedNodeIds = useMemo(() => {
    const selected = new Set(selectedNodeIds);
    return flowNodes.filter((node) => selected.has(node.data.canvasNode.nodeId)).map((node) => node.id);
  }, [flowNodes, selectedNodeIds]);
  const generateSelectedNodes = useCallback(async (nodeIds: string[]) => {
    const current = hydrationRef.current;
    if (!current) throw new Error("Canvas is unavailable");
    const selected = Array.from(new Set(nodeIds)).map((nodeId) => current.revision.graph.nodes.find((node) => node.nodeId === nodeId)).filter((node): node is CanvasNode => Boolean(node));
    const executable = selected.filter((node) => Boolean(node.execution && node.execution.kind !== "manual"));
    if (executable.length !== selected.length || executable.length === 0) throw new Error("No executable Canvas node is selected");
    for (const node of executable) {
      const next = await commitAction({
        actionType: "generate",
        nodeId: node.nodeId,
        payload: { request: node.instruction || node.title, purpose: node.kind },
      });
      if (!next) throw new Error("Canvas generation was not accepted");
    }
  }, [commitAction]);
  const canGenerateSelected = useMemo(() => selectedNodes.length > 0 && selectedNodes.every((node) => Boolean(node.execution && node.execution.kind !== "manual")), [selectedNodes]);
  const openTarget = useCallback((target: "image" | "h3" | "video" | "pipeline" | "asset" | "gallery") => onOpen?.(target), [onOpen]);
  const openImageBranchPanel = useCallback((operation: CanvasImageBranchOperation, parent: CanvasNode) => {
    setAgentEditInstruction(undefined);
    if (!isImageBranchParent(parent)) {
      onSelectionAction?.(operation === "inpaint" ? "inpaint" : operation === "ai_edit" || operation === "region_edit" ? "edit" : "variation", [parent]);
      return;
    }
    if (presentation !== "primary") {
      onSelectionAction?.(operation === "inpaint" ? "inpaint" : operation === "ai_edit" || operation === "region_edit" ? "edit" : "variation", [parent]);
      return;
    }
    if (!parent.currentOutput) {
      setNotice("Adopt the selected image output before opening an image branch.");
      return;
    }
    if (imageCatalogState.status !== "ready" || !imageCatalogState.catalog) {
      setNotice(imageCatalogState.reason ?? "The image model catalog is not ready; reload before branching.");
      return;
    }
    setError(undefined);
    setNotice(undefined);
    setImageBranchPanel({ canvasId: hydrationRef.current?.canvas.canvasId ?? "", projectId: hydrationRef.current?.canvas.projectId, parent, operation });
  }, [imageCatalogState, onSelectionAction, presentation]);
  const openVideoBranchPanel = useCallback((parent: CanvasNode) => {
    setAgentEditInstruction(undefined);
    if (!isImageBranchParent(parent)) {
      onSelectionAction?.("create-video", [parent]);
      return;
    }
    if (presentation !== "primary") {
      onSelectionAction?.("create-video", [parent]);
      return;
    }
    if (!parent.currentOutput) {
      setNotice("Adopt the selected image output before creating a video branch.");
      return;
    }
    if (!videoApiClient) {
      onSelectionAction?.("create-video", [parent]);
      return;
    }
    if (videoCatalogState.status !== "ready" || !videoCatalogState.capabilities || !videoCatalogState.profiles) {
      setNotice(videoCatalogState.reason ?? "The Video workflow catalog is not ready; reload before branching.");
      return;
    }
    setError(undefined);
    setNotice(undefined);
    setVideoBranchPanel({ canvasId: hydrationRef.current?.canvas.canvasId ?? "", projectId: hydrationRef.current?.canvas.projectId, parent });
  }, [onSelectionAction, presentation, videoApiClient, videoCatalogState]);
  const openHistory = useCallback(async () => {
    const current = hydrationRef.current;
    if (!current || !apiClient.listRevisions) return;
    try {
      setHistory(await apiClient.listRevisions(current.canvas.canvasId));
      setHistoryOpen(true);
    } catch { setNotice("Canvas history is temporarily unavailable."); }
  }, [apiClient]);
  const openSelectionHistory = useCallback(async () => {
    setMaterialsTab("history");
    setMaterialsOpen(true);
  }, []);
  const handleSelectionToolbarAction = useCallback(async (action: CanvasSelectionToolbarAction) => {
    const selectedParent = selectedNodes.length === 1 ? selectedNodes[0] : undefined;
    if (selectedParent && action === "image-tools" && imageToolsApiClient && isImageBranchParent(selectedParent)) {
      const item = canvasImageToolsItem(selectedParent);
      if (item) {
        setImageToolsNode(selectedParent);
        return;
      }
      setNotice("Image Tools requires a canonical adopted Asset/OutputVersion.");
      return;
    }
    if (selectedParent && action === "create-video" && videoApiClient && isImageBranchParent(selectedParent)) {
      openVideoBranchPanel(selectedParent);
      return;
    }
    if (selectedParent && (action === "inpaint" || action === "edit" || action === "variation") && imageGenerationApiClient && isImageBranchParent(selectedParent)) {
      openImageBranchPanel(action === "inpaint" ? "inpaint" : action === "edit" ? "ai_edit" : "variation", selectedParent);
      return;
    }
    if (selectedParent && isImageBranchParent(selectedParent) && isBranchAction(action) && canStartCanvasBranch(action, selectedParent)) {
      const handled = await branchFromSelection(action, selectedParent);
      if (handled) return;
    }
    await onSelectionAction?.(action, selectedNodes);
  }, [branchFromSelection, imageGenerationApiClient, imageToolsApiClient, onSelectionAction, openImageBranchPanel, openVideoBranchPanel, selectedNodes, videoApiClient]);
  const resumePendingBranch = useCallback(async () => {
    const recovery = pendingBranchRecovery;
    const current = hydrationRef.current;
    if (!recovery || !current) return;
    if (recovery.canvasId !== current.canvas.canvasId || recovery.projectId !== current.canvas.projectId) return;
    const parent = current.revision.graph.nodes.find((node) => node.nodeId === recovery.parentNodeId);
    if (!parent || !sameBranchSource(recovery, parent)) {
      removeBranchRecovery(recovery);
      setPendingBranchRecovery(undefined);
      setNotice("The pending branch source changed, so its replay was discarded. Choose the current source and start a new branch.");
      return;
    }
    try {
      if (recovery.kind === "image" && recovery.selectionId && recovery.operation !== "video_i2va") {
        imageBranchIntentRef.current = {
          canvasId: recovery.canvasId,
          parentNodeId: recovery.parentNodeId,
          operation: recovery.operation,
          intentId: recovery.intentId,
          sourceBindingId: recovery.sourceBindingId,
          sourceType: recovery.sourceType,
          sourceId: recovery.sourceId,
          assetId: recovery.assetId,
          outputVersionId: recovery.outputVersionId,
          sourceChecksum: recovery.sourceChecksum,
          draftFingerprint: recovery.fingerprint,
          childNodeId: recovery.childNodeId,
          maskAssetId: recovery.maskAssetId,
          pendingRecovery: recovery,
        };
        await branchFromImageDraft({ operation: recovery.operation, instruction: recovery.instruction, selectionId: recovery.selectionId, generationSettings: safeRecoverySettings(recovery.generationSettings), acceptMeteredGeneration: recovery.acceptMeteredGeneration === true }, parent);
        return;
      }
      if (recovery.kind === "video" && recovery.workflowSelectorId && recovery.operation === "video_i2va") {
        videoBranchIntentRef.current = {
          canvasId: recovery.canvasId,
          parentNodeId: recovery.parentNodeId,
          sourceBindingId: recovery.sourceBindingId,
          sourceType: recovery.sourceType,
          sourceId: recovery.sourceId,
          assetId: recovery.assetId,
          outputVersionId: recovery.outputVersionId,
          sourceChecksum: recovery.sourceChecksum,
          workflowSelectorId: recovery.workflowSelectorId,
          instruction: recovery.instruction,
          generationSettings: safeRecoverySettings(recovery.generationSettings),
          intentId: recovery.intentId,
          childNodeId: recovery.childNodeId,
          pendingRecovery: recovery,
        };
        await branchFromVideoDraft({ operation: "video_i2va", instruction: recovery.instruction, workflowSelectorId: recovery.workflowSelectorId, generationSettings: safeRecoverySettings(recovery.generationSettings) }, parent);
        return;
      }
    } catch (reason: unknown) {
      // A resumed branch has no modal panel, so keep the transport/server
      // reason visible in the mounted Canvas while preserving the receipt.
      setError(reason instanceof Error && reason.message ? reason.message : "The pending Canvas branch could not be resumed.");
    }
  }, [branchFromImageDraft, branchFromVideoDraft, pendingBranchRecovery]);
  const discardPendingBranch = useCallback(() => {
    if (!pendingBranchRecovery) return;
    removeBranchRecovery(pendingBranchRecovery);
    setPendingBranchRecovery(undefined);
    imageBranchIntentRef.current = undefined;
    videoBranchIntentRef.current = undefined;
    setNotice("The pending branch replay was discarded. The existing Canvas child and source remain unchanged.");
  }, [pendingBranchRecovery]);
  const openSelectionMore = useCallback(() => {
    setNotice(presentation === "primary" ? "Open Production Graph for technical Canvas actions." : "Use the Canvas Inspector for technical actions.");
  }, [presentation]);
  const effectiveSelectionActionCapabilities = useMemo(() => {
    if (projectScopeReady) return selectionActionCapabilities;
    const reason = "Current Project scope is unavailable; reconnect before using this action.";
    const gated: Partial<Record<CanvasSelectionToolbarAction, CanvasSelectionToolbarActionCapability>> = { ...selectionActionCapabilities };
    (['inpaint', 'edit', 'variation', 'create-video', 'use-as-reference', 'open-in-create', 'add-to-storyboard'] as const).forEach((action) => { gated[action] = { enabled: false, reason }; });
    return gated;
  }, [projectScopeReady, selectionActionCapabilities]);

  const convertSelectedGroup = useCallback(async (targetGroupId = selectedGroupIdRef.current) => {
    const current = hydrationRef.current;
    const group = current?.revision.graph.groups.find((entry) => entry.groupId === targetGroupId);
    if (!current || !group || !onConvertGroupToStoryboard) return;
    setConvertingGroup(true); setError(undefined); setNotice(undefined);
    try {
      await onConvertGroupToStoryboard({
        canvasId: current.canvas.canvasId,
        revisionId: current.revision.revisionId,
        revisionChecksum: current.revision.checksum,
        groupId: group.groupId,
        title: group.title,
      });
      setNotice(`Storyboard conversion requested for ${group.title}.`);
    } catch { setError("Storyboard conversion could not be started. Reload the Canvas and try again."); }
    finally { setConvertingGroup(false); }
  }, [onConvertGroupToStoryboard]);

  const handleGroupFrameAction = useCallback((groupId: string, action: CanvasGroupFrameAction) => {
    if (action === "ungroup") ungroup(groupId);
    else if (action === "convert-storyboard") void convertSelectedGroup(groupId);
  }, [convertSelectedGroup, ungroup]);
  groupActionRef.current = handleGroupFrameAction;

  const showDialog = useCallback((mode: CanvasDialogMode) => {
    const current = hydrationRef.current;
    setError(undefined);
    setNotice(undefined);
    if (mode === "create") {
      createIntentRef.current = undefined;
      setDraftTitle("");
      setDraftBrief("");
    } else if (mode === "rename" && current) {
      setDraftTitle(current.canvas.title);
      setDraftBrief(current.canvas.brief);
    } else if (mode === "duplicate" && current) {
      duplicateIntentRef.current = undefined;
      setDraftTitle(`${current.canvas.title} copy`);
      setDraftBrief(current.canvas.brief);
    }
    setDialog(mode);
  }, []);

  const closeDialog = useCallback(() => {
    if (busy) return;
    createIntentRef.current = undefined;
    duplicateIntentRef.current = undefined;
    setDialog(undefined);
  }, [busy]);

  const refreshAfterDocumentConflict = useCallback(async (canvasId: string, message: string) => {
    try {
      const latest = await apiClient.getCanvas(canvasId);
      if (!mountedRef.current || hydrationRef.current?.canvas.canvasId !== canvasId) return;
      publishHydration(latest);
      setError(message);
    } catch {
      if (mountedRef.current) setError(`${message} The latest Canvas could not be reloaded.`);
    }
  }, [apiClient, publishHydration]);

  const renameCanvas = useCallback(async () => {
    const current = hydrationRef.current;
    const title = draftTitle.trim();
    if (!current || !title || !apiClient.updateCanvas) return;
    const generation = canvasGenerationRef.current;
    setBusy(true); setError(undefined); setNotice(undefined);
    try {
      const canvas = await apiClient.updateCanvas(current.canvas.canvasId, { title, expectedRevisionChecksum: current.revision.checksum });
      if (!mountedRef.current || canvasGenerationRef.current !== generation || hydrationRef.current?.canvas.canvasId !== current.canvas.canvasId) return;
      publishHydration({ ...current, canvas }, { resetLayout: false });
      setDialog(undefined);
      setNotice("Canvas renamed.");
    } catch (reason: unknown) {
      if (isLayoutConflict(reason)) await refreshAfterDocumentConflict(current.canvas.canvasId, "Canvas changed elsewhere. The latest version was loaded; review your name and save again.");
      else if (mountedRef.current) setError("Canvas could not be renamed. Your draft is still available.");
    } finally {
      if (mountedRef.current && canvasGenerationRef.current === generation) setBusy(false);
    }
  }, [apiClient, draftTitle, publishHydration, refreshAfterDocumentConflict]);

  const duplicateCanvas = useCallback(async () => {
    const current = hydrationRef.current;
    const title = draftTitle.trim();
    if (!current || !title) return;
    if (!apiClient.duplicateCanvas) { setError("Canvas duplication is unavailable in this Studio runtime."); return; }
    const generation = beginCanvasTransition();
    setBusy(true); setError(undefined); setNotice(undefined);
    try {
      const idempotencyKey = duplicateIntentRef.current ?? `canvas-duplicate-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
      duplicateIntentRef.current = idempotencyKey;
      const duplicated = await apiClient.duplicateCanvas(current.canvas.canvasId, {
        expectedRevisionId: current.revision.revisionId,
        expectedRevisionChecksum: current.revision.checksum,
        expectedLayoutRevision: current.layout.revision,
        title,
        idempotencyKey,
      });
      if (!mountedRef.current || canvasGenerationRef.current !== generation) return;
      duplicateIntentRef.current = undefined;
      setDialog(undefined);
      publishHydration(duplicated, { history: "push" });
      setCanvasChoices([]);
      setNotice("Canvas duplicated. You are viewing the independent copy.");
    } catch (reason: unknown) {
      if (isLayoutConflict(reason)) await refreshAfterDocumentConflict(current.canvas.canvasId, "Canvas changed elsewhere. The latest version was loaded; review the duplicate name and try again.");
      else if (mountedRef.current) {
        // beginCanvasTransition invalidates the previous layout writer. Restore
        // the captured source acknowledgement so closing a failed dialog does
        // not leave drag saves disabled until a page reload.
        publishHydration(current);
        setError("Canvas could not be duplicated. Your draft is still available.");
      }
    } finally {
      if (mountedRef.current && canvasGenerationRef.current === generation) setBusy(false);
    }
  }, [apiClient, beginCanvasTransition, draftTitle, publishHydration, refreshAfterDocumentConflict]);

  const returnToLibrary = useCallback(async (history: "push" | "replace" = "push") => {
    beginCanvasTransition();
    clearHydration();
    setNotFound(false);
    setError(undefined);
    setNotice(undefined);
    try { setCanvasChoices(apiClient.listCanvases ? await apiClient.listCanvases() : []); }
    catch { setError("Canvas library could not be loaded. Check the API and try again."); }
    onCanvasExit?.({ history });
  }, [apiClient, beginCanvasTransition, clearHydration, onCanvasExit]);

  const setArchived = useCallback(async (archived: boolean) => {
    const current = hydrationRef.current;
    if (!current || !apiClient.updateCanvas) return;
    const generation = canvasGenerationRef.current;
    setBusy(true); setError(undefined); setNotice(undefined);
    try {
      const canvas = await apiClient.updateCanvas(current.canvas.canvasId, { status: archived ? "archived" : "active", expectedRevisionChecksum: current.revision.checksum });
      if (!mountedRef.current || canvasGenerationRef.current !== generation || hydrationRef.current?.canvas.canvasId !== current.canvas.canvasId) return;
      if (archived) {
        setDialog(undefined);
        await returnToLibrary("replace");
      } else {
        publishHydration({ ...current, canvas }, { resetLayout: false });
        setNotice("Canvas restored to the active library.");
      }
    } catch (reason: unknown) {
      if (isLayoutConflict(reason)) await refreshAfterDocumentConflict(current.canvas.canvasId, `Canvas changed elsewhere. The latest version was loaded; ${archived ? "archive" : "restore"} it again after review.`);
      else if (mountedRef.current) setError(`Canvas could not be ${archived ? "archived" : "restored"}.`);
    } finally {
      if (mountedRef.current && canvasGenerationRef.current === generation) setBusy(false);
    }
  }, [apiClient, publishHydration, refreshAfterDocumentConflict, returnToLibrary]);

  const lifecycleDialogs = <>
    <Dialog open={dialog === "create"} title="Create Canvas" onClose={closeDialog}>
      <div className="canvas-lifecycle-form">
        {error && <Notice tone="danger" role="alert">{error}</Notice>}
        <Field label="Name" htmlFor="canvas-create-name" required error={!draftTitle.trim() ? "Enter a name." : undefined}><Input id="canvas-create-name" autoFocus value={draftTitle} onChange={(event) => { createIntentRef.current = undefined; setDraftTitle(event.target.value); }} /></Field>
        <Field label="Description (optional)" htmlFor="canvas-create-description"><Textarea id="canvas-create-description" value={draftBrief} onChange={(event) => { createIntentRef.current = undefined; setDraftBrief(event.target.value); }} rows={3} /></Field>
        <div className="canvas-dialog-actions"><Button onClick={closeDialog} disabled={busy}>Cancel</Button><Button variant="primary" loading={busy} disabled={!draftTitle.trim()} onClick={() => void createCanvas()}>Create Canvas</Button></div>
      </div>
    </Dialog>
    <Dialog open={dialog === "rename"} title="Rename Canvas" onClose={closeDialog}>
      <div className="canvas-lifecycle-form">
        {error && <Notice tone="danger" role="alert">{error}</Notice>}
        <Field label="Name" htmlFor="canvas-rename-name" required error={!draftTitle.trim() ? "Enter a name." : undefined}><Input id="canvas-rename-name" autoFocus value={draftTitle} onChange={(event) => setDraftTitle(event.target.value)} /></Field>
        <div className="canvas-dialog-actions"><Button onClick={closeDialog} disabled={busy}>Cancel</Button><Button variant="primary" loading={busy} disabled={!draftTitle.trim()} onClick={() => void renameCanvas()}>Save name</Button></div>
      </div>
    </Dialog>
    <Dialog open={dialog === "duplicate"} title="Duplicate Canvas" onClose={closeDialog}>
      <div className="canvas-lifecycle-form">
        {error && <Notice tone="danger" role="alert">{error}</Notice>}
        <p className="canvas-dialog-copy">The copy starts with the same board and durable references, but has its own history.</p>
        <Field label="Name" htmlFor="canvas-duplicate-name" required error={!draftTitle.trim() ? "Enter a name." : undefined}><Input id="canvas-duplicate-name" autoFocus value={draftTitle} onChange={(event) => { duplicateIntentRef.current = undefined; setDraftTitle(event.target.value); }} /></Field>
        <div className="canvas-dialog-actions"><Button onClick={closeDialog} disabled={busy}>Cancel</Button><Button variant="primary" loading={busy} disabled={!draftTitle.trim()} onClick={() => void duplicateCanvas()}>Duplicate Canvas</Button></div>
      </div>
    </Dialog>
    <Dialog open={dialog === "archive"} title="Archive Canvas" onClose={closeDialog}>
      <div className="canvas-lifecycle-form">
        {error && <Notice tone="danger" role="alert">{error}</Notice>}
        <p className="canvas-dialog-copy">Archive this Canvas? Its board and complete history stay available and can be restored later.</p>
        <div className="canvas-dialog-actions"><Button onClick={closeDialog} disabled={busy}>Cancel</Button><Button variant="danger" loading={busy} onClick={() => void setArchived(true)}>Archive Canvas</Button></div>
      </div>
    </Dialog>
  </>;

  if (loading) return <section className="canvas-workspace canvas-loading" data-testid="canvas-workspace"><p className="eyebrow">CANVAS</p><h1>Loading Canvas…</h1></section>;
  if (notFound && !hydration) return <section className="canvas-workspace canvas-error" data-testid="canvas-workspace" role="status"><p className="eyebrow">CANVAS</p><h1>Canvas not found</h1><p>This Canvas may have moved or may no longer be available. The address was kept so you can retry safely.</p><Button onClick={() => void returnToLibrary()}>Back to Canvases</Button></section>;
  if (error && !hydration && !dialog) return <section className="canvas-workspace canvas-error" data-testid="canvas-workspace" role="alert"><p className="eyebrow">CANVAS</p><h1>Canvas unavailable</h1><p>{error}</p><button className="secondary-button" type="button" onClick={() => void loadCanvas()}>Retry Canvas</button></section>;
  if (!hydration) return (
    <><section className={`canvas-workspace ${presentation === "primary" ? "canvas-workspace-primary" : ""}`} data-testid="canvas-workspace" aria-label="Canvas library">
      <header className="canvas-workspace-header"><div><p className="eyebrow">PROJECT / CANVAS</p><h1>Canvases</h1><p className="heading-copy">Open a visual workspace or start a new one. Archived Canvases remain recoverable.</p></div><button className="primary-button" type="button" onClick={() => showDialog("create")}>New Canvas</button></header>
      {error && !dialog && <Notice tone="danger" role="alert">{error}</Notice>}
      <section className="canvas-library-section" aria-labelledby="active-canvases-heading"><div className="canvas-library-heading"><h2 id="active-canvases-heading">Active Canvases</h2><span>{canvasChoices.filter((canvas) => canvas.status !== "archived").length}</span></div>
        {canvasChoices.every((canvas) => canvas.status === "archived") ? <section className="studio-empty-state panel-card"><div><h3>No active Canvases</h3><p>Create a Canvas when you are ready to shape a new piece.</p></div></section> : <div className="canvas-history-list" aria-label="Active Canvases">{canvasChoices.filter((canvas) => canvas.status !== "archived").map((canvas) => <article className="canvas-history-item canvas-library-card" key={canvas.canvasId}><div><strong>{canvas.title}</strong><span>{canvas.brief || "Visual workspace"}</span></div><button className="secondary-button" type="button" onClick={() => void openCanvas(canvas.canvasId)}>Open Canvas</button></article>)}</div>}
      </section>
      <section className="canvas-library-section" aria-labelledby="archived-canvases-heading"><div className="canvas-library-heading"><h2 id="archived-canvases-heading">Archived Canvases</h2><span>{canvasChoices.filter((canvas) => canvas.status === "archived").length}</span></div>
        {canvasChoices.some((canvas) => canvas.status === "archived") ? <div className="canvas-history-list" aria-label="Archived Canvases">{canvasChoices.filter((canvas) => canvas.status === "archived").map((canvas) => <article className="canvas-history-item canvas-library-card" key={canvas.canvasId}><div><strong>{canvas.title}</strong><span>{canvas.brief || "Archived visual workspace"}</span></div><button className="secondary-button" type="button" onClick={() => void openCanvas(canvas.canvasId)}>View archived Canvas</button></article>)}</div> : <p className="canvas-library-empty">Archived Canvases will appear here without losing their history.</p>}
      </section>
    </section>{lifecycleDialogs}</>
  );
  const title = hydration.canvas.title;
  const groups = hydration.revision.graph.groups;
  const selectedGroup = groups.find((group) => group.groupId === selectedGroupId);
  const ungroupedSelection = selectedNodes.length >= 2 && selectedNodes.every((node) => !node.groupId);
  const selectedGroupAddable = Boolean(selectedGroup && selectedNodes.length > 0 && selectedNodes.some((node) => node.groupId !== selectedGroup.groupId) && selectedNodes.every((node) => !node.groupId || node.groupId === selectedGroup.groupId));
  const selectedGroupRemovable = Boolean(selectedGroup && selectedNodes.some((node) => node.groupId === selectedGroup.groupId));
  const primary = presentation === "primary";
  const archived = hydration.canvas.status === "archived";
  return (
    <><section className={`canvas-workspace ${primary ? "canvas-workspace-primary" : ""}`} data-testid="canvas-workspace" aria-label={primary ? "Canvas" : "Production Canvas"}>
      {primary ? <header className="canvas-workspace-header canvas-primary-header">
        <details className="canvas-selector" onToggle={event => { if (!event.currentTarget.open || !apiClient.listCanvases) return; const generation = canvasGenerationRef.current; void apiClient.listCanvases().then(choices => { if (mountedRef.current && canvasGenerationRef.current === generation) setCanvasChoices(choices); }).catch(() => { if (mountedRef.current && canvasGenerationRef.current === generation) setNotice("Canvas一覧を取得できませんでした。もう一度開いてください。"); }); }}><summary aria-label="Choose Canvas"><span role="heading" aria-level={1}>{title}</span><span aria-hidden="true">⌄</span></summary><div>{[hydration.canvas, ...canvasChoices.filter(canvas => canvas.canvasId !== hydration.canvas.canvasId && canvas.status !== "archived")].map(canvas => <button type="button" key={canvas.canvasId} onClick={event => { event.currentTarget.closest("details")?.removeAttribute("open"); if (canvas.canvasId !== hydration.canvas.canvasId) void openCanvas(canvas.canvasId); }} disabled={busy}>{canvas.title}</button>)}</div></details>
        <div className="canvas-header-actions"><button className="secondary-button" type="button" aria-label={agentPlanOpen ? "Hide Agent" : "Open Agent"} onClick={() => setAgentPlanOpen((open) => !open)} disabled={archived}>Agent <StudioIcon name="assistant" /></button><button className="secondary-button" type="button" aria-label="Open Production Graph" onClick={() => onOpenProductionGraph?.(hydration.canvas.canvasId)} disabled={busy}><StudioIcon name="canvas" />Production Graph</button></div>
        {archived && <Notice tone="warning">Archived — read-only until restored.</Notice>}
        <details className="canvas-document-actions"><summary aria-label="Canvas document actions">•••</summary><div><button type="button" onClick={() => showDialog("rename")} disabled={busy || archived}>Rename</button><button type="button" onClick={() => showDialog("duplicate")} disabled={busy}>Duplicate</button>{archived ? <button type="button" onClick={() => void setArchived(false)} disabled={busy}>Restore</button> : <button type="button" onClick={() => showDialog("archive")} disabled={busy}>Archive</button>}<button type="button" onClick={() => void returnToLibrary()} disabled={busy}>Back to Canvases</button><button type="button" onClick={() => openMaterials()} disabled={busy}>Materials &amp; History</button></div></details>
      </header> : <header className="canvas-workspace-header"><div><p className="eyebrow">ADVANCED / PRODUCTION GRAPH</p><h1>{title}</h1><p className="heading-copy">Durable multimodal production graph with reviewable outputs and typed Agent actions.</p></div><div className="canvas-header-actions"><button className="secondary-button" type="button" onClick={() => void commitAction({ actionType: "add_node", payload: { kind: "text", title: "New text node" } })} disabled={busy || archived}>Add node</button><button className="secondary-button" type="button" title="Adds a draft target only. Generation is a separate action." onClick={() => void commitAction({ actionType: "add_node", payload: { kind: "image", title: "Image reference target", execution: { kind: "image" } } })} disabled={busy || archived}>Add image target</button><button className="secondary-button" type="button" onClick={() => setAgentPlanOpen((open) => !open)} disabled={archived}>{agentPlanOpen ? "Hide Agent" : "Open Agent"}</button><button className="secondary-button" type="button" onClick={() => openMaterials()} disabled={busy}>Materials &amp; History</button></div></header>}
      {error && !dialog && <p className="canvas-inline-error" role="alert">{error}</p>}
      {notice && <p className="canvas-inline-notice" role="status">{notice}</p>}
      {pendingBranchRecovery && <Notice tone="warning" className="canvas-branch-recovery-notice" role="status">
        <strong>Pending Canvas branch needs resume</strong>
        <span>{pendingBranchRecovery.kind === "video" ? "The video branch request was not confirmed after the last connection." : "The image branch request was not confirmed after the last connection."} The exact request is saved for this Canvas source.</span>
        <div className="canvas-branch-recovery-actions"><Button onClick={() => void resumePendingBranch()} disabled={busy}>{busy ? "Resuming…" : "Resume branch"}</Button><Button onClick={discardPendingBranch} disabled={busy}>Discard replay</Button></div>
      </Notice>}
      {(ungroupedSelection || selectedGroupAddable || selectedGroupRemovable) && <div className="canvas-group-action-bar" role="toolbar" aria-label="Canvas group actions">
        {ungroupedSelection && <button className="secondary-button" type="button" onClick={() => void groupSelectedNodes()} disabled={busy || archived}>Group selected ({selectedNodes.length})</button>}
        {selectedGroup && selectedGroupAddable && <button className="secondary-button" type="button" onClick={() => updateGroupMembership(selectedGroup.groupId, true)} disabled={busy || archived}>Add selected to {selectedGroup.title}</button>}
        {selectedGroup && selectedGroupRemovable && <button className="secondary-button" type="button" onClick={() => updateGroupMembership(selectedGroup.groupId, false)} disabled={busy || archived}>Remove selected from {selectedGroup.title}</button>}
      </div>}
      {!primary && onConvertGroupToStoryboard && groups.length > 0 && <section className="panel-card canvas-agent-panel" aria-label="Storyboard conversion"><div><p className="eyebrow">STORYBOARD HANDOFF</p><h2>Create from a semantic group</h2><p className="canvas-agent-copy">Choose a persisted Canvas group. The handoff is pinned to this semantic revision, never to visual node coordinates.</p></div><div className="canvas-agent-actions"><label className="field-label" htmlFor="canvas-storyboard-group">Canvas group<select id="canvas-storyboard-group" value={selectedGroupId} onChange={(event) => setSelectedGroupId(event.target.value)}><option value="">Choose a group</option>{groups.map((group) => <option key={group.groupId} value={group.groupId}>{group.title}</option>)}</select></label><button className="primary-button" type="button" onClick={() => void convertSelectedGroup()} disabled={!selectedGroupId || convertingGroup}>{convertingGroup ? "Creating…" : "Create Storyboard"}</button></div></section>}
      <div className={`${primary ? "canvas-primary-board" : "canvas-workspace-grid"}${primary && agentPlanOpen ? " canvas-conversation-board" : ""}`}>
          {materialsOpen && <ProjectMaterialsTray materials={materials} activeTab={materialsTab} onTabChange={setMaterialsTab} onClose={() => setMaterialsOpen(false)} onPlace={(material) => placeExistingMaterial(material)} loadAssetMedia={projectScopeReady ? loadAssetMedia : undefined} scopeReady={projectScopeReady} />}
        <div className="canvas-main-column">
          <div className={`canvas-flow-shell ${primary ? "canvas-primary-flow" : ""}`} aria-label={primary ? "Canvas board" : "Canvas graph"} onDragOver={handleCanvasDragOver} onDrop={handleCanvasDrop}>
            <ReactFlow<CanvasFlowNode, CanvasFlowEdge> key={`${hydration.canvas.canvasId}:${presentation}:${flowResetKey}`} nodes={flowNodes} edges={flowEdges} nodeTypes={nodeTypes} minZoom={0.1} defaultViewport={hydration.layout.viewport} data-canvas-layout-epoch={flowResetKey} onNodesChange={onNodesChange} onNodeDragStart={archived ? undefined : onNodeDragStart} onNodeDragStop={archived ? undefined : onNodeDragStop} onNodeClick={undefined} nodesDraggable={!archived} nodesConnectable={!primary && !archived} connectOnClick={!primary && !archived} deleteKeyCode={null} elementsSelectable={false} onlyRenderVisibleElements={primary} onConnect={primary || archived ? undefined : (connection) => { if (connection.source && connection.target) { const source = flowNodesRef.current.find((node) => node.id === connection.source)?.data.canvasNode.nodeId ?? connection.source; const target = flowNodesRef.current.find((node) => node.id === connection.target)?.data.canvasNode.nodeId ?? connection.target; void commitAction({ actionType: "connect", nodeId: source, targetNodeId: target, payload: { sourceSlot: connection.sourceHandle ?? "output", targetSlot: connection.targetHandle ?? "input", relation: "depends_on" } }); } }} onMoveEnd={archived ? undefined : onMoveEnd} proOptions={{ hideAttribution: true }}>
              <Background gap={20} size={1} color="var(--line)" />
              {primary ? <CanvasViewportToolbar /> : <Controls showInteractive={false} />}
              <MiniMap position={primary ? "bottom-left" : "bottom-right"} pannable zoomable nodeColor={(node) => (node.data as { canvasNode?: CanvasNode } | undefined)?.canvasNode?.status === "stale" ? "var(--warning)" : "var(--accent)"} />
              <CanvasSelectionToolbar
                selectedNodes={selectedNodes}
                selectedProjectedNodeIds={selectedProjectedNodeIds}
                presentation={presentation}
                readOnly={archived}
                archived={archived}
                disabled={busy}
                actionCapabilities={effectiveSelectionActionCapabilities}
                showImageBranchActions={primary && selectedNodes.length === 1 && isImageBranchParent(selectedNodes[0])}
                onAction={onSelectionAction || imageGenerationApiClient || imageToolsApiClient || videoApiClient ? (action) => void handleSelectionToolbarAction(action) : undefined}
                onOpenHistory={apiClient.listRevisions ? () => void openSelectionHistory() : undefined}
                onMore={openSelectionMore}
              />
            </ReactFlow>
            {!primary && <p className="canvas-flow-source-note">Graph and bindings are server-owned. Dragging updates layout only.</p>}
          </div>
          {selectedNodes.length > 0 && <details className="canvas-reference-disclosure" open={!primary}><summary>References · {selectedNodes.length === 1 ? selectedNodes[0].title : `${selectedNodes.length} nodes`}</summary><CanvasReferencesPanel
            graph={hydration.revision.graph}
            targetNode={selectedNodes.length === 1 ? selectedNodes[0] : undefined}
            presentation={presentation}
            busy={busy}
            archived={archived}
            max={selectedNodeReferenceMax}
            onAdd={addCanvasReference}
            onRemove={removeCanvasReference}
          /></details>}

          {imageBranchPanel && imageCatalogState.status === "ready" && imageCatalogState.catalog && (
            <CanvasImageBranchPanel
              key={`${imageBranchPanel.canvasId}:${imageBranchPanel.parent.nodeId}:${imageBranchPanel.parent.currentOutput?.bindingId ?? "none"}`}
              parent={imageBranchPanel.parent}
              catalog={imageCatalogState.catalog}
              loadAssetMedia={loadAssetMedia}
              initialOperation={imageBranchPanel.operation}
              initialInstruction={agentEditInstruction}
              onClose={() => { if (!busy) { setImageBranchPanel(undefined); imageBranchIntentRef.current = undefined; } }}
              onSubmit={(draft) => branchFromImageDraft(draft, imageBranchPanel.parent)}
            />
          )}
          {imageToolsNode && imageToolsApiClient && canvasImageToolsItem(imageToolsNode) && (
            <ImageToolsWorkspace
              item={canvasImageToolsItem(imageToolsNode)!}
              apiClient={imageToolsApiClient}
              imageGenerationApiClient={imageGenerationApiClient}
              assets={imageToolAssets}
              loadAssetMedia={loadAssetMedia}
              onRunCreated={(runId) => {
                onRunStarted?.(runId);
                setNotice("Image Tool Run queued. The derived output will appear in Library / Gallery.");
              }}
              placeOutputLabel="Place result on Canvas"
              onPlaceOutput={async (output) => {
                // The derived OutputVersion is placed as a new node; the
                // source node and its adopted output are never modified.
                const inspected = await imageToolsApiClient.inspect({ sourceType: "output_version", sourceId: output.outputVersionId });
                await placeExistingMaterial({
                  key: "image-tools:" + output.outputVersionId,
                  origin: "generated",
                  title: imageToolsNode.title + " · Image Tools",
                  sourceType: "output_version",
                  sourceId: output.outputVersionId,
                  sourceChecksum: inspected.checksum,
                  assetId: inspected.assetId,
                  outputVersionId: output.outputVersionId,
                  mediaType: "picture",
                  previewUrl: "/api/v1/assets/" + inspected.assetId + "/content",
                  placeable: true,
                });
                setImageToolsNode(undefined);
              }}
              onClose={() => setImageToolsNode(undefined)}
            />
          )}
          {videoBranchPanel && videoCatalogState.status === "ready" && videoCatalogState.capabilities && videoCatalogState.profiles && (
            <CanvasVideoBranchPanel
              key={`${videoBranchPanel.canvasId}:${videoBranchPanel.parent.nodeId}:${videoBranchPanel.parent.currentOutput?.bindingId ?? "none"}`}
              parent={videoBranchPanel.parent}
              initialInstruction={agentEditInstruction}
              capabilities={videoCatalogState.capabilities}
              profiles={videoCatalogState.profiles}
              loadAssetMedia={loadAssetMedia}
              onClose={() => { if (!busy) { setVideoBranchPanel(undefined); videoBranchIntentRef.current = undefined; } }}
              onSubmit={(draft) => branchFromVideoDraft(draft, videoBranchPanel.parent)}
            />
          )}
        </div>
          {!archived && agentPlanOpen && <CanvasAgentPanel
            canvasId={hydration.canvas.canvasId}
            revisionId={hydration.revision.revisionId}
            revisionChecksum={hydration.revision.checksum}
            apiClient={apiClient}
            selectedNodeIds={selectedNodeIds}
            selectedNodes={selectedNodes}
            outputReview={<CanvasConversationOutputs nodes={selectedNodes} busy={busy} loadAssetMedia={loadAssetMedia} onAdopt={(nodeId, candidateId) => { void commitAction({ actionType: "adopt_output", nodeId, payload: { candidateId } }); }} />}
            onOpenRuns={onOpenRuns}
            capabilityClient={capabilityClient}
            onOpenEdit={selectedNodes.length === 1 && isImageBranchParent(selectedNodes[0]) ? (operation, instruction) => {
              const parent = selectedNodes[0];
              if (operation === "video_i2va") openVideoBranchPanel(parent);
              else openImageBranchPanel(operation, parent);
              setAgentEditInstruction(instruction);
            } : undefined}
            onGenerate={canGenerateSelected ? generateSelectedNodes : undefined}
            onHydrated={async () => { publishHydration(await apiClient.getCanvas(hydration.canvas.canvasId)); }}
          />}
        {!primary && !archived && <CanvasInspector
          node={selectedNode}
          onAction={(action) => void commitAction(action)}
          onOpen={openTarget}
          onHandoff={onHandoff}
          onHistory={() => void openHistory()}
          busy={busy}
          meteredReferenceGate={meteredReferenceGate}
          meteredReferenceRevisionKey={`${hydration.revision.revisionId}:${hydration.revision.checksum}:${selectedNode?.nodeId ?? ""}:${selectedNode?.execution?.modelId ?? ""}:${selectedNodeReferenceCount}`}
          onClose={() => { selectedNodeIdsRef.current = []; setSelectedNodeIds([]); setSelectedNodeId(undefined); }}
        />}
      </div>
      {!primary && historyOpen && <section className="canvas-history-panel panel-card" role="dialog" aria-label="Canvas revision history"><div className="canvas-inspector-heading"><div><p className="eyebrow">CANVAS HISTORY</p><h2>Semantic revisions</h2></div><button className="icon-button" type="button" aria-label="Close Canvas history" onClick={() => setHistoryOpen(false)}>×</button></div><div className="canvas-history-list">{history.length === 0 ? <p>No semantic revisions recorded yet.</p> : history.map((revision) => <article key={revision.revisionId} className={revision.revision === hydration.revision.revision ? "canvas-history-item current" : "canvas-history-item"}><strong>Revision {revision.revision}</strong><span>{revision.createdBy} · {revision.graph.nodes.length} nodes</span><small>{revision.changeSummary?.join(" · ") || "Canvas snapshot"}</small></article>)}</div></section>}
      {!primary && <footer className="canvas-revision-footer"><span>Revision {hydration.revision.revision}</span><span>{hydration.revision.createdBy === "agent" ? "Agent change" : "Semantic revision"}</span><span>{hydration.revision.graph.nodes.length} nodes · {hydration.revision.graph.edges.length} connections</span></footer>}
    </section>{lifecycleDialogs}</>
  );
}

export default CanvasWorkspace;
