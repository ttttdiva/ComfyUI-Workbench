import type { CanvasAction, CanvasEdge, CanvasGraph, CanvasNode } from "../api/canvasTypes";

/** The UI contract deliberately caps explicit Canvas references at three.
 * Provider/model capability is still server-owned and is never inferred from
 * this display cap; the action endpoint remains the final authority. */
export const CANVAS_REFERENCE_UI_MAX = 3;

/**
 * Build a bounded, deterministic idempotency key without putting durable
 * lineage fields (asset IDs/checksums/paths) into the action envelope. The
 * server accepts keys up to 255 characters; hashing the operation tuple also
 * keeps that boundary safe for the longest valid Canvas/node IDs.
 */
export function canvasReferenceActionKey(operation: "add" | "remove", canvasId: string, targetNodeId: string, subjectId: string, revisionChecksum: string): string {
  const value = `${operation}:${canvasId}:${targetNodeId}:${subjectId}:${revisionChecksum}`;
  let first = 2166136261;
  let second = 2246822519;
  for (const character of value) {
    const code = character.charCodeAt(0);
    first = Math.imul(first ^ code, 16777619);
    second = Math.imul(second ^ code, 3266489917);
  }
  return `canvas-reference:${operation}:${(first >>> 0).toString(16).padStart(8, "0")}${(second >>> 0).toString(16).padStart(8, "0")}`;
}

export type CanvasReferenceCandidateState = "eligible" | "selected" | "candidate-only" | "unavailable" | "unsupported";

export interface CanvasReferenceCandidate {
  /** The only durable identifier that may cross the Canvas reference action. */
  sourceNodeId: string;
  title: string;
  kind: CanvasNode["kind"];
  state: CanvasReferenceCandidateState;
  reason?: string;
}

export interface CanvasReferenceSelection {
  targetNodeId: string;
  current: CanvasReferenceCandidate[];
  candidates: CanvasReferenceCandidate[];
  targetSupported: boolean;
  targetReason?: string;
  max: number;
}

/**
 * A multi-reference edge is intentionally narrower than the general Canvas
 * `reference` relation used by older branch actions.  Only this exact shape
 * represents an explicit image reference set.
 */
export function isCanvasReferenceEdge(edge: CanvasEdge): boolean {
  return edge.relation === "reference" && edge.sourceSlot === "output" && edge.targetSlot === "reference";
}

export function canvasReferenceEdges(graph: CanvasGraph, targetNodeId?: string): CanvasEdge[] {
  return graph.edges.filter((edge) => isCanvasReferenceEdge(edge) && (!targetNodeId || edge.targetNodeId === targetNodeId));
}

function canonicalSourceId(node: CanvasNode): string | undefined {
  const binding = node.currentOutput;
  if (!binding || !/^[0-9a-f]{64}$/.test(binding.sourceChecksum ?? "")) return undefined;
  if (binding.sourceType === "asset") {
    const id = binding.assetId ?? binding.sourceId;
    return /^ast_[A-Za-z0-9_-]{8,160}$/.test(id) ? id : undefined;
  }
  if (binding.sourceType === "output_version") {
    const id = binding.outputVersionId ?? binding.sourceId;
    // OutputVersion lineage is only usable when it still points at the
    // canonical Asset that carries the immutable media bytes.  Do not infer
    // an asset from sourceId: a missing or malformed asset binding must stay
    // unavailable in Primary and Advanced alike.
    const assetId = binding.assetId;
    if (!/^ast_[A-Za-z0-9_-]{8,160}$/.test(assetId ?? "")) return undefined;
    return /^outv_[A-Za-z0-9_-]{8,160}$/.test(id) ? id : undefined;
  }
  return undefined;
}

/** An adopted source must have a canonical, checksum-pinned Asset/OutputVersion. */
export function hasCanonicalCanvasReferenceSource(node: CanvasNode): boolean {
  // Mirror the server's adoption/readiness gate: a current binding is not
  // enough while the node is still drafting, queued, running, or in review.
  if (node.status !== "ready" && node.status !== "accepted") return false;
  if (node.staleInputs?.length) return false;
  return Boolean(canonicalSourceId(node));
}

function candidateFor(node: CanvasNode, state: CanvasReferenceCandidateState, reason?: string): CanvasReferenceCandidate {
  return { sourceNodeId: node.nodeId, title: node.title, kind: node.kind, state, ...(reason ? { reason } : {}) };
}

function sourceCandidate(node: CanvasNode, selected: boolean, disabledByCapacity: boolean, max: number): CanvasReferenceCandidate {
  if (selected) return candidateFor(node, "selected");
  if (node.kind !== "image" && node.kind !== "asset") return candidateFor(node, "unsupported", "Only image or image-asset nodes can supply a reference.");
  if (node.status === "stale" || node.status === "failed" || node.status === "blocked" || node.staleInputs?.length) return candidateFor(node, "unsupported", "This source is stale or unavailable; adopt a current output first.");
  if ((node.candidates?.length ?? 0) > 0 && !node.currentOutput) return candidateFor(node, "candidate-only", "Candidate only — adopt an output before using this node as a reference.");
  if (node.status !== "ready" && node.status !== "accepted") return candidateFor(node, "unavailable", "This source is not adopted and ready yet.");
  if (hasCanonicalCanvasReferenceSource(node)) {
    return disabledByCapacity
      ? candidateFor(node, "unsupported", `Reference set is full (${max}). Remove one before adding another.`)
      : candidateFor(node, "eligible");
  }
  if (node.currentOutput) return candidateFor(node, "unavailable", "Only a canonical adopted Asset or OutputVersion can be used as a reference.");
  return candidateFor(node, "unavailable", "No adopted canonical output is available for this node.");
}

/**
 * Build the single-target reference view from the hydrated graph. The helper
 * never returns asset IDs, checksums, run IDs, manifests, paths, or provider
 * payloads; callers can safely use its values for presentation and node-ID
 * actions only.
 */
export function getCanvasReferenceSelection(graph: CanvasGraph, targetNodeId: string, max = CANVAS_REFERENCE_UI_MAX): CanvasReferenceSelection {
  const referenceMax = Number.isFinite(max) ? Math.max(0, Math.floor(max)) : CANVAS_REFERENCE_UI_MAX;
  const target = graph.nodes.find((node) => node.nodeId === targetNodeId);
  // A reference set is only meaningful for an image execution target.  The
  // node kind alone is not sufficient: a draft image node without the image
  // execution binding must remain closed in the UI just like the server's
  // eligibility gate.
  const targetSupported = target?.kind === "image" && target.execution?.kind === "image";
  const targetReason = !target
    ? "Select an image node to manage its references."
    : !targetSupported
      ? "References can only be attached to an image execution target."
      : undefined;
  const edges = canvasReferenceEdges(graph, targetNodeId);
  const sourceById = new Map(graph.nodes.map((node) => [node.nodeId, node]));
  const selectedIds = new Set<string>();
  const current: CanvasReferenceCandidate[] = [];
  edges.forEach((edge) => {
    if (selectedIds.has(edge.sourceNodeId)) return;
    selectedIds.add(edge.sourceNodeId);
    const source = sourceById.get(edge.sourceNodeId);
    current.push(source
      ? candidateFor(source, "selected")
      : { sourceNodeId: edge.sourceNodeId, title: "Unavailable source", kind: "asset", state: "unavailable", reason: "The source node is no longer present in this revision." });
  });
  const capacityReached = current.length >= referenceMax;
  const candidates = graph.nodes
    .filter((node) => node.nodeId !== targetNodeId)
    .map((node) => sourceCandidate(node, selectedIds.has(node.nodeId), capacityReached, referenceMax))
    .filter((candidate) => candidate.state !== "selected");
  return { targetNodeId, current, candidates, targetSupported, targetReason, max: referenceMax };
}

export function canvasReferenceConnectAction(sourceNodeId: string, targetNodeId: string): CanvasAction {
  return {
    actionType: "connect",
    nodeId: sourceNodeId,
    targetNodeId,
    payload: { relation: "reference", sourceSlot: "output", targetSlot: "reference" },
  };
}

export function canvasReferenceDisconnectAction(edgeId: string): CanvasAction {
  return { actionType: "disconnect", payload: { edgeId } };
}
