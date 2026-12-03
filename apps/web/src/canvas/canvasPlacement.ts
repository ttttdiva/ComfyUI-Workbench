import type { XYPosition } from "@xyflow/react";

export interface CanvasPlacementNode {
  nodeId: string;
  position: XYPosition;
  width?: number | null;
  height?: number | null;
}

export interface AdjacentPlacementOptions {
  /** Fixed gap between the parent and the first child candidate. */
  gap?: number;
  /** Vertical step used when the first candidate collides. */
  step?: number;
  width?: number;
  height?: number;
  maxAttempts?: number;
}

function overlaps(candidate: XYPosition, width: number, height: number, occupied: CanvasPlacementNode[], gap: number): boolean {
  return occupied.some((node) => {
    const nodeWidth = node.width ?? width;
    const nodeHeight = node.height ?? height;
    return candidate.x < node.position.x + nodeWidth + gap
      && candidate.x + width + gap > node.position.x
      && candidate.y < node.position.y + nodeHeight + gap
      && candidate.y + height + gap > node.position.y;
  });
}

/**
 * Choose a deterministic position for a semantic child branch.
 *
 * The first slot is immediately to the right of the parent.  Collisions are
 * resolved by walking down a fixed column, so the result does not depend on
 * DOM order, viewport state, current time, or random values. If no slot is
 * available within the bounded search, `undefined` is returned so the caller
 * can keep the semantic branch reviewable while failing closed on placement.
 */
export function adjacentCanvasNodePosition(
  nodes: readonly CanvasPlacementNode[],
  parentNodeId: string,
  childNodeId: string,
  options: AdjacentPlacementOptions = {},
): XYPosition | undefined {
  const parent = nodes.find((node) => node.nodeId === parentNodeId);
  if (!parent) return undefined;
  const gap = options.gap ?? 48;
  const step = options.step ?? 300;
  const width = options.width ?? 336;
  const height = options.height ?? 252;
  const maxAttempts = Math.max(1, options.maxAttempts ?? 100);
  const occupied = nodes.filter((node) => node.nodeId !== childNodeId);
  const base = { x: parent.position.x + (parent.width ?? width) + gap, y: parent.position.y };
  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    const candidate = { x: base.x, y: base.y + attempt * step };
    if (!overlaps(candidate, width, height, occupied, gap)) return candidate;
  }
  return undefined;
}
