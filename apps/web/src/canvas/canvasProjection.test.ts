import { describe, expect, it, vi } from "vitest";
import type { CanvasGraph, CanvasLayout } from "../api/canvasTypes";
import { projectCanvasGraph } from "./canvasProjection";

const graph: CanvasGraph = {
  schemaVersion: 1,
  nodes: [
    { nodeId: "cvn_text_projection", kind: "text", title: "Direction", instruction: "Write the concept", status: "ready", candidates: [], currentOutput: null, staleInputs: [], orderIndex: 0 },
    { nodeId: "cvn_image_projection", kind: "image", title: "Key image", instruction: "Choose the look", status: "review", candidates: [], currentOutput: null, staleInputs: [], orderIndex: 1 },
  ],
  edges: [{ edgeId: "cve2_projection", sourceNodeId: "cvn_text_projection", targetNodeId: "cvn_image_projection", relation: "depends_on" }],
  groups: [],
};

const layout: CanvasLayout = {
  canvasId: "cvs_projection_test",
  revision: 3,
  nodes: {
    cvn_text_projection: { x: 10, y: 20 },
    cvn_image_projection: { x: 420, y: 35, width: 512, height: 320 },
  },
  viewport: { x: -40, y: 12, zoom: 1.1 },
  updatedAt: "2026-08-31T00:00:00Z",
};

describe("Canvas graph projection", () => {
  it("uses media-first Primary defaults, durable geometry, opaque ids, and no technical edges", () => {
    const onResizeEnd = vi.fn();
    const projected = projectCanvasGraph(graph, layout, { presentation: "primary", onResizeEnd, resizable: true });
    const text = projected.nodes.find((node) => node.data.canvasNode.nodeId === "cvn_text_projection")!;
    const image = projected.nodes.find((node) => node.data.canvasNode.nodeId === "cvn_image_projection")!;
    expect(text).toMatchObject({ id: "primary-node-1", width: 280, height: 180, position: { x: 10, y: 20 } });
    expect(image).toMatchObject({ id: "primary-node-2", width: 512, height: 320, position: { x: 420, y: 35 }, deletable: false, ariaLabel: "Key image. Review. Canvas tile" });
    expect(image.data).toMatchObject({ presentation: "primary", resizable: true, onResizeEnd });
    expect(projected.edges).toEqual([expect.objectContaining({ id: "primary-edge-1", source: "primary-node-1", target: "primary-node-2", label: "depends on", sourceHandle: "output", targetHandle: "input" })]);
  });

  it("projects the same durable geometry with technical identities in Advanced", () => {
    const projected = projectCanvasGraph(graph, layout, { presentation: "production-graph" });
    const image = projected.nodes.find((node) => node.id === "cvn_image_projection")!;
    expect(image).toMatchObject({ width: 512, height: 320, position: { x: 420, y: 35 } });
    expect(image.data.resizable).toBe(false);
    expect(projected.edges).toEqual([expect.objectContaining({ id: "cve2_projection", source: "cvn_text_projection", target: "cvn_image_projection", label: "depends on" })]);
  });

  it("adds the server operation marker to the readable branch edge label", () => {
    const branchGraph: CanvasGraph = {
      ...graph,
      nodes: [
        ...graph.nodes,
        { nodeId: "cvn_variation_projection", kind: "image", title: "Variation", instruction: "Try another direction", status: "queued", candidates: [], currentOutput: null, staleInputs: [], payload: { branch_operation: "variation" }, orderIndex: 2 },
      ],
      edges: [...graph.edges, { edgeId: "cve2_variation_projection", sourceNodeId: "cvn_image_projection", targetNodeId: "cvn_variation_projection", relation: "reference" }],
    };
    const projected = projectCanvasGraph(branchGraph, layout, { presentation: "production-graph" });
    expect(projected.edges.find((edge) => edge.id === "cve2_variation_projection")?.label).toBe("reference · Variation");
  });
});
