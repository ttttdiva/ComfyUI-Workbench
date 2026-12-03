import React from "react";
import { act, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CanvasWorkspace } from "./CanvasWorkspace";
import { createFakeCanvasApiClient } from "./api/canvasClient";
import type { CanvasFlowNode } from "./canvas/canvasProjection";
import type { CanvasHydration } from "./api/canvasTypes";

const harness = vi.hoisted(() => ({ props: undefined as Record<string, unknown> | undefined }));
vi.mock("@xyflow/react", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@xyflow/react")>();
  return {
    ...actual,
    ReactFlow: (props: Record<string, unknown>) => { harness.props = props; return React.createElement("div", { "data-testid": "frames-flow" }); },
  };
});

afterEach(() => { harness.props = undefined; vi.restoreAllMocks(); });

function fixture(): CanvasHydration {
  const at = "2026-08-31T00:00:00Z";
  return {
    canvas: { canvasId: "cvs_workspace_frames", title: "Frames", brief: "", status: "active", createdAt: at, updatedAt: at, currentRevisionId: "cvr_workspace_frames", currentRevisionChecksum: "checksum-frames" },
    revision: { revisionId: "cvr_workspace_frames", canvasId: "cvs_workspace_frames", revision: 1, parentRevisionId: null, checksum: "checksum-frames", createdBy: "system", createdAt: at, graph: {
      schemaVersion: 1,
      nodes: [
        { nodeId: "cvn_workspace_frames_a", kind: "text", title: "A", status: "ready", staleInputs: [], candidates: [], currentOutput: null, orderIndex: 0, groupId: "cvg_workspace_frames" },
        { nodeId: "cvn_workspace_frames_b", kind: "image", title: "B", status: "ready", staleInputs: [], candidates: [], currentOutput: null, orderIndex: 1, groupId: "cvg_workspace_frames" },
      ], edges: [], groups: [{ groupId: "cvg_workspace_frames", title: "Direction", nodeIds: ["cvn_workspace_frames_a", "cvn_workspace_frames_b"], orderIndex: 0 }],
    } },
    layout: { canvasId: "cvs_workspace_frames", revision: 1, nodes: { cvn_workspace_frames_a: { x: 100, y: 100, width: 240, height: 150 }, cvn_workspace_frames_b: { x: 380, y: 100, width: 240, height: 150 } }, groups: { cvg_workspace_frames: { x: 72, y: 58, width: 580, height: 230 } }, viewport: { x: 0, y: 0, zoom: 1 }, updatedAt: at },
  };
}

type FlowProps = { nodes: CanvasFlowNode[]; onNodeDragStart: (event: unknown, node: CanvasFlowNode) => void; onNodeDragStop: (event: unknown, node: CanvasFlowNode, nodes: CanvasFlowNode[]) => void; onNodesChange: (changes: Array<{ type: string; id: string; position?: { x: number; y: number }; dragging?: boolean }>) => void };

describe("CanvasWorkspace Frames gestures", () => {
  it("moves a frame and all member tiles by one layout-only delta", async () => {
    const initial = fixture();
    const client = createFakeCanvasApiClient(initial);
    const updateLayout = vi.spyOn(client, "updateLayout");
    render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" />);
    expect(await screen.findByRole("heading", { name: "Frames" })).toBeInTheDocument();
    const flow = harness.props as unknown as FlowProps;
    const frame = flow.nodes.find((node) => node.data.canvasGroup?.groupId === "cvg_workspace_frames")!;
    const moved = { ...frame, position: { x: 122, y: 98 } };
    act(() => flow.onNodeDragStart(undefined, frame));
    act(() => flow.onNodesChange([{ type: "position", id: frame.id, position: moved.position }]));
    act(() => flow.onNodeDragStop(undefined, moved, [moved]));
    await waitFor(() => expect(updateLayout).toHaveBeenCalledTimes(1));
    expect(updateLayout.mock.calls[0][1]).toMatchObject({ groups: { cvg_workspace_frames: { x: 122, y: 98, width: 580, height: 230 } }, nodes: { cvn_workspace_frames_a: { x: 150, y: 140 }, cvn_workspace_frames_b: { x: 430, y: 140 } } });
  });
});
