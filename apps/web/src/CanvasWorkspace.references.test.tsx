import React from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CanvasWorkspace } from "./CanvasWorkspace";
import { createFakeCanvasApiClient } from "./api/canvasClient";
import { StudioApiError } from "./api/client";
import type { CanvasFlowNode } from "./canvas/canvasProjection";
import type { CanvasHydration } from "./api/canvasTypes";

const flowHarness = vi.hoisted(() => ({ props: undefined as Record<string, unknown> | undefined }));
vi.mock("@xyflow/react", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@xyflow/react")>();
  return { ...actual, ReactFlow: (props: Record<string, unknown>) => { flowHarness.props = props; return React.createElement("div", { "data-testid": "references-flow" }); } };
});

const checksum = "c".repeat(64);

function fixture(): CanvasHydration {
  const at = "2026-09-01T00:00:00Z";
  return {
    canvas: { canvasId: "cvs_reference_workspace", title: "Reference workspace", brief: "", status: "active", createdAt: at, updatedAt: at, currentRevisionId: "cvr_reference_workspace", currentRevisionChecksum: checksum },
    revision: { revisionId: "cvr_reference_workspace", canvasId: "cvs_reference_workspace", revision: 1, parentRevisionId: null, checksum, createdBy: "system", createdAt: at, graph: {
      schemaVersion: 1,
      nodes: [
        { nodeId: "cvn_reference_target", kind: "image", title: "Target image", status: "draft", execution: { kind: "image" }, currentOutput: null, candidates: [], staleInputs: [], orderIndex: 0 },
        { nodeId: "cvn_reference_source", kind: "image", title: "Adopted source", status: "accepted", currentOutput: { bindingId: "cvb_reference_source", sourceType: "asset", sourceId: "ast_reference_source", sourceChecksum: checksum }, candidates: [], staleInputs: [], orderIndex: 1 },
      ],
      edges: [], groups: [],
    } },
    layout: { canvasId: "cvs_reference_workspace", revision: 1, nodes: { cvn_reference_target: { x: 0, y: 0 }, cvn_reference_source: { x: 300, y: 0 } }, groups: {}, viewport: { x: 0, y: 0, zoom: 1 }, updatedAt: at },
  };
}

function flowProps(): { nodes: CanvasFlowNode[] } {
  if (!flowHarness.props) throw new Error("React Flow props were not captured");
  return flowHarness.props as unknown as { nodes: CanvasFlowNode[] };
}

afterEach(() => { flowHarness.props = undefined; vi.restoreAllMocks(); });

describe("CanvasWorkspace multi-reference flow", () => {
  it("creates a draft image execution target without running it, then accepts the pinned source edge", async () => {
    const initial = fixture();
    const source = initial.revision.graph.nodes.find((node) => node.nodeId === "cvn_reference_source");
    if (!source) throw new Error("fixture source missing");
    const sourceOnly: CanvasHydration = {
      ...initial,
      revision: { ...initial.revision, graph: { schemaVersion: 1, nodes: [source], edges: [], groups: [] } },
      layout: { ...initial.layout, nodes: { [source.nodeId]: { x: 0, y: 0 } } },
    };
    const client = createFakeCanvasApiClient(sourceOnly);
    const createAction = vi.spyOn(client, "createAction");
    render(<CanvasWorkspace initialHydration={sourceOnly} apiClient={client} presentation="production-graph" />);
    expect(await screen.findByRole("heading", { name: "Reference workspace" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Add image target" }));
    await waitFor(() => expect(createAction).toHaveBeenCalledTimes(1));
    expect(createAction.mock.calls[0][1].action).toEqual({
      actionType: "add_node",
      payload: { kind: "image", title: "Image reference target", execution: { kind: "image" } },
    });
    const target = flowProps().nodes.find((node) => node.data.canvasNode.title === "Image reference target");
    expect(target?.data.canvasNode.status).toBe("draft");
    expect(target?.data.canvasNode.currentOutput).toBeNull();

    act(() => target?.data.onSelect?.(target.data.canvasNode.nodeId));
    fireEvent.click(await screen.findByRole("button", { name: "Add Adopted source as reference" }));
    await waitFor(() => expect(createAction).toHaveBeenCalledTimes(2));
    expect(createAction.mock.calls[1][1].action).toEqual({
      actionType: "connect",
      nodeId: "cvn_reference_source",
      targetNodeId: target?.data.canvasNode.nodeId,
      payload: { relation: "reference", sourceSlot: "output", targetSlot: "reference" },
    });
    expect(createAction.mock.calls.map(([, request]) => request.action.actionType)).toEqual(["add_node", "connect"]);
    const reopened = await client.getCanvas(sourceOnly.canvas.canvasId);
    expect(reopened.revision.graph.edges).toEqual(expect.arrayContaining([
      expect.objectContaining({
        sourceNodeId: "cvn_reference_source",
        targetNodeId: target?.data.canvasNode.nodeId,
        relation: "reference",
        sourceSlot: "output",
        targetSlot: "reference",
      }),
    ]));
  });

  it("adds and removes strict reference edges, retrying response loss with the exact request", async () => {
    const initial = fixture();
    const client = createFakeCanvasApiClient(initial);
    const originalCreate = client.createAction.bind(client);
    const createAction = vi.spyOn(client, "createAction")
      .mockRejectedValueOnce(new Error("response lost"))
      .mockImplementation((...args) => originalCreate(...args));
    render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" />);
    expect(await screen.findByRole("heading", { name: "Reference workspace" })).toBeInTheDocument();
    act(() => flowProps().nodes.find((node) => node.data.canvasNode.nodeId === "cvn_reference_target")?.data.onSelect?.("cvn_reference_target"));
    const add = await screen.findByRole("button", { name: "Add Adopted source as reference" });
    fireEvent.click(add);
    await waitFor(() => expect(createAction).toHaveBeenCalledTimes(2));
    const first = createAction.mock.calls[0][1];
    const retry = createAction.mock.calls[1][1];
    expect(retry).toEqual(first);
    expect(retry.action).toEqual({ actionType: "connect", nodeId: "cvn_reference_source", targetNodeId: "cvn_reference_target", payload: { relation: "reference", sourceSlot: "output", targetSlot: "reference" } });
    expect(retry.expectedRevisionChecksum).toBe(checksum);
    expect(retry.idempotencyKey).toContain("canvas-reference:add:");
    expect(await screen.findByRole("button", { name: "Remove Adopted source from references" })).toBeEnabled();
    fireEvent.click(screen.getByRole("button", { name: "Remove Adopted source from references" }));
    await waitFor(() => expect(createAction).toHaveBeenCalledTimes(3));
    expect(createAction.mock.calls[2][1].action).toEqual({ actionType: "disconnect", payload: { edgeId: expect.stringMatching(/^cve2_/) } });
    expect(await screen.findByText("No references selected yet.")).toBeInTheDocument();
  });

  it("surfaces a stale revision conflict without fetching or silently rebasing", async () => {
    const initial = fixture();
    const client = createFakeCanvasApiClient(initial);
    const createAction = vi.spyOn(client, "createAction").mockRejectedValue(new StudioApiError(409, "conflict", "stale"));
    const getCanvas = vi.spyOn(client, "getCanvas");
    render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" />);
    expect(await screen.findByRole("heading", { name: "Reference workspace" })).toBeInTheDocument();
    act(() => flowProps().nodes.find((node) => node.data.canvasNode.nodeId === "cvn_reference_target")?.data.onSelect?.("cvn_reference_target"));
    fireEvent.click(await screen.findByRole("button", { name: "Add Adopted source as reference" }));
    await waitFor(() => expect(createAction).toHaveBeenCalledTimes(1));
    expect(getCanvas).not.toHaveBeenCalled();
    expect(await screen.findByRole("alert")).toHaveTextContent(/no references were silently rebased/i);
  });
});

