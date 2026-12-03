import { describe, expect, it } from "vitest";
import type { CanvasHydration } from "../api/canvasTypes";
import { createFakeCanvasApiClient } from "../api/canvasClient";
import { projectCanvasGraph } from "./canvasProjection";

function hydration(): CanvasHydration {
  const createdAt = "2026-08-31T00:00:00Z";
  return {
    canvas: { canvasId: "cvs_frames_test", title: "Frames", brief: "", status: "active", createdAt, updatedAt: createdAt, currentRevisionId: "cvr_frames_1", currentRevisionChecksum: "checksum-1" },
    revision: {
      revisionId: "cvr_frames_1", canvasId: "cvs_frames_test", revision: 1, parentRevisionId: null, checksum: "checksum-1", createdBy: "system", createdAt,
      graph: {
        schemaVersion: 1,
        nodes: [
          { nodeId: "cvn_frames_a", kind: "text", title: "A", status: "ready", staleInputs: [], candidates: [], currentOutput: null, orderIndex: 0 },
          { nodeId: "cvn_frames_b", kind: "image", title: "B", status: "ready", staleInputs: [], candidates: [], currentOutput: null, orderIndex: 1 },
        ],
        edges: [],
        groups: [{ groupId: "cvg_frames_test", title: "Direction", nodeIds: ["cvn_frames_a", "cvn_frames_b"], orderIndex: 0 }],
      },
    },
    layout: {
      canvasId: "cvs_frames_test", revision: 1,
      nodes: { cvn_frames_a: { x: 100, y: 120, width: 240, height: 150 }, cvn_frames_b: { x: 380, y: 120, width: 240, height: 150 } },
      groups: { cvg_frames_test: { x: 72, y: 78, width: 580, height: 230 } },
      viewport: { x: 0, y: 0, zoom: 1 }, updatedAt: createdAt,
    },
  };
}

describe("Canvas Frames/Groups projection and fake semantic adapter", () => {
  it("projects persisted frame geometry without changing node identities", () => {
    const initial = hydration();
    const projected = projectCanvasGraph(initial.revision.graph, initial.layout, { presentation: "primary", selectedGroupId: "cvg_frames_test" });
    const frame = projected.nodes.find((node) => node.data.canvasGroup?.groupId === "cvg_frames_test");
    expect(frame).toMatchObject({ type: "group-frame", position: { x: 72, y: 78 }, width: 580, height: 230, selected: true, zIndex: -1 });
    expect(frame?.data.canvasGroup?.title).toBe("Direction");
    expect(projected.nodes.filter((node) => !node.data.canvasGroup).map((node) => node.data.canvasNode.nodeId)).toEqual(["cvn_frames_a", "cvn_frames_b"]);
  });

  it("keeps group membership, rename, reorder, and ungroup in the existing action seam", async () => {
    const initial = hydration();
    initial.revision.graph.groups = [];
    initial.revision.graph.nodes.forEach((node) => { node.groupId = null; node.orderIndex = 0; });
    const client = createFakeCanvasApiClient(initial);
    const created = await client.createAction("cvs_frames_test", {
      action: { actionType: "group", payload: { group: { title: "Direction", nodeIds: ["cvn_frames_a", "cvn_frames_b"], orderIndex: 0 } } },
      expectedRevisionId: "cvr_frames_1", expectedRevisionChecksum: "checksum-1", idempotencyKey: "frames-group",
    });
    const grouped = ("hydration" in created && created.hydration) ? created.hydration : undefined;
    expect(grouped?.revision.graph.groups[0]).toMatchObject({ title: "Direction", nodeIds: ["cvn_frames_a", "cvn_frames_b"] });
    const groupId = grouped!.revision.graph.groups[0].groupId;
    const renamed = await client.createAction("cvs_frames_test", {
      action: { actionType: "reorder", payload: { groupId, title: "Renamed", nodeIds: ["cvn_frames_b", "cvn_frames_a"] } },
      expectedRevisionId: grouped!.revision.revisionId, expectedRevisionChecksum: grouped!.revision.checksum, idempotencyKey: "frames-rename-reorder",
    });
    const reordered = ("hydration" in renamed && renamed.hydration) ? renamed.hydration : undefined;
    expect(reordered?.revision.graph.groups[0]).toMatchObject({ title: "Renamed", nodeIds: ["cvn_frames_b", "cvn_frames_a"] });
    expect(reordered?.revision.graph.nodes.find((node) => node.nodeId === "cvn_frames_b")).toMatchObject({ groupId, orderIndex: 0 });
    const ungrouped = await client.createAction("cvs_frames_test", {
      action: { actionType: "ungroup", payload: { groupId } },
      expectedRevisionId: reordered!.revision.revisionId, expectedRevisionChecksum: reordered!.revision.checksum, idempotencyKey: "frames-ungroup",
    });
    const finalState = ("hydration" in ungrouped && ungrouped.hydration) ? ungrouped.hydration : undefined;
    expect(finalState?.revision.graph.groups).toEqual([]);
    expect(finalState?.revision.graph.nodes.every((node) => node.groupId == null && node.orderIndex === 0)).toBe(true);
  });
});
