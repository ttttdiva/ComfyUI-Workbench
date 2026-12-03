import { describe, expect, it } from "vitest";
import type { CanvasGraph } from "../api/canvasTypes";
import { CANVAS_REFERENCE_UI_MAX, canvasReferenceActionKey, canvasReferenceConnectAction, canvasReferenceDisconnectAction, canvasReferenceEdges, getCanvasReferenceSelection, hasCanonicalCanvasReferenceSource, isCanvasReferenceEdge } from "./canvasReferences";

const checksum = "a".repeat(64);

function graph(): CanvasGraph {
  return {
    schemaVersion: 1,
    nodes: [
      { nodeId: "cvn_target_image", kind: "image", title: "Target", status: "draft", execution: { kind: "image" }, currentOutput: null, candidates: [], staleInputs: [], orderIndex: 0 },
      { nodeId: "cvn_source_one", kind: "image", title: "Source one", status: "accepted", currentOutput: { bindingId: "cvb_source_one", sourceType: "asset", sourceId: "ast_source_one", assetId: "ast_source_one", sourceChecksum: checksum }, candidates: [], staleInputs: [], orderIndex: 1 },
      { nodeId: "cvn_source_two", kind: "image", title: "Source two", status: "ready", currentOutput: { bindingId: "cvb_source_two", sourceType: "output_version", sourceId: "outv_source_two", outputVersionId: "outv_source_two", assetId: "ast_source_two", sourceChecksum: checksum }, candidates: [], staleInputs: [], orderIndex: 2 },
      { nodeId: "cvn_candidate", kind: "image", title: "Candidate only", status: "review", currentOutput: null, candidates: [{ bindingId: "cvb_candidate", sourceType: "output_version", sourceId: "outv_candidate", sourceChecksum: checksum }], staleInputs: [], orderIndex: 3 },
      { nodeId: "cvn_text", kind: "text", title: "Not an image", status: "ready", currentOutput: null, candidates: [], staleInputs: [], orderIndex: 4 },
    ],
    edges: [
      { edgeId: "cve2_strict", sourceNodeId: "cvn_source_one", targetNodeId: "cvn_target_image", sourceSlot: "output", targetSlot: "reference", relation: "reference" },
      { edgeId: "cve2_legacy", sourceNodeId: "cvn_source_two", targetNodeId: "cvn_target_image", sourceSlot: "output", targetSlot: "input", relation: "reference" },
      { edgeId: "cve2_other", sourceNodeId: "cvn_source_two", targetNodeId: "cvn_text", sourceSlot: "output", targetSlot: "reference", relation: "reference" },
    ],
    groups: [],
  };
}

describe("canvas reference semantics", () => {
  it("accepts only the exact output→reference edge shape", () => {
    const value = graph();
    expect(isCanvasReferenceEdge(value.edges[0])).toBe(true);
    expect(isCanvasReferenceEdge(value.edges[1])).toBe(false);
    expect(canvasReferenceEdges(value, "cvn_target_image").map((edge) => edge.edgeId)).toEqual(["cve2_strict"]);
  });

  it("builds a source-node-only view and disables candidate/unavailable/unsupported sources", () => {
    const selection = getCanvasReferenceSelection(graph(), "cvn_target_image");
    expect(selection.targetSupported).toBe(true);
    expect(selection.current.map((entry) => entry.sourceNodeId)).toEqual(["cvn_source_one"]);
    expect(selection.candidates.map((entry) => [entry.sourceNodeId, entry.state])).toEqual([
      ["cvn_source_two", "eligible"],
      ["cvn_candidate", "candidate-only"],
      ["cvn_text", "unsupported"],
    ]);
    const serialized = JSON.stringify(selection);
    expect(serialized).not.toContain("ast_source_one");
    expect(serialized).not.toContain("outv_source_two");
    expect(serialized).not.toContain(checksum);
  });

  it("requires a canonical checksum-pinned adopted output", () => {
    const value = graph();
    expect(hasCanonicalCanvasReferenceSource(value.nodes[1])).toBe(true);
    value.nodes[1].currentOutput = { bindingId: "cvb_bad", sourceType: "run", sourceId: "run_bad", sourceChecksum: checksum };
    expect(hasCanonicalCanvasReferenceSource(value.nodes[1])).toBe(false);
  });

  it.each([null, "asset-invalid", "ast_short"])("keeps an output-version source unavailable without a valid Asset lineage (%s)", (assetId) => {
    const value = graph();
    value.nodes[2].currentOutput = { ...value.nodes[2].currentOutput!, assetId };
    expect(hasCanonicalCanvasReferenceSource(value.nodes[2])).toBe(false);
    const selection = getCanvasReferenceSelection(value, "cvn_target_image");
    expect(selection.candidates.find((candidate) => candidate.sourceNodeId === "cvn_source_two")).toMatchObject({ state: "unavailable" });
  });

  it("requires an image execution binding in addition to the image node kind", () => {
    const value = graph();
    value.nodes[0].execution = { kind: "prompt" };
    const selection = getCanvasReferenceSelection(value, "cvn_target_image");
    expect(selection.targetSupported).toBe(false);
    expect(selection.targetReason).toBe("References can only be attached to an image execution target.");
    expect(selection.candidates.find((candidate) => candidate.sourceNodeId === "cvn_source_two")?.state).toBe("eligible");
  });

  it("accepts an exact ten-reference catalog capacity while keeping the legacy default at three", () => {
    const value = graph();
    for (let index = 3; index <= 11; index += 1) {
      const nodeId = `cvn_flux3_source_${index}`;
      value.nodes.push({ nodeId, kind: "image", title: `Klein source ${index}`, status: "ready", currentOutput: { bindingId: `cvb_flux3_source_${index}`, sourceType: "asset", sourceId: `ast_flux3_source_${index}`, assetId: `ast_flux3_source_${index}`, sourceChecksum: checksum }, candidates: [], staleInputs: [], orderIndex: index });
      value.edges.push({ edgeId: `cve_flux3_source_${index}`, sourceNodeId: nodeId, targetNodeId: "cvn_target_image", sourceSlot: "output", targetSlot: "reference", relation: "reference" });
    }
    const selection = getCanvasReferenceSelection(value, "cvn_target_image", 10);
    expect(selection.current).toHaveLength(10);
    expect(selection.max).toBe(10);
    expect(selection.candidates.find((candidate) => candidate.sourceNodeId === "cvn_source_two")).toMatchObject({ state: "unsupported", reason: expect.stringContaining("10") });
  });

  it("creates the existing connect/disconnect actions without binding lineage", () => {
    expect(canvasReferenceConnectAction("cvn_source_two", "cvn_target_image")).toEqual({
      actionType: "connect",
      nodeId: "cvn_source_two",
      targetNodeId: "cvn_target_image",
      payload: { relation: "reference", sourceSlot: "output", targetSlot: "reference" },
    });
    expect(canvasReferenceDisconnectAction("cve2_strict")).toEqual({ actionType: "disconnect", payload: { edgeId: "cve2_strict" } });
    expect(CANVAS_REFERENCE_UI_MAX).toBe(3);
    const key = canvasReferenceActionKey("add", "cvs_" + "a".repeat(160), "cvn_" + "b".repeat(160), "cvn_" + "c".repeat(160), checksum);
    expect(key).toMatch(/^canvas-reference:add:[0-9a-f]{16}$/);
    expect(key.length).toBeLessThanOrEqual(255);
  });
});
