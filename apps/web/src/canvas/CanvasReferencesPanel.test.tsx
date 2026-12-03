import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { CanvasGraph, CanvasNode } from "../api/canvasTypes";
import { CanvasReferencesPanel } from "./CanvasReferencesPanel";

const checksum = "b".repeat(64);

function fixture(): { graph: CanvasGraph; target: CanvasNode } {
  const target: CanvasNode = { nodeId: "cvn_target_image", kind: "image", title: "Target image", status: "draft", execution: { kind: "image" }, currentOutput: null, candidates: [], staleInputs: [], orderIndex: 0 };
  const source: CanvasNode = { nodeId: "cvn_source_image", kind: "image", title: "Adopted source", status: "accepted", currentOutput: { bindingId: "cvb_source", sourceType: "asset", sourceId: "ast_source_image", sourceChecksum: checksum }, candidates: [], staleInputs: [], orderIndex: 1 };
  const addable: CanvasNode = { nodeId: "cvn_addable_image", kind: "image", title: "Addable source", status: "ready", currentOutput: { bindingId: "cvb_addable", sourceType: "output_version", sourceId: "outv_addable_1", assetId: "ast_addable_1", sourceChecksum: checksum }, candidates: [], staleInputs: [], orderIndex: 2 };
  const candidate: CanvasNode = { nodeId: "cvn_candidate_image", kind: "image", title: "Candidate source", status: "review", currentOutput: null, candidates: [{ bindingId: "cvb_candidate", sourceType: "output_version", sourceId: "outv_candidate", sourceChecksum: checksum }], staleInputs: [], orderIndex: 3 };
  const graph: CanvasGraph = { schemaVersion: 1, nodes: [target, source, addable, candidate], edges: [{ edgeId: "cve2_reference", sourceNodeId: source.nodeId, targetNodeId: target.nodeId, relation: "reference", sourceSlot: "output", targetSlot: "reference", boundSourceType: "asset", boundSourceId: "ast_source_image", boundSourceChecksum: checksum, boundAssetId: "ast_source_image", boundOutputVersionId: null, boundRunId: "run_source_image" }], groups: [] };
  return { graph, target };
}

describe("CanvasReferencesPanel", () => {
  it("renders current set and explicit eligible/candidate-only controls without leaking asset IDs", () => {
    const { graph, target } = fixture();
    const onAdd = vi.fn();
    const onRemove = vi.fn();
    const { container } = render(<CanvasReferencesPanel graph={graph} targetNode={target} onAdd={onAdd} onRemove={onRemove} />);
    expect(screen.getByRole("region", { name: "References for Target image" })).toBeInTheDocument();
    expect(screen.getByText("1/3")).toBeInTheDocument();
    expect(screen.getByText("Adopted source")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Remove Adopted source from references" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Add Candidate source as reference" })).toBeDisabled();
    expect(screen.getByText(/Candidate only/)).toBeInTheDocument();
    expect(container.textContent).not.toContain("ast_source_image");
    expect(container.textContent).not.toContain(checksum);
    fireEvent.click(screen.getByRole("button", { name: "Remove Adopted source from references" }));
    expect(onRemove).toHaveBeenCalledWith("cve2_reference");
    fireEvent.click(screen.getByRole("button", { name: "Add Addable source as reference" }));
    expect(onAdd).toHaveBeenCalledWith("cvn_addable_image", "cvn_target_image");
  });

  it("states unsupported targets explicitly and keeps add controls closed", () => {
    const { graph } = fixture();
    const textTarget = graph.nodes[0] = { ...graph.nodes[0], kind: "text", title: "Brief target" };
    render(<CanvasReferencesPanel graph={graph} targetNode={textTarget} />);
    expect(screen.getByText("References can only be attached to an image execution target.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Add Addable source as reference" })).toBeDisabled();
  });

  it("shows node IDs only in explicit Advanced technical presentation", () => {
    const { graph, target } = fixture();
    const { rerender, container } = render(<CanvasReferencesPanel graph={graph} targetNode={target} presentation="primary" />);
    expect(container.textContent).not.toContain("cvn_source_image");
    rerender(<CanvasReferencesPanel graph={graph} targetNode={target} presentation="production-graph" />);
    expect(container.textContent).toContain("source node cvn_source_image");
    expect(container.textContent).toContain("Source type");
    expect(container.textContent).toContain("asset");
    expect(container.textContent).toContain("Source ID");
    expect(container.textContent).toContain("ast_source_image");
    expect(container.textContent).toContain("Checksum");
    expect(container.textContent).toContain(checksum);
    expect(container.textContent).toContain("Asset");
    expect(container.textContent).toContain("OutputVersion");
    expect(container.textContent).toContain("Run");
    expect(container.textContent).toContain("run_source_image");
  });

  it("preserves full opaque lineage identifiers in Advanced presentation", () => {
    const { graph, target } = fixture();
    const sourceNodeId = `cvn_source_image_${"n".repeat(48)}`;
    const sourceId = `ast_source_image_${"a".repeat(48)}`;
    const outputVersionId = `outv_source_image_${"v".repeat(48)}`;
    const runId = `run_source_image_${"r".repeat(48)}`;
    const longGraph: CanvasGraph = {
      ...graph,
      nodes: graph.nodes.map((node) => node.nodeId === "cvn_source_image" ? { ...node, nodeId: sourceNodeId } : node),
      edges: graph.edges.map((edge) => ({ ...edge, sourceNodeId, boundSourceId: sourceId, boundOutputVersionId: outputVersionId, boundRunId: runId })),
    };
    const { container } = render(<CanvasReferencesPanel graph={longGraph} targetNode={target} presentation="production-graph" />);
    const lineage = container.querySelector<HTMLElement>("[data-reference-lineage]");
    expect(lineage).not.toBeNull();
    expect(container).toHaveTextContent(sourceNodeId);
    expect(lineage).toHaveTextContent(sourceId);
    expect(lineage).toHaveTextContent(checksum);
    expect(lineage).toHaveTextContent(outputVersionId);
    expect(lineage).toHaveTextContent(runId);
    expect(lineage?.textContent).not.toContain("...");
    expect(lineage?.textContent).not.toContain("…");
  });

  it("keeps an image node without an image execution binding closed", () => {
    const { graph, target } = fixture();
    const unboundTarget = { ...target, execution: undefined };
    render(<CanvasReferencesPanel graph={{ ...graph, nodes: [unboundTarget, ...graph.nodes.slice(1)] }} targetNode={unboundTarget} />);
    expect(screen.getByText("References can only be attached to an image execution target.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Add Addable source as reference" })).toBeDisabled();
  });
});
