import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { CanvasNode } from "../api/canvasTypes";
import { CanvasInspector } from "./CanvasInspector";

const imageNode: CanvasNode = {
  nodeId: "cvn_metered_image",
  kind: "image",
  title: "Metered image",
  status: "stale",
  staleInputs: [{ sourceNodeId: "cvn_brief", reason: "Brief changed" }],
  execution: { kind: "image", modelId: "ims_novelai_v45" },
  candidates: [],
  currentOutput: null,
};

describe("CanvasInspector metered reference gate", () => {
  it("shows semantic execution provenance without exposing the model identifier", () => {
    render(<CanvasInspector node={imageNode} onAction={vi.fn()} />);

    const inspector = screen.getByRole("complementary", { name: "Canvas inspector" });
    expect(inspector).toHaveTextContent("Server-selected model");
    expect(inspector).not.toHaveTextContent("ims_novelai_v45");
  });

  it("scrubs provider summaries, instructions, and output labels in the DOM", () => {
    const providerNode: CanvasNode = {
      ...imageNode,
      title: "Hero llp_provider_12345678",
      instruction: "Use lmd_model_12345678 and gen_generation_12345678",
      staleInputs: [{ sourceNodeId: "cvn_brief", reason: "Upstream siv_system_12345678 changed" }],
      execution: { kind: "image", modelId: "ims_novelai_v45", summary: "fsv_fewshot_12345678 / ofv_output_12345678" },
      currentOutput: { bindingId: "cvb_output_12345678", sourceType: "asset", sourceId: "ast_output_12345678", label: "Output llp_provider_12345678" },
      candidates: [{ bindingId: "cvb_candidate_12345678", sourceType: "asset", sourceId: "ast_candidate_12345678", label: "Candidate gen_generation_12345678" }],
    };
    render(<CanvasInspector node={providerNode} onAction={vi.fn()} />);

    const inspector = screen.getByRole("complementary", { name: "Canvas inspector" });
    expect(inspector.textContent ?? "").not.toMatch(/(?:llp|lmd|gen|siv|fsv|ofv)_[A-Za-z0-9_-]+/);
    expect(inspector).toHaveTextContent("[internal reference omitted]");
  });

  it("requires provider charge acknowledgement and sends only the consent parameter", () => {
    const onAction = vi.fn();
    render(<CanvasInspector node={imageNode} onAction={onAction} meteredReferenceGate={{ required: true, blocked: false }} meteredReferenceRevisionKey="rev-1" />);

    const generate = screen.getByRole("button", { name: "Regenerate" });
    expect(screen.getByRole("checkbox")).toBeInTheDocument();
    expect(generate).toBeDisabled();
    fireEvent.click(screen.getByRole("checkbox"));
    expect(generate).toBeEnabled();
    fireEvent.click(generate);
    expect(onAction).toHaveBeenCalledWith({
      actionType: "regenerate",
      nodeId: imageNode.nodeId,
      payload: { accept_metered_generation: true },
    });
  });

  it("clears an acknowledgement when the semantic revision changes", () => {
    const onAction = vi.fn();
    const view = render(<CanvasInspector node={imageNode} onAction={onAction} meteredReferenceGate={{ required: true, blocked: false }} meteredReferenceRevisionKey="rev-1" />);
    fireEvent.click(screen.getByRole("checkbox"));
    expect(screen.getByRole("button", { name: "Regenerate" })).toBeEnabled();
    view.rerender(<CanvasInspector node={imageNode} onAction={onAction} meteredReferenceGate={{ required: true, blocked: false }} meteredReferenceRevisionKey="rev-2" />);
    expect(screen.getByRole("button", { name: "Regenerate" })).toBeDisabled();
  });

  it("fails closed without offering a checkbox when catalog policy is blocked", () => {
    const onAction = vi.fn();
    render(<CanvasInspector node={imageNode} onAction={onAction} meteredReferenceGate={{ required: false, blocked: true, reason: "Catalog unavailable" }} />);
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Regenerate" })).toBeDisabled();
    expect(screen.getByText("Catalog unavailable")).toBeInTheDocument();
  });
});
