import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { CanvasNode } from "../api/canvasTypes";
import { CanvasConversationOutputs } from "./CanvasConversationOutputs";

const node: CanvasNode = { nodeId: "cvn_synthetic_result", kind: "image", title: "Synthetic result", instruction: "Smile", status: "ready", candidates: [{ bindingId: "cbd_synthetic_result", sourceType: "asset", sourceId: "ast_synthetic_result", sourceChecksum: "a".repeat(64) }], currentOutput: null, execution: null };
const candidate = node.candidates![0];

describe("existing Canvas output projection", () => {
  it("sends the exact existing candidate to adoption without exposing its opaque identity", () => {
    const onAdopt = vi.fn();
    const { rerender } = render(<CanvasConversationOutputs nodes={[node]} onAdopt={onAdopt} />);
    fireEvent.click(screen.getByRole("button", { name: "Use this result" }));
    expect(onAdopt).toHaveBeenCalledWith(node.nodeId, candidate.bindingId);
    expect(screen.getByRole("region", { name: "Generated results" })).not.toHaveTextContent(candidate.sourceId);
    rerender(<CanvasConversationOutputs nodes={[{ ...node, currentOutput: candidate }]} onAdopt={onAdopt} />);
    expect(screen.getByRole("button", { name: "Adopted" })).toBeDisabled();
  });
  it("blocks stale and in-progress adoption", () => {
    const onAdopt = vi.fn();
    const { rerender } = render(<CanvasConversationOutputs nodes={[{ ...node, status: "stale" }]} onAdopt={onAdopt} />);
    expect(screen.getByRole("button", { name: "Use this result" })).toBeDisabled();
    rerender(<CanvasConversationOutputs nodes={[node]} busy onAdopt={onAdopt} />);
    expect(screen.getByRole("button", { name: "Use this result" })).toBeDisabled();
    expect(onAdopt).not.toHaveBeenCalled();
  });
});
