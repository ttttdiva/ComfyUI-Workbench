import { describe, expect, it } from "vitest";
import { adjacentCanvasNodePosition } from "./canvasPlacement";

const parent = { nodeId: "cvn_parent", position: { x: 100, y: 120 }, width: 336, height: 252 };

describe("adjacentCanvasNodePosition", () => {
  it("starts to the right of the parent", () => {
    expect(adjacentCanvasNodePosition([parent], "cvn_parent", "cvn_child")).toEqual({ x: 484, y: 120 });
  });

  it("walks a fixed column when the first slot collides", () => {
    const occupied = [parent, { nodeId: "cvn_blocker", position: { x: 484, y: 120 }, width: 336, height: 252 }];
    expect(adjacentCanvasNodePosition(occupied, "cvn_parent", "cvn_child")).toEqual({ x: 484, y: 420 });
  });

  it("is independent of child placeholder coordinates and node order", () => {
    const occupied = [
      { nodeId: "cvn_blocker", position: { x: 484, y: 120 }, width: 336, height: 252 },
      parent,
      { nodeId: "cvn_child", position: { x: 9999, y: 9999 }, width: 336, height: 252 },
    ];
    expect(adjacentCanvasNodePosition(occupied, "cvn_parent", "cvn_child")).toEqual({ x: 484, y: 420 });
  });

  it("fails closed when the bounded adjacent search has no safe slot", () => {
    const occupied = [
      parent,
      ...Array.from({ length: 3 }, (_, index) => ({
        nodeId: `cvn_blocker_${index}`,
        position: { x: 484, y: 120 + index * 300 },
        width: 336,
        height: 252,
      })),
    ];
    expect(adjacentCanvasNodePosition(occupied, "cvn_parent", "cvn_child", { maxAttempts: 3 })).toBeUndefined();
  });
});
