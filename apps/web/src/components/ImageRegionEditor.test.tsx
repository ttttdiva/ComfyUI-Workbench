import { useState } from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ImageRegionEditor, fitRegionBox } from "./ImageRegionEditor";
import { emptyImageRegionPlan } from "../api/imageRegionSemantics";
import type { ImageRegionPlan } from "../api/imageGenerationTypes";

function Harness({ kind = "layout" }: { kind?: ImageRegionPlan["kind"] }) {
  const [value, setValue] = useState(emptyImageRegionPlan(kind, "16:9"));
  return <><ImageRegionEditor value={value} onChange={setValue} sourceURL="blob:source" sourceWidth={400} sourceHeight={600} /><output data-testid="plan">{JSON.stringify(value)}</output></>;
}
const plan = () => JSON.parse(screen.getByTestId("plan").textContent!) as ImageRegionPlan;

describe("ImageRegionEditor", () => {
  afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });
  it("draws normalized geometry from the frame bounds and cancels an interrupted drag", () => {
    class TestPointerEvent extends MouseEvent { pointerId: number; constructor(type: string, init: PointerEventInit = {}) { super(type, init); this.pointerId = init.pointerId ?? 1; } }
    vi.stubGlobal("PointerEvent", TestPointerEvent);
    render(<Harness />);
    const canvas = screen.getByLabelText("Output region canvas");
    vi.spyOn(canvas, "getBoundingClientRect").mockReturnValue({ left: 50, top: 100, width: 200, height: 100, right: 250, bottom: 200, x: 50, y: 100, toJSON: () => ({}) });
    fireEvent.click(screen.getByRole("button", { name: "Draw region" }));
    fireEvent.pointerDown(canvas, { button: 0, clientX: 70, clientY: 120, pointerId: 1 });
    fireEvent.pointerMove(canvas, { clientX: 150, clientY: 180, pointerId: 1 });
    fireEvent.pointerUp(canvas, { clientX: 150, clientY: 180, pointerId: 1 });
    expect(plan().regions[0].targetBox).toEqual({ x: 0.1, y: 0.2, width: 0.4, height: 0.6 });
    fireEvent.click(screen.getByRole("button", { name: "Draw region" }));
    fireEvent.pointerDown(canvas, { button: 0, clientX: 70, clientY: 120, pointerId: 2 });
    fireEvent.pointerCancel(canvas, { pointerId: 2 });
    expect(plan().regions).toHaveLength(1);
  });
  it("initial source-frame replacement drawing gives the target the full drawn box", () => {
    class TestPointerEvent extends MouseEvent { pointerId: number; constructor(type: string, init: PointerEventInit = {}) { super(type, init); this.pointerId = init.pointerId ?? 1; } }
    vi.stubGlobal("PointerEvent", TestPointerEvent);
    render(<Harness kind="edit" />);
    const canvas = screen.getByLabelText("Source region canvas");
    vi.spyOn(canvas, "getBoundingClientRect").mockReturnValue({ left: 50, top: 100, width: 200, height: 100, right: 250, bottom: 200, x: 50, y: 100, toJSON: () => ({}) });
    fireEvent.click(screen.getByRole("button", { name: "Draw region" }));
    fireEvent.pointerDown(canvas, { button: 0, clientX: 70, clientY: 120, pointerId: 1 });
    fireEvent.pointerMove(canvas, { clientX: 150, clientY: 180, pointerId: 1 });
    fireEvent.pointerUp(canvas, { clientX: 150, clientY: 180, pointerId: 1 });
    expect(plan().regions[0].operation).toBe("replace");
    expect(plan().regions[0].sourceBox).toEqual({ x: 0.1, y: 0.2, width: 0.4, height: 0.6 });
    expect(plan().regions[0].targetBox).toEqual(plan().regions[0].sourceBox);
  });

  it("adds, describes, moves and resizes with keyboard; undo/redo/delete stay local", () => {
    render(<Harness />);
    fireEvent.click(screen.getByRole("button", { name: "Add region" }));
    fireEvent.change(screen.getByLabelText("Region description"), { target: { value: "A flower" } });
    const box = screen.getByRole("button", { name: "Region 1: A flower" });
    fireEvent.keyDown(box, { key: "ArrowRight" });
    expect(plan().regions[0].targetBox?.x).toBe(0.21);
    fireEvent.keyDown(box, { key: "ArrowDown", shiftKey: true });
    expect(plan().regions[0].targetBox?.height).toBe(0.61);
    fireEvent.click(screen.getByRole("button", { name: "Undo" })); expect(plan().regions[0].targetBox?.height).toBe(0.6);
    fireEvent.click(screen.getByRole("button", { name: "Redo" })); expect(plan().regions[0].targetBox?.height).toBe(0.61);
    fireEvent.keyDown(box, { key: "Delete" }); expect(plan().regions).toHaveLength(0);
  });
  it("separates canonical source geometry from output ratio and keeps anchors equal", () => {
    render(<Harness kind="edit" />);
    expect(screen.getByLabelText("Source region canvas")).toHaveStyle({ aspectRatio: "400 / 600" });
    fireEvent.click(screen.getByRole("button", { name: "Add region" }));
    fireEvent.change(screen.getByLabelText("Region operation"), { target: { value: "keep" } });
    fireEvent.change(screen.getByLabelText("Region x percent"), { target: { value: "30" } });
    expect(plan().regions[0].sourceBox).toEqual(plan().regions[0].targetBox);
    expect(plan().regions[0]).not.toHaveProperty("sourceAssetId");
    fireEvent.click(screen.getByRole("button", { name: "Output frame" }));
    expect(screen.getByLabelText("Output region canvas")).toHaveStyle({ aspectRatio: "16 / 9" });
    expect(screen.queryByAltText("Canonical source frame")).not.toBeInTheDocument();
  });
  it("keeps explicit operation fields coherent and numeric boxes within frame", () => {
    render(<Harness kind="edit" />); fireEvent.click(screen.getByRole("button", { name: "Add region" }));
    fireEvent.change(screen.getByLabelText("Region operation"), { target: { value: "remove" } });
    expect(plan().regions[0]).not.toHaveProperty("targetBox");
    fireEvent.change(screen.getByLabelText("Region operation"), { target: { value: "create" } });
    expect(plan().regions[0]).not.toHaveProperty("sourceBox");
    expect(plan().regions[0]).toHaveProperty("targetBox");
    expect(fitRegionBox({ x: 2, y: -1, width: 3, height: 0 })).toEqual({ x: 0, y: 0, width: 1, height: 0.002 });
  });
  it("resets local undo after the editor is reopened", () => {
    const view = render(<Harness />); fireEvent.click(screen.getByRole("button", { name: "Add region" })); view.unmount();
    render(<Harness />); expect(plan().regions).toHaveLength(0); expect(screen.getByRole("button", { name: "Undo" })).toBeDisabled();
  });
});
