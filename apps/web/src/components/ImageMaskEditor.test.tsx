import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ImageMaskEditor, type ImageMaskEditorHandle } from "./ImageMaskEditor";

type MockContext = {
  clearRect: ReturnType<typeof vi.fn>;
  fillRect: ReturnType<typeof vi.fn>;
  drawImage: ReturnType<typeof vi.fn>;
  getImageData: ReturnType<typeof vi.fn>;
  putImageData: ReturnType<typeof vi.fn>;
  save: ReturnType<typeof vi.fn>;
  restore: ReturnType<typeof vi.fn>;
  beginPath: ReturnType<typeof vi.fn>;
  moveTo: ReturnType<typeof vi.fn>;
  lineTo: ReturnType<typeof vi.fn>;
  stroke: ReturnType<typeof vi.fn>;
  arc: ReturnType<typeof vi.fn>;
  fill: ReturnType<typeof vi.fn>;
  globalCompositeOperation: GlobalCompositeOperation;
  globalAlpha: number;
  fillStyle: string;
  strokeStyle: string;
  lineWidth: number;
  lineCap: CanvasLineCap;
  lineJoin: CanvasLineJoin;
};

function createContext(): MockContext {
  const context = {
    clearRect: vi.fn(),
    fillRect: vi.fn(),
    drawImage: vi.fn(),
    getImageData: vi.fn(() => ({ data: new Uint8ClampedArray([10, 30, 90, 12]), width: 1, height: 1 })),
    putImageData: vi.fn(),
    save: vi.fn(),
    restore: vi.fn(),
    beginPath: vi.fn(),
    moveTo: vi.fn(),
    lineTo: vi.fn(),
    stroke: vi.fn(),
    arc: vi.fn(),
    fill: vi.fn(),
    globalCompositeOperation: "source-over" as GlobalCompositeOperation,
    globalAlpha: 1,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 0,
    lineCap: "butt" as CanvasLineCap,
    lineJoin: "miter" as CanvasLineJoin,
  };
  return context;
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => { resolve = resolvePromise; reject = rejectPromise; });
  return { promise, resolve, reject };
}

describe("ImageMaskEditor", () => {
  const contexts: MockContext[] = [];
  const canvasContexts = new WeakMap<HTMLCanvasElement, MockContext>();
  const originalGetContext = HTMLCanvasElement.prototype.getContext;
  const originalToBlob = HTMLCanvasElement.prototype.toBlob;
  const originalCreateObjectURL = URL.createObjectURL;
  const originalRevokeObjectURL = URL.revokeObjectURL;
  const originalImage = globalThis.Image;
  const originalPointerEvent = globalThis.PointerEvent;

  beforeEach(() => {
    contexts.length = 0;
    class TestPointerEvent extends MouseEvent {
      pointerId: number;
      constructor(type: string, init: PointerEventInit = {}) { super(type, init); this.pointerId = init.pointerId ?? 0; }
    }
    Object.defineProperty(globalThis, "PointerEvent", { configurable: true, value: TestPointerEvent });
    Object.defineProperty(HTMLCanvasElement.prototype, "getContext", {
      configurable: true,
      value: vi.fn(function (this: HTMLCanvasElement) {
        const existing = canvasContexts.get(this);
        if (existing) return existing;
        const context = createContext();
        canvasContexts.set(this, context);
        contexts.push(context);
        return context;
      }),
    });
    Object.defineProperty(HTMLCanvasElement.prototype, "toBlob", {
      configurable: true,
      value: vi.fn((callback: BlobCallback) => queueMicrotask(() => callback(new Blob(["mask"], { type: "image/png" })))),
    });
    Object.defineProperty(URL, "createObjectURL", { configurable: true, value: vi.fn(() => `blob:mask-${contexts.length}`) });
    Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: vi.fn() });
    class TestImage {
      onload: (() => void) | null = null;
      onerror: (() => void) | null = null;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    Object.defineProperty(globalThis, "Image", { configurable: true, value: TestImage });
  });

  afterEach(() => {
    Object.defineProperty(HTMLCanvasElement.prototype, "getContext", { configurable: true, value: originalGetContext });
    Object.defineProperty(HTMLCanvasElement.prototype, "toBlob", { configurable: true, value: originalToBlob });
    Object.defineProperty(URL, "createObjectURL", { configurable: true, value: originalCreateObjectURL });
    Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: originalRevokeObjectURL });
    Object.defineProperty(globalThis, "Image", { configurable: true, value: originalImage });
    Object.defineProperty(globalThis, "PointerEvent", { configurable: true, value: originalPointerEvent });
  });

  it("does not draw a stale source after a protected load resolves", async () => {
    const loads = new Map<string, ReturnType<typeof deferred<Blob>>>();
    const loadAssetMedia = vi.fn((url: string) => {
      const request = deferred<Blob>();
      loads.set(url, request);
      return request.promise;
    });
    const { rerender } = render(<ImageMaskEditor sourceURL="source-a" sourceWidth={2} sourceHeight={2} loadAssetMedia={loadAssetMedia} />);
    rerender(<ImageMaskEditor sourceURL="source-b" sourceWidth={2} sourceHeight={2} loadAssetMedia={loadAssetMedia} />);
    await act(async () => { loads.get("source-a")?.resolve(new Blob(["a"])); });
    await act(async () => { loads.get("source-b")?.resolve(new Blob(["b"])); });
    await waitFor(() => expect(document.querySelector("[data-image-mask-editor][data-ready=\"true\"]")).not.toBeNull());
    expect(contexts.some((context) => context.drawImage.mock.calls.length > 0)).toBe(true);
    expect(URL.revokeObjectURL).toHaveBeenCalled();
  });

  it("erases with opaque black source-over strokes", async () => {
    const onChange = vi.fn();
    render(<ImageMaskEditor sourceWidth={100} sourceHeight={100} onChange={onChange} />);
    const canvas = screen.getByLabelText("Image mask editor");
    await waitFor(() => expect(canvas).toHaveAttribute("tabindex", "0"));
    fireEvent.click(screen.getByRole("button", { name: "Erase" }));
    fireEvent.pointerDown(canvas, { pointerId: 1, button: 0, clientX: 10, clientY: 10 });
    fireEvent.pointerMove(canvas, { pointerId: 1, clientX: 30, clientY: 30 });
    fireEvent.pointerUp(canvas, { pointerId: 1, clientX: 30, clientY: 30 });
    const context = contexts.at(-1);
    expect(context?.globalCompositeOperation).toBe("source-over");
    expect(context?.globalAlpha).toBe(1);
    expect(context?.strokeStyle).toBe("#000");
    expect(context?.fillStyle).toBe("#000");
    expect(onChange).toHaveBeenCalledWith(true);
  });

  it("fills only the normalized rectangle in source pixels, including reverse and clamped drags", async () => {
    const onChange = vi.fn();
    render(<ImageMaskEditor sourceWidth={10} sourceHeight={8} onChange={onChange} />);
    const canvas = screen.getByLabelText("Image mask editor") as HTMLCanvasElement;
    await waitFor(() => expect(canvas).toHaveAttribute("tabindex", "0"));
    vi.spyOn(canvas, "getBoundingClientRect").mockReturnValue({ left: 20, top: 30, width: 100, height: 80 } as DOMRect);
    const context = contexts.at(-1)!;
    const pixels = Array.from({ length: 8 }, () => Array(10).fill(7) as number[]);
    context.fillRect.mockImplementation((x: number, y: number, w: number, h: number) => {
      for (let row = y; row < y + h; row++) for (let col = x; col < x + w; col++) pixels[row][col] = 255;
    });
    fireEvent.click(screen.getByRole("button", { name: "Rectangle" }));
    fireEvent.pointerDown(canvas, { pointerId: 1, button: 0, clientX: 95, clientY: 85 });
    fireEvent.pointerMove(canvas, { pointerId: 1, clientX: 0, clientY: 50 });
    expect(onChange).not.toHaveBeenCalled();
    fireEvent.pointerUp(canvas, { pointerId: 1, clientX: 0, clientY: 50 });
    expect(context.fillRect).toHaveBeenLastCalledWith(0, 2, 8, 4);
    for (let y = 0; y < 8; y++) for (let x = 0; x < 10; x++) {
      expect(pixels[y][x]).toBe(y >= 2 && y < 6 && x < 8 ? 255 : 7);
    }
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("button", { name: "Undo" })).not.toBeDisabled();
  });

  it("discards cancelled, escaped, zero-area and old-image rectangles", async () => {
    const onChange = vi.fn();
    const { rerender } = render(<ImageMaskEditor sourceWidth={10} sourceHeight={10} onChange={onChange} />);
    const canvas = screen.getByLabelText("Image mask editor");
    await waitFor(() => expect(canvas).toHaveAttribute("tabindex", "0"));
    vi.spyOn(canvas, "getBoundingClientRect").mockReturnValue({ left: 0, top: 0, width: 100, height: 100 } as DOMRect);
    const context = contexts.at(-1)!;
    context.fillRect.mockClear();
    fireEvent.click(screen.getByRole("button", { name: "Rectangle" }));
    const down = () => fireEvent.pointerDown(canvas, { pointerId: 1, button: 0, clientX: 10, clientY: 10 });
    const up = () => fireEvent.pointerUp(canvas, { pointerId: 1, clientX: 80, clientY: 80 });
    down(); fireEvent.pointerCancel(canvas, { pointerId: 1 }); up();
    down(); fireEvent.keyDown(canvas, { key: "Escape" }); up();
    down(); fireEvent.pointerUp(canvas, { pointerId: 1, clientX: 10, clientY: 80 });
    down();
    rerender(<ImageMaskEditor sourceURL="new-synthetic-source" sourceWidth={10} sourceHeight={10} onChange={onChange} />);
    await waitFor(() => expect(canvas).toHaveAttribute("tabindex", "0"));
    context.fillRect.mockClear();
    up();
    expect(context.fillRect).not.toHaveBeenCalled();
    expect(onChange).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Undo" })).toBeDisabled();
  });

  it("supports fill, invert, undo, and redo without changing the existing export contract", async () => {
    render(<ImageMaskEditor sourceWidth={4} sourceHeight={4} />);
    const canvas = screen.getByLabelText("Image mask editor");
    await waitFor(() => expect(canvas).toHaveAttribute("tabindex", "0"));

    fireEvent.click(screen.getByRole("button", { name: "Fill All" }));
    const context = contexts.at(-1);
    expect(context?.fillRect).toHaveBeenCalled();
    await waitFor(() => expect(screen.getByRole("button", { name: "Undo" })).not.toBeDisabled());

    fireEvent.click(screen.getByRole("button", { name: "Invert" }));
    expect(context?.putImageData).toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    expect(context?.putImageData).toHaveBeenCalled();
    await waitFor(() => expect(screen.getByRole("button", { name: "Redo" })).not.toBeDisabled());

    fireEvent.click(screen.getByRole("button", { name: "Redo" }));
    expect(context?.putImageData).toHaveBeenCalled();
  });

  it("interpolates pointer strokes and exports the mask as mask.png", async () => {
    const editorRef: { current: ImageMaskEditorHandle | null } = { current: null };
    render(<ImageMaskEditor ref={editorRef} sourceWidth={100} sourceHeight={100} />);
    const canvas = screen.getByLabelText("Image mask editor");
    await waitFor(() => expect(canvas).toHaveAttribute("tabindex", "0"));
    fireEvent.pointerDown(canvas, { pointerId: 2, button: 0, clientX: 5, clientY: 5 });
    fireEvent.pointerMove(canvas, { pointerId: 2, clientX: 45, clientY: 45 });
    fireEvent.pointerUp(canvas, { pointerId: 2, clientX: 45, clientY: 45 });
    const context = contexts.at(-1);
    expect(context?.lineTo).toHaveBeenCalled();
    await expect(editorRef.current?.exportPNG()).resolves.toMatchObject({ name: "mask.png", type: "image/png" });
  });

  it("rejects export while loading or disabled", async () => {
    const request = deferred<Blob>();
    const editorRef: { current: ImageMaskEditorHandle | null } = { current: null };
    render(<ImageMaskEditor ref={editorRef} sourceURL="protected-source" sourceWidth={20} sourceHeight={20} loadAssetMedia={() => request.promise} />);
    await expect(editorRef.current?.exportPNG()).rejects.toThrow("not ready");
    await act(async () => { request.resolve(new Blob(["source"])); });
    await waitFor(() => expect(document.querySelector("[data-image-mask-editor][data-ready=\"true\"]")).not.toBeNull());
  });

  it("rejects export after a protected media failure", async () => {
    const editorRef: { current: ImageMaskEditorHandle | null } = { current: null };
    render(<ImageMaskEditor ref={editorRef} sourceURL="broken-source" sourceWidth={20} sourceHeight={20} loadAssetMedia={async () => { throw new Error("protected media failed"); }} />);
    await waitFor(() => expect(document.querySelector("[data-image-mask-editor][data-ready=\"false\"]")).not.toBeNull());
    await expect(editorRef.current?.exportPNG()).rejects.toThrow("not ready");
  });

  it("keeps the default AI Select label when aiActionLabel is omitted", async () => {
    const onAiSelectMask = vi.fn(async () => new Blob([new Uint8Array([137, 80, 78, 71])], { type: "image/png" }));
    render(<ImageMaskEditor sourceWidth={8} sourceHeight={8} onAiSelectMask={onAiSelectMask} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "AI Select" })).toBeInTheDocument());
    expect(screen.queryByRole("button", { name: "Auto Censor" })).toBeNull();
  });
});
