import { expect, it, vi } from "vitest";
import { pointerPosition } from "./ImageMaskEditor";

it.each([[200, 100, 75, 25], [100, 200, 25, 75]])("containの余白を除いてsource pixelへ変換する (%s×%s)", (width, height, clientX, clientY) => {
  const canvas = document.createElement("canvas");
  canvas.style.objectFit = "contain";
  vi.spyOn(canvas, "getBoundingClientRect").mockReturnValue({ left: 0, top: 0, width, height } as DOMRect);
  expect(pointerPosition({ clientX, clientY }, canvas, 100, 100)).toEqual({ x: 25, y: 25 });
});
