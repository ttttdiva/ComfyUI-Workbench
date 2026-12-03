import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BodyRepairWorkspace } from "./BodyRepairWorkspace";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import type { BodyRepairCapability, BodyRepairPlan } from "./api/imageGenerationTypes";
import type { Job } from "./api/types";

const capability: BodyRepairCapability = {
  enabled: true,
  sam31Ready: true,
  sam3dReady: true,
  animaInpaintReady: true,
  structureGuideReady: false,
  issues: [],
};

const plan: BodyRepairPlan = {
  planId: "brp_mask_editor_1",
  status: "ready",
  revision: 3,
  sourceOutputVersionId: "outv_mask_editor_1",
  sourceOutputId: "out_mask_editor_1",
  sourceAssetId: "ast_source_mask_editor_1",
  sourceChecksum: "a".repeat(64),
  sourceContentUrl: "/api/v1/assets/ast_source_mask_editor_1/content",
  sourceWidth: 32,
  sourceHeight: 24,
  persons: [],
  autoMaskAssetId: "ast_auto_mask_editor_1",
  autoMaskContentUrl: "/api/v1/assets/ast_auto_mask_editor_1/content",
  warnings: [],
};

const sourceJob: Job = {
  id: "run_mask_editor_source",
  status: "succeeded",
  progress: 100,
  prompt: "source",
  profile: "Image generation",
  seed: 1,
  createdAt: "2026-09-06T00:00:00Z",
  outputKind: "image",
  outputVersionId: plan.sourceOutputVersionId,
  assetId: plan.sourceAssetId,
  output: { assetRoute: plan.sourceContentUrl, width: plan.sourceWidth, height: plan.sourceHeight, label: "Source" },
};

describe("BodyRepairWorkspace mask upload", () => {
  const originalGetContext = HTMLCanvasElement.prototype.getContext;
  const originalToBlob = HTMLCanvasElement.prototype.toBlob;
  const originalCreateObjectURL = URL.createObjectURL;
  const originalRevokeObjectURL = URL.revokeObjectURL;
  const originalImage = globalThis.Image;

  beforeEach(() => {
    const contexts = new WeakMap<HTMLCanvasElement, Record<string, unknown>>();
    Object.defineProperty(HTMLCanvasElement.prototype, "getContext", {
      configurable: true,
      value: vi.fn(function (this: HTMLCanvasElement) {
        const current = contexts.get(this);
        if (current) return current;
        const context: Record<string, unknown> = {
          clearRect: vi.fn(), fillRect: vi.fn(), drawImage: vi.fn(),
          getImageData: vi.fn(() => ({ data: new Uint8ClampedArray([0, 0, 0, 255]) })),
          putImageData: vi.fn(), save: vi.fn(), restore: vi.fn(), beginPath: vi.fn(),
          moveTo: vi.fn(), lineTo: vi.fn(), stroke: vi.fn(), arc: vi.fn(), fill: vi.fn(),
          globalCompositeOperation: "source-over", globalAlpha: 1, fillStyle: "", strokeStyle: "",
          lineWidth: 1, lineCap: "round", lineJoin: "round",
        };
        contexts.set(this, context);
        return context;
      }),
    });
    Object.defineProperty(HTMLCanvasElement.prototype, "toBlob", {
      configurable: true,
      value: vi.fn((callback: BlobCallback) => queueMicrotask(() => callback(new Blob(["mask"], { type: "image/png" })))),
    });
    Object.defineProperty(URL, "createObjectURL", { configurable: true, value: vi.fn(() => "blob:mask-editor") });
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
  });

  it("exports the shared mask editor PNG through the existing Body Repair upload contract", async () => {
    const image = createFakeImageGenerationApiClient();
    image.getBodyRepairCapability = vi.fn(async () => capability);
    image.createBodyRepair = vi.fn(async () => plan);
    image.uploadAsset = vi.fn(async (file: File) => {
      expect(file.name).toBe("mask.png");
      expect(file.type).toBe("image/png");
      return "ast_uploaded_mask_editor_1";
    });
    image.updateBodyRepairMask = vi.fn(async (_planId: string, maskAssetId: string, expectedRevision: number) => ({ ...plan, revision: expectedRevision + 1, finalMaskAssetId: maskAssetId, finalMaskContentUrl: "/api/v1/assets/ast_uploaded_mask_editor_1/content" }));
    const loadAssetMedia = vi.fn(async () => new Blob(["media"], { type: "image/png" }));
    const { unmount } = render(<BodyRepairWorkspace sourceJob={sourceJob} apiClient={image} loadAssetMedia={loadAssetMedia} onJobCreated={vi.fn()} onClose={vi.fn()} />);
    const canvas = await screen.findByLabelText("Image mask editor");
    await waitFor(() => expect(canvas).toHaveAttribute("tabindex", "0"));
    fireEvent.pointerDown(canvas, { pointerId: 1, button: 0, clientX: 2, clientY: 2 });
    fireEvent.pointerUp(canvas, { pointerId: 1, clientX: 2, clientY: 2 });
    const save = screen.getByRole("button", { name: "Save mask" });
    await waitFor(() => expect(save).not.toBeDisabled());
    fireEvent.click(save);
    await waitFor(() => expect(image.uploadAsset).toHaveBeenCalledTimes(1));
    expect(image.updateBodyRepairMask).toHaveBeenCalledWith("brp_mask_editor_1", "ast_uploaded_mask_editor_1", 3);
    fireEvent.click(screen.getByRole("button", { name: "Reset to Auto Mask" }));
    await waitFor(() => expect(save).not.toBeDisabled());
    fireEvent.click(save);
    await waitFor(() => expect(image.uploadAsset).toHaveBeenCalledTimes(2));
    unmount();
  });
});
