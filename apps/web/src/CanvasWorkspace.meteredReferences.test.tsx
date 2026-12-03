import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { CanvasWorkspace } from "./CanvasWorkspace";
import { createFakeCanvasApiClient } from "./api/canvasClient";
import type { ImageGenerationApiClient, ImageGenerationCapabilities, ImageGenerationCatalog } from "./api/imageGenerationTypes";
import type { CanvasHydration } from "./api/canvasTypes";

const checksum = "a".repeat(64);

function fixture(): CanvasHydration {
  const at = "2026-09-01T00:00:00Z";
  return {
    canvas: { canvasId: "cvs_metered_refs", title: "Metered references", brief: "", status: "active", createdAt: at, updatedAt: at, currentRevisionId: "cvr_metered_refs", currentRevisionChecksum: checksum },
    revision: { revisionId: "cvr_metered_refs", canvasId: "cvs_metered_refs", revision: 1, parentRevisionId: null, checksum, createdBy: "system", createdAt: at, graph: {
      schemaVersion: 1,
      nodes: [
        { nodeId: "cvn_metered_target", kind: "image", title: "Metered target", instruction: "Generate target", status: "stale", staleInputs: [{ sourceNodeId: "cvn_source", reason: "Reference changed" }], execution: { kind: "image", modelId: "ims_novelai_v45" }, candidates: [], currentOutput: null, orderIndex: 0 },
        { nodeId: "cvn_source", kind: "image", title: "Reference source", status: "accepted", staleInputs: [], execution: { kind: "image", modelId: "ims_novelai_v45" }, candidates: [], currentOutput: { bindingId: "cvb_source", sourceType: "asset", sourceId: "ast_source", assetId: "ast_source", sourceChecksum: checksum }, orderIndex: 1 },
      ],
      edges: [{ edgeId: "cve_reference", sourceNodeId: "cvn_source", targetNodeId: "cvn_metered_target", sourceSlot: "output", targetSlot: "reference", relation: "reference" }],
      groups: [],
    } },
    layout: { canvasId: "cvs_metered_refs", revision: 1, nodes: { cvn_metered_target: { x: 0, y: 0 }, cvn_source: { x: 300, y: 0 } }, groups: {}, viewport: { x: 0, y: 0, zoom: 1 }, updatedAt: at },
  };
}

function imageClient(catalog: ImageGenerationCatalog): ImageGenerationApiClient {
  return {
    getCapabilities: vi.fn(async (): Promise<ImageGenerationCapabilities> => ({ enabled: true, available: true, maxInputAssets: 18, singleImageOnly: true, freeTierProfile: "legacy", defaultSteps: 28, baseImageFreeEligible: false, defaultWidth: 1024, defaultHeight: 1024, aspectRatios: [], sizePresets: [], customSize: true, requiresMeteredConfirmation: true, sizeAlignment: 1, minWidth: 64, maxWidth: 2048, minHeight: 64, maxHeight: 2048, maxPixels: 4_000_000, capabilities: [], refreshedAt: "" })),
    getImageGenerationCatalog: vi.fn(async () => catalog),
    createGeneration: vi.fn(async () => { throw new Error("unused"); }),
  };
}

const catalog = (overrides: Partial<ImageGenerationCatalog["selections"][number]> = {}): ImageGenerationCatalog => ({ selections: [{ imageModelSelectionId: "ims_novelai_v45", label: "NovelAI V4.5 Full", executorKind: "remote_image", available: true, issues: [], controls: [], defaults: {}, maxReferenceAssets: 3, genericReferenceRequiresMeteredConfirmation: true, ...overrides }], engines: [], families: [], models: [], controls: [], defaults: {}, available: true, issues: [], serverTime: "" });

describe("CanvasWorkspace catalog-backed metered references", () => {
  it("uses the exact execution selection and gates Generate until consent", async () => {
    const initial = fixture();
    const canvasClient = createFakeCanvasApiClient(initial);
    const createAction = vi.spyOn(canvasClient, "createAction");
    const catalogClient = imageClient(catalog());
    render(<CanvasWorkspace initialHydration={initial} apiClient={canvasClient} imageGenerationApiClient={catalogClient} />);
    fireEvent.click(await screen.findByText("Metered target"));
    const generate = await screen.findByRole("button", { name: "Regenerate" });
    expect(generate).toBeDisabled();
    fireEvent.click(screen.getByRole("checkbox"));
    expect(generate).toBeEnabled();
    fireEvent.click(generate);
    await waitFor(() => expect(createAction).toHaveBeenCalledWith("cvs_metered_refs", expect.objectContaining({ action: expect.objectContaining({ actionType: "regenerate", payload: { accept_metered_generation: true } }) })));
  });

  it("fails closed when the exact catalog selection is missing", async () => {
    const initial = fixture();
    const canvasClient = createFakeCanvasApiClient(initial);
    const catalogClient = imageClient(catalog({ imageModelSelectionId: "ims_other" }));
    render(<CanvasWorkspace initialHydration={initial} apiClient={canvasClient} imageGenerationApiClient={catalogClient} />);
    fireEvent.click(await screen.findByText("Metered target"));
    expect(await screen.findByRole("button", { name: "Regenerate" })).toBeDisabled();
    expect(screen.getByText(/unavailable or ambiguous/i)).toBeInTheDocument();
  });

  it("allows an explicit non-metered Comfy reference lane without a checkbox", async () => {
    const initial = fixture();
    const canvasClient = createFakeCanvasApiClient(initial);
    const createAction = vi.spyOn(canvasClient, "createAction");
    const catalogClient = imageClient(catalog({ executorKind: "comfy", maxReferenceAssets: 1, genericReferenceRequiresMeteredConfirmation: false }));
    render(<CanvasWorkspace initialHydration={initial} apiClient={canvasClient} imageGenerationApiClient={catalogClient} />);
    fireEvent.click(await screen.findByText("Metered target"));
    const generate = await screen.findByRole("button", { name: "Regenerate" });
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();
    expect(generate).toBeEnabled();
    fireEvent.click(generate);
    await waitFor(() => expect(createAction).toHaveBeenCalledWith("cvs_metered_refs", expect.objectContaining({ action: expect.objectContaining({ actionType: "regenerate", payload: undefined }) })));
  });

  it("blocks a reference edge when the exact selection advertises zero capacity", async () => {
    const initial = fixture();
    const canvasClient = createFakeCanvasApiClient(initial);
    const catalogClient = imageClient(catalog({ maxReferenceAssets: 0, genericReferenceRequiresMeteredConfirmation: false }));
    render(<CanvasWorkspace initialHydration={initial} apiClient={canvasClient} imageGenerationApiClient={catalogClient} />);
    fireEvent.click(await screen.findByText("Metered target"));
    expect(await screen.findByRole("button", { name: "Regenerate" })).toBeDisabled();
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();
    expect(screen.getByText(/supports up to 0 Canvas references/i)).toBeInTheDocument();
  });

  it("requires fresh consent for a failed native child even with zero references", async () => {
    const initial = fixture();
    initial.revision.graph.nodes[0] = {
      ...initial.revision.graph.nodes[0],
      status: "failed",
      staleInputs: [],
    };
    initial.revision.graph.edges = [];
    const canvasClient = createFakeCanvasApiClient(initial);
    const createAction = vi.spyOn(canvasClient, "createAction");
    const catalogClient = imageClient(catalog({ genericReferenceRequiresMeteredConfirmation: false, requiresMeteredConfirmation: true }));
    render(<CanvasWorkspace initialHydration={initial} apiClient={canvasClient} imageGenerationApiClient={catalogClient} />);
    fireEvent.click(await screen.findByText("Metered target"));
    const generate = await screen.findByRole("button", { name: "Generate" });
    expect(generate).toBeDisabled();
    expect(screen.getByRole("checkbox")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("checkbox"));
    fireEvent.click(generate);
    await waitFor(() => expect(createAction).toHaveBeenCalledWith("cvs_metered_refs", expect.objectContaining({ action: expect.objectContaining({ actionType: "generate", payload: { accept_metered_generation: true } }) })));
  });
});
