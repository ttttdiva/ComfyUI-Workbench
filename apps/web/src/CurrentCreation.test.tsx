import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { CurrentCreation } from "./CurrentCreation";
import type { CreationArtifact } from "./api/creationArtifactsClient";

const artifact: CreationArtifact = {
  id: "pdr_server_00000001",
  media: "video",
  label: "Moving portrait",
  status: "edited",
  revisionId: "prv_server_00000001",
  revisionChecksum: "a".repeat(64),
  revision: 1,
  references: [],
  settings: {},
  outputIds: [],
  outputCount: 0,
  createdAt: "2026-01-01T00:00:00Z",
  updatedAt: "2026-01-01T00:00:00Z",
};

describe("CurrentCreation", () => {
  it("gates Generate on the live composer readiness and shows its reason", () => {
    const onGenerate = vi.fn();
    render(<CurrentCreation artifact={{ ...artifact, media: "image" }} prompt="A prompt" onGenerate={onGenerate} primaryGenerateState={{ ready: false, reason: "Confirm Anlas metered generation before generating.", artifactId: artifact.id, revisionId: artifact.revisionId, revisionChecksum: artifact.revisionChecksum }} />);
    const current = screen.getByRole("region", { name: "Current Creation" });
    expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled();
    expect(screen.getByText("Confirm Anlas metered generation before generating.")).toBeInTheDocument();
    expect(screen.getByText("Not ready")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    expect(onGenerate).not.toHaveBeenCalled();
    expect(current).toHaveAttribute("aria-label", "Current Creation");
  });

  it("does not reuse a previous artifact revision's ready state", () => {
    const onGenerate = vi.fn();
    render(<CurrentCreation artifact={{ ...artifact, media: "image", id: "pdr_next", revisionId: "prv_next" }} prompt="A prompt" onGenerate={onGenerate} primaryGenerateState={{ ready: true, artifactId: artifact.id, revisionId: artifact.revisionId }} />);
    const generate = screen.getByRole("button", { name: "Generate" });
    expect(generate).toBeDisabled();
    expect(screen.getByText("Checking generation readiness for this Project revision.")).toBeInTheDocument();
  });

  it("routes rejected async saves to the visible save-error callback", async () => {
    const onSaveError = vi.fn();
    const reason = new Error("save failed");
    render(<CurrentCreation artifact={artifact} prompt="A moving portrait" onSave={async () => { throw reason; }} onSaveError={onSaveError} />);
    fireEvent.click(screen.getByRole("button", { name: "Save draft" }));
    await waitFor(() => expect(onSaveError).toHaveBeenCalledWith(reason));
  });

  it("exposes the creative prompt and separate save action", () => {
    const onPromptChange = vi.fn();
    const onSave = vi.fn();
    render(<CurrentCreation artifact={artifact} prompt="A moving portrait" onPromptChange={onPromptChange} onSave={onSave} />);
    expect(screen.getByRole("region", { name: "Current Creation" })).toBeInTheDocument();
    expect(screen.getByLabelText("Current Creative Prompt")).toHaveValue("A moving portrait");
    fireEvent.change(screen.getByLabelText("Current Creative Prompt"), { target: { value: "A calm moving portrait" } });
    expect(onPromptChange).toHaveBeenCalledWith("A calm moving portrait");
    fireEvent.click(screen.getByRole("button", { name: "Save draft" }));
    expect(onSave).toHaveBeenCalledTimes(1);
  });

  it("renders a typed protected latest-output preview and passes its lineage to output actions", () => {
    const onOutputAction = vi.fn();
    const latestOutput = {
      runId: "run_latest",
      outputVersionId: "outv_latest",
      assetId: "ast_latest",
      media: "video" as const,
      status: "succeeded",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:01Z",
      assetRoute: "/api/v1/assets/ast_latest/content",
      checksum: "b".repeat(64),
    };
    render(<CurrentCreation artifact={{ ...artifact, latestOutput, outputCount: 1 }} prompt="A moving portrait" onOutputAction={onOutputAction} />);
    expect(screen.getByLabelText("Latest output preview")).toBeInTheDocument();
    expect(screen.getByRole("group", { name: "Not viewed output" })).toHaveAttribute("data-media-kind", "video");
    expect(screen.getByRole("button", { name: "Use as reference" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Create video" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "View history" }));
    expect(onOutputAction).toHaveBeenCalledWith("view-history", expect.objectContaining({ outputVersionId: "outv_latest", assetId: "ast_latest", checksum: "b".repeat(64) }));
  });

  it("disables output-binding actions when no canonical output is available", () => {
    render(<CurrentCreation artifact={artifact} prompt="A moving portrait" onOutputAction={vi.fn()} />);
    expect(screen.getByRole("button", { name: "Use as reference" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Create video" })).toBeDisabled();
  });
});
