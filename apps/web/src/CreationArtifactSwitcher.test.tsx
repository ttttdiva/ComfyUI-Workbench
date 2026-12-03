import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { CreationArtifactSwitcher } from "./CreationArtifactSwitcher";
import type { CreationArtifact } from "./api/creationArtifactsClient";

const artifact: CreationArtifact = {
  id: "pdr_server_00000001",
  media: "image",
  label: "Portrait",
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

describe("CreationArtifactSwitcher", () => {
  it("switches server-backed drafts and keeps opaque ids out of the visible list", () => {
    const onSelect = vi.fn();
    const onCreate = vi.fn();
    render(<CreationArtifactSwitcher artifacts={[artifact]} activeId={artifact.id} onSelect={onSelect} onCreate={onCreate} onRename={vi.fn()} />);
    expect(screen.getByText("Portrait")).toBeInTheDocument();
    expect(screen.queryByText(artifact.id)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /New video/i }));
    expect(onCreate).toHaveBeenCalledWith("video");
    fireEvent.click(screen.getByRole("button", { name: /Portrait/i }));
    expect(onSelect).toHaveBeenCalledWith(artifact);
  });
});
