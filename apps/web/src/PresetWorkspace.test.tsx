import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import PresetWorkspace from "./PresetWorkspace";
import type { PresetApiClient, PresetRevision } from "./api/presetTypes";

const makePreset = (id: string, name: string, revision = 1): PresetRevision => ({
  presetId: id,
  revisionId: `${id}-revision`,
  revision,
  workspaceId: "wsp_hidden",
  projectId: "prj_hidden",
  ownerPrincipalId: "prn_hidden",
  name,
  description: `${name} description`,
  prompt: "soft light",
  imageSettings: {},
  generationSettings: {},
  attachments: [],
  modelId: null,
  modelFamily: null,
  metadata: {},
  checksum: "a".repeat(64),
  createdAt: "2026-01-01T00:00:00Z",
});

function fakeClient(items: PresetRevision[]): PresetApiClient {
  return {
    list: vi.fn(async () => ({ items, total: items.length })),
    create: vi.fn(async (input) => makePreset(`pst_created_${items.length + 1}`, input.name)),
    get: vi.fn(async (id) => items.find((item) => item.presetId === id) ?? makePreset(id, "Unknown")),
    patch: vi.fn(async (id, patch, revision) => ({ ...items.find((item) => item.presetId === id)!, ...patch, revision: (revision ?? 1) + 1, revisionId: `${id}-revision-next` })),
    remove: vi.fn(async (id) => ({ presetId: id, deleted: true, revision: 1 })),
    resolve: vi.fn(async (stack) => ({ prompt: "soft light", imageSettings: {}, generationSettings: {}, attachments: [], modelId: null, modelFamily: null, metadata: {}, layers: stack.presetIds, checksum: "b".repeat(64) })),
  };
}

describe("PresetWorkspace", () => {
  it("searches, uses, reorders, and removes a semantic active stack", async () => {
    const first = makePreset("pst_first", "Editorial light");
    const second = makePreset("pst_second", "Quiet portrait", 2);
    const onStack = vi.fn();
    render(<PresetWorkspace client={fakeClient([first, second])} onPresetStackChange={onStack} />);
    await waitFor(() => expect(screen.getAllByText("Editorial light").length).toBeGreaterThan(0));
    expect(screen.queryByText("pst_first")).not.toBeInTheDocument();
    fireEvent.click(screen.getAllByRole("button", { name: "Use" })[0]);
    fireEvent.change(screen.getByRole("searchbox", { name: "Search generation presets" }), { target: { value: "Quiet" } });
    expect(screen.getByText("Quiet portrait")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Use" }));
    expect(onStack).toHaveBeenCalledWith(["pst_first", "pst_second"]);
    fireEvent.click(screen.getByRole("button", { name: "Move Quiet portrait up" }));
    expect(onStack).toHaveBeenLastCalledWith(["pst_second", "pst_first"]);
    fireEvent.click(screen.getByRole("button", { name: "Remove Quiet portrait" }));
    expect(onStack).toHaveBeenLastCalledWith(["pst_first"]);
  });

  it("previews a versioned import before creating anything", async () => {
    const client = fakeClient([]);
    render(<PresetWorkspace client={client} />);
    const input = document.querySelector("input[type='file']") as HTMLInputElement;
    const file = new File([JSON.stringify({ schema: "generation-studio-preset/v1", presets: [{ name: "Imported", prompt: "a room" }] })], "presets.json", { type: "application/json" });
    fireEvent.change(input, { target: { files: [file] } });
    expect(await screen.findByRole("heading", { name: "Import preview" })).toBeInTheDocument();
    expect(screen.getAllByText("Imported").length).toBeGreaterThan(0);
    expect(client.create).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Import presets" }));
    await waitFor(() => expect(client.create).toHaveBeenCalledTimes(1));
  });
});
