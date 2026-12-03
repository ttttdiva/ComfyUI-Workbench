import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { H3ProductionWorkspace } from "./H3ProductionWorkspace";
import { newScene } from "./api/h3ProductionClient";
import type { H3ProductionClient, H3SceneTemplate, H3SceneTemplateCandidate, Production, ProductionDraft, ProductionProfile } from "./api/h3ProductionClient";

const profile: ProductionProfile = {
  profile_id: "profile", title: "H3 profile", fps: 24, frame_lengths: [56, 124], max_frames: 124,
  reference_slots: [], assembly: false, repositories: {}, artifacts: {}, lora_artifact_ids: [],
  generation_workflow_hash: "a".repeat(64), evidence_id: "evidence", checksum: "b".repeat(64),
  adapter_revision: "context-loop/0.7", purpose: "validation", refmod_creation: false,
};
const template: H3SceneTemplate = {
  preset_id: "pst_template01", revision_id: "psr_template01", revision: 1, name: "Opening",
  description: "Opening scenes", schema_version: 1,
  scenes: [{ title: "Template Scene", prompt: "rain", frame_count: 124, seed: "17" }],
};
const candidate: H3SceneTemplateCandidate = {
  candidate_id: "h3cand_" + "c".repeat(32), name: "Bundled Opening", description: "trusted", schema_version: 1,
  scenes: [{ title: "Candidate Scene", prompt: "snow", frame_count: 124, seed: "7" }], origin: "scene_templates", candidate_type: "scene_template", composition_status: "structured",
};

function draft(): ProductionDraft {
  return { title: "Current", brief: "", profile_id: "profile", scenes: [{ ...newScene(), title: "Current Scene" }] };
}

function apiFixture(overrides: Partial<H3ProductionClient> = {}): H3ProductionClient {
  const current = draft();
  return {
    list: vi.fn(async () => []), get: vi.fn(async () => ({ ...current, id: "h3prod_" + "a".repeat(32), revision: 1, published: false, created_at: "", updated_at: "" } as Production)),
    save: vi.fn(async (_id, value, revision) => ({ ...value, id: "h3prod_" + "a".repeat(32), revision: revision + 1, published: false, created_at: "", updated_at: "" } as Production)),
    sceneTemplates: vi.fn(async () => []), getSceneTemplate: vi.fn(async () => template),
    saveSceneTemplate: vi.fn(async () => template),
    applySceneTemplate: vi.fn(async (_id, value) => ({ template, draft: { ...value, scenes: [{ ...newScene(), title: "Template Scene", prompt: "rain", frame_count: 124, seed: "17" }] } })),
    fork: vi.fn(), references: vi.fn(async () => []), createReference: vi.fn(), refmods: vi.fn(async () => []),
    createRefMod: vi.fn(), refmod: vi.fn(), dispatchRefMod: vi.fn(), readiness: vi.fn(async () => ({ ready: false, profiles: [profile], issues: [] })),
    runtime: vi.fn(async () => ({ authority: "context_loop" as const, reviews: [], checkpoints: [] })),
    command: vi.fn(), cancel: vi.fn(), dispatch: vi.fn(), review: vi.fn(), media: vi.fn(), ...overrides,
  };
}

afterEach(() => { cleanup(); vi.restoreAllMocks(); });
beforeEach(() => { window.history.replaceState(null, "", "/"); });

describe("H3 Scene Template controls", () => {
  it("shows an empty state and connects save/read/apply without starting generation", async () => {
    const api = apiFixture();
    vi.spyOn(window, "confirm").mockReturnValue(true);
    render(<H3ProductionWorkspace api={api} />);
    await screen.findByText("保存済みのH3 Scene Templateはありません。");
    fireEvent.change(screen.getByLabelText("Save current scenes as"), { target: { value: "Opening" } });
    fireEvent.click(screen.getByRole("button", { name: "Save scene template" }));
    await waitFor(() => expect(api.saveSceneTemplate).toHaveBeenCalledWith(expect.objectContaining({ name: "Opening" })));
    fireEvent.click(screen.getByRole("button", { name: "Read scene template" }));
    await waitFor(() => expect(api.getSceneTemplate).toHaveBeenCalledWith(template.preset_id));
    expect(await screen.findByText("Opening · 1 scenes")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Apply scene template" }));
    await waitFor(() => expect(api.applySceneTemplate).toHaveBeenCalledWith(template.preset_id, expect.anything()));
    expect(screen.getByLabelText("Scene title")).toHaveValue("Template Scene");
    expect(api.command).not.toHaveBeenCalled();
  });

  it("ignores a late template list response after the Project client changes", async () => {
    let resolveOld!: (rows: H3SceneTemplate[]) => void;
    const old = apiFixture({ sceneTemplates: vi.fn(() => new Promise<H3SceneTemplate[]>(resolve => { resolveOld = resolve; })) });
    const next = apiFixture();
    const { rerender } = render(<H3ProductionWorkspace api={old} />);
    rerender(<H3ProductionWorkspace api={next} />);
    await screen.findByText("保存済みのH3 Scene Templateはありません。");
    await act(async () => resolveOld([template]));
    expect(screen.queryByText("Opening · 1 scenes")).not.toBeInTheDocument();
  });

  it("locks apply and save controls for a published production", async () => {
    const production = { ...draft(), id: "h3prod_" + "a".repeat(32), revision: 1, published: true, created_at: "", updated_at: "" } as Production;
    const api = apiFixture({ list: vi.fn(async () => [production]), get: vi.fn(async () => production), sceneTemplates: vi.fn(async () => [template]) });
    window.history.replaceState(null, "", `/?h3Production=${production.id}`);
    render(<H3ProductionWorkspace api={api} />);
    await screen.findByRole("button", { name: "Apply scene template" });
    expect(screen.getByRole("button", { name: "Apply scene template" })).toBeDisabled();
    expect(screen.getByLabelText("Save current scenes as")).toBeDisabled();
  });

  it("explicitly reads bundled candidates and imports the selected one through Preset save", async () => {
    const api = apiFixture({
      sceneTemplateCandidates: vi.fn(async () => [candidate]),
      importSceneTemplateCandidate: vi.fn(async () => template),
    });
    render(<H3ProductionWorkspace api={api} />);
    await screen.findByText("保存済みのH3 Scene Templateはありません。");
    fireEvent.click(screen.getByText("配置済みテンプレートを取り込む", { selector: "summary" }));
    fireEvent.click(screen.getByRole("button", { name: "Load bundled scene template candidates" }));
    await waitFor(() => expect(screen.getByLabelText("Bundled scene template candidate")).toHaveValue(candidate.candidate_id));
    fireEvent.click(screen.getByRole("button", { name: "Import bundled scene template" }));
    await waitFor(() => expect(api.importSceneTemplateCandidate).toHaveBeenCalledWith(candidate.candidate_id));
    expect(api.command).not.toHaveBeenCalled();
  });
});
