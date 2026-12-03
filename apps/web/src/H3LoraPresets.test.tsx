import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import H3LoraPresets from "./H3LoraPresets";
import type { H3LoraPreset, H3LoraPresetClient } from "./api/h3LoraPresetClient";

const option = { id: "wad_h3_lora0001", label: "H3 Motion" };
const makePreset = (stale = false): H3LoraPreset => ({
  presetId: "pst_h3_combo01",
  revisionId: "psr_h3_combo01",
  revision: 1,
  name: "Motion",
  description: "User mix",
  loras: [{ adapterId: option.id, strength: 0.4 }],
  stale,
  missingAdapterIds: stale ? [option.id] : [],
  inventoryAvailable: true,
  recipeKind: "user_h3_lora_combo",
  recipeNotice: "User recipe",
});

function client(items: H3LoraPreset[] = []): H3LoraPresetClient {
  return {
    list: vi.fn(async () => ({ items, total: items.length, inventoryAvailable: true })),
    save: vi.fn(async (input) => ({ ...makePreset(), name: input.name, description: input.description ?? "", loras: [...input.loras] })),
    get: vi.fn(async () => makePreset()),
    apply: vi.fn(async (id) => ({ ...makePreset(), presetId: id })),
  };
}

describe("H3LoraPresets", () => {
  it("shows the empty state and keeps an empty current selection visible", async () => {
    render(<H3LoraPresets currentSelection={[]} options={[option]} onApply={vi.fn()} client={client()} />);
    expect(await screen.findByText("No H3 LoRA combinations saved yet.")).toBeInTheDocument();
    expect(screen.getByText("No H3 LoRA selected")).toBeInTheDocument();
  });

  it("saves the current selection and applies a server-revalidated recipe", async () => {
    const api = client([makePreset()]);
    const onApply = vi.fn();
    render(<H3LoraPresets currentSelection={[{ adapterId: option.id, strength: 0.7 }]} options={[option]} onApply={onApply} client={api} />);
    expect(await screen.findByText("Motion")).toBeInTheDocument();
    const user = userEvent.setup();
    await user.type(screen.getByRole("textbox", { name: "H3 LoRA combination name" }), " New");
    await user.click(screen.getByRole("button", { name: "Save current combination" }));
    await waitFor(() => expect(api.save).toHaveBeenCalledWith({ name: "New", description: "", loras: [{ adapterId: option.id, strength: 0.7 }] }));
    await user.click(screen.getByRole("button", { name: "Apply" }));
    await waitFor(() => expect(onApply).toHaveBeenCalledWith([{ adapterId: option.id, strength: 0.4 }], expect.objectContaining({ presetId: "pst_h3_combo01" })));
  });

  it("keeps a stale saved recipe visible and does not apply it silently", async () => {
    const api = client([makePreset(true)]);
    const onApply = vi.fn();
    render(<H3LoraPresets currentSelection={[]} options={[option]} onApply={onApply} client={api} />);
    expect(await screen.findByText("Unavailable in the current H3 inventory. This saved recipe was kept.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Apply" })).toBeDisabled();
    expect(onApply).not.toHaveBeenCalled();
  });

  it("ignores a late list response after the client changes", async () => {
    let resolveOld: ((value: { items: H3LoraPreset[]; total: number; inventoryAvailable: boolean }) => void) | undefined;
    const oldClient: H3LoraPresetClient = {
      ...client(),
      list: vi.fn(() => new Promise<{ items: H3LoraPreset[]; total: number; inventoryAvailable: boolean }>((resolve) => { resolveOld = resolve; })),
    };
    const freshClient = client([makePreset()]);
    const { rerender } = render(<H3LoraPresets currentSelection={[]} options={[option]} onApply={vi.fn()} client={oldClient} />);
    rerender(<H3LoraPresets currentSelection={[]} options={[option]} onApply={vi.fn()} client={freshClient} />);
    expect(await screen.findByText("Motion")).toBeInTheDocument();
    resolveOld?.({ items: [], total: 0, inventoryAvailable: true });
    await Promise.resolve();
    expect(screen.getByText("Motion")).toBeInTheDocument();
  });

  it("drops a late apply response after the host changes the current selection", async () => {
    let resolveApply: ((value: H3LoraPreset) => void) | undefined;
    const api = client([makePreset()]);
    api.apply = vi.fn(() => new Promise<H3LoraPreset>((resolve) => { resolveApply = resolve; }));
    const onApply = vi.fn();
    const { rerender } = render(<H3LoraPresets currentSelection={[]} options={[option]} onApply={onApply} client={api} />);
    expect(await screen.findByText("Motion")).toBeInTheDocument();
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Apply" }));
    rerender(<H3LoraPresets currentSelection={[{ adapterId: option.id, strength: 0.9 }]} options={[option]} onApply={onApply} client={api} />);
    resolveApply?.(makePreset());
    await Promise.resolve();
    expect(onApply).not.toHaveBeenCalled();
  });

  it("shows configured catalog candidates and keeps import explicit", async () => {
    const api = client();
    api.listCatalog = vi.fn(async () => ({
      schema: "h3-nsfw-lora-notes/v1" as const,
      available: true,
      inventoryAvailable: true,
      revision: "a".repeat(64),
      origin: "配置済み設定・未検証",
      loras: [{ candidateId: "h3c_catalog0000000000000000000001", label: "Neutral", adapterId: option.id, strength: 0.7, trigger: "configured trigger", notes: "configured note", status: "available" as const, origin: "配置済み設定・未検証" }],
      combinations: [],
      templates: [],
    }));
    api.importCatalogRecommendation = vi.fn(async () => ({ presetId: "pst_imported01", revisionId: "psr_imported01", revision: 1, candidateId: "h3c_catalog0000000000000000000001", resourceId: option.id, origin: "配置済み設定・未検証", recommendation: {} }));
    render(<H3LoraPresets currentSelection={[]} options={[option]} onApply={vi.fn()} client={api} />);
    expect(await screen.findByText("Neutral")).toBeInTheDocument();
    expect(screen.queryByText("configured trigger")).not.toBeInTheDocument();
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: /Neutral recommendation details/ }));
    expect(screen.getByText("Trigger: configured trigger")).toBeInTheDocument();
    expect(screen.getByText("Notes: configured note")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Import recommendation" }));
    await waitFor(() => expect(api.importCatalogRecommendation).toHaveBeenCalledWith("h3c_catalog0000000000000000000001"));
    expect(await screen.findByText(/Imported configured recommendation/)).toBeInTheDocument();
  });

  it("returns the immutable recommendation pin to the host after import", async () => {
    const api = client();
    api.listCatalog = vi.fn(async () => ({
      schema: "h3-nsfw-lora-notes/v1" as const,
      available: true,
      inventoryAvailable: true,
      revision: "a".repeat(64),
      origin: "配置済み設定・未検証",
      loras: [{ candidateId: "h3c_catalog0000000000000000000001", label: "Neutral", adapterId: option.id, strength: 0.7, trigger: "neutral trigger", notes: "", status: "available" as const, origin: "配置済み設定・未検証" }],
      combinations: [],
      templates: [],
    }));
    api.importCatalogRecommendation = vi.fn(async () => ({
      presetId: "pst_imported01",
      revisionId: "psr_imported01",
      revision: 2,
      checksum: "b".repeat(64),
      candidateId: "h3c_catalog0000000000000000000001",
      resourceId: option.id,
      origin: "配置済み設定・未検証",
      recommendation: { resource_kind: "lora", resource_id: option.id },
    }));
    const onRecommendationImported = vi.fn();
    render(<H3LoraPresets currentSelection={[]} options={[option]} onApply={vi.fn()} onRecommendationImported={onRecommendationImported} client={api} />);
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Import recommendation" }));
    await waitFor(() => expect(onRecommendationImported).toHaveBeenCalledWith(expect.objectContaining({ presetId: "pst_imported01", revisionId: "psr_imported01", revision: 2, checksum: "b".repeat(64) })));
  });
});
