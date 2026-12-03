import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { VariationProgramComposer } from "./VariationProgramComposer";
import { createFakeVariationProgramApiClient, createHttpVariationProgramApiClient } from "./api/variationProgramClient";
import type { PromptProgramPreview } from "./api/variationProgramTypes";
import type { StyleComparison } from "./api/styleComparisonTypes";
import { createSimulationAppProps } from "./test/createSimulationAppProps";

const base = "/api/v1/variation-style-comparisons";
const comparisonId = "vsc_integration_saved";
const imageRequest = { prompt: "A synthetic mountain", negativePrompt: "blur", inputAssetIds: [], imageModelSelectionId: "ims_test_qwen" };
const savedComparison = (): StyleComparison => ({
  comparison_id: comparisonId, source_preview_id: "vpre_saved_source", source_combination_id: "combo_saved_source",
  derived_preview_id: "vpre_saved_derived", fixed_snapshot_checksum: "a".repeat(64), checksum: "b".repeat(64),
  comparison_mode: "same_model", preservation: "prompt", image_seeds: ["42"], created_at: "2026-10-02T00:00:00Z", warnings: [],
  cells: [{ cell_id: "cell_saved", ordinal: 0, style_label: "Watercolor", style_component_id: "vpc_style", style_revision_id: "vpcr_style", style_checksum: "c".repeat(64), style_index: 0, seed_index: 0, image_seed: "42", combination_id: "combo_style", mechanisms: ["prompt"], model_selection_id: "ims_test_qwen", model_label: "Qwen test model", positive_prompt: "A synthetic mountain, watercolor", negative_prompt: "blur", requires_metered_confirmation: false, attempts: [] }],
});

async function fixture() {
  const fake = createFakeVariationProgramApiClient();
  const style = await fake.createComponent({ componentKind: "selectable", roleId: "style", namespacePath: "styles/watercolor", label: "Watercolor", templateSource: "watercolor", defaultCategory: "positive" });
  let saved = savedComparison();
  const requests: Array<{ path: string; method: string; body?: Record<string, unknown>; headers: Headers }> = [];
  const authenticatedFetch = vi.fn(async (url: RequestInfo | URL, init?: RequestInit) => {
    const path = new URL(String(url), "https://studio.test").pathname;
    const method = init?.method ?? "GET";
    const body = init?.body ? JSON.parse(String(init.body)) as Record<string, unknown> : undefined;
    requests.push({ path, method, body, headers: new Headers(init?.headers) });
    if (path === base && method === "GET") return Response.json([{ ...saved, cells: undefined, cell_count: saved.cells.length }]);
    if (path === base && method === "POST") {
      saved = { ...saved, source_preview_id: String(body?.source_preview_id), source_combination_id: String(body?.source_combination_id) };
      return Response.json(saved);
    }
    if (path === `${base}/${comparisonId}` && method === "GET") return Response.json(saved);
    if (path === `${base}/${comparisonId}/submit`) return Response.json(saved);
    throw new Error(`Unexpected Style HTTP request: ${method} ${path}`);
  });
  const fallbackFetch = vi.fn<typeof fetch>();
  const http = createHttpVariationProgramApiClient({ baseUrl: "https://studio.test", getToken: () => "synthetic-session", auth: { fetch: authenticatedFetch }, fetchImpl: fallbackFetch });
  const api = { ...fake, styleComparisons: http.styleComparisons };
  const createPreview = vi.spyOn(api, "createPreview");
  return { api, style, createPreview, requests, authenticatedFetch, fallbackFetch };
}

beforeEach(() => {
  window.history.replaceState(null, "", "/");
  window.sessionStorage.clear();
  window.localStorage.clear();
});

async function openVariation() {
  await screen.findByTestId("image-generation-composer");
  await userEvent.setup().click(screen.getByText("連続生成", { selector: "summary" }));
  return within(await screen.findByRole("region", { name: "Style Compare" }, { timeout: 5_000 }));
}

describe("Style comparison production composer integration", () => {
  it("mounts the real workspace through App and creates a pinned comparison using the authenticated transport", async () => {
    const user = userEvent.setup();
    const f = await fixture();
    render(<App {...createSimulationAppProps({ variationProgramApiClient: f.api })} />);
    const style = await openVariation();
    await user.click(await screen.findByRole("button", { name: "Preview 8 combinations" }));
    await user.click(await screen.findByRole("checkbox", { name: "Select V2 combination 1" }));
    await user.click(await style.findByRole("checkbox", { name: "Watercolor" }));
    await user.click(style.getByRole("button", { name: "Preview styles (1)" }));
    expect(await style.findByRole("heading", { name: "Watercolor" })).toBeInTheDocument();
    const preview = await f.createPreview.mock.results[0].value as PromptProgramPreview;
    expect(f.requests.find((r) => r.method === "POST")?.body).toMatchObject({
      source_preview_id: preview.previewId, source_combination_id: preview.combinations[0].combinationId,
      styles: [{ component_id: f.style.componentId, component_revision_id: f.style.latestRevisionId }], comparison_mode: "same_model", preservation: "prompt",
    });
    await user.click(style.getByRole("button", { name: "Generate selected (1)" }));
    await waitFor(() => expect(f.requests.some((r) => r.path.endsWith("/submit"))).toBe(true));
    expect(f.requests.find((r) => r.path.endsWith("/submit"))?.body).toMatchObject({ cell_ids: ["cell_saved"], action: "generate", accept_metered_generation: false });
    expect(f.requests.every((r) => r.headers.get("Authorization") === "Bearer synthetic-session")).toBe(true);
    expect(f.requests.filter((r) => r.method === "POST").every((r) => r.headers.get("Content-Type") === "application/json")).toBe(true);
    expect(f.fallbackFetch).not.toHaveBeenCalled();
  }, 30_000);

  it("creates the plain prompt source without character slots from the production Image composer", async () => {
    const user = userEvent.setup();
    const f = await fixture();
    render(<App {...createSimulationAppProps({ variationProgramApiClient: f.api })} />);
    const style = await openVariation();
    const button = await screen.findByRole("button", { name: "Preview current prompt for Style Compare" });
    await waitFor(() => expect(button).toBeEnabled());
    await user.click(button);
    await screen.findByText(/共通Prompt Preview:/);
    expect(f.createPreview).toHaveBeenCalledWith(expect.objectContaining({ programRevisionId: "vpgr_fake_direct_1", requestedPartySize: 1, sampleCount: 1 }));
    const input = f.createPreview.mock.calls[0][0];
    expect(input.stageOverrides.length).toBeGreaterThan(0);
    expect(input.stageOverrides.every((stage) => stage.mode === "off")).toBe(true);
    const preview = await f.createPreview.mock.results[0].value as PromptProgramPreview;
    expect(preview.combinations[0].members).toEqual([]);
    await user.click(style.getByRole("checkbox", { name: "Watercolor" }));
    await user.click(style.getByRole("button", { name: "Preview styles (1)" }));
    await style.findByRole("heading", { name: "Watercolor" });
    expect(f.requests.find((r) => r.method === "POST")?.body).toMatchObject({ source_preview_id: preview.previewId, source_combination_id: preview.combinations[0].combinationId });
  }, 30_000);

  it("requires exactly one fresh normal source and blocks creating from changed common settings", async () => {
    const user = userEvent.setup();
    const f = await fixture();
    render(<App {...createSimulationAppProps({ variationProgramApiClient: f.api })} />);
    const style = await openVariation();
    await user.click(await style.findByRole("checkbox", { name: "Watercolor" }));
    expect(style.getByRole("button", { name: "Preview styles (1)" })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Preview 8 combinations" }));
    await user.click(await screen.findByRole("checkbox", { name: "Select V2 combination 1" }));
    expect(style.getByRole("button", { name: "Preview styles (1)" })).toBeEnabled();
    await user.click(screen.getByRole("checkbox", { name: "Select V2 combination 2" }));
    expect(style.getByRole("button", { name: "Preview styles (1)" })).toBeDisabled();
    await user.click(screen.getByRole("checkbox", { name: "Select V2 combination 2" }));
    await user.click(screen.getByLabelText("Pose filter"));
    fireEvent.change(screen.getByRole("textbox", { name: "Pose namespace filter" }), { target: { value: "different/source" } });
    expect(style.getByRole("button", { name: "Preview styles (1)" })).toBeDisabled();
    expect(style.getByText(/共通条件が変更されています/)).toBeInTheDocument();
    expect(f.requests.filter((r) => r.method === "POST")).toEqual([]);
  }, 30_000);

  it("restores saved comparison links through App without creating a new source and keeps saved generation available", async () => {
    const user = userEvent.setup();
    const f = await fixture();
    window.history.replaceState(null, "", `/?studio=create&surface=image-generate&style_compare=${comparisonId}`);
    render(<App {...createSimulationAppProps({ variationProgramApiClient: f.api })} persistNavigation />);
    const style = within(await screen.findByRole("region", { name: "Style Compare" }));
    await style.findByRole("heading", { name: "Watercolor" });
    expect(f.requests.some((r) => r.path === `${base}/${comparisonId}`)).toBe(true);
    expect(f.createPreview).not.toHaveBeenCalled();
    await user.click(style.getByRole("button", { name: "Select ungenerated" }));
    await user.click(style.getByRole("button", { name: "Generate selected (1)" }));
    await waitFor(() => expect(f.requests.some((r) => r.path.endsWith("/submit"))).toBe(true));
    expect(f.requests.some((r) => r.path === base && r.method === "POST")).toBe(false);
    await user.click(style.getByRole("button", { name: "New comparison" }));
    expect(style.getByRole("button", { name: "Preview styles (0)" })).toBeDisabled();
    expect(new URL(window.location.href).searchParams.has("style_compare")).toBe(false);
  }, 30_000);
});

describe("Style source lifetime", () => {
  it("switches plain sources back to the visible normal selection for Select all and Clear", async () => {
    const user = userEvent.setup();
    const f = await fixture();
    render(<VariationProgramComposer apiClient={f.api} imageRequest={imageRequest} onJobCreated={vi.fn()} />);
    await screen.findByRole("heading", { name: "Pose" });
    fireEvent.change(screen.getByRole("spinbutton", { name: "V2 combinations" }), { target: { value: "1" } });
    await user.click(screen.getByRole("button", { name: "Preview 1 combinations" }));
    await screen.findByRole("checkbox", { name: "Select V2 combination 1" });
    const normal = await f.createPreview.mock.results[0].value as PromptProgramPreview;
    await user.click(screen.getByRole("button", { name: "Preview current prompt for Style Compare" }));
    await screen.findByText(/共通Prompt Preview:/);
    await user.click(screen.getByRole("button", { name: "Select all" }));
    expect(screen.queryByText(/共通Prompt Preview:/)).not.toBeInTheDocument();
    await user.click(screen.getByRole("checkbox", { name: "Watercolor" }));
    await user.click(screen.getByRole("button", { name: "Preview styles (1)" }));
    await screen.findByRole("heading", { name: "Watercolor" });
    expect(f.requests.find((r) => r.method === "POST")?.body).toMatchObject({ source_preview_id: normal.previewId, source_combination_id: normal.combinations[0].combinationId });
    await user.click(screen.getByRole("button", { name: "New comparison" }));
    await user.click(screen.getByRole("button", { name: "Preview current prompt for Style Compare" }));
    await screen.findByText(/共通Prompt Preview:/);
    await user.click(screen.getByRole("button", { name: "Clear" }));
    expect(screen.queryByText(/共通Prompt Preview:/)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Preview styles (1)" })).toBeDisabled();
  }, 15_000);

  it("invalidates a plain prompt source on nested image setting changes", async () => {
    const user = userEvent.setup();
    const f = await fixture();
    const props = { apiClient: f.api, imageRequest, onJobCreated: vi.fn() };
    const { rerender } = render(<VariationProgramComposer {...props} />);
    const button = await screen.findByRole("button", { name: "Preview current prompt for Style Compare" });
    await waitFor(() => expect(button).toBeEnabled());
    await user.click(button);
    await user.click(screen.getByRole("checkbox", { name: "Watercolor" }));
    expect(screen.getByRole("button", { name: "Preview styles (1)" })).toBeEnabled();
    rerender(<VariationProgramComposer {...props} imageRequest={{ ...imageRequest, generationSettings: { steps: 30 } }} />);
    expect(screen.getByRole("button", { name: "Preview styles (1)" })).toBeDisabled();
    expect(f.requests.filter((r) => r.method === "POST")).toEqual([]);
  });

  it.each(["normal", "plain"] as const)("ignores a late %s preview after the authenticated client changes", async (mode) => {
    const user = userEvent.setup();
    const old = await fixture();
    const fresh = await fixture();
    const response = await old.api.createPreview({ imageRequest, programRevisionId: "vpgr_fake_direct_1", promptSchemaRevisionId: "vpsr_fake_default_1", sampleCount: 1, stageOverrides: [], idempotencyKey: "source-fixture" });
    let resolve!: (value: PromptProgramPreview) => void;
    old.createPreview.mockImplementationOnce(() => new Promise((done) => { resolve = done; }));
    const props = { imageRequest, onJobCreated: vi.fn() };
    const { rerender } = render(<VariationProgramComposer {...props} apiClient={old.api} />);
    const button = await screen.findByRole("button", { name: mode === "plain" ? "Preview current prompt for Style Compare" : "Preview 8 combinations" });
    await waitFor(() => expect(button).toBeEnabled());
    await user.click(button);
    rerender(<VariationProgramComposer {...props} apiClient={fresh.api} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Preview current prompt for Style Compare" })).toBeEnabled());
    await act(async () => resolve(response));
    expect(screen.queryByText(/共通Prompt Preview:/)).not.toBeInTheDocument();
    expect(screen.queryByRole("checkbox", { name: "Select V2 combination 1" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("checkbox", { name: "Watercolor" }));
    expect(screen.getByRole("button", { name: "Preview styles (1)" })).toBeDisabled();
    expect(fresh.requests.filter((r) => r.method === "POST")).toEqual([]);
  });
});
