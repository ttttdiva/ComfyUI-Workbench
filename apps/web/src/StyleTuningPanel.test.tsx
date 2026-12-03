import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { StyleTuningPanel, manualStyleCatalog, parseManualStylePool, parseStyleCatalog } from "./StyleTuningPanel";
import type { StyleTuningApiClient, StyleTuningDraft, StyleTuningSession } from "./api/styleTuningTypes";

vi.mock("./i18n", () => ({ useLocale: () => ({ locale: "en", t: (_key: string, fallback?: string) => fallback ?? _key }) }));

const draft: StyleTuningDraft = {
  imageRequest: { prompt: "a quiet garden", negativePrompt: "blur", inputAssetIds: [], imageModelSelectionId: "ims_nai_test0001", seed: 12, generationSettings: { steps: 28, quality: "high" } },
  selection: { imageModelSelectionId: "ims_nai_test0001", label: "NovelAI test model", providerFamily: "novelai", transport: "api", available: true, issues: [], controls: [], defaults: {} },
};
function session(status?: "ready" | "rated" | "failed" | "generating"): StyleTuningSession {
  return {
    session_id: "sty_test0001", revision: 1, requires_metered_confirmation: true, title: "Garden study", phase: "regions", rated_count: status === "rated" ? 1 : 0,
    image_model_selection_id: "ims_nai_test0001", model_label: "NovelAI test model",
    fixed_settings: { prompt: "a quiet garden", negative_prompt: "blur", generation_settings: { steps: 28, quality: "high", seed: 12 }, size_preset_id: "normal_square" },
    catalog_summary: { artist_count: 2, region_count: 2 }, can_undo: status === "rated", champion: status === "rated" ? { tags: "1.2::artist:synthetic_alpha::" } : null,
    rankings: [], current_pair: status ? { pair_id: "pair_test0001", can_resume: status === "failed", phase: "regions", status, left: { status: status === "failed" ? "failed" : "succeeded", image_url: status === "ready" || status === "rated" ? "/api/v1/assets/ast_left0001/content" : null }, right: { status: "succeeded", image_url: status === "ready" || status === "rated" ? "/api/v1/assets/ast_right001/content" : null }, ratings: status === "rated" ? { left: 5, right: 2 } : null, reveal: status === "rated" ? { left_tags: "artist:synthetic_alpha", right_tags: "artist:synthetic_beta", seed: 12 } : null } : null,
  };
}
function api(initial?: StyleTuningSession): StyleTuningApiClient {
  return {
    getWorkspaceCatalog: vi.fn(), startAtlasImport: vi.fn(), getAtlasImport: vi.fn(), cancelAtlasImport: vi.fn(), getAtlasCatalog: vi.fn(),
    listSessions: vi.fn().mockResolvedValue(initial ? [initial] : []), getSession: vi.fn().mockResolvedValue(initial),
    createSession: vi.fn().mockResolvedValue(session()), nextPair: vi.fn().mockResolvedValue(session("ready")),
    ratePair: vi.fn().mockResolvedValue(session("rated")), skipPair: vi.fn().mockResolvedValue({ ...session(), current_pair: { ...session("ready").current_pair!, status: "skipped" } }),
    undo: vi.fn().mockResolvedValue(session("ready")), setPhase: vi.fn().mockResolvedValue({ ...session("rated"), phase: "artists" }),
  };
}
const media = vi.fn(async () => new Blob(["mock"], { type: "image/png" }));
function mount(client: StyleTuningApiClient, props: Partial<React.ComponentProps<typeof StyleTuningPanel>> = {}) {
  return render(<StyleTuningPanel apiClient={client} draft={draft} loadAssetMedia={media} onUseTags={vi.fn()} onClose={vi.fn()} {...props} />);
}
beforeEach(() => {
  vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: vi.fn(() => "blob:style-test"), revokeObjectURL: vi.fn() }));
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText: vi.fn().mockResolvedValue(undefined) } });
});
afterEach(() => { vi.restoreAllMocks(); vi.useRealTimers(); });

describe("StyleTuningPanel", () => {
  it("restores a pending blind pair with GET only and hides artist tags", async () => {
    const client = api(session("ready"));
    mount(client, { initialSessionId: "sty_test0001" });
    await screen.findByRole("img", { name: "Left comparison image" });
    expect(client.getSession).toHaveBeenCalledWith("sty_test0001");
    expect(client.nextPair).not.toHaveBeenCalled();
    expect(client.createSession).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Generate next two images" })).toBeDisabled();
    expect(screen.queryByText(/synthetic_alpha/)).not.toBeInTheDocument();
  });

  it("creates a catalog-backed session without generating", async () => {
    const client = api(); mount(client);
    await screen.findByLabelText("Artist tags · one per line");
    fireEvent.change(screen.getByLabelText("Artist tags · one per line"), { target: { value: "artist:synthetic_alpha | ink\nartist:synthetic_beta | paint" } });
    fireEvent.click(screen.getByRole("button", { name: "Create session" }));
    await screen.findByText("Compare your first two images");
    expect(client.createSession).toHaveBeenCalledWith(expect.objectContaining({ imageRequest: draft.imageRequest, catalog: { schema: "nai-artist-catalog.v1", candidates: expect.arrayContaining([expect.objectContaining({ tag: "artist:synthetic_alpha", region: "ink" })]) } }));
    expect(client.nextPair).not.toHaveBeenCalled();
  });

  it("requires explicit generation, locks repeated clicks and resets paid consent", async () => {
    const client = api(session()); let resolve!: (value: StyleTuningSession) => void;
    vi.mocked(client.nextPair).mockImplementation(() => new Promise(done => { resolve = done; }));
    mount(client);
    const button = await screen.findByRole("button", { name: "Generate next two images" });
    const consent = screen.getByRole("checkbox", { name: "Allow Anlas consumption for this pair if needed" });
    expect(consent).not.toBeChecked(); fireEvent.click(consent);
    fireEvent.click(button); fireEvent.click(button);
    expect(client.nextPair).toHaveBeenCalledTimes(1);
    expect(client.nextPair).toHaveBeenCalledWith("sty_test0001", expect.objectContaining({ expected_revision: 1, action: "next", accept_metered_generation: true }));
    expect(consent).not.toBeChecked();
    await act(async () => resolve(session("ready")));
    expect(client.nextPair).toHaveBeenCalledTimes(1);
  });

  it("requires both ratings and never generates after saving, skipping or undo", async () => {
    const client = api(session("ready")); mount(client);
    const save = await screen.findByRole("button", { name: "Save ratings" }); expect(save).toBeDisabled();
    fireEvent.click(screen.getByRole("radio", { name: "Left preference 5 stars" })); expect(save).toBeDisabled();
    fireEvent.click(screen.getByRole("radio", { name: "Right preference 2 stars" })); fireEvent.click(save);
    await waitFor(() => expect(client.ratePair).toHaveBeenCalledWith("sty_test0001", expect.objectContaining({ pair_id: "pair_test0001", left: 5, right: 2 })));
    fireEvent.click(await screen.findByRole("button", { name: "Undo rating" }));
    await waitFor(() => expect(client.undo).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(screen.getByRole("button", { name: "Skip" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Skip" }));
    await waitFor(() => expect(client.skipPair).toHaveBeenCalledTimes(1));
    expect(client.nextPair).not.toHaveBeenCalled();
  });

  it("never automatically retries a failed pair", async () => {
    const client = api(session("failed")); mount(client);
    const resume = await screen.findByRole("button", { name: "Resume unsubmitted images" });
    expect(client.nextPair).not.toHaveBeenCalled(); expect(resume).toBeDisabled(); fireEvent.click(screen.getByRole("checkbox")); fireEvent.click(resume);
    await waitFor(() => expect(client.nextPair).toHaveBeenCalledWith("sty_test0001", expect.objectContaining({ action: "resume", accept_metered_generation: true })));
  });

  it("blocks an uncertain submit until a read-only refresh reconciles it", async () => {
    const client = api(session()); vi.mocked(client.nextPair).mockRejectedValue(new Error("Connection lost")); mount(client);
    await screen.findByRole("button", { name: "Generate next two images" });
    fireEvent.click(screen.getByRole("checkbox"));
    fireEvent.click(screen.getByRole("button", { name: "Generate next two images" }));
    await screen.findByRole("alert");
    expect(screen.getByRole("button", { name: "Generate next two images" })).toBeDisabled();
    expect(client.nextPair).toHaveBeenCalledTimes(1);
    vi.mocked(client.getSession).mockResolvedValue(session("ready"));
    fireEvent.click(screen.getByRole("button", { name: "Refresh status" }));
    await screen.findByRole("radio", { name: "Left preference 5 stars" });
    expect(client.nextPair).toHaveBeenCalledTimes(1);
  });

  it("switches phase and applies weighted tags without generating", async () => {
    const client = api(session("rated")); const onUseTags = vi.fn(); mount(client, { onUseTags });
    fireEvent.click(await screen.findByRole("button", { name: /Next phase/ }));
    await waitFor(() => expect(client.setPhase).toHaveBeenCalledWith("sty_test0001", expect.objectContaining({ phase: "artists" })));
    fireEvent.click(screen.getByRole("button", { name: "Copy NAI tags" }));
    await waitFor(() => expect(navigator.clipboard.writeText).toHaveBeenCalledWith("1.2::artist:synthetic_alpha::"));
    fireEvent.click(screen.getByRole("button", { name: "Use in Create" }));
    expect(onUseTags).toHaveBeenCalledWith("1.2::artist:synthetic_alpha::"); expect(client.nextPair).not.toHaveBeenCalled();
  });

  it("rejects starting with a non-NAI model", async () => {
    const client = api(); mount(client, { draft: { ...draft, selection: { ...draft.selection!, providerFamily: "other" } } });
    await screen.findByText("Choose a NovelAI API model in Create.");
    expect(screen.getByRole("button", { name: "Create session" })).toBeDisabled();
    expect(client.createSession).not.toHaveBeenCalled();
  });

  it("closes with Escape while preserving pending work", async () => {
    const client = api(session("ready")); const onClose = vi.fn(); const view = mount(client, { onClose });
    await screen.findByRole("button", { name: "Save ratings" });
    fireEvent.keyDown(window, { key: "Escape" }); expect(onClose).toHaveBeenCalledTimes(1); view.unmount();
    mount(client); await screen.findByRole("button", { name: "Save ratings" });
    expect(client.nextPair).not.toHaveBeenCalled();
  });

  it("accepts only an explicitly supplied valid catalog", () => {
    expect(manualStyleCatalog("artist:a\nartist:a\nartist:b").candidates).toHaveLength(2);
    expect(() => manualStyleCatalog("artist:a")).toThrow();
    expect(() => parseStyleCatalog('{"candidates":[]}')).toThrow();
    const catalog = manualStyleCatalog("artist:a | one\nartist:b | two");
    expect(parseStyleCatalog(JSON.stringify(catalog))).toEqual(catalog);
  });
});

it("allows an explicit resume of an unsubmitted side while the accepted side is generating", async () => {
  const partial = session("generating");
  partial.current_pair = { ...partial.current_pair!, can_resume: true, left: { status: "queued", image_url: null }, right: { status: "planned", image_url: null } };
  const client = api(partial); mount(client);
  const resume = await screen.findByRole("button", { name: "Resume unsubmitted images" });
  expect(resume).toBeDisabled(); expect(client.nextPair).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("checkbox", { name: "Allow Anlas consumption for this pair if needed" }));
  expect(resume).toBeEnabled(); fireEvent.click(resume);
  await waitFor(() => expect(client.nextPair).toHaveBeenCalledWith("sty_test0001", expect.objectContaining({ action: "resume", accept_metered_generation: true })));
  expect(client.nextPair).toHaveBeenCalledTimes(1);
});

it("pins the verified Atlas import id and clears it when switching back to manual tags", async () => {
  const client = api();
  const catalog = manualStyleCatalog("artist:synthetic_a\nartist:synthetic_b");
  vi.mocked(client.startAtlasImport).mockResolvedValue({ import_id: "ati_test01", status: "completed", received_bytes: 50_000_000, total_bytes: 50_000_000, files: [] });
  vi.mocked(client.getAtlasCatalog).mockResolvedValue({ catalog, provenance: {} });
  mount(client);
  fireEvent.click(await screen.findByRole("button", { name: "Import public Booru Atlas data" }));
  await waitFor(() => expect(screen.getByRole("button", { name: "Create session" })).toBeEnabled());
  fireEvent.click(screen.getByRole("button", { name: "Create session" }));
  await waitFor(() => expect(client.createSession).toHaveBeenCalledWith(expect.objectContaining({ atlas_import_id: "ati_test01", catalog })));
  await screen.findByText("Compare your first two images");
  fireEvent.click(screen.getByRole("button", { name: "New" }));
  fireEvent.click(screen.getByRole("button", { name: "Remove import" }));
  fireEvent.change(screen.getByLabelText("Artist tags · one per line"), { target: { value: "artist:synthetic_c\nartist:synthetic_d" } });
  fireEvent.click(screen.getByRole("button", { name: "Create session" }));
  await waitFor(() => expect(client.createSession).toHaveBeenCalledTimes(2));
  expect(vi.mocked(client.createSession).mock.calls[1][0]).not.toHaveProperty("atlas_import_id");
  expect(client.nextPair).not.toHaveBeenCalled();
});

function batchSession(status: "ready" | "rated" | "failed" | "generating" = "ready"): StyleTuningSession {
  return { ...session(), algorithm: "hierarchical-gaussian-thompson.v1", profile: { name: "Garden profile", profile_id: "profile-garden", prompt_set_id: "garden" }, base_prompts: ["a quiet garden", "a bright studio"], manual_pool: [{ kind: "positive", tag: "soft colors", weight: 1 }], current_pair: null,
    current_batch: { batch_id: "batch_test", phase: "regions", status, can_resume: status === "failed", ratings: status === "rated" ? { slot_a: 5, slot_b: null, slot_c: 2 } : null, slots: ["a", "b", "c"].map(key => ({ slot_id: `slot_${key}`, status: status === "failed" && key === "b" ? "failed" : "succeeded", image_url: status === "failed" && key === "b" ? null : `/api/v1/assets/ast_${key}0000000/content`, rating: null, reveal: status === "rated" ? { positive_tags: `artist:synthetic_${key}`, negative_tags: "", seed: 12 } : null })) },
  };
}

describe("StyleTuningPanel batch exploration", () => {
  it("restores a blind batch without generating and records no-rating slots", async () => {
    const client = api(batchSession()); vi.mocked(client.ratePair).mockResolvedValue(batchSession("rated")); mount(client);
    await screen.findByRole("img", { name: "Image 1 comparison image" });
    expect(screen.queryByText(/synthetic_a/)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("radio", { name: "Image 1 preference 5 stars" }));
    fireEvent.click(screen.getByRole("radio", { name: "Image 3 preference 2 stars" }));
    fireEvent.click(screen.getByRole("button", { name: "Save ratings" }));
    await waitFor(() => expect(client.ratePair).toHaveBeenCalledWith("sty_test0001", expect.objectContaining({ batch_id: "batch_test", ratings: { slot_a: 5, slot_b: null, slot_c: 2 } })));
    expect(client.nextPair).not.toHaveBeenCalled();
    await screen.findAllByText("Rated tags");
  });

  it("uses batch keyboard shortcuts and Escape clears ratings while keeping the dialog open", async () => {
    const client = api(batchSession()); const onClose = vi.fn(); mount(client, { onClose });
    const first = await screen.findByRole("article", { name: "Image 1" });
    fireEvent.focus(first); fireEvent.keyDown(window, { key: "5" });
    expect(screen.getByRole("radio", { name: "Image 1 preference 5 stars" })).toBeChecked();
    fireEvent.keyDown(window, { key: "ArrowRight" }); fireEvent.keyDown(window, { key: "2" });
    expect(screen.getByRole("radio", { name: "Image 2 preference 2 stars" })).toBeChecked();
    fireEvent.keyDown(window, { key: "Backspace" });
    expect(screen.getByRole("radio", { name: "Image 2 preference 2 stars" })).not.toBeChecked();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.getByRole("radio", { name: "Image 1 preference 5 stars" })).not.toBeChecked(); expect(onClose).not.toHaveBeenCalled();
    fireEvent.keyDown(window, { key: "s" });
    await waitFor(() => expect(client.skipPair).toHaveBeenCalledWith("sty_test0001", expect.objectContaining({ batch_id: "batch_test" })));
    expect(client.nextPair).not.toHaveBeenCalled();
  });

  it("closes Style tuning Help on Escape without clearing the selected rating or parent dialog", async () => {
    const client = api(batchSession()); const onClose = vi.fn(); mount(client, { onClose });
    const rating = await screen.findByRole("radio", { name: "Image 1 preference 1 stars" });
    fireEvent.click(rating);
    expect(rating).toBeChecked();
    const helpTrigger = screen.getByRole("button", { name: "Style tuningの説明" });
    fireEvent.click(helpTrigger);
    expect(screen.getByRole("dialog", { name: "Style tuningの説明" })).toBeInTheDocument();
    fireEvent.keyDown(helpTrigger, { key: "Escape", code: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Style tuningの説明" })).not.toBeInTheDocument());
    expect(rating).toBeChecked();
    expect(onClose).not.toHaveBeenCalled();
  });

  it("preserves partial failure and submits completed image ratings with failed slots null", async () => {
    const client = api(batchSession("failed")); mount(client);
    await screen.findByText(/Partial results and failures are preserved/);
    expect(screen.getByRole("radio", { name: "Image 2 preference 5 stars" })).toBeDisabled();
    fireEvent.click(screen.getByRole("radio", { name: "Image 1 preference 4 stars" }));
    fireEvent.click(screen.getByRole("button", { name: "Save ratings" }));
    await waitFor(() => expect(client.ratePair).toHaveBeenCalledWith("sty_test0001", expect.objectContaining({ ratings: { slot_a: 4, slot_b: null, slot_c: null } })));
    expect(client.nextPair).not.toHaveBeenCalled();
  });

  it("binds batch size and fresh payment consent to one explicit generation", async () => {
    const initial = { ...batchSession(), current_batch: null };
    const client = api(initial); mount(client);
    await screen.findByRole("button", { name: "Generate this batch" });
    fireEvent.click(screen.getByRole("checkbox", { name: "Allow Anlas consumption for this batch if needed" }));
    fireEvent.click(screen.getByRole("button", { name: "Generate this batch" }));
    await waitFor(() => expect(client.nextPair).toHaveBeenCalledWith("sty_test0001", expect.objectContaining({ batch_size: 2, accept_metered_generation: true, action: "next" })));
    expect(client.nextPair).toHaveBeenCalledTimes(1);
  });

  it("supports explicit ten-image batches and clamps mix choices to at least two", async () => {
    const user = userEvent.setup(); const initial = { ...batchSession(), current_batch: null };
    const client = api(initial); vi.mocked(client.nextPair).mockResolvedValue({ ...initial, phase: "mix" }); mount(client);
    await user.click(await screen.findByRole("combobox", { name: "Batch size" }));
    await user.click(await screen.findByRole("option", { name: "10 images" }));
    await user.click(screen.getByRole("checkbox", { name: "Allow Anlas consumption for this batch if needed" }));
    await user.click(screen.getByRole("button", { name: "Generate this batch" }));
    await waitFor(() => expect(client.nextPair).toHaveBeenCalledWith("sty_test0001", expect.objectContaining({ batch_size: 10 })));
    await user.click(screen.getByRole("combobox", { name: "Batch size" }));
    expect(screen.queryByRole("option", { name: "1 images" })).not.toBeInTheDocument();
    expect(screen.getByRole("option", { name: "2 images" })).toBeInTheDocument();
  });

  it("waits for every accepted slot to finish before rating or skipping a partial failure", async () => {
    const initial = batchSession("failed"); initial.current_batch!.slots[2].status = "running";
    const client = api(initial); mount(client);
    await screen.findByText(/Partial results and failures are preserved/);
    expect(screen.getByRole("button", { name: "Save ratings" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Skip" })).toBeDisabled();
    expect(client.nextPair).not.toHaveBeenCalled();
  });

  it("forks edited conditions with structured manual candidates and no generation", async () => {
    const initial = batchSession("rated"); const client = api(initial); client.forkSession = vi.fn().mockResolvedValue({ ...initial, session_id: "sty_fork", current_batch: null, rated_count: 0, champion: null }); mount(client);
    fireEvent.click(await screen.findByRole("button", { name: "Edit conditions / fork" }));
    fireEvent.change(screen.getByLabelText("Profile name"), { target: { value: "Second profile" } });
    fireEvent.change(screen.getByLabelText("Base prompts · separate with a blank line"), { target: { value: "garden\n\nstudio" } });
    fireEvent.change(screen.getByLabelText("Phase 4 manual candidate pool"), { target: { value: "@ alpha = 0.7\n+ soft colors\n- lowres = 1.0" } });
    fireEvent.click(screen.getByRole("button", { name: "Create fork with edited conditions" }));
    await waitFor(() => expect(client.forkSession).toHaveBeenCalledWith("sty_test0001", expect.objectContaining({ profile: { name: "Second profile", prompt_set_id: "garden" }, base_prompts: ["garden", "studio"], algorithm: "hierarchical-gaussian-thompson.v1", manual_pool: [{ kind: "artist", tag: "artist:alpha", weight: .7, initial: true }, { kind: "positive", tag: "soft colors", weight: 1, initial: false }, { kind: "negative", tag: "lowres", weight: 1, initial: true }] })));
    expect(client.nextPair).not.toHaveBeenCalled();
  });

  it("displays uncertainty, distinct champions and profile presets, exporting only tags", async () => {
    const initial = { ...batchSession("rated"), rankings: [{ artist_id: "a", tag: "artist:alpha", evaluated: false, predicted_stars: 3.2, lower_stars: 1.2, upper_stars: 4.9 }], champions: { mix: { positive_tags: "artist:alpha", negative_tags: "" }, manual: { positive_tags: "soft colors", negative_tags: "lowres" } }, exports: { positive_tags: "soft colors", negative_tags: "lowres", tags: "soft colors" }, presets: [{ preset_id: "preset_a", name: "Soft", positive_tags: "soft colors", negative_tags: "lowres", phase: "manual" as const, source_revision: 3 }] };
    const client = api(initial); client.savePreset = vi.fn().mockResolvedValue(initial); const onUseTags = vi.fn(); mount(client, { onUseTags });
    await screen.findByText(/Unrated · Estimate ★3.20 · 95% 1.20–4.90/);
    expect(screen.getByText("Champions by phase")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Add preset to Create" }));
    expect(onUseTags).toHaveBeenCalledWith("soft colors", "lowres");
    fireEvent.change(screen.getByLabelText("Save preset as"), { target: { value: "Second" } }); fireEvent.click(screen.getByRole("button", { name: "Save tag preset" }));
    await waitFor(() => expect(client.savePreset).toHaveBeenCalledWith("sty_test0001", expect.objectContaining({ name: "Second" })));
    expect(client.nextPair).not.toHaveBeenCalled();
  });

  it("reloads profile history after a new revision using read-only requests", async () => {
    const client = api(batchSession());
    client.getHistory = vi.fn().mockResolvedValueOnce([{ phase: "regions", status: "rated", slots: [{ slot_id: "past", rating: 2, reveal: { positive_tags: "old history tag", negative_tags: "" } }] }]).mockResolvedValue([{ phase: "regions", status: "rated", slots: [{ slot_id: "latest", rating: 4, reveal: { positive_tags: "new history tag", negative_tags: "" } }] }]);
    vi.mocked(client.ratePair).mockResolvedValue({ ...batchSession("rated"), revision: 2 }); mount(client);
    fireEvent.click(await screen.findByText("Profile rating history"));
    await screen.findByText("Positive: old history tag");
    fireEvent.click(screen.getByRole("button", { name: "Save ratings" }));
    await screen.findByText("Positive: new history tag");
    expect(client.getHistory).toHaveBeenCalledTimes(2); expect(client.nextPair).not.toHaveBeenCalled();
  });

  it("validates safe manual syntax, inline and separate weights without duplicates", () => {
    expect(parseManualStylePool("@ artist:alpha = 0.7\n+ soft colors\n=1.2\n- lowres = 1.0")).toEqual([{ kind: "artist", tag: "artist:alpha", weight: .7, initial: true }, { kind: "positive", tag: "soft colors", weight: 1.2, initial: true }, { kind: "negative", tag: "lowres", weight: 1, initial: true }]);
    for (const value of ["@alpha\n@artist:alpha", "=0.7", "+foo,bar", "+foo::bar", "+foo = 0.15", "+foo = Infinity", "+foo\n=0x1"]) expect(() => parseManualStylePool(value)).toThrow();
    expect(parseManualStylePool("@first\n@second\n@third").map(row => ({ weight: row.weight, initial: row.initial }))).toEqual([{ weight: 1, initial: false }, { weight: 1, initial: false }, { weight: 1, initial: false }]);
    expect(() => parseManualStylePool("+soft_colors\n+Soft Colors")).toThrow();
  });

  it("does not export an earlier artist ranking as an unrated phase 4 champion", async () => {
    const initial: StyleTuningSession = { ...batchSession(), phase: "manual", current_batch: null, exports: null, champion: null, rankings: [{ artist_id: "a", tag: "artist:earlier", evaluated: true, mean_stars: 5 }] };
    const client = api(initial); mount(client);
    await screen.findByText("Garden profile");
    expect(screen.queryByRole("button", { name: "Use in Create" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Copy NAI tags" })).not.toBeInTheDocument();
  });

  it("exports a negative-only phase 4 champion without any base prompt", async () => {
    const initial: StyleTuningSession = { ...batchSession("rated"), phase: "manual", exports: { positive_tags: "", negative_tags: "lowres", tags: "" } };
    const client = api(initial); const onUseTags = vi.fn(); mount(client, { onUseTags });
    fireEvent.click(await screen.findByRole("button", { name: "Use in Create" }));
    expect(onUseTags).toHaveBeenCalledWith("", "lowres"); expect(client.nextPair).not.toHaveBeenCalled();
  });
});
