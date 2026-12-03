import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, expect, it, vi } from "vitest";
import App from "./App";
import { createSimulationAppProps } from "./test/createSimulationAppProps";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import type { StyleTuningApiClient, StyleTuningSession } from "./api/styleTuningTypes";

function client(): StyleTuningApiClient {
  const state: StyleTuningSession = { session_id: "sty_restore_test", title: "Saved study", revision: 1, requires_metered_confirmation: true, phase: "mix", rated_count: 1, image_model_selection_id: "ims_test0001", model_label: "NovelAI test", fixed_settings: { prompt: "garden", negative_prompt: "blur", generation_settings: { steps: 28 }, size_preset_id: "normal_square" }, catalog_summary: { artist_count: 2, region_count: 2 }, current_pair: null, can_undo: false, champion: { tags: "1.2::artist:synthetic_test::" }, rankings: [] };
  return {
    getWorkspaceCatalog: vi.fn(), startAtlasImport: vi.fn(), getAtlasImport: vi.fn(), cancelAtlasImport: vi.fn(), getAtlasCatalog: vi.fn(),
    listSessions: vi.fn().mockResolvedValue([state]), getSession: vi.fn().mockResolvedValue(state), createSession: vi.fn(), nextPair: vi.fn(), ratePair: vi.fn(), skipPair: vi.fn(), undo: vi.fn(), setPhase: vi.fn() };
}
beforeEach(() => { sessionStorage.clear(); window.history.replaceState({}, "", "/?studio=create&surface=image-generate"); });

it("opens from Create, closes with Escape, and restores focus without any generation", async () => {
  const user = userEvent.setup(); const api = client();
  const imageApi = createFakeImageGenerationApiClient(); const generate = vi.spyOn(imageApi, "createGeneration");
  render(<App {...createSimulationAppProps()} imageGenerationApiClient={imageApi} styleTuningApiClient={api} persistNavigation />);
  const trigger = await screen.findByRole("button", { name: /^(スタイル調整|Style tuning)$/ });
  const prompt = await screen.findByRole("textbox", { name: "Positive Prompt" });
  fireEvent.change(prompt, { target: { value: "user edited garden" } });
  await user.click(trigger);
  const dialog = await screen.findByRole("dialog", { name: /Style tuning/ });
  await within(dialog).findByText("NovelAI test");
  expect(new URL(window.location.href).searchParams.get("style_session")).toBe("sty_restore_test");
  await user.keyboard("{Escape}");
  await waitFor(() => expect(screen.queryByRole("dialog", { name: /Style tuning/ })).not.toBeInTheDocument());
  await waitFor(() => expect(document.activeElement).toBe(trigger));
  expect(api.nextPair).not.toHaveBeenCalled(); expect(generate).not.toHaveBeenCalled();
  expect(new URL(window.location.href).searchParams.has("style_session")).toBe(false);
});

it("restores the URL-selected session on reload and uses tags without generating", async () => {
  window.history.replaceState({}, "", "/?studio=create&surface=image-generate&style_session=sty_restore_test");
  const api = client(); const imageApi = createFakeImageGenerationApiClient(); const generate = vi.spyOn(imageApi, "createGeneration");
  render(<App {...createSimulationAppProps()} imageGenerationApiClient={imageApi} styleTuningApiClient={api} persistNavigation />);
  const dialog = await screen.findByRole("dialog", { name: /Style tuning/ });
  fireEvent.click(await within(dialog).findByRole("button", { name: "Createに使う" }));
  await waitFor(() => expect(screen.queryByRole("dialog", { name: /Style tuning/ })).not.toBeInTheDocument());
  expect(api.getSession).toHaveBeenCalledWith("sty_restore_test");
  expect(generate).not.toHaveBeenCalled(); expect(api.nextPair).not.toHaveBeenCalled();
  await waitFor(() => expect((screen.getByRole("textbox", { name: "Positive Prompt" }) as HTMLTextAreaElement).value).toContain("1.2::artist:synthetic_test::"));
});

it("appends exported tags to an already edited Create draft without replacing the composition", async () => {
  const user = userEvent.setup(); const api = client(); const imageApi = createFakeImageGenerationApiClient(); const generate = vi.spyOn(imageApi, "createGeneration");
  render(<App {...createSimulationAppProps()} imageGenerationApiClient={imageApi} styleTuningApiClient={api} />);
  const prompt = await screen.findByRole("textbox", { name: "Positive Prompt" });
  fireEvent.change(prompt, { target: { value: "user edited garden" } });
  await user.click(screen.getByRole("button", { name: /^(スタイル調整|Style tuning)$/ }));
  const dialog = await screen.findByRole("dialog", { name: /Style tuning/ });
  await user.click(await within(dialog).findByRole("button", { name: "Createに使う" }));
  await waitFor(() => expect(screen.getByRole("textbox", { name: "Positive Prompt" })).toHaveValue("user edited garden, 1.2::artist:synthetic_test::"));
  expect(generate).not.toHaveBeenCalled(); expect(api.nextPair).not.toHaveBeenCalled();
});
