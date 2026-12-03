import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ImageGenerationComposer } from "./ImageGenerationComposer";
import { TRUSTED_IMAGE_HISTORY } from "./metadataRestore";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import type { ImageControlSpec } from "./api/imageGenerationTypes";
import type { CreationArtifact } from "./api/creationArtifactsClient";

const retired = "anima_lllite_inpaint_v2";
const current = "anima_kawai_inpaint_lllite";
const anytest = "anima_lllite_v1";
async function setupClient() {
  const api = createFakeImageGenerationApiClient();
  const catalog = await api.getImageGenerationCatalog!();
  const anima = catalog.selections.find(item => item.imageModelSelectionId === "ims_fake_anima")!;
  const controls: ImageControlSpec[] = [
    { id: "width", label: "Width", type: "number", defaultValue: 1024, min: 64, max: 2048 },
    { id: "height", label: "Height", type: "number", defaultValue: 1024, min: 64, max: 2048 },
    { id: "reference_patch_id", label: "Reference adapter", type: "select", defaultValue: current, options: [{ value: current, label: "Kawai inpaint" }, { value: anytest, label: "Anytest" }] },
  ];
  api.getImageGenerationCatalog = vi.fn(async () => ({ ...catalog, controls, selections: [{ ...anima, controls, defaults: { width: 1024, height: 1024, reference_patch_id: current } }] }));
  return api;
}

describe.each([false, true])("retired reference history mediaFirst=%s", (mediaFirst) => {
  it("keeps the old ID and blocks a new Run until an explicit adapter selection", async () => {
    const api = await setupClient();
    const create = vi.spyOn(api, "createGeneration");
    const consumed = vi.fn();
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    const metadata = Object.freeze({ prompt: "Reference history", reference_patch_id: retired, reference_patch_identity: { patch_id: current, sha256: "a".repeat(64), revision: "b".repeat(40) }, reference_patch_sha256: "a".repeat(64), referencePatchRevision: "b".repeat(40) });
    const props = { apiClient: api, assets: [], prompt: "Reference history", setPrompt: vi.fn(), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), mediaFirst, primaryGenerateRef, onMetadataRestoreConsumed: consumed };
    const view = render(<ImageGenerationComposer {...props} pendingMetadataRestore={metadata} />);
    await waitFor(() => expect(consumed).toHaveBeenCalledTimes(1));
    if (mediaFirst) fireEvent.click(screen.getByRole("tab", { name: "設定" }));
    const selector = screen.getByRole("combobox", { name: "Reference adapter" });
    if (mediaFirst) expect(selector).toHaveTextContent(retired);
    else expect(selector).toHaveValue(retired);
    expect(screen.getByRole("button", { name: /^Generate(?: preview)?$/ })).toBeDisabled();
    await act(async () => { await primaryGenerateRef.current?.(); });
    expect(create).not.toHaveBeenCalled();
    if (mediaFirst) {
      const user = userEvent.setup();
      await user.click(selector);
      expect(screen.getByRole("option", { name: `${retired} · Retired` })).toHaveAttribute("data-disabled");
      await user.click(screen.getByRole("option", { name: "Kawai inpaint" }));
    } else {
      expect(screen.getByRole("option", { name: `${retired} · Retired` })).toBeDisabled();
      fireEvent.change(selector, { target: { value: current } });
    }
    await waitFor(() => expect(screen.getByRole("button", { name: /^Generate(?: preview)?$/ })).toBeEnabled());
    await act(async () => { await primaryGenerateRef.current?.(); });
    await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
    expect(create.mock.calls[0][0].generationSettings).toMatchObject({ reference_patch_id: current });
    expect(create.mock.calls[0][0].generationSettings).not.toHaveProperty("reference_patch_identity");
    expect(create.mock.calls[0][0].generationSettings).not.toHaveProperty("reference_patch_sha256");
    expect(create.mock.calls[0][0].generationSettings).not.toHaveProperty("referencePatchRevision");
    view.rerender(<ImageGenerationComposer {...props} pendingMetadataRestore={{ ...metadata }} />);
    await waitFor(() => expect(consumed).toHaveBeenCalledTimes(2));
    expect(screen.getByRole("button", { name: /^Generate(?: preview)?$/ })).toBeDisabled();
    expect(metadata.reference_patch_id).toBe(retired);
  });
});

it("keeps Anytest independent and strips forged Project provenance without mutating saved settings", async () => {
  const api = await setupClient();
  const create = vi.spyOn(api, "createGeneration");
  const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
  const settings = Object.freeze({ image_model_selection_id: "ims_fake_anima", width: 1024, height: 1024, reference_patch_id: anytest, reference_patch_sha256: "a".repeat(64), referencePatchRevision: "b".repeat(40), referencePatchIdentity: "forged" });
  const artifact: CreationArtifact = { id: "pdr_reference", media: "image", label: "Reference", prompt: "Anytest prompt", status: "edited", revisionId: "prv_reference", revisionChecksum: "a".repeat(64), revision: 1, references: [], settings, outputIds: [], outputCount: 0, createdAt: "2026-10-09T00:00:00Z", updatedAt: "2026-10-09T00:00:00Z" };
  render(<ImageGenerationComposer apiClient={api} assets={[]} prompt="Anytest prompt" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} activeCreationArtifact={artifact} primaryGenerateRef={primaryGenerateRef} />);
  await waitFor(() => expect(screen.getByRole("combobox", { name: "Reference adapter" })).toHaveValue(anytest));
  await waitFor(() => expect(screen.getByRole("button", { name: /^Generate(?: preview)?$/ })).toBeEnabled());
  await act(async () => { await primaryGenerateRef.current?.(); });
  await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
  expect(create.mock.calls[0][0].generationSettings).toMatchObject({ reference_patch_id: anytest });
  for (const key of ["reference_patch_sha256", "referencePatchRevision", "referencePatchIdentity"]) expect(create.mock.calls[0][0].generationSettings).not.toHaveProperty(key);
  expect(settings.reference_patch_sha256).toBe("a".repeat(64));
});


it("blocks restored history when the asset checksum has changed", async () => {
  const api = await setupClient();
  const consumed = vi.fn();
  const metadata = { [TRUSTED_IMAGE_HISTORY]: true, prompt: "History", input_asset_ids: ["ast_history"], attachment_roles: { ast_history: "reference" }, input_asset_checksums: { ast_history: "a".repeat(64) } };
  render(<ImageGenerationComposer apiClient={api} assets={[{ assetId: "ast_history", label: "History image", mediaType: "picture", mimeType: "image/png", state: "ready", checksum: "b".repeat(64), contentUrl: "/api/v1/assets/ast_history/content" }]} prompt="History" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} pendingMetadataRestore={metadata} onMetadataRestoreConsumed={consumed} />);
  await waitFor(() => expect(consumed).toHaveBeenCalled());
  await waitFor(() => expect(screen.getByText(/checksum/)).toBeInTheDocument());
  expect(screen.getByRole("button", { name: /^Generate(?: preview)?$/ })).toBeDisabled();
});


it("keeps both role inputs visible and blocks generation when switching to legacy mode", async () => {
  const api = createFakeImageGenerationApiClient();
  const catalog = await api.getImageGenerationCatalog!();
  const anima = catalog.selections.find((item) => item.imageModelSelectionId === "ims_fake_anima")!;
  const controls: ImageControlSpec[] = [{ id: "reference_mode", label: "Reference mode", type: "select", defaultValue: "none", options: [{ value: "none", label: "None" }, { value: "anima_role_ref_kv_v2", label: "Role v2" }, { value: "anima_role_ref_kv_v3", label: "Role v3" }, { value: "anima_role_ref_kv_sdpose", label: "SDPose" }] }];
  api.getImageGenerationCatalog = vi.fn(async () => ({ ...catalog, controls, selections: [{ ...anima, controls, defaults: { reference_mode: "none" }, maxInputAssets: 2, maxReferenceAssets: 2, supportedAttachmentRoles: ["reference", "pose_structure"] }] }));
  const assets = ["character", "pose"].map((name) => ({ assetId: `ast_${name}`, label: name, mediaType: "picture" as const, mimeType: "image/png", state: "ready" as const, checksum: "a".repeat(64), contentUrl: `/api/v1/assets/ast_${name}/content` }));
  render(<ImageGenerationComposer apiClient={api} assets={assets} prompt="History" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} />);
  const mode = await screen.findByRole("combobox", { name: "Reference mode" });
  fireEvent.click(screen.getByRole("button", { name: "Select reference character" }));
  expect(screen.getByRole("button", { name: "Select reference pose" })).toBeDisabled();
  fireEvent.change(mode, { target: { value: "anima_role_ref_kv_v2" } });
  expect(screen.getByRole("button", { name: "Select reference pose" })).toBeDisabled();
  fireEvent.change(mode, { target: { value: "anima_role_ref_kv_v3" } });
  expect(screen.getByRole("button", { name: "Select reference pose" })).toBeEnabled();
  fireEvent.click(screen.getByRole("button", { name: "Select reference pose" }));
  fireEvent.change(screen.getByRole("combobox", { name: "Image role for pose" }), { target: { value: "pose_structure" } });
  fireEvent.change(mode, { target: { value: "none" } });
  expect(screen.getByRole("button", { name: "Clear selected reference character" })).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Clear selected reference pose" })).toBeInTheDocument();
  expect(screen.getByRole("button", { name: /^Generate(?: preview)?$/ })).toBeDisabled();
});


it("does not bind asset IDs from untrusted image metadata", async () => {
  const api = await setupClient();
  const consumed = vi.fn();
  const metadata = { prompt: "History", input_asset_ids: ["ast_untrusted"], attachment_roles: { ast_untrusted: "reference" }, input_asset_checksums: { ast_untrusted: "a".repeat(64) } };
  render(<ImageGenerationComposer apiClient={api} assets={[{ assetId: "ast_untrusted", label: "Untrusted", mediaType: "picture", mimeType: "image/png", state: "ready", checksum: "a".repeat(64), contentUrl: "/api/v1/assets/ast_untrusted/content" }]} prompt="History" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} pendingMetadataRestore={metadata} onMetadataRestoreConsumed={consumed} />);
  await waitFor(() => expect(consumed).toHaveBeenCalled());
  expect(screen.queryByRole("button", { name: "Clear selected reference Untrusted" })).not.toBeInTheDocument();
});
