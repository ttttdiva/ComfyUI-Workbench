import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { CaseBundleWorkspace, parseCaseBundleDocument, serializeCaseBundleDocument } from "./CaseBundleWorkspace";
import { createFakeCaseApiClient } from "./api/caseClient";
import { StudioApiError } from "./api/client";
import type { CaseSourceRef } from "./api/caseTypes";

const scope = { workspaceId: "wsp_case_ui_raw", projectId: "prj_case_ui_raw", principalId: "prn_case_ui_raw" };
const sources: CaseSourceRef[] = [
  { sourceType: "asset", sourceId: "ast_case_ui_raw", checksum: "a".repeat(64), label: "Approved portrait", role: "primary", mediaType: "image/png", byteSize: 2048 },
  { sourceType: "output_version", sourceId: "outv_case_ui_raw", checksum: "b".repeat(64), label: "Final video", role: "result", mediaType: "video/mp4", byteSize: 4096 },
];

describe("CaseBundleWorkspace", () => {
  it("previews and explicitly confirms a redacted export", async () => {
    const user = userEvent.setup();
    const onBundleReady = vi.fn();
    let exportedBlob: Blob | undefined;
    const createObjectURL = vi.fn((blob: Blob) => { exportedBlob = blob; return "blob:case-export"; });
    const revokeObjectURL = vi.fn();
    Object.defineProperty(URL, "createObjectURL", { configurable: true, value: createObjectURL });
    Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: revokeObjectURL });
    const anchorClick = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
    render(<CaseBundleWorkspace apiClient={createFakeCaseApiClient({ sources })} scope={scope} sources={sources} onBundleReady={onBundleReady} />);
    expect(screen.getByRole("note")).toHaveTextContent(/Simulation/i);
    await user.click(screen.getByLabelText("Include Approved portrait"));
    await user.click(screen.getByRole("button", { name: "Preview export" }));
    expect(await screen.findByLabelText("Case export preview")).toHaveTextContent(/metadata only/i);
    const confirm = screen.getByRole("button", { name: "Confirm export" });
    expect(confirm).toBeDisabled();
    await user.click(screen.getByLabelText("I reviewed the export scope and policy."));
    await user.click(confirm);
    expect(await screen.findByText(/export confirmed|ケースのエクスポートを確定しました/i)).toBeInTheDocument();
    expect(onBundleReady).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("button", { name: "Download Case bundle" })).toBeInTheDocument();
    expect(anchorClick).toHaveBeenCalledTimes(1);
    await user.click(screen.getByRole("button", { name: "Download Case bundle" }));
    expect(anchorClick).toHaveBeenCalledTimes(2);
    expect(createObjectURL).toHaveBeenCalledTimes(2);
    expect(exportedBlob).toBeInstanceOf(Blob);
    const roundTripped = parseCaseBundleDocument(serializeCaseBundleDocument(onBundleReady.mock.calls[0][0]));
    expect(roundTripped.bundleDigest).toBeTruthy();
    expect(roundTripped.entries).toHaveLength(1);
    vi.restoreAllMocks();
  });

  it("previews scope remap, gates import confirmation, and rolls back", async () => {
    const user = userEvent.setup();
    const api = createFakeCaseApiClient({ sources });
    const bundle = await api.exportBundle({ scope: { ...scope, projectId: "prj_source_internal" }, sources: [sources[0]], policy: "metadata_only", idempotencyKey: "case-ui-import" });
    const onReceiptChange = vi.fn();
    render(<CaseBundleWorkspace apiClient={api} scope={scope} sources={sources} initialBundle={bundle} onReceiptChange={onReceiptChange} />);
    await user.click(screen.getByRole("tab", { name: "Import" }));
    await user.click(screen.getByRole("button", { name: "Preview remap" }));
    expect(await screen.findByLabelText("Case import preview")).toHaveTextContent(/current Studio workspace|現在のStudioワークスペース/i);
    const confirm = screen.getByRole("button", { name: "Confirm import" });
    expect(confirm).toBeDisabled();
    await user.click(screen.getByLabelText("I reviewed the remap and import limits."));
    await user.click(confirm);
    expect(await screen.findByLabelText("Case import receipt")).toHaveTextContent(/Confirmed.*1 record|確認済み.*1.*エントリ/i);
    await user.click(screen.getByRole("button", { name: "Rollback import" }));
    expect(await screen.findByLabelText("Case import receipt")).toHaveTextContent(/Rolled back|ロールバック済み/i);
    expect(onReceiptChange).toHaveBeenCalled();
  });

  it("rejects malformed, unsafe, and incomplete bundle documents", () => {
    expect(() => parseCaseBundleDocument("not-json")).toThrowError(StudioApiError);
    expect(() => parseCaseBundleDocument(JSON.stringify({ canonical_digest: "a".repeat(64), entries: [{ metadata: { secret: "api_key=private" } }] }))).toThrowError(StudioApiError);
    expect(() => parseCaseBundleDocument(JSON.stringify({ entries: [] }))).toThrowError(StudioApiError);
    const parsed = parseCaseBundleDocument(JSON.stringify({ schema_version: "1.0", compatibility: "generation-studio/case-bundle/1", bundle_id: "bun_file_internal", workspace_id: "wsp_file_internal", project_id: "prj_file_internal", policy: "metadata_only", idempotency_key: "file", entries: [{ entry_id: "cbe_file_internal", source_ref: { source_type: "asset", source_ref_version_id: "ast_file_internal", checksum: "a".repeat(64) }, metadata: { label: "Safe source" }, byte_size: 0 }], canonical_digest: "b".repeat(64), created_at: "2026-08-08T00:00:00Z" }));
    expect(parsed.entries[0].label).toBe("Safe source");
  });

  it("loads a local bundle without displaying its filename or transport payload", async () => {
    const user = userEvent.setup();
    render(<CaseBundleWorkspace apiClient={createFakeCaseApiClient({ sources })} scope={scope} sources={sources} />);
    await user.click(screen.getByRole("tab", { name: "Import" }));
    const document = JSON.stringify({ schema_version: "1.0", compatibility: "generation-studio/case-bundle/1", bundle_id: "bun_local_hidden", workspace_id: scope.workspaceId, project_id: scope.projectId, principal_id: scope.principalId, policy: "metadata_only", idempotency_key: "local-import", entries: [{ entry_id: "cbe_local_hidden", source_ref: { source_type: "asset", source_ref_version_id: sources[0].sourceId, checksum: sources[0].checksum, role: "primary" }, metadata: { label: "Local approved source" }, byte_size: null, content_base64: null }], created_at: "2026-08-08T00:00:00Z", expires_at: null, canonical_digest: "c".repeat(64) });
    const file = new File([document], "private-case-name.json", { type: "application/json" });
    Object.defineProperty(file, "text", { value: async () => document });
    await user.upload(screen.getByLabelText("Case bundle file"), file);
    await user.click(screen.getByRole("button", { name: "Load bundle safely" }));
    expect(await screen.findByText(/Bundle selected/i)).toBeInTheDocument();
    expect(screen.getByTestId("case-bundle-workspace")).not.toHaveTextContent("private-case-name.json");
    await user.click(screen.getByRole("button", { name: "Preview remap" }));
    expect(await screen.findByLabelText("Case import preview")).toHaveTextContent("Local approved source");
  });

  it("restores a receipt after restart and surfaces a safe API error", async () => {
    const api = createFakeCaseApiClient({ sources });
    const bundle = await api.exportBundle({ scope, sources: [sources[0]], policy: "metadata_only", idempotencyKey: "restart-bundle" });
    const preview = await api.previewImport({ scope, bundle });
    const receipt = await api.confirmImport(preview, "restart-confirm");
    const state = api.exportState?.();
    const restarted = createFakeCaseApiClient({ sources });
    restarted.restoreState?.(state!);
    const first = render(<CaseBundleWorkspace apiClient={restarted} scope={scope} sources={sources} initialReceiptId={receipt.receiptId} />);
    expect(await screen.findByText(/receipt restored|レシートを復元しました/i)).toBeInTheDocument();
    expect(screen.getByLabelText("Case import receipt")).toHaveTextContent(/Confirmed|確認済み/i);
    first.unmount();

    const unavailable = createFakeCaseApiClient({ sources });
    vi.spyOn(unavailable, "exportBundle").mockRejectedValue(new StudioApiError(503, "request_error", "C:\\private\\secret", true));
    render(<CaseBundleWorkspace apiClient={unavailable} scope={scope} sources={sources} />);
    const user = userEvent.setup();
    await user.click(screen.getByLabelText("Include Approved portrait"));
    await user.click(screen.getByRole("button", { name: "Preview export" }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/could not be completed|完了できませんでした/i));
    expect(screen.getByRole("alert")).not.toHaveTextContent(/private|secret/i);
  });

  it("restores an imported record from the authoritative API after restart", async () => {
    const api = createFakeCaseApiClient({ sources });
    const bundle = await api.exportBundle({ scope, sources: [sources[0]], policy: "metadata_only", idempotencyKey: "import-record-restart" });
    const preview = await api.previewImport({ scope, bundle });
    const receipt = await api.confirmImport(preview, "import-record-confirm");
    const restarted = createFakeCaseApiClient({ sources });
    restarted.restoreState?.(api.exportState!());
    render(<CaseBundleWorkspace apiClient={restarted} scope={scope} sources={sources} initialReceiptId={receipt.receiptId} initialImportId={receipt.importedRecordIds[0]} />);
    expect(await screen.findByText(/Imported Case record restored|インポート済みケースレコードを復元しました/i)).toBeInTheDocument();
    expect(screen.getByLabelText("Restored Case import")).toHaveTextContent(/Available in Library|ライブラリで利用可能/i);
    expect(screen.getByTestId("case-bundle-workspace")).not.toHaveTextContent(receipt.importedRecordIds[0]);
  });

  it("uses mobile-compatible semantic layout without exposing opaque identifiers", async () => {
    Object.defineProperty(window, "innerWidth", { configurable: true, value: 390 });
    const user = userEvent.setup();
    render(<CaseBundleWorkspace apiClient={createFakeCaseApiClient({ sources })} scope={scope} sources={sources} />);
    expect(screen.getByTestId("case-bundle-workspace")).toHaveAttribute("data-layout", "desktop-split-mobile-stack");
    await user.click(screen.getByLabelText("Include Approved portrait"));
    await user.click(screen.getByRole("button", { name: "Preview export" }));
    await screen.findByLabelText("Case export preview");
    const text = screen.getByTestId("case-bundle-workspace").textContent ?? "";
    expect(text).not.toMatch(/\b(?:wsp|prj|prn|ast|outv|bun|cbe|cip|crec|cimp)_[A-Za-z0-9_-]+/i);
    expect(text).not.toMatch(/[A-Za-z]:\\|api[_-]?key|\{\s*"/i);
  });

  it("keeps fake evidence disabled without the development flag", () => {
    render(<CaseBundleWorkspace scope={scope} sources={sources} />);
    expect(screen.queryByRole("note")).not.toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent(/unavailable|利用できません/i);
  });
});
