import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { HandoffDrawer } from "./HandoffDrawer";
import { StudioApiError } from "./api/client";
import { createFakeHandoffApiClient, handoffDigest } from "./api/handoffClient";
import type { HandoffCommand, HandoffSource } from "./api/handoffTypes";

const scope = { workspaceId: "wsp_ui_secret_0001", projectId: "prj_ui_secret_0001", principalId: "prn_ui_secret_0001" };
const sources: HandoffSource[] = [
  { sourceType: "output_version", sourceId: "outv_ui_raw_0001", checksum: "a".repeat(64), label: "Approved hero frame", role: "source", kind: "image" },
  { sourceType: "asset", sourceId: "ast_ui_raw_0002", checksum: "b".repeat(64), label: "Voice reference", role: "audio", kind: "audio" },
];

describe("HandoffDrawer", () => {
  it("gates confirmation behind a redacted preview and imports a manual return", async () => {
    const user = userEvent.setup();
    const onReceiptChange = vi.fn();
    render(<HandoffDrawer apiClient={createFakeHandoffApiClient({ sources })} scope={scope} sources={sources} onReceiptChange={onReceiptChange} />);
    expect(screen.getByRole("note")).toHaveTextContent(/シミュレーション/i);
    await user.click(screen.getByLabelText("Include Approved hero frame"));
    await user.click(screen.getByRole("button", { name: "Preview redacted handoff" }));
    expect(await screen.findByText("3. 秘匿化プレビュー")).toBeInTheDocument();
    const confirm = screen.getByRole("button", { name: "Confirm handoff" });
    expect(confirm).toBeDisabled();
    await user.click(screen.getByLabelText("I reviewed this redacted preview."));
    await user.click(confirm);
    expect(await screen.findByText(/引き継ぎを確定/i)).toBeInTheDocument();
    const file = new File([new Uint8Array([1, 2, 3])], "returned.png", { type: "image/png" });
    Object.defineProperty(file, "arrayBuffer", { value: async () => new Uint8Array([1, 2, 3]).buffer });
    await user.upload(screen.getByLabelText("Manual return file"), file);
    await user.click(screen.getByRole("button", { name: "Upload manual return" }));
    expect(await screen.findByText(/手動返却を共有ライブラリ/i)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Rollback receipt" }));
    expect(await screen.findByText(/ロールバックを記録/i)).toBeInTheDocument();
    expect(onReceiptChange).toHaveBeenCalled();
  });

  it("does not render opaque identifiers, paths, secrets, graphs, or JSON", async () => {
    const user = userEvent.setup();
    render(<HandoffDrawer apiClient={createFakeHandoffApiClient({ sources })} scope={scope} sources={sources} />);
    await user.click(screen.getByLabelText("Include Approved hero frame"));
    await user.click(screen.getByRole("button", { name: "Preview redacted handoff" }));
    await screen.findByText("3. 秘匿化プレビュー");
    const text = screen.getByTestId("handoff-drawer").textContent ?? "";
    expect(text).not.toMatch(/\b(?:wsp|prj|prn|ast|outv|hpr|hrec|cmd|imp)_[A-Za-z0-9_-]+/i);
    expect(text).not.toMatch(/[A-Za-z]:\\|api[_-]?key|raw workflow|\{\s*"/i);
    expect(text).toContain("Approved hero frame");
  });

  it("restores a receipt after restart and reports API errors safely", async () => {
    const api = createFakeHandoffApiClient({ sources });
    const semantic = { source: sources[0].checksum };
    const command: HandoffCommand = { ...scope, commandId: "cmd_restart_ui_0001", commandType: "handoff", sourceRefs: [sources[0]], constraints: { keep: [], change: [], weights: {} }, idempotencyKey: "restart-ui", returnMode: "json", inputChecksum: handoffDigest(semantic), status: "draft" };
    const preview = await api.preview({ scope, command });
    const receipt = await api.confirm(preview);
    const state = api.exportState?.();
    const restarted = createFakeHandoffApiClient({ sources });
    restarted.restoreState?.(state!);
    const view = render(<HandoffDrawer apiClient={restarted} scope={scope} sources={sources} initialReceiptId={receipt.receiptId} />);
    expect(await screen.findByText(/Studioから引き継ぎレシートを復元/i)).toBeInTheDocument();
    expect(screen.getByLabelText("Manual return file")).toBeInTheDocument();
    view.unmount();

    const denied = createFakeHandoffApiClient({ sources });
    vi.spyOn(denied, "preview").mockRejectedValue(new StudioApiError(403, "forbidden", "C:\\private\\secret"));
    render(<HandoffDrawer apiClient={denied} scope={scope} sources={sources} />);
    const user = userEvent.setup();
    await user.click(screen.getByLabelText("Include Approved hero frame"));
    await user.click(screen.getByRole("button", { name: "Preview redacted handoff" }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/このStudioセッションでは引き継きを利用できません/i));
    expect(screen.getByRole("alert")).not.toHaveTextContent(/private|secret/i);
  });

  it("restores the server-owned return import separately from its receipt", async () => {
    const api = createFakeHandoffApiClient({ sources });
    const command: HandoffCommand = { ...scope, commandId: "cmd_import_restart", commandType: "handoff", sourceRefs: [sources[0]], constraints: { keep: [], change: [], weights: {} }, idempotencyKey: "import-restart", returnMode: "json", inputChecksum: handoffDigest({ source: sources[0].checksum }), status: "draft" };
    const preview = await api.preview({ scope, command });
    const receipt = await api.confirm(preview);
    const returned = new Blob(["returned"], { type: "image/png" });
    Object.defineProperty(returned, "arrayBuffer", { value: async () => new TextEncoder().encode("returned").buffer });
    const imported = await api.uploadReturn({ receiptId: receipt.receiptId, file: returned, mimeType: "image/png" });
    const restarted = createFakeHandoffApiClient({ sources });
    restarted.restoreState?.(api.exportState!());
    render(<HandoffDrawer apiClient={restarted} scope={scope} sources={sources} initialReceiptId={receipt.receiptId} initialImportId={imported.importId} />);
    expect(await screen.findByText(/Studioから返却アセットを復元/i)).toBeInTheDocument();
    expect(screen.getByText(/インポート済み/)).toBeInTheDocument();
    expect(screen.getByTestId("handoff-drawer")).not.toHaveTextContent(imported.importId);
  });

  it("keeps simulation disabled by default", () => {
    render(<HandoffDrawer scope={scope} sources={sources} />);
    expect(screen.queryByRole("note")).not.toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent(/利用できません/i);
  });
});
