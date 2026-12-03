import { describe, expect, it, vi } from "vitest";
import { createFakeHandoffApiClient, createHttpHandoffApiClient, handoffDigest } from "./handoffClient";
import type { HandoffCommand, HandoffSource } from "./handoffTypes";

const source: HandoffSource = { sourceType: "output_version", sourceId: "outv_fixture_0001", checksum: "a".repeat(64), label: "Approved hero frame", role: "source", kind: "image" };
const scope = { workspaceId: "wsp_fixture_0001", projectId: "prj_fixture_0001", principalId: "prn_fixture_0001" };
function command(idempotencyKey = "handoff-fixture-0001"): HandoffCommand {
  const semantic = { source: source.checksum, keep: ["composition"], change: ["format"] };
  return { ...scope, commandId: "cmd_fixture_0001", commandType: "handoff", sourceRefs: [source], constraints: { keep: ["composition"], change: ["format"], weights: { preservation: .8 } }, idempotencyKey, returnMode: "json", schemaVersion: "1.0", inputChecksum: handoffDigest(semantic), status: "draft" };
}

describe("handoff API adapters", () => {
  it("fake client enforces preview, explicit receipt, return import, rollback, and restart", async () => {
    const api = createFakeHandoffApiClient({ sources: [source] });
    const preview = await api.preview({ scope, command: command() });
    expect(preview.redactedBundle.sourceLabels).toEqual([source.label]);
    const same = await api.preview({ scope, command: command() });
    expect(same.previewId).toBe(preview.previewId);
    const receipt = await api.confirm(preview);
    const bytes = new Uint8Array([1, 2, 3]);
    const file = { type: "image/png", size: bytes.byteLength, arrayBuffer: async () => bytes.buffer } as Blob;
    const imported = await api.uploadReturn({ receiptId: receipt.receiptId, file, idempotencyKey: "return-0001" });
    expect(imported).toMatchObject({ status: "imported", byteSize: 3 });
    const state = api.exportState?.();
    expect(state).toBeDefined();
    const restarted = createFakeHandoffApiClient({ sources: [source] });
    restarted.restoreState?.(state!);
    expect((await restarted.getReceipt?.(receipt.receiptId))?.status).toBe("confirmed");
    expect((await restarted.getImport?.(imported.importId))?.status).toBe("imported");
    const rollback = await restarted.rollback(receipt.receiptId);
    expect(rollback.status).toBe("rolled_back");
    expect((await restarted.rollback(receipt.receiptId)).receiptId).toBe(rollback.receiptId);
  });

  it("rejects conflicting idempotency and unsafe path/secret content", async () => {
    const api = createFakeHandoffApiClient({ sources: [source] });
    await api.preview({ scope, command: command("same-key") });
    await expect(api.preview({ scope, command: { ...command("same-key"), constraints: { keep: ["camera"], change: [], weights: {} } } })).rejects.toMatchObject({ status: 409 });
    await expect(api.preview({ scope, command: { ...command("unsafe-key"), sourceRefs: [{ ...source, label: "C:\\secret\\token.json" }] } })).rejects.toMatchObject({ status: 422 });
  });

  it("HTTP client sends canonical routes, immutable preview, and return bytes", async () => {
    const requests: Array<{ url: string; init?: RequestInit }> = [];
    const previewWire = {
      preview_id: "hpr_fixture_0001", command: { ...command(), command_id: "cmd_fixture_0001", workspace_id: scope.workspaceId, project_id: scope.projectId, principal_id: scope.principalId, command_type: "handoff", source_refs: [{ source_type: "output_version", source_ref_version_id: source.sourceId, checksum: source.checksum, role: "source" }], idempotency_key: command().idempotencyKey, return_mode: "json", schema_version: "1.0", input_checksum: command().inputChecksum }, command_digest: "b".repeat(64), source_checksums: [source.checksum], bundle: { command_type: "handoff", source_labels: [source.label], keep: ["composition"], change: ["format"], return_mode: "json" }, created_at: "2026-08-08T00:00:00Z",
    };
    const fetchImpl = vi.fn(async (url: string, init?: RequestInit) => {
      requests.push({ url, init });
      if (url.endsWith("/preview")) return new Response(JSON.stringify(previewWire), { status: 200, headers: { "Content-Type": "application/json" } });
      if (url.endsWith("/confirm")) return new Response(JSON.stringify({ receipt_id: "hrec_fixture_0001", command_id: "cmd_fixture_0001", ...scopeToWire(), action: "confirm", status: "confirmed", command_digest: "b".repeat(64), idempotency_key: command().idempotencyKey, source_checksums: [source.checksum], created_at: "2026-08-08T00:00:01Z" }), { status: 200, headers: { "Content-Type": "application/json" } });
      if (url.endsWith("/rollback")) return new Response(JSON.stringify({ receipt_id: "hrec_fixture_rollback", command_id: "cmd_fixture_0001", ...scopeToWire(), action: "rollback", status: "rolled_back", command_digest: "b".repeat(64), idempotency_key: "handoff-rollback-hrec_fixture_0001", source_checksums: [source.checksum], parent_receipt_id: "hrec_fixture_0001", created_at: "2026-08-08T00:00:03Z" }), { status: 200, headers: { "Content-Type": "application/json" } });
      return new Response(JSON.stringify({ import_id: "imp_fixture_0001", receipt_id: "hrec_fixture_0001", command_id: "cmd_fixture_0001", ...scopeToWire(), asset_id: "ast_fixture_0001", checksum: "c".repeat(64), mime_type: "image/png", byte_size: 3, status: "imported", created_at: "2026-08-08T00:00:02Z" }), { status: 201, headers: { "Content-Type": "application/json" } });
    });
    const api = createHttpHandoffApiClient({ baseUrl: "http://studio.test", fetchImpl: fetchImpl as typeof fetch, getToken: () => "memory-only-token" });
    const preview = await api.preview({ scope, command: command() });
    const receipt = await api.confirm(preview);
    const bytes = new Uint8Array([1, 2, 3]);
    await api.uploadReturn({ receiptId: receipt.receiptId, file: { type: "image/png", arrayBuffer: async () => bytes.buffer } as Blob });
    await api.rollback(receipt.receiptId);
    expect(requests.map((item) => item.url)).toEqual([
      "http://studio.test/api/v1/handoffs/preview",
      "http://studio.test/api/v1/handoffs/previews/hpr_fixture_0001/confirm",
      "http://studio.test/api/v1/handoffs/receipts/hrec_fixture_0001/return",
      "http://studio.test/api/v1/handoffs/receipts/hrec_fixture_0001/rollback",
    ]);
    const previewBody = JSON.parse(String(requests[0].init?.body));
    expect(previewBody.source_refs[0]).toEqual({ source_type: "output_version", source_ref_version_id: source.sourceId, checksum: source.checksum, role: "source" });
    const confirmBody = JSON.parse(String(requests[1].init?.body));
    expect(confirmBody.confirmed).toBe(true);
    expect(confirmBody.preview.command_digest).toBe("b".repeat(64));
    const uploadBody = JSON.parse(String(requests[2].init?.body));
    expect(uploadBody).toMatchObject({ mime_type: "image/png", content_base64: "AQID" });
    expect(JSON.parse(String(requests[3].init?.body))).toEqual({ receipt_id: "hrec_fixture_0001", idempotency_key: "handoff-rollback-hrec_fixture_0001" });
    const headers = requests[0].init?.headers as Headers;
    expect(headers.get("Authorization")).toBe("Bearer memory-only-token");
    expect(headers.get("x-workspace-id")).toBeNull();
  });

  it.each([401, 403, 422, 503])("maps HTTP %s to a safe error without server detail", async (status) => {
    const api = createHttpHandoffApiClient({ fetchImpl: vi.fn(async () => new Response(JSON.stringify({ detail: "C:\\secret\\token.json" }), { status })) as typeof fetch });
    await expect(api.preview({ scope, command: command() })).rejects.toEqual(expect.objectContaining({ status, message: expect.not.stringContaining("secret") }));
  });
});

function scopeToWire() {
  return { workspace_id: scope.workspaceId, project_id: scope.projectId, principal_id: scope.principalId };
}
