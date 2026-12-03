import { describe, expect, it, vi } from "vitest";
import { createFakeCaseApiClient, createHttpCaseApiClient } from "./caseClient";
import type { CaseSourceRef } from "./caseTypes";

const scope = { workspaceId: "wsp_case_fixture", projectId: "prj_case_fixture", principalId: "prn_case_fixture" };
const source: CaseSourceRef = { sourceType: "asset", sourceId: "ast_case_fixture", checksum: "a".repeat(64), label: "Approved portrait", role: "primary", mediaType: "image/png", byteSize: 3 };

describe("Case Bundle API adapters", () => {
  it("fake client covers export, remap preview, explicit import, rollback, and restart", async () => {
    const api = createFakeCaseApiClient({ sources: [source] });
    const bundle = await api.exportBundle({ scope, sources: [source], policy: "metadata_only", idempotencyKey: "case-export-0001" });
    expect(bundle).toMatchObject({ policy: "metadata_only", entries: [{ label: source.label, hasContent: false }] });
    expect((await api.exportBundle({ scope, sources: [source], policy: "metadata_only", idempotencyKey: "case-export-0001" })).bundleId).toBe(bundle.bundleId);
    const preview = await api.previewImport({ scope: { ...scope, projectId: "prj_case_target" }, bundle });
    expect(preview.entries).toHaveLength(1);
    expect(preview.remap.targetProjectId).toBe("prj_case_target");
    const receipt = await api.confirmImport(preview, "case-confirm-0001");
    expect(receipt).toMatchObject({ status: "confirmed", importedCount: 1 });
    const state = api.exportState?.();
    const restarted = createFakeCaseApiClient({ sources: [source] });
    restarted.restoreState?.(state!);
    expect((await restarted.getReceipt?.(receipt.receiptId))?.status).toBe("confirmed");
    const rollback = await restarted.rollback(receipt.receiptId);
    expect(rollback.status).toBe("rolled_back");
    expect((await restarted.rollback(receipt.receiptId)).receiptId).toBe(rollback.receiptId);
  });

  it("enforces limits and conflicting export idempotency", async () => {
    const second: CaseSourceRef = { ...source, sourceId: "ast_case_second", checksum: "b".repeat(64), label: "Second source" };
    const limited = createFakeCaseApiClient({ sources: [source, second], limits: { maxEntries: 1 } });
    await expect(limited.exportBundle({ scope, sources: [source, second], policy: "metadata_only", idempotencyKey: "too-many" })).rejects.toMatchObject({ status: 422 });
    const api = createFakeCaseApiClient({ sources: [source, second] });
    await api.exportBundle({ scope, sources: [source], policy: "metadata_only", idempotencyKey: "same-key" });
    await expect(api.exportBundle({ scope, sources: [second], policy: "metadata_only", idempotencyKey: "same-key" })).rejects.toMatchObject({ status: 409 });
  });

  it("HTTP adapter sends canonical full bundle and immutable preview bodies", async () => {
    const requests: Array<{ url: string; init?: RequestInit }> = [];
    const bundleWire = wireBundle();
    const previewWire = wirePreview();
    const fetchImpl = vi.fn(async (url: string, init?: RequestInit) => {
      requests.push({ url, init });
      if (url.endsWith("/cases/export")) return json(bundleWire, 200);
      if (url.endsWith("/cases/import/preview")) return json(previewWire, 200);
      if (url.endsWith("/rollback")) return json({ receipt_id: "crec_fixture_rollback", action: "rollback", status: "rolled_back", bundle_id: "bun_fixture_0001", bundle_digest: "d".repeat(64), operation_digest: "e".repeat(64), idempotency_key: "case-rollback-crec_fixture_0001", workspace_id: scope.workspaceId, project_id: scope.projectId, principal_id: scope.principalId, imported_record_ids: ["cimp_fixture_0001"], parent_receipt_id: "crec_fixture_0001", created_at: "2026-08-08T00:00:03Z" }, 200);
      return json({ receipt_id: "crec_fixture_0001", action: "confirm", status: "confirmed", bundle_id: "bun_fixture_0001", bundle_digest: "d".repeat(64), operation_digest: "e".repeat(64), idempotency_key: "confirm-0001", workspace_id: scope.workspaceId, project_id: scope.projectId, principal_id: scope.principalId, imported_record_ids: ["cimp_fixture_0001"], created_at: "2026-08-08T00:00:02Z" }, 201);
    });
    const api = createHttpCaseApiClient({ baseUrl: "http://studio.test", fetchImpl: fetchImpl as typeof fetch, getToken: () => "memory-token" });
    const bundle = await api.exportBundle({ scope, sources: [source], policy: "cas_bytes", idempotencyKey: "case-export-0001" });
    const preview = await api.previewImport({ scope, bundle });
    const receipt = await api.confirmImport(preview, "confirm-0001");
    await api.rollback(receipt.receiptId);
    expect(requests.map((item) => item.url)).toEqual([
      "http://studio.test/api/v1/cases/export",
      "http://studio.test/api/v1/cases/import/preview",
      "http://studio.test/api/v1/cases/import/previews/cip_fixture_0001/confirm",
      "http://studio.test/api/v1/cases/receipts/crec_fixture_0001/rollback",
    ]);
    const exportBody = JSON.parse(String(requests[0].init?.body));
    expect(exportBody.source_refs[0]).toEqual({ source_type: "asset", source_ref_version_id: source.sourceId, checksum: source.checksum, role: "primary" });
    const previewBody = JSON.parse(String(requests[1].init?.body));
    expect(previewBody.bundle.entries[0]).toMatchObject({ metadata: { label: source.label, approved: true }, content_base64: "AQID" });
    expect(previewBody.bundle.created_at).toBe("2026-08-08T00:00:00Z");
    const confirmBody = JSON.parse(String(requests[2].init?.body));
    expect(confirmBody.confirmed).toBe(true);
    expect(confirmBody.preview).toMatchObject({ target_workspace_id: scope.workspaceId, operation_digest: "e".repeat(64), created_at: "2026-08-08T00:00:01Z" });
    expect(confirmBody.preview.entries).toHaveLength(1);
    expect(JSON.parse(String(requests[3].init?.body))).toEqual({ receipt_id: "crec_fixture_0001", idempotency_key: "case-rollback-crec_fixture_0001" });
    const headers = requests[0].init?.headers as Headers;
    expect(headers.get("Authorization")).toBe("Bearer memory-token");
    expect(headers.get("x-project-id")).toBeNull();
  });

  it.each([401, 403, 422, 503])("maps HTTP %s to a safe error", async (status) => {
    const api = createHttpCaseApiClient({ fetchImpl: vi.fn(async () => new Response(JSON.stringify({ detail: "C:\\private\\secret" }), { status })) as typeof fetch });
    await expect(api.exportBundle({ scope, sources: [source], policy: "metadata_only", idempotencyKey: "case-error" })).rejects.toEqual(expect.objectContaining({ status, message: expect.not.stringContaining("private") }));
  });
});

function json(value: unknown, status = 200): Response { return new Response(JSON.stringify(value), { status, headers: { "Content-Type": "application/json" } }); }
function wireBundle() {
  return { schema_version: "1.0", compatibility: "generation-studio/case-bundle/1", bundle_id: "bun_fixture_0001", workspace_id: scope.workspaceId, project_id: scope.projectId, principal_id: scope.principalId, policy: "cas_bytes", idempotency_key: "case-export-0001", entries: [{ entry_id: "cbe_fixture_0001", source_ref: { source_type: "asset", source_ref_version_id: source.sourceId, checksum: source.checksum, role: "primary" }, metadata: { label: source.label, approved: true }, byte_size: 3, content_base64: "AQID" }], created_at: "2026-08-08T00:00:00Z", canonical_digest: "d".repeat(64) };
}
function wirePreview() {
  return { preview_id: "cip_fixture_0001", bundle_id: "bun_fixture_0001", bundle_digest: "d".repeat(64), operation_digest: "e".repeat(64), target_workspace_id: scope.workspaceId, target_project_id: scope.projectId, target_principal_id: scope.principalId, remap: { source_workspace_id: scope.workspaceId, source_project_id: scope.projectId, source_principal_id: scope.principalId, target_workspace_id: scope.workspaceId, target_project_id: scope.projectId, target_principal_id: scope.principalId, id_map: {} }, entries: [{ source_entry_id: "cbe_fixture_0001", source_ref: { source_type: "asset", source_ref_version_id: source.sourceId, checksum: source.checksum, role: "primary" }, metadata: { label: source.label, approved: true }, byte_size: 3, content_base64: "AQID", target_workspace_id: scope.workspaceId, target_project_id: scope.projectId }], created_at: "2026-08-08T00:00:01Z" };
}
