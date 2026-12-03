import { describe, expect, it, vi } from "vitest";
import { createHttpVideoApiClient } from "./videoClient";

const run = "run_public01";
const final = { run_id: run, asset_id: "ast_final01", output_version_id: "outv_final01", content_url: "/api/v1/assets/ast_final01/content", checksum: "a".repeat(64), mime_type: "video/mp4", immutable: true };
const preview = { run_id: run, asset_id: "ast_preview01", output_version_id: "outv_preview01", content_url: "/api/v1/assets/ast_preview01/content", checksum: "b".repeat(64), mime_type: "video/mp4", immutable: true, role: "video_preview" };
async function mapped(outputs: unknown[], runId = run) {
  const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ video_job_id: "vjob_public01", run_id: runId, status: "succeeded", outputs }), { status: 200 }));
  return createHttpVideoApiClient({ fetchImpl }).getJob("vjob_public01");
}

describe("same-Run video preview metadata", () => {
  it("keeps final primary and accepts one explicit same-Run immutable preview", async () => {
    const job = await mapped([final, preview]);
    expect(job.output?.assetId).toBe("ast_final01");
    expect(job.previewOutput?.assetRoute).toBe("/api/v1/assets/ast_preview01/content");
  });
  it.each([
    [final], [final, { ...preview, role: undefined }], [final, { ...preview, run_id: "run_other01" }],
    [final, { ...preview, immutable: false }], [final, { ...preview, content_url: "/api/v1/assets/ast_other01/content" }],
    [final, { ...preview, checksum: "bad" }], [final, { ...preview, checksum: final.checksum }],
    [final, { ...preview, output_version_id: "outv_final01" }],
    [final, preview, { ...preview, asset_id: "ast_other01" }],
  ])("fails closed for missing, unsafe, ambiguous or foreign preview: %j", async (...outputs) => {
    const job = await mapped(outputs);
    expect(job.output?.assetId).toBe("ast_final01");
    expect(job.previewOutput).toBeUndefined();
  });
  it("never treats a preview-first payload as the final output", async () => {
    const job = await mapped([preview, final]);
    expect(job.output).toBeUndefined();
    expect(job.previewOutput).toBeUndefined();
  });
  it("rejects top-level Run mismatch", async () => {
    expect((await mapped([final, preview], "run_other01")).previewOutput).toBeUndefined();
  });
});

it("resolves a preview only through matching scoped Run and VideoJob identities", async () => {
  const scopedFinal = { ...final, manifest_id: "man_dgFWllQ41Kv5ZwRARVfOesPD", workspace_id: "wsp_one", project_id: "prj_one" };
  const scopedPreview = { ...preview, manifest_id: "man_dgFWllQ41Kv5ZwRARVfOesPD", workspace_id: "wsp_one", project_id: "prj_one" };
  const runDto = { job_id: run, video_job_id: "vjob_public01", workspace_id: "wsp_one", project_id: "prj_one", status: "succeeded", purpose: "video_prompt", output_kind: "video", output_asset_ids: [final.asset_id, preview.asset_id], output_asset_urls: [final.content_url, preview.content_url], output_version_ids: [final.output_version_id] };
  const videoDto = { video_job_id: "vjob_public01", run_id: run, workspace_id: "wsp_one", project_id: "prj_one", status: "succeeded", outputs: [scopedFinal, scopedPreview] as Array<Record<string, unknown>> };
  const fetchImpl = vi.fn<typeof fetch>(async (url) => new Response(JSON.stringify(String(url).includes("/video/jobs/") ? videoDto : runDto), { status: 200 }));
  const client = createHttpVideoApiClient({ fetchImpl, workspaceId: "wsp_one", projectId: "prj_one" });
  const identity = { runId: run, outputVersionId: final.output_version_id, assetId: final.asset_id, checksum: final.checksum };
  expect((await client.getRelatedPreview!(identity))?.assetId).toBe(preview.asset_id);
  expect(fetchImpl).toHaveBeenCalledTimes(2);
  videoDto.outputs = [{ ...scopedFinal, manifest_id: "mft_wrong" }, { ...scopedPreview, manifest_id: "mft_wrong" }];
  expect(await client.getRelatedPreview!(identity)).toBeUndefined();
  videoDto.outputs = [scopedFinal, scopedPreview];
  runDto.project_id = "prj_other";
  expect(await client.getRelatedPreview!(identity)).toBeUndefined();
  runDto.project_id = "prj_one"; videoDto.outputs[1] = { ...scopedPreview, manifest_id: "man_other" };
  expect(await client.getRelatedPreview!(identity)).toBeUndefined();
  videoDto.outputs[1] = { ...scopedPreview, run_id: "run_other" };
  expect(await client.getRelatedPreview!(identity)).toBeUndefined();
  videoDto.outputs[1] = { ...scopedPreview, project_id: "prj_other" };
  expect(await client.getRelatedPreview!(identity)).toBeUndefined();
  videoDto.outputs[1] = { ...scopedPreview, immutable: false };
  expect(await client.getRelatedPreview!(identity)).toBeUndefined();
  videoDto.outputs[1] = { ...scopedPreview, role: "other" };
  expect(await client.getRelatedPreview!(identity)).toBeUndefined();
  videoDto.outputs[1] = scopedPreview; videoDto.project_id = "prj_other";
  expect(await client.getRelatedPreview!(identity)).toBeUndefined();
  videoDto.project_id = "prj_one"; runDto.output_asset_urls[1] = "/api/v1/assets/ast_foreign/content";
  expect(await client.getRelatedPreview!(identity)).toBeUndefined();
  runDto.output_asset_urls[1] = preview.content_url; runDto.output_asset_ids = [final.asset_id]; runDto.output_asset_urls = [final.content_url];
  expect(await client.getRelatedPreview!(identity)).toBeUndefined();
  runDto.output_asset_ids = [final.asset_id, preview.asset_id]; runDto.output_asset_urls = [final.content_url, preview.content_url];
  expect(await client.getRelatedPreview!({ ...identity, checksum: "c".repeat(64) })).toBeUndefined();
  runDto.video_job_id = "vjob_foreign";
  expect(await client.getRelatedPreview!(identity)).toBeUndefined();
});
