import { describe, expect, it } from "vitest";
import type { VideoJob, VideoOutput } from "./api/videoTypes";
import { mergeVideoJobs, resolveVideoPlanId, sameVideoHistoryIdentity } from "./videoHistoryResolver";

function job({ id, planId, outputVersionId, runId, assetId, lineagePlanId = planId, omitLineage = false }: { id: string; planId?: string; outputVersionId?: string; runId?: string; assetId?: string; lineagePlanId?: string; omitLineage?: boolean }): VideoJob {
  const output: VideoOutput = {
    assetRoute: `/api/v1/assets/${assetId ?? "ast_missing"}/content`,
    label: id,
    assetId,
    outputVersionId,
    runId,
    ...(omitLineage ? {} : { lineage: { videoPlanId: lineagePlanId, sourceAssetIds: [], sourceOutputVersionIds: [] } }),
  };
  return { id, planId, status: "succeeded", progress: 100, label: id, createdAt: "2026-10-15T00:00:00Z", updatedAt: "2026-10-15T00:00:00Z", output };
}

function partialHistoryJobFor(value: VideoJob): VideoJob {
  return {
    ...value,
    output: {
      ...value.output!,
      posterTimestampMs: undefined,
      runId: undefined,
      assetId: undefined,
      manifestId: undefined,
      checksum: undefined,
      lineage: {
        ...value.output!.lineage!,
        videoApplicationId: undefined,
        sourceAssetIds: undefined,
        sourceOutputVersionIds: undefined,
        parentOutputVersionId: undefined,
      },
    } as unknown as VideoOutput,
  };
}

const dedupedAssetJobs = [
  job({ id: "vjob_base", planId: "vpl_base", outputVersionId: "outv_base", runId: "run_base", assetId: "ast_shared" }),
  job({ id: "vjob_post", planId: "vpl_post", outputVersionId: "outv_post", runId: "run_post", assetId: "ast_shared" }),
];

describe("video history plan resolver", () => {
  it.each([
    ["exact OutputVersion wins for a CAS duplicate", { outputVersionId: "outv_post", assetId: "ast_shared" }, dedupedAssetJobs, "vpl_post"],
    ["Run identity is an exact fallback when OutputVersion is unavailable", { runId: "run_base", assetId: "ast_shared" }, dedupedAssetJobs, "vpl_base"],
    ["a legacy asset-only row resolves one candidate", { assetId: "ast_shared" }, [dedupedAssetJobs[0]], "vpl_base"],
    ["an ambiguous legacy asset row fails closed", { assetId: "ast_shared" }, dedupedAssetJobs, undefined],
    ["a lineage/top-level plan conflict fails closed", { outputVersionId: "outv_conflict", assetId: "ast_conflict" }, [job({ id: "vjob_conflict", planId: "vpl_top", lineagePlanId: "vpl_lineage", outputVersionId: "outv_conflict", runId: "run_conflict", assetId: "ast_conflict" })], undefined],
    ["an identity contradiction fails closed", { outputVersionId: "outv_base", assetId: "ast_other" }, dedupedAssetJobs, undefined],
  ] as const)("%s", (_name, identity, jobs, expected) => {
    expect(resolveVideoPlanId(identity, jobs)).toBe(expected);
  });

  it.each([
    ["Core unknown row first", [job({ id: "run_ae2_same", outputVersionId: "outv_ae2_same", runId: "run_ae2_same", assetId: "ast_ae2_shared", omitLineage: true }), job({ id: "vjob_ae2_history", planId: "vpl_ae2_known", outputVersionId: "outv_ae2_same", runId: "run_ae2_same", assetId: "ast_ae2_shared" })]],
    ["dedicated known row first", [job({ id: "vjob_ae2_history", planId: "vpl_ae2_known", outputVersionId: "outv_ae2_same", runId: "run_ae2_same", assetId: "ast_ae2_shared" }), job({ id: "run_ae2_same", outputVersionId: "outv_ae2_same", runId: "run_ae2_same", assetId: "ast_ae2_shared", omitLineage: true })]],
  ] as const)("ignores a same OutputVersion/Run/Asset corroborating row with unknown plan in %s", (_name, jobs) => {
    expect(resolveVideoPlanId({ outputVersionId: "outv_ae2_same", runId: "run_ae2_same", assetId: "ast_ae2_shared" }, jobs)).toBe("vpl_ae2_known");
  });

  const assetOnlyKnown = job({ id: "vjob_asset_known", planId: "vpl_asset_known", outputVersionId: "outv_asset_known", runId: "run_asset_known", assetId: "ast_ae2_shared" });
  const assetOnlyUnknown = job({ id: "vjob_asset_unknown", outputVersionId: "outv_asset_unknown", runId: "run_asset_unknown", assetId: "ast_ae2_shared", omitLineage: true });
  it.each([
    ["known row first", [assetOnlyKnown, assetOnlyUnknown]],
    ["unknown sibling first", [assetOnlyUnknown, assetOnlyKnown]],
  ] as const)("keeps asset-only legacy resolution strict with a plan-unknown sibling in %s", (_name, jobs) => {
    expect(resolveVideoPlanId({ assetId: "ast_ae2_shared" }, jobs)).toBeUndefined();
  });

  it.each([
    ["all unknown", [job({ id: "run_ae2_unknown_a", outputVersionId: "outv_ae2_unknown", runId: "run_ae2_unknown", assetId: "ast_ae2_shared", omitLineage: true }), job({ id: "vjob_ae2_unknown_b", outputVersionId: "outv_ae2_unknown", runId: "run_ae2_unknown", assetId: "ast_ae2_shared", omitLineage: true })]],
    ["two known plans", [job({ id: "vjob_ae2_plan_a", planId: "vpl_ae2_a", outputVersionId: "outv_ae2_conflict", runId: "run_ae2_conflict", assetId: "ast_ae2_shared" }), job({ id: "vjob_ae2_plan_b", planId: "vpl_ae2_b", outputVersionId: "outv_ae2_conflict", runId: "run_ae2_conflict", assetId: "ast_ae2_shared" })]],
    ["explicit lineage/top-level conflict", [job({ id: "vjob_ae2_conflict", planId: "vpl_ae2_top", lineagePlanId: "vpl_ae2_lineage", outputVersionId: "outv_ae2_explicit_conflict", runId: "run_ae2_explicit_conflict", assetId: "ast_ae2_shared" }), job({ id: "vjob_ae2_known", planId: "vpl_ae2_known", outputVersionId: "outv_ae2_explicit_conflict", runId: "run_ae2_explicit_conflict", assetId: "ast_ae2_shared" })]],
  ] as const)("fails closed for %s", (_name, jobs) => {
    expect(resolveVideoPlanId({ outputVersionId: jobs[0].output?.outputVersionId, runId: jobs[0].output?.runId, assetId: jobs[0].output?.assetId }, jobs)).toBeUndefined();
  });

  it.each([
    ["unknown OutputVersion", { outputVersionId: "outv_unknown", assetId: "ast_shared" }],
    ["unknown Run", { runId: "run_unknown", assetId: "ast_shared" }],
    ["video job id used as Run", { runId: "vjob_base", assetId: "ast_shared" }],
  ] as const)("does not fall back to another Run for an %s", (_name, identity) => {
    expect(resolveVideoPlanId(identity, dedupedAssetJobs)).toBeUndefined();
  });
});

describe("video history identity deduplication", () => {
  it.each([
    ["same OutputVersion", { outputVersionId: "outv_same", runId: "run_a", assetId: "ast_shared" }, { outputVersionId: "outv_same", runId: "run_b", assetId: "ast_other" }, true],
    ["different OutputVersions sharing a CAS Asset", { outputVersionId: "outv_base", assetId: "ast_shared" }, { outputVersionId: "outv_post", assetId: "ast_shared" }, false],
    ["one OutputVersion with the same Run and Asset", { outputVersionId: "outv_new", runId: "run_shared", assetId: "ast_shared" }, { runId: "run_shared", assetId: "ast_shared" }, true],
    ["different OutputVersions with the same Run and Asset", { outputVersionId: "outv_base", runId: "run_shared", assetId: "ast_shared" }, { outputVersionId: "outv_post", runId: "run_shared", assetId: "ast_shared" }, false],
    ["same Run and Asset without OutputVersion", { runId: "run_legacy", assetId: "ast_shared" }, { runId: "run_legacy", assetId: "ast_shared" }, true],
    ["same Run with a different Asset", { runId: "run_legacy", assetId: "ast_base" }, { runId: "run_legacy", assetId: "ast_post" }, false],
    ["legacy rows sharing an Asset", { assetId: "ast_shared" }, { assetId: "ast_shared" }, true],
    ["legacy row against an identified row", { assetId: "ast_shared" }, { runId: "run_known", assetId: "ast_shared" }, false],
  ] as const)("uses the required identity strength for %s", (_name, left, right, expected) => {
    expect(sameVideoHistoryIdentity(left, right)).toBe(expected);
  });
});

describe("video history job merging", () => {
  const historySource = job({ id: "vjob_sparse_history", planId: "vpl_history", outputVersionId: "outv_history", runId: "run_history", assetId: "ast_history" });
  const historyJob: VideoJob = {
    ...historySource,
    output: {
      ...historySource.output!,
      posterTimestampMs: 1200,
      manifestId: "man_history",
      checksum: "sha_history",
      lineage: {
        ...historySource.output!.lineage!,
        videoApplicationId: "vapp_history",
        sourceAssetIds: ["ast_source"],
        sourceOutputVersionIds: ["outv_source"],
        parentOutputVersionId: "outv_parent",
      },
    },
  };
  const sparseCoreJob: VideoJob = {
    ...historyJob,
    status: "running",
    progress: 42,
    updatedAt: "2026-10-15T00:01:00Z",
    output: undefined,
  };
  const partialHistoryJob = partialHistoryJobFor(historyJob);

  it.each([
    ["history then sparse Core", [historyJob], [sparseCoreJob], "running", 42],
    ["sparse Core then history", [sparseCoreJob], [historyJob], "succeeded", 100],
  ] as const)("retains immutable output and lineage when %s arrives", (_name, current, incoming, expectedStatus, expectedProgress) => {
    const [merged] = mergeVideoJobs(current, incoming);
    expect(merged.status).toBe(expectedStatus);
    expect(merged.progress).toBe(expectedProgress);
    expect(merged.output).toEqual(historyJob.output);
    expect(merged.output?.lineage).toEqual(historyJob.output?.lineage);
  });

  it.each([
    ["history then sparse Core then partial History", [historyJob], [sparseCoreJob, partialHistoryJob]],
    ["sparse Core then partial History then full History", [sparseCoreJob], [partialHistoryJob, historyJob]],
  ] as const)("merges only defined nested fields when %s", (_name, current, incoming) => {
    const [merged] = mergeVideoJobs(current, incoming);
    expect(merged.output).toMatchObject({
      outputVersionId: "outv_history",
      runId: "run_history",
      assetId: "ast_history",
      manifestId: "man_history",
      checksum: "sha_history",
    });
    expect(merged.output?.lineage).toEqual(historyJob.output?.lineage);
  });

  const nullParentHistoryJob: VideoJob = {
    ...historyJob,
    output: {
      ...historyJob.output!,
      lineage: { ...historyJob.output!.lineage!, parentOutputVersionId: null },
    },
  };
  const nullPosterHistoryJob: VideoJob = {
    ...historyJob,
    output: { ...historyJob.output!, posterTimestampMs: null },
  };

  it.each([
    ["nullable lineage parent", historyJob, nullParentHistoryJob, "outv_parent", null, "parent"],
    ["nullable poster timestamp", historyJob, nullPosterHistoryJob, 1200, null, "poster"],
  ] as const)("keeps an existing immutable value when %s changes string/null in either arrival order", (_name, stringJob, nullJob, stringValue, nullValue, field) => {
    const read = (value: VideoJob) => field === "parent" ? value.output?.lineage?.parentOutputVersionId : value.output?.posterTimestampMs;
    const [stringFirst] = mergeVideoJobs([stringJob], [nullJob]);
    expect(read(stringFirst)).toBe(stringValue);
    const [nullFirst] = mergeVideoJobs([nullJob], [stringJob]);
    expect(read(nullFirst)).toBe(nullValue);
  });

  it.each([
    ["nullable lineage parent", nullParentHistoryJob, "parent"],
    ["nullable poster timestamp", nullPosterHistoryJob, "poster"],
  ] as const)("accepts a known null when both projections declare %s", (_name, nullJob, field) => {
    const [merged] = mergeVideoJobs([nullJob], [nullJob]);
    expect(field === "parent" ? merged.output?.lineage?.parentOutputVersionId : merged.output?.posterTimestampMs).toBeNull();
  });

  it("does not combine contradictory immutable output/run identities", () => {
    const conflicting: VideoJob = {
      ...historyJob,
      planId: "vpl_other",
      status: "output_pending",
      progress: 88,
      updatedAt: "2026-10-15T00:02:00Z",
      output: {
        ...historyJob.output!,
        assetRoute: "/api/v1/assets/ast_other/content",
        assetId: "ast_other",
        outputVersionId: "outv_history",
        runId: "run_other",
        lineage: { videoPlanId: "vpl_other", sourceAssetIds: [], sourceOutputVersionIds: [] },
      },
    };

    const [merged] = mergeVideoJobs([historyJob], [conflicting]);
    expect(merged.status).toBe("output_pending");
    expect(merged.progress).toBe(88);
    expect(merged.planId).toBe("vpl_history");
    expect(merged.output?.outputVersionId).toBe("outv_history");
    expect(merged.output?.runId).toBe("run_history");
    expect(merged.output?.assetId).toBe("ast_history");
    expect(merged.output?.lineage?.videoPlanId).toBe("vpl_history");
  });

  it("keeps exact plan resolution for sibling outputs sharing one Asset after a partial merge", () => {
    const base = job({ id: "vjob_shared_base", planId: "vpl_shared_base", outputVersionId: "outv_shared_base", runId: "run_shared_base", assetId: "ast_shared" });
    const sibling = job({ id: "vjob_shared_sibling", planId: "vpl_shared_sibling", outputVersionId: "outv_shared_sibling", runId: "run_shared_sibling", assetId: "ast_shared" });
    const [mergedBase] = mergeVideoJobs([base], [partialHistoryJobFor(base)]);
    const merged = mergeVideoJobs([mergedBase, sibling], []);

    expect(resolveVideoPlanId({ outputVersionId: "outv_shared_base", runId: "run_shared_base", assetId: "ast_shared" }, merged)).toBe("vpl_shared_base");
    expect(resolveVideoPlanId({ outputVersionId: "outv_shared_sibling", runId: "run_shared_sibling", assetId: "ast_shared" }, merged)).toBe("vpl_shared_sibling");
  });
});
