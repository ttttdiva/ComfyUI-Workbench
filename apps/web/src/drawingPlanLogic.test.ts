import { describe, expect, it } from "vitest";
import {
  adoptionSummary,
  buildManuscriptSourceDocument,
  codePointLength,
  computeManuscriptSnapshotSha256,
  createDrawingPlanApproval,
  createEmptyDrawingPlan,
  drawingPlanPageItemsToEnsure,
  durableExecutionRecordKey,
  executionScopeEquals,
  executeRequestFingerprint,
  executeResultNotice,
  findDurableExecutionEntry,
  hasUnsavedPlanChanges,
  isApprovalStale,
  loadDurableExecutionEntries,
  manuscriptCoverage,
  parseDurableExecutionRecord,
  preparePinsMatch,
  removeDurableExecutionEntry,
  saveDurableExecutionEntries,
  serializeDurableExecutionRecord,
  sliceSourceRange,
  upsertDurableExecutionEntry,
  validateAdaptationDecisions,
  validateSourceRanges,
  type DurableExecutionEntry,
  type DrawingPlanApproval,
} from "./drawingPlanLogic";
import type { DrawingPlan, ManuscriptSourceDocument } from "./api/drawingPlanTypes";

// jsdom に Web Crypto subtle が無い環境向けの保険 (Node の実装を使う)。
if (typeof crypto === "undefined" || !crypto.subtle) {
  const { webcrypto } = await import("node:crypto");
  Object.defineProperty(globalThis, "crypto", { value: webcrypto, configurable: true });
}

const TEXT_A = "朝日が昇る。\n「行こう」と旅人は言った。";
const SHA_A = "f9e1702669f2f0a8a7c168cd69fba92a04bead58391a70a87c65ec288de49f68";
const TEXT_B = "海\r\n\u{1F600}\u304B\u3099";
const SHA_B = "8ad6313aea00d9cca58d38c80aae5e80f9c3398848c414584ffb02d889e6d384";

describe("buildManuscriptSourceDocument", () => {
  it("computes the UTF-8 SHA-256 of the unmodified body (Japanese text)", async () => {
    const document = await buildManuscriptSourceDocument({ workId: "w1", episodeId: "a", text: TEXT_A });
    expect(document.schema).toBe("manuscript_source.v1");
    expect(document.passages).toHaveLength(1);
    expect(document.passages[0].text).toBe(TEXT_A);
    expect(document.passages[0].text_sha256).toBe(SHA_A);
    expect(document.passages[0].body_available).toBe(true);
    // snapshot_sha256 は本文の SHA ではなく、作品・章・版を含む
    // snapshot 全体の canonical SHA (Python 正本と同じ計算)。
    expect(document.snapshot_sha256).toBe("5ec1aeac6f9b256a9641f4e1915bd75bab35759be6850515d538d0386ecae975");
    expect(document.snapshot_sha256).not.toBe(SHA_A);
  });

  it("matches the cross-language golden snapshot SHA (Japanese / CRLF / emoji / combining)", async () => {
    const { createHash } = await import("node:crypto");
    const hasher = async (text: string) => createHash("sha256").update(text, "utf8").digest("hex");
    const bodyA = "朝日が昇る。\n「行こう」と旅人は言った。\n彼は歩き出した。\r\nA\u030aと\ud83c\udf38\ud83c\udf0a。\n末尾 ";
    const snapshotSha = await computeManuscriptSnapshotSha256(
      {
        work: { id: "w1", title: "契約照合" },
        episodes: [
          { id: "a", title: "出発", body: bodyA, body_etag: "etag-a", current_rev_no: 3 },
          { id: "b", title: "海", body: "海が広がっていた。波の音だけが聞こえた。", body_etag: "etag-b", current_rev_no: 1 },
        ],
        characters: [],
      },
      hasher,
    );
    expect(snapshotSha).toBe("972f304cee2602741d4f84b8b6ed6d1cdf440429e1c980535aebdcb8b4b02517");
  });

  it("gives different snapshot SHAs to the same body under a different work / episode / revision", async () => {
    const one = await buildManuscriptSourceDocument({ workId: "work_1", episodeId: "episode_1", text: "synthetic same text", currentRevNo: 1 });
    const two = await buildManuscriptSourceDocument({ workId: "work_2", episodeId: "episode_2", text: "synthetic same text", currentRevNo: 2 });
    expect(one.passages[0].text_sha256).toBe(two.passages[0].text_sha256);
    expect(one.snapshot_sha256).not.toBe(two.snapshot_sha256);
  });

  it("keeps CRLF, emoji and combining characters intact and hashes them as-is", async () => {
    const document = await buildManuscriptSourceDocument({ workId: "w1", episodeId: "b", text: TEXT_B });
    expect(document.passages[0].text).toBe(TEXT_B);
    expect(document.passages[0].text_sha256).toBe(SHA_B);
  });

  it("marks an empty body as unavailable instead of inventing content", async () => {
    const document = await buildManuscriptSourceDocument({ workId: "w1", episodeId: "c", text: "" });
    expect(document.passages[0].body_available).toBe(false);
  });
});

describe("codePointLength / sliceSourceRange", () => {
  it("counts surrogate pairs as one code point", () => {
    expect(codePointLength(TEXT_B)).toBe(6);
    expect(codePointLength(TEXT_A)).toBe(20);
  });

  it("slices by code points, not UTF-16 units", async () => {
    const document = await buildManuscriptSourceDocument({ workId: "w1", episodeId: "b", text: TEXT_B });
    expect(sliceSourceRange(document, { episode_id: "b", start: 3, end: 4, text_sha256: SHA_B })).toBe("\u{1F600}");
    expect(sliceSourceRange(document, { episode_id: "missing", start: 0, end: 1, text_sha256: SHA_B })).toBe("");
  });
});

describe("validateSourceRanges", () => {
  const document: ManuscriptSourceDocument = {
    schema: "manuscript_source.v1",
    work_id: "w1",
    snapshot_sha256: SHA_A,
    passages: [{ episode_id: "a", text: TEXT_A, text_sha256: SHA_A, body_available: true }],
  };

  it("accepts a full range pinned to the current SHA", () => {
    const result = validateSourceRanges(document, [{ episode_id: "a", start: 0, end: 20, text_sha256: SHA_A }]);
    expect(result.valid).toBe(true);
    expect(result.issues).toHaveLength(0);
  });

  it("rejects empty ranges, unknown episodes, stale SHA and out-of-bounds ranges", () => {
    expect(validateSourceRanges(document, []).valid).toBe(false);
    expect(validateSourceRanges(document, [{ episode_id: "x", start: 0, end: 1, text_sha256: SHA_A }]).issues[0].code).toBe(
      "source_range_unknown_episode",
    );
    expect(validateSourceRanges(document, [{ episode_id: "a", start: 0, end: 1, text_sha256: "0".repeat(64) }]).issues[0].code).toBe(
      "source_range_sha_mismatch",
    );
    expect(validateSourceRanges(document, [{ episode_id: "a", start: 0, end: 21, text_sha256: SHA_A }]).issues[0].code).toBe(
      "source_range_out_of_bounds",
    );
    expect(validateSourceRanges(document, [{ episode_id: "a", start: 5, end: 5, text_sha256: SHA_A }]).valid).toBe(false);
  });
});

describe("manuscriptCoverage", () => {
  it("reports selected, unprocessed and overlapping characters per episode", async () => {
    const document = await buildManuscriptSourceDocument({ workId: "w1", episodeId: "a", text: TEXT_A });
    const coverage = manuscriptCoverage(document, [
      { episode_id: "a", start: 0, end: 10, text_sha256: SHA_A },
      { episode_id: "a", start: 5, end: 12, text_sha256: SHA_A },
    ]);
    expect(coverage).toEqual([{ episode_id: "a", total_chars: 20, selected_chars: 12, unprocessed_chars: 8, overlap_chars: 5 }]);
  });
});

describe("plan draft helpers", () => {
  it("creates an empty plan with faithful / page_direct / manga defaults", () => {
    const plan = createEmptyDrawingPlan();
    expect(plan.schema).toBe("drawing_plan.v1");
    expect(plan.mode).toBe("manga");
    expect(plan.render_method).toBe("page_direct");
    expect(plan.dialogue_policy).toBe("faithful");
    expect(plan.pages).toEqual([]);
  });

  it("requires reasons for shorten/merge/omit/addition decisions only", () => {
    const plan: DrawingPlan = {
      ...createEmptyDrawingPlan(),
      adaptation_decisions: [
        { id: "ad1", action: "omit", source_ranges: [], utterance_ids: [], target_ids: [] },
        { id: "ad2", action: "preserve", source_ranges: [], utterance_ids: [], target_ids: [] },
        { id: "ad3", action: "shorten", source_ranges: [], utterance_ids: [], target_ids: [], reason: "紙幅" },
      ],
    };
    const issues = validateAdaptationDecisions(plan);
    expect(issues.map((issue) => issue.id)).toEqual(["ad1"]);
  });

  it("detects unsaved changes against the saved snapshot", () => {
    const saved = createEmptyDrawingPlan({ planId: "dp1" });
    expect(hasUnsavedPlanChanges(undefined, saved)).toBe(true);
    expect(hasUnsavedPlanChanges(saved, { ...saved })).toBe(false);
    expect(hasUnsavedPlanChanges(saved, { ...saved, title: "変更" })).toBe(true);
  });
});

describe("isApprovalStale", () => {
  const plan: DrawingPlan = { ...createEmptyDrawingPlan({ planId: "dp1" }), revision: 2, sha256: "abc123" };
  const approval: DrawingPlanApproval = createDrawingPlanApproval({
    planRevision: 2,
    planSha256: "abc123",
    sequenceRevision: 5,
    pageIds: ["pg1", "pg2"],
    imageModelSelectionId: "sel-1",
    renderMethod: "page_direct",
    confirmedAt: "2026-11-07T00:00:00Z",
  });
  const selection = { pageIds: ["pg2", "pg1"], imageModelSelectionId: "sel-1" };

  it("is fresh only when plan SHA, plan revision and sequence revision all match", () => {
    expect(isApprovalStale(approval, plan, 5)).toBe(false);
    expect(isApprovalStale(undefined, plan, 5)).toBe(true);
    expect(isApprovalStale(approval, { ...plan, sha256: "different" }, 5)).toBe(true);
    expect(isApprovalStale(approval, { ...plan, revision: 3 }, 5)).toBe(true);
    expect(isApprovalStale(approval, plan, 6)).toBe(true);
    expect(isApprovalStale({ ...approval, planSha256: "x" }, { ...plan, sha256: undefined }, 5)).toBe(true);
  });

  it("goes stale when the target pages, image model or render method change", () => {
    expect(isApprovalStale(approval, plan, 5, selection)).toBe(false);
    expect(isApprovalStale(approval, plan, 5, { ...selection, pageIds: ["pg1"] })).toBe(true);
    expect(isApprovalStale(approval, plan, 5, { ...selection, pageIds: ["pg1", "pg3"] })).toBe(true);
    expect(isApprovalStale(approval, plan, 5, { ...selection, imageModelSelectionId: "sel-2" })).toBe(true);
    expect(isApprovalStale(approval, { ...plan, render_method: "individual_panels" }, 5, selection)).toBe(true);
    expect(isApprovalStale({ ...approval, fingerprint: "" }, plan, 5, selection)).toBe(true);
  });
});

describe("executeRequestFingerprint / preparePinsMatch / executeResultNotice", () => {
  const base = {
    sequenceId: "seq-1",
    sequenceRevision: 4,
    planSha256: "plan-sha",
    pageIds: ["pg1"],
    imageModelSelectionId: "sel-1",
    renderMethod: "page_direct" as const,
    confirm: true,
    acceptMeteredGeneration: false,
  };

  it("keeps the fingerprint stable for the same request and changes it for a different one", () => {
    expect(executeRequestFingerprint(base)).toBe(executeRequestFingerprint({ ...base, pageIds: ["pg1"] }));
    expect(executeRequestFingerprint(base)).not.toBe(executeRequestFingerprint({ ...base, pageIds: ["pg2"] }));
    expect(executeRequestFingerprint(base)).not.toBe(executeRequestFingerprint({ ...base, confirm: false }));
    expect(executeRequestFingerprint(base)).not.toBe(executeRequestFingerprint({ ...base, imageModelSelectionId: "sel-2" }));
  });

  it("matches prepare pins only when plan, pages and model all agree", () => {
    const prepare = {
      sequence_id: "seq-1",
      sequence_revision: 4,
      plan_revision: 2,
      plan_sha256: "plan-sha",
      image_model_selection_id: "sel-1",
      status: "prepared",
      pages: [{ page_id: "pg1", status: "prepared" }],
    };
    const expected = { planSha256: "plan-sha", planRevision: 2, sequenceRevision: 4, pageIds: ["pg1"], imageModelSelectionId: "sel-1" };
    expect(preparePinsMatch(prepare, expected)).toBe(true);
    expect(preparePinsMatch(prepare, { ...expected, pageIds: ["pg1", "pg2"] })).toBe(false);
    expect(preparePinsMatch(prepare, { ...expected, imageModelSelectionId: "sel-2" })).toBe(false);
    expect(preparePinsMatch({ ...prepare, plan_sha256: "other" }, expected)).toBe(false);
    expect(preparePinsMatch({ ...prepare, pages: [] }, expected)).toBe(false);
    expect(preparePinsMatch(undefined, expected)).toBe(false);
  });

  it("never describes unknown / conflict / needs_confirmation results as queued", () => {
    const result = (status: string) => ({
      sequence_id: "seq-1",
      sequence_revision: 4,
      plan_revision: 2,
      plan_sha256: "plan-sha",
      status,
      pages: [],
    });
    expect(executeResultNotice(result("done"))).toContain("キューへ入れました");
    expect(executeResultNotice(result("unknown"))).not.toContain("キューへ入れました");
    expect(executeResultNotice(result("unknown"))).toContain("不明");
    expect(executeResultNotice(result("conflict"))).not.toContain("キューへ入れました");
    expect(executeResultNotice(result("needs_confirmation"))).not.toContain("キューへ入れました");
    expect(executeResultNotice(result("needs_confirmation"))).toContain("確認が必要");
  });
});

describe("adoptionSummary", () => {
  it("keeps adopted outputs separate from candidates and never promotes failed runs", () => {
    const summary = adoptionSummary([
      {
        itemId: "item1",
        adoptedOutputVersionId: "ov-adopted",
        runs: [
          { runId: "run1", status: "succeeded", outputs: [{ outputVersionId: "ov-adopted" }, { outputVersionId: "ov-candidate" }] },
          { runId: "run2", status: "failed", outputs: [{ outputVersionId: "ov-failed" }] },
          { runId: "run3", status: "running", outputs: [{ outputVersionId: "ov-pending" }] },
        ],
      },
    ]);
    expect(summary.adopted).toEqual([{ itemId: "item1", outputVersionId: "ov-adopted", runId: "run1", adopted: true }]);
    expect(summary.candidates).toEqual([{ itemId: "item1", outputVersionId: "ov-candidate", runId: "run1", adopted: false }]);
  });

  it("preserves an adopted id even when its run output no longer exists", () => {
    const summary = adoptionSummary([{ itemId: "item9", adoptedOutputVersionId: "ov-old", runs: [] }]);
    expect(summary.adopted).toEqual([{ itemId: "item9", outputVersionId: "ov-old", adopted: true }]);
    expect(summary.candidates).toEqual([]);
  });
});
describe("durable execution record", () => {
  const scopeA = { workspaceId: "ws-1", projectId: "pj-1", principalId: "pr-1" };
  const scopeB = { workspaceId: "ws-1", projectId: "pj-1", principalId: "pr-2" };

  function createMemoryStorage(initial: Record<string, string> = {}) {
    const entries = new Map(Object.entries(initial));
    return {
      entries,
      getItem: (key: string) => entries.get(key) ?? null,
      setItem: (key: string, value: string) => {
        entries.set(key, value);
      },
      removeItem: (key: string) => {
        entries.delete(key);
      },
    };
  }

  const entry = (fingerprint: string, operationKey: string, unknown: boolean): DurableExecutionEntry => ({
    fingerprint,
    operationKey,
    unknown,
    updatedAt: "2026-11-07T00:00:00Z",
  });

  it("matches the scope only when workspace, project and principal all agree", () => {
    expect(executionScopeEquals(scopeA, { ...scopeA })).toBe(true);
    expect(executionScopeEquals(scopeA, scopeB)).toBe(false);
    expect(executionScopeEquals(undefined, undefined)).toBe(true);
    expect(executionScopeEquals(undefined, scopeA)).toBe(false);
    expect(executionScopeEquals(scopeA, undefined)).toBe(false);
    expect(executionScopeEquals(scopeA, { workspaceId: "ws-1", projectId: "pj-1" })).toBe(false);
  });

  it("round-trips entries only for the same sequence and scope", () => {
    const stored = [entry("fp-1", "dp-key-1", true)];
    const raw = serializeDurableExecutionRecord("seq-1", scopeA, stored);
    expect(parseDurableExecutionRecord(raw, "seq-1", scopeA)).toEqual(stored);
    expect(parseDurableExecutionRecord(raw, "seq-2", scopeA)).toBeUndefined();
    expect(parseDurableExecutionRecord(raw, "seq-1", scopeB)).toBeUndefined();
    expect(parseDurableExecutionRecord(raw, "seq-1", undefined)).toBeUndefined();
    expect(parseDurableExecutionRecord("not json", "seq-1", scopeA)).toBeUndefined();
    expect(parseDurableExecutionRecord("", "seq-1", scopeA)).toEqual([]);
    expect(parseDurableExecutionRecord(null, "seq-1", scopeA)).toEqual([]);
  });

  it("rejects a record with a different version or a missing entries array", () => {
    const wrongVersion = JSON.stringify({ version: 99, sequence_id: "seq-1", scope: scopeA, entries: [] });
    expect(parseDurableExecutionRecord(wrongVersion, "seq-1", scopeA)).toBeUndefined();
    const noEntries = JSON.stringify({ version: 1, sequence_id: "seq-1", scope: scopeA });
    expect(parseDurableExecutionRecord(noEntries, "seq-1", scopeA)).toBeUndefined();
  });

  it("loads and saves through a storage, and reports an unwritable storage as a failure", () => {
    const storage = createMemoryStorage();
    expect(loadDurableExecutionEntries(storage, "seq-1", scopeA)).toEqual([]);
    expect(saveDurableExecutionEntries(storage, "seq-1", scopeA, [entry("fp-1", "dp-key-1", true)])).toBe(true);
    expect(loadDurableExecutionEntries(storage, "seq-1", scopeA)).toEqual([entry("fp-1", "dp-key-1", true)]);
    expect(storage.entries.has(durableExecutionRecordKey("seq-1"))).toBe(true);

    const throwing = {
      getItem: () => {
        throw new Error("denied");
      },
      setItem: () => {
        throw new Error("denied");
      },
      removeItem: () => {
        throw new Error("denied");
      },
    };
    expect(loadDurableExecutionEntries(throwing, "seq-1", scopeA)).toEqual([]);
    expect(saveDurableExecutionEntries(throwing, "seq-1", scopeA, [])).toBe(false);
    expect(loadDurableExecutionEntries(undefined, "seq-1", scopeA)).toEqual([]);
    expect(saveDurableExecutionEntries(undefined, "seq-1", scopeA, [])).toBe(false);
  });

  it("keeps an unknown entry under its own fingerprint when another request is added", () => {
    const first = upsertDurableExecutionEntry([], entry("fp-1", "dp-key-1", true));
    const second = upsertDurableExecutionEntry(first, entry("fp-2", "dp-key-2", true));
    expect(findDurableExecutionEntry(second, "fp-1")).toEqual(entry("fp-1", "dp-key-1", true));
    expect(findDurableExecutionEntry(second, "fp-2")).toEqual(entry("fp-2", "dp-key-2", true));
    const updated = upsertDurableExecutionEntry(second, entry("fp-1", "dp-key-1", false));
    expect(findDurableExecutionEntry(updated, "fp-1")?.unknown).toBe(false);
    expect(findDurableExecutionEntry(updated, "fp-2")).toEqual(entry("fp-2", "dp-key-2", true));
    expect(removeDurableExecutionEntry(updated, "fp-1")).toEqual([entry("fp-2", "dp-key-2", true)]);
    expect(findDurableExecutionEntry(updated, "fp-missing")).toBeUndefined();
  });

  it("evicts resolved entries before unknown ones when the cap is exceeded", () => {
    let entries: DurableExecutionEntry[] = [];
    for (let index = 0; index < 8; index += 1) {
      entries = upsertDurableExecutionEntry(entries, entry(`fp-resolved-${index}`, `dp-key-${index}`, false));
    }
    entries = upsertDurableExecutionEntry(entries, entry("fp-unknown", "dp-key-unknown", true));
    expect(entries).toHaveLength(8);
    expect(findDurableExecutionEntry(entries, "fp-resolved-0")).toBeUndefined();
    expect(findDurableExecutionEntry(entries, "fp-unknown")).toEqual(entry("fp-unknown", "dp-key-unknown", true));

    let unknowns: DurableExecutionEntry[] = [];
    for (let index = 0; index < 8; index += 1) {
      unknowns = upsertDurableExecutionEntry(unknowns, entry(`fp-u-${index}`, `dp-u-${index}`, true));
    }
    unknowns = upsertDurableExecutionEntry(unknowns, entry("fp-u-8", "dp-u-8", true));
    expect(unknowns).toHaveLength(8);
    expect(findDurableExecutionEntry(unknowns, "fp-u-0")).toBeUndefined();
    expect(findDurableExecutionEntry(unknowns, "fp-u-8")).toEqual(entry("fp-u-8", "dp-u-8", true));
  });
});

describe("drawingPlanPageItemsToEnsure", () => {
  it("returns only the missing pages as sqi_<page_id> items", () => {
    const result = drawingPlanPageItemsToEnsure(
      ["sqi_pg1", "sqi_editor_1"],
      [
        { id: "pg1", ordinal: 1 },
        { id: "pg2", ordinal: 2 },
        { id: "pg3", ordinal: 3 },
      ],
    );
    expect(result).toEqual({
      toCreate: [
        { pageId: "pg2", ordinal: 2, itemId: "sqi_pg2" },
        { pageId: "pg3", ordinal: 3, itemId: "sqi_pg3" },
      ],
      invalidPageIds: [],
    });
  });

  it("returns nothing when every page already has an item", () => {
    expect(
      drawingPlanPageItemsToEnsure(["sqi_pg1"], [{ id: "pg1", ordinal: 1 }]),
    ).toEqual({ toCreate: [], invalidPageIds: [] });
  });

  it("reports page ids that cannot form a sqi_ item id instead of creating them", () => {
    const result = drawingPlanPageItemsToEnsure(
      [],
      [
        { id: "pg 1", ordinal: 1 },
        { id: "pg.2", ordinal: 2 },
        { id: "pg3", ordinal: 3 },
      ],
    );
    expect(result).toEqual({
      toCreate: [{ pageId: "pg3", ordinal: 3, itemId: "sqi_pg3" }],
      invalidPageIds: ["pg 1", "pg.2"],
    });
  });

  it("creates a duplicated page id only once", () => {
    const result = drawingPlanPageItemsToEnsure(
      [],
      [
        { id: "pg1", ordinal: 1 },
        { id: "pg1", ordinal: 1 },
      ],
    );
    expect(result.toCreate).toEqual([{ pageId: "pg1", ordinal: 1, itemId: "sqi_pg1" }]);
  });
});
