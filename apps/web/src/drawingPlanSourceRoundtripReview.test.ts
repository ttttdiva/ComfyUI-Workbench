import { describe, expect, it } from "vitest";
import { normalizeDrawingPlan } from "./api/drawingPlanTypes";

describe("DrawingPlan source snapshot transport review", () => {
  it("preserves empty and null metadata in the immutable saved source document", () => {
    const source = {
      schema: "manuscript_source.v1",
      work_id: "synthetic-work",
      snapshot_sha256: "bound-snapshot-sha",
      passages: [{
        episode_id: "e1",
        title: "",
        current_rev_no: null,
        body_etag: null,
        text: "A synthetic manuscript.",
        text_sha256: "synthetic-text-sha",
        body_available: true,
      }],
    };
    const plan = {
      schema: "drawing_plan.v1",
      plan_id: "synthetic-plan",
      mode: "illustration",
      render_method: "page_direct",
      dialogue_policy: "faithful",
      source_document: source,
      source_ranges: [], characters: [], utterances: [], pages: [],
      adaptation_decisions: [], utterance_inventory_status: "partial",
      unconfirmed_utterances: [],
    };
    const serialized = JSON.parse(JSON.stringify(normalizeDrawingPlan(plan)));
    expect(serialized.source_document).toEqual(source);
  });
});
