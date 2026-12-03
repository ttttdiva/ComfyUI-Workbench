import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { CreativeMemoryContextPanel, CreativeMemoryWorkspace } from "./CreativeMemoryPanel";
import type { CreativeMemoryApiClient, CreativeMemoryGoal, CreativeMemoryLesson } from "./api/creativeMemoryTypes";

const goal: CreativeMemoryGoal = {
  goal_id: "goal_memory_12345678",
  title: "Slow robot push-in",
  description: "A cinematic slow camera push-in toward a giant robot",
  modality: "video",
  status: "active",
  revision: 1,
  facets: [
    { label: "Camera push-in", canonical: "camera_push_in" },
    { label: "Cinematic mood", canonical: "cinematic_mood" },
  ],
  created_at: "2026-09-18T00:00:00Z",
  updated_at: "2026-09-18T00:00:00Z",
};

function fakeClient(): CreativeMemoryApiClient {
  return {
    listGoals: vi.fn(async () => [goal]),
    createGoal: vi.fn(async (input) => ({ ...goal, ...input })),
    updateGoal: vi.fn(async (_id, input) => ({ ...goal, ...input, revision: 2 })),
    extractGoal: vi.fn(async (text) => ({ title: text, description: text, modality: "video", facets: goal.facets, source: "fallback" })),
    createIntervention: vi.fn(async () => ({ intervention_id: "int_memory_12345678", kind: "camera_instruction", semantic_concept: "camera_push_in", exact_text: "slow cinematic push-in", snapshot: {}, deprecated: false, do_not_use: false })),
    updateIntervention: vi.fn(async (_id, patch) => ({ intervention_id: "int_memory_12345678", kind: "camera_instruction", semantic_concept: "camera_push_in", exact_text: "slow cinematic push-in", snapshot: {}, deprecated: Boolean(patch.deprecated), do_not_use: Boolean(patch.do_not_use) })),
    linkAttempt: vi.fn(async () => ({ attempt_id: "gatt_memory_12345678", goal_id: goal.goal_id, run_id: "run_memory_12345678", output_version_id: "outv_memory_12345678", modality: "video", final_prompt_snapshot: "", negative_prompt_snapshot: "", context: {}, intervention_ids: [], used_memory_ids: [], exploration_intervention_ids: [] })),
    parseFeedback: vi.fn(async (rawText) => ({ claims: [{ facet: goal.facets[0], verdict: "positive", text: rawText, confidence: 0.8, intervention_ids: ["int_memory_12345678"] }], source: "fallback", confidence: 0.8 })),
    recordFeedback: vi.fn(async (input) => ({ feedback_id: "fbk_memory_12345678", goal_id: String(input.goal_id), attempt_id: input.attempt_id as string | undefined, raw_text: String(input.raw_text), evaluator_type: "human_explicit", status: "active", created_at: "2026-09-18T00:00:00Z", claims: [] })),
    correctFeedback: vi.fn(async (_id, input) => ({ feedback_id: "fbk_memory_new12345", goal_id: String(input.goal_id), raw_text: String(input.raw_text), evaluator_type: "human_explicit", status: "active", created_at: "2026-09-18T00:10:00Z", claims: [] })),
    listFeedback: vi.fn(async () => []),
    recordPairwise: vi.fn(async (input) => input),
    retrieve: vi.fn(async () => ({ facets: ["camera_push_in", "cinematic_mood"], positive: [{ evidence_id: "evid_memory_12345678", facet: "camera_push_in", verdict: "positive", intervention_id: "int_memory_12345678", intervention: { intervention_id: "int_memory_12345678", kind: "camera_instruction", semantic_concept: "camera_push_in", exact_text: "slow cinematic push-in", snapshot: {}, deprecated: false, do_not_use: false }, confidence: 0.9, quality: "observational", evaluator_type: "human_explicit", context_match: true, context_mismatch: [], source_goal_id: "goal_old_12345678", source_attempt_id: "gatt_old_12345678", source_run_id: "run_old_12345678", source_output_version_id: "outv_old_12345678" }], negative: [], mixed_or_contradictory: [], lessons: [], context_mismatch: [], unconfirmed_facets: ["cinematic_mood"] })),
    promptCandidates: vi.fn(async () => ({ source: "fallback", memory_context: {}, candidates: [{ kind: "proven", title: "Proven", prompt_fragment: "slow cinematic push-in", rationale: "Past human evidence", evidence_ids: ["evid_memory_12345678"], lesson_ids: [], intervention_ids: ["int_memory_12345678"] }, { kind: "variation", title: "Variation", prompt_fragment: "gentle cinematic dolly-in", rationale: "Variation", evidence_ids: ["evid_memory_12345678"], lesson_ids: [], intervention_ids: ["int_memory_12345678"] }, { kind: "explore", title: "Explore", prompt_fragment: "subtle parallax drift", rationale: "Novel exploration", evidence_ids: [], lesson_ids: [], intervention_ids: [] }] })),
    suggestLesson: vi.fn(async () => ({ statement: "Slow push-in has positive camera evidence but remains provisional.", facet_canonicals: ["camera_push_in"], supporting_evidence_ids: ["evid_memory_12345678"], contradictory_evidence_ids: [], applicable_context: { modality: "video" }, source: "fallback" as const })),
    listLessons: vi.fn(async () => [{ lesson_id: "les_memory_12345678", statement: "Slow push-in worked repeatedly.", facet_canonicals: ["camera_push_in"], supporting_evidence_ids: ["evid_memory_12345678"], contradictory_evidence_ids: [], applicable_context: {}, confidence: 0.7, status: "active", pinned: false, do_not_use: false, revision: 1, memory_scope: { kind: "general" }, updated_at: "2026-09-18T00:00:00Z" }]),
    createLesson: vi.fn(async (input) => ({ lesson_id: "les_new_12345678", statement: String(input.statement), facet_canonicals: [], applicable_context: {}, confidence: 0, status: "active", pinned: false, do_not_use: false, revision: 1, updated_at: "2026-09-18T00:00:00Z" })),
    updateLesson: vi.fn(async (_id, patch) => ({ lesson_id: "les_memory_12345678", statement: String(patch.statement ?? "Slow push-in worked repeatedly."), facet_canonicals: ["camera_push_in"], supporting_evidence_ids: ["evid_memory_12345678"], contradictory_evidence_ids: [], applicable_context: {}, confidence: 0.7, status: (patch.status as "active" | "stale" | "deprecated") ?? "active", pinned: Boolean(patch.pinned), do_not_use: Boolean(patch.do_not_use), revision: 2, memory_scope: { kind: "general" }, updated_at: "2026-09-18T00:20:00Z" })),
    mergeLessons: vi.fn(async (input) => ({ lesson: { lesson_id: "les_merged_12345678", statement: input.statement, facet_canonicals: ["camera_push_in"], supporting_evidence_ids: ["evid_memory_12345678"], contradictory_evidence_ids: [], applicable_context: {}, confidence: 0.7, status: "active" as const, pinned: false, do_not_use: false, revision: 1, memory_scope: { kind: "general" }, provenance: { operation: "merge", source_lesson_ids: input.lesson_ids }, updated_at: "2026-09-18T00:20:00Z" }, source_lesson_ids: input.lesson_ids, sources_deprecated: false })),
    splitLesson: vi.fn(async (id: string, input: { parts: Array<{ statement: string }> }) => ({ lessons: input.parts.map((part: { statement: string }, index: number) => ({ lesson_id: `les_split_${index}_12345678`, statement: part.statement, facet_canonicals: ["camera_push_in"], supporting_evidence_ids: ["evid_memory_12345678"], contradictory_evidence_ids: [], applicable_context: {}, confidence: 0.7, status: "active" as const, pinned: false, do_not_use: false, revision: 1, memory_scope: { kind: "general" }, provenance: { operation: "split", source_lesson_ids: [id] }, updated_at: "2026-09-18T00:20:00Z" })), source_lesson_id: id, source_deprecated: false })),
    deleteLesson: vi.fn(async (id) => ({ lesson: { lesson_id: id, statement: "removed", facet_canonicals: [], applicable_context: {}, confidence: 0, status: "deprecated" as const, pinned: false, do_not_use: true, revision: 2, updated_at: "2026-09-18T00:20:00Z" }, deleted: true, hard_deleted: false })),
    interventionMemory: vi.fn(async () => ({ intervention: { intervention_id: "int_memory_12345678", kind: "camera_instruction", semantic_concept: "camera_push_in", exact_text: "slow cinematic push-in", deprecated: false, do_not_use: false }, positive_count: 1, negative_count: 0, contradictory: false, attributions: [{ attribution_id: "attr_memory_12345678", canonical: "camera_push_in", direction: "positive", confidence: 0.8, status: "hypothesis" }] })),
    updateAttribution: vi.fn(async (_id, patch) => ({ attribution_id: _id, ...patch })),
  } as unknown as CreativeMemoryApiClient;
}

describe("Creative Memory UI", () => {
  it("retrieves cross-goal evidence, applies a provenance-aware candidate, and records human feedback", async () => {
    const client = fakeClient();
    const setPrompt = vi.fn();
    const user = userEvent.setup();
    render(<CreativeMemoryContextPanel apiClient={client} goals={[goal]} currentGoalId={goal.goal_id} onGoalsChange={() => undefined} onCurrentGoalChange={() => undefined} prompt="giant robot at night" setPrompt={setPrompt} media="video" />);

    await user.click(screen.getByRole("button", { name: /Relevant Memory/ }));
    expect(await screen.findByText("slow cinematic push-in")).toBeTruthy();
    expect(screen.queryByText(/Contradictory/)).toBeNull();
    await user.click(screen.getAllByRole("button", { name: "Use candidate" })[0]);
    expect(setPrompt).toHaveBeenCalledWith("giant robot at night, slow cinematic push-in");

    await user.click(screen.getAllByRole("button", { name: "Use candidate" })[2]);
    await waitFor(() => expect(client.createIntervention).toHaveBeenCalledWith(expect.objectContaining({
      exact_text: "subtle parallax drift",
      snapshot: expect.objectContaining({ candidate_kind: "explore" }),
    })));
    expect(setPrompt).toHaveBeenCalledWith("giant robot at night, subtle parallax drift");

    await user.type(screen.getByLabelText("Creative Memory feedback"), "カメラの寄り方は良い");
    await user.click(screen.getByRole("button", { name: "Save human feedback" }));
    await waitFor(() => expect(client.recordFeedback).toHaveBeenCalled());
    const feedback = vi.mocked(client.recordFeedback).mock.calls[0][0] as Record<string, unknown>;
    expect(feedback.evaluator_type).toBe("human_explicit");
    expect(Array.isArray(feedback.claims)).toBe(true);
  });

  it("lets users deprecate or exclude a derived Lesson without hiding raw evidence", async () => {
    const client = fakeClient();
    const user = userEvent.setup();
    render(<CreativeMemoryWorkspace apiClient={client} goals={[goal]} currentGoalId={goal.goal_id} onGoalsChange={() => undefined} onCurrentGoalChange={() => undefined} />);
    expect(await screen.findByText("Slow push-in worked repeatedly.")).toBeTruthy();
    await user.click(screen.getByRole("button", { name: "Do not use" }));
    await waitFor(() => expect(client.updateLesson).toHaveBeenCalledWith("les_memory_12345678", { do_not_use: true }));
    expect(screen.getByText("slow cinematic push-in")).toBeTruthy();
  });
});


describe("Creative Memory Lesson management", () => {
  it("merges, splits, changes scope, and soft-deletes derived Lessons without destructive source edits", async () => {
    const client = fakeClient();
    const managementLessons: CreativeMemoryLesson[] = [
      { lesson_id: "les_memory_12345678", statement: "Slow push-in worked repeatedly.", facet_canonicals: ["camera_push_in"], supporting_evidence_ids: ["evid_memory_12345678"], contradictory_evidence_ids: [], applicable_context: {}, confidence: 0.7, status: "active", pinned: false, do_not_use: false, revision: 1, memory_scope: { kind: "general" }, updated_at: "2026-09-18T00:00:00Z" },
      { lesson_id: "les_memory_87654321", statement: "Gentle camera approaches are promising.", facet_canonicals: ["camera_push_in"], supporting_evidence_ids: ["evid_memory_12345678"], contradictory_evidence_ids: [], applicable_context: {}, confidence: 0.5, status: "active", pinned: false, do_not_use: false, revision: 1, memory_scope: { kind: "general" }, updated_at: "2026-09-18T00:00:00Z" },
    ];
    client.listLessons = vi.fn(async () => managementLessons);
    const user = userEvent.setup();
    render(<CreativeMemoryWorkspace apiClient={client} goals={[goal]} currentGoalId={goal.goal_id} onGoalsChange={() => undefined} onCurrentGoalChange={() => undefined} />);
    expect(await screen.findByText("Slow push-in worked repeatedly.")).toBeTruthy();
    expect(screen.getByText("Gentle camera approaches are promising.")).toBeTruthy();

    await user.click(screen.getByRole("button", { name: "Edit Goal / Facets" }));
    await user.clear(screen.getByLabelText("Goal title"));
    await user.type(screen.getByLabelText("Goal title"), "Edited robot goal");
    await user.clear(screen.getByLabelText("Goal facet 1 label"));
    await user.type(screen.getByLabelText("Goal facet 1 label"), "Slow camera approach");
    await user.click(screen.getByRole("button", { name: "Save Goal / Facets" }));
    await waitFor(() => expect(client.updateGoal).toHaveBeenCalledWith(goal.goal_id, expect.objectContaining({ title: "Edited robot goal", facets: expect.arrayContaining([expect.objectContaining({ label: "Slow camera approach" })]) })));

    await user.click(screen.getByRole("button", { name: "Draft Lesson from Evidence" }));
    expect(await screen.findByLabelText("Lesson candidate statement")).toHaveValue("Slow push-in has positive camera evidence but remains provisional.");
    await user.click(screen.getByRole("button", { name: "Save reviewed Lesson" }));
    await waitFor(() => expect(client.createLesson).toHaveBeenCalledWith(expect.objectContaining({ supporting_evidence_ids: ["evid_memory_12345678"], provenance: expect.objectContaining({ operation: "assistant_suggestion" }) })));

    await user.click(screen.getByRole("button", { name: "Evidence detail" }));
    expect(await screen.findByRole("button", { name: "Do not use intervention" })).toBeTruthy();
    await user.click(screen.getByRole("button", { name: "Do not use intervention" }));
    await waitFor(() => expect(client.updateIntervention).toHaveBeenCalledWith("int_memory_12345678", { do_not_use: true }));

    const mergeChecks = screen.getAllByRole("checkbox", { name: /Select Lesson .* for merge/ });
    await user.click(mergeChecks[0]);
    await user.click(mergeChecks[1]);
    await user.type(screen.getByLabelText("Merged Lesson statement"), "Slow camera approach is reusable across goals");
    await user.click(screen.getByRole("button", { name: "Merge 2 Lessons" }));
    await waitFor(() => expect(client.mergeLessons).toHaveBeenCalledWith(expect.objectContaining({
      lesson_ids: ["les_memory_12345678", "les_memory_87654321"],
      deprecate_sources: false,
    })));

    await user.click(screen.getAllByRole("button", { name: "Split" })[0]);
    const secondSplit = screen.getByLabelText("Split Lesson second statement");
    await user.type(secondSplit, "Use slow push-in only when camera motion is the target facet");
    await user.click(screen.getByRole("button", { name: "Create split Lessons" }));
    await waitFor(() => expect(client.splitLesson).toHaveBeenCalledWith("les_memory_12345678", expect.objectContaining({ deprecate_source: false })));

    const scopeSelect = screen.getByLabelText("Lesson les_memory_12345678 scope");
    await user.selectOptions(scopeSelect, "model");
    await user.type(screen.getByLabelText("Lesson les_memory_12345678 scope reference"), "model-h3");
    await user.click(screen.getAllByRole("button", { name: "Save scope" })[0]);
    await waitFor(() => expect(client.updateLesson).toHaveBeenCalledWith("les_memory_12345678", { memory_scope: { kind: "model", ref_id: "model-h3" } }));

    await user.click(screen.getAllByRole("button", { name: "Delete from reuse" })[0]);
    await waitFor(() => expect(client.deleteLesson).toHaveBeenCalledWith("les_memory_12345678"));
  });
});
