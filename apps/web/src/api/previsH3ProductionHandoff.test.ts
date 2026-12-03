import { describe, expect, it } from "vitest";
import type { ProductionProfile, ProductionReference } from "./h3ProductionClient";
import {
  buildPrevisH3ProductionDraft,
  buildPrevisH3ProductionHandoff,
  previsH3ReferenceInput,
  samePrevisH3ProfileSnapshot,
  supportsPrevisVideoReference,
  validH3OutputFrameCount,
} from "./previsH3ProductionHandoff";
import type { PrevisSession, PrevisStage } from "./previsVideoTypes";

const assetId = "ast_previs_video_0001";
const checksum = "1".repeat(64);
const sourcePrompt = "人物が左から入り、中央で止まり、右を指す。";
const camera = [
  { start_ms: 0, end_ms: 2500, description: "wide push-in as the person enters" },
  { start_ms: 2500, end_ms: 5500, description: "settle to medium framing" },
  { start_ms: 5500, end_ms: 7500, description: "gentle pan right" },
];
const action = [
  { start_ms: 0, end_ms: 2500, description: "person enters from the left" },
  { start_ms: 2500, end_ms: 5500, description: "person pauses at center" },
  { start_ms: 5500, end_ms: 7500, description: "person points to the right" },
];
const videoPin = { source_type: "asset" as const, source_id: assetId, asset_id: assetId, checksum, mime_type: "video/mp4" };
const provenance = { agent: "codex" as const, agent_label: "Codex", delivery: "user_uploaded" as const, connection_state: "not_connected" as const, source_revision: 5, candidate_revision: 2, parent_stage_id: "pvs_parent_0001", work_order_digest: "2".repeat(64) };
const session: PrevisSession = {
  session_id: "pvp_session_0001", title: "Agent previz QA", revision: 6, direction_prompt: sourcePrompt, finish_prompt: "", source: videoPin,
  character: null, previs_settings: { duration: 7.5, resolution: "480P", aspect_ratio: "16:9", seed: null, prompt_expansion_mode: "disabled", faceless_preset: false },
  depth_settings: {}, final_settings: { duration: 5, resolution: "720p", aspect_ratio: "16:9", seed: null, audio_policy: "mute" },
  selected_previs_stage_id: "pvs_candidate_0002", stages: [], created_at: "2026-10-26T12:00:00Z", updated_at: "2026-10-26T12:00:00Z",
};
const candidate: PrevisStage = {
  stage_id: "pvs_candidate_0002", session_id: session.session_id, stage: "previs", origin: "agent_import", parent_stage_id: provenance.parent_stage_id,
  request_digest: "3".repeat(64), request_snapshot: { direction_prompt: sourcePrompt, agent_work_order: { agent: "codex", source_revision: 5, candidate_revision: 2, parent_stage_id: provenance.parent_stage_id, work_order_digest: provenance.work_order_digest } },
  dependency_digest: "4".repeat(64), status: "succeeded", output: videoPin, quote: null, can_resume_result: false,
  result_metadata: { agent_provenance: provenance, duration_ms: 7500, duration_basis: "browser_media_metadata", fps: 24, fps_basis: "agent_declared", camera_timing: camera, action_timing: action },
  cancellation: { studio_cancelled: false, external_stop_confirmed: false, charges_may_apply: false }, created_at: "2026-10-26T12:00:00Z",
};
const reference: ProductionReference = {
  id: `h3ref_${"a".repeat(32)}`, revision: 1, title: "Codex previz r2", category: "video", asset_id: assetId, checksum,
  mime_type: "video/mp4", content_url: `/api/v1/assets/${assetId}/content`, tags: ["agent-previz"], notes: `source_stage_id=${candidate.stage_id}`,
};
const profile: ProductionProfile = {
  profile_id: "fixture_video_production_profile", title: "Fixture video Production", fps: 24, frame_lengths: [175, 192], max_frames: 3592,
  reference_slots: ["video"], assembly: false, repositories: {}, artifacts: {}, lora_artifact_ids: [],
  generation_workflow_hash: "3".repeat(64), evidence_id: "fixture-evidence", checksum: "4".repeat(64),
  adapter_revision: "context-loop/test", purpose: "production", refmod_creation: false,
};

describe("agent previz → H3 Production typed handoff", () => {
  it("requires the adopted candidate, scoped source pin, checksum, provenance and complete timing", () => {
    const handoff = buildPrevisH3ProductionHandoff(session, candidate, "previz-task.mp4");
    expect(handoff).toMatchObject({
      source_revision: 5, candidate_revision: 2, source_stage_id: candidate.stage_id,
      asset_id: assetId, asset_checksum: checksum, duration_ms: 7500, duration_basis: "browser_media_metadata",
      fps: 24, fps_basis: "agent_declared", agent: "codex", parent_stage_id: provenance.parent_stage_id,
    });
    expect(handoff.camera_timing).toEqual(camera);
    expect(handoff.action_timing).toEqual(action);
    expect(() => buildPrevisH3ProductionHandoff({ ...session, selected_previs_stage_id: "pvs_another_0001" }, candidate)).toThrow(/採用済み/);
    expect(() => buildPrevisH3ProductionHandoff({ ...session, source: { ...videoPin, checksum: "f".repeat(64) } }, candidate)).toThrow(/採用済み/);
  });

  it("selects only a live production profile with a typed video Reference slot and stable public pins", () => {
    expect(supportsPrevisVideoReference(profile)).toBe(true);
    expect(supportsPrevisVideoReference({ ...profile, checksum: "invalid" })).toBe(false);
    expect(supportsPrevisVideoReference({ ...profile, generation_workflow_hash: "e".repeat(64) })).toBe(true);
    expect(supportsPrevisVideoReference({ ...profile, reference_slots: ["image"] })).toBe(false);
    expect(supportsPrevisVideoReference({ ...profile, purpose: "validation" })).toBe(false);
    expect(samePrevisH3ProfileSnapshot(profile, { ...profile, checksum: "f".repeat(64) })).toBe(false);
    expect(samePrevisH3ProfileSnapshot(profile, { ...profile, frame_lengths: [175, 193] })).toBe(false);
  });

  it.each([
    { duration_ms: 3000, fps: 30, cues: [{ start_ms: 0, end_ms: 3000, description: "single three-second action" }] },
    { duration_ms: 12000, fps: 30, cues: [{ start_ms: 0, end_ms: 6000, description: "first action" }, { start_ms: 6000, end_ms: 12000, description: "later action" }] },
  ])("keeps an actual $duration_ms ms source separate from the selected 24fps output and model prompt metadata", fixture => {
    const handoff = {
      ...buildPrevisH3ProductionHandoff(session, candidate),
      duration_ms: fixture.duration_ms,
      fps: fixture.fps,
      camera_timing: fixture.cues,
      action_timing: fixture.cues,
    };
    const durationSeconds = (fixture.duration_ms / 1000).toFixed(3);
    const draft = buildPrevisH3ProductionDraft(handoff, reference, 175, profile);
    const prompt = draft.scenes[0].prompt;
    expect(validH3OutputFrameCount(175, profile)).toBe(true);
    expect(validH3OutputFrameCount(180, profile)).toBe(false);
    expect(() => buildPrevisH3ProductionDraft(handoff, { ...reference, checksum: "f".repeat(64) }, 175, profile)).toThrow(/checksum/);
    expect(draft.profile_id).toBe(profile.profile_id);
    expect(draft.brief).toBe(sourcePrompt);
    expect(draft.scenes).toHaveLength(1);
    expect(draft.scenes[0]).toMatchObject({ frame_count: 175, references: [{ reference_id: reference.id, revision: 1, strength: 1 }] });
    expect(prompt).toContain(`${durationSeconds}-second source clip (${fixture.duration_ms} ms at input 30 fps)`);
    expect(prompt).toContain("175 frames (7.292 seconds at 24 fps)");
    expect(prompt).toContain(fixture.cues.at(-1)!.description);
    expect(prompt).not.toContain("source_stage_id");
    expect(prompt).not.toContain("work_order_digest");
    expect(prompt).not.toContain(profile.checksum);
    expect(prompt).not.toContain("informational");
  });

  it("stores candidate and live-profile provenance, source timings and informational status in non-model Reference.notes", () => {
    const handoff = buildPrevisH3ProductionHandoff(session, candidate);
    const input = previsH3ReferenceInput(handoff, profile);
    expect(input).toMatchObject({ category: "video", asset_id: assetId, title: expect.stringContaining("r2"), tags: ["agent-previz", "motion-reference", "candidate-r2"] });
    expect(input.notes).toContain(`source_stage_id=${candidate.stage_id}`);
    expect(input.notes).toContain(`source_checksum=${checksum}`);
    expect(input.notes).toContain(`selected_profile_id=${profile.profile_id}`);
    expect(input.notes).toContain(`profile_checksum=${profile.checksum}`);
    expect(input.notes).toContain(`workflow_graph_sha256=${profile.generation_workflow_hash}`);
    expect(input.notes).toContain("source_duration_ms=7500");
    expect(input.notes).toContain("0-2500 ms: wide push-in as the person enters");
    expect(input.notes).toContain("remains informational");
    expect(input.notes.length).toBeLessThanOrEqual(4000);
    expect(input.idempotency_key).toContain(candidate.stage_id);
    expect(input.idempotency_key.length).toBeLessThanOrEqual(128);
    const changedProfilePayload = previsH3ReferenceInput(handoff, { ...profile, checksum: "f".repeat(64) });
    expect(changedProfilePayload.idempotency_key).toBe(input.idempotency_key);
    expect(changedProfilePayload.notes).not.toBe(input.notes);
  });
});
