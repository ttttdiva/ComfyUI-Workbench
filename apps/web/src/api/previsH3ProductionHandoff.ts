import type { ProductionDraft, ProductionProfile, ProductionReference } from "./h3ProductionClient";
import type { PrevisAgent, PrevisAgentProvenance, PrevisAgentTimingCue, PrevisSession, PrevisStage } from "./previsVideoTypes";

export interface PrevisH3ProductionHandoff {
  source_session_id: string;
  source_stage_id: string;
  parent_stage_id?: string;
  source_revision: number;
  candidate_revision: number;
  asset_id: string;
  asset_checksum: string;
  asset_mime_type: string;
  asset_label: string;
  agent: PrevisAgent;
  agent_label: string;
  work_order_digest: string;
  source_prompt: string;
  duration_ms: number;
  duration_basis: "asset_metadata" | "browser_media_metadata";
  fps: number;
  fps_basis: "agent_declared";
  camera_timing: PrevisAgentTimingCue[];
  action_timing: PrevisAgentTimingCue[];
}

export interface PrevisH3ReferenceInput {
  title: string;
  category: "video";
  asset_id: string;
  notes: string;
  tags: string[];
  idempotency_key: string;
}

const SHA256 = /^[a-f0-9]{64}$/i;
const ASSET_ID = /^ast_[A-Za-z0-9_-]{8,160}$/;

function agentProvenance(stage: PrevisStage): PrevisAgentProvenance | undefined {
  return stage.result_metadata?.agent_provenance;
}

function validCues(cues: PrevisAgentTimingCue[], durationMs: number): boolean {
  return cues.length > 0 && cues.every(cue => Number.isSafeInteger(cue.start_ms)
    && Number.isSafeInteger(cue.end_ms) && cue.start_ms >= 0
    && cue.end_ms > cue.start_ms && cue.end_ms <= durationMs
    && Boolean(cue.description.trim()));
}

/** Build an immutable handoff only from the currently adopted, verified video candidate. */
export function buildPrevisH3ProductionHandoff(
  session: PrevisSession,
  stage: PrevisStage,
  assetLabel?: string,
): PrevisH3ProductionHandoff {
  const output = stage.output;
  const provenance = agentProvenance(stage);
  const metadata = stage.result_metadata;
  const assetId = output?.asset_id ?? (output?.source_type === "asset" ? output.source_id : undefined);
  const sourceId = session.source?.asset_id ?? (session.source?.source_type === "asset" ? session.source.source_id : undefined);
  const direction = stage.request_snapshot.direction_prompt;
  const durationMs = metadata?.duration_ms;
  const fps = metadata?.fps;
  const camera = metadata?.camera_timing ?? [];
  const action = metadata?.action_timing ?? [];

  if (stage.session_id !== session.session_id || stage.stage !== "previs" || stage.origin !== "agent_import"
      || stage.status !== "succeeded" || session.selected_previs_stage_id !== stage.stage_id
      || !output || output.source_type !== "asset" || !assetId || !ASSET_ID.test(assetId)
      || sourceId !== assetId || session.source?.checksum !== output.checksum || !SHA256.test(output.checksum)
      || !output.mime_type?.startsWith("video/") || !provenance || !metadata
      || typeof direction !== "string" || !direction.trim()
      || !Number.isSafeInteger(durationMs) || !durationMs || durationMs < 1 || durationMs > 120_000
      || !Number.isFinite(fps) || !fps || fps <= 0 || fps > 240
      || metadata.fps_basis !== "agent_declared"
      || !validCues(camera, durationMs) || !validCues(action, durationMs)) {
    throw new Error("採用済み・checksum一致・agent provenance付きの動画候補が必要です。");
  }

  return {
    source_session_id: session.session_id,
    source_stage_id: stage.stage_id,
    ...(provenance.parent_stage_id ? { parent_stage_id: provenance.parent_stage_id } : {}),
    source_revision: provenance.source_revision,
    candidate_revision: provenance.candidate_revision,
    asset_id: assetId,
    asset_checksum: output.checksum.toLowerCase(),
    asset_mime_type: output.mime_type,
    asset_label: assetLabel?.trim() || `Agent previz ${assetId.slice(-8)}`,
    agent: provenance.agent,
    agent_label: provenance.agent_label,
    work_order_digest: provenance.work_order_digest,
    source_prompt: direction,
    duration_ms: durationMs,
    duration_basis: metadata.duration_basis ?? "browser_media_metadata",
    fps,
    fps_basis: "agent_declared",
    camera_timing: camera.map(cue => ({ ...cue })),
    action_timing: action.map(cue => ({ ...cue })),
  };
}

export function supportsPrevisVideoReference(profile: ProductionProfile): boolean {
  return profile.purpose === "production" && profile.reference_slots.includes("video")
    && SHA256.test(profile.checksum) && SHA256.test(profile.generation_workflow_hash)
    && Number.isFinite(profile.fps) && profile.fps > 0
    && profile.frame_lengths.length > 0
    && profile.frame_lengths.every(length => Number.isSafeInteger(length) && length > 0);
}

/** Compares the exact live profile snapshot selected before a write with the fresh public readback. */
export function samePrevisH3ProfileSnapshot(left: ProductionProfile, right: ProductionProfile): boolean {
  return left.profile_id === right.profile_id && left.checksum.toLowerCase() === right.checksum.toLowerCase()
    && left.generation_workflow_hash.toLowerCase() === right.generation_workflow_hash.toLowerCase()
    && left.fps === right.fps && left.purpose === right.purpose
    && JSON.stringify(left.frame_lengths) === JSON.stringify(right.frame_lengths)
    && JSON.stringify(left.reference_slots) === JSON.stringify(right.reference_slots);
}

export function validH3OutputFrameCount(frameCount: number, profile: ProductionProfile): boolean {
  return supportsPrevisVideoReference(profile) && Number.isSafeInteger(frameCount)
    && profile.frame_lengths.includes(frameCount);
}

/** H3 Reference.notes is a non-model provenance field; the Runtime snapshot sends only Asset pins. */
export function previsH3ReferenceInput(
  handoff: PrevisH3ProductionHandoff,
  profile: ProductionProfile,
): PrevisH3ReferenceInput {
  if (!supportsPrevisVideoReference(profile)) throw new Error("live video Production profileが必要です。");
  const camera = handoff.camera_timing.map(cue => `${cue.start_ms}-${cue.end_ms} ms: ${cue.description}`).join("\n");
  const action = handoff.action_timing.map(cue => `${cue.start_ms}-${cue.end_ms} ms: ${cue.description}`).join("\n");
  const notes = [
    "Agent previz video input; the complete source Asset is retained.",
    `source_session_id=${handoff.source_session_id}`,
    `source_stage_id=${handoff.source_stage_id}`,
    `parent_stage_id=${handoff.parent_stage_id ?? "none"}`,
    `source_revision=${handoff.source_revision};candidate_revision=${handoff.candidate_revision}`,
    `agent=${handoff.agent};work_order_digest=${handoff.work_order_digest}`,
    `source_asset_id=${handoff.asset_id};source_checksum=${handoff.asset_checksum};source_mime_type=${handoff.asset_mime_type}`,
    `source_duration_ms=${handoff.duration_ms};duration_basis=${handoff.duration_basis};source_fps=${handoff.fps};fps_basis=${handoff.fps_basis}`,
    `selected_profile_id=${profile.profile_id};profile_checksum=${profile.checksum};workflow_graph_sha256=${profile.generation_workflow_hash}`,
    `output_profile_fps=${profile.fps};profile_frame_lengths=${profile.frame_lengths.join(",")}`,
    "Camera timing (source clip milliseconds):", camera,
    "Action timing (source clip milliseconds):", action,
    "Structured timing consumption remains informational until the live profile contract declares it.",
  ].join("\n");
  if (notes.length > 4000) throw new Error("Handoff provenance/cue notes exceed the existing 4000-character Reference.notes limit; no metadata was truncated.");
  return {
    title: `Agent previz · ${handoff.agent_label} · r${handoff.candidate_revision} · ${handoff.source_stage_id.slice(-8)}`,
    category: "video",
    asset_id: handoff.asset_id,
    notes,
    tags: ["agent-previz", "motion-reference", `candidate-r${handoff.candidate_revision}`],
    // A candidate is immutable. A changed asset/profile payload under this key conflicts safely.
    idempotency_key: `previs-h3-video-reference:${handoff.source_stage_id.slice(-96)}`,
  };
}

/** Scene prompt contains creative intent and local cues only; provenance stays in Reference.notes. */
export function buildPrevisH3ProductionDraft(
  handoff: PrevisH3ProductionHandoff,
  reference: ProductionReference,
  outputFrameCount: number,
  profile: ProductionProfile,
): ProductionDraft {
  if (!supportsPrevisVideoReference(profile) || !validH3OutputFrameCount(outputFrameCount, profile)) {
    throw new Error("現在選択したlive Production profileの出力Scene尺を選択してください。");
  }
  if (reference.category !== "video" || reference.asset_id !== handoff.asset_id
      || reference.checksum.toLowerCase() !== handoff.asset_checksum.toLowerCase()
      || reference.mime_type !== handoff.asset_mime_type) {
    throw new Error("H3 video ReferenceのAsset/checksum/MIMEが採用済み候補と一致しません。");
  }
  const camera = handoff.camera_timing.map(cue => `${cue.start_ms}–${cue.end_ms} ms: ${cue.description}`).join("\n");
  const action = handoff.action_timing.map(cue => `${cue.start_ms}–${cue.end_ms} ms: ${cue.description}`).join("\n");
  const stageToken = handoff.source_stage_id.replace(/[^A-Za-z0-9_-]/g, "").slice(-48);
  return {
    title: `Agent previz · ${handoff.agent_label} · r${handoff.candidate_revision} · ${handoff.source_stage_id.slice(-8)}`,
    // Runtime maps this field to native_plan.prompt_prefix; keep it creative and verbatim.
    brief: handoff.source_prompt,
    profile_id: profile.profile_id,
    scenes: [{
      scene_id: `shot_previs_${stageToken}`,
      title: `Agent previz · r${handoff.candidate_revision}`,
      frame_count: outputFrameCount,
      seed: "0",
      references: [{ reference_id: reference.id, revision: reference.revision, strength: 1 }],
      prompt: [
        `Use the complete pinned video Reference as the motion and camera source. Preserve the entire ${ (handoff.duration_ms / 1000).toFixed(3) }-second source clip (${handoff.duration_ms} ms at input ${handoff.fps} fps). The selected output target is ${outputFrameCount} frames (${(outputFrameCount / profile.fps).toFixed(3)} seconds at ${profile.fps} fps); it does not trim or change the input Reference.`,
        `Camera cues in source-clip absolute time (ms):\n${camera}`,
        `Action cues in source-clip absolute time (ms):\n${action}`,
      ].join("\n\n"),
    }],
  };
}
