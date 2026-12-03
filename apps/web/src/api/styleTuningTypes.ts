import type { ImageGenerationSemanticInput, ImageModelSelection } from "./imageGenerationTypes";

export type StyleTuningPhase = "regions" | "artists" | "mix" | "manual";
export type StyleTuningAlgorithm = "empirical-balanced-exploration.v1" | "hierarchical-gaussian-thompson.v1";
export interface StyleTuningManualCandidate { kind: "artist" | "positive" | "negative"; tag: string; weight: number; initial?: boolean }
export interface StyleTuningCreate {
  title: string; catalog: StyleTuningCatalog; atlas_import_id?: string;
  imageRequest: ImageGenerationSemanticInput; idempotency_key: string;
  algorithm?: StyleTuningAlgorithm;
  profile?: { profile_id?: string; name: string; prompt_set_id?: string };
  base_prompts?: string[]; manual_pool?: StyleTuningManualCandidate[]; phase3_pool?: string[];
  preset_name?: string;
}
export type StyleTuningFork = Partial<Omit<StyleTuningCreate, "idempotency_key">> & { idempotency_key: string };
export interface StyleTuningPreset { preset_id: string; name: string; positive_tags: string; negative_tags: string; phase: StyleTuningPhase; profile_id?: string; source_session_id?: string; source_revision?: number }
export interface StyleTuningCatalog {
  schema: "nai-artist-catalog.v1";
  candidates: Array<{ artist_id: string; tag: string; region: string; neighbors: string[] }>;
}
export interface StyleTuningDraft {
  imageRequest: ImageGenerationSemanticInput;
  selection?: ImageModelSelection;
  blockedReason?: string;
  costNotice?: string;
}
export interface StyleTuningPair {
  pair_id: string;
  can_resume: boolean;
  phase: StyleTuningPhase;
  status: "planned" | "generating" | "ready" | "failed" | "rated" | "skipped";
  left: { status: string; image_url: string | null };
  right: { status: string; image_url: string | null };
  ratings: { left: number; right: number } | null;
  reveal: { left_tags: string; right_tags: string; seed: number | string } | null;
}
export interface StyleTuningBatch {
  batch_id: string; phase: StyleTuningPhase; status: StyleTuningPair["status"]; can_resume: boolean;
  slots: Array<{ slot_id: string; status: string; image_url: string | null; rating: number | null; reveal: { positive_tags: string; negative_tags: string; seed: number | string; champion?: boolean } | null }>;
  ratings: Record<string, number | null> | null;
  base_prompt_index?: number; base_prompt?: string;
}
export interface StyleTuningSessionSummary {
  session_id: string;
  title: string;
  phase: StyleTuningPhase;
  rated_count: number;
  model_label?: string;
}
export interface StyleTuningSession extends StyleTuningSessionSummary {
  revision: number;
  requires_metered_confirmation: boolean;
  image_model_selection_id: string;
  model_label: string;
  fixed_settings: { prompt: string; negative_prompt: string; generation_settings: Record<string, unknown>; size_preset_id: string; seed?: number };
  catalog_summary: { artist_count: number; region_count: number };
  catalog_provenance?: Record<string, unknown>;
  current_pair: StyleTuningPair | null;
  current_batch?: StyleTuningBatch | null;
  algorithm?: StyleTuningAlgorithm;
  profile?: { profile_id?: string; name: string; prompt_set_id?: string };
  base_prompts?: string[]; manual_pool?: StyleTuningManualCandidate[]; phase3_pool?: string[];
  preset_name?: string;
  ranking_base_prompt_index?: number; next_base_prompt_index?: number; rated_image_count?: number;
  fork_provenance?: Record<string, unknown>;
  feature_manifest?: Record<string, unknown>;
  capabilities?: Record<string, unknown>;
  champions?: Partial<Record<"mix" | "manual", { tags?: string; positive_tags?: string; negative_tags?: string } | null>>;
  exports?: { positive_tags: string; negative_tags: string; tags: string } | null;
  presets?: StyleTuningPreset[];
  phase_guidance?: { regions?: { recommended_images: number; minimum_images: number }; artists?: { recommended_high_rated_artists: number; minimum_mix_artists: number }; manual?: { minimum_pool_entries: number } };
  can_undo: boolean;
  champion: { tags: string } | null;
  rankings: Array<{ artist_id?: string; tag?: string; score?: number; rating?: number; mean_stars?: number | null; predicted_stars?: number; uncertainty?: number; lower_stars?: number; upper_stars?: number; evaluated?: boolean }>;
}
export interface StyleTuningMutation { expected_revision: number; idempotency_key: string }
export interface StyleTuningApiClient {
  getWorkspaceCatalog(): Promise<{ catalog: StyleTuningCatalog | null; source: string; total: number; excluded_count: number; limitations: string[] }>;
  startAtlasImport(input: { idempotency_key: string }): Promise<StyleAtlasImport>;
  getAtlasImport(id: string): Promise<StyleAtlasImport>;
  cancelAtlasImport(id: string): Promise<StyleAtlasImport>;
  getAtlasCatalog(id: string): Promise<{ catalog: StyleTuningCatalog; provenance: Record<string, unknown> }>;

  listSessions(): Promise<StyleTuningSessionSummary[]>;
  createSession(input: StyleTuningCreate): Promise<StyleTuningSession>;
  forkSession?(id: string, input: StyleTuningFork): Promise<StyleTuningSession>;
  getHistory?(id: string): Promise<Array<Record<string, unknown>>>;
  getPresets?(id: string): Promise<StyleTuningPreset[]>;
  savePreset?(id: string, input: StyleTuningMutation & { name: string }): Promise<StyleTuningSession>;
  getSession(id: string): Promise<StyleTuningSession>;
  nextPair(id: string, input: StyleTuningMutation & { action: "next" | "resume"; accept_metered_generation: boolean; batch_size?: number }): Promise<StyleTuningSession>;
  ratePair(id: string, input: StyleTuningMutation & ({ pair_id: string; left: number; right: number } | { batch_id: string; ratings: Record<string, number | null> })): Promise<StyleTuningSession>;
  skipPair(id: string, input: StyleTuningMutation & ({ pair_id: string } | { batch_id: string })): Promise<StyleTuningSession>;
  undo(id: string, input: StyleTuningMutation): Promise<StyleTuningSession>;
  setPhase(id: string, input: StyleTuningMutation & { phase: StyleTuningPhase }): Promise<StyleTuningSession>;
}

export interface StyleAtlasImport {
  import_id: string;
  status: string;
  current_file?: string | null;
  received_bytes: number;
  total_bytes?: number | null;
  files: Array<{ name: string; url: string; expected_bytes?: number; received_bytes: number; status: string; sha256?: string }>;
  summary?: Record<string, unknown> | null;
  provenance?: Record<string, unknown> | null;
  error?: string | { code: string; message: string; retryable: boolean } | null;
  cancel_requested?: boolean;
}
