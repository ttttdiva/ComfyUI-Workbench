import type { Job } from "./types";
import type { CoreStudioApiClient } from "./coreTypes";
import type { ImageGenerationApiClient } from "./imageGenerationTypes";

export interface StyleReferenceBinding {
  asset_id: string;
  checksum: string;
  role: "vibe" | "style";
  strength: number;
  information_extracted: number;
}
export interface StyleBinding {
  version: "style-binding.v1";
  preset?: { preset_id: string; revision: number; checksum: string } | null;
  image_model_selection_id?: string | null;
  references: StyleReferenceBinding[];
  loras: Array<{ adapter_id: string; checksum: string; strength_model: number; strength_clip: number }>;
}
export interface StyleComparisonInput {
  source_preview_id: string;
  source_combination_id: string;
  styles: Array<{ component_id: string; component_revision_id: string }>;
  image_seeds: string[];
  comparison_mode: "same_model" | "recipe";
  preservation: "prompt" | "reference";
  idempotency_key: string;
}
export interface StyleSubmitInput {
  cell_ids: string[];
  action: "generate" | "same_seed" | "new_seed" | "resume";
  expected_attempt_id?: string;
  accept_metered_generation: boolean;
  idempotency_key: string;
}
export interface StyleAttempt {
  attempt_id: string;
  ordinal: number;
  image_seed: string;
  parent_attempt_id?: string | null;
  run_id?: string | null;
  created_at: string;
  dispatch_pending: boolean;
  job?: Job;
}
export interface StyleCell {
  cell_id: string;
  ordinal: number;
  style_label: string;
  style_component_id: string;
  style_revision_id: string;
  style_checksum: string;
  style_index: number;
  seed_index: number;
  image_seed: string;
  combination_id: string;
  mechanisms: string[];
  model_selection_id: string;
  model_label?: string;
  positive_prompt: string;
  negative_prompt: string;
  requires_metered_confirmation: boolean;
  attempts: StyleAttempt[];
}
export interface StyleComparison {
  comparison_id: string;
  source_preview_id: string;
  source_combination_id: string;
  derived_preview_id: string;
  fixed_snapshot_checksum: string;
  checksum: string;
  comparison_mode: "same_model" | "recipe";
  preservation: "prompt" | "reference";
  image_seeds: string[];
  created_at: string;
  warnings: string[];
  cells: StyleCell[];
}
export type StyleComparisonSummary = Omit<StyleComparison, "cells"> & { cell_count: number };
export interface StyleComparisonClient {
  core: CoreStudioApiClient;
  image: ImageGenerationApiClient;
  enableProgram(sourceProgramRevisionId: string): Promise<{ program_id: string }>;
  list(): Promise<StyleComparisonSummary[]>;
  get(id: string): Promise<StyleComparison>;
  create(input: StyleComparisonInput): Promise<StyleComparison>;
  submit(id: string, input: StyleSubmitInput): Promise<StyleComparison>;
}
