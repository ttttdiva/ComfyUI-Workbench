export type CreativeMemoryVerdict = "positive" | "negative" | "mixed" | "neutral" | "accepted" | "rejected";
export type CreativeMemoryPreference = "a" | "b" | "tie";
export type CreativeMemoryLessonStatus = "active" | "stale" | "deprecated";

export interface CreativeMemoryFacet {
  label: string;
  canonical?: string;
  description?: string;
  synonyms?: string[];
  related?: string[];
  category?: string | null;
  concept_id?: string;
  goal_facet_id?: string;
}

export interface CreativeMemoryGoal {
  goal_id: string;
  title: string;
  description: string;
  modality: "image" | "video" | "mixed";
  status: "active" | "accepted" | "rejected" | "archived";
  revision: number;
  facets: CreativeMemoryFacet[];
  created_at: string;
  updated_at: string;
}

export interface CreativeMemoryIntervention {
  intervention_id: string;
  kind: string;
  semantic_concept: string;
  exact_text?: string | null;
  canonical_ref_type?: string | null;
  canonical_ref_id?: string | null;
  snapshot?: Record<string, unknown>;
  deprecated: boolean;
  do_not_use: boolean;
}

export interface CreativeMemoryEvidenceItem {
  evidence_id: string;
  facet: string;
  verdict: CreativeMemoryVerdict;
  intervention_id?: string | null;
  intervention?: CreativeMemoryIntervention | null;
  confidence: number;
  quality: string;
  evaluator_type?: string;
  context_match: boolean;
  context_mismatch: string[];
  source_goal_id: string;
  source_attempt_id?: string | null;
  source_run_id?: string | null;
  source_output_version_id?: string | null;
}

export interface CreativeMemoryLesson {
  lesson_id: string;
  statement: string;
  facet_canonicals: string[];
  supporting_evidence_ids?: string[];
  contradictory_evidence_ids?: string[];
  applicable_context: Record<string, unknown>;
  confidence: number;
  status: CreativeMemoryLessonStatus;
  pinned: boolean;
  do_not_use: boolean;
  revision: number;
  memory_scope?: { kind: string; ref_id?: string | null };
  provenance?: Record<string, unknown>;
  updated_at: string;
}

export interface CreativeMemoryRetrieval {
  facets: string[];
  positive: CreativeMemoryEvidenceItem[];
  negative: CreativeMemoryEvidenceItem[];
  mixed_or_contradictory: CreativeMemoryEvidenceItem[];
  lessons: CreativeMemoryLesson[];
  context_mismatch: Array<{ evidence_id: string; facet: string; mismatch: string[] }>;
  unconfirmed_facets: string[];
}

export interface CreativeMemoryCandidate {
  kind: "proven" | "variation" | "explore";
  title: string;
  prompt_fragment: string;
  rationale: string;
  evidence_ids: string[];
  lesson_ids: string[];
  intervention_ids: string[];
}

export interface CreativeMemoryCandidateResult {
  candidates: CreativeMemoryCandidate[];
  source: "llm" | "fallback";
  provider_id?: string | null;
  model_id?: string | null;
  revision_id?: string | null;
  memory_context: Record<string, unknown>;
}

export interface CreativeMemoryLessonSuggestion {
  statement: string;
  facet_canonicals: string[];
  supporting_evidence_ids: string[];
  contradictory_evidence_ids: string[];
  applicable_context: Record<string, unknown>;
  source: "llm" | "fallback";
  provider_id?: string | null;
  model_id?: string | null;
  revision_id?: string | null;
}

export interface CreativeMemoryClaim {
  facet: CreativeMemoryFacet;
  verdict: CreativeMemoryVerdict;
  text?: string;
  desired_change?: string | null;
  confidence?: number;
  intervention_ids?: string[];
}

export interface CreativeMemoryFeedbackEvent {
  feedback_id: string;
  goal_id: string;
  attempt_id?: string | null;
  raw_text: string;
  evaluator_type: string;
  parser_provider?: string | null;
  parser_model?: string | null;
  parser_revision?: string | null;
  parser_confidence?: number | null;
  evidence_quality?: string;
  status: "active" | "superseded" | "deleted";
  created_at: string;
  claims?: Array<Record<string, unknown>>;
}

export interface CreativeMemoryAttempt {
  attempt_id: string;
  goal_id: string;
  run_id?: string | null;
  output_version_id?: string | null;
  modality: "image" | "video";
  final_prompt_snapshot: string;
  negative_prompt_snapshot: string;
  context: Record<string, unknown>;
  intervention_ids: string[];
  used_memory_ids: string[];
  exploration_intervention_ids: string[];
  intervention_sources?: Record<string, string>;
}

export interface CreativeMemoryApiClient {
  listGoals(): Promise<CreativeMemoryGoal[]>;
  createGoal(input: Omit<CreativeMemoryGoal, "goal_id" | "revision" | "created_at" | "updated_at">): Promise<CreativeMemoryGoal>;
  updateGoal(goalId: string, input: { title: string; description?: string; modality: "image" | "video" | "mixed"; facets: CreativeMemoryFacet[]; status?: CreativeMemoryGoal["status"] }): Promise<CreativeMemoryGoal>;
  extractGoal(text: string): Promise<{ title: string; description: string; modality: string; facets: CreativeMemoryFacet[]; source: string }>;
  createIntervention(input: Record<string, unknown>): Promise<CreativeMemoryIntervention>;
  updateIntervention(id: string, patch: { deprecated?: boolean; do_not_use?: boolean }): Promise<CreativeMemoryIntervention>;
  linkAttempt(input: Record<string, unknown>): Promise<CreativeMemoryAttempt>;
  parseFeedback(rawText: string, facets: CreativeMemoryFacet[], interventionIds?: string[]): Promise<{ claims: CreativeMemoryClaim[]; source: string; confidence: number; provider_id?: string | null; model_id?: string | null; revision_id?: string | null }>;
  recordFeedback(input: Record<string, unknown>): Promise<CreativeMemoryFeedbackEvent>;
  correctFeedback(feedbackId: string, input: Record<string, unknown>): Promise<CreativeMemoryFeedbackEvent>;
  listFeedback(goalId?: string): Promise<CreativeMemoryFeedbackEvent[]>;
  recordPairwise(input: Record<string, unknown>): Promise<Record<string, unknown>>;
  retrieve(context: Record<string, unknown>): Promise<CreativeMemoryRetrieval>;
  promptCandidates(context: Record<string, unknown>): Promise<CreativeMemoryCandidateResult>;
  suggestLesson(context: Record<string, unknown>): Promise<CreativeMemoryLessonSuggestion>;
  listLessons(): Promise<CreativeMemoryLesson[]>;
  createLesson(input: Record<string, unknown>): Promise<CreativeMemoryLesson>;
  updateLesson(id: string, patch: Record<string, unknown>): Promise<CreativeMemoryLesson>;
  mergeLessons(input: { lesson_ids: string[]; statement: string; memory_scope?: { kind: string; ref_id?: string | null }; deprecate_sources?: boolean }): Promise<{ lesson: CreativeMemoryLesson; source_lesson_ids: string[]; sources_deprecated: boolean }>;
  splitLesson(id: string, input: { parts: Array<{ statement: string; facet_canonicals?: string[]; supporting_evidence_ids?: string[]; contradictory_evidence_ids?: string[]; memory_scope?: { kind: string; ref_id?: string | null } }>; deprecate_source?: boolean }): Promise<{ lessons: CreativeMemoryLesson[]; source_lesson_id: string; source_deprecated: boolean }>;
  deleteLesson(id: string): Promise<{ lesson: CreativeMemoryLesson; deleted: boolean; hard_deleted: boolean }>;
  interventionMemory(id: string): Promise<Record<string, unknown>>;
  updateAttribution(id: string, patch: { direction?: "positive" | "negative" | "mixed" | "neutral"; confidence?: number; status?: "hypothesis" | "confirmed" | "rejected" | "deprecated" }): Promise<Record<string, unknown>>;
}
