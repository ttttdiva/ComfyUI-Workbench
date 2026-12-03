import { StudioApiError } from "./client";
import type { AuthTransport } from "./auth";
import type {
  CreativeMemoryApiClient, CreativeMemoryCandidateResult, CreativeMemoryFeedbackEvent,
  CreativeMemoryGoal, CreativeMemoryIntervention, CreativeMemoryLesson, CreativeMemoryLessonSuggestion, CreativeMemoryRetrieval,
  CreativeMemoryAttempt, CreativeMemoryFacet,
} from "./creativeMemoryTypes";

export interface CreativeMemoryApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
}

const record = (value: unknown): Record<string, unknown> => value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};

function wireFacet(facet: CreativeMemoryFacet): Record<string, unknown> {
  return { label: facet.label, ...(facet.canonical ? { canonical: facet.canonical } : {}), description: facet.description ?? "", synonyms: facet.synonyms ?? [], related: facet.related ?? [], category: facet.category ?? null };
}
function wireGoalInput(input: Record<string, unknown>): Record<string, unknown> {
  return { ...input, ...(Array.isArray(input.facets) ? { facets: (input.facets as CreativeMemoryFacet[]).map(wireFacet) } : {}) };
}
function wirePairwiseInput(input: Record<string, unknown>): Record<string, unknown> {
  if (!Array.isArray(input.facets)) return input;
  return { ...input, facets: input.facets.map((raw) => { const row = record(raw); return { ...row, facet: wireFacet(record(row.facet) as unknown as CreativeMemoryFacet) }; }) };
}

export function createHttpCreativeMemoryApiClient(options: CreativeMemoryApiClientOptions = {}): CreativeMemoryApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    headers.set("Accept", "application/json");
    if (init?.body) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { ...init, headers });
    if (!response.ok) {
      let payload: unknown;
      try { payload = await response.json(); } catch { payload = undefined; }
      const detail = record(record(payload).detail);
      const message = typeof detail.message === "string" ? detail.message : "Creative Memory request failed";
      throw new StudioApiError(response.status, response.status === 403 ? "forbidden" : response.status === 404 ? "not_found" : response.status === 409 ? "conflict" : response.status === 422 ? "invalid_request" : "request_error", message, response.status >= 500);
    }
    return await response.json() as T;
  }
  return {
    listGoals: () => request<CreativeMemoryGoal[]>("/api/v1/creative-memory/goals"),
    createGoal: (input) => request<CreativeMemoryGoal>("/api/v1/creative-memory/goals", { method: "POST", body: JSON.stringify(wireGoalInput(input as unknown as Record<string, unknown>)) }),
    updateGoal: (goalId, input) => request<CreativeMemoryGoal>(`/api/v1/creative-memory/goals/${encodeURIComponent(goalId)}`, { method: "PUT", body: JSON.stringify(wireGoalInput(input as unknown as Record<string, unknown>)) }),
    extractGoal: (text) => request("/api/v1/creative-memory/assistant/extract-goal", { method: "POST", body: JSON.stringify({ text }) }),
    createIntervention: (input) => request<CreativeMemoryIntervention>("/api/v1/creative-memory/interventions", { method: "POST", body: JSON.stringify(input) }),
    updateIntervention: (id, patch) => request<CreativeMemoryIntervention>(`/api/v1/creative-memory/interventions/${encodeURIComponent(id)}`, { method: "PATCH", body: JSON.stringify(patch) }),
    linkAttempt: (input) => request<CreativeMemoryAttempt>("/api/v1/creative-memory/attempts", { method: "POST", body: JSON.stringify(input) }),
    parseFeedback: (rawText, facets, interventionIds = []) => request("/api/v1/creative-memory/assistant/parse-feedback", { method: "POST", body: JSON.stringify({ raw_text: rawText, goal_facets: facets.map(wireFacet), intervention_ids: interventionIds }) }),
    recordFeedback: (input) => request<CreativeMemoryFeedbackEvent>("/api/v1/creative-memory/feedback", { method: "POST", body: JSON.stringify(input) }),
    correctFeedback: (feedbackId, input) => request<CreativeMemoryFeedbackEvent>(`/api/v1/creative-memory/feedback/${encodeURIComponent(feedbackId)}/corrections`, { method: "POST", body: JSON.stringify({ feedback: input }) }),
    listFeedback: (goalId) => request<CreativeMemoryFeedbackEvent[]>(`/api/v1/creative-memory/feedback${goalId ? `?goal_id=${encodeURIComponent(goalId)}` : ""}`),
    recordPairwise: (input) => request<Record<string, unknown>>("/api/v1/creative-memory/pairwise", { method: "POST", body: JSON.stringify(wirePairwiseInput(input)) }),
    retrieve: (context) => request<CreativeMemoryRetrieval>("/api/v1/creative-memory/retrieve", { method: "POST", body: JSON.stringify(context) }),
    promptCandidates: (context) => request<CreativeMemoryCandidateResult>("/api/v1/creative-memory/prompt-candidates", { method: "POST", body: JSON.stringify({ context }) }),
    suggestLesson: (context) => request<CreativeMemoryLessonSuggestion>("/api/v1/creative-memory/assistant/suggest-lesson", { method: "POST", body: JSON.stringify({ context }) }),
    listLessons: () => request<CreativeMemoryLesson[]>("/api/v1/creative-memory/lessons"),
    createLesson: (input) => request<CreativeMemoryLesson>("/api/v1/creative-memory/lessons", { method: "POST", body: JSON.stringify(input) }),
    updateLesson: (id, patch) => request<CreativeMemoryLesson>(`/api/v1/creative-memory/lessons/${encodeURIComponent(id)}`, { method: "PATCH", body: JSON.stringify(patch) }),
    mergeLessons: (input) => request(`/api/v1/creative-memory/lessons/merge`, { method: "POST", body: JSON.stringify(input) }),
    splitLesson: (id, input) => request(`/api/v1/creative-memory/lessons/${encodeURIComponent(id)}/split`, { method: "POST", body: JSON.stringify(input) }),
    deleteLesson: (id) => request(`/api/v1/creative-memory/lessons/${encodeURIComponent(id)}`, { method: "DELETE" }),
    interventionMemory: (id) => request<Record<string, unknown>>(`/api/v1/creative-memory/interventions/${encodeURIComponent(id)}/memory`),
    updateAttribution: (id, patch) => request<Record<string, unknown>>(`/api/v1/creative-memory/attributions/${encodeURIComponent(id)}`, { method: "PATCH", body: JSON.stringify(patch) }),
  };
}
