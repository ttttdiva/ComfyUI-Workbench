import { createHttpCoreApiClient } from "./coreClient";
import { createHttpImageGenerationApiClient } from "./imageGenerationClient";
import { normalizeImageGenerationJob } from "./imageGenerationClient";
import type { StyleComparison, StyleComparisonClient, StyleComparisonSummary, StyleAttempt, StyleCell } from "./styleComparisonTypes";

type Request = <T>(path: string, init?: RequestInit) => Promise<T>;
const base = "/api/v1/variation-style-comparisons";
const idPattern = /^vsc_[A-Za-z0-9_-]{8,160}$/;

function path(id: string): string {
  if (!idPattern.test(id)) throw new Error("Style比較IDが不正です。");
  return `${base}/${encodeURIComponent(id)}`;
}
type WireAttempt = Omit<StyleAttempt, "job"> & { job?: Record<string, unknown> | null };
type WireComparison = Omit<StyleComparison, "cells"> & { cells: Array<Omit<StyleCell, "attempts"> & { attempts: WireAttempt[] }> };

function map(value: WireComparison): StyleComparison {
  if (!idPattern.test(value.comparison_id) || !Array.isArray(value.cells)) throw new Error("Style比較の応答が不正です。");
  return { ...value, cells: value.cells.map((cell) => ({ ...cell, attempts: cell.attempts.map((attempt) => ({
    ...attempt,
    job: attempt.job ? normalizeImageGenerationJob(attempt.job) : undefined,
  })) })) };
}
/** Existing Variation HTTP transport owns authentication, scope and errors. */
export function createStyleComparisonClient(request: Request, options: { baseUrl?: string; getToken?: () => string | undefined; fetchImpl?: typeof fetch; auth?: { fetch?: typeof fetch } } = {}): StyleComparisonClient {
  const transport = { baseUrl: options.baseUrl, getToken: options.getToken, fetchImpl: options.auth?.fetch ?? options.fetchImpl };
  return {
    core: createHttpCoreApiClient(transport),
    image: createHttpImageGenerationApiClient(transport),
    enableProgram: (id) => request(`${base}/enable-style-program`, { method: "POST", body: JSON.stringify({ source_program_revision_id: id }) }),
    list: () => request<StyleComparisonSummary[]>(base),
    get: async (id) => map(await request<WireComparison>(path(id))),
    create: async (input) => map(await request<WireComparison>(base, { method: "POST", body: JSON.stringify(input) })),
    submit: async (id, input) => map(await request<WireComparison>(`${path(id)}/submit`, { method: "POST", body: JSON.stringify(input) })),
  };
}
