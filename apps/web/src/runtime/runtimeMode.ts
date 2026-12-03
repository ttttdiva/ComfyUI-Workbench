/**
 * Runtime selection is deliberately decided at the host boundary.
 *
 * The production entry must never become a fake/simulation host because a
 * developer flag leaked into the environment. Simulation is opt-in and is
 * only available from the explicit test/simulation Vite modes together with
 * `VITE_USE_FAKE_API=true`.
 */

export type StudioRuntimeKind = "production" | "simulation";

export interface StudioRuntimeEnv {
  readonly VITE_USE_FAKE_API?: unknown;
  readonly VITE_ENABLE_FAKE_LLM?: unknown;
  readonly [key: string]: unknown;
}

function isEnabled(value: unknown): boolean {
  // Vite exposes env values as strings. Do not coerce arbitrary truthy
  // values: a malformed flag must fail closed rather than enabling fakes.
  return value === "true";
}

/**
 * Resolve the only two supported browser hosts.
 *
 * `VITE_ENABLE_FAKE_LLM` is retained as a compatibility guard for older
 * local configurations, but it never enables a simulation host by itself.
 */
export function resolveStudioRuntimeKind(mode: string | undefined, env: StudioRuntimeEnv = {}): StudioRuntimeKind {
  const simulationMode = mode === "test" || mode === "simulation";
  const fakeApiEnabled = isEnabled(env.VITE_USE_FAKE_API);
  const fakeLlmEnabled = isEnabled(env.VITE_ENABLE_FAKE_LLM);

  if (!simulationMode && (fakeApiEnabled || fakeLlmEnabled)) {
    throw new Error("Fake runtime flags are only permitted in test or simulation mode.");
  }

  return simulationMode && fakeApiEnabled ? "simulation" : "production";
}

