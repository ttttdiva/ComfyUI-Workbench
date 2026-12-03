import type { Job } from "./api/types";
import type { PipelineRun } from "./api/pipelineTypes";
import type { VideoJob } from "./api/videoTypes";

/** Stable local-storage key for the user-facing completion sound preference. */
export const COMPLETION_SOUND_STORAGE_KEY = "generation-studio:completion-sound";

/** Terminal states mean that there is no more work for the user to wait for. */
export const COMPLETION_TERMINAL_STATUSES = Object.freeze([
  "succeeded",
  "failed",
  "cancelled",
  "quarantined",
] as const);

export type CompletionTerminalStatus = (typeof COMPLETION_TERMINAL_STATUSES)[number];

/** The statuses intentionally stay string-based at this boundary. */
export type CompletionStatus = string;

export function isCompletionTerminalStatus(status: unknown): status is CompletionTerminalStatus {
  return typeof status === "string" && (COMPLETION_TERMINAL_STATUSES as readonly string[]).includes(status);
}

/** Small Storage-shaped seam used by tests and non-browser runtimes. */
export interface CompletionSoundStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

function browserStorage(): CompletionSoundStorage | undefined {
  try {
    const candidate = (globalThis as { localStorage?: CompletionSoundStorage }).localStorage;
    return candidate;
  } catch {
    // Access to localStorage itself can throw (privacy mode, blocked origin,
    // or a test double with a throwing getter).  Preferences are optional.
    return undefined;
  }
}

function resolveStorage(storage?: CompletionSoundStorage | null): CompletionSoundStorage | undefined {
  if (storage !== undefined) return storage ?? undefined;
  return browserStorage();
}

/** Read the completion sound preference.  Missing/invalid values are OFF. */
export function readCompletionSoundEnabled(storage?: CompletionSoundStorage | null): boolean {
  try {
    return resolveStorage(storage)?.getItem(COMPLETION_SOUND_STORAGE_KEY) === "true";
  } catch {
    return false;
  }
}

/** Persist the completion sound preference without making storage mandatory. */
export function writeCompletionSoundEnabled(enabled: boolean, storage?: CompletionSoundStorage | null): void {
  try {
    resolveStorage(storage)?.setItem(COMPLETION_SOUND_STORAGE_KEY, enabled ? "true" : "false");
  } catch {
    // Storage failures must never affect a run or the surrounding UI.
  }
}

// Friendly aliases used by settings integrations that prefer get/set naming.
export const getCompletionSoundEnabled = readCompletionSoundEnabled;
export const setCompletionSoundEnabled = writeCompletionSoundEnabled;

export type CompletionObservationKind = "job" | "pipeline";

/**
 * A projection of one server-owned run suitable for transition tracking.
 * `identity` is deliberately namespaced so a pipeline id can never collide
 * with a core/video job id.  `id` is retained as an alias for integrations
 * that already use id-oriented projection helpers.
 */
export interface CompletionObservation {
  identity: string;
  id?: string;
  runId?: string;
  pipelineRunId?: string;
  status?: CompletionStatus;
  terminal?: boolean;
  /** Alias retained for callers that use an isTerminal predicate name. */
  isTerminal?: boolean;
  kind?: CompletionObservationKind;
}

/** Input seam also accepts compact `{ identity, status }` test/projection values. */
export type CompletionObservationInput = Partial<CompletionObservation> & { identity?: string; id?: string };

type JobStatusProjection = { id: string; status: unknown };

function jobObservation(id: string, status: unknown): CompletionObservation {
  const runId = id.trim();
  const identity = `run:${runId}`;
  const normalizedStatus = typeof status === "string" ? status : "";
  const terminal = isCompletionTerminalStatus(normalizedStatus);
  return {
    identity,
    id: identity,
    runId,
    status: normalizedStatus,
    terminal,
    isTerminal: terminal,
    kind: "job",
  };
}

/** Project either a Core Job or its VideoJob UI projection to one run id. */
export function completionObservationForJob(job: JobStatusProjection | Pick<Job, "id" | "status"> | Pick<VideoJob, "id" | "status">): CompletionObservation {
  return jobObservation(job.id, job.status);
}

/** Explicit alias for callers that start from the video projection. */
export const completionObservationForVideoJob = completionObservationForJob;

/** Project a PipelineRun with a namespaced pipeline identity. */
export function completionObservationForPipelineRun(run: Pick<PipelineRun, "pipelineRunId" | "status"> & Partial<Pick<PipelineRun, "runId">>): CompletionObservation {
  const pipelineRunId = run.pipelineRunId.trim();
  const identity = `pipeline:${pipelineRunId}`;
  const normalizedStatus = typeof run.status === "string" ? run.status : "";
  const terminal = isCompletionTerminalStatus(normalizedStatus);
  return {
    identity,
    id: identity,
    runId: run.runId,
    pipelineRunId,
    status: normalizedStatus,
    terminal,
    isTerminal: terminal,
    kind: "pipeline",
  };
}

export const completionObservationForPipeline = completionObservationForPipelineRun;

export interface CompletionObservationProjections {
  jobs?: readonly (Pick<Job, "id" | "status">)[];
  videoJobs?: readonly (Pick<VideoJob, "id" | "status">)[];
  pipelineRun?: (Pick<PipelineRun, "pipelineRunId" | "status"> & Partial<Pick<PipelineRun, "runId">>) | null;
  pipelineRuns?: readonly (Pick<PipelineRun, "pipelineRunId" | "status"> & Partial<Pick<PipelineRun, "runId">>)[];
}

function isProjectionInput(value: unknown): value is CompletionObservationProjections {
  return Boolean(value && typeof value === "object" && !Array.isArray(value));
}

function validId(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function looksLikeVideoProjection(value: unknown): boolean {
  if (!value || typeof value !== "object") return false;
  const candidate = value as Record<string, unknown>;
  // Core Jobs carry prompt/profile; VideoJobs carry label/progress.  The
  // distinction lets the positional compatibility form accept either
  // (jobs, videoJobs) or (videoJobs, jobs) without sacrificing canonical
  // Core precedence.
  return ("label" in candidate || "planId" in candidate) && !("prompt" in candidate || "profile" in candidate);
}

/**
 * Build the canonical observation list used by the App's state observer.
 * Video projections are inserted first, then Core jobs overwrite entries for
 * the same `run:<id>`, and pipeline runs are always kept under
 * `pipeline:<pipelineRunId>`.
 *
 * The object form is the preferred API.  The positional form is retained for
 * small integrations (`jobs, videoJobs, pipelineRun`) without introducing a
 * second settings or lifecycle abstraction.
 */
export function buildCompletionObservations(
  inputOrJobs: CompletionObservationProjections | readonly (Pick<Job, "id" | "status">)[] = {},
  videoJobsOrJobs: readonly (Pick<VideoJob, "id" | "status">)[] = [],
  pipelineRun?: (Pick<PipelineRun, "pipelineRunId" | "status"> & Partial<Pick<PipelineRun, "runId">>) | null,
): CompletionObservation[] {
  const projections = isProjectionInput(inputOrJobs)
    ? inputOrJobs
    : { jobs: inputOrJobs, videoJobs: videoJobsOrJobs, pipelineRun };
  let coreJobs: readonly JobStatusProjection[] = projections.jobs ?? [];
  let projectedVideoJobs: readonly JobStatusProjection[] = projections.videoJobs ?? [];
  if (!isProjectionInput(inputOrJobs)) {
    const firstLooksVideo = coreJobs.some(looksLikeVideoProjection);
    const secondLooksVideo = projectedVideoJobs.some(looksLikeVideoProjection);
    if (firstLooksVideo && !secondLooksVideo) {
      [coreJobs, projectedVideoJobs] = [projectedVideoJobs, coreJobs];
    }
  }
  const byIdentity = new Map<string, CompletionObservation>();

  // Video jobs are a view projection and can duplicate Core jobs.  Insert
  // them first so the canonical Core state wins below.
  for (const job of projectedVideoJobs) {
    if (validId(job?.id)) byIdentity.set(`run:${job.id.trim()}`, completionObservationForVideoJob(job));
  }
  for (const job of coreJobs) {
    if (validId(job?.id)) byIdentity.set(`run:${job.id.trim()}`, completionObservationForJob(job));
  }
  const pipelineRuns = [
    ...(projections.pipelineRuns ?? []),
    ...(projections.pipelineRun ? [projections.pipelineRun] : []),
  ];
  for (const run of pipelineRuns) {
    if (validId(run?.pipelineRunId)) byIdentity.set(`pipeline:${run.pipelineRunId.trim()}`, completionObservationForPipelineRun(run));
  }
  return Array.from(byIdentity.values());
}

export interface CompletionObserverEntry {
  armed: boolean;
  consumed: boolean;
  lastTerminal: boolean;
}

interface CompletionLedgerEntry extends CompletionObserverEntry {
  /** True after at least one snapshot has established this run's baseline. */
  seen: boolean;
}

export interface CompletionSoundPlayerLike {
  play(): void | Promise<void>;
}

export interface CompletionObserverOptions {
  player?: CompletionSoundPlayerLike;
  /** Optional callback for hosts that want to own player invocation. */
  onCompletion?: (observation: CompletionObservationInput) => void | Promise<void>;
  /** Alias accepted for event-oriented integrations. */
  onTerminal?: (observation: CompletionObservationInput) => void | Promise<void>;
}

export interface CompletionObserver {
  /** Arm only a user-created run; unknown/historical runs remain silent. */
  armUserStarted(identity: string): boolean;
  /**
   * Re-arm an explicitly retried run. Poll/reload paths never call this, so
   * a terminal history snapshot cannot accidentally become a new attempt.
   */
  retryUserStarted(observation: CompletionObservationInput): boolean;
  /** Permanently claim an unseen projection as historical baseline. */
  baseline(observation: CompletionObservationInput): void;
  /** Observe state snapshots; a terminal edge can be consumed at most once. */
  observe(observations: readonly CompletionObservationInput[], enabled: boolean): void;
  /** Read-only snapshot seam for focused tests and diagnostics. */
  get(identity: string): CompletionObserverEntry | undefined;
  /** Clear this in-memory observer when its owning App instance is disposed. */
  reset(): void;
}

function observationIdentity(observation: CompletionObservationInput): string | undefined {
  if (observation && typeof observation.identity === "string" && observation.identity.trim()) return observation.identity;
  if (observation && typeof observation.id === "string" && observation.id.trim()) return observation.id;
  return undefined;
}

function observationTerminal(observation: CompletionObservationInput): boolean {
  if (typeof observation?.terminal === "boolean") return observation.terminal;
  if (typeof observation?.isTerminal === "boolean") return observation.isTerminal;
  return isCompletionTerminalStatus(observation?.status);
}

function safeInvoke(callback: ((observation: CompletionObservationInput) => void | Promise<void>) | undefined, observation: CompletionObservationInput): void {
  if (!callback) return;
  try {
    // Promise.resolve adopts a returned thenable and catches asynchronous
    // player/callback failures without creating an unhandled rejection.
    void Promise.resolve(callback(observation)).catch(() => undefined);
  } catch {
    // A notification failure is deliberately non-fatal to run state.
  }
}

/** Create a one-shot, in-memory transition observer. */
export function createCompletionObserver(
  options: CompletionObserverOptions | CompletionSoundPlayerLike = {},
): CompletionObserver {
  const config: CompletionObserverOptions = typeof options === "object" && options !== null && "play" in options
    ? { player: options as CompletionSoundPlayerLike }
    : options as CompletionObserverOptions;
  const ledger = new Map<string, CompletionLedgerEntry>();
  const callback = config.onCompletion ?? config.onTerminal;

  const play = (observation: CompletionObservationInput, enabled: boolean): void => {
    if (!enabled) return;
    safeInvoke(callback, observation);
    if (!config.player) return;
    try {
      void Promise.resolve(config.player.play()).catch(() => undefined);
    } catch {
      // Audio is a best-effort affordance and must never fail a generation.
    }
  };

  const recordBaseline = (observation: CompletionObservationInput): void => {
    const identity = observationIdentity(observation);
    if (!identity || ledger.has(identity)) return;
    const terminal = observationTerminal(observation);
    // History/hydration owns the first observation for an identity. A later
    // user-start callback may carry the same id after an idempotency replay;
    // keep that already-observed identity permanently silent.
    ledger.set(identity, { armed: false, consumed: true, lastTerminal: terminal, seen: true });
  };

  const observe = (observations: readonly CompletionObservationInput[], enabled: boolean): void => {
    for (const observation of observations) {
      const identity = observationIdentity(observation);
      if (!identity) continue;
      const terminal = observationTerminal(observation);
      const entry = ledger.get(identity);

      // Unknown state is historical by default.  This fail-closed baseline
      // is what suppresses sounds for page-load hydration/reconnect data.
      if (!entry) {
        recordBaseline(observation);
        continue;
      }
      if (!entry.armed) {
        // Historical baselines are permanently silent. Keep the latest
        // terminal bit only for diagnostics; this never changes eligibility.
        entry.lastTerminal = terminal;
        entry.consumed = true;
        continue;
      }

      // The first snapshot after arming establishes a baseline. Even if a
      // caller races and presents a terminal response first, it is silent.
      // This keeps response replay/already-completed results fail-closed; the
      // notification boundary remains an observed non-terminal -> terminal
      // transition in canonical App state.
      if (!entry.seen) {
        entry.seen = true;
        entry.lastTerminal = terminal;
        if (terminal) entry.consumed = true;
        continue;
      }
      if (entry.consumed) {
        entry.lastTerminal = terminal;
        continue;
      }
      if (!entry.lastTerminal && terminal) {
        // Consume before invoking user code/audio.  Re-entrant renders or a
        // rejected player promise therefore cannot re-arm this identity.
        entry.consumed = true;
        entry.lastTerminal = true;
        play(observation, enabled);
        continue;
      }
      entry.lastTerminal = terminal;
    }
  };

  return {
    armUserStarted(identity: string): boolean {
      if (typeof identity !== "string" || !identity.trim()) return false;
      const existing = ledger.get(identity);
      if (existing) return false;
      ledger.set(identity, {
        armed: true,
        consumed: false,
        lastTerminal: false,
        seen: false,
      });
      return true;
    },

    retryUserStarted(observation: CompletionObservationInput): boolean {
      const identity = observationIdentity(observation);
      if (!identity) return false;
      const existing = ledger.get(identity);
      // A retry is a new user-start boundary only after the previous attempt
      // has been consumed (or after a restored terminal run is explicitly
      // retried). Duplicate retry responses while the attempt is still active
      // must not reset its transition ledger.
      if (existing && existing.armed && !existing.consumed) return false;
      const terminal = observationTerminal(observation);
      ledger.set(identity, {
        armed: true,
        consumed: terminal,
        lastTerminal: terminal,
        // The retry response itself is the new attempt's baseline. A queued
        // response therefore arms the following non-terminal -> terminal edge
        // without waiting for another render to establish a baseline.
        seen: true,
      });
      return true;
    },

    baseline(observation: CompletionObservationInput): void {
      recordBaseline(observation);
    },

    observe(observations: readonly CompletionObservationInput[], enabled: boolean): void {
      observe(observations, enabled);
    },

    get(identity: string): CompletionObserverEntry | undefined {
      const entry = ledger.get(identity);
      return entry ? { armed: entry.armed, consumed: entry.consumed, lastTerminal: entry.lastTerminal } : undefined;
    },

    reset(): void {
      ledger.clear();
    },
  };
}

/** Lightweight AudioContext-shaped seam; unknown return keeps native/fake contexts assignable. */
export type AudioContextFactory = () => unknown;

interface RawAudioContext {
  currentTime?: number;
  state?: string;
  destination?: unknown;
  resume?: () => unknown;
  createOscillator?: () => unknown;
  createGain?: () => unknown;
}

interface RawOscillator {
  type?: string;
  frequency?: { setValueAtTime?: (value: number, when: number) => unknown };
  connect?: (...args: never[]) => unknown;
  start?: (when?: number) => unknown;
  stop?: (when?: number) => unknown;
}

interface RawGain {
  gain?: {
    setValueAtTime?: (value: number, when: number) => unknown;
    exponentialRampToValueAtTime?: (value: number, when: number) => unknown;
  };
  connect?: (...args: never[]) => unknown;
}

export const COMPLETION_SOUND_FREQUENCY_HZ = 660;
export const COMPLETION_SOUND_DURATION_SECONDS = 0.13;

function defaultAudioContextFactory(): unknown {
  try {
    const scope = globalThis as Record<string, unknown>;
    const constructor = scope.AudioContext ?? scope.webkitAudioContext;
    if (typeof constructor !== "function") return undefined;
    return Reflect.construct(constructor, []);
  } catch {
    return undefined;
  }
}

export interface CompletionSoundPlayer {
  prepare(): Promise<void>;
  play(): Promise<void>;
}

/**
 * Build a neutral 660Hz/130ms chime with no binary assets or dependencies.
 * Context construction, resume, node creation, and playback are all best
 * effort: every public method resolves, even when audio is unavailable.
 */
export function createCompletionSoundPlayer(
  options: { audioContextFactory?: AudioContextFactory } | AudioContextFactory = {},
): CompletionSoundPlayer {
  const factory = typeof options === "function" ? options : options.audioContextFactory ?? defaultAudioContextFactory;
  let context: RawAudioContext | undefined;

  // Construct lazily from a gesture rather than during React render. Some
  // browsers reject AudioContext construction before activation; retrying the
  // factory later lets the same user gesture recover without affecting runs.
  const ensureContext = (): RawAudioContext | undefined => {
    if (context && context.state !== "closed") return context;
    try {
      const candidate = factory();
      if (candidate && typeof candidate === "object") {
        context = candidate as RawAudioContext;
        return context;
      }
    } catch {
      // Audio is optional; a later gesture may make construction possible.
    }
    context = undefined;
    return undefined;
  };

  let preparePromise: Promise<void> | undefined;
  const prepare = (): Promise<void> => {
    const current = ensureContext();
    if (!current || current.state === "closed" || current.state === "running") return Promise.resolve();
    if (preparePromise) return preparePromise;
    // Queue one attempt at a time, but retain only the in-flight promise. A
    // later pointer/key gesture must be able to retry after a browser has
    // granted user activation, including after a context is re-suspended.
    const attempt = (async () => {
      try {
        if (typeof current.resume === "function") await Promise.resolve(current.resume());
      } catch {
        // Suspended/blocked contexts are expected on browsers without a
        // user-activation grant. Keep the generation path unaffected.
      }
    })();
    preparePromise = attempt;
    void attempt.then(
      () => { if (preparePromise === attempt) preparePromise = undefined; },
      () => { if (preparePromise === attempt) preparePromise = undefined; },
    );
    return attempt;
  };

  const play = async (): Promise<void> => {
    try {
      const current = ensureContext();
      if (!current || current.state === "closed") return;
      await prepare();
      const prepared = ensureContext();
      if (!prepared || prepared.state === "closed") return;
      if (prepared.state === "suspended") return;
      if (typeof prepared.createOscillator !== "function" || typeof prepared.createGain !== "function") return;

      const oscillator = await Promise.resolve(prepared.createOscillator()) as RawOscillator;
      const gain = await Promise.resolve(prepared.createGain()) as RawGain;
      const now = typeof prepared.currentTime === "number" && Number.isFinite(prepared.currentTime) ? prepared.currentTime : 0;
      const end = now + COMPLETION_SOUND_DURATION_SECONDS;
      if (oscillator && typeof oscillator === "object") {
        oscillator.type = "sine";
        await Promise.resolve(oscillator.frequency?.setValueAtTime?.(COMPLETION_SOUND_FREQUENCY_HZ, now));
      }
      if (gain && typeof gain === "object") {
        await Promise.resolve(gain.gain?.setValueAtTime?.(0.0001, now));
        await Promise.resolve(gain.gain?.exponentialRampToValueAtTime?.(0.12, now + 0.015));
        await Promise.resolve(gain.gain?.exponentialRampToValueAtTime?.(0.0001, end));
      }
      if (typeof oscillator?.connect === "function" && gain) {
        await Promise.resolve((oscillator.connect as (destination: unknown) => unknown)(gain));
      }
      if (typeof gain?.connect === "function" && prepared.destination !== undefined) {
        await Promise.resolve((gain.connect as (destination: unknown) => unknown)(prepared.destination));
      }
      await Promise.resolve(oscillator?.start?.(now));
      await Promise.resolve(oscillator?.stop?.(end));
    } catch {
      // Audio playback is intentionally non-fatal and best effort.
    }
  };

  return { prepare, play };
}
