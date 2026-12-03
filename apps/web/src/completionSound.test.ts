import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  COMPLETION_SOUND_DURATION_SECONDS,
  COMPLETION_SOUND_FREQUENCY_HZ,
  COMPLETION_SOUND_STORAGE_KEY,
  COMPLETION_TERMINAL_STATUSES,
  buildCompletionObservations,
  completionObservationForJob,
  completionObservationForPipelineRun,
  createCompletionObserver,
  createCompletionSoundPlayer,
  isCompletionTerminalStatus,
  readCompletionSoundEnabled,
  writeCompletionSoundEnabled,
} from "./completionSound";

describe("completion sound preference", () => {
  beforeEach(() => window.localStorage.clear());

  it("defaults to off and persists the existing local preference", () => {
    expect(readCompletionSoundEnabled()).toBe(false);
    writeCompletionSoundEnabled(true);
    expect(window.localStorage.getItem(COMPLETION_SOUND_STORAGE_KEY)).toBe("true");
    expect(readCompletionSoundEnabled()).toBe(true);
    writeCompletionSoundEnabled(false);
    expect(readCompletionSoundEnabled()).toBe(false);
  });

  it("fails closed when storage reads or writes throw", () => {
    const storage = {
      getItem: vi.fn(() => { throw new Error("blocked"); }),
      setItem: vi.fn(() => { throw new Error("blocked"); }),
    };
    expect(readCompletionSoundEnabled(storage)).toBe(false);
    expect(() => writeCompletionSoundEnabled(true, storage)).not.toThrow();
  });
});

function job(id: string, status: string) {
  return { id, status } as { id: string; status: never };
}

describe("completion observation projections", () => {
  it("recognizes every terminal status and keeps cancel_requested non-terminal", () => {
    for (const status of COMPLETION_TERMINAL_STATUSES) expect(isCompletionTerminalStatus(status)).toBe(true);
    expect(isCompletionTerminalStatus("cancel_requested")).toBe(false);
    expect(isCompletionTerminalStatus("running")).toBe(false);
  });

  it("deduplicates video projections in favor of Core state and namespaces pipelines", () => {
    const observations = buildCompletionObservations({
      videoJobs: [job("shared", "running"), job("video-only", "succeeded")],
      jobs: [job("shared", "succeeded"), job("core-only", "running")],
      pipelineRun: { pipelineRunId: "shared", runId: "shared", status: "succeeded" },
    });
    expect(observations.map((observation) => observation.identity)).toEqual([
      "run:shared",
      "run:video-only",
      "run:core-only",
      "pipeline:shared",
    ]);
    expect(observations.find((observation) => observation.identity === "run:shared")?.status).toBe("succeeded");
  });

  it("projects pipeline identity independently from its underlying run id", () => {
    expect(completionObservationForPipelineRun({ pipelineRunId: "p1", runId: "r1", status: "running" })).toMatchObject({
      identity: "pipeline:p1",
      id: "pipeline:p1",
      runId: "r1",
      pipelineRunId: "p1",
      terminal: false,
    });
  });

});

describe("completion observer transition ledger", () => {
  it.each(COMPLETION_TERMINAL_STATUSES)("plays once for a %s transition", (terminalStatus) => {
    const play = vi.fn();
    const observer = createCompletionObserver({ player: { play } });
    const active = completionObservationForJob(job("run-1", "running"));
    const terminal = completionObservationForJob(job("run-1", terminalStatus));
    expect(observer.armUserStarted(active.identity)).toBe(true);
    observer.observe([active], true);
    observer.observe([terminal], true);
    expect(play).toHaveBeenCalledTimes(1);
  });

  it("suppresses initial terminal history and unknown hydration fail-closed", () => {
    const play = vi.fn();
    const observer = createCompletionObserver({ player: { play } });
    const terminal = completionObservationForJob(job("history", "succeeded"));
    observer.observe([terminal], true);
    observer.observe([completionObservationForJob(job("history", "running"))], true);
    observer.observe([terminal], true);
    expect(play).not.toHaveBeenCalled();
    expect(observer.get(terminal.identity)).toMatchObject({ armed: false, consumed: true, lastTerminal: true });
  });

  it("requires arming before a run is observed and treats a first terminal snapshot as baseline", () => {
    const play = vi.fn();
    const observer = createCompletionObserver({ player: { play } });
    const terminal = completionObservationForJob(job("race", "succeeded"));
    expect(observer.armUserStarted(terminal.identity)).toBe(true);
    observer.observe([terminal], true);
    observer.observe([completionObservationForJob(job("race", "running"))], true);
    observer.observe([terminal], true);
    expect(play).not.toHaveBeenCalled();
    expect(observer.get(terminal.identity)).toMatchObject({ armed: true, consumed: true, lastTerminal: true });
  });

  it("keeps a restored active baseline silent when a same-id user-start response arrives", () => {
    const play = vi.fn();
    const observer = createCompletionObserver({ player: { play } });
    const active = completionObservationForJob(job("late-arm", "running"));
    const terminal = completionObservationForJob(job("late-arm", "succeeded"));
    // Hydration may claim an active identity before a deterministic
    // idempotency replay returns from Create. The baseline must win so an old
    // Run cannot be reclassified as a fresh user-started execution.
    observer.observe([active], true);
    expect(observer.armUserStarted(active.identity)).toBe(false);
    observer.observe([terminal], true);
    expect(play).not.toHaveBeenCalled();
    expect(observer.get(active.identity)).toMatchObject({ armed: false, consumed: true, lastTerminal: true });
  });

  it("is one-shot across duplicate polling, reorder, reconnect, and implicit retry state", () => {
    const play = vi.fn();
    const observer = createCompletionObserver({ player: { play } });
    const identity = completionObservationForJob(job("one-shot", "running")).identity;
    const active = completionObservationForJob(job("one-shot", "running"));
    const terminal = completionObservationForJob(job("one-shot", "failed"));
    expect(observer.armUserStarted(identity)).toBe(true);
    expect(observer.armUserStarted(identity)).toBe(false);
    observer.observe([active], true);
    observer.observe([terminal, active, terminal], true);
    observer.observe([terminal], true);
    observer.observe([active], true); // implicit retry state never re-arms
    observer.observe([terminal], true);
    expect(play).toHaveBeenCalledTimes(1);
    expect(observer.get(identity)).toMatchObject({ armed: true, consumed: true, lastTerminal: true });
  });

  it("re-arms a same-identity run only through an explicit retry boundary", () => {
    const play = vi.fn();
    const observer = createCompletionObserver({ player: { play } });
    const active = completionObservationForJob(job("retry-same-id", "running"));
    const failed = completionObservationForJob(job("retry-same-id", "failed"));
    const queued = completionObservationForJob(job("retry-same-id", "queued"));
    const succeeded = completionObservationForJob(job("retry-same-id", "succeeded"));

    observer.armUserStarted(active.identity);
    observer.observe([active], true);
    observer.observe([failed], true);
    expect(play).toHaveBeenCalledTimes(1);

    // A poll/reconnect that happens to show the same Run back in the queue
    // must not create a second attempt on its own.
    observer.observe([queued, succeeded], true);
    expect(play).toHaveBeenCalledTimes(1);

    // The explicit retry response is the only boundary that can re-arm the
    // stable Run identity. Duplicate retry responses while this attempt is
    // active are idempotent.
    expect(observer.retryUserStarted(queued)).toBe(true);
    expect(observer.retryUserStarted(queued)).toBe(false);
    observer.observe([succeeded], true);
    expect(play).toHaveBeenCalledTimes(2);
  });

  it("allows an explicit retry to re-arm a terminal history baseline", () => {
    const play = vi.fn();
    const observer = createCompletionObserver({ player: { play } });
    const terminal = completionObservationForJob(job("retry-history", "succeeded"));
    const queued = completionObservationForJob(job("retry-history", "queued"));

    observer.observe([terminal], true);
    expect(play).not.toHaveBeenCalled();
    expect(observer.retryUserStarted(queued)).toBe(true);
    observer.observe([completionObservationForJob(job("retry-history", "cancelled"))], true);
    expect(play).toHaveBeenCalledTimes(1);
  });

  it("consumes an edge while disabled so enabling later cannot replay it", () => {
    const play = vi.fn();
    const observer = createCompletionObserver({ player: { play } });
    const active = completionObservationForJob(job("off", "running"));
    const terminal = completionObservationForJob(job("off", "cancelled"));
    observer.armUserStarted(active.identity);
    observer.observe([active], false);
    observer.observe([terminal], false);
    observer.observe([terminal], true);
    expect(play).not.toHaveBeenCalled();
  });

  it("handles concurrent identities independently", () => {
    const play = vi.fn();
    const observer = createCompletionObserver({ player: { play } });
    const first = completionObservationForJob(job("a", "running"));
    const second = completionObservationForJob(job("b", "running"));
    observer.armUserStarted(first.identity);
    observer.armUserStarted(second.identity);
    observer.observe([first, second], true);
    observer.observe([
      completionObservationForJob(job("b", "quarantined")),
      completionObservationForJob(job("a", "succeeded")),
    ], true);
    expect(play).toHaveBeenCalledTimes(2);
  });
});

describe("completion sound player", () => {
  it("builds a short neutral chime and resumes a suspended context", async () => {
    let context: {
      state: string;
      currentTime: number;
      destination: object;
      resume: () => Promise<void>;
      createOscillator: () => unknown;
      createGain: () => unknown;
    };
    const resume = vi.fn(async () => { context.state = "running"; });
    const setFrequency = vi.fn();
    const setGain = vi.fn();
    const rampGain = vi.fn();
    const start = vi.fn();
    const stop = vi.fn();
    const connect = vi.fn();
    context = {
      state: "suspended",
      currentTime: 3,
      destination: {},
      resume,
      createOscillator: () => ({ type: "sine", frequency: { setValueAtTime: setFrequency }, connect, start, stop }),
      createGain: () => ({ gain: { setValueAtTime: setGain, exponentialRampToValueAtTime: rampGain }, connect }),
    };
    const player = createCompletionSoundPlayer({ audioContextFactory: () => context });
    await expect(player.prepare()).resolves.toBeUndefined();
    await expect(player.play()).resolves.toBeUndefined();
    expect(resume).toHaveBeenCalledTimes(1);
    expect(setFrequency).toHaveBeenCalledWith(COMPLETION_SOUND_FREQUENCY_HZ, 3);
    expect(start).toHaveBeenCalledWith(3);
    expect(stop).toHaveBeenCalledWith(3 + COMPLETION_SOUND_DURATION_SECONDS);
    expect(setGain).toHaveBeenCalled();
    expect(rampGain).toHaveBeenCalled();
  });

  it("swallows constructor, resume, node, and oscillator failures", async () => {
    const throwingPlayer = createCompletionSoundPlayer({ audioContextFactory: () => { throw new Error("constructor"); } });
    await expect(throwingPlayer.prepare()).resolves.toBeUndefined();
    await expect(throwingPlayer.play()).resolves.toBeUndefined();

    const failedContext = {
      state: "suspended",
      resume: () => Promise.reject(new Error("resume")),
      createOscillator: () => ({ connect: () => { throw new Error("connect"); }, start: () => { throw new Error("start"); }, stop: () => undefined }),
      createGain: () => ({ connect: () => undefined }),
      destination: {},
    };
    const failedPlayer = createCompletionSoundPlayer(() => failedContext);
    await expect(failedPlayer.prepare()).resolves.toBeUndefined();
    await expect(failedPlayer.play()).resolves.toBeUndefined();

    const rejectedStartPlayer = createCompletionSoundPlayer(() => ({
      state: "running",
      destination: {},
      createOscillator: () => ({ connect: () => undefined, start: () => Promise.reject(new Error("start")), stop: () => undefined }),
      createGain: () => ({ connect: () => undefined }),
    }));
    await expect(rejectedStartPlayer.play()).resolves.toBeUndefined();
  });

  it("retries a blocked resume on a later user gesture", async () => {
    const context = {
      state: "suspended",
      resume: vi.fn()
        .mockRejectedValueOnce(new Error("activation required"))
        .mockImplementationOnce(async () => { context.state = "running"; }),
    };
    const player = createCompletionSoundPlayer({ audioContextFactory: () => context });
    await expect(player.prepare()).resolves.toBeUndefined();
    await expect(player.prepare()).resolves.toBeUndefined();
    expect(context.resume).toHaveBeenCalledTimes(2);
  });

  it("retries lazy AudioContext construction after an early constructor failure", async () => {
    const context = {
      state: "running",
      destination: {},
      createOscillator: () => ({ connect: vi.fn(), start: vi.fn(), stop: vi.fn() }),
      createGain: () => ({ connect: vi.fn() }),
    };
    const factory = vi.fn()
      .mockImplementationOnce(() => { throw new Error("activation required"); })
      .mockImplementationOnce(() => context);
    const player = createCompletionSoundPlayer({ audioContextFactory: factory });
    await expect(player.prepare()).resolves.toBeUndefined();
    await expect(player.prepare()).resolves.toBeUndefined();
    expect(factory).toHaveBeenCalledTimes(2);
  });

  it("re-prepares after a running context is suspended again", async () => {
    const context = {
      state: "suspended",
      resume: vi.fn(async () => { context.state = "running"; }),
    };
    const player = createCompletionSoundPlayer({ audioContextFactory: () => context });
    await expect(player.prepare()).resolves.toBeUndefined();
    expect(context.resume).toHaveBeenCalledTimes(1);

    context.state = "suspended";
    await expect(player.prepare()).resolves.toBeUndefined();
    expect(context.resume).toHaveBeenCalledTimes(2);
  });
});
