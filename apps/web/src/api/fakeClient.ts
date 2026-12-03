import type {
  CapabilitiesResponse,
  CreateJobRequest,
  HealthResponse,
  Job,
  StudioApiClient,
} from "./types";

type FakeRecord = Job & { ticks: number };

const capabilityResponse: CapabilitiesResponse = {
  refreshedAt: "2026-08-08T00:00:00.000Z",
  capabilities: [
    { key: "image", label: "Image generation", enabled: false, verification: "fake", note: "Simulation only; runtime evidence is not verified" },
    { key: "batch", label: "Batch variations", enabled: false, verification: "fake", note: "Simulation only; runtime evidence is not verified" },
    { key: "reference", label: "Reference binding", enabled: false, verification: "fake", note: "Simulation only; runtime evidence is not verified" },
    { key: "video", label: "Video generation", enabled: false, verification: "blocked", note: "Blocked until a verified runtime is available" },
  ],
};

/** Deterministic in-memory adapter used by local development and component tests. */
export function createFakeApiClient(): StudioApiClient {
  const jobs = new Map<string, FakeRecord>();
  let nextId = 1;

  const now = () => new Date().toISOString();
  const materialize = (record: FakeRecord): Job => {
    const { ticks, ...job } = record;
    void ticks;
    return { ...job };
  };

  const advance = (record: FakeRecord): FakeRecord => {
    if (record.status === "queued") {
      record.status = "running";
      record.progress = 18;
    } else if (record.status === "running") {
      record.ticks += 1;
      record.progress = Math.min(100, 18 + record.ticks * 28);
      if (record.progress >= 100) {
        record.status = "succeeded";
        record.output = {
          assetRoute: `/api/v1/assets/preview-${record.id}`,
          thumbnailRoute: `/api/v1/assets/preview-${record.id}/thumbnail`,
          width: 1024,
          height: 1024,
          label: "Preview output",
        };
      }
    }
    return record;
  };

  return {
    async health(): Promise<HealthResponse> {
      return { ok: true, service: "generation-studio", version: "foundation-fake", checkedAt: now() };
    },
    async capabilities() {
      return capabilityResponse;
    },
    async createJob(input: CreateJobRequest) {
      const id = `job-${String(nextId++).padStart(3, "0")}`;
      const record: FakeRecord = {
        id,
        status: "queued",
        progress: 0,
        prompt: input.prompt,
        profile: input.profile,
        seed: input.seed ?? Math.floor(100000 + Math.random() * 899999),
        createdAt: now(),
        ticks: 0,
      };
      jobs.set(id, record);
      return materialize(record);
    },
    async getJob(jobId: string) {
      const record = jobs.get(jobId);
      if (!record) throw new Error("Job not found");
      return materialize(advance(record));
    },
    async cancelJob(jobId: string) {
      const record = jobs.get(jobId);
      if (!record) throw new Error("Job not found");
      if (record.status !== "succeeded") {
        record.status = "cancelled";
        record.message = "Generation cancelled";
      }
      return materialize(record);
    },
    async retryJob(jobId: string) {
      const record = jobs.get(jobId);
      if (!record) throw new Error("Job not found");
      record.status = "queued";
      record.progress = 0;
      record.ticks = 0;
      record.message = undefined;
      record.output = undefined;
      return materialize(record);
    },
  };
}
