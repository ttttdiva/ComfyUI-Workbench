import { StudioApiError } from "./client";
import type { AuthTransport } from "./auth";
import type { CoreSession } from "./coreTypes";

/** The server-owned Project projection used by the Projects landing. */
export interface ProjectSummary {
  /** Opaque identifier retained at the adapter boundary only. */
  projectId: string;
  /** Workspace identity is returned by the server but never sent by browser actions. */
  workspaceId: string;
  label: string;
  createdAt: string;
}

export interface ProjectCreateInput {
  label: string;
  idempotencyKey?: string;
}

export interface ProjectApiClient {
  getSession(): Promise<CoreSession>;
  listProjects(): Promise<ProjectSummary[]>;
  createProject(input: ProjectCreateInput): Promise<ProjectSummary>;
  switchProject(projectId: string): Promise<CoreSession>;
}

interface ProjectDto {
  project_id: string;
  workspace_id: string;
  label: string;
  created_at: string;
}

interface SessionDto {
  session_id: string;
  principal_id: string;
  expires_at: string;
  scope: { workspace_id: string; project_id?: string | null };
}

export interface ProjectApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
}

const PROJECT_ID = /^prj_[A-Za-z0-9_-]{8,160}$/;

function text(value: unknown, field: string): string {
  if (typeof value !== "string" || !value.trim()) throw new StudioApiError(502, "request_error", `The Studio returned an invalid ${field}.`);
  return value;
}

function mapProject(value: unknown): ProjectSummary {
  const row = value && typeof value === "object" ? value as Partial<ProjectDto> : {};
  const projectId = text(row.project_id, "project id");
  const workspaceId = text(row.workspace_id, "workspace id");
  if (!PROJECT_ID.test(projectId)) throw new StudioApiError(502, "request_error", "The Studio returned an invalid project id.");
  return { projectId, workspaceId, label: text(row.label, "project label").trim(), createdAt: text(row.created_at, "project timestamp") };
}

function mapSession(value: unknown): CoreSession {
  const row = value && typeof value === "object" ? value as Partial<SessionDto> : {};
  const scope = row.scope && typeof row.scope === "object" ? row.scope : undefined;
  const workspaceId = text(scope && "workspace_id" in scope ? scope.workspace_id : undefined, "workspace id");
  const projectId = scope && "project_id" in scope && typeof scope.project_id === "string" ? scope.project_id : undefined;
  if (projectId && !PROJECT_ID.test(projectId)) throw new StudioApiError(502, "request_error", "The Studio returned an invalid project id.");
  return {
    workspaceId,
    projectId,
    principalId: typeof row.principal_id === "string" ? row.principal_id : undefined,
    expiresAt: typeof row.expires_at === "string" ? row.expires_at : undefined,
  };
}

function randomKey(prefix: string): string {
  const random = globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`;
  return `${prefix}-${random}`;
}

/**
 * HTTP adapter for the server-owned workspace/project boundary.
 *
 * Scope, role, and principal are deliberately absent from every browser
 * request. The API derives them from the authenticated Bearer session. The
 * one mutable operation accepts only the selected opaque project id and the
 * server returns a fresh session scope.
 */
export function createHttpProjectApiClient(options: ProjectApiClientOptions = {}): ProjectApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;

  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    ["x-role", "x-scope", "scope", "x-scope-context", "x-tenant-id", "x-principal-id", "x-session-id", "x-workspace-id", "x-project-id"].forEach((name) => headers.delete(name));
    headers.set("Accept", "application/json");
    if (init?.body && !(init.body instanceof Blob) && !(init.body instanceof FormData)) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { ...init, headers });
    if (!response.ok) {
      try { await response.arrayBuffer(); } catch { /* body is optional */ }
      const code = response.status === 401 ? "unauthorized" : response.status === 403 ? "forbidden" : response.status === 404 ? "not_found" : response.status === 409 ? "conflict" : response.status === 422 ? "invalid_request" : "request_error";
      const message = code === "unauthorized" ? "Authentication is required to use the Studio." : code === "forbidden" ? "This Studio session does not have access to that project." : code === "not_found" ? "The requested project was not found." : code === "conflict" ? "The project changed; refresh before continuing." : code === "invalid_request" ? "The project request could not be accepted." : "The project request could not be completed.";
      throw new StudioApiError(response.status, code, message);
    }
    if (response.status === 204) return undefined as T;
    return (await response.json()) as T;
  }

  return {
    async getSession() {
      return mapSession(await request<SessionDto>("/api/v1/session"));
    },
    async listProjects() {
      const raw = await request<ProjectDto[] | { items?: ProjectDto[] }>("/api/v1/projects");
      const rows = Array.isArray(raw) ? raw : raw.items ?? [];
      return rows.map(mapProject);
    },
    async createProject(input) {
      const label = input.label.trim();
      if (!label) throw new StudioApiError(422, "invalid_request", "Project name is required.");
      const idempotencyKey = input.idempotencyKey?.trim() || randomKey("project-create");
      const raw = await request<ProjectDto>("/api/v1/projects", {
        method: "POST",
        body: JSON.stringify({ label, idempotency_key: idempotencyKey }),
        headers: { "Idempotency-Key": idempotencyKey },
      });
      return mapProject(raw);
    },
    async switchProject(projectId) {
      if (!PROJECT_ID.test(projectId)) throw new StudioApiError(422, "invalid_request", "The selected project is invalid.");
      return mapSession(await request<SessionDto>("/api/v1/session/project", {
        method: "POST",
        body: JSON.stringify({ project_id: projectId }),
      }));
    },
  };
}

export interface FakeProjectApiClientOptions {
  projects?: ProjectSummary[];
  session?: CoreSession;
}

/** Explicit simulation adapter for ProjectShell/App tests. */
export function createFakeProjectApiClient(options: FakeProjectApiClientOptions = {}): ProjectApiClient {
  // Keep the default project identity aligned with the core simulation
  // session (`prj_fake_scope`) so the landing can mark it as Current rather
  // than rendering a misleading switch action in existing shell fixtures.
  const projects = [...(options.projects ?? [{ projectId: "prj_fake_scope", workspaceId: "wsp_fake_scope", label: "Current Project", createdAt: "2026-08-01T00:00:00Z" }])];
  let session: CoreSession = options.session ?? { workspaceId: projects[0]?.workspaceId ?? "wsp_fake_scope", projectId: projects[0]?.projectId ?? "prj_fake_scope", principalId: "prn_fake_scope" };
  let sequence = projects.length + 1;
  const idempotent = new Map<string, ProjectSummary>();
  return {
    async getSession() { return { ...session }; },
    async listProjects() { return projects.filter((item) => item.workspaceId === session.workspaceId).map((item) => ({ ...item })); },
    async createProject(input) {
      const label = input.label.trim();
      if (!label) throw new StudioApiError(422, "invalid_request", "Project name is required.");
      const key = input.idempotencyKey ?? randomKey("project-create");
      const existing = idempotent.get(key);
      if (existing) return { ...existing };
      const project: ProjectSummary = { projectId: `prj_fake_project_${String(sequence++).padStart(4, "0")}`, workspaceId: session.workspaceId, label, createdAt: new Date().toISOString() };
      projects.push(project); idempotent.set(key, project);
      return { ...project };
    },
    async switchProject(projectId) {
      if (!PROJECT_ID.test(projectId)) throw new StudioApiError(422, "invalid_request", "The selected project is invalid.");
      const project = projects.find((item) => item.projectId === projectId && item.workspaceId === session.workspaceId);
      if (!project) throw new StudioApiError(404, "not_found", "The requested project was not found.");
      session = { ...session, projectId: project.projectId };
      return { ...session };
    },
  };
}
