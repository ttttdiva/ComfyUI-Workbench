import { AuthSessionError } from "./auth";
import type { AuthSessionSnapshot, BrowserAuthSession } from "./auth";

/**
 * The server decides which entry this page was loaded from: the listener that
 * accepted the request answers ``GET /api/v1/entry``.  The browser never
 * declares itself local/direct, and no URL, storage, or header choice can
 * switch the entry.
 */
export type StudioEntry = "direct" | "public";

const ENTRY_PATH = "/api/v1/entry";
const ENTRY_CONTEXT_PATH = "/api/v1/entry/context";

function record(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? value as Record<string, unknown> : {};
}

function text(value: unknown): string | undefined {
  return typeof value === "string" && value.length > 0 ? value : undefined;
}

function withBase(baseUrl: string, path: string): string {
  return `${baseUrl.replace(/\/$/, "")}${path}`;
}

async function readJson(response: Response): Promise<unknown> {
  try { return await response.json(); } catch { return undefined; }
}

export async function resolveStudioEntry(baseUrl = "", fetchImpl: typeof fetch = fetch): Promise<StudioEntry> {
  const response = await fetchImpl(withBase(baseUrl, ENTRY_PATH), {
    method: "GET",
    credentials: "omit",
    headers: { Accept: "application/json" },
  });
  // A server without the entry descriptor predates the direct entry and is
  // served by the authenticated entry only.
  if (response.status === 404) return "public";
  if (!response.ok) throw new AuthSessionError("Studio APIに接続できません。サーバーを確認してください。", "request_error", response.status);
  const body = record(await readJson(response));
  if (body.schema_version !== "1.0") throw new AuthSessionError("Studio APIから無効な応答が返されました。");
  if (body.entry === "direct" && body.auth_required === false) return "direct";
  if ((body.entry === "public" || body.entry === "local") && body.auth_required === true) return "public";
  throw new AuthSessionError("Studio APIから無効な応答が返されました。");
}

/** Map the secret-free execution context of the direct entry. */
export function mapDirectEntryContext(value: unknown): AuthSessionSnapshot {
  const source = record(value);
  const session = record(source.session);
  const forbidden = ["access_token", "refresh_token", "token_type"];
  if (
    source.schema_version !== "1.0"
    || source.entry !== "direct"
    || source.auth_required !== false
    || forbidden.some((key) => key in source || key in session)
  ) {
    throw new AuthSessionError("Studio APIから無効な実行コンテキストが返されました。");
  }
  const sessionId = text(session.session_id);
  const principalId = text(session.principal_id);
  const workspaceId = text(session.workspace_id);
  if (!sessionId || !principalId || !workspaceId) {
    throw new AuthSessionError("Studio APIから不完全な実行コンテキストが返されました。");
  }
  return {
    sessionId,
    principalId,
    workspaceId,
    projectId: text(session.project_id),
    role: text(session.role),
    policyVersion: typeof session.policy_version === "number" ? session.policy_version : undefined,
  };
}

export async function loadDirectEntryContext(baseUrl = "", fetchImpl: typeof fetch = fetch): Promise<AuthSessionSnapshot> {
  const response = await fetchImpl(withBase(baseUrl, ENTRY_CONTEXT_PATH), {
    method: "GET",
    credentials: "omit",
    headers: { Accept: "application/json" },
  });
  if (!response.ok) throw new AuthSessionError("Studioの実行コンテキストを取得できません。サーバーを確認してください。", "request_error", response.status);
  return mapDirectEntryContext(await readJson(response));
}

/**
 * Transport for the credential-free direct entry.  Requests carry no cookie,
 * session, or token; there is nothing to refresh, revoke, or sign out from.
 */
export function createDirectEntrySession(
  initial: AuthSessionSnapshot,
  options: { baseUrl?: string; fetchImpl?: typeof fetch } = {},
): BrowserAuthSession {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  let session = initial;
  const unavailable = () => Promise.reject(new AuthSessionError("この入口ではサインインを使用しません。", "invalid_request", 400));
  return {
    getStudioEntry: () => "direct",
    getAccessToken: () => undefined,
    getRefreshToken: () => undefined,
    canRefresh: () => false,
    getSession: () => session,
    getAuthMode: () => "bearer",
    getCookieAuthEntrypoint: () => "public",
    getCookieReauthStartPath: () => "/",
    clearCookieLogoutIntent: () => undefined,
    syncProjectScope: (projectId) => {
      if (projectId) session = { ...session, projectId };
    },
    issue: unavailable,
    restoreCookieSession: () => Promise.resolve(session),
    commitCookieSession: () => session,
    refresh: () => Promise.resolve(session),
    revoke: () => Promise.resolve(),
    signOut: () => Promise.resolve(),
    subscribe: () => () => undefined,
    fetch: (input, init = {}) => {
      const target = typeof input === "string" && input.startsWith("/") ? `${baseUrl}${input}` : input;
      const headers = new Headers(init.headers);
      headers.delete("Authorization");
      headers.set("Accept", headers.get("Accept") ?? "application/json");
      if (init.body && !headers.has("Content-Type") && !(init.body instanceof Blob) && !(init.body instanceof FormData)) {
        headers.set("Content-Type", "application/json");
      }
      return fetchImpl(target, { ...init, headers, credentials: "omit" });
    },
  };
}
