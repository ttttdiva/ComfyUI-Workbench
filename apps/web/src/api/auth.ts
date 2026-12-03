/**
 * Browser authentication transport for the Generation Studio API.
 *
 * Access and refresh credentials intentionally live only in this closure.  No
 * token is read from an environment variable, URL, build artifact, or browser
 * storage.  The transport is shared by every HTTP client so an expired access
 * token causes one refresh request and one request retry at most.
 */

export interface AuthSessionSnapshot {
  sessionId: string;
  familyId?: string;
  principalId: string;
  workspaceId: string;
  projectId?: string;
  role?: string;
  policyVersion?: number;
  generation?: number;
  accessExpiresAt?: string;
  refreshExpiresAt?: string;
}

export type AuthMode = "bearer" | "cookie";

/** The only cookie-auth route families understood by the browser client. */
export type CookieAuthEntrypoint = "public" | "local";

type CookieAuthRoutes = {
  current: string;
  complete: string;
  logout: string;
  entry: string;
};

const COOKIE_AUTH_ROUTES: Record<CookieAuthEntrypoint, CookieAuthRoutes> = {
  public: {
    current: "/api/v1/auth/aoitalk/current",
    complete: "/api/v1/auth/aoitalk/complete",
    logout: "/api/v1/auth/aoitalk/logout",
    entry: "/api/v1/auth/aoitalk/start",
  },
  local: {
    current: "/api/v1/auth/local/current",
    complete: "/api/v1/auth/local/complete",
    logout: "/api/v1/auth/local/logout",
    entry: "/api/v1/auth/local/entry",
  },
};

const STUDIO_AUTH_ENTRYPOINT_META = "meta[name=\"studio-auth-entrypoint\"]";
const COOKIE_LOGOUT_INTENT_KEY = "studio.cookie.logout-intent";

function readCookieLogoutIntent(): boolean {
  try { return sessionStorage.getItem(COOKIE_LOGOUT_INTENT_KEY) === "1"; } catch { return false; }
}

function writeCookieLogoutIntent(enabled: boolean): void {
  try {
    if (enabled) sessionStorage.setItem(COOKIE_LOGOUT_INTENT_KEY, "1");
    else sessionStorage.removeItem(COOKIE_LOGOUT_INTENT_KEY);
  } catch {
    /* session storage is optional; the in-memory latch remains authoritative */
  }
}

function resolveCookieAuthEntrypoint(value: unknown): CookieAuthEntrypoint {
  if (value === "public" || value === "local") return value;
  throw new AuthSessionError("認証エントリを利用できません。", "request_error", 400);
}

/**
 * Read the backend-owned routing hint without accepting arbitrary URLs.  A
 * missing hint is the public compatibility mode; an unknown or duplicated
 * hint is a configuration failure and must not silently fall back to public
 * authentication.
 */
export function resolveStudioAuthEntrypoint(documentValue: Document | undefined = globalThis.document): CookieAuthEntrypoint {
  const metas = documentValue ? Array.from(documentValue.querySelectorAll(STUDIO_AUTH_ENTRYPOINT_META)) : [];
  if (metas.length === 0) return "public";
  if (metas.length !== 1) throw new AuthSessionError("認証エントリを利用できません。", "request_error", 400);
  return resolveCookieAuthEntrypoint(metas[0].getAttribute("content")?.trim());
}

export interface BootstrapSessionInput {
  bootstrapToken: string;
}

export interface AuthCredentials {
  accessToken: string;
  refreshToken: string;
  session: AuthSessionSnapshot;
}

export interface AuthTransport {
  /** Current access token, or undefined after sign-out / failed refresh. */
  getAccessToken(): string | undefined;
  /** True only while a refresh credential remains in memory. */
  canRefresh(): boolean;
  /** Current browser authentication transport. Optional for legacy adapters. */
  getAuthMode?(): AuthMode;
  /** Request wrapper shared by all semantic API clients. */
  fetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response>;
}

export interface BrowserAuthSession extends AuthTransport {
  /** Server-decided entry; only the credential-free direct transport sets it. */
  getStudioEntry?(): "direct" | "public";
  getRefreshToken(): string | undefined;
  getSession(): AuthSessionSnapshot | undefined;
  getAuthMode(): AuthMode;
  getCookieAuthEntrypoint(): CookieAuthEntrypoint;
  getCookieReauthStartPath(): string;
  /** Clear the explicit logout boundary after a user starts re-authentication. */
  clearCookieLogoutIntent(): void;
  /** Record a server-confirmed project switch for later cookie revalidation. */
  syncProjectScope(projectId: string): void;
  issue(input: BootstrapSessionInput): Promise<AuthSessionSnapshot>;
  /** Restore a server-owned HttpOnly cookie session after a fresh entry. */
  restoreCookieSession(): Promise<AuthSessionSnapshot | undefined>;
  /** Commit a candidate only after the preserved App revalidated its scope. */
  commitCookieSession(): AuthSessionSnapshot | undefined;
  /** Complete a same-origin AoiTalk receiver handoff when one is present. */
  completeAoiTalk?: () => Promise<AuthSessionSnapshot>;
  refresh(): Promise<AuthSessionSnapshot>;
  revoke(scope?: "session" | "family"): Promise<void>;
  signOut(scope?: "session" | "family"): Promise<void>;
  /** Observe session loss so the production shell can return to AuthGate. */
  subscribe(listener: (authenticated: boolean) => void): () => void;
}

export interface BrowserAuthSessionOptions {
  baseUrl?: string;
  fetchImpl?: typeof fetch;
  cookieAuthEntrypoint?: CookieAuthEntrypoint;
}

export class AuthSessionError extends Error {
  readonly status?: number;
  readonly code: "unauthorized" | "forbidden" | "invalid_request" | "request_error";

  constructor(message: string, code: AuthSessionError["code"] = "request_error", status?: number) {
    super(message);
    this.name = "AuthSessionError";
    this.code = code;
    this.status = status;
  }
}

type CredentialEnvelope = {
  access_token?: unknown;
  refresh_token?: unknown;
  session?: unknown;
};

export interface CookieAuthEnvelope {
  session: AuthSessionSnapshot;
  entryPath?: string;
}

type CookieSessionIdentity = Pick<AuthSessionSnapshot, "principalId" | "workspaceId" | "projectId" | "role" | "policyVersion">;

function cookieSessionIdentity(session: AuthSessionSnapshot): CookieSessionIdentity {
  return {
    principalId: session.principalId,
    workspaceId: session.workspaceId,
    projectId: session.projectId,
    role: session.role,
    policyVersion: session.policyVersion,
  };
}

function sameCookieSession(left: CookieSessionIdentity | AuthSessionSnapshot, right: CookieSessionIdentity | AuthSessionSnapshot): boolean {
  return left.principalId === right.principalId
    && left.workspaceId === right.workspaceId
    && left.projectId === right.projectId
    && left.role === right.role
    && left.policyVersion === right.policyVersion;
}

const AUTH_PATHS = new Set([
  "/api/v1/auth/session",
  "/api/v1/auth/aoitalk/complete",
  "/api/v1/auth/aoitalk/current",
  "/api/v1/auth/aoitalk/logout",
  "/api/v1/auth/aoitalk/start",
  "/api/v1/auth/local/complete",
  "/api/v1/auth/local/current",
  "/api/v1/auth/local/entry",
  "/api/v1/auth/local/logout",
  "/api/v1/auth/local/session-check",
  "/api/v1/auth/refresh",
  "/api/v1/auth/revoke",
  "/api/v1/auth/revoke-family",
  "/api/v1/auth/signout",
]);

const COOKIE_AUTH_INVALID_CODES = new Set([
  "auth_invalid",
  "authentication_invalid",
  "invalid_authentication",
  "invalid_session",
  "session_invalid",
  "invalid_access_cookie",
  "access_cookie_invalid",
]);

function record(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? value as Record<string, unknown> : {};
}

function stringValue(value: unknown): string | undefined {
  return typeof value === "string" && value.length > 0 ? value : undefined;
}

function optionalString(value: unknown): string | undefined {
  return typeof value === "string" && value.length > 0 ? value : undefined;
}

function safeCode(status: number): AuthSessionError["code"] {
  if (status === 401) return "unauthorized";
  if (status === 403) return "forbidden";
  if (status === 422) return "invalid_request";
  return "request_error";
}

function safeMessage(code: AuthSessionError["code"]): string {
  if (code === "unauthorized") return "Studioを利用するにはサインインが必要です。";
  if (code === "forbidden") return "このStudioセッションではこの操作を利用できません。";
  if (code === "invalid_request") return "サインイン情報を受け付けられませんでした。";
  return "認証サービスを利用できません。オンライン接続を確認してください。";
}

function authPath(input: RequestInfo | URL): string {
  const raw = typeof input === "string" ? input : input instanceof URL ? input.pathname : input.url;
  try {
    return new URL(raw, globalThis.location?.origin ?? "http://localhost").pathname;
  } catch {
    return raw.split("?", 1)[0] ?? raw;
  }
}

function requestHasAuthorization(input: RequestInfo | URL, init: RequestInit): boolean {
  const headers = new Headers(input instanceof Request ? input.headers : undefined);
  new Headers(init.headers).forEach((value, key) => headers.set(key, value));
  return headers.has("Authorization");
}

function requestMethod(input: RequestInfo | URL, init: RequestInit): string {
  return (init.method ?? (input instanceof Request ? input.method : "GET")).toUpperCase();
}

function mapSession(value: unknown): AuthSessionSnapshot {
  const source = record(value);
  const scope = record(source.scope);
  const sessionId = stringValue(source.session_id);
  const principalId = stringValue(source.principal_id);
  const workspaceId = stringValue(source.workspace_id ?? scope.workspace_id);
  if (!sessionId || !principalId || !workspaceId) {
    throw new AuthSessionError("サーバーから不完全な認証セッションが返されました。", "request_error");
  }
  return {
    sessionId,
    familyId: optionalString(source.family_id),
    principalId,
    workspaceId,
    projectId: optionalString(source.project_id ?? scope.project_id),
    role: optionalString(source.role),
    policyVersion: typeof source.policy_version === "number" ? source.policy_version : undefined,
    generation: typeof source.generation === "number" ? source.generation : undefined,
    accessExpiresAt: optionalString(source.access_expires_at ?? source.expires_at),
    refreshExpiresAt: optionalString(source.refresh_expires_at),
  };
}

function mapCredentials(value: unknown): AuthCredentials {
  const source = record(value) as CredentialEnvelope;
  const accessToken = stringValue(source.access_token);
  const refreshToken = stringValue(source.refresh_token);
  if (!accessToken || !refreshToken) {
    throw new AuthSessionError("サーバーから不完全な認証情報が返されました。", "request_error");
  }
  return { accessToken, refreshToken, session: mapSession(source.session) };
}

/**
 * Validate the secret-free cookie envelope.  Cookie mode never adopts a
 * token-shaped field, even when a legacy server accidentally includes one.
 */
export function mapCookieEnvelope(value: unknown): CookieAuthEnvelope {
  const source = record(value);
  const sessionSource = record(source.session);
  const forbidden = ["access_token", "refresh_token", "token_type"];
  if (
    source.schema_version !== "1.0"
    || source.transport !== "cookie"
    || source.can_refresh !== false
    || forbidden.some((key) => key in source || key in sessionSource)
  ) {
    throw new AuthSessionError("サーバーから不完全なCookie認証情報が返されました。", "request_error");
  }
  const entryPath = optionalString(source.entry_path);
  if (entryPath !== undefined && (!entryPath.startsWith("/") || entryPath.startsWith("//") || entryPath.includes("?") || entryPath.includes("#") || entryPath.includes("%") || entryPath.includes("\\"))) {
    throw new AuthSessionError("サーバーから不正な認証エントリが返されました。", "request_error");
  }
  return { session: mapSession(source.session), entryPath };
}

export function createBrowserAuthSession(options: BrowserAuthSessionOptions = {}): BrowserAuthSession {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  const cookieAuthEntrypoint = resolveCookieAuthEntrypoint(options.cookieAuthEntrypoint ?? "public");
  const cookieAuthRoutes = COOKIE_AUTH_ROUTES[cookieAuthEntrypoint];
  let authMode: AuthMode = "bearer";
  let accessToken: string | undefined;
  let refreshToken: string | undefined;
  let session: AuthSessionSnapshot | undefined;
  let refreshInFlight: Promise<AuthSessionSnapshot> | undefined;
  let aoiTalkCompleteInFlight: Promise<AuthSessionSnapshot> | undefined;
  let cookieCurrentInFlight: Promise<AuthSessionSnapshot | undefined> | undefined;
  let refreshAbortController: AbortController | undefined;
  let authEpoch = 0;
  let signingOut = false;
  let cookieExpiryNotified = false;
  let cookieLocked = false;
  let cookieLogoutIntent = readCookieLogoutIntent();
  let cookieIdentity: CookieSessionIdentity | undefined;
  let pendingCookieCandidate: { session: AuthSessionSnapshot; epoch: number } | undefined;
  const stateListeners = new Set<(authenticated: boolean) => void>();
  const notifyState = (authenticated: boolean) => { for (const listener of stateListeners) listener(authenticated); };
  const clearCredentials = () => {
    accessToken = undefined;
    refreshToken = undefined;
    session = undefined;
    notifyState(false);
  };

  const clearCookieLogoutIntent = () => {
    cookieLogoutIntent = false;
    writeCookieLogoutIntent(false);
  };

  const setCookieLogoutIntent = () => {
    cookieLogoutIntent = true;
    writeCookieLogoutIntent(true);
  };

  const clearCookieSession = (retainModeHint: boolean, notify = true) => {
    const hadSession = Boolean(session);
    if (session) cookieIdentity = cookieSessionIdentity(session);
    accessToken = undefined;
    refreshToken = undefined;
    session = undefined;
    pendingCookieCandidate = undefined;
    cookieLocked = retainModeHint;
    if (retainModeHint) authMode = "cookie";
    else cookieIdentity = undefined;
    if (notify && hadSession && !cookieExpiryNotified) {
      cookieExpiryNotified = true;
      notifyState(false);
    }
  };

  const adoptCookieSession = (next: AuthSessionSnapshot): AuthSessionSnapshot => {
    const previousIdentity = cookieIdentity ?? (session ? cookieSessionIdentity(session) : undefined);
    if (previousIdentity && !sameCookieSession(previousIdentity, next)) {
      if (cookieLocked) {
        // Keep the expired app locked until the user explicitly chooses a
        // fresh sign-out or a matching session. Never adopt another scope into
        // the old React tree.
        throw new AuthSessionError("サインイン状態の対象が変わりました。現在の画面を再利用できません。", "forbidden", 403);
      }
      // A principal/workspace transition cannot inherit the previous
      // auth-scoped state. Treat it as a full auth boundary so the shell can
      // clear its reload hints before showing the new sign-in path.
      authMode = "bearer";
      cookieExpiryNotified = false;
      clearCookieSession(false);
      throw new AuthSessionError("サインイン状態が変わりました。もう一度お試しください。", "unauthorized", 401);
    }
    accessToken = undefined;
    refreshToken = undefined;
    session = next;
    authMode = "cookie";
    cookieLocked = false;
    cookieIdentity = cookieSessionIdentity(next);
    cookieExpiryNotified = false;
    notifyState(true);
    return next;
  };

  const rawFetch = async (pathOrInput: RequestInfo | URL, init: RequestInit = {}, token?: string): Promise<Response> => {
    const input = typeof pathOrInput === "string" && pathOrInput.startsWith("/") ? `${baseUrl}${pathOrInput}` : pathOrInput;
    const headers = new Headers(init.headers);
    if (token) headers.set("Authorization", `Bearer ${token}`);
    else if (!headers.get("Authorization")) headers.delete("Authorization");
    headers.set("Accept", headers.get("Accept") ?? "application/json");
    if (init.body && !headers.has("Content-Type") && !(init.body instanceof Blob) && !(init.body instanceof FormData)) headers.set("Content-Type", "application/json");
    return fetchImpl(input, { ...init, headers });
  };

  const parseResponseBody = async (response: Response): Promise<unknown> => {
    try { return await response.clone().json(); } catch { return undefined; }
  };

  const responseErrorCode = async (response: Response): Promise<string | undefined> => {
    const body = record(await parseResponseBody(response));
    const error = record(body.error);
    const detail = record(body.detail);
    return stringValue(error.code) ?? stringValue(detail.code) ?? stringValue(body.code);
  };

  const isCookieAuthenticationInvalid = async (response: Response): Promise<boolean> => {
    if (response.status === 401) return true;
    if (response.status !== 403) return false;
    const code = await responseErrorCode(response);
    return code !== undefined && COOKIE_AUTH_INVALID_CODES.has(code);
  };

  const parseError = async (response: Response): Promise<AuthSessionError> => {
    // Do not expose response details: validation payloads can contain the
    // submitted bootstrap credential.  Consume the body to release resources.
    try { await response.arrayBuffer(); } catch { /* body is optional */ }
    const code = safeCode(response.status);
    return new AuthSessionError(safeMessage(code), code, response.status);
  };

  const issue = async (input: BootstrapSessionInput): Promise<AuthSessionSnapshot> => {
    signingOut = false;
    clearCookieLogoutIntent();
    const issueEpoch = ++authEpoch;
    pendingCookieCandidate = undefined;
    const response = await rawFetch("/api/v1/auth/session", {
      method: "POST",
      body: JSON.stringify({
        schema_version: "1.0",
        grant_type: "bootstrap_token",
        bootstrap_token: input.bootstrapToken,
      }),
    });
    if (!response.ok) throw await parseError(response);
    let body: unknown;
    try { body = await response.json(); } catch { throw new AuthSessionError("認証サービスから無効な応答が返されました。"); }
    const credentials = mapCredentials(body);
    if (issueEpoch !== authEpoch) throw new AuthSessionError("サインイン状態が変わりました。もう一度お試しください。", "unauthorized", 401);
    authMode = "bearer";
    cookieExpiryNotified = false;
    cookieLocked = false;
    cookieIdentity = undefined;
    accessToken = credentials.accessToken;
    refreshToken = credentials.refreshToken;
    session = credentials.session;
    notifyState(true);
    return session;
  };

  /**
   * Restore the server-owned AoiTalk cookie session.  A missing pilot route or
   * cookie is an ordinary Bearer sign-in fallback, so 401/404 stay silent.
   */
  const restoreCookieSession = (): Promise<AuthSessionSnapshot | undefined> => {
    if (cookieCurrentInFlight) return cookieCurrentInFlight;
    if (cookieLogoutIntent) {
      pendingCookieCandidate = undefined;
      return Promise.resolve(undefined);
    }
    const restoreEpoch = authEpoch;
    cookieCurrentInFlight = (async () => {
      const response = await rawFetch(cookieAuthRoutes.current, {
        method: "GET",
        credentials: "same-origin",
      });
      if (response.status === 401) {
        if (authMode === "cookie" && session) clearCookieSession(true);
        return undefined;
      }
      if (response.status === 403 && await isCookieAuthenticationInvalid(response)) {
        if (authMode === "cookie") clearCookieSession(true);
        return undefined;
      }
      if (response.status === 404) {
        pendingCookieCandidate = undefined;
        return undefined;
      }
      if (!response.ok) throw await parseError(response);
      let body: unknown;
      try { body = await response.json(); } catch { throw new AuthSessionError("認証サービスから無効な応答が返されました。"); }
      const envelope = mapCookieEnvelope(body);
      if (restoreEpoch !== authEpoch || signingOut) {
        throw new AuthSessionError("サインイン状態が変わりました。もう一度お試しください。", "unauthorized", 401);
      }
      if (cookieLocked) {
        const expected = cookieIdentity ?? (session ? cookieSessionIdentity(session) : undefined);
        if (expected && !sameCookieSession(expected, envelope.session)) {
          throw new AuthSessionError("サインイン状態の対象が変わりました。現在の画面を再利用できません。", "forbidden", 403);
        }
        pendingCookieCandidate = { session: envelope.session, epoch: restoreEpoch };
        return envelope.session;
      }
      return adoptCookieSession(envelope.session);
    })().finally(() => {
      cookieCurrentInFlight = undefined;
    });
    return cookieCurrentInFlight;
  };

  const commitCookieSession = (): AuthSessionSnapshot | undefined => {
    const candidate = pendingCookieCandidate;
    if (cookieLogoutIntent || !candidate || candidate.epoch !== authEpoch || signingOut || !cookieLocked) return undefined;
    pendingCookieCandidate = undefined;
    return adoptCookieSession(candidate.session);
  };

  /**
   * Complete the server-side AoiTalk receiver assertion.  The callback only
   * leaves a same-origin HttpOnly binding cookie in the browser; the body is
   * intentionally an empty JSON object and never contains code, state, a
   * provider assertion, or bearer credentials.  A single in-flight request
   * also makes React StrictMode effect replay safe.
   */
  const completeAoiTalk = (): Promise<AuthSessionSnapshot> => {
    if (signingOut) return Promise.reject(new AuthSessionError("サインアウト処理中です。", "unauthorized", 401));
    if (cookieLogoutIntent) return Promise.reject(new AuthSessionError("サインアウト後は本人操作で再認証を開始してください。", "unauthorized", 401));
    // The local entry document owns its one-time nonce and completes the
    // handoff before the protected SPA is loaded.  The browser client must not
    // manufacture an empty local completion payload.
    if (cookieAuthEntrypoint === "local") {
      return Promise.reject(new AuthSessionError("ローカル認証は入口ページから開始してください。", "invalid_request", 422));
    }
    if (aoiTalkCompleteInFlight) return aoiTalkCompleteInFlight;
    // Advance the auth boundary before starting the request so an older
    // bootstrap issue or refresh response cannot commit after this handoff.
    const completionEpoch = ++authEpoch;
    aoiTalkCompleteInFlight = (async () => {
      const response = await rawFetch(cookieAuthRoutes.complete, {
        method: "POST",
        body: "{}",
        credentials: "same-origin",
      });
      if (!response.ok) throw await parseError(response);
      let body: unknown;
      try { body = await response.json(); } catch { throw new AuthSessionError("認証サービスから無効な応答が返されました。"); }
      const envelope = mapCookieEnvelope(body);
      if (completionEpoch !== authEpoch || signingOut) {
        throw new AuthSessionError("サインイン状態が変わりました。もう一度お試しください。", "unauthorized", 401);
      }
      pendingCookieCandidate = undefined;
      return adoptCookieSession(envelope.session);
    })().finally(() => {
      aoiTalkCompleteInFlight = undefined;
    });
    return aoiTalkCompleteInFlight;
  };

  const refresh = async (): Promise<AuthSessionSnapshot> => {
    if (authMode === "cookie") {
      pendingCookieCandidate = undefined;
      clearCookieSession(true);
      throw new AuthSessionError("Studioセッションの有効期限が切れました。もう一度サインインしてください。", "unauthorized", 401);
    }
    if (refreshInFlight) return refreshInFlight;
    if (signingOut) throw new AuthSessionError("サインアウト処理中です。", "unauthorized", 401);
    if (!refreshToken || !session) {
      clearCredentials();
      throw new AuthSessionError("Studioセッションの有効期限が切れました。もう一度サインインしてください。", "unauthorized", 401);
    }
    const refreshEpoch = authEpoch;
    const currentRefresh = refreshToken;
    const refreshController = new AbortController();
    refreshAbortController = refreshController;
    refreshInFlight = (async () => {
      const response = await rawFetch("/api/v1/auth/refresh", {
        method: "POST",
        body: JSON.stringify({
          schema_version: "1.0",
          refresh_token: currentRefresh,
        }),
        signal: refreshController.signal,
      });
      if (!response.ok) {
        if (refreshEpoch === authEpoch && refreshToken === currentRefresh) clearCredentials();
        throw await parseError(response);
      }
      let body: unknown;
      try { body = await response.json(); } catch {
        if (refreshEpoch === authEpoch && refreshToken === currentRefresh) clearCredentials();
        throw new AuthSessionError("認証サービスから無効な応答が返されました。");
      }
      let credentials: AuthCredentials;
      try { credentials = mapCredentials(body); } catch (error) {
        if (refreshEpoch === authEpoch && refreshToken === currentRefresh) clearCredentials();
        throw error;
      }
      if (refreshEpoch !== authEpoch || refreshToken !== currentRefresh) throw new AuthSessionError("Studioセッションが変わりました。もう一度サインインしてください。", "unauthorized", 401);
      accessToken = credentials.accessToken;
      refreshToken = credentials.refreshToken;
      session = credentials.session;
      notifyState(true);
      return session;
    })().finally(() => {
      refreshInFlight = undefined;
      if (refreshAbortController === refreshController) refreshAbortController = undefined;
    });
    return refreshInFlight;
  };

  /**
   * Stop waiting for a refresh after a bounded UI grace period and return the
   * credential that was in memory before the race.  A dedicated sign-out
   * request can resolve the family from that retained digest even when the
   * refresh transaction committed after its browser request was aborted.
   */
  const waitForPendingRefresh = async (): Promise<string | undefined> => {
    const pendingRefresh = refreshInFlight;
    const refreshBeforeRace = refreshToken;
    if (!pendingRefresh) return refreshBeforeRace;
    let timeoutHandle: ReturnType<typeof setTimeout> | undefined;
    try {
      await Promise.race([
        pendingRefresh,
        new Promise<undefined>((resolve) => {
          timeoutHandle = globalThis.setTimeout(() => {
            refreshAbortController?.abort();
            resolve(undefined);
          }, 5000);
        }),
      ]);
    } catch { /* failed refresh may already have cleared the live credentials */ }
    finally { if (timeoutHandle !== undefined) globalThis.clearTimeout(timeoutHandle); }
    return refreshBeforeRace;
  };

  /** Existing Bearer-admin revocation; kept separate from browser sign-out. */
  const revoke = async (scope: "session" | "family" = "family"): Promise<void> => {
    if (authMode === "cookie") {
      await signOutCookie();
      return;
    }
    signingOut = true;
    const pendingRefresh = refreshInFlight;
    await waitForPendingRefresh();
    // Bearer revocation still needs the rotated access token when a refresh
    // server completed after the bounded grace period.  Dedicated sign-out
    // below does not need this wait because it revokes by refresh history.
    if (pendingRefresh && refreshInFlight === pendingRefresh) {
      try { await pendingRefresh; } catch { /* failed refresh may clear credentials */ }
    }
    const currentAccess = accessToken;
    const currentSession = session;
    authEpoch += 1;
    if (!currentAccess || !currentSession) {
      clearCredentials();
      signingOut = false;
      return;
    }
    const effectiveScope = scope === "family" && currentSession.familyId ? "family" : "session";
    const body = effectiveScope === "family"
      ? { schema_version: "1.0", action: "family", family_id: currentSession.familyId, reason: "user_sign_out", idempotency_key: `auth-revoke-family-${cryptoRandom()}` }
      : { schema_version: "1.0", action: "session", session_id: currentSession.sessionId, reason: "user_sign_out", idempotency_key: `auth-revoke-session-${cryptoRandom()}` };
    try {
      const response = await rawFetch(effectiveScope === "family" ? "/api/v1/auth/revoke-family" : "/api/v1/auth/revoke", { method: "POST", body: JSON.stringify(body) }, currentAccess);
      if (!response.ok && response.status !== 401) throw await parseError(response);
      try { await response.arrayBuffer(); } catch { /* body is optional */ }
    } finally {
      clearCredentials();
      signingOut = false;
    }
  };

  /** Cookie logout is server-authoritative and never derives a family id in JS. */
  const signOutCookie = async (): Promise<void> => {
    signingOut = true;
    setCookieLogoutIntent();
    authEpoch += 1;
    pendingCookieCandidate = undefined;
    let failure: unknown;
    try {
      const response = await rawFetch(cookieAuthRoutes.logout, {
        method: "POST",
        body: "{}",
        credentials: "same-origin",
      });
      if (!response.ok && response.status !== 401) failure = await parseError(response);
      try { await response.arrayBuffer(); } catch { /* body is optional */ }
    } catch (error) {
      failure = error;
    } finally {
      // Keep server revoke errors distinct from local cleanup: the browser is
      // always returned to a signed-out local state, while the caller still
      // receives the server failure for bounded re-auth handling.
      authMode = "bearer";
      cookieExpiryNotified = false;
      clearCookieSession(false, true);
      signingOut = false;
    }
    if (failure) throw failure;
  };

  /**
   * Browser sign-out uses the refresh credential as the final authority.  It
   * does not rotate the credential and does not depend on a possibly expired
   * access token.  ``refreshBeforeRace`` is intentionally used when a refresh
   * failed or was aborted and cleared live state: the server retains that
   * history row specifically so this endpoint can still revoke its family.
   */
  const signOut = async (scope: "session" | "family" = "family"): Promise<void> => {
    if (authMode === "cookie") {
      await signOutCookie();
      return;
    }
    // Explicit session revocation remains available to callers that need the
    // legacy Bearer boundary; the normal browser action always uses family.
    if (scope !== "family") {
      await revoke(scope);
      return;
    }
    signingOut = true;
    const refreshBeforeRace = await waitForPendingRefresh();
    const currentRefresh = refreshToken ?? refreshBeforeRace;
    // Increment before issuing sign-out so a late rotation response can never
    // restore credentials after the user has crossed the auth boundary.
    authEpoch += 1;
    try {
      if (currentRefresh) {
        const response = await rawFetch("/api/v1/auth/signout", {
          method: "POST",
          body: JSON.stringify({ schema_version: "1.0", refresh_token: currentRefresh, reason: "user_sign_out" }),
        });
        if (!response.ok && response.status !== 401) throw await parseError(response);
        try { await response.arrayBuffer(); } catch { /* body is optional */ }
      } else {
        // A malformed local state may have no refresh credential.  Preserve a
        // best-effort Bearer fallback, but never send a body credential to the
        // old endpoint when the dedicated token is available.
        const currentAccess = accessToken;
        const currentSession = session;
        if (currentAccess && currentSession) {
          const body = { schema_version: "1.0", action: "family", family_id: currentSession.familyId, reason: "user_sign_out", idempotency_key: `auth-revoke-family-${cryptoRandom()}` };
          const response = await rawFetch("/api/v1/auth/revoke-family", { method: "POST", body: JSON.stringify(body) }, currentAccess);
          if (!response.ok && response.status !== 401) throw await parseError(response);
          try { await response.arrayBuffer(); } catch { /* body is optional */ }
        }
      }
    } finally {
      clearCredentials();
      signingOut = false;
    }
  };

  const transport: BrowserAuthSession = {
    getAccessToken: () => authMode === "bearer" ? accessToken : undefined,
    getRefreshToken: () => authMode === "bearer" ? refreshToken : undefined,
    getSession: () => session,
    getAuthMode: () => authMode,
    getCookieAuthEntrypoint: () => cookieAuthEntrypoint,
    getCookieReauthStartPath: () => cookieAuthRoutes.entry,
    clearCookieLogoutIntent,
    syncProjectScope: (projectId) => {
      if (authMode !== "cookie" || !session || !projectId) return;
      session = { ...session, projectId };
      cookieIdentity = cookieSessionIdentity(session);
    },
    commitCookieSession,
    canRefresh: () => authMode === "bearer" && Boolean(refreshToken && session),
    issue,
    restoreCookieSession,
    completeAoiTalk,
    refresh,
    revoke,
    signOut,
    subscribe: (listener) => { stateListeners.add(listener); return () => stateListeners.delete(listener); },
    fetch: async (input, init = {}) => {
      if (cookieLogoutIntent) {
        throw new AuthSessionError("サインアウト後は本人操作で再認証を開始してください。", "unauthorized", 401);
      }
      if (authMode === "cookie") {
        if (requestHasAuthorization(input, init)) {
          throw new AuthSessionError("Cookie認証とBearer認証を同時に指定できません。", "invalid_request", 422);
        }
        if (cookieLocked && !(pendingCookieCandidate && authPath(input) === "/api/v1/session" && requestMethod(input, init) === "GET")) {
          throw new AuthSessionError("Studioセッションの有効期限が切れました。再認証後にもう一度お試しください。", "unauthorized", 401);
        }
        const first = await rawFetch(input, { ...init, credentials: "same-origin" });
        if (await isCookieAuthenticationInvalid(first)) clearCookieSession(true);
        return first;
      }
      const first = await rawFetch(input, init, accessToken);
      const path = authPath(input);
      if (first.status !== 401 || AUTH_PATHS.has(path) || signingOut || !refreshToken || !session) return first;
      try {
        await refresh();
      } catch {
        // Return the original 401 so the calling semantic adapter emits its
        // normal safe error.  The failed refresh has already cleared state.
        return first;
      }
      // Exactly one retry.  A second 401 is returned to the caller and never
      // causes a refresh loop.
      return rawFetch(input, init, accessToken);
    },
  };
  return transport;
}

function cryptoRandom(): string {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  return `${Date.now()}-${Math.random().toString(36).slice(2)}`;
}
