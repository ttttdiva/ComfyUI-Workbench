import { afterEach, describe, expect, it, vi } from "vitest";
import { AuthSessionError, createBrowserAuthSession, mapCookieEnvelope, resolveStudioAuthEntrypoint } from "./auth";

const session = {
  session_id: "ses_test_0001",
  family_id: "rtf_test_0001",
  principal_id: "prn_test_0001",
  workspace_id: "wsp_test_0001",
  project_id: "prj_test_0001",
  role: "owner",
  policy_version: 1,
  generation: 0,
  access_expires_at: "2030-01-01T00:00:00Z",
  refresh_expires_at: "2030-02-01T00:00:00Z",
};

function response(value: unknown, status = 200) {
  return new Response(JSON.stringify(value), { status, headers: { "content-type": "application/json" } });
}

function cookieEnvelope(nextSession = session) {
  return { schema_version: "1.0", transport: "cookie", can_refresh: false, session: nextSession, entry_path: "/studio/entry" };
}

afterEach(() => {
  sessionStorage.clear();
  localStorage.clear();
});

describe("browser auth transport", () => {
  it("uses only the fixed local route family when local direct mode is selected", async () => {
    const paths: string[] = [];
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      paths.push(path);
      if (path === "/api/v1/auth/local/current") return response(cookieEnvelope());
      if (path === "/api/v1/auth/local/logout") return response({ schema_version: "1.0", revoked: true });
      throw new Error(`unexpected route ${path}`);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl, cookieAuthEntrypoint: "local" });
    expect(auth.getCookieAuthEntrypoint()).toBe("local");
    expect(auth.getCookieReauthStartPath()).toBe("/api/v1/auth/local/entry");
    await auth.restoreCookieSession();
    await expect(auth.completeAoiTalk!()).rejects.toMatchObject({ code: "invalid_request", status: 422 });
    await auth.signOut();
    expect(paths).toEqual([
      "/api/v1/auth/local/current",
      "/api/v1/auth/local/logout",
    ]);
    expect(auth.getAccessToken()).toBeUndefined();
    expect(auth.canRefresh()).toBe(false);
  });

  it("fails closed for an unknown auth entrypoint hint", () => {
    expect(() => createBrowserAuthSession({ cookieAuthEntrypoint: "unexpected" as never })).toThrow(AuthSessionError);
    const meta = document.createElement("meta");
    meta.name = "studio-auth-entrypoint";
    meta.content = "unexpected";
    document.head.append(meta);
    expect(() => resolveStudioAuthEntrypoint()).toThrow(AuthSessionError);
    meta.remove();
  });

  it("fails closed when the routing hint is duplicated", () => {
    const first = document.createElement("meta");
    first.name = "studio-auth-entrypoint";
    first.content = "local";
    const second = document.createElement("meta");
    second.name = "studio-auth-entrypoint";
    second.content = "public";
    document.head.append(first, second);
    expect(() => resolveStudioAuthEntrypoint()).toThrow(AuthSessionError);
    first.remove();
    second.remove();
  });

  it("issues through the bootstrap session route and keeps credentials out of browser storage", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      expect(String(input)).toBe("/api/v1/auth/session");
      expect(new Headers(init?.headers).get("Authorization")).toBeNull();
      expect(JSON.parse(String(init?.body))).toEqual({ schema_version: "1.0", grant_type: "bootstrap_token", bootstrap_token: "bst_test_credential_1234" });
      return response({ schema_version: "1.0", token_type: "Bearer", access_token: "acc_memory_001", refresh_token: "str_memory_001", session });
    });
    const auth = createBrowserAuthSession({ fetchImpl });
    const issued = await auth.issue({ bootstrapToken: "bst_test_credential_1234" });
    expect(issued.sessionId).toBe("ses_test_0001");
    expect(auth.getAccessToken()).toBe("acc_memory_001");
    expect(auth.getRefreshToken()).toBe("str_memory_001");
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
  });

  it("completes the AoiTalk receiver with an empty same-origin JSON body", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      expect(String(input)).toBe("/api/v1/auth/aoitalk/complete");
      expect(init?.method).toBe("POST");
      expect(init?.credentials).toBe("same-origin");
      expect(new Headers(init?.headers).get("Authorization")).toBeNull();
      expect(new Headers(init?.headers).get("Content-Type")).toBe("application/json");
      expect(JSON.parse(String(init?.body))).toEqual({});
      return response(cookieEnvelope());
    });
    const auth = createBrowserAuthSession({ fetchImpl });
    const completed = await auth.completeAoiTalk?.();
    expect(completed?.sessionId).toBe("ses_test_0001");
    expect(auth.getAccessToken()).toBeUndefined();
    expect(auth.getRefreshToken()).toBeUndefined();
    expect(auth.getAuthMode()).toBe("cookie");
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
  });

  it("does not opt into credentials for a cross-origin completion URL", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      expect(String(input)).toBe("https://receiver.test/api/v1/auth/aoitalk/complete");
      expect(init?.credentials).toBe("same-origin");
      expect(new Headers(init?.headers).get("Authorization")).toBeNull();
      return response(cookieEnvelope());
    });
    const auth = createBrowserAuthSession({ baseUrl: "https://receiver.test", fetchImpl });
    await auth.completeAoiTalk!();
    expect(auth.getAccessToken()).toBeUndefined();
    expect(auth.getAuthMode()).toBe("cookie");
  });

  it("restores a cookie session from the read-only current route without adopting credentials", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      expect(String(input)).toBe("/api/v1/auth/aoitalk/current");
      expect(init?.method).toBe("GET");
      expect(init?.credentials).toBe("same-origin");
      expect(new Headers(init?.headers).get("Authorization")).toBeNull();
      return response(cookieEnvelope());
    });
    const auth = createBrowserAuthSession({ fetchImpl });
    const restored = await auth.restoreCookieSession();
    expect(restored?.sessionId).toBe("ses_test_0001");
    expect(auth.getAuthMode()).toBe("cookie");
    expect(auth.getAccessToken()).toBeUndefined();
    expect(auth.getRefreshToken()).toBeUndefined();
    expect(auth.canRefresh()).toBe(false);
  });

  it("records a server-confirmed cookie project switch for later revalidation", async () => {
    const auth = createBrowserAuthSession({ fetchImpl: vi.fn<typeof fetch>(async () => response(cookieEnvelope())) });
    await auth.restoreCookieSession();
    auth.syncProjectScope("prj_cookie_switch_0001");
    expect(auth.getSession()?.projectId).toBe("prj_cookie_switch_0001");
  });

  it("does not let a late current response replace a newer Bearer issue", async () => {
    let resolveCurrent!: (value: Response) => void;
    let currentStarted!: () => void;
    const currentReady = new Promise<void>((resolve) => { currentStarted = resolve; });
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/current") {
        currentStarted();
        return new Promise<Response>((resolve) => { resolveCurrent = resolve; });
      }
      if (path === "/api/v1/auth/session") return response({ access_token: "acc_new_issue", refresh_token: "str_new_issue", session });
      throw new Error(`unexpected route ${path}`);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    const current = auth.restoreCookieSession();
    await currentReady;
    await auth.issue({ bootstrapToken: "bst_test_credential_1234" });
    resolveCurrent(response(cookieEnvelope()));
    await expect(current).rejects.toMatchObject({ status: 401 });
    expect(auth.getAuthMode()).toBe("bearer");
    expect(auth.getAccessToken()).toBe("acc_new_issue");
  });

  it("does not let a late current response restore a cookie session after logout", async () => {
    let currentCalls = 0;
    let resolveCurrent!: (value: Response) => void;
    let currentStarted!: () => void;
    const currentReady = new Promise<void>((resolve) => { currentStarted = resolve; });
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/current") {
        currentCalls += 1;
        if (currentCalls === 1) return response(cookieEnvelope());
        currentStarted();
        return new Promise<Response>((resolve) => { resolveCurrent = resolve; });
      }
      if (path === "/api/v1/auth/aoitalk/logout") return response({ schema_version: "1.0", transport: "cookie", revoked: true });
      throw new Error(`unexpected route ${path}`);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    await auth.restoreCookieSession();
    const current = auth.restoreCookieSession();
    await currentReady;
    const signOut = auth.signOut();
    resolveCurrent(response(cookieEnvelope()));
    await expect(current).rejects.toMatchObject({ status: 401 });
    await signOut;
    expect(auth.getSession()).toBeUndefined();
    expect(auth.getAuthMode()).toBe("bearer");
  });

  it.each([401, 404])("keeps the Bearer sign-in fallback when cookie current returns %s", async (status) => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({ error: { code: "unauthorized" } }, status));
    const auth = createBrowserAuthSession({ fetchImpl });
    await expect(auth.restoreCookieSession()).resolves.toBeUndefined();
    expect(auth.getAuthMode()).toBe("bearer");
    expect(auth.getSession()).toBeUndefined();
  });

  it("treats canonical authentication-invalid current 403 as an expired cookie fallback", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({ error: { code: "auth_invalid" } }, 403));
    const auth = createBrowserAuthSession({ fetchImpl });
    await expect(auth.restoreCookieSession()).resolves.toBeUndefined();
    expect(auth.getAuthMode()).toBe("bearer");
    expect(auth.getSession()).toBeUndefined();
  });

  it("sends cookie API requests once with same-origin credentials and no Authorization", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/current") return response(cookieEnvelope());
      expect(path).toBe("/api/v1/jobs");
      expect(init?.credentials).toBe("same-origin");
      expect(new Headers(init?.headers).get("Authorization")).toBeNull();
      return response({ ok: true });
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    await auth.restoreCookieSession();
    const result = await auth.fetch("http://studio.test/api/v1/jobs", { method: "POST", body: "{}" });
    expect(result.status).toBe(200);
  });

  it("rejects mixed Authorization callers before a cookie request reaches fetch", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response(cookieEnvelope()));
    const auth = createBrowserAuthSession({ fetchImpl });
    await auth.restoreCookieSession();
    await expect(auth.fetch("/api/v1/jobs", { headers: { Authorization: "Bearer caller_supplied" } })).rejects.toMatchObject({ status: 422, code: "invalid_request" });
    expect(fetchImpl).toHaveBeenCalledTimes(1);
  });

  it("expires cookie mode once on 401, but keeps it on permission 403", async () => {
    const stateChanges: boolean[] = [];
    let protectedCalls = 0;
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/current") return response(cookieEnvelope());
      protectedCalls += 1;
      return response({ error: { code: "forbidden" } }, 403);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    await auth.restoreCookieSession();
    auth.subscribe((authenticated) => stateChanges.push(authenticated));
    expect((await auth.fetch("http://studio.test/api/v1/jobs")).status).toBe(403);
    expect(auth.getSession()).toBeDefined();
    expect(stateChanges).toEqual([]);
    expect(protectedCalls).toBe(1);

    fetchImpl.mockImplementationOnce(async () => response(cookieEnvelope()));
    await auth.restoreCookieSession();
    stateChanges.length = 0;
    fetchImpl.mockImplementation(async (input) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/current") return response(cookieEnvelope());
      return response({ error: { code: "unauthorized" } }, 401);
    });
    expect((await auth.fetch("http://studio.test/api/v1/jobs")).status).toBe(401);
    await expect(auth.fetch("http://studio.test/api/v1/jobs")).rejects.toMatchObject({ status: 401 });
    expect(auth.getSession()).toBeUndefined();
    expect(stateChanges).toEqual([false]);
  });

  it("treats only the canonical authentication-invalid 403 as cookie expiry", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/current") return response(cookieEnvelope());
      return response({ error: { code: "auth_invalid" } }, 403);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    await auth.restoreCookieSession();
    const stateChanges: boolean[] = [];
    auth.subscribe((authenticated) => stateChanges.push(authenticated));
    expect((await auth.fetch("http://studio.test/api/v1/jobs")).status).toBe(403);
    expect(auth.getSession()).toBeUndefined();
    expect(stateChanges).toEqual([false]);
  });

  it("uses cookie logout with an empty body and no family identifier", async () => {
    const requests: Array<{ path: string; body?: string; authorization: string | null; credentials?: RequestCredentials }> = [];
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      requests.push({ path, body: init?.body ? String(init.body) : undefined, authorization: new Headers(init?.headers).get("Authorization"), credentials: init?.credentials });
      if (path === "/api/v1/auth/aoitalk/current") return response(cookieEnvelope());
      return response({ schema_version: "1.0", revoked: true });
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    await auth.restoreCookieSession();
    await auth.signOut();
    expect(requests.at(-1)).toEqual({ path: "/api/v1/auth/aoitalk/logout", body: "{}", authorization: null, credentials: "same-origin" });
    expect(auth.getSession()).toBeUndefined();
    expect(auth.getAuthMode()).toBe("bearer");
  });

  it("clears local cookie state while surfacing a cookie revoke failure", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/current") return response(cookieEnvelope());
      return response({ error: { code: "request_error" } }, 503);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    await auth.restoreCookieSession();
    await expect(auth.signOut()).rejects.toMatchObject({ status: 503 });
    expect(auth.getSession()).toBeUndefined();
    expect(auth.getAuthMode()).toBe("bearer");
  });

  it("keeps an explicit logout boundary after revoke failure and ignores a surviving cookie", async () => {
    let currentCalls = 0;
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/current") {
        currentCalls += 1;
        return response(cookieEnvelope());
      }
      throw new Error("logout transport failed");
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    await auth.restoreCookieSession();
    await expect(auth.signOut()).rejects.toThrow();
    await expect(auth.restoreCookieSession()).resolves.toBeUndefined();
    await expect(auth.fetch("http://studio.test/api/v1/jobs")).rejects.toMatchObject({ status: 401 });
    expect(currentCalls).toBe(1);
    expect(auth.getSession()).toBeUndefined();

    auth.clearCookieLogoutIntent();
    await auth.restoreCookieSession();
    expect(currentCalls).toBe(2);
    expect(auth.getSession()?.sessionId).toBe("ses_test_0001");
  });

  it("rejects token-shaped cookie envelopes", () => {
    expect(() => mapCookieEnvelope({ ...cookieEnvelope(), access_token: "secret" })).toThrow(AuthSessionError);
    expect(() => mapCookieEnvelope({ ...cookieEnvelope(), entry_path: "//evil.example" })).toThrow(AuthSessionError);
    expect(() => mapCookieEnvelope({ ...cookieEnvelope(), entry_path: "/studio\\entry" })).toThrow(AuthSessionError);
  });

  it("invalidates an older bootstrap issue when receiver completion starts", async () => {
    let resolveIssue!: (value: Response) => void;
    let issueStarted!: () => void;
    const started = new Promise<void>((resolve) => { issueStarted = resolve; });
    const fetchImpl = vi.fn<typeof fetch>(async (input, _init) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/session") {
        issueStarted();
        return new Promise<Response>((resolve) => { resolveIssue = resolve; });
      }
      if (path === "/api/v1/auth/aoitalk/complete") return response(cookieEnvelope());
      throw new Error(`unexpected route ${path}`);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    const oldIssue = auth.issue({ bootstrapToken: "bst_test_credential_1234" });
    await started;
    await auth.completeAoiTalk!();
    resolveIssue(response({ access_token: "acc_old_issue", refresh_token: "str_old_issue", session }));
    await expect(oldIssue).rejects.toMatchObject({ status: 401 });
    expect(auth.getAccessToken()).toBeUndefined();
    expect(auth.getAuthMode()).toBe("cookie");
  });

  it("does not send receiver completion while sign-out is in progress", async () => {
    let resolveSignOut!: (value: Response) => void;
    let signOutStarted!: () => void;
    let completeCalls = 0;
    const started = new Promise<void>((resolve) => { signOutStarted = resolve; });
    const fetchImpl = vi.fn<typeof fetch>(async (input, _init) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/session") return response({ access_token: "acc_before_signout", refresh_token: "str_before_signout", session });
      if (path === "/api/v1/auth/signout") {
        signOutStarted();
        return new Promise<Response>((resolve) => { resolveSignOut = resolve; });
      }
      if (path === "/api/v1/auth/aoitalk/complete") {
        completeCalls += 1;
        return response({ access_token: "acc_should_not_start", refresh_token: "str_should_not_start", session });
      }
      throw new Error(`unexpected route ${path}`);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    await auth.issue({ bootstrapToken: "bst_test_credential_1234" });
    const signOut = auth.signOut();
    await started;
    await expect(auth.completeAoiTalk!()).rejects.toMatchObject({ status: 401 });
    expect(completeCalls).toBe(0);
    resolveSignOut(response({ schema_version: "1.0", revoked: true }));
    await signOut;
    expect(auth.getAccessToken()).toBeUndefined();
    expect(auth.getRefreshToken()).toBeUndefined();
  });

  it("revokes a stale receiver family after sign-out wins the race without adopting its tokens", async () => {
    let resolveSignOut!: (value: Response) => void;
    let signOutStarted!: () => void;
    let resolveComplete!: (value: Response) => void;
    let completeStarted!: () => void;
    const signOutBodies: Array<Record<string, unknown>> = [];
    const completeReady = new Promise<void>((resolve) => { completeStarted = resolve; });
    const signOutReady = new Promise<void>((resolve) => { signOutStarted = resolve; });
    const fetchImpl = vi.fn<typeof fetch>(async (input, _init) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/session") return response({ access_token: "acc_before_race", refresh_token: "str_before_race", session });
      if (path === "/api/v1/auth/aoitalk/complete") {
        completeStarted();
        return new Promise<Response>((resolve) => { resolveComplete = resolve; });
      }
      if (path === "/api/v1/auth/signout") {
        signOutBodies.push(JSON.parse(String(_init?.body)) as Record<string, unknown>);
        if (signOutBodies.length === 1) {
          signOutStarted();
          return new Promise<Response>((resolve) => { resolveSignOut = resolve; });
        }
        return response({ schema_version: "1.0", revoked: true });
      }
      throw new Error(`unexpected route ${path}`);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    await auth.issue({ bootstrapToken: "bst_test_credential_1234" });
    const completion = auth.completeAoiTalk!();
    await completeReady;
    const signOut = auth.signOut();
    await signOutReady;
    resolveComplete(response(cookieEnvelope()));
    await expect(completion).rejects.toMatchObject({ status: 401 });
    expect(signOutBodies).toEqual([
      { schema_version: "1.0", refresh_token: "str_before_race", reason: "user_sign_out" },
    ]);
    expect(auth.getAccessToken()).toBe("acc_before_race");
    resolveSignOut(response({ schema_version: "1.0", revoked: true }));
    await signOut;
    expect(auth.getAccessToken()).toBeUndefined();
    expect(auth.getRefreshToken()).toBeUndefined();
  });

  it("keeps stale cookie completion rejected after sign-out", async () => {
    let resolveComplete!: (value: Response) => void;
    let completeStarted!: () => void;
    const started = new Promise<void>((resolve) => { completeStarted = resolve; });
    const fetchImpl = vi.fn<typeof fetch>(async (input, _init) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/complete") {
        completeStarted();
        return new Promise<Response>((resolve) => { resolveComplete = resolve; });
      }
      throw new Error(`unexpected route ${path}`);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    const completion = auth.completeAoiTalk!();
    await started;
    await auth.signOut();
    resolveComplete(response(cookieEnvelope()));
    await expect(completion).rejects.toMatchObject({ status: 401 });
    expect(auth.getAccessToken()).toBeUndefined();
    expect(auth.getRefreshToken()).toBeUndefined();
  });

  it("single-flights receiver completion and does not restore credentials after sign-out", async () => {
    let resolveComplete!: (value: Response) => void;
    let completeStarted!: () => void;
    let completeCalls = 0;
    const started = new Promise<void>((resolve) => { completeStarted = resolve; });
    const fetchImpl = vi.fn<typeof fetch>(async (input, _init) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/complete") {
        completeCalls += 1;
        completeStarted();
        return new Promise<Response>((resolve) => { resolveComplete = resolve; });
      }
      if (path === "/api/v1/auth/signout") return response({ schema_version: "1.0", revoked: true });
      throw new Error(`unexpected route ${path}`);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    const first = auth.completeAoiTalk!();
    await started;
    const second = auth.completeAoiTalk!();
    expect(second).toBe(first);
    const signOut = auth.signOut();
    resolveComplete(response(cookieEnvelope()));
    await signOut;
    await expect(first).rejects.toMatchObject({ status: 401 });
    expect(completeCalls).toBe(1);
    expect(auth.getAccessToken()).toBeUndefined();
    expect(auth.getRefreshToken()).toBeUndefined();
  });

  it("does not let a late receiver response replace a newer bootstrap issue", async () => {
    let resolveComplete!: (value: Response) => void;
    let completeStarted!: () => void;
    const started = new Promise<void>((resolve) => { completeStarted = resolve; });
    const fetchImpl = vi.fn<typeof fetch>(async (input, _init) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/complete") {
        completeStarted();
        return new Promise<Response>((resolve) => { resolveComplete = resolve; });
      }
      if (path === "/api/v1/auth/session") return response({ access_token: "acc_new_issue", refresh_token: "str_new_issue", session: { ...session, session_id: "ses_new_issue" } });
      throw new Error(`unexpected route ${path}`);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    const completion = auth.completeAoiTalk!();
    await started;
    await auth.issue({ bootstrapToken: "bst_test_credential_1234" });
    resolveComplete(response(cookieEnvelope()));
    await expect(completion).rejects.toMatchObject({ status: 401 });
    expect(auth.getAccessToken()).toBe("acc_new_issue");
    expect(auth.getRefreshToken()).toBe("str_new_issue");
    expect(auth.getSession()?.sessionId).toBe("ses_new_issue");
  });

  it("single-flights refresh and retries each concurrent 401 once with the rotated access token", async () => {
    let protectedCalls = 0;
    let refreshCalls = 0;
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/session") return response({ access_token: "acc_old", refresh_token: "str_old", session });
      if (path === "/api/v1/auth/refresh") {
        refreshCalls += 1;
        await new Promise((resolve) => setTimeout(resolve, 0));
        expect(JSON.parse(String(init?.body))).toEqual({ schema_version: "1.0", refresh_token: "str_old" });
        return response({ access_token: "acc_new", refresh_token: "str_new", session: { ...session, generation: 1 } });
      }
      if (path === "/api/v1/jobs") {
        protectedCalls += 1;
        const token = new Headers(init?.headers).get("Authorization");
        if (token === "Bearer acc_old") return response({ error: { code: "unauthorized" } }, 401);
        expect(token).toBe("Bearer acc_new");
        return response({ ok: true });
      }
      throw new Error(`unexpected route ${path}`);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    await auth.issue({ bootstrapToken: "bst_test_credential_1234" });
    const [first, second] = await Promise.all([auth.fetch("http://studio.test/api/v1/jobs"), auth.fetch("http://studio.test/api/v1/jobs")]);
    expect(first.status).toBe(200);
    expect(second.status).toBe(200);
    expect(refreshCalls).toBe(1);
    expect(protectedCalls).toBe(4);
    expect(auth.getAccessToken()).toBe("acc_new");
  });

  it("uses the refresh-token sign-out boundary and clears credentials even when the old access token is rejected", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/session") return response({ access_token: "acc_old", refresh_token: "str_old", session });
      expect(path).toBe("/api/v1/auth/signout");
      expect(new Headers(init?.headers).get("Authorization")).toBeNull();
      expect(JSON.parse(String(init?.body))).toEqual({ schema_version: "1.0", refresh_token: "str_old", reason: "user_sign_out" });
      return response({ schema_version: "1.0", revoked: true });
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    await auth.issue({ bootstrapToken: "bst_test_credential_1234" });
    await auth.signOut();
    expect(auth.getAccessToken()).toBeUndefined();
    expect(auth.getRefreshToken()).toBeUndefined();
    expect(auth.getSession()).toBeUndefined();
  });

  it("does not let a late refresh response restore credentials after sign-out", async () => {
    let resolveRefresh!: (value: Response) => void;
    let refreshStarted!: () => void;
    let signOutBody: Record<string, unknown> | null = null;
    const refreshReady = new Promise<void>((resolve) => { refreshStarted = resolve; });
    const fetchImpl = vi.fn<typeof fetch>(async (input, _init) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/session") return response({ access_token: "acc_old", refresh_token: "str_old", session });
      if (path === "/api/v1/jobs") return response({ error: { code: "unauthorized" } }, 401);
      if (path === "/api/v1/auth/refresh") {
        refreshStarted();
        return new Promise<Response>((resolve) => { resolveRefresh = resolve; });
      }
      if (path === "/api/v1/auth/signout") { signOutBody = JSON.parse(String(_init?.body)) as Record<string, unknown>; return response({ schema_version: "1.0", revoked: true }); }
      throw new Error(`unexpected route ${path}`);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    await auth.issue({ bootstrapToken: "bst_test_credential_1234" });
    const request = auth.fetch("http://studio.test/api/v1/jobs");
    await refreshReady;
    const signOut = auth.signOut("family");
    resolveRefresh(response({ access_token: "acc_late", refresh_token: "str_late", session: { ...session, generation: 1 } }));
    await signOut;
    expect((await request).status).toBe(401);
    expect(signOutBody).toEqual({ schema_version: "1.0", refresh_token: "str_late", reason: "user_sign_out" });
    expect(auth.getAccessToken()).toBeUndefined();
    expect(auth.getRefreshToken()).toBeUndefined();
  });
});
