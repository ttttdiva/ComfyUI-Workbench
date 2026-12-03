import { fireEvent, render, screen, waitFor, cleanup } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../App", async () => {
  const React = await import("react");
  return {
    default: function CookieLockedApp({ onSignOut, coreApiClient, sessionRefreshEpoch, onSessionRevalidated, onSessionRevalidationFailed }: { onSignOut: () => void; coreApiClient?: { getSession?: () => Promise<{ principalId?: string; workspaceId: string; projectId?: string }> }; sessionRefreshEpoch?: number; onSessionRevalidated?: (session: { principalId?: string; workspaceId: string; projectId?: string }) => boolean; onSessionRevalidationFailed?: () => void }) {
      const [draft, setDraft] = React.useState("");
      React.useEffect(() => {
        if (!sessionRefreshEpoch || !coreApiClient?.getSession) return;
        void coreApiClient.getSession().then((fresh) => { onSessionRevalidated?.(fresh); }).catch(() => onSessionRevalidationFailed?.());
      }, [coreApiClient, onSessionRevalidated, onSessionRevalidationFailed, sessionRefreshEpoch]);
      return (
        <main data-testid="preserved-app">
          <label>Draft<input aria-label="Draft" value={draft} onChange={(event) => setDraft(event.target.value)} /></label>
          <button type="button" onClick={onSignOut}>App sign out</button>
        </main>
      );
    },
  };
});

import { createBrowserAuthSession } from "../api/auth";
import { ProductionApp } from "./productionRuntime";

const session = {
  session_id: "ses_cookie_runtime_0001",
  family_id: "fam_cookie_runtime_0001",
  principal_id: "prn_cookie_runtime_0001",
  workspace_id: "wsp_cookie_runtime_0001",
  project_id: "prj_cookie_runtime_0001",
  role: "editor",
  policy_version: 3,
  generation: 0,
};

function response(value: unknown, status = 200) {
  return new Response(JSON.stringify(value), { status, headers: { "content-type": "application/json" } });
}

function cookieEnvelope(nextSession = session) {
  return { schema_version: "1.0", transport: "cookie", can_refresh: false, session: nextSession, entry_path: "/studio/entry" };
}

function sessionProjection() {
  return { session_id: session.session_id, principal_id: session.principal_id, expires_at: "2030-01-01T00:00:00Z", scope: { workspace_id: session.workspace_id, project_id: session.project_id } };
}

beforeEach(() => {
  window.history.replaceState(null, "", "/studio/entry");
  sessionStorage.clear();
  localStorage.clear();
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  sessionStorage.clear();
  localStorage.clear();
});

describe("Cookie expiry lock", () => {
  it("keeps the App draft mounted, blocks writes, and consumes one blocked popup attempt", async () => {
    let currentValid = true;
    let protectedCalls = 0;
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/current") return currentValid ? response(cookieEnvelope()) : response({ error: { code: "unauthorized" } }, 401);
      if (path === "/api/v1/session") return response(sessionProjection());
      if (path === "/api/v1/jobs") {
        protectedCalls += 1;
        return response({ error: { code: "unauthorized" } }, 401);
      }
      return response([]);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    await auth.restoreCookieSession();
    render(<ProductionApp auth={auth} />);
    const draft = await screen.findByLabelText("Draft");
    fireEvent.change(draft, { target: { value: "unsaved prompt" } });
    expect(draft).toHaveValue("unsaved prompt");

    currentValid = false;
    await auth.fetch("http://studio.test/api/v1/jobs");
    const dialog = await screen.findByRole("dialog", { name: "再認証が必要です" });
    expect(dialog).toBeInTheDocument();
    const initial = screen.getByRole("button", { name: "AoiTalkで再認証" });
    expect(document.activeElement).toBe(initial);
    const keydown = vi.fn();
    window.addEventListener("keydown", keydown);
    const signOut = screen.getByRole("button", { name: "サインアウト" });
    signOut.focus();
    fireEvent.keyDown(dialog, { key: "Tab" });
    expect(document.activeElement).toBe(initial);
    initial.focus();
    fireEvent.keyDown(dialog, { key: "Tab", shiftKey: true });
    expect(document.activeElement).toBe(signOut);
    expect(keydown).not.toHaveBeenCalled();
    window.removeEventListener("keydown", keydown);
    expect(screen.getByLabelText("Draft")).toHaveValue("unsaved prompt");
    const preservedHost = screen.getByTestId("auth-preserved-app-host");
    expect(preservedHost).toHaveAttribute("inert", "");
    expect(preservedHost).toHaveAttribute("aria-hidden", "true");
    await expect(auth.fetch("http://studio.test/api/v1/jobs", { method: "POST", body: "{}" })).rejects.toMatchObject({ status: 401 });
    expect(protectedCalls).toBe(1);

    const open = vi.spyOn(window, "open").mockReturnValue(null);
    const start = screen.getByRole("button", { name: "AoiTalkで再認証" });
    fireEvent.click(start);
    fireEvent.click(start);
    expect(open).toHaveBeenCalledTimes(1);
    expect(start).toBeDisabled();
    expect(screen.getByLabelText("Draft")).toHaveValue("unsaved prompt");
    currentValid = true;
  });

  it("unlocks after a same-scope readonly current recheck while preserving the App state", async () => {
    let expired = false;
    let sessionCalls = 0;
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/current") return expired ? response({ error: { code: "unauthorized" } }, 401) : response(cookieEnvelope());
      if (path === "/api/v1/session") {
        sessionCalls += 1;
        return response(sessionProjection());
      }
      if (path === "/api/v1/jobs") return response({ error: { code: "unauthorized" } }, 401);
      return response([]);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    const commit = vi.spyOn(auth, "commitCookieSession");
    await auth.restoreCookieSession();
    render(<ProductionApp auth={auth} />);
    const draft = await screen.findByLabelText("Draft");
    fireEvent.change(draft, { target: { value: "keep me" } });
    expired = true;
    await auth.fetch("http://studio.test/api/v1/jobs");
    expect(await screen.findByRole("dialog", { name: "再認証が必要です" })).toBeInTheDocument();
    expired = false;
    fireEvent.click(screen.getByRole("button", { name: "セッションを再確認" }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "再認証が必要です" })).not.toBeInTheDocument());
    expect(sessionCalls).toBeGreaterThan(1);
    expect(commit).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("auth-preserved-app-host")).not.toHaveAttribute("inert");
    expect(screen.getByTestId("auth-preserved-app-host")).not.toHaveAttribute("aria-hidden");
    expect(screen.getByLabelText("Draft")).toHaveValue("keep me");
  });

  it("keeps the old App locked when current revalidation changes identity", async () => {
    let current: unknown = cookieEnvelope();
    let protectedCalls = 0;
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/current") return current ? response(current) : response({ error: { code: "unauthorized" } }, 401);
      if (path === "/api/v1/session") return response(sessionProjection());
      if (path === "/api/v1/jobs") {
        protectedCalls += 1;
        return response({ error: { code: "unauthorized" } }, 401);
      }
      return response([]);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    await auth.restoreCookieSession();
    render(<ProductionApp auth={auth} />);
    const draft = await screen.findByLabelText("Draft");
    fireEvent.change(draft, { target: { value: "scope protected" } });
    await auth.fetch("http://studio.test/api/v1/jobs");
    expect(await screen.findByRole("dialog", { name: "再認証が必要です" })).toBeInTheDocument();
    current = cookieEnvelope({ ...session, principal_id: "prn_other_scope_0001" });
    fireEvent.click(screen.getByRole("button", { name: "セッションを再確認" }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("対象が変わりました"));
    await expect(auth.fetch("http://studio.test/api/v1/jobs", { method: "POST", body: "{}" })).rejects.toMatchObject({ status: 401 });
    expect(protectedCalls).toBe(1);
    expect(screen.getByLabelText("Draft")).toHaveValue("scope protected");
    expect(screen.getByRole("dialog", { name: "再認証が必要です" })).toBeInTheDocument();
  });

  it.each([
    { label: "role", role: "viewer", policy_version: session.policy_version },
    { label: "policy", role: session.role, policy_version: session.policy_version + 1 },
  ])("keeps the old App locked when current revalidation changes $label authorization", async (change) => {
    let current: unknown = cookieEnvelope();
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/current") return response(current);
      if (path === "/api/v1/session") return response(sessionProjection());
      if (path === "/api/v1/jobs") return response({ error: { code: "unauthorized" } }, 401);
      return response([]);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    const commit = vi.spyOn(auth, "commitCookieSession");
    await auth.restoreCookieSession();
    render(<ProductionApp auth={auth} />);
    const draft = await screen.findByLabelText("Draft");
    fireEvent.change(draft, { target: { value: `permission ${change.label}` } });
    await auth.fetch("http://studio.test/api/v1/jobs");
    await screen.findByRole("dialog", { name: "再認証が必要です" });

    current = cookieEnvelope({ ...session, role: change.role, policy_version: change.policy_version });
    fireEvent.click(screen.getByRole("button", { name: "セッションを再確認" }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("対象が変わりました"));
    expect(commit).not.toHaveBeenCalled();
    expect(screen.getByTestId("auth-preserved-app-host")).toHaveAttribute("inert", "");
    expect(screen.getByLabelText("Draft")).toHaveValue(`permission ${change.label}`);
  });

  it("retries fresh App session approval after a failed manual recheck without opening a popup", async () => {
    let expired = false;
    let sessionCalls = 0;
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/current") return response(cookieEnvelope());
      if (path === "/api/v1/session") {
        sessionCalls += 1;
        if (sessionCalls === 2) return response({ error: { code: "request_error" } }, 503);
        return response(sessionProjection());
      }
      if (path === "/api/v1/jobs") return expired ? response({ error: { code: "unauthorized" } }, 401) : response([]);
      return response([]);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    await auth.restoreCookieSession();
    render(<ProductionApp auth={auth} />);
    await screen.findByLabelText("Draft");
    expired = true;
    await auth.fetch("http://studio.test/api/v1/jobs");
    await screen.findByRole("dialog", { name: "再認証が必要です" });
    expired = false;
    fireEvent.click(screen.getByRole("button", { name: "セッションを再確認" }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("権限状態を確認できませんでした"));
    const open = vi.spyOn(window, "open").mockReturnValue(null);
    fireEvent.click(screen.getByRole("button", { name: "セッションを再確認" }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "再認証が必要です" })).not.toBeInTheDocument());
    expect(open).not.toHaveBeenCalled();
    expect(sessionCalls).toBeGreaterThanOrEqual(3);
  });

  it("closes the reserved blank when readonly current has already recovered the same scope", async () => {
    let expired = false;
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/current") return expired ? response({ error: { code: "unauthorized" } }, 401) : response(cookieEnvelope());
      if (path === "/api/v1/session") return response(sessionProjection());
      if (path === "/api/v1/jobs") return response({ error: { code: "unauthorized" } }, 401);
      return response([]);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    await auth.restoreCookieSession();
    render(<ProductionApp auth={auth} />);
    await screen.findByLabelText("Draft");
    expired = true;
    await auth.fetch("http://studio.test/api/v1/jobs");
    await screen.findByRole("dialog", { name: "再認証が必要です" });
    expired = false;
    const close = vi.fn();
    const replace = vi.fn();
    vi.spyOn(window, "open").mockReturnValue({ closed: false, close, opener: null, location: { replace } } as unknown as Window);
    fireEvent.click(screen.getByRole("button", { name: "AoiTalkで再認証" }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "再認証が必要です" })).not.toBeInTheDocument());
    expect(close).toHaveBeenCalledTimes(1);
    expect(replace).not.toHaveBeenCalled();
  });

  it("uses explicit logout to leave the locked mounted state and clear auth-scoped hints", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/current") return response(cookieEnvelope());
      if (path === "/api/v1/session") return response(sessionProjection());
      if (path === "/api/v1/jobs") return response({ error: { code: "unauthorized" } }, 401);
      if (path === "/api/v1/auth/aoitalk/logout") return response({ error: { code: "unauthorized" } }, 401);
      return response([]);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl });
    await auth.restoreCookieSession();
    sessionStorage.setItem("generation-studio:locked-hint", "prj_cookie_runtime_0001");
    render(<ProductionApp auth={auth} />);
    await screen.findByLabelText("Draft");
    await auth.fetch("http://studio.test/api/v1/jobs");
    await screen.findByRole("dialog", { name: "再認証が必要です" });
    fireEvent.click(screen.getByRole("button", { name: "サインアウト" }));
    await waitFor(() => expect(screen.getByRole("heading", { name: "Generation Studioにサインイン" })).toBeInTheDocument());
    expect(sessionStorage.getItem("generation-studio:locked-hint")).toBeNull();
  });

  it("uses the local fixed entry route for a single manual reauth attempt", async () => {
    let currentValid = true;
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/local/current") return currentValid ? response(cookieEnvelope()) : response({ error: { code: "unauthorized" } }, 401);
      if (path === "/api/v1/session") return response(sessionProjection());
      if (path === "/api/v1/jobs") return response({ error: { code: "unauthorized" } }, 401);
      return response([]);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl, cookieAuthEntrypoint: "local" });
    await auth.restoreCookieSession();
    render(<ProductionApp auth={auth} />);
    await screen.findByLabelText("Draft");

    currentValid = false;
    await auth.fetch("http://studio.test/api/v1/jobs");
    await screen.findByRole("dialog", { name: "再認証が必要です" });
    const replace = vi.fn();
    vi.spyOn(window, "open").mockReturnValue({ closed: false, close: vi.fn(), opener: null, location: { replace } } as unknown as Window);
    fireEvent.click(screen.getByRole("button", { name: "ローカル認証で再認証" }));
    await waitFor(() => expect(replace).toHaveBeenCalledTimes(1));
    expect(String(replace.mock.calls[0][0])).toContain("/api/v1/auth/local/entry");
    expect(String(replace.mock.calls[0][0])).not.toContain("aoitalk");
    expect(fetchImpl.mock.calls.some(([input]) => String(input).includes("/api/v1/auth/aoitalk/"))).toBe(false);
  });

  it("keeps local logout anonymous until the user follows the fixed entry link", async () => {
    let currentValid = true;
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = new URL(String(input), "http://studio.test").pathname;
      if (path === "/api/v1/auth/local/current") return currentValid ? response(cookieEnvelope()) : response({ error: { code: "unauthorized" } }, 401);
      if (path === "/api/v1/auth/local/logout") return response({ schema_version: "1.0", transport: "cookie", revoked: true });
      if (path === "/api/v1/session") return response(sessionProjection());
      return response([]);
    });
    const auth = createBrowserAuthSession({ baseUrl: "http://studio.test", fetchImpl, cookieAuthEntrypoint: "local" });
    await auth.restoreCookieSession();
    const open = vi.spyOn(window, "open").mockReturnValue(null);
    render(<ProductionApp auth={auth} />);
    await screen.findByLabelText("Draft");

    currentValid = false;
    fireEvent.click(screen.getByRole("button", { name: "App sign out" }));
    const entry = await screen.findByRole("link", { name: "ローカル認証を開始" });
    expect(entry).toHaveAttribute("href", "/api/v1/auth/local/entry");
    expect(open).not.toHaveBeenCalled();
  });
});
