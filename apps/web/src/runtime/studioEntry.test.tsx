import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../App", async () => {
  const React = await import("react");
  return {
    default: function EntryProbeApp({ onSignOut, coreApiClient }: { onSignOut?: () => void; coreApiClient?: { getSession?: () => Promise<{ projectId?: string }> } }) {
      const [project, setProject] = React.useState<string>();
      React.useEffect(() => {
        void coreApiClient?.getSession?.().then((session) => setProject(session.projectId));
      }, [coreApiClient]);
      return (
        <main data-testid="studio-app">
          <p data-testid="studio-project">{project ?? ""}</p>
          {onSignOut && <button type="button" onClick={onSignOut}>App sign out</button>}
        </main>
      );
    },
  };
});

import { mapDirectEntryContext } from "../api/directEntry";
import { StudioEntryRuntime } from "./productionRuntime";

const directSession = {
  session_id: "ses_direct_entry_0001",
  principal_id: "prn_direct_entry_0001",
  workspace_id: "wsp_direct_entry_0001",
  project_id: "prj_direct_entry_0001",
  role: "owner",
  policy_version: 2,
};

function json(value: unknown, status = 200) {
  return new Response(JSON.stringify(value), { status, headers: { "content-type": "application/json" } });
}

function sessionProjection() {
  return {
    session_id: directSession.session_id,
    principal_id: directSession.principal_id,
    expires_at: "2030-01-01T00:00:00Z",
    scope: { workspace_id: directSession.workspace_id, project_id: directSession.project_id },
  };
}

function pathOf(input: RequestInfo | URL): string {
  const raw = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
  return new URL(raw, "https://studio.test").pathname;
}

beforeEach(() => {
  window.history.replaceState(null, "", "/");
  sessionStorage.clear();
  localStorage.clear();
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  sessionStorage.clear();
  localStorage.clear();
});

describe("Studio entry boundary", () => {
  it("opens the app on the direct entry with fresh storage and no credential", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = pathOf(input);
      if (path === "/api/v1/entry") return json({ schema_version: "1.0", entry: "direct", auth_required: false });
      if (path === "/api/v1/entry/context") return json({ schema_version: "1.0", entry: "direct", auth_required: false, session: directSession });
      if (path === "/api/v1/session") return json(sessionProjection());
      return json([]);
    });

    render(<StudioEntryRuntime fetchImpl={fetchImpl} />);

    expect(await screen.findByTestId("studio-app")).toBeTruthy();
    await waitFor(() => expect(screen.getByTestId("studio-project").textContent).toBe(directSession.project_id));
    expect(screen.queryByLabelText("Bootstrap credential")).toBeNull();
    expect(screen.queryByText(/サインイン|ローカル認証/)).toBeNull();
    expect(screen.queryByRole("button", { name: "App sign out" })).toBeNull();

    expect(fetchImpl).toHaveBeenCalled();
    for (const [input, init] of fetchImpl.mock.calls) {
      expect(pathOf(input).startsWith("/api/v1/auth/")).toBe(false);
      expect(init?.credentials).toBe("omit");
      expect(new Headers(init?.headers).has("Authorization")).toBe(false);
    }
    // Only UI hints (for example the remembered project) may be stored; no
    // credential, session token, or auth marker is ever written.
    const storedKeys = [...Array(sessionStorage.length).keys()].map((index) => sessionStorage.key(index) ?? "")
      .concat([...Array(localStorage.length).keys()].map((index) => localStorage.key(index) ?? ""));
    for (const key of storedKeys) expect(key).not.toMatch(/token|auth|cookie|credential|logout/i);
  });

  it("keeps sign-in on the authenticated public entry", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => json({ schema_version: "1.0", entry: "public", auth_required: true }));
    const original = globalThis.fetch;
    // The public runtime uses the global fetch for its own auth transport.
    globalThis.fetch = vi.fn<typeof fetch>(async (input) => {
      if (pathOf(input) === "/api/v1/auth/aoitalk/current") return json({ error: { code: "unauthorized" } }, 401);
      return json([]);
    });
    try {
      render(<StudioEntryRuntime fetchImpl={fetchImpl} />);
      expect(await screen.findByLabelText("Bootstrap credential")).toBeTruthy();
      expect(screen.queryByTestId("studio-app")).toBeNull();
    } finally {
      globalThis.fetch = original;
    }
  });

  it("continues an AoiTalk sign-in on the public entry without any additional input", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => json({ schema_version: "1.0", entry: "public", auth_required: true }));
    const original = globalThis.fetch;
    globalThis.fetch = vi.fn<typeof fetch>(async (input) => {
      const path = pathOf(input);
      if (path === "/api/v1/auth/aoitalk/current") {
        return json({ schema_version: "1.0", transport: "cookie", can_refresh: false, session: { ...directSession, session_id: "ses_aoitalk_sso_0001" }, entry_path: "/" });
      }
      if (path === "/api/v1/session") return json(sessionProjection());
      return json([]);
    });
    try {
      render(<StudioEntryRuntime fetchImpl={fetchImpl} />);
      expect(await screen.findByTestId("studio-app")).toBeTruthy();
      expect(screen.queryByLabelText("Bootstrap credential")).toBeNull();
    } finally {
      globalThis.fetch = original;
    }
  });

  it("reports an unreachable API instead of showing a sign-in form", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => json({ error: { code: "unavailable" } }, 503));
    render(<StudioEntryRuntime fetchImpl={fetchImpl} />);
    expect(await screen.findByRole("alert")).toBeTruthy();
    expect(screen.getByRole("button", { name: "再試行" })).toBeTruthy();
    expect(screen.queryByLabelText("Bootstrap credential")).toBeNull();
  });

  it("rejects a direct context that carries a credential-shaped field", () => {
    expect(() => mapDirectEntryContext({ schema_version: "1.0", entry: "direct", auth_required: false, session: { ...directSession, access_token: "x" } })).toThrow();
    expect(() => mapDirectEntryContext({ schema_version: "1.0", entry: "public", auth_required: true, session: directSession })).toThrow();
  });
});
