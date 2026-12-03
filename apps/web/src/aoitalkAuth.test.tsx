import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { StrictMode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createBrowserAuthSession } from "./api/auth";
import { AuthGate } from "./runtime/productionRuntime";

const session = {
  session_id: "ses_aoi_test_0001",
  family_id: "fam_aoi_test_0001",
  principal_id: "prn_aoi_test_0001",
  workspace_id: "wsp_aoi_test_0001",
  project_id: "prj_aoi_test_0001",
};

function response(value: unknown, status = 200) {
  return new Response(JSON.stringify(value), { status, headers: { "content-type": "application/json" } });
}

function cookieEnvelope() {
  return { schema_version: "1.0", transport: "cookie", can_refresh: false, session, entry_path: "/studio/entry" };
}

beforeEach(() => {
  window.history.replaceState(null, "", "/studio/entry?surface=create");
  sessionStorage.clear();
  localStorage.clear();
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  sessionStorage.clear();
  localStorage.clear();
  window.history.replaceState(null, "", "/");
});

describe("Cookie auth entry", () => {
  it("checks current first under StrictMode and adopts a secret-free cookie snapshot", async () => {
    let currentCalls = 0;
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      expect(String(input)).toBe("/api/v1/auth/aoitalk/current");
      expect(init?.method).toBe("GET");
      expect(init?.credentials).toBe("same-origin");
      expect(new Headers(init?.headers).get("Authorization")).toBeNull();
      currentCalls += 1;
      return response(cookieEnvelope());
    });
    const auth = createBrowserAuthSession({ fetchImpl });
    const onAuthenticated = vi.fn();

    render(<StrictMode><AuthGate auth={auth} onAuthenticated={onAuthenticated} /></StrictMode>);
    await waitFor(() => expect(onAuthenticated).toHaveBeenCalledTimes(1));

    expect(currentCalls).toBe(1);
    expect(auth.getAuthMode()).toBe("cookie");
    expect(auth.getAccessToken()).toBeUndefined();
    expect(auth.getRefreshToken()).toBeUndefined();
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
  });

  it.each([401, 404])("keeps the Bootstrap gate when cookie current returns %s", async (status) => {
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      expect(String(input)).toBe("/api/v1/auth/aoitalk/current");
      return response({ error: { code: "unauthorized" } }, status);
    });
    const auth = createBrowserAuthSession({ fetchImpl });
    const onAuthenticated = vi.fn();

    render(<AuthGate auth={auth} onAuthenticated={onAuthenticated} />);
    expect(await screen.findByRole("heading", { name: "Generation Studioにサインイン" })).toBeInTheDocument();
    expect(onAuthenticated).not.toHaveBeenCalled();
    expect(auth.getAuthMode()).toBe("bearer");
  });

});
