import { describe, expect, it, vi } from "vitest";

import {
  createDirectEntrySession,
  loadDirectEntryContext,
  mapDirectEntryContext,
  resolveStudioEntry,
} from "./directEntry";

const directDescriptor = {
  schema_version: "1.0",
  entry: "direct",
  auth_required: false,
};

const directContext = {
  schema_version: "1.0",
  entry: "direct",
  auth_required: false,
  session: {
    session_id: "ses_direct_fixture_001",
    principal_id: "prn_direct_fixture_001",
    workspace_id: "wsp_direct_fixture_001",
    project_id: "prj_direct_fixture_001",
    role: "owner",
    policy_version: 1,
  },
};

describe("direct entry transport", () => {
  it("uses only the server entry descriptor to select direct or public", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify(directDescriptor), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    }));

    await expect(resolveStudioEntry("http://studio.test/", fetchImpl as typeof fetch)).resolves.toBe("direct");
    expect(fetchImpl).toHaveBeenCalledWith("http://studio.test/api/v1/entry", {
      method: "GET",
      credentials: "omit",
      headers: { Accept: "application/json" },
    });

    const publicFetch = vi.fn(async () => new Response(JSON.stringify({
      schema_version: "1.0",
      entry: "public",
      auth_required: true,
    }), { status: 200, headers: { "Content-Type": "application/json" } }));
    await expect(resolveStudioEntry("", publicFetch as typeof fetch)).resolves.toBe("public");
  });

  it("routes legacy and invalid descriptors through the authenticated public entry", async () => {
    const legacyFetch = vi.fn(async () => new Response(null, { status: 404 }));
    await expect(resolveStudioEntry("", legacyFetch as typeof fetch)).resolves.toBe("public");

    const invalidDescriptors = [
      { schema_version: "2.0", entry: "direct", auth_required: false },
      { schema_version: "1.0", entry: "direct", auth_required: true },
      { schema_version: "1.0", entry: "unknown", auth_required: false },
    ];
    for (const descriptor of invalidDescriptors) {
      const fetchImpl = vi.fn(async () => new Response(JSON.stringify(descriptor), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }));
      await expect(resolveStudioEntry("", fetchImpl as typeof fetch)).rejects.toMatchObject({ code: "request_error" });
    }

    const unauthorizedFetch = vi.fn(async () => new Response(null, { status: 401 }));
    await expect(resolveStudioEntry("", unauthorizedFetch as typeof fetch)).rejects.toMatchObject({ status: 401 });
  });

  it("loads a fresh direct context without any token fields", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify(directContext), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    }));

    const context = await loadDirectEntryContext("http://studio.test/", fetchImpl as typeof fetch);

    expect(fetchImpl).toHaveBeenCalledWith("http://studio.test/api/v1/entry/context", {
      method: "GET",
      credentials: "omit",
      headers: { Accept: "application/json" },
    });
    expect(context).toEqual({
      sessionId: "ses_direct_fixture_001",
      principalId: "prn_direct_fixture_001",
      workspaceId: "wsp_direct_fixture_001",
      projectId: "prj_direct_fixture_001",
      role: "owner",
      policyVersion: 1,
    });
    expect(context).not.toHaveProperty("accessToken");
    expect(context).not.toHaveProperty("refreshToken");
    expect(context).not.toHaveProperty("tokenType");

    for (const key of ["access_token", "refresh_token", "token_type"]) {
      expect(() => mapDirectEntryContext({
        ...directContext,
        session: { ...directContext.session, [key]: "must-not-cross-boundary" },
      })).toThrow();
    }
  });

  it("omits cookies and strips Authorization from direct API requests", async () => {
    const fetchImpl = vi.fn(async () => new Response("{}", { status: 200 }));
    const session = createDirectEntrySession({
      sessionId: "ses_direct_fixture_001",
      principalId: "prn_direct_fixture_001",
      workspaceId: "wsp_direct_fixture_001",
    }, { baseUrl: "http://studio.test", fetchImpl: fetchImpl as typeof fetch });

    await session.fetch("/api/v1/projects", {
      credentials: "include",
      headers: {
        Authorization: "Bearer caller-supplied-token",
        "X-Caller-Header": "preserved",
      },
    });

    expect(fetchImpl).toHaveBeenCalledOnce();
    const [url, init] = fetchImpl.mock.calls[0] as unknown as [RequestInfo | URL, RequestInit];
    expect(url).toBe("http://studio.test/api/v1/projects");
    expect(init.credentials).toBe("omit");
    const headers = new Headers(init.headers);
    expect(headers.get("Authorization")).toBeNull();
    expect(headers.get("X-Caller-Header")).toBe("preserved");
  });
});
