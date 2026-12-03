import { describe, expect, it, vi } from "vitest";
import { createFakeProjectApiClient, createHttpProjectApiClient } from "./projectClient";

function json(value: unknown, status = 200): Response {
  return new Response(JSON.stringify(value), { status, headers: { "Content-Type": "application/json" } });
}

const session = {
  session_id: "ses_project_test_0001",
  principal_id: "prn_project_test_0001",
  expires_at: "2026-09-02T00:00:00Z",
  scope: { workspace_id: "wsp_project_test_0001", project_id: "prj_project_test_0001" },
};

describe("project HTTP adapter", () => {
  it("lists the server-owned current-workspace projection without browser scope headers", async () => {
    const fetchImpl = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      expect(String(input)).toBe("http://studio.test/api/v1/projects");
      expect(init?.method).toBeUndefined();
      const headers = new Headers(init?.headers);
      expect(headers.get("x-role")).toBeNull();
      expect(headers.get("x-workspace-id")).toBeNull();
      expect(headers.get("x-project-id")).toBeNull();
      return json([{ project_id: "prj_project_test_0001", workspace_id: "wsp_project_test_0001", label: "Main", created_at: "2026-09-01T00:00:00Z" }]);
    });
    const client = createHttpProjectApiClient({ baseUrl: "http://studio.test", getToken: () => "memory-token", fetchImpl });
    await expect(client.listProjects()).resolves.toEqual([{ projectId: "prj_project_test_0001", workspaceId: "wsp_project_test_0001", label: "Main", createdAt: "2026-09-01T00:00:00Z" }]);
  });

  it("creates with an idempotency key and no workspace/role fields", async () => {
    const fetchImpl = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body));
      expect(body).toEqual({ label: "New project", idempotency_key: "project-create-test-0001" });
      expect(body.workspace_id).toBeUndefined();
      expect(body.role).toBeUndefined();
      expect(new Headers(init?.headers).get("Idempotency-Key")).toBe("project-create-test-0001");
      return json({ project_id: "prj_project_test_0002", workspace_id: "wsp_project_test_0001", label: "New project", created_at: "2026-09-02T00:00:00Z", warnings: [{ code: "moss_image_workflow_seed_degraded" }] }, 201);
    });
    const client = createHttpProjectApiClient({ fetchImpl });
    await expect(client.createProject({ label: " New project ", idempotencyKey: "project-create-test-0001" })).resolves.toMatchObject({ projectId: "prj_project_test_0002", label: "New project" });
  });

  it("switches by target project id only and rehydrates the returned session", async () => {
    const fetchImpl = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      expect(String(input)).toBe("/api/v1/session/project");
      expect(init?.method).toBe("POST");
      expect(JSON.parse(String(init?.body))).toEqual({ project_id: "prj_project_test_0002" });
      const body = JSON.parse(String(init?.body));
      expect(body.workspace_id).toBeUndefined();
      expect(body.role).toBeUndefined();
      return json({ ...session, scope: { ...session.scope, project_id: "prj_project_test_0002" }, warnings: [{ code: "moss_image_workflow_seed_degraded" }] });
    });
    const client = createHttpProjectApiClient({ fetchImpl });
    await expect(client.switchProject("prj_project_test_0002")).resolves.toMatchObject({ workspaceId: "wsp_project_test_0001", projectId: "prj_project_test_0002" });
  });

  it("rejects malformed target ids before making a request", async () => {
    const fetchImpl = vi.fn();
    const client = createHttpProjectApiClient({ fetchImpl });
    await expect(client.switchProject("asset-not-project")).rejects.toMatchObject({ status: 422, code: "invalid_request" });
    expect(fetchImpl).not.toHaveBeenCalled();
  });
});

describe("project fake adapter", () => {
  it("replays a create response for the same idempotency key", async () => {
    const client = createFakeProjectApiClient();
    const first = await client.createProject({ label: "Repeat", idempotencyKey: "project-create-repeat-0001" });
    const second = await client.createProject({ label: "Repeat", idempotencyKey: "project-create-repeat-0001" });
    expect(second).toEqual(first);
    expect((await client.listProjects()).filter((item) => item.label === "Repeat")).toHaveLength(1);
  });
});
