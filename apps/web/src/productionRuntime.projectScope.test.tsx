import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createDirectEntrySession } from "./api/directEntry";
import type { BrowserAuthSession } from "./api/auth";
import { DirectEntryApp } from "./runtime/productionRuntime";

vi.mock("./App", () => ({
  default: ({ onProjectScopeChanged }: { onProjectScopeChanged: (session: { principalId: string; workspaceId: string; projectId: string }) => void }) => (
    <button type="button" onClick={() => onProjectScopeChanged({
      principalId: "prn_scope_test_0001",
      workspaceId: "wsp_scope_test_0001",
      projectId: "prj_switched_0001",
    })}>
      Confirm server scope
    </button>
  ),
}));

const initialSession = {
  sessionId: "ses_scope_test_0001",
  principalId: "prn_scope_test_0001",
  workspaceId: "wsp_scope_test_0001",
  projectId: "prj_initial_0001",
};

function authForEntry(entry: "direct" | "public" | undefined, mode: "bearer" | "cookie") {
  const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({
    session_id: initialSession.sessionId,
    principal_id: initialSession.principalId,
    expires_at: "2099-01-01T00:00:00Z",
    scope: { workspace_id: initialSession.workspaceId, project_id: initialSession.projectId },
  }), { status: 200, headers: { "Content-Type": "application/json" } }));
  const auth = createDirectEntrySession(initialSession, { fetchImpl });
  const syncProjectScope = vi.fn(auth.syncProjectScope.bind(auth));
  auth.syncProjectScope = syncProjectScope;
  auth.getAuthMode = () => mode;
  auth.getStudioEntry = entry ? () => entry : undefined;
  return { auth, syncProjectScope };
}

async function confirmServerScope(auth: BrowserAuthSession) {
  render(<DirectEntryApp auth={auth} />);
  fireEvent.click(await screen.findByRole("button", { name: "Confirm server scope" }));
}

afterEach(() => {
  cleanup();
  sessionStorage.clear();
});

describe("production project scope synchronization", () => {
  it("updates the direct session after a server-confirmed project switch", async () => {
    const { auth, syncProjectScope } = authForEntry("direct", "bearer");

    await confirmServerScope(auth);

    await waitFor(() => expect(auth.getSession()?.projectId).toBe("prj_switched_0001"));
    expect(syncProjectScope).toHaveBeenCalledWith("prj_switched_0001");
  });

  it("keeps cookie project scope synchronization", async () => {
    const cookie = authForEntry(undefined, "cookie");
    await confirmServerScope(cookie.auth);
    expect(cookie.syncProjectScope).toHaveBeenCalledWith("prj_switched_0001");
  });

  it("leaves public bearer project scope synchronization unchanged", async () => {
    const publicBearer = authForEntry(undefined, "bearer");
    await confirmServerScope(publicBearer.auth);
    expect(publicBearer.syncProjectScope).not.toHaveBeenCalled();
  });
});
