import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { StrictMode } from "react";
import { createBrowserAuthSession } from "../api/auth";
import type { CoreSession } from "../api/coreTypes";
import type { StyleComparison } from "../api/styleComparisonTypes";
import { AuthGate, ProductionApp } from "./productionRuntime";

const principalId = "prn_reload_test";
const workspaceId = "wsp_reload_test";
const defaultProjectId = "prj_default_reload";
const qaProjectId = "prj_qa_reload_test";
const comparisonId = "vsc_saved_reload_test";
const comparisonPath = `/api/v1/variation-style-comparisons/${comparisonId}`;
const qaScope = { principalId, workspaceId, projectId: qaProjectId };
const hintKey = (scope: Pick<CoreSession, "principalId" | "workspaceId"> = qaScope) =>
  `generation-studio:selected-project:${encodeURIComponent(scope.principalId ?? "")}:${encodeURIComponent(scope.workspaceId)}`;

type RequestRecord = {
  path: string;
  method: string;
  body?: Record<string, unknown>;
  projectId: string;
  queryProjectId: string | null;
  authorization: string | null;
};

function deferred() {
  let resolve!: () => void;
  const promise = new Promise<void>((done) => { resolve = done; });
  return { promise, resolve };
}

function savedComparison(): StyleComparison {
  return {
    comparison_id: comparisonId,
    source_preview_id: "vpre_saved_source",
    source_combination_id: "combo_saved_source",
    derived_preview_id: "vpre_saved_derived",
    fixed_snapshot_checksum: "a".repeat(64),
    checksum: "b".repeat(64),
    comparison_mode: "same_model",
    preservation: "prompt",
    image_seeds: ["42"],
    created_at: "2026-10-02T00:00:00Z",
    warnings: [],
    cells: [{
      cell_id: "cell_saved", ordinal: 0, style_label: "QA Watercolor",
      style_component_id: "vpc_saved_style", style_revision_id: "vpcr_saved_style",
      style_checksum: "c".repeat(64), style_index: 0, seed_index: 0,
      image_seed: "42", combination_id: "combo_saved_style", mechanisms: ["prompt"],
      model_selection_id: "ims_test_model", model_label: "Test model",
      positive_prompt: "Synthetic mountain, watercolor", negative_prompt: "blur",
      requires_metered_confirmation: false, attempts: [],
    }],
  };
}

// App と全 HTTP adapter は実物を使い、ネットワーク境界だけを差し替える。
// セッション発行は毎回 Default に戻るため、ブラウザー再読み込みを再現できる。
function serverFixture(scope = { principalId, workspaceId }) {
  let currentProjectId = defaultProjectId;
  let issueCount = 0;
  const requests: RequestRecord[] = [];
  const server = {
    requests,
    switchStatus: 200,
    switchWait: undefined as Promise<void> | undefined,
    confirmedSessionWait: undefined as Promise<void> | undefined,
    signOutWait: undefined as Promise<void> | undefined,
    refreshStatus: 200,
    projectRequests: () => requests.filter((request) => !request.path.startsWith("/api/v1/auth/") && request.path !== "/api/v1/session" && request.path !== "/api/v1/session/project"),
    switchRequests: () => requests.filter((request) => request.path === "/api/v1/session/project"),
    newAuth: () => createBrowserAuthSession({ fetchImpl: fetchMock }),
  };
  const session = () => ({
    session_id: `ses_synthetic_${issueCount}`, family_id: `fam_synthetic_${issueCount}`,
    principal_id: scope.principalId,
    scope: { workspace_id: scope.workspaceId, project_id: currentProjectId },
  });
  const fetchMock = vi.fn<typeof fetch>(async (input, init) => {
    const url = new URL(typeof input === "string" ? input : input instanceof URL ? input.href : input.url, "https://studio.test");
    const path = url.pathname;
    const method = init?.method ?? "GET";
    const body = init?.body ? JSON.parse(String(init.body)) as Record<string, unknown> : undefined;
    requests.push({ path, method, body, projectId: currentProjectId, queryProjectId: url.searchParams.get("project_id"), authorization: new Headers(init?.headers).get("Authorization") });
    if (path === "/api/v1/auth/session") {
      issueCount += 1;
      currentProjectId = defaultProjectId;
      return Response.json({ access_token: `synthetic-access-${issueCount}`, refresh_token: `synthetic-refresh-${issueCount}`, session: session() });
    }
    if (path === "/api/v1/auth/signout") {
      await server.signOutWait;
      return new Response(null, { status: 204 });
    }
    if (path === "/api/v1/auth/refresh") return Response.json({}, { status: server.refreshStatus });
    if (path === "/api/v1/session/project") {
      await server.switchWait;
      if (server.switchStatus !== 200) return Response.json({ error: "synthetic switch failure" }, { status: server.switchStatus });
      currentProjectId = String(body?.project_id);
      return Response.json(session());
    }
    if (path === "/api/v1/session") {
      if (currentProjectId === qaProjectId) await server.confirmedSessionWait;
      return Response.json(session());
    }
    if (path === "/api/v1/projects") return Response.json([
      { project_id: defaultProjectId, workspace_id: scope.workspaceId, label: "Default Project", created_at: "2026-10-01T00:00:00Z" },
      { project_id: qaProjectId, workspace_id: scope.workspaceId, label: "QA Project", created_at: "2026-10-02T00:00:00Z" },
    ]);
    if (path === comparisonPath) return currentProjectId === qaProjectId
      ? Response.json(savedComparison())
      : Response.json({ error: "comparison belongs to QA" }, { status: 404 });
    if (path === "/api/v1/health") return Response.json({ status: "ok", service: "synthetic-studio" });
    if (path === "/api/v1/capabilities") return Response.json({ capabilities: [] });
    if (path === "/api/v1/image-generation/catalog") return Response.json({ selections: [] });
    if (path === "/api/v1/image-generation/capabilities") return Response.json({ capabilities: [] });
    if (path === "/api/v1/image-generation/loras") return Response.json({ items: [] });
    return Response.json([]);
  });
  vi.stubGlobal("fetch", fetchMock);
  return server;
}

async function issueDefault(server: ReturnType<typeof serverFixture>) {
  const auth = server.newAuth();
  await auth.issue({ bootstrapToken: "synthetic-bootstrap-only" });
  expect(auth.getSession()?.projectId).toBe(defaultProjectId);
  return auth;
}

function deepLink(extra = "") {
  window.history.replaceState(null, "", `/?studio=create&surface=image-generate&style_compare=${comparisonId}${extra}`);
}

function validateAuthIssueBodyWithPydantic(body: string) {
  const repoRoot = resolve(process.cwd(), "../..");
  const validatorPath = resolve(repoRoot, "tests/auth_contract/pydantic_auth_issue_probe.py");
  const venvPython = resolve(repoRoot, process.platform === "win32" ? ".venv/Scripts/python.exe" : ".venv/bin/python");
  const python = process.env.PYTHON ?? (existsSync(venvPython) ? venvPython : "python");
  const result = spawnSync(python, [validatorPath], {
    cwd: repoRoot,
    encoding: "utf8",
    input: body,
    windowsHide: true,
  });
  expect(result.error).toBeUndefined();
  expect(result.status).toBe(0);
  return JSON.parse(result.stdout) as {
    field_names: string[];
    model_field_names: string[];
    field_types: Record<string, string>;
    unexpected_field_names: string[];
    schema_version_valid: boolean;
    grant_type_valid: boolean;
    bootstrap_token_is_string: boolean;
    bootstrap_token_valid: boolean;
    pydantic_model_valid: boolean;
  };
}

async function expectProject(label: string) {
  await waitFor(() => expect(screen.getByLabelText("Open Projects")).toHaveTextContent(label), { timeout: 5_000 });
}

beforeEach(() => {
  window.history.replaceState(null, "", "/");
  sessionStorage.clear();
  localStorage.clear();
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  sessionStorage.clear();
  localStorage.clear();
  window.history.replaceState(null, "", "/");
});

describe("Bootstrap sign-in request contract", () => {
  it("sends the real sign-in form request accepted by the API Pydantic model", async () => {
    let issuedPath = "";
    let issuedMethod = "";
    let issuedContentType: string | null = null;
    let issuedAuthorization: string | null = null;
    let issuedBody = "";
    const onAuthenticated = vi.fn();
    const syntheticBootstrap = `bst_${"a".repeat(16)}`;
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      const path = new URL(typeof input === "string" ? input : input instanceof URL ? input.href : input.url, "https://studio.test").pathname;
      if (path === "/api/v1/auth/aoitalk/current") return new Response(null, { status: 404 });
      if (path === "/api/v1/auth/session") {
        issuedPath = path;
        issuedMethod = init?.method ?? "GET";
        const headers = new Headers(init?.headers);
        issuedContentType = headers.get("Content-Type");
        issuedAuthorization = headers.get("Authorization");
        issuedBody = String(init?.body ?? "");
        return Response.json({
          access_token: "synthetic_access",
          refresh_token: "synthetic_refresh",
          session: {
            session_id: "ses_auth_shape",
            principal_id: "prn_auth_shape",
            scope: { workspace_id: "wsp_auth_shape", project_id: "prj_auth_shape" },
          },
        });
      }
      return new Response(null, { status: 404 });
    });
    const auth = createBrowserAuthSession({ fetchImpl });

    render(<AuthGate auth={auth} onAuthenticated={onAuthenticated} />);
    fireEvent.change(await screen.findByLabelText("Bootstrap credential"), { target: { value: syntheticBootstrap } });
    fireEvent.click(screen.getByRole("button", { name: "安全にサインイン" }));
    await waitFor(() => expect(onAuthenticated).toHaveBeenCalledOnce());

    const pydantic = validateAuthIssueBodyWithPydantic(issuedBody);
    expect({ path: issuedPath, method: issuedMethod, contentType: issuedContentType, authorization: issuedAuthorization }).toEqual({
      path: "/api/v1/auth/session",
      method: "POST",
      contentType: "application/json",
      authorization: null,
    });
    expect(pydantic.field_names).toEqual(["bootstrap_token", "grant_type", "schema_version"]);
    expect(pydantic.model_field_names).toEqual(["bootstrap_token", "grant_type", "schema_version"]);
    expect(pydantic.field_types).toEqual({ bootstrap_token: "str", grant_type: "str", schema_version: "str" });
    expect(pydantic.unexpected_field_names).toEqual([]);
    expect(pydantic.schema_version_valid).toBe(true);
    expect(pydantic.grant_type_valid).toBe(true);
    expect(pydantic.bootstrap_token_is_string).toBe(true);
    expect(pydantic.bootstrap_token_valid).toBe(true);
    expect(pydantic.pydantic_model_valid).toBe(true);
  });
});

describe("ProductionApp のプロジェクト復元", () => {
  it("QA 選択後の再読み込みで新しい Default セッションを QA に戻し、確認後だけ保存済み Style を読む", async () => {
    const server = serverFixture();
    const firstAuth = await issueDefault(server);
    const firstMount = render(<ProductionApp auth={firstAuth} />);
    await expectProject("Default Project");
    fireEvent.click(screen.getByRole("button", { name: "Open Projects" }));
    const landing = within(await screen.findByRole("dialog", { name: "Your projects" }));
    fireEvent.click(await landing.findByRole("button", { name: "Switch to project" }));
    await expectProject("QA Project");
    expect(sessionStorage.getItem(hintKey())).toBe(qaProjectId);
    firstMount.unmount();

    const nextAuth = await issueDefault(server);
    const switchGate = deferred();
    const confirmationGate = deferred();
    server.switchWait = switchGate.promise;
    server.confirmedSessionWait = confirmationGate.promise;
    server.requests.length = 0;
    deepLink();
    render(<ProductionApp auth={nextAuth} />);
    await waitFor(() => expect(server.switchRequests()).toHaveLength(1));
    expect(server.switchRequests()[0].body).toEqual({ project_id: qaProjectId });
    expect(server.projectRequests()).toEqual([]);
    expect(screen.queryByTestId("image-generation-composer")).not.toBeInTheDocument();

    await act(async () => { switchGate.resolve(); });
    await waitFor(() => expect(server.requests.filter((request) => request.path === "/api/v1/session")).toHaveLength(2));
    expect(server.projectRequests()).toEqual([]);
    await act(async () => { confirmationGate.resolve(); });
    await expectProject("QA Project");
    expect(await screen.findByRole("heading", { name: "QA Watercolor" })).toBeInTheDocument();
    expect(server.requests.slice(0, 3).map(({ path }) => path)).toEqual(["/api/v1/session", "/api/v1/session/project", "/api/v1/session"]);
    expect(server.projectRequests().length).toBeGreaterThan(0);
    expect(server.projectRequests().every((request) => request.projectId === qaProjectId && (!request.queryProjectId || request.queryProjectId === qaProjectId))).toBe(true);
    expect(server.requests.filter((request) => request.path === comparisonPath)).toHaveLength(1);
    expect(server.requests.every((request) => request.authorization === "Bearer synthetic-access-2")).toBe(true);
    expect(JSON.stringify({ ...sessionStorage, ...localStorage })).not.toMatch(/synthetic-(?:access|refresh|bootstrap)/);
  }, 15_000);

  it.each([403, 404])("保存プロジェクトが %s なら確認済み Default に戻し、古いプロジェクトの URL とヒントを消す", async (status) => {
    const server = serverFixture();
    server.switchStatus = status;
    sessionStorage.setItem(hintKey(), qaProjectId);
    const auth = await issueDefault(server);
    deepLink("&artifact=car_old_project&canvas=cvs_old_project&storyboard=stb_old_project&h3Production=h3p_old_project");
    render(<ProductionApp auth={auth} />);
    await expectProject("Default Project");
    expect(sessionStorage.getItem(hintKey())).toBeNull();
    expect(server.switchRequests()).toHaveLength(1);
    expect(server.requests.filter((request) => request.path === comparisonPath)).toEqual([]);
    expect(server.requests.filter((request) => !request.path.startsWith("/api/v1/auth/")).slice(0, 3).map(({ path }) => path)).toEqual(["/api/v1/session", "/api/v1/session/project", "/api/v1/session"]);
    const params = new URL(window.location.href).searchParams;
    expect(params.get("studio")).toBe("create");
    expect(params.get("surface")).toBe("image-generate");
    for (const key of ["style_compare", "artifact", "canvas", "storyboard", "h3Production"]) expect(params.has(key)).toBe(false);
    expect(server.projectRequests().every((request) => request.projectId === defaultProjectId)).toBe(true);
  });

  it.each([
    { principalId: "prn_other_person", workspaceId },
    { principalId, workspaceId: "wsp_other_workspace" },
  ])("別の principal/workspace のヒントを復元しない: %j", async (scope) => {
    const server = serverFixture(scope);
    sessionStorage.setItem(hintKey(), qaProjectId);
    const auth = await issueDefault(server);
    render(<ProductionApp auth={auth} />);
    await expectProject("Default Project");
    expect(server.switchRequests()).toEqual([]);
    expect(sessionStorage.getItem(hintKey())).toBe(qaProjectId);
    expect(server.projectRequests().every((request) => request.projectId === defaultProjectId)).toBe(true);
  });

  it("一時障害ではヒントと Style URL を保ち、Retry が成功するまで project client を開始しない", async () => {
    const server = serverFixture();
    server.switchStatus = 503;
    sessionStorage.setItem(hintKey(), qaProjectId);
    const auth = await issueDefault(server);
    deepLink();
    render(<ProductionApp auth={auth} />);
    const retry = await screen.findByRole("button", { name: "Retry" });
    expect(screen.getByRole("button", { name: /^(サインアウト|Sign out)$/ })).toBeInTheDocument();
    expect(server.projectRequests()).toEqual([]);
    expect(screen.queryByTestId("image-generation-composer")).not.toBeInTheDocument();
    expect(sessionStorage.getItem(hintKey())).toBe(qaProjectId);
    expect(new URL(window.location.href).searchParams.get("style_compare")).toBe(comparisonId);
    server.switchStatus = 200;
    fireEvent.click(retry);
    await expectProject("QA Project");
    expect(await screen.findByRole("heading", { name: "QA Watercolor" })).toBeInTheDocument();
    expect(server.switchRequests()).toHaveLength(2);
    expect(server.projectRequests().every((request) => request.projectId === qaProjectId)).toBe(true);
  });

  it("サインアウトは選択ヒントとメモリ内 credential を消し、再認証後に QA を復元しない", async () => {
    const server = serverFixture();
    sessionStorage.setItem(hintKey(), qaProjectId);
    const auth = await issueDefault(server);
    const mounted = render(<ProductionApp auth={auth} />);
    await expectProject("QA Project");
    fireEvent.click(screen.getByRole("button", { name: /^(サインアウト|Sign out)$/ }));
    expect(await screen.findByRole("heading", { name: "Generation Studioにサインイン" })).toBeInTheDocument();
    expect(sessionStorage.getItem(hintKey())).toBeNull();
    expect(auth.getAccessToken()).toBeUndefined();
    expect(auth.getRefreshToken()).toBeUndefined();
    mounted.unmount();
    const nextAuth = await issueDefault(server);
    server.requests.length = 0;
    render(<ProductionApp auth={nextAuth} />);
    await expectProject("Default Project");
    expect(server.switchRequests()).toEqual([]);
  });

  it("refresh 失敗による認証喪失でも選択ヒントを消す", async () => {
    const server = serverFixture();
    sessionStorage.setItem(hintKey(), qaProjectId);
    const auth = await issueDefault(server);
    render(<ProductionApp auth={auth} />);
    await expectProject("QA Project");
    server.refreshStatus = 401;
    await act(async () => { await expect(auth.refresh()).rejects.toMatchObject({ status: 401 }); });
    expect(await screen.findByRole("heading", { name: "Generation Studioにサインイン" })).toBeInTheDocument();
    expect(sessionStorage.getItem(hintKey())).toBeNull();
    expect(auth.getAccessToken()).toBeUndefined();
  });

  it("手動切替の canonical GET 待ちで認証を失った場合、遅い応答は選択ヒントを再保存しない", async () => {
    const server = serverFixture();
    const auth = await issueDefault(server);
    render(<ProductionApp auth={auth} />);
    await expectProject("Default Project");
    const confirmationGate = deferred();
    server.confirmedSessionWait = confirmationGate.promise;
    fireEvent.click(screen.getByRole("button", { name: "Open Projects" }));
    const landing = within(await screen.findByRole("dialog", { name: "Your projects" }));
    fireEvent.click(await landing.findByRole("button", { name: "Switch to project" }));
    await waitFor(() => expect(server.requests.some((request) => request.path === "/api/v1/session" && request.projectId === qaProjectId)).toBe(true));
    server.refreshStatus = 401;
    await act(async () => { await expect(auth.refresh()).rejects.toMatchObject({ status: 401 }); });
    expect(await screen.findByRole("heading", { name: "Generation Studioにサインイン" })).toBeInTheDocument();
    expect(sessionStorage.getItem(hintKey())).toBeNull();
    const writes = vi.spyOn(Storage.prototype, "setItem");
    await act(async () => { confirmationGate.resolve(); });
    expect(screen.getByRole("heading", { name: "Generation Studioにサインイン" })).toBeInTheDocument();
    expect(screen.queryByTestId("image-generation-composer")).not.toBeInTheDocument();
    expect(sessionStorage.getItem(hintKey())).toBeNull();
    expect(writes).not.toHaveBeenCalled();
  });

  it("復元中のサインアウトが未完了でも、遅い switch 応答は App やヒントを復活させない", async () => {
    const server = serverFixture();
    const switchGate = deferred();
    const signOutGate = deferred();
    server.switchWait = switchGate.promise;
    server.signOutWait = signOutGate.promise;
    sessionStorage.setItem(hintKey(), qaProjectId);
    const auth = await issueDefault(server);
    const writes = vi.spyOn(Storage.prototype, "setItem");
    render(<ProductionApp auth={auth} />);
    await waitFor(() => expect(server.switchRequests()).toHaveLength(1));
    fireEvent.click(screen.getByRole("button", { name: /^(サインアウト|Sign out)$/ }));
    await waitFor(() => expect(server.requests.some((request) => request.path === "/api/v1/auth/signout")).toBe(true));
    await act(async () => { switchGate.resolve(); });
    expect(screen.getByRole("button", { name: /^(サインアウト|Sign out)$/ })).toBeDisabled();
    expect(screen.queryByTestId("image-generation-composer")).not.toBeInTheDocument();
    expect(server.projectRequests()).toEqual([]);
    expect(server.requests.filter((request) => request.path === "/api/v1/session")).toHaveLength(1);
    expect(writes).not.toHaveBeenCalled();
    await act(async () => { signOutGate.resolve(); });
    expect(await screen.findByRole("heading", { name: "Generation Studioにサインイン" })).toBeInTheDocument();
    expect(sessionStorage.getItem(hintKey())).toBeNull();
    expect(server.projectRequests()).toEqual([]);
  });

  it("StrictMode の effect 再実行でも古い復元を破棄し、確認済み QA だけを描画する", async () => {
    const server = serverFixture();
    sessionStorage.setItem(hintKey(), qaProjectId);
    const auth = await issueDefault(server);
    deepLink();
    render(<StrictMode><ProductionApp auth={auth} /></StrictMode>);
    await expectProject("QA Project");
    expect(await screen.findByRole("heading", { name: "QA Watercolor" })).toBeInTheDocument();
    expect(server.switchRequests()).toHaveLength(1);
    expect(server.projectRequests().length).toBeGreaterThan(0);
    expect(server.projectRequests().every((request) => request.projectId === qaProjectId)).toBe(true);
    expect(sessionStorage.getItem(hintKey())).toBe(qaProjectId);
  });

  it("storage が利用できなくても canonical session で起動できる", async () => {
    const server = serverFixture();
    const auth = await issueDefault(server);
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => { throw new DOMException("Storage unavailable", "SecurityError"); });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new DOMException("Storage unavailable", "SecurityError"); });
    render(<ProductionApp auth={auth} />);
    await expectProject("Default Project");
    expect(server.switchRequests()).toEqual([]);
  });
});
