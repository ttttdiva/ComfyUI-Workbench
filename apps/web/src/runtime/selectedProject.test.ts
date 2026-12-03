import { beforeEach, describe, expect, it, vi } from "vitest";
import { StudioApiError } from "../api/client";
import type { CoreSession } from "../api/coreTypes";
import type { ProjectApiClient } from "../api/projectClient";
import { readSelectedProject, rememberSelectedProject, restoreSelectedProject } from "./selectedProject";

const initial: CoreSession = { principalId: "prn_reload_user", workspaceId: "wsp_reload_test", projectId: "prj_reload_default" };
const chosen = { ...initial, projectId: "prj_reload_selected" };
const key = "generation-studio:selected-project:prn_reload_user:wsp_reload_test";

function client(): ProjectApiClient {
  return { getSession: vi.fn().mockResolvedValue(initial), switchProject: vi.fn().mockResolvedValue(chosen), listProjects: vi.fn(), createProject: vi.fn() };
}

beforeEach(() => {
  sessionStorage.clear();
  window.history.replaceState(null, "", "/?studio=canvas&canvas=can_old_project&style_compare=vsc_old_project&style_session=stun_old_project&h3Production=h3_old_project");
});

describe("選択 Project の再認可", () => {
  it("不正な保存値を破棄し、Project の deep link も fallback へ持ち込まない", async () => {
    window.history.replaceState({ __generationStudioOverlay: true, unrelated: "preserve" }, "");
    sessionStorage.setItem(key, "invalid/project");
    const api = client();
    expect(await restoreSelectedProject(api)).toEqual(initial);
    expect(api.switchProject).not.toHaveBeenCalled();
    expect(sessionStorage.getItem(key)).toBeNull();
    const params = new URL(window.location.href).searchParams;
    expect(params.get("studio")).toBe("create");
    expect(params.get("surface")).toBe("image-generate");
    for (const param of ["canvas", "style_compare", "style_session", "h3Production"]) expect(params.has(param)).toBe(false);
    expect(window.history.state).toEqual({ __generationStudioView: true, unrelated: "preserve" });
  });

  it("POST の応答消失後は mount を保留し、Retry 時の server session で復旧する", async () => {
    rememberSelectedProject(chosen);
    const api = client();
    let server = initial;
    vi.mocked(api.getSession).mockImplementation(async () => server);
    vi.mocked(api.switchProject).mockImplementation(async () => {
      server = chosen;
      throw new TypeError("synthetic lost response");
    });
    await expect(restoreSelectedProject(api)).rejects.toThrow("synthetic lost response");
    expect(readSelectedProject(initial)).toBe(chosen.projectId);
    expect(await restoreSelectedProject(api)).toEqual(chosen);
    expect(api.switchProject).toHaveBeenCalledTimes(1);
  });

  it.each([
    { ...chosen, principalId: "prn_other_user" },
    { ...chosen, workspaceId: "wsp_other_workspace" },
    { ...chosen, projectId: "prj_other_project" },
  ])("切替後に canonical scope が変わった場合は fail closed: %j", async (resolved) => {
    rememberSelectedProject(chosen);
    const api = client();
    vi.mocked(api.getSession).mockResolvedValueOnce(initial).mockResolvedValueOnce(resolved);
    await expect(restoreSelectedProject(api)).rejects.toMatchObject({ status: 409 });
    expect(readSelectedProject(initial)).toBe(chosen.projectId);
    expect(new URL(window.location.href).searchParams.get("style_compare")).toBe("vsc_old_project");
  });

  it("denied 後の再確認が失敗しても hint を捨てず、未確認の fallback を返さない", async () => {
    rememberSelectedProject(chosen);
    const api = client();
    vi.mocked(api.switchProject).mockRejectedValue(new StudioApiError(404, "not_found", "synthetic missing"));
    vi.mocked(api.getSession).mockResolvedValueOnce(initial).mockRejectedValueOnce(new StudioApiError(503, "request_error", "synthetic offline"));
    await expect(restoreSelectedProject(api)).rejects.toMatchObject({ status: 503 });
    expect(readSelectedProject(initial)).toBe(chosen.projectId);
  });

  it("初回 GET の間に認証世代が変わると切替や保存を実行しない", async () => {
    rememberSelectedProject(chosen);
    let current = true;
    const api = client();
    vi.mocked(api.getSession).mockImplementation(async () => { current = false; return initial; });
    await expect(restoreSelectedProject(api, () => current)).rejects.toMatchObject({ status: 409 });
    expect(api.switchProject).not.toHaveBeenCalled();
    expect(readSelectedProject(initial)).toBe(chosen.projectId);
  });

  it("切替後 GET の間に終了すると hint を再作成しない", async () => {
    rememberSelectedProject(chosen);
    let current = true;
    const api = client();
    vi.mocked(api.getSession).mockResolvedValueOnce(initial).mockImplementationOnce(async () => {
      current = false;
      sessionStorage.clear();
      return chosen;
    });
    await expect(restoreSelectedProject(api, () => current)).rejects.toMatchObject({ status: 409 });
    expect(sessionStorage.length).toBe(0);
  });
});
