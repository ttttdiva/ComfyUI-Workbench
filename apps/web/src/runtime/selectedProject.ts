import { StudioApiError } from "../api/client";
import type { CoreSession } from "../api/coreTypes";
import type { ProjectApiClient } from "../api/projectClient";

const PROJECT_ID = /^prj_[A-Za-z0-9_-]{8,160}$/;

function preferenceKey(session: CoreSession): string | undefined {
  if (!session.principalId || !session.workspaceId) return undefined;
  return `generation-studio:selected-project:${encodeURIComponent(session.principalId)}:${encodeURIComponent(session.workspaceId)}`;
}

function storedProject(session: CoreSession): string | undefined | null {
  const key = preferenceKey(session);
  if (!key) return undefined;
  try {
    const projectId = sessionStorage.getItem(key);
    if (projectId && PROJECT_ID.test(projectId)) return projectId;
    if (projectId !== null) {
      sessionStorage.removeItem(key);
      return null;
    }
  } catch { /* browser storage は任意 */ }
  return undefined;
}

/** 同じタブの再読込用 hint。credential や認可の代わりには使わない。 */
export function readSelectedProject(session: CoreSession): string | undefined {
  return storedProject(session) ?? undefined;
}

export function rememberSelectedProject(session: CoreSession): void {
  const key = preferenceKey(session);
  if (!key || !session.projectId || !PROJECT_ID.test(session.projectId)) return;
  try { sessionStorage.setItem(key, session.projectId); } catch { /* browser storage は任意 */ }
}

export function forgetSelectedProject(session: CoreSession): void {
  const key = preferenceKey(session);
  if (!key) return;
  try { sessionStorage.removeItem(key); } catch { /* browser storage は任意 */ }
}

function resetProjectLocation(): void {
  const url = new URL(window.location.href);
  ["studio", "surface", "tab", "video", "artifact", "storyboard", "canvas", "section", "advanced", "mode", "style_compare", "style_session", "h3Production"].forEach((key) => url.searchParams.delete(key));
  url.searchParams.set("studio", "create");
  url.searchParams.set("surface", "image-generate");
  const state = window.history.state;
  const nextState: Record<string, unknown> = { ...(state && typeof state === "object" && !Array.isArray(state) ? state : {}), __generationStudioView: true };
  delete nextState.__generationStudioOverlay;
  window.history.replaceState(nextState, "", `${url.pathname}${url.search}${url.hash}`);
}

function requireScope(session: CoreSession): void {
  if (!session.principalId || !session.workspaceId || !session.projectId || !PROJECT_ID.test(session.projectId)) {
    throw new StudioApiError(502, "request_error", "Project scope could not be verified.");
  }
}

/** App/client 構築前に、保存 hint を正式 API で再認可する。 */
export async function restoreSelectedProject(client: ProjectApiClient, isCurrent: () => boolean = () => true): Promise<CoreSession> {
  const current = () => {
    if (!isCurrent()) throw new StudioApiError(409, "conflict", "Project restoration was interrupted.");
  };
  current();
  const initial = await client.getSession();
  current();
  requireScope(initial);
  const savedProject = storedProject(initial);
  if (savedProject === null) {
    resetProjectLocation();
    return initial;
  }
  if (!savedProject || savedProject === initial.projectId) {
    rememberSelectedProject(initial);
    return initial;
  }

  let denied = false;
  try {
    await client.switchProject(savedProject);
  } catch (error: unknown) {
    current();
    if (!(error instanceof StudioApiError) || (error.status !== 403 && error.status !== 404)) throw error;
    denied = true;
  }
  current();
  // POST 応答を scope と見なさず、現在の server session を再取得する。
  const resolved = await client.getSession();
  current();
  requireScope(resolved);
  if (resolved.principalId !== initial.principalId || resolved.workspaceId !== initial.workspaceId || resolved.projectId !== (denied ? initial.projectId : savedProject)) {
    throw new StudioApiError(409, "conflict", "Project scope changed. Retry before continuing.");
  }
  if (denied) {
    forgetSelectedProject(initial);
    // 失効/archived の Project 由来の deep link を fallback に持ち込まない。
    resetProjectLocation();
  } else {
    rememberSelectedProject(resolved);
  }
  return resolved;
}
