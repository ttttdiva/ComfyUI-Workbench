import { createHttpStyleTuningApiClient } from "../api/styleTuningClient";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createHttpOutputVisibilityApiClient } from "../api/outputVisibilityClient";
import { createHttpCharacterCatalogApiClient } from "../api/characterCatalogClient";
import { createHttpSharedCharacterClient } from "../api/sharedCharacterClient";
import { createHttpTagDictionaryApiClient } from "../api/tagDictionaryClient";
import App from "../App";
import { AuthSessionError, createBrowserAuthSession, resolveStudioAuthEntrypoint } from "../api/auth";
import type { AuthSessionSnapshot, BrowserAuthSession } from "../api/auth";
import { createDirectEntrySession, loadDirectEntryContext, resolveStudioEntry } from "../api/directEntry";
import type { CoreSession } from "../api/coreTypes";
import { createHttpApiClient } from "../api/client";
import { createDrawingPlanApiClient } from "../api/drawingPlanClient";
import { createHttpAssistantEditingApiClient } from "../api/assistantEditingClient";
import { createHttpCaseApiClient } from "../api/caseClient";
import { createHttpCreativeMemoryApiClient } from "../api/creativeMemoryClient";
import { createHttpCanvasApiClient } from "../api/canvasClient";
import { createHttpCoreApiClient } from "../api/coreClient";
import { createHttpProjectApiClient } from "../api/projectClient";
import { createHttpCreationArtifactsApiClient } from "../api/creationArtifactsClient";
import { createHttpH3ApiClient } from "../api/h3Client";
import { createHttpHandoffApiClient } from "../api/handoffClient";
import { createHttpImageGenerationApiClient } from "../api/imageGenerationClient";
import { createHttpImageTransformApiClient } from "../api/imageTransformClient";
import { createHttpImageToolsApiClient } from "../api/imageToolsClient";
import { createHttpMossCaptionApiClient } from "../api/mossCaptionClient";
import { createHttpRepairSequenceApiClient } from "../api/repairSequenceClient";
import { createHttpIibApiClient } from "../api/iibClient";
import { createHttpLLMApiClient } from "../api/llmClient";
import { createHttpLLMSettingsApiClient } from "../api/llmSettingsClient";
import { createHttpPipelineApiClient } from "../api/pipelineClient";
import { createHttpPresetApiClient } from "../api/presetClient";
import { createHttpRetrievalApiClient } from "../api/retrievalClient";
import { createSequenceApiClient } from "../api/sequenceClient";
import { createStoryboardAutomationClient } from "../api/storyboardAutomationClient";
import { createHttpVariationProgramApiClient } from "../api/variationProgramClient";
import { createHttpVideoApiClient } from "../api/videoClient";
import { createHttpPrevisVideoApiClient } from "../api/previsVideoClient";
import { Button } from "../StudioPrimitives";
import { resolveStudioRuntimeKind } from "./runtimeMode";
import { rememberSelectedProject, restoreSelectedProject } from "./selectedProject";

const baseUrl = import.meta.env.VITE_API_BASE_URL ?? "";

/** Session hints are reload aids only; they are cleared at the auth boundary. */
export function clearAuthScopedSessionState(): void {
  try {
    for (const key of Object.keys(sessionStorage)) {
      if (key.startsWith("generation-studio:")) sessionStorage.removeItem(key);
    }
  } catch {
    /* session storage is optional */
  }
  try {
    for (const key of Object.keys(localStorage)) {
      if (key.startsWith("generation-studio:assistant-session:") || key.startsWith("generation-studio:assistant-proposal:")) {
        localStorage.removeItem(key);
      }
    }
  } catch {
    /* local storage is optional */
  }
}

export function AuthGate({ auth, onAuthenticated }: { auth: BrowserAuthSession; onAuthenticated: () => void }) {
  const [bootstrapToken, setBootstrapToken] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const mounted = useRef(false);
  const authInitStarted = useRef(false);

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  useEffect(() => {
    if (authInitStarted.current) return;
    authInitStarted.current = true;
    setBusy(true);
    setError(undefined);
    void auth.restoreCookieSession()
      .then((restored) => {
        if (!mounted.current) return;
        if (restored) {
          onAuthenticated();
          return;
        }
        // Local direct auth owns its first-entry form in the tiny backend
        // document.  Keep the browser client anonymous after logout or a
        // missing cookie; the fixed entry anchor remains an explicit action.
      })
      .catch((cause: unknown) => {
        if (!mounted.current) return;
        setError(cause instanceof AuthSessionError ? cause.message : "サインインできません。サーバーを確認して、もう一度お試しください。");
      })
      .finally(() => {
        if (mounted.current) setBusy(false);
      });
  }, [auth, onAuthenticated]);

  const submit = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (busy) return;
    const token = bootstrapToken.trim();
    if (!token) {
      setError("Bootstrap credentialを入力してください。");
      return;
    }
    setBusy(true);
    setError(undefined);
    try {
      await auth.issue({ bootstrapToken: token });
      // The bootstrap credential is never retained after the issue request.
      setBootstrapToken("");
      onAuthenticated();
    } catch (cause: unknown) {
      setBootstrapToken("");
      setError(cause instanceof AuthSessionError ? cause.message : "サインインできません。サーバーを確認して、もう一度お試しください。");
    } finally {
      setBusy(false);
    }
  };

  if (auth.getCookieAuthEntrypoint() === "local") {
    return (
      <main className="auth-gate" aria-labelledby="auth-title">
        <section className="auth-card panel-card">
          <div className="auth-brand"><span className="brand-mark" aria-hidden="true">✦</span><span>Generation Studio</span></div>
          <p className="eyebrow">ローカル認証</p>
          <h1 id="auth-title">ローカル認証を開始しています</h1>
          <p className="auth-copy">このPCでログインを再開できます。</p>
          <a className="primary-button auth-submit" href={auth.getCookieReauthStartPath()} onClick={() => auth.clearCookieLogoutIntent()}>ローカル認証を開始</a>
          {error && <p className="auth-error" role="alert">{error}</p>}
        </section>
      </main>
    );
  }

  return (
    <main className="auth-gate" aria-labelledby="auth-title">
      <section className="auth-card panel-card">
        <div className="auth-brand"><span className="brand-mark" aria-hidden="true">✦</span><span>Generation Studio</span></div>
        <p className="eyebrow">安全なセッション</p>
        <h1 id="auth-title">Generation Studioにサインイン</h1>
        <p className="auth-copy">Studio管理者から受け取ったBootstrap credentialを入力してください。credentialはローカルAPIにだけ送信され、サインイン後すぐに画面から消去されます。</p>
        <form className="auth-form" onSubmit={submit} noValidate>
          <label className="field-label" htmlFor="auth-bootstrap-token">Bootstrap credential</label>
          <input id="auth-bootstrap-token" name="bootstrap_token" type="password" value={bootstrapToken} onChange={(event) => setBootstrapToken(event.target.value)} autoComplete="off" spellCheck={false} required placeholder="credentialを入力" />
          {error && <p className="auth-error" role="alert">{error}</p>}
          <button className="primary-button auth-submit" type="submit" disabled={busy}>{busy ? "サインイン中…" : "安全にサインイン"}</button>
        </form>
        <p className="auth-footnote">Access / refresh credentialはこのタブのメモリだけに保持されます。終了するときはサインアウトしてセッションを失効させてください。</p>
      </section>
    </main>
  );
}

function ProductionScopedApp({
  auth,
  onProjectScopeChanged,
  onSignOut,
  signOutBusy,
  sessionRefreshEpoch,
  onSessionRevalidated,
  onSessionRevalidationFailed,
}: {
  auth: BrowserAuthSession;
  onProjectScopeChanged: (session: CoreSession) => void;
  onSignOut?: () => void;
  signOutBusy: boolean;
  sessionRefreshEpoch: number;
  onSessionRevalidated: (session: CoreSession) => boolean;
  onSessionRevalidationFailed: () => void;
}) {
  const mounted = useRef(false);
  const activeSessionId = auth.getSession()?.sessionId;
  const sessionIdRef = useRef(activeSessionId);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, [auth]);
  useEffect(() => {
    if (activeSessionId) sessionIdRef.current = activeSessionId;
  }, [activeSessionId, auth, sessionRefreshEpoch]);
  // This component is keyed by the server-owned project-scope epoch in the
  // parent.  Keeping client construction inside the keyed boundary is
  // required because several adapters cache the project resolved from the
  // first GET /session; remounting App alone would otherwise reuse stale
  // project-scoped closures after a switch.
  const clients = useMemo(() => {
    const shared = { baseUrl, auth, getToken: auth.getAccessToken };
    return {
      apiClient: createHttpApiClient(shared),
      assistantEditingApiClient: createHttpAssistantEditingApiClient(shared),
      creationArtifactsApiClient: createHttpCreationArtifactsApiClient(shared),
      coreApiClient: createHttpCoreApiClient(shared),
      projectApiClient: createHttpProjectApiClient(shared),
      llmApiClient: createHttpLLMApiClient(shared),
      llmSettingsApiClient: createHttpLLMSettingsApiClient(shared),
      h3ApiClient: createHttpH3ApiClient(shared),
      videoApiClient: createHttpVideoApiClient(shared),
      previsVideoApiClient: createHttpPrevisVideoApiClient(shared),
      imageGenerationApiClient: createHttpImageGenerationApiClient(shared),
      imageTransformApiClient: createHttpImageTransformApiClient(shared),
      imageToolsApiClient: createHttpImageToolsApiClient(shared),
      mossCaptionApiClient: createHttpMossCaptionApiClient(shared),
      repairSequenceApiClient: createHttpRepairSequenceApiClient({ ...shared, fetchWithAuth: auth.fetch }),
      styleTuningApiClient: createHttpStyleTuningApiClient(shared),
      variationProgramApiClient: createHttpVariationProgramApiClient(shared),
      sequenceApiClient: createSequenceApiClient({ ...shared, fetchImpl: auth.fetch }),
      drawingPlanApiClient: createDrawingPlanApiClient({ baseUrl, getToken: auth.getAccessToken, fetchImpl: auth.fetch }),
      storyboardAutomationClient: createStoryboardAutomationClient({ ...shared, fetchImpl: auth.fetch }),
      presetApiClient: createHttpPresetApiClient(shared),
      pipelineApiClient: createHttpPipelineApiClient(shared),
      retrievalApiClient: createHttpRetrievalApiClient(shared),
      handoffApiClient: createHttpHandoffApiClient(shared),
      caseApiClient: createHttpCaseApiClient(shared),
      creativeMemoryApiClient: createHttpCreativeMemoryApiClient(shared),
      tagDictionaryApiClient: createHttpTagDictionaryApiClient(shared),
      characterCatalogApiClient: createHttpCharacterCatalogApiClient(shared),
      sharedCharacterClient: createHttpSharedCharacterClient(shared),
      outputVisibilityApiClient: createHttpOutputVisibilityApiClient(shared),
      iibApiClient: createHttpIibApiClient(shared),
      canvasApiClient: createHttpCanvasApiClient(shared),
    };
  }, [auth]);

  return <App {...clients} persistNavigation sessionRefreshEpoch={sessionRefreshEpoch} onSessionRevalidated={onSessionRevalidated} onSessionRevalidationFailed={onSessionRevalidationFailed} onProjectScopeChanged={(session) => {
    const current = auth.getSession();
    if (!mounted.current || !auth.getSession() || !current || !sessionIdRef.current || current.sessionId !== sessionIdRef.current || current.principalId !== session.principalId || current.workspaceId !== session.workspaceId) return;
    if ((auth.getAuthMode?.() === "cookie" || auth.getStudioEntry?.() === "direct") && session.projectId) {
      auth.syncProjectScope(session.projectId);
    }
    onProjectScopeChanged(session);
  }} onSignOut={onSignOut} signOutBusy={signOutBusy} />;
}

function RestoredProjectApp({ auth, onSignOut, signOutBusy, authLocked, sessionRefreshEpoch, onSessionRevalidated, onSessionRevalidationFailed }: { auth: BrowserAuthSession; onSignOut?: () => void; signOutBusy: boolean; authLocked: boolean; sessionRefreshEpoch: number; onSessionRevalidated: (session: CoreSession) => boolean; onSessionRevalidationFailed: () => void }) {
  const projectClient = useMemo(() => createHttpProjectApiClient({ baseUrl, auth, getToken: auth.getAccessToken }), [auth]);
  const [restoreAttempt, setRestoreAttempt] = useState(0);
  const [restoreState, setRestoreState] = useState<"loading" | "ready" | "error">("loading");
  const restoreStateRef = useRef<"loading" | "ready" | "error">("loading");
  // A project switch is a server-owned auth-scope transition. Re-keying the
  // scoped host after the fresh GET /session prevents any client-local project
  // projection from leaking across the boundary while keeping the in-memory
  // auth session.
  const [projectScopeEpoch, setProjectScopeEpoch] = useState(0);

  useEffect(() => {
    let active = true;
    const sessionId = auth.getSession()?.sessionId;
    if (signOutBusy || authLocked) return () => { active = false; };
    if (restoreStateRef.current === "ready") return () => { active = false; };
    restoreStateRef.current = "loading";
    setRestoreState("loading");
    void restoreSelectedProject(projectClient, () => active && Boolean(auth.getSession()) && auth.getSession()?.sessionId === sessionId).then(() => {
      if (active) {
        restoreStateRef.current = "ready";
        setRestoreState("ready");
      }
    }).catch(() => {
      if (active) {
        restoreStateRef.current = "error";
        setRestoreState("error");
      }
    });
    return () => { active = false; };
  }, [auth, projectClient, restoreAttempt, signOutBusy, authLocked]);

  if (!authLocked && (restoreState !== "ready" || signOutBusy)) return (
    <main className="auth-gate" aria-label="Project restoration">
      <section className="auth-card panel-card">
        {restoreState === "loading" ? <p role="status">Projectを復元しています…</p> : <>
          <p role="alert">Projectを確認できません。接続を確認して再試行してください。</p>
          <button type="button" onClick={() => setRestoreAttempt((current) => current + 1)}>Retry</button>
        </>}
        {onSignOut && <button type="button" onClick={onSignOut} disabled={signOutBusy}>Sign out</button>}
      </section>
    </main>
  );
  return <ProductionScopedApp key={projectScopeEpoch} auth={auth} sessionRefreshEpoch={sessionRefreshEpoch} onSessionRevalidated={onSessionRevalidated} onSessionRevalidationFailed={onSessionRevalidationFailed} onProjectScopeChanged={(session) => {
    rememberSelectedProject(session);
    setProjectScopeEpoch((current) => current + 1);
  }} onSignOut={onSignOut} signOutBusy={signOutBusy} />;
}

function sameCookieAuthorization(left: AuthSessionSnapshot, right: AuthSessionSnapshot): boolean {
  return left.principalId === right.principalId
    && left.workspaceId === right.workspaceId
    && left.projectId === right.projectId
    && left.role === right.role
    && left.policyVersion === right.policyVersion;
}

function CookieReauthOverlay({
  attempted,
  busy,
  message,
  entrypoint,
  onStart,
  onRecheck,
  onSignOut,
  signOutBusy,
}: {
  attempted: boolean;
  busy: boolean;
  message?: string;
  entrypoint: "public" | "local";
  onStart: () => void;
  onRecheck: () => void;
  onSignOut: () => void;
  signOutBusy: boolean;
}) {
  const dialogRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    dialogRef.current?.querySelector<HTMLElement>('[data-reauth-initial="true"]')?.focus();
  }, []);

  const trapKeyboard = (event: React.KeyboardEvent<HTMLDivElement>) => {
    event.stopPropagation();
    if (event.key !== "Tab") return;
    const dialog = dialogRef.current;
    if (!dialog) return;
    const focusable = Array.from(dialog.querySelectorAll<HTMLElement>("button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex='-1'])"));
    if (!focusable.length) {
      event.preventDefault();
      return;
    }
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  };

  return (
    <div
      ref={dialogRef}
      role="dialog"
      aria-modal="true"
      aria-labelledby="cookie-reauth-title"
      className="studio-dialog-backdrop cookie-reauth-scrim"
      onKeyDown={trapKeyboard}
      onKeyUp={(event) => event.stopPropagation()}
      onClick={(event) => event.stopPropagation()}
    >
      <section className="studio-dialog cookie-reauth-card">
        <p className="eyebrow">安全なセッション</p>
        <h2 id="cookie-reauth-title">再認証が必要です</h2>
        <p className="auth-copy">セッションの有効期限が切れたため、変更操作を一時停止しています。画面の下書きは保持されています。</p>
        {message && <p className="auth-error" role="alert">{message}</p>}
        <div className="cookie-reauth-actions">
          <Button data-reauth-initial="true" variant="primary" onClick={onStart} disabled={attempted || busy} loading={busy}>
            {attempted ? "再認証を確認中…" : entrypoint === "local" ? "ローカル認証で再認証" : "AoiTalkで再認証"}
          </Button>
          <Button variant="secondary" onClick={onRecheck} disabled={busy}>セッションを再確認</Button>
          <Button variant="quiet" onClick={onSignOut} disabled={signOutBusy}>サインアウト</Button>
        </div>
      </section>
    </div>
  );
}

export function ProductionApp({ auth }: { auth: BrowserAuthSession }) {
  const [authenticated, setAuthenticated] = useState(() => Boolean(auth.getSession()));
  const [appMounted, setAppMounted] = useState(() => Boolean(auth.getSession()));
  const [cookieLocked, setCookieLocked] = useState(() => auth.getAuthMode?.() === "cookie" && !auth.getSession());
  const [reauthAttempted, setReauthAttempted] = useState(false);
  const [reauthBusy, setReauthBusy] = useState(false);
  const [reauthMessage, setReauthMessage] = useState<string>();
  const [signOutBusy, setSignOutBusy] = useState(false);
  const [sessionRefreshEpoch, setSessionRefreshEpoch] = useState(0);
  const sessionRefreshEpochRef = useRef(0);
  const popupRef = useRef<Window | null>(null);
  const appHostRef = useRef<HTMLDivElement | null>(null);
  const recheckInFlight = useRef<Promise<AuthSessionSnapshot | undefined> | undefined>();
  const pendingSessionRefresh = useRef<{ snapshot: AuthSessionSnapshot; epoch: number; permissionsRevalidated?: boolean } | undefined>();
  const cookiePermissionCheckInFlight = useRef(false);

  const handleAuthenticated = useCallback(() => {
    setAuthenticated(true);
    setAppMounted(true);
    setCookieLocked(false);
    setReauthAttempted(false);
    setReauthBusy(false);
    setReauthMessage(undefined);
    cookiePermissionCheckInFlight.current = false;
  }, []);

  const handleSessionRevalidated = useCallback((fresh: CoreSession): boolean => {
    const expected = pendingSessionRefresh.current;
    if (!expected || signOutBusy || expected.epoch !== sessionRefreshEpochRef.current || auth.getAuthMode() !== "cookie") return false;
    if (
      fresh.principalId !== expected.snapshot.principalId
      || fresh.workspaceId !== expected.snapshot.workspaceId
      || fresh.projectId !== expected.snapshot.projectId
    ) {
      pendingSessionRefresh.current = undefined;
      cookiePermissionCheckInFlight.current = false;
      setReauthBusy(false);
      setReauthMessage("再認証後のProject scopeが現在の画面と一致しません。サインアウトして新しいセッションを開始してください。");
      void auth.refresh().catch(() => undefined);
      return false;
    }
    if (!expected.permissionsRevalidated) {
      if (cookiePermissionCheckInFlight.current) return false;
      cookiePermissionCheckInFlight.current = true;
      void auth.restoreCookieSession().then((latest) => {
        const current = pendingSessionRefresh.current;
        if (!current || current.epoch !== sessionRefreshEpochRef.current || signOutBusy || !latest || !sameCookieAuthorization(current.snapshot, latest)) {
          pendingSessionRefresh.current = undefined;
          setReauthBusy(false);
          setReauthMessage("再認証後の権限状態が現在の画面と一致しません。サインアウトして新しいセッションを開始してください。");
          void auth.refresh().catch(() => undefined);
          return;
        }
        const nextEpoch = sessionRefreshEpochRef.current + 1;
        sessionRefreshEpochRef.current = nextEpoch;
        pendingSessionRefresh.current = { snapshot: latest, epoch: nextEpoch, permissionsRevalidated: true };
        setSessionRefreshEpoch(nextEpoch);
      }).catch(() => {
        pendingSessionRefresh.current = undefined;
        setReauthBusy(false);
        setReauthMessage("再認証後の権限状態を確認できませんでした。もう一度確認してください。");
        void auth.refresh().catch(() => undefined);
      }).finally(() => {
        cookiePermissionCheckInFlight.current = false;
      });
      return false;
    }
    const committed = auth.commitCookieSession();
    if (!committed) {
      setReauthBusy(false);
      setReauthMessage("再認証状態を確認できませんでした。セッションを再確認してください。");
      return false;
    }
    pendingSessionRefresh.current = undefined;
    cookiePermissionCheckInFlight.current = false;
    handleAuthenticated();
    return true;
  }, [auth, handleAuthenticated, signOutBusy]);

  const handleSessionRevalidationFailed = useCallback(() => {
    if (!pendingSessionRefresh.current) return;
    pendingSessionRefresh.current = undefined;
    cookiePermissionCheckInFlight.current = false;
    setReauthBusy(false);
    setReauthMessage("再認証後の権限状態を確認できませんでした。もう一度確認してください。");
    void auth.refresh().catch(() => undefined);
  }, [auth]);

  useEffect(() => {
    const host = appHostRef.current;
    if (!host) return;
    if (cookieLocked) {
      host.setAttribute("inert", "");
      host.setAttribute("aria-hidden", "true");
    } else {
      host.removeAttribute("inert");
      host.removeAttribute("aria-hidden");
    }
  }, [cookieLocked]);

  useEffect(() => auth.subscribe((next) => {
    if (next) {
      setAuthenticated(true);
      setAppMounted(true);
      return;
    }
    if (!next) {
      // Cookie expiry keeps auth-scoped reload hints available for the bounded
      // re-auth handoff. Explicit logout resets the mode to Bearer and still
      // clears those hints through the existing path.
      if (auth.getAuthMode?.() === "cookie") {
        setAuthenticated(false);
        setCookieLocked(true);
        setReauthBusy(false);
        setReauthMessage(undefined);
      } else {
        clearAuthScopedSessionState();
        setAuthenticated(false);
        setAppMounted(false);
        setCookieLocked(false);
        setReauthAttempted(false);
        setReauthMessage(undefined);
      }
    }
  }), [auth]);

  const recheckCookieSession = useCallback(async (): Promise<AuthSessionSnapshot | undefined> => {
    if (!cookieLocked) return undefined;
    if (recheckInFlight.current) return recheckInFlight.current;
    const request = auth.restoreCookieSession().finally(() => {
      if (recheckInFlight.current === request) recheckInFlight.current = undefined;
    });
    recheckInFlight.current = request;
    try {
      const restored = await request;
      if (restored) {
        popupRef.current?.close();
        popupRef.current = null;
        const nextEpoch = sessionRefreshEpochRef.current + 1;
        sessionRefreshEpochRef.current = nextEpoch;
        pendingSessionRefresh.current = { snapshot: restored, epoch: nextEpoch };
        setReauthBusy(true);
        setSessionRefreshEpoch(nextEpoch);
      } else if (popupRef.current?.closed) {
        setReauthMessage("再認証を確認できませんでした。必要ならサインアウトして別のセッションを開始してください。");
      }
      return restored;
    } catch (cause: unknown) {
      setReauthMessage(cause instanceof AuthSessionError ? cause.message : "再認証状態を確認できませんでした。");
      throw cause;
    }
  }, [auth, cookieLocked]);

  useEffect(() => {
    if (!cookieLocked) return;
    const onFocus = () => { void recheckCookieSession().catch(() => undefined); };
    const onVisibilityChange = () => {
      if (document.visibilityState !== "hidden") void recheckCookieSession().catch(() => undefined);
    };
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [cookieLocked, recheckCookieSession]);

  const startCookieReauth = () => {
    if (reauthAttempted || !cookieLocked || reauthBusy) return;
    auth.clearCookieLogoutIntent();
    setReauthAttempted(true);
    setReauthBusy(true);
    setReauthMessage(undefined);
    let popup: Window | null = null;
    try {
      // Reserve the child synchronously within the explicit user gesture.
      popup = window.open("about:blank", "_blank");
      if (!popup) {
        setReauthMessage("再認証ウィンドウを開けませんでした。ブラウザのポップアップ設定を確認してください。");
        void recheckCookieSession().then((restored) => {
          if (!restored) setReauthBusy(false);
        }).catch(() => undefined);
        return;
      }
      popup.opener = null;
      popupRef.current = popup;
    } catch {
      setReauthMessage("再認証ウィンドウを開けませんでした。ブラウザのポップアップ設定を確認してください。");
      setReauthBusy(false);
      return;
    }
    void recheckCookieSession().then((restored) => {
      if (restored) return;
      if (!popupRef.current || popupRef.current.closed) {
        setReauthBusy(false);
        setReauthMessage("再認証ウィンドウを閉じたため、再認証を確認できませんでした。");
        return;
      }
      try {
        popupRef.current.location.replace(new URL(auth.getCookieReauthStartPath(), window.location.origin).toString());
        setReauthMessage("別ウィンドウで再認証を完了してください。完了後、この画面へ戻ると自動で確認します。");
      } catch {
        setReauthMessage("再認証ウィンドウへ移動できませんでした。");
      } finally {
        setReauthBusy(false);
      }
    }).catch(() => {
      popupRef.current?.close();
      popupRef.current = null;
      setReauthBusy(false);
    });
  };

  const signOut = async () => {
    if (signOutBusy) return;
    setSignOutBusy(true);
    try {
      await auth.signOut("family");
    } finally {
      clearAuthScopedSessionState();
      setAuthenticated(false);
      setAppMounted(false);
      setCookieLocked(false);
      setReauthAttempted(false);
      setReauthBusy(false);
      setReauthMessage(undefined);
      popupRef.current?.close();
      popupRef.current = null;
      pendingSessionRefresh.current = undefined;
      setSessionRefreshEpoch(0);
      setSignOutBusy(false);
    }
  };

  if (!appMounted || (!authenticated && !cookieLocked)) return <AuthGate auth={auth} onAuthenticated={handleAuthenticated} />;
  return (
    <>
      <div ref={appHostRef} data-testid="auth-preserved-app-host">
        <RestoredProjectApp auth={auth} authLocked={cookieLocked} sessionRefreshEpoch={sessionRefreshEpoch} onSessionRevalidated={handleSessionRevalidated} onSessionRevalidationFailed={handleSessionRevalidationFailed} onSignOut={() => void signOut()} signOutBusy={signOutBusy} />
      </div>
      {cookieLocked && (
        <CookieReauthOverlay
          attempted={reauthAttempted}
          busy={reauthBusy}
          message={reauthMessage}
          entrypoint={auth.getCookieAuthEntrypoint()}
          onStart={startCookieReauth}
          onRecheck={() => { void recheckCookieSession().catch(() => undefined); }}
          onSignOut={() => void signOut()}
          signOutBusy={signOutBusy}
        />
      )}
    </>
  );
}

/**
 * Credential-free direct entry.  There is no sign-in, session lock, or
 * sign-out: the server resolved the execution context for this listener.
 */
export function DirectEntryApp({ auth }: { auth: BrowserAuthSession }) {
  const noop = useCallback(() => true, []);
  const noFailure = useCallback(() => undefined, []);
  return <RestoredProjectApp auth={auth} authLocked={false} sessionRefreshEpoch={0} onSessionRevalidated={noop} onSessionRevalidationFailed={noFailure} signOutBusy={false} />;
}

function PublicEntryRuntime() {
  const authEntrypoint = useMemo(() => resolveStudioAuthEntrypoint(), []);
  const auth = useMemo(() => createBrowserAuthSession({ baseUrl, cookieAuthEntrypoint: authEntrypoint }), [authEntrypoint]);
  return <ProductionApp auth={auth} />;
}

type EntryState =
  | { kind: "loading" }
  | { kind: "direct"; auth: BrowserAuthSession }
  | { kind: "public" }
  | { kind: "error"; message: string };

/** Resolve the server-owned entry, then mount the matching runtime. */
export function StudioEntryRuntime({ fetchImpl }: { fetchImpl?: typeof fetch } = {}) {
  const [entry, setEntry] = useState<EntryState>({ kind: "loading" });
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let active = true;
    setEntry({ kind: "loading" });
    void (async () => {
      const resolved = await resolveStudioEntry(baseUrl, fetchImpl);
      if (resolved === "public") return { kind: "public" } as const;
      const snapshot = await loadDirectEntryContext(baseUrl, fetchImpl);
      return { kind: "direct", auth: createDirectEntrySession(snapshot, { baseUrl, fetchImpl }) } as const;
    })().then((next) => {
      if (active) setEntry(next);
    }).catch((cause: unknown) => {
      if (active) setEntry({ kind: "error", message: cause instanceof AuthSessionError ? cause.message : "Studio APIに接続できません。サーバーを確認してください。" });
    });
    return () => { active = false; };
  }, [attempt, fetchImpl]);

  if (entry.kind === "direct") return <DirectEntryApp auth={entry.auth} />;
  if (entry.kind === "public") return <PublicEntryRuntime />;
  return (
    <main className="auth-gate" aria-label="Studio entry">
      <section className="auth-card panel-card">
        <div className="auth-brand"><span className="brand-mark" aria-hidden="true">✦</span><span>Generation Studio</span></div>
        {entry.kind === "loading"
          ? <p role="status">Studioを開いています…</p>
          : <>
            <p className="auth-error" role="alert">{entry.message}</p>
            <button className="primary-button auth-submit" type="button" onClick={() => setAttempt((current) => current + 1)}>再試行</button>
          </>}
      </section>
    </main>
  );
}

/** Production host: HTTP clients only, never an in-memory fallback. */
export function ProductionRuntime() {
  if (resolveStudioRuntimeKind(import.meta.env.MODE, import.meta.env) !== "production") {
    throw new Error("The production runtime cannot be started with fake adapters enabled.");
  }
  return <StudioEntryRuntime />;
}

export default ProductionRuntime;
