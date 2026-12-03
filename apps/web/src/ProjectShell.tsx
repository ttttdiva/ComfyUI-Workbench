import { useEffect, useRef, useState } from "react";
import type { FormEvent, ReactNode } from "react";
import type { ProjectSummary } from "./api/projectClient";
import { Badge, Button, IconButton, Notice, Panel } from "./StudioPrimitives";

export type ProjectSurface = "create" | "canvas" | "storyboard" | "library" | "activity" | "settings";

export interface ProjectScopePresentation {
  status: "loading" | "ready" | "error";
  /** IDs are accepted for state/routing only and are never rendered. */
  workspaceId?: string;
  projectId?: string;
  projectLabel?: string;
  lastUpdated?: string;
}

export interface ProjectActivitySummary {
  running: number;
  queued: number;
  attention: number;
  latest?: string;
}

const surfaceLabels: Record<ProjectSurface, string> = {
  create: "Create",
  canvas: "Canvas",
  storyboard: "Storyboard",
  library: "Library",
  activity: "Activity",
  settings: "Settings",
};

export interface ProjectShellProps {
  scope: ProjectScopePresentation;
  /** Undefined is intentional for Advanced/technical sub-surfaces that are
   * not one of the six primary Project destinations. */
  activeSurface?: ProjectSurface;
  activity: ProjectActivitySummary;
  onOpenProjects: () => void;
  onSurfaceChange: (surface: ProjectSurface) => void;
  onCreateProject?: () => void;
  /** Primary Create media-first mode replaces this chrome with the Global rail. */
  hideChrome?: boolean;
  children?: ReactNode;
}

/** Project-first context header. Existing workspaces remain children. */
export function ProjectShell({ scope, activeSurface, activity, onOpenProjects, onSurfaceChange, hideChrome = false, children }: ProjectShellProps) {
  const scopeLabel = scope.status === "ready" ? "Connected project" : scope.status === "loading" ? "Resolving project scope…" : "Project scope unavailable";
  return <section className="project-shell" data-project-shell aria-label="Current project">
    {!hideChrome && <>
    <div className="project-shell-header">
      <div className="project-shell-breadcrumb">
        <Button variant="quiet" className="project-shell-projects" onClick={onOpenProjects} aria-label="Open Projects">Projects</Button>
        <span aria-hidden="true">/</span>
        <strong>{scope.projectLabel ?? "Current Project"}</strong>
        <Badge tone={scope.status === "ready" ? "ready" : scope.status === "error" ? "warning" : "quiet"}>{scopeLabel}</Badge>
      </div>
      <div className="project-shell-meta"><span>Project-first workspace</span>{activity.latest && <time dateTime={activity.latest}>Updated {new Date(activity.latest).toLocaleDateString()}</time>}</div>
    </div>
    <nav className="project-shell-nav" aria-label="Current project surfaces">
      {(Object.keys(surfaceLabels) as ProjectSurface[]).map((surface) => <button key={surface} type="button" className={activeSurface === surface ? "active" : ""} aria-current={activeSurface === surface ? "page" : undefined} aria-label={`Project ${surfaceLabels[surface]}`} onClick={() => onSurfaceChange(surface)}>{surfaceLabels[surface]}</button>)}
    </nav>
    <div className="project-shell-activity" aria-label="Activity summary">
      <span><i className="project-activity-dot running" />{activity.running} running</span>
      <span><i className="project-activity-dot queued" />{activity.queued} queued</span>
      <span><i className="project-activity-dot attention" />{activity.attention} needs attention</span>
      <Button variant="quiet" className="project-shell-activity-link" onClick={() => onSurfaceChange("activity")}>Open Activity</Button>
    </div>
    </>}
    {children}
  </section>;
}

export interface ProjectsLandingProps {
  scope: ProjectScopePresentation;
  activity: ProjectActivitySummary;
  /** Current-workspace projects from the server-owned projection. */
  projects?: ProjectSummary[];
  projectsLoading?: boolean;
  projectsError?: string;
  /** Explicit retry path for a failed server projection. */
  onRefreshProjects?: () => void | Promise<void>;
  onClose: () => void;
  onOpenProject: (projectId: string) => void | Promise<void>;
  onCreateProject?: (label: string) => void | Promise<void>;
}

/**
 * Landing projection for authenticated scope. Project identity stays in the
 * callback closure; only the server-authored human label reaches the DOM.
 */
export function ProjectsLanding({ scope, activity, projects, projectsLoading, projectsError, onRefreshProjects, onClose, onOpenProject, onCreateProject }: ProjectsLandingProps) {
  const updated = activity.latest ? new Date(activity.latest).toLocaleDateString() : "No activity yet";
  const projectionEnabled = projects !== undefined || projectsLoading !== undefined || projectsError !== undefined || onRefreshProjects !== undefined;
  const loading = projectsLoading ?? false;
  const dialogRef = useRef<HTMLElement>(null);
  const [createOpen, setCreateOpen] = useState(false);
  const [createLabel, setCreateLabel] = useState("");
  const [createBusy, setCreateBusy] = useState(false);
  const [openProjectId, setOpenProjectId] = useState<string>();
  const [createError, setCreateError] = useState<string>();
  const [openError, setOpenError] = useState<string>();
  useEffect(() => {
    const restore = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const frame = window.requestAnimationFrame(() => {
      const first = dialogRef.current?.querySelector<HTMLElement>("button:not(:disabled), [href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex=\"-1\"])");
      (first ?? dialogRef.current)?.focus();
    });
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Tab") return;
      const dialog = dialogRef.current;
      if (!dialog) return;
      const focusable = Array.from(dialog.querySelectorAll<HTMLElement>("button:not(:disabled), [href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex=\"-1\"])")).filter((element) => !element.hasAttribute("aria-hidden") && element.getAttribute("hidden") === null);
      if (!focusable.length) {
        event.preventDefault();
        dialog.focus();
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
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.cancelAnimationFrame(frame);
      window.removeEventListener("keydown", onKeyDown);
      if (restore?.isConnected) window.requestAnimationFrame(() => restore.focus());
    };
  }, []);
  const submitCreate = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const label = createLabel.trim();
    if (!label || !onCreateProject || createBusy) return;
    setCreateBusy(true);
    setCreateError(undefined);
    try {
      await onCreateProject(label);
      setCreateLabel("");
      setCreateOpen(false);
    } catch (error) {
      setCreateError(error instanceof Error ? error.message : "Project creation failed. Retry when online.");
    } finally {
      setCreateBusy(false);
    }
  };
  const open = async (projectId: string) => {
    if (openProjectId || createBusy) return;
    setOpenProjectId(projectId);
    setOpenError(undefined);
    try {
      await onOpenProject(projectId);
    } catch (error) {
      // Keep the landing mounted so the user can retry the same target. The
      // server error is already sanitized by the API adapter, so it is safe
      // to expose this message in the inline alert.
      setOpenError(error instanceof Error ? error.message : "Project switch failed. Retry when online.");
    } finally {
      setOpenProjectId(undefined);
    }
  };
  const visibleProjects = projects ?? [];
  const renderProjectCard = (project: ProjectSummary) => {
    const current = project.projectId === scope.projectId;
    const opening = openProjectId === project.projectId;
    return <Panel className="project-card" as="article" key={project.projectId}>
      <div className="project-card-thumb" aria-hidden="true"><span>✦</span></div>
      <div className="project-card-copy"><div className="project-card-heading"><div><p className="eyebrow">{current ? "CURRENT PROJECT" : "PROJECT"}</p><h3>{project.label}</h3></div><Badge tone={current ? "ready" : "quiet"}>{current ? "Current" : "Available"}</Badge></div><p>{current ? "The authenticated project scope shared by every Studio surface." : "Switch the server-resolved scope before opening this project."}</p><dl><div><dt>Created</dt><dd>{new Date(project.createdAt).toLocaleDateString()}</dd></div>{current && <><div><dt>Last updated</dt><dd>{updated}</dd></div><div><dt>Active work</dt><dd>{activity.running + activity.queued} active</dd></div><div><dt>Attention</dt><dd>{activity.attention} needs attention</dd></div></>}</dl><Button variant="secondary" onClick={() => void open(project.projectId)} disabled={Boolean(openProjectId) || scope.status !== "ready"}>{opening ? "Opening…" : current ? "Open current project" : "Switch to project"}</Button></div>
    </Panel>;
  };
  return <div className="projects-landing-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}>
    <section ref={dialogRef} className="projects-landing" role="dialog" aria-modal="true" aria-labelledby="projects-landing-title" tabIndex={-1}>
      <header className="projects-landing-header"><div><p className="eyebrow">PROJECTS</p><h2 id="projects-landing-title">Your projects</h2><p className="heading-copy">Projects keep Create, Canvas, Storyboard, Library, Activity, and Settings in one server-resolved scope.</p></div><IconButton label="Close Projects" onClick={onClose}>×</IconButton></header>
      {scope.status === "loading" && <Notice tone="info">Resolving your current project…</Notice>}
      {scope.status === "error" && <Notice tone="warning">The current project could not be resolved. Retry the authenticated session before creating work.</Notice>}
      <div className="projects-landing-actions">
        {createOpen && onCreateProject ? <form className="projects-create-form" onSubmit={(event) => void submitCreate(event)}><label className="field-label" htmlFor="project-create-label">Project name</label><div className="projects-create-row"><input id="project-create-label" value={createLabel} onChange={(event) => setCreateLabel(event.target.value)} autoComplete="off" maxLength={160} required disabled={createBusy} /><Button variant="primary" type="submit" disabled={createBusy || !createLabel.trim()}>{createBusy ? "Creating…" : "Create"}</Button><Button variant="quiet" type="button" onClick={() => { setCreateOpen(false); setCreateError(undefined); }} disabled={createBusy}>Cancel</Button></div>{createError && <p className="auth-error" role="alert">{createError}</p>}</form> : <Button variant="primary" onClick={() => setCreateOpen(true)} disabled={!onCreateProject || scope.status !== "ready"}>Create Project</Button>}
        <span className="projects-landing-hint">Projects and membership are server-managed.</span>
      </div>
      {projectsError && <div className="projects-landing-error"><Notice tone="warning">{projectsError}</Notice>{onRefreshProjects && <Button variant="secondary" onClick={() => void onRefreshProjects()} disabled={loading}>Retry</Button>}</div>}
      {openError && <Notice tone="warning" role="alert">{openError}</Notice>}
      <p className="eyebrow projects-landing-section-label">CURRENT WORKSPACE PROJECTS</p>
      {loading && <Notice tone="info">Loading projects…</Notice>}
      {!loading && !projectsError && visibleProjects.length === 0 && !(scope.status === "loading" || (!projectionEnabled && scope.status === "ready")) && <Notice tone="info">No projects are available in this workspace yet.</Notice>}
      {/* Keep an already-hydrated projection visible during refresh; only the
       * initial undefined state is represented by the loading notice. */}
      {visibleProjects.map(renderProjectCard)}
      {!loading && !projectionEnabled && !projectsError && !projects && scope.status === "ready" && visibleProjects.length === 0 && <Panel className="project-card" as="article">
        <div className="project-card-thumb" aria-hidden="true"><span>✦</span></div>
        <div className="project-card-copy"><div className="project-card-heading"><div><p className="eyebrow">CURRENT PROJECT</p><h3>{scope.projectLabel ?? "Current Project"}</h3></div><Badge tone={scope.status === "ready" ? "ready" : scope.status === "error" ? "warning" : "quiet"}>{scope.status === "ready" ? "Ready" : scope.status === "loading" ? "Loading" : "Unavailable"}</Badge></div><p>{scope.status === "ready" ? "The authenticated project scope shared by every Studio surface." : "A project will appear here once the server resolves your session scope."}</p><dl><div><dt>Last updated</dt><dd>{updated}</dd></div><div><dt>Active work</dt><dd>{activity.running + activity.queued} active</dd></div><div><dt>Attention</dt><dd>{activity.attention} needs attention</dd></div></dl><Button variant="secondary" onClick={() => scope.projectId && void open(scope.projectId)} disabled={scope.status !== "ready" || !scope.projectId}>Open current project</Button></div>
      </Panel>}
      {scope.status === "ready" && !activity.latest && <Notice tone="info">No recent activity yet. Open a project to start from Create.</Notice>}
      <p className="projects-landing-footnote">Only projects returned for the authenticated workspace are shown. The browser never stores project selection as local-only state.</p>
    </section>
  </div>;
}

export default ProjectShell;
