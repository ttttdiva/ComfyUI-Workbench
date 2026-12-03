import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ProjectShell, ProjectsLanding } from "./ProjectShell";

describe("Project-first shell", () => {
  const scope = { status: "ready" as const, workspaceId: "wsp_hidden", projectId: "prj_hidden" };
  const activity = { running: 1, queued: 2, attention: 1, latest: "2026-08-08T00:00:00Z" };

  it("hosts current project surfaces and exposes compact activity affordance", () => {
    const onSurfaceChange = vi.fn();
    render(<ProjectShell scope={scope} activeSurface="create" activity={activity} onOpenProjects={vi.fn()} onSurfaceChange={onSurfaceChange}><div data-testid="surface-content">Create content</div></ProjectShell>);
    expect(screen.getByRole("region", { name: "Current project" })).toContainElement(screen.getByTestId("surface-content"));
    expect(screen.getByText("Current Project")).toBeInTheDocument();
    expect(screen.getByText("1 running")).toBeInTheDocument();
    expect(screen.getByText("1 needs attention")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Project Activity" }));
    expect(onSurfaceChange).toHaveBeenCalledWith("activity");
    fireEvent.click(screen.getByRole("button", { name: "Project Canvas" }));
    expect(onSurfaceChange).toHaveBeenCalledWith("canvas");
  });

  it("omits header chrome from the accessibility tree when hideChrome is set", () => {
    render(<ProjectShell scope={scope} activeSurface="create" activity={activity} onOpenProjects={vi.fn()} onSurfaceChange={vi.fn()} hideChrome><div data-testid="surface-content">Create content</div></ProjectShell>);
    expect(screen.getByTestId("surface-content")).toBeInTheDocument();
    expect(screen.queryByRole("navigation", { name: "Current project surfaces" })).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Activity summary")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Open Projects" })).not.toBeInTheDocument();
  });

  it("shows a server-resolved project card without fabricating CRUD", () => {
    const onCreate = vi.fn();
    render(<ProjectsLanding scope={scope} activity={activity} onClose={vi.fn()} onOpenProject={vi.fn()} onCreateProject={onCreate} />);
    expect(screen.getByRole("dialog", { name: "Your projects" })).toBeInTheDocument();
    expect(screen.getByText("Last updated")).toBeInTheDocument();
    expect(screen.getByText("3 active")).toBeInTheDocument();
    expect(screen.getByText("1 needs attention")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Create Project" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Project name" }), { target: { value: "New project" } });
    fireEvent.click(screen.getByRole("button", { name: "Create" }));
    expect(onCreate).toHaveBeenCalledTimes(1);
    expect(onCreate).toHaveBeenCalledWith("New project");
    expect(screen.getByText(/server-managed/i)).toBeInTheDocument();
  });

  it("renders current-workspace projects by label and routes opaque ids through callbacks", () => {
    const onOpen = vi.fn();
    const projects = [
      { projectId: "prj_hidden", workspaceId: "wsp_hidden", label: "Main Project", createdAt: "2026-08-01T00:00:00Z" },
      { projectId: "prj_second", workspaceId: "wsp_hidden", label: "Second Project", createdAt: "2026-08-02T00:00:00Z" },
    ];
    render(<ProjectsLanding scope={scope} activity={activity} projects={projects} onClose={vi.fn()} onOpenProject={onOpen} />);
    expect(screen.getByRole("heading", { name: "Main Project" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Second Project" })).toBeInTheDocument();
    expect(screen.queryByText("prj_second")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Switch to project" }));
    expect(onOpen).toHaveBeenCalledWith("prj_second");
  });

  it("keeps the landing open and exposes retry actions after server failures", async () => {
    const onOpen = vi.fn().mockRejectedValue(new Error("Switch unavailable"));
    const onRefresh = vi.fn();
    const projects = [{ projectId: "prj_hidden", workspaceId: "wsp_hidden", label: "Main Project", createdAt: "2026-08-01T00:00:00Z" }];
    render(<ProjectsLanding scope={scope} activity={activity} projects={projects} projectsError="Projects are stale" onRefreshProjects={onRefresh} onClose={vi.fn()} onOpenProject={onOpen} />);
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(onRefresh).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole("button", { name: "Open current project" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Switch unavailable");
    expect(screen.getByRole("dialog", { name: "Your projects" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Open current project" }));
    await waitFor(() => expect(onOpen).toHaveBeenCalledTimes(2));
  });
});
