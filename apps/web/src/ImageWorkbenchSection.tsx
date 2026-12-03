import { useImageWorkspaceLayout } from "./ImageWorkspaceLayout";
import type { ReactNode } from "react";

export function ImageWorkbenchSection({ name, title, children, expanded = false, enabled = true }: {
  name: string; title: ReactNode; children: ReactNode; expanded?: boolean; enabled?: boolean;
}) {
  const layout = useImageWorkspaceLayout();
  if (layout && (name === "basic" || name === "advanced")) return <section className="image-workbench-section image-always-visible" data-image-section={name}><h3>{title}</h3><div className="image-workbench-section-body">{children}</div></section>;
  if (!enabled) return <>{children}</>;
  return <details className="image-workbench-section" data-image-section={name} open={expanded}><summary>{title}</summary><div className="image-workbench-section-body">{children}</div></details>;
}

export function openImageWorkbenchSection(name: string) {
  const section = document.querySelector<HTMLDetailsElement>(`[data-image-section="${name}"]`);
  if (!section) return;
  section.open = true;
  section.scrollIntoView?.({ block: "nearest" });
}
