import { useState } from "react";
import type { ReactNode } from "react";
import type { AdvancedSubtab } from "./studioNavigation";
import { InlineHelp } from "./components/ui";
import "./AdvancedWorkspace.css";

export interface AdvancedSurface {
  id: AdvancedSubtab;
  label: string;
  description: string;
}

export interface AdvancedWorkspaceProps {
  activeSurface?: AdvancedSubtab;
  onSurfaceChange?: (surface: AdvancedSubtab) => void;
  surfaces?: readonly AdvancedSurface[];
  content?: Partial<Record<AdvancedSubtab, ReactNode>>;
  onBack?: () => void;
}

export const DEFAULT_ADVANCED_SURFACES: readonly AdvancedSurface[] = Object.freeze([
  { id: "production-graph", label: "Production Graph", description: "Inspect the durable production graph and its verified boundaries." },
  { id: "pipeline", label: "Pipeline", description: "Review stage inputs, immutable receipts, and shared Run state." },
  { id: "identity", label: "Identity", description: "Manage scoped identity references and published versions." },
  { id: "retrieval", label: "Retrieval", description: "Search evaluated outputs and inspect project rollups." },
  { id: "diagnostics", label: "Diagnostics", description: "Check dependency health, evidence, and actionable recovery." },
]);

/** A grouped Advanced destination; individual surfaces are not top-level nav. */
export function AdvancedWorkspace({ activeSurface, onSurfaceChange, surfaces = DEFAULT_ADVANCED_SURFACES, content = {}, onBack }: AdvancedWorkspaceProps) {
  const [internalSurface, setInternalSurface] = useState<AdvancedSubtab>(activeSurface ?? surfaces[0]?.id ?? "production-graph");
  const currentSurface = activeSurface ?? internalSurface;
  const active = surfaces.find((surface) => surface.id === currentSurface) ?? surfaces[0];
  const setSurface = (surface: AdvancedSubtab) => { setInternalSurface(surface); onSurfaceChange?.(surface); };
  if (!active) return null;
  return <section className="advanced-workspace" data-advanced-workspace data-advanced-surface={active.id}>
    <header className="page-heading advanced-heading"><div><p className="eyebrow">ADVANCED</p><h1>Advanced <InlineHelp label="Advanced">Production tooling stays grouped here while Create, Canvas, and Library remain focused. Every surface shares the same authenticated project scope.</InlineHelp></h1></div>{onBack && <button type="button" className="secondary-button small" onClick={onBack}>Back</button>}</header>
    <nav className="advanced-nav" role="tablist" aria-label="Advanced surfaces">{surfaces.map((surface) => <div className={`advanced-nav-entry ${active.id === surface.id ? "active" : ""}`} key={surface.id}><button id={`advanced-tab-${surface.id}`} type="button" role="tab" aria-label={`${surface.label} surface`} aria-selected={active.id === surface.id} aria-controls={`advanced-panel-${surface.id}`} className={`advanced-nav-item ${active.id === surface.id ? "active" : ""}`} onClick={() => setSurface(surface.id)}><strong>{surface.label}</strong></button><InlineHelp label={surface.label}>{surface.description}</InlineHelp></div>)}</nav>
    <section id={`advanced-panel-${active.id}`} className="advanced-panel panel-card" role="tabpanel" aria-labelledby={`advanced-tab-${active.id}`}>
      {content[active.id] ?? <div className="advanced-surface-summary"><p className="eyebrow">{active.label.toUpperCase()}</p><h2>{active.label}</h2></div>}
    </section>
  </section>;
}

export default AdvancedWorkspace;
