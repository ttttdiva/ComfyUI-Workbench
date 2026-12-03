import { useEffect, useMemo, useRef } from "react";
import type { CreateSubtab, View } from "./studioNavigation";
import { getShortcutHelpSections } from "./studioKeyboardShortcuts";

export interface ShortcutsHelpDialogProps {
  open: boolean;
  view?: View;
  createSubtab?: CreateSubtab;
  onClose: () => void;
}

/** Registry-backed keyboard shortcut discovery for the Studio shell. */
export function ShortcutsHelpDialog({ open, view, createSubtab, onClose }: ShortcutsHelpDialogProps) {
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const sections = useMemo(() => getShortcutHelpSections({ view, createSubtab }), [createSubtab, view]);

  useEffect(() => {
    if (!open) return;
    closeButtonRef.current?.focus();
  }, [open]);

  if (!open) return null;
  return (
    <div
      className="shortcuts-help-backdrop"
      role="presentation"
      onClick={(event) => { if (event.target === event.currentTarget) onClose(); }}
      onKeyDown={(event) => {
        // Keep the compatibility dialog usable when rendered outside App's
        // window-level resolver. App may also receive Escape; its close
        // callback is idempotent and still owns focus restoration.
        if (event.key === "Escape" || event.code === "Escape") {
          event.preventDefault();
          event.stopPropagation();
          onClose();
        }
      }}
    >
      <section className="shortcuts-help-dialog" role="dialog" aria-modal="true" aria-labelledby="shortcuts-help-title">
        <header className="shortcuts-help-heading">
          <div>
            <p className="eyebrow">KEYBOARD</p>
            <h2 id="shortcuts-help-title">Keyboard shortcuts</h2>
            <p className="shortcuts-help-copy">Navigate the Studio without leaving your prompt.</p>
          </div>
          <button ref={closeButtonRef} type="button" className="icon-button" aria-label="Close shortcut help" onClick={onClose}>×</button>
        </header>
        <div className="shortcuts-help-sections">
          {sections.map((section) => (
            <section key={section.title} className="shortcuts-help-section" aria-labelledby={`shortcuts-help-${section.title.toLowerCase().replace(/\s+/g, "-")}`}>
              <h3 id={`shortcuts-help-${section.title.toLowerCase().replace(/\s+/g, "-")}`}>{section.title}</h3>
              <ul>
                {section.shortcuts.map((shortcut) => (
                  <li key={shortcut.id} className={shortcut.reserved || shortcut.enabled === false ? "reserved" : undefined} aria-disabled={shortcut.reserved || shortcut.enabled === false ? "true" : undefined}>
                    <kbd>{shortcut.shortcut}</kbd>
                    <span className="shortcuts-help-label"><strong>{shortcut.label}</strong>{shortcut.description && <small>{shortcut.description}</small>}</span>
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </div>
        <footer className="shortcuts-help-footer"><button type="button" className="secondary-button" onClick={onClose}>Close</button></footer>
      </section>
    </div>
  );
}

export default ShortcutsHelpDialog;
