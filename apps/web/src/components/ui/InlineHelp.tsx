import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import type { CSSProperties, KeyboardEvent, MouseEvent, PointerEvent, ReactNode } from "react";
import { createPortal } from "react-dom";

import "./InlineHelp.css";

export interface InlineHelpProps {
  /** The nearby control or setting name used for the accessible label. */
  label: string;
  /** The contextual explanation shown while the popover is open. */
  children: ReactNode;
  /** Optional class for the wrapper. */
  className?: string;
}

interface PopoverPosition {
  left: number;
  top: number;
  maxHeight: number;
}

const VIEWPORT_GUTTER = 8;
const POPOVER_WIDTH = 320;
const POPOVER_MAX_HEIGHT = 360;
const POPOVER_GAP = 8;
const FOCUSABLE_SELECTOR = "button:not(:disabled), [href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [contenteditable=\"true\"], [tabindex]:not([tabindex=\"-1\"])";

/**
 * A compact, click/tap accessible explanation for a nearby control.
 *
 * The trigger intentionally remains a native button so forms, keyboard users,
 * and touch users all get the same interaction. The explanation is mounted
 * only while open; this keeps dense production rows readable without hiding
 * the information from assistive technology when it is requested.
 */
export function InlineHelp({ label, children, className = "" }: InlineHelpProps) {
  const [open, setOpen] = useState(false);
  const [position, setPosition] = useState<PopoverPosition | undefined>();
  const rootRef = useRef<HTMLSpanElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const popoverRef = useRef<HTMLDivElement>(null);
  const wasOpenRef = useRef(false);
  const restoreFocusOnCloseRef = useRef(true);
  const positionRef = useRef<PopoverPosition | undefined>();
  const popoverId = `inline-help-popover-${useId().replace(/:/gu, "")}`;
  const accessibleLabel = `${label}の説明`;

  const close = useCallback((restoreFocus = true) => {
    restoreFocusOnCloseRef.current = restoreFocus;
    setOpen(false);
  }, []);

  const updatePosition = useCallback(() => {
    if (!open) return;
    const root = rootRef.current;
    const trigger = triggerRef.current;
    const popover = popoverRef.current;
    if (!root || !trigger || !popover) return;

    const triggerRect = trigger.getBoundingClientRect();
    const viewportWidth = Math.max(document.documentElement.clientWidth || window.innerWidth || 320, 1);
    const viewportHeight = Math.max(document.documentElement.clientHeight || window.innerHeight || 320, 1);
    const availableWidth = Math.max(viewportWidth - VIEWPORT_GUTTER * 2, 0);
    const popoverWidth = Math.min(POPOVER_WIDTH, availableWidth);
    const minLeft = VIEWPORT_GUTTER;
    const maxLeft = Math.max(viewportWidth - VIEWPORT_GUTTER - popoverWidth, minLeft);
    const preferredLeft = triggerRect.left;
    const left = Math.min(Math.max(preferredLeft, minLeft), maxLeft);
    const maxHeight = Math.min(POPOVER_MAX_HEIGHT, Math.max(viewportHeight - VIEWPORT_GUTTER * 2, 1));
    const popoverHeight = Math.min(popover.getBoundingClientRect().height, maxHeight);
    const minTop = VIEWPORT_GUTTER;
    const preferredTop = triggerRect.bottom + POPOVER_GAP;
    const maxTop = Math.max(viewportHeight - VIEWPORT_GUTTER - popoverHeight, minTop);
    const aboveTop = triggerRect.top - popoverHeight - POPOVER_GAP;
    const top = preferredTop > maxTop && aboveTop >= minTop
      ? aboveTop
      : Math.min(Math.max(preferredTop, minTop), maxTop);

    const previousMaxHeight = positionRef.current?.maxHeight;
    const nextPosition = { left, top, maxHeight };
    setPosition(nextPosition);
    positionRef.current = nextPosition;
    // Resize can change the CSS max-height before the inline style has been
    // committed. Re-measure once after that commit so collision math uses the
    // same height that the browser is painting.
    if (previousMaxHeight !== maxHeight && typeof window.requestAnimationFrame === "function") {
      window.requestAnimationFrame(updatePosition);
    }
  }, [open]);

  useLayoutEffect(() => {
    if (wasOpenRef.current && !open && restoreFocusOnCloseRef.current) {
      const trigger = triggerRef.current;
      if (trigger?.isConnected) {
        const restoreFocus = () => {
          if (trigger.isConnected) trigger.focus();
        };
        restoreFocus();
        // A pointerdown outside may be followed by the browser's default
        // focus action. Re-assert the return target after that event turn and
        // once more before the next paint.
        queueMicrotask(restoreFocus);
        if (typeof window.requestAnimationFrame === "function") window.requestAnimationFrame(restoreFocus);
      }
    }
    if (!open) restoreFocusOnCloseRef.current = true;
    wasOpenRef.current = open;
    if (!open) {
      setPosition(undefined);
      positionRef.current = undefined;
      return;
    }
    updatePosition();
  }, [open, updatePosition]);

  useEffect(() => {
    if (!open) return;

    const closeOnOutside = (event: Event) => {
      const target = event.target;
      if (target instanceof Node && (rootRef.current?.contains(target) || popoverRef.current?.contains(target))) return;
      const focusableTarget = target instanceof Element ? target.closest(FOCUSABLE_SELECTOR) : null;
      // A click on another control has its own destination. Blank outside
      // clicks dismiss the popover and return focus to the help trigger.
      close(!focusableTarget);
    };
    const closeOnEscape = (event: globalThis.KeyboardEvent) => {
      if (event.key !== "Escape" && event.code !== "Escape") return;
      event.preventDefault();
      event.stopPropagation();
      close();
    };

    // pointerdown covers mouse, pen, and touch. mousedown/click also keep the
    // primitive usable in older embedded surfaces and deterministic tests.
    document.addEventListener("pointerdown", closeOnOutside, true);
    document.addEventListener("mousedown", closeOnOutside, true);
    document.addEventListener("click", closeOnOutside, true);
    // Capture Escape before a parent Dialog/backdrop's React onKeyDown can
    // interpret it as a request to close the whole parent surface.
    document.addEventListener("keydown", closeOnEscape, true);
    window.addEventListener("resize", updatePosition);
    window.addEventListener("scroll", updatePosition, true);
    return () => {
      document.removeEventListener("pointerdown", closeOnOutside, true);
      document.removeEventListener("mousedown", closeOnOutside, true);
      document.removeEventListener("click", closeOnOutside, true);
      document.removeEventListener("keydown", closeOnEscape, true);
      window.removeEventListener("resize", updatePosition);
      window.removeEventListener("scroll", updatePosition, true);
    };
  }, [close, open, updatePosition]);

  const stopParentInteraction = (event: MouseEvent<HTMLSpanElement> | PointerEvent<HTMLSpanElement>) => {
    event.stopPropagation();
  };

  const handleTriggerKeyDown = (event: KeyboardEvent<HTMLButtonElement>) => {
    if (event.key === "Escape" || event.code === "Escape") {
      if (!open) return;
      event.preventDefault();
      event.stopPropagation();
      close();
      return;
    }
    if (event.key === "Enter" || event.key === " " || event.code === "Space") {
      // Keep parent rows from interpreting the trigger's keyboard activation.
      // Route through the same native click path as pointer activation. This
      // lets another open InlineHelp receive its outside-close event before
      // this trigger opens.
      event.preventDefault();
      event.stopPropagation();
      triggerRef.current?.click();
    }
  };

  const handlePopoverKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Escape" || event.code === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      close();
      return;
    }
    if (event.key === "Enter" || event.key === " " || event.code === "Space") event.stopPropagation();
  };

  const popoverStyle: CSSProperties | undefined = position
    ? {
      left: `${position.left}px`,
      top: `${position.top}px`,
      maxHeight: `${position.maxHeight}px`,
    }
    : undefined;

  const popover = open ? (
    <div
      ref={popoverRef}
      id={popoverId}
      className="inline-help-popover"
      role="dialog"
      aria-label={accessibleLabel}
      style={popoverStyle}
      onClick={(event) => event.stopPropagation()}
      onMouseDown={(event) => event.stopPropagation()}
      onPointerDown={(event) => event.stopPropagation()}
      onKeyDown={handlePopoverKeyDown}
    >
      {children}
    </div>
  ) : null;

  return (
    <span
      ref={rootRef}
      className={`inline-help ${className}`.trim()}
      onClick={stopParentInteraction}
      onMouseDown={stopParentInteraction}
      onPointerDown={stopParentInteraction}
    >
      <button
        ref={triggerRef}
        type="button"
        className="inline-help-trigger"
        aria-label={accessibleLabel}
        aria-expanded={open}
        aria-controls={popoverId}
        aria-haspopup="dialog"
        onClick={(event) => {
          event.preventDefault();
          event.stopPropagation();
          if (open) restoreFocusOnCloseRef.current = true;
          setOpen((current) => !current);
        }}
        onKeyDown={handleTriggerKeyDown}
      >
        <span className="inline-help-trigger-icon" aria-hidden="true">?</span>
      </button>
      {open && typeof document !== "undefined" && popover ? createPortal(popover, document.body) : null}
    </span>
  );
}

export default InlineHelp;
