import { cloneElement, forwardRef, isValidElement, useEffect, useId, useLayoutEffect, useRef } from "react";
import * as RadixSelect from "@radix-ui/react-select";
import type {
  ButtonHTMLAttributes,
  HTMLAttributes,
  InputHTMLAttributes,
  KeyboardEvent as ReactKeyboardEvent,
  ReactElement,
  ReactNode,
  SelectHTMLAttributes,
  TextareaHTMLAttributes,
} from "react";

/**
 * Small shared UI vocabulary for the Studio shell.
 *
 * These components deliberately wrap native semantic elements instead of
 * replacing them with a widget framework. Feature workspaces retain their
 * existing event/payload semantics while appearance, focus, and states stay
 * consistent through the `studio-*` classes in styles.css.
 */

export type PrimitiveTone = "active" | "ready" | "warning" | "quiet" | "danger" | "info";

export interface FieldProps extends HTMLAttributes<HTMLDivElement> {
  label: ReactNode;
  htmlFor?: string;
  hint?: ReactNode;
  error?: ReactNode;
  required?: boolean;
  children: ReactNode;
}

export function Field({ label, htmlFor, hint, error, required, children, className = "", ...props }: FieldProps) {
  const generatedId = useId();
  const hintId = `${htmlFor ?? generatedId}-hint`;
  const describedChild = isValidElement(children)
    ? (() => {
      const element = children as ReactElement<Record<string, unknown>>;
      const existing = typeof element.props["aria-describedby"] === "string" ? element.props["aria-describedby"] : "";
      return cloneElement(element, {
        "aria-describedby": hint || error ? [existing, hintId].filter(Boolean).join(" ") : existing || undefined,
        "aria-invalid": error ? true : element.props["aria-invalid"],
      });
    })()
    : children;
  return <div className={`studio-field ${error ? "has-error" : ""} ${className}`.trim()} {...props}>
    <label className="studio-field-label" htmlFor={htmlFor}>{label}{required && <span className="studio-required" aria-hidden="true"> *</span>}</label>
    {describedChild}
    {(hint || error) && <p id={hintId} className={error ? "studio-field-error" : "studio-field-hint"} role={error ? "alert" : undefined}>{error ?? hint}</p>}
  </div>;
}

type InputProps = InputHTMLAttributes<HTMLInputElement>;

export const Input = forwardRef<HTMLInputElement, InputProps>(function Input({ className = "", ...props }, ref) {
  return <input ref={ref} className={`studio-input ${className}`.trim()} {...props} />;
});
Input.displayName = "Input";

export const NumberInput = forwardRef<HTMLInputElement, Omit<InputProps, "type"> & { type?: "number" }>(function NumberInput({ className = "", inputMode = "decimal", ...props }, ref) {
  return <Input ref={ref} type="number" inputMode={inputMode} className={`studio-number-input ${className}`.trim()} {...props} />;
});
NumberInput.displayName = "NumberInput";

export const Select = forwardRef<HTMLSelectElement, SelectHTMLAttributes<HTMLSelectElement>>(function Select({ className = "", ...props }, ref) {
  return <select ref={ref} className={`studio-select ${className}`.trim()} {...props} />;
});
Select.displayName = "Select";

export interface SelectMenuOption {
  value: string;
  label: string;
  disabled?: boolean;
  group?: string;
  description?: string;
}

export interface SelectMenuProps {
  id?: string;
  value: string;
  onValueChange: (value: string) => void;
  options: readonly SelectMenuOption[];
  placeholder?: string;
  ariaLabel?: string;
  disabled?: boolean;
  className?: string;
  contentClassName?: string;
}

/** Styled popup select that never exposes the OS-native dropdown chrome. */
export function SelectMenu({ id, value, onValueChange, options, placeholder = "Select", ariaLabel, disabled = false, className = "", contentClassName = "" }: SelectMenuProps) {
  const groups = Array.from(new Set(options.map((option) => option.group).filter((group): group is string => Boolean(group))));
  const renderItems = (items: readonly SelectMenuOption[]) => items.map((option) => (
    <RadixSelect.Item className="studio-select-menu-item" key={option.value} value={option.value} disabled={option.disabled} textValue={option.label}>
      <RadixSelect.ItemIndicator className="studio-select-menu-indicator" aria-hidden="true">✓</RadixSelect.ItemIndicator>
      <span className="studio-select-menu-item-copy">
        <RadixSelect.ItemText>{option.label}</RadixSelect.ItemText>
        {option.description && <small>{option.description}</small>}
      </span>
    </RadixSelect.Item>
  ));
  return (
    <RadixSelect.Root value={value} onValueChange={onValueChange} disabled={disabled}>
      <RadixSelect.Trigger id={id} className={`studio-select-menu-trigger ${className}`.trim()} aria-label={ariaLabel}>
        <RadixSelect.Value placeholder={placeholder} />
        <RadixSelect.Icon className="studio-select-menu-chevron" aria-hidden="true">⌄</RadixSelect.Icon>
      </RadixSelect.Trigger>
      <RadixSelect.Portal>
        <RadixSelect.Content className={`studio-select-menu-content ${contentClassName}`.trim()} position="popper" sideOffset={6} collisionPadding={12}>
          <RadixSelect.ScrollUpButton className="studio-select-menu-scroll" aria-hidden="true">⌃</RadixSelect.ScrollUpButton>
          <RadixSelect.Viewport className="studio-select-menu-viewport">
            {groups.length ? groups.map((group) => (
              <RadixSelect.Group key={group}>
                <RadixSelect.Label className="studio-select-menu-label">{group}</RadixSelect.Label>
                {renderItems(options.filter((option) => option.group === group))}
              </RadixSelect.Group>
            )) : renderItems(options)}
          </RadixSelect.Viewport>
          <RadixSelect.ScrollDownButton className="studio-select-menu-scroll" aria-hidden="true">⌄</RadixSelect.ScrollDownButton>
        </RadixSelect.Content>
      </RadixSelect.Portal>
    </RadixSelect.Root>
  );
}

export const Textarea = forwardRef<HTMLTextAreaElement, TextareaHTMLAttributes<HTMLTextAreaElement>>(function Textarea({ className = "", ...props }, ref) {
  return <textarea ref={ref} className={`studio-textarea ${className}`.trim()} {...props} />;
});
Textarea.displayName = "Textarea";

export interface CheckboxProps extends Omit<InputHTMLAttributes<HTMLInputElement>, "type"> {
  label?: ReactNode;
}

export const Checkbox = forwardRef<HTMLInputElement, CheckboxProps>(function Checkbox({ label, className = "", ...props }, ref) {
  const input = <input ref={ref} type="checkbox" className={`studio-checkbox ${className}`.trim()} {...props} />;
  return label === undefined ? input : <label className="studio-checkbox-label">{input}<span>{label}</span></label>;
});
Checkbox.displayName = "Checkbox";

export interface SwitchProps extends Omit<InputHTMLAttributes<HTMLInputElement>, "type"> {
  label?: ReactNode;
  onCheckedChange?: (checked: boolean) => void;
}

export const Switch = forwardRef<HTMLInputElement, SwitchProps>(function Switch({ label, onCheckedChange, className = "", onChange, ...props }, ref) {
  const input = <input ref={ref} type="checkbox" role="switch" className={`studio-switch ${className}`.trim()} onChange={(event) => { onChange?.(event); onCheckedChange?.(event.currentTarget.checked); }} {...props} />;
  return label === undefined ? input : <label className="studio-switch-label">{input}<span>{label}</span></label>;
});
Switch.displayName = "Switch";

export type ButtonVariant = "primary" | "secondary" | "quiet" | "danger";

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  loading?: boolean;
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button({ variant = "secondary", loading = false, className = "", children, disabled, type = "button", ...props }, ref) {
  return <button ref={ref} type={type} className={`studio-button studio-button-${variant} ${className}`.trim()} disabled={disabled || loading} aria-busy={loading || undefined} {...props}>{loading && <span className="studio-button-spinner" aria-hidden="true" />}<span>{children}</span></button>;
});
Button.displayName = "Button";

export interface IconButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  label?: string;
}

export const IconButton = forwardRef<HTMLButtonElement, IconButtonProps>(function IconButton({ children, className = "", label, "aria-label": ariaLabel, type = "button", ...props }, ref) {
  return <button ref={ref} type={type} className={`studio-icon-button icon-button ${className}`.trim()} aria-label={ariaLabel ?? label} {...props}>{children}</button>;
});
IconButton.displayName = "IconButton";

export interface TabItem<Value extends string = string> {
  value: Value;
  label: ReactNode;
  disabled?: boolean;
  count?: ReactNode;
}

export function Tabs<Value extends string>({ items, value, onChange, label, className = "" }: { items: readonly TabItem<Value>[]; value: Value; onChange: (value: Value) => void; label: string; className?: string }) {
  const refs = useRef<Array<HTMLButtonElement | null>>([]);
  const onKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft" && event.key !== "Home" && event.key !== "End") return;
    event.preventDefault();
    const enabled = items.map((item, index) => ({ item, index })).filter(({ item }) => !item.disabled);
    if (!enabled.length) return;
    const current = enabled.findIndex(({ item }) => item.value === value);
    const next = event.key === "Home" ? 0 : event.key === "End" ? enabled.length - 1 : (current + (event.key === "ArrowRight" ? 1 : -1) + enabled.length) % enabled.length;
    const target = enabled[next];
    onChange(target.item.value);
    refs.current[target.index]?.focus();
  };
  return <div className={`studio-tabs ${className}`.trim()} role="tablist" aria-label={label} onKeyDown={onKeyDown}>{items.map((item, index) => <button ref={(node) => { refs.current[index] = node; }} type="button" role="tab" key={item.value} aria-selected={value === item.value} disabled={item.disabled} tabIndex={value === item.value ? 0 : -1} onClick={() => onChange(item.value)}>{item.label}{item.count !== undefined && <span>{item.count}</span>}</button>)}</div>;
}

export interface SegmentedOption<Value extends string = string> { value: Value; label: ReactNode; count?: ReactNode; disabled?: boolean; }

export function SegmentedControl<Value extends string>({ options, value, onChange, label, className = "" }: { options: readonly SegmentedOption<Value>[]; value: Value; onChange: (value: Value) => void; label: string; className?: string }) {
  return <Tabs items={options} value={value} onChange={onChange} label={label} className={`studio-segmented-control ${className}`.trim()} />;
}

export interface PanelProps extends HTMLAttributes<HTMLElement> {
  as?: "section" | "div" | "article";
  children?: ReactNode;
}

export function Panel({ children, className = "", as: Tag = "section", ...props }: PanelProps) {
  return <Tag className={`studio-panel ${className}`.trim()} {...props}>{children}</Tag>;
}

export function Card({ children, className = "", ...props }: HTMLAttributes<HTMLElement> & { children?: ReactNode }) {
  return <article className={`studio-card ${className}`.trim()} {...props}>{children}</article>;
}

export function Surface({ children, className = "", as: Tag = "section", ...props }: PanelProps) {
  return <Panel as={Tag} className={`studio-surface ${className}`.trim()} {...props}>{children}</Panel>;
}

export function Badge({ children, tone = "quiet", className = "", ...props }: HTMLAttributes<HTMLSpanElement> & { children?: ReactNode; tone?: PrimitiveTone }) {
  return <span className={`studio-badge status-badge ${tone} ${className}`.trim()} {...props}>{children}</span>;
}

export function StatusBadge({ children, tone = "quiet", ...props }: HTMLAttributes<HTMLSpanElement> & { children?: ReactNode; tone?: PrimitiveTone }) {
  return <Badge tone={tone} {...props}>{children}</Badge>;
}

export function Notice({ children, tone = "info", className = "", ...props }: HTMLAttributes<HTMLDivElement> & { children?: ReactNode; tone?: PrimitiveTone }) {
  return <div className={`studio-notice studio-notice-${tone} ${className}`.trim()} role={props.role ?? "status"} {...props}>{children}</div>;
}

export interface DialogProps extends Omit<HTMLAttributes<HTMLDivElement>, "title"> {
  open?: boolean;
  title: ReactNode;
  onClose?: () => void;
  children?: ReactNode;
}

export function Dialog({ open = true, title, onClose, children, className = "", ...props }: DialogProps) {
  const titleId = useId();
  const dialogRef = useRef<HTMLElement>(null);
  const restoreFocusRef = useRef<HTMLElement | null>(null);
  const activationTargetRef = useRef<HTMLElement | null>(null);
  const preOpenFocusRef = useRef<HTMLElement | null>(null);
  const lastDialogNodeRef = useRef<HTMLElement | null>(null);
  const openRef = useRef(open);
  const unmountSetupGenerationRef = useRef(0);
  openRef.current = open;
  // Keep activeElement only as a programmatic-open fallback. Pointer
  // activation is captured below so browser click focus timing cannot make
  // BODY (or a previously focused control) the restore authority.
  const activeElementBeforeCommit = typeof document !== "undefined" && document.activeElement instanceof HTMLElement
    && document.activeElement !== document.body && document.activeElement !== document.documentElement
    ? document.activeElement
    : null;
  if (open && activeElementBeforeCommit && !dialogRef.current?.contains(activeElementBeforeCommit)) {
    preOpenFocusRef.current = activeElementBeforeCommit;
  }
  useEffect(() => {
    if (open) return;
    const rememberActivation = (event: MouseEvent) => {
      const target = event.target;
      if (!(target instanceof Element)) return;
      const trigger = target.closest<HTMLElement>("button:not(:disabled), [href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex=\"-1\"])");
      if (!trigger?.isConnected) return;
      activationTargetRef.current = trigger;
      queueMicrotask(() => {
        // A click is restore authority only when its discrete React update
        // opened this Dialog. Do not retain unrelated closed-state clicks.
        if (!openRef.current && activationTargetRef.current === trigger) activationTargetRef.current = null;
      });
    };
    document.addEventListener("click", rememberActivation, true);
    return () => document.removeEventListener("click", rememberActivation, true);
  }, [open]);
  useLayoutEffect(() => {
    if (open) {
      const dialog = dialogRef.current;
      if (dialog) lastDialogNodeRef.current = dialog;
      const activation = activationTargetRef.current;
      const preOpen = preOpenFocusRef.current;
      const restore = activation?.isConnected ? activation : preOpen?.isConnected ? preOpen : null;
      activationTargetRef.current = null;
      if (restore && !dialog?.contains(restore)) restoreFocusRef.current = restore;
      return;
    }
    const restore = restoreFocusRef.current;
    restoreFocusRef.current = null;
    activationTargetRef.current = null;
    preOpenFocusRef.current = null;
    if (restore?.isConnected) restore.focus();
  }, [open]);
  useEffect(() => {
    const setupGeneration = ++unmountSetupGenerationRef.current;
    return () => {
      const dialog = lastDialogNodeRef.current;
      const restore = restoreFocusRef.current;
      window.requestAnimationFrame(() => {
        // A StrictMode replay installs a newer setup before this callback.
        // Only the latest generation may act as a real-unmount fallback.
        // eslint-disable-next-line react-hooks/exhaustive-deps -- the latest ref value is the generation guard
        if (unmountSetupGenerationRef.current !== setupGeneration) return;
        if (dialog?.isConnected || !restore?.isConnected) return;
        restore.focus();
        if (restoreFocusRef.current === restore) restoreFocusRef.current = null;
      });
    };
  }, []);
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !event.isComposing && event.keyCode !== 229) {
        onClose?.();
        return;
      }
      if (event.key !== "Tab") return;
      const dialog = dialogRef.current;
      if (!dialog) return;
      const focusable = Array.from(dialog.querySelectorAll<HTMLElement>("button:not(:disabled), [href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex=\"-1\"])"))
        .filter((element) => !element.hasAttribute("aria-hidden") && element.getAttribute("hidden") === null);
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
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);
  useEffect(() => {
    if (!open) return;
    const frame = window.requestAnimationFrame(() => {
      const dialog = dialogRef.current;
      if (!dialog) return;
      const active = document.activeElement;
      // Preserve child-owned focus such as React autoFocus. The primitive's
      // fallback is only needed when focus did not enter the modal on mount.
      if (active instanceof HTMLElement && dialog.contains(active)) return;
      const first = dialog.querySelector<HTMLElement>("button:not(:disabled), [href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex=\"-1\"])");
      (first ?? dialog).focus();
    });
    return () => window.cancelAnimationFrame(frame);
  }, [open]);
  if (!open) return null;
  return <div className={`studio-dialog-backdrop ${className}`.trim()} role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose?.(); }}><section ref={dialogRef} className="studio-dialog" role="dialog" aria-modal="true" aria-labelledby={titleId} tabIndex={-1} {...props}><header className="studio-dialog-heading"><h2 id={titleId}>{title}</h2>{onClose && <IconButton label="Close" onClick={onClose}>×</IconButton>}</header><div className="studio-dialog-content">{children}</div></section></div>;
}

export interface DrawerProps extends Omit<DialogProps, "className"> {
  className?: string;
  side?: "left" | "right" | "bottom";
}

export function Drawer({ side = "right", className = "", ...props }: DrawerProps) {
  return <Dialog {...props} className={`studio-drawer-backdrop studio-drawer-${side} ${className}`.trim()} />;
}

export interface TooltipProps {
  label: string;
  children: ReactElement;
}

/** Visible hover/focus tooltip. The child remains the accessible control. */
export function Tooltip({ label, children, className = "" }: TooltipProps & { className?: string }) {
  const tooltipId = useId();
  if (!isValidElement(children)) return null;
  const child = children as ReactElement<Record<string, unknown>>;
  const describedBy = [typeof child.props["aria-describedby"] === "string" ? child.props["aria-describedby"] : "", tooltipId].filter(Boolean).join(" ");
  return (
    <span className={`studio-tooltip ${className}`.trim()}>
      {cloneElement(child, { "aria-describedby": describedBy, title: typeof child.props.title === "string" ? child.props.title : label })}
      <span role="tooltip" id={tooltipId} className="studio-tooltip-label">{label}</span>
    </span>
  );
}

export function EmptyState({ title, children, action, className = "", ...props }: HTMLAttributes<HTMLDivElement> & { title: ReactNode; children?: ReactNode; action?: ReactNode }) {
  return <div className={`studio-empty-state ${className}`.trim()} {...props}><div className="empty-icon" aria-hidden="true">✦</div><div><h3>{title}</h3>{children && <p>{children}</p>}</div>{action}</div>;
}
