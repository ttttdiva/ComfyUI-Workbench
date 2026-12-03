import { useEffect, useRef, useState } from "react";
import { useLocale } from "./i18n";

/** Clipboard feedback reflects a successful write, never just a click. */
export function CopyFeedbackButton({ text, label, className = "secondary-button tiny" }: {
  text: string;
  label: string;
  className?: string;
}) {
  const { locale } = useLocale();
  const [result, setResult] = useState<{ text: string; phase: "pending" | "copied" | "error" } | null>(null);
  const attempt = useRef(0);
  const timer = useRef<ReturnType<typeof setTimeout>>();
  useEffect(() => {
    setResult(null);
    return () => {
      ++attempt.current;
      clearTimeout(timer.current);
    };
  }, [text]);

  const phase = result?.text === text ? result.phase : undefined;
  const copy = async () => {
    const current = ++attempt.current;
    clearTimeout(timer.current);
    setResult({ text, phase: "pending" });
    try {
      await navigator.clipboard.writeText(text);
      if (current !== attempt.current) return;
      setResult({ text, phase: "copied" });
      timer.current = setTimeout(() => {
        if (current === attempt.current) setResult(null);
      }, 1500);
    } catch {
      if (current === attempt.current) setResult({ text, phase: "error" });
    }
  };

  const copied = locale === "ja" ? "コピー済み" : "Copied";
  const failed = locale === "ja" ? "コピーできませんでした" : "Copy failed";
  return <span className="studio-copy-feedback">
    <button type="button" className={className} disabled={!text || phase === "pending"}
      aria-busy={phase === "pending" || undefined} onClick={() => void copy()}>
      {phase === "copied" ? <><span className="studio-copy-check" aria-hidden="true">✓</span>{copied}</> : label}
    </button>
    <span role="status" className="studio-copy-status" data-error={phase === "error" || undefined}>
      {phase === "error" ? failed : phase === "copied" ? <span className="studio-copy-announcement">{copied}</span> : null}
    </span>
  </span>;
}
