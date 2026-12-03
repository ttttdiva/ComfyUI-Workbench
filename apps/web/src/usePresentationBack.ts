import { useEffect, useRef } from "react";

/** URLを変えずに一時的なpicker/detailだけをBackで閉じる。 */
export function usePresentationBack(open: boolean, close: () => void) {
  const closeRef = useRef(close);
  closeRef.current = close;
  useEffect(() => {
    if (!open) return;
    const marker = crypto.randomUUID();
    let traversed = false;
    window.history.pushState({ ...window.history.state, studioPresentation: marker }, "", window.location.href);
    const back = (event: PopStateEvent) => {
      if (window.history.state?.studioPresentation === marker) return;
      traversed = true;
      event.stopImmediatePropagation();
      closeRef.current();
    };
    window.addEventListener("popstate", back, true);
    return () => {
      window.removeEventListener("popstate", back, true);
      if (!traversed && window.history.state?.studioPresentation === marker) window.history.back();
    };
  }, [open]);
}
