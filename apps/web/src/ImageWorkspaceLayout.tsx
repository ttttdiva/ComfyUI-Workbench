import { createContext, useContext, type ReactNode } from "react";
import { createPortal } from "react-dom";

type ImageWorkspaceSlots = Partial<Record<"tools" | "settings" | "bottom", HTMLElement | null>>;
export const ImageWorkspaceLayoutContext = createContext<ImageWorkspaceSlots | null>(null);
export function useImageWorkspaceLayout() { return useContext(ImageWorkspaceLayoutContext); }

/** 既存の制御とstateをそのまま別paneへ配置する。複製・別draftは作らない。 */
export function ImageWorkspaceSlot({ name, children }: { name: keyof ImageWorkspaceSlots | "inline"; children: ReactNode }) {
  const slots = useImageWorkspaceLayout();
  const target = name === "inline" ? undefined : slots?.[name];
  if (!target) return <>{children}</>;
  return createPortal(<div className="image-generation-composer media-first image-layout-projection" data-inspector-tab="settings"><div className="image-inspector-content">{children}</div></div>, target);
}
