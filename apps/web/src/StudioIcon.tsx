import type { SVGProps } from "react";

export type StudioIconName =
  | "search"
  | "studio"
  | "save"
  | "fork"
  | "play"
  | "new"
  | "assets"
  | "arrow-up"
  | "arrow-down"
  | "trash"
  | "more"
  | "fit"
  | "actual-size"
  | "zoom-in"
  | "zoom-out"
  | "inpaint"
  | "body-repair"
  | "variation"
  | "reference"
  | "canvas"
  | "video"
  | "storyboard"
  | "download"
  | "history"
  | "help"
  | "library"
  | "settings"
  | "generate"
  | "inspector"
  | "queue"
  | "draft"
  | "projects"
  | "create"
  | "activity"
  | "assistant"
  | "advanced"
  | "account"
  | "sun"
  | "moon";

const PATHS: Record<StudioIconName, string> = {
  search: "M10 3a7 7 0 1 0 0 14 7 7 0 0 0 0-14Zm5 12 6 6",
  studio: "M12 2 21 7v10l-9 5-9-5V7l9-5Zm0 0v10m9-5-9 5-9-5m9 5v10M3 17l9-5 9 5",
  save: "M4 3h13l3 3v15H4V3Zm3 0v7h10V3M7 21v-8h10v8M14 5v3",
  fork: "M6 3v5l6 4 6-4V3M12 12v9M4 3h4M16 3h4M10 21h4",
  play: "M7 4v16l13-8L7 4Z",
  new: "M5 3h9l4 4v14H5V3Zm9 0v5h4M9 13h6M12 10v6",
  assets: "M12 3a3 3 0 1 0 0 6 3 3 0 0 0 0-6ZM6 15a6 6 0 0 1 12 0M4 15h16v6H4zM8 15v6",
  "arrow-up": "M12 20V4M5 11l7-7 7 7",
  "arrow-down": "M12 4v16M5 13l7 7 7-7",
  trash: "M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7M14 10v7",
  more: "M5 12h.01M12 12h.01M19 12h.01",
  fit: "M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5M8 8h8v8H8z",
  "actual-size": "M5 7h6M8 7v10M13 7h6M16 7v10",
  "zoom-in": "M10.5 10.5a5.5 5.5 0 1 1-7.78 7.78 5.5 5.5 0 0 1 7.78-7.78ZM14 14l6 6M8 6.5v5M5.5 9h5",
  "zoom-out": "M10.5 10.5a5.5 5.5 0 1 1-7.78 7.78 5.5 5.5 0 0 1 7.78-7.78ZM14 14l6 6M5.5 9h5",
  inpaint: "M4 16 16 4l4 4-12 12H4v-4ZM13.5 6.5l4 4",
  "body-repair": "M12 3.5a3 3 0 1 0 0 6 3 3 0 0 0 0-6ZM6 21v-3a6 6 0 0 1 12 0v3M12 11v7M8.5 14.5h7",
  variation: "M5 7h6v6H5zM13 11h6v8H13zM8 5h4M16 9h3",
  reference: "M6 7h9a2 2 0 0 1 2 2v9H8a2 2 0 0 1-2-2V7Zm3-3h9a2 2 0 0 1 2 2v9",
  canvas: "M4 6h16v12H4zM8 6v12M4 12h16",
  video: "M4 7h11v10H4zM15 10l5-3v10l-5-3z",
  storyboard: "M4 6h7v5H4zM13 6h7v5h-7zM4 13h7v5H4zM13 13h7v5h-7z",
  download: "M12 4v10M8 10l4 4 4-4M5 18h14",
  history: "M4 12a8 8 0 1 0 2.3-5.7L4 8M12 8v4l3 2",
  help: "M12 17h.01M9.5 9a2.5 2.5 0 1 1 3.4 2.3c-.8.4-1.4 1-1.4 1.9V14",
  library: "M5 5h12v14H7a2 2 0 0 0-2 2V5Zm3 3h7M8 12h5",
  settings: "M12 8.5a3.5 3.5 0 1 1 0 7 3.5 3.5 0 0 1 0-7ZM10 2h4l.5 2.3a8 8 0 0 1 1.7.7l2-1.3 2.8 2.8-1.3 2a8 8 0 0 1 .7 1.7L22 10v4l-2.3.5a8 8 0 0 1-.7 1.7l1.3 2-2.8 2.8-2-1.3a8 8 0 0 1-1.7.7L14 22h-4l-.5-2.3a8 8 0 0 1-1.7-.7l-2 1.3L3 17.5l1.3-2a8 8 0 0 1-.7-1.7L2 14v-4l2.3-.5A8 8 0 0 1 5 7.8l-1.3-2L6.5 3l2 1.3a8 8 0 0 1 1.7-.7L10 2Z",
  generate: "M5 12h14M13 6l6 6-6 6",
  inspector: "M5 6h14M5 12h14M5 18h14",
  queue: "M4 8h16v12H4V8ZM8 8V4h8v4M8 12v4M12 10v6M16 12v4",
  draft: "M6 4h9l3 3v13H6zM15 4v3h3",
  projects: "M4 7h7l2 2h7v10H4z",
  create: "M4 20h4l10.5-10.5a2.12 2.12 0 0 0-3-3L5 17v3ZM14 8l3 3",
  activity: "M4 17l4-6 3 3 4-8 5 11",
  assistant: "M12 3l1.2 5.4L18.5 10 13.2 11.6 12 17l-1.2-5.4L5.5 10l5.3-1.6L12 3Z",
  advanced: "M4 6h16v4H4zM4 14h7v4H4zM13 14h7v4h-7z",
  account: "M12 12a4 4 0 1 0-4-4 4 4 0 0 0 4 4ZM5 20a7 7 0 0 1 14 0",
  sun: "M12 7.5A4.5 4.5 0 1 1 7.5 12 4.5 4.5 0 0 1 12 7.5ZM12 3v2M12 19v2M4.2 4.2l1.4 1.4M18.4 18.4l1.4 1.4M3 12h2M19 12h2M4.2 19.8l1.4-1.4M18.4 5.6l1.4-1.4",
  moon: "M16 13.5A6.5 6.5 0 0 1 9.5 7 6.5 6.5 0 1 0 16 13.5Z",
};

export interface StudioIconProps extends Omit<SVGProps<SVGSVGElement>, "name"> {
  name: StudioIconName;
  size?: number;
}

export function StudioIcon({ name, size = 18, className = "", ...props }: StudioIconProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
      className={`studio-icon studio-icon-${name} ${className}`.trim()}
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      {...props}
    >
      <path d={PATHS[name]} />
    </svg>
  );
}

export default StudioIcon;
