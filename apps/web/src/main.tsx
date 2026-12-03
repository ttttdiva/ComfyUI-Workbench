import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import StudioRuntime from "#studio-runtime";

// The Vite alias selects exactly one runtime host before Rollup builds the
// graph. The legacy `root` id remains the default for the existing index.html;
// `studio-runtime` is accepted for embedded hosts without changing that file.
const mount = document.getElementById("studio-runtime") ?? document.getElementById("root");
if (!mount) throw new Error("Generation Studio runtime mount is missing.");

createRoot(mount).render(
  <StrictMode>
    <StudioRuntime />
  </StrictMode>,
);
