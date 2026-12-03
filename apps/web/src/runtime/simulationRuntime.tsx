import { useMemo } from "react";
import App from "../App";
import { createSimulationClients } from "../simulation/createSimulationClients";
import { resolveStudioRuntimeKind } from "./runtimeMode";

/** Explicit rehearsal host. It is never selected by a production build. */
export function SimulationRuntime() {
  if (resolveStudioRuntimeKind(import.meta.env.MODE, import.meta.env) !== "simulation") {
    throw new Error("The simulation runtime requires VITE_USE_FAKE_API=true in test or simulation mode.");
  }
  const clients = useMemo(() => createSimulationClients(), []);
  return <App {...clients} persistNavigation />;
}

export default SimulationRuntime;

