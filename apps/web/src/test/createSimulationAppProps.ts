import type { AppProps } from "../App";
import { createSimulationClients, simulationPipelineIdentities, simulationPipelinePatterns, simulationPipelineStageContracts } from "../simulation/createSimulationClients";

export { simulationPipelineIdentities, simulationPipelinePatterns, simulationPipelineStageContracts };

/**
 * Explicit simulation host props for component tests.  Production roots must
 * construct their own HTTP clients and pass them to <App>; this helper is
 * deliberately test-only and is never imported by the runtime entrypoint.
 */
export function createSimulationAppProps(overrides: Partial<AppProps> = {}): AppProps {
  return {
    // App shell tests that exercise the generic Image composer use the
    // capability/media simulation without a Project artifact owner. Dedicated
    // artifact tests inject the canonical artifact and Assistant clients.
    ...createSimulationClients({ includeOptional: true }),
    assistantEditingApiClient: undefined,
    creationArtifactsApiClient: undefined,
    ...overrides,
  };
}
