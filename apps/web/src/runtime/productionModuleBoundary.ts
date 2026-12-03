/**
 * Return true when a source module is reserved for simulation/fake runtime.
 *
 * Keep this classifier dependency-free so it can be exercised by Vitest without
 * importing the Vite config (and its build-plugin dependency graph).
 */
export const forbiddenProductionPath = (id: string): boolean => {
  const normalized = id.replaceAll("\\", "/");
  const sourceIndex = normalized.lastIndexOf("/src/");
  if (sourceIndex < 0) return false;

  const relative = normalized.slice(sourceIndex + "/src/".length);
  const segments = relative.split("/");

  return segments.some((segment) => /^fake/i.test(segment))
    || relative.startsWith("simulation/")
    || /^runtime\/simulationRuntime(?:\.|\/|$)/i.test(relative);
};
