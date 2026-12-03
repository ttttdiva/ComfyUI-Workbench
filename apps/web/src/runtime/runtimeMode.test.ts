import { describe, expect, it } from "vitest";
import { resolveStudioRuntimeKind } from "./runtimeMode";

describe("resolveStudioRuntimeKind", () => {
  it("keeps the normal production host when no fake flag is present", () => {
    expect(resolveStudioRuntimeKind("production", {})).toBe("production");
    expect(resolveStudioRuntimeKind("development", {})).toBe("production");
  });

  it("fails closed when fake flags leak into a non-simulation mode", () => {
    expect(() => resolveStudioRuntimeKind("production", { VITE_USE_FAKE_API: "true" })).toThrow(/only permitted/i);
    expect(() => resolveStudioRuntimeKind("development", { VITE_ENABLE_FAKE_LLM: "true" })).toThrow(/only permitted/i);
  });

  it("requires both an explicit simulation mode and the fake API flag", () => {
    expect(resolveStudioRuntimeKind("simulation", { VITE_USE_FAKE_API: "true" })).toBe("simulation");
    expect(resolveStudioRuntimeKind("test", { VITE_USE_FAKE_API: "true" })).toBe("simulation");
    expect(resolveStudioRuntimeKind("simulation", { VITE_ENABLE_FAKE_LLM: "true" })).toBe("production");
    expect(resolveStudioRuntimeKind("simulation", {})).toBe("production");
  });

  it("does not coerce malformed or boolean values into an enabled flag", () => {
    expect(resolveStudioRuntimeKind("simulation", { VITE_USE_FAKE_API: true })).toBe("production");
    expect(resolveStudioRuntimeKind("simulation", { VITE_USE_FAKE_API: "TRUE" })).toBe("production");
  });
});

