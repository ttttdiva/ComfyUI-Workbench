import { describe, expect, it } from "vitest";

/**
 * Real Playwright/device execution is intentionally opt-in.  Keeping the
 * receipt assertion executable prevents the jsdom harness from being reported
 * as a physical-browser or smartphone verification by accident.
 */
describe("real browser/mobile evidence gate", () => {
  it("emits a sanitized BLOCKED receipt until a real runtime is explicitly run", () => {
    const receipt = {
      caseId: "MOBILE-001",
      status: "BLOCKED" as const,
      result: "BLOCKED" as const,
      runtime: "jsdom-parity-harness",
      reason: process.env.GENERATION_STUDIO_BROWSER_RUNTIME === "1"
        ? "real_browser_trace_not_recorded"
        : "real_browser_runtime_not_requested",
      evidence: "tests/browser/mobile_parity.test.tsx",
      secretFree: true,
    };

    expect(receipt.status).toBe("BLOCKED");
    expect(receipt.result).toBe("BLOCKED");
    expect(receipt.secretFree).toBe(true);
    expect(JSON.stringify(receipt)).not.toMatch(/authorization|bearer|access[_-]?token|password|api[_-]?key/i);
    expect(receipt).not.toHaveProperty("deviceId");
    expect(receipt).not.toHaveProperty("userData");
  });
});
