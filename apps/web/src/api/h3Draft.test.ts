import { describe, expect, it } from "vitest";
import {
  H3_MOTION_GRAPHICS_PROFILE_VERSION,
  compileDirectorDraft,
  compileMotionGraphicsRequest,
  createDefaultDirectorDraft,
  h3MotionGraphicsBeatCount,
  h3MotionGraphicsPrimaryTitle,
} from "./h3Draft";

describe("H3 Motion Graphics creative profile", () => {
  it("uses the fixed version and duration beat boundaries", () => {
    expect(H3_MOTION_GRAPHICS_PROFILE_VERSION).toBe("motion_graphics_v1");
    expect(h3MotionGraphicsBeatCount(5000)).toBe(3);
    expect(h3MotionGraphicsBeatCount(5500)).toBe(4);
    expect(h3MotionGraphicsBeatCount(10000)).toBe(4);
    expect(h3MotionGraphicsBeatCount(10500)).toBe(5);
  });

  it("keeps short Unicode-safe titles exact and rejects sentence-like briefs", () => {
    expect(h3MotionGraphicsPrimaryTitle("AI革命")).toBe("AI革命");
    expect(h3MotionGraphicsPrimaryTitle("AIが世界を変える。")).toBeUndefined();
    expect(h3MotionGraphicsPrimaryTitle("😀".repeat(41))).toBeUndefined();
  });

  it("adds the profile only for Motion graphics and remains deterministic", () => {
    const normal = createDefaultDirectorDraft("AI革命");
    const normalOutput = compileDirectorDraft(normal);
    expect(normalOutput).not.toContain("creative_profile:");
    expect(normalOutput).toBe([
      "AI革命",
      "Duration: 5.000s",
      "Style: auto",
      "[Shot 1] At 00:00.000",
      "Camera: Static",
      "Transition: Cut",
      "Ambience: Auto",
      "Non-diegetic music: Auto",
    ].join("\n"));

    const motion = { ...normal, style: "motion_graphics" as const };
    const output = compileDirectorDraft(motion);
    expect(output).toContain("Style: Motion graphics");
    expect(output).toContain("creative_profile: motion_graphics_v1");
    expect(output).toContain("target_beat_count: 3");
    expect(output).toContain('primary_on_screen_text_exact: "AI革命"');
    expect(output).toContain("Motion graphics contract:");
    expect(new Set(Array.from({ length: 100 }, () => compileDirectorDraft(motion))).size).toBe(1);

    const quick = compileMotionGraphicsRequest("AI革命", motion);
    expect(quick).toContain("creative_profile: motion_graphics_v1");
    expect(quick).toContain('primary_on_screen_text_exact: "AI革命"');
  });
});
