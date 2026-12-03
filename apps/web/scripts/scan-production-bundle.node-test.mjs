/* global process, URL */

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import {
  mkdtempSync,
  mkdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join, relative } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import {
  FORBIDDEN_SIGNATURES,
  collectProductionBundleFiles,
  scanProductionBundle,
} from "./scan-production-bundle.mjs";

const SCANNER_PATH = fileURLToPath(new URL("./scan-production-bundle.mjs", import.meta.url));

/**
 * One stable marker per co-located createFake* adapter where the source has a
 * fake-only literal. Generic words such as "fake", "simulation", or
 * "placeholder" are intentionally excluded because unavailable-capability
 * copy may use them in a production UI.
 *
 * llmSettings uses a dedicated bundle sentinel because its fake adapter also
 * returns the legitimate server-owned `llp_local_openai` provider identifier.
 */
const CO_LOCATED_FAKE_SIGNATURES = Object.freeze({
  foundation: "foundation-fake",
  assistantEditing: "crv_fake_",
  canvas: "cvs_fake_studio",
  caseBundle: "fake-case:",
  core: "wsp_fake_scope",
  creationArtifacts: "pdr_fake_",
  h3: "h3g_fake_base_",
  h3Provider: "fake-h3-provider",
  handoff: "handoff-client.v1",
  imageGeneration: "ims_fake_",
  imageUpload: "ast_fake_upload_",
  llm: "fake-provider",
  llmSettings: "__studio_fake_llm_settings_v1__",
  pipelineWorkspace: "wsp_fake_web_",
  pipelineComposition: "fake.composition.v1",
  pipelineIdentity: "fake.identity_replace.v1",
  pipelineRepair: "fake.anima_polish.v1",
  pipelinePattern: "ptv_fake_pattern_",
  retrieval: "case_demo_001",
  variation: "cand_fake_",
  variationProgram: "vpgr_fake_scene_1",
  video: "llp_fake_video_",
});

/** Markers retained from the original WS07 production-boundary gate. */
const EXISTING_MODULE_SIGNATURES = Object.freeze({
  simulationComposition: "simulation.composition.v1",
  simulationIdentity: "simulation.identity_replace.v1",
  simulationRepair: "simulation.anima_polish.v1",
  simulationPattern: "ptv_sim_",
  simulationIdentityAsset: "idv_sim_",
  simulationStage: "stg_sim_",
  simulationWorkflow: "wfv_sim_",
  legacySequenceComposer: "SequenceComposer",
  legacyCreationModeToggle: "creation-mode-toggle",
});

function withTempDist(callback) {
  const root = mkdtempSync(join(tmpdir(), "generation-studio-bundle-scan-"));
  try {
    return callback(root);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

function runCli(distRoot) {
  return spawnSync(process.execPath, [SCANNER_PATH, distRoot], {
    encoding: "utf8",
    windowsHide: true,
  });
}

test("scanner inventory contains every fake-only marker retained for co-located adapters", () => {
  for (const [adapter, signature] of Object.entries(CO_LOCATED_FAKE_SIGNATURES)) {
    assert.ok(
      FORBIDDEN_SIGNATURES.includes(signature),
      `${adapter} marker ${signature} is missing from FORBIDDEN_SIGNATURES`,
    );
  }
  for (const [module, signature] of Object.entries(EXISTING_MODULE_SIGNATURES)) {
    assert.ok(
      FORBIDDEN_SIGNATURES.includes(signature),
      `${module} marker ${signature} is missing from FORBIDDEN_SIGNATURES`,
    );
  }
  assert.ok(!FORBIDDEN_SIGNATURES.includes("llp_local_openai"), "legitimate production provider must not be forbidden");
  assert.equal(new Set(FORBIDDEN_SIGNATURES).size, FORBIDDEN_SIGNATURES.length, "forbidden marker list should remain deterministic and duplicate-free");
});

test("clean JS/CSS/HTML/MAP artifacts pass and non-bundle source files stay outside the boundary", () => {
  withTempDist((root) => {
    mkdirSync(join(root, "assets", "nested"), { recursive: true });
    writeFileSync(
      join(root, "index.html"),
      "<main>simulation only · legacy route · placeholder copy is legal</main>",
      "utf8",
    );
    writeFileSync(join(root, "assets", "app.CSS"), ".notice { content: 'simulation only'; }", "utf8");
    writeFileSync(join(root, "assets", "nested", "app.js"), "export const route = 'legacy route';", "utf8");
    writeFileSync(join(root, "assets", "nested", "app.MAP"), '{"version":3,"sources":[]}', "utf8");

    // Source/runtime extensions are intentionally ignored even when they
    // contain a marker that would be forbidden in a shipped artifact.
    for (const extension of [".ts", ".tsx", ".json", ".txt", ".svg", ".woff2"]) {
      writeFileSync(join(root, `source${extension}`), "const leaked = 'foundation-fake';", "utf8");
    }

    const result = scanProductionBundle(root);
    assert.equal(result.files.length, 4);
    assert.deepEqual(
      result.files.map((file) => relative(root, file).replaceAll("\\", "/")),
      ["assets/app.CSS", "assets/nested/app.MAP", "assets/nested/app.js", "index.html"],
    );
    assert.deepEqual(result.findings, []);
    assert.equal(readFileSync(join(root, "source.ts"), "utf8"), "const leaked = 'foundation-fake';");
  });
});

const RETAINED_SIGNATURES = Object.freeze({
  ...CO_LOCATED_FAKE_SIGNATURES,
  ...EXISTING_MODULE_SIGNATURES,
});

for (const [adapter, signature] of Object.entries(RETAINED_SIGNATURES)) {
  test(`reports retained ${adapter} production-boundary marker`, () => {
    withTempDist((root) => {
      mkdirSync(join(root, "assets"));
      writeFileSync(join(root, "assets", "app.js"), `const leaked = ${JSON.stringify(signature)};`, "utf8");
      const result = scanProductionBundle(root);
      assert.ok(
        result.findings.some((finding) => finding.signature === signature),
        `scanner did not report ${signature}`,
      );
    });
  });
}

test("generic simulation, legacy, and placeholder copy remains legal", () => {
  withTempDist((root) => {
    writeFileSync(
      join(root, "app.js"),
      "const copy = 'simulation only'; const route = 'legacy route'; const empty = 'placeholder';",
      "utf8",
    );
    const result = scanProductionBundle(root);
    assert.deepEqual(result.findings, []);
  });
});

test("scan is read-only and does not mutate tracked-style artifact bytes", () => {
  withTempDist((root) => {
    const artifact = join(root, "app.js");
    const source = "export const stable = true;\n";
    writeFileSync(artifact, source, "utf8");
    const beforeBytes = readFileSync(artifact);
    const beforeStat = statSync(artifact);
    const result = scanProductionBundle(root);
    assert.deepEqual(result.findings, []);
    assert.deepEqual(readFileSync(artifact), beforeBytes);
    assert.equal(statSync(artifact).size, beforeStat.size);
    assert.equal(statSync(artifact).mtimeMs, beforeStat.mtimeMs);
  });
});

test("missing and empty dist roots return empty function results and fail the CLI", () => {
  const parent = mkdtempSync(join(tmpdir(), "generation-studio-bundle-scan-cli-"));
  try {
    const missing = join(parent, "missing");
    const missingResult = scanProductionBundle(missing);
    assert.deepEqual(missingResult.files, []);
    assert.deepEqual(missingResult.findings, []);
    assert.deepEqual(collectProductionBundleFiles(missing), []);
    const missingCli = runCli(missing);
    assert.equal(missingCli.error, undefined);
    assert.notEqual(missingCli.status, 0);
    assert.match(missingCli.stderr, /dist directory not found/i);

    const empty = join(parent, "empty");
    mkdirSync(empty);
    const emptyResult = scanProductionBundle(empty);
    assert.deepEqual(emptyResult.files, []);
    assert.deepEqual(emptyResult.findings, []);
    assert.deepEqual(collectProductionBundleFiles(empty), []);
    const emptyCli = runCli(empty);
    assert.equal(emptyCli.error, undefined);
    assert.notEqual(emptyCli.status, 0);
    assert.match(emptyCli.stderr, /no .*artifacts found/i);
  } finally {
    rmSync(parent, { recursive: true, force: true });
  }
});
