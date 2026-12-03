#!/usr/bin/env node
/* global console, process, URL */

import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { extname, relative, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

/**
 * Signatures that identify simulation/fake implementation details in a
 * production artifact. Keep this list deliberately exact: generic words such
 * as "fake", "simulation", "placeholder", or "legacy" can be valid copy in
 * an unavailable-capability message and are not bundle-boundary violations.
 */
export const FORBIDDEN_SIGNATURES = Object.freeze([
  "foundation-fake",
  // The production entrypoint must never retain the in-memory adapters that
  // live next to their authenticated HTTP counterparts.  Keep these markers
  // specific enough that normal capability copy ("simulation only",
  // "legacy route", etc.) remains legal in the shipped UI.
  "crv_fake_",
  "cvs_fake_studio",
  "fake-case:",
  "wsp_fake_scope",
  "pdr_fake_",
  "h3g_fake_base_",
  "fake-h3-provider",
  // Handoff's browser-only snapshot schema is not used by its HTTP adapter;
  // unlike the request's generic schemaVersion, this literal is a fake-client
  // state boundary and is safe to reject in a production artifact.
  "handoff-client.v1",
  "ims_fake_",
  "ast_fake_upload_",
  "fake-provider",
  "__studio_fake_llm_settings_v1__",
  "wsp_fake_web_",
  "fake.composition.v1",
  "fake.identity_replace.v1",
  "fake.anima_polish.v1",
  "ptv_fake_pattern_",
  "case_demo_001",
  "cand_fake_",
  "vpgr_fake_scene_1",
  "llp_fake_video_",
  "simulation.composition.v1",
  "simulation.identity_replace.v1",
  "simulation.anima_polish.v1",
  "ptv_sim_",
  "idv_sim_",
  "stg_sim_",
  "wfv_sim_",
  "SequenceComposer",
  "creation-mode-toggle",
]);

const BUNDLE_EXTENSIONS = new Set([".js", ".css", ".html", ".map"]);
const DEFAULT_DIST_ROOT = resolve(fileURLToPath(new URL("../dist", import.meta.url)));

/**
 * Return the bundle files in deterministic lexical path order.
 *
 * The scanner intentionally traverses only the build output directory and
 * only text artifact extensions. Source files, assets, and runtime state are
 * outside the production JS/CSS/HTML graph being checked here.
 */
export function collectProductionBundleFiles(distRoot = DEFAULT_DIST_ROOT) {
  const root = resolve(distRoot);
  if (!existsSync(root) || !statSync(root).isDirectory()) return [];

  const files = [];
  const visit = (directory) => {
    const entries = readdirSync(directory, { withFileTypes: true })
      .sort((left, right) => (left.name < right.name ? -1 : left.name > right.name ? 1 : 0));
    for (const entry of entries) {
      const absolutePath = resolve(directory, entry.name);
      if (entry.isDirectory()) {
        visit(absolutePath);
        continue;
      }
      if (BUNDLE_EXTENSIONS.has(extname(entry.name).toLowerCase())) {
        files.push(absolutePath);
      }
    }
  };

  visit(root);
  return files;
}

/**
 * Scan a production build and return every exact signature hit.
 *
 * Each finding includes a path relative to dist and a one-based line number
 * so CI output points directly at the offending generated artifact. Minified
 * bundles generally report line 1, which is still useful together with the
 * stable file path and signature.
 */
export function scanProductionBundle(distRoot = DEFAULT_DIST_ROOT) {
  const root = resolve(distRoot);
  const files = collectProductionBundleFiles(root);
  const findings = [];

  for (const file of files) {
    const source = readFileSync(file, "utf8");
    for (const signature of FORBIDDEN_SIGNATURES) {
      let offset = source.indexOf(signature);
      while (offset >= 0) {
        const line = source.slice(0, offset).split("\n").length;
        findings.push({
          file: relative(root, file).replaceAll("\\", "/"),
          line,
          signature,
        });
        offset = source.indexOf(signature, offset + signature.length);
      }
    }
  }

  return { root, files, findings };
}

function usage() {
  return "Usage: node scripts/scan-production-bundle.mjs [dist-directory]";
}

function run() {
  const argument = process.argv.slice(2).find((value) => value !== "--") ?? "";
  if (argument === "--help" || argument === "-h") {
    console.log(usage());
    return;
  }

  const distRoot = argument ? resolve(argument) : DEFAULT_DIST_ROOT;
  const result = scanProductionBundle(distRoot);

  if (!existsSync(result.root) || !statSync(result.root).isDirectory()) {
    console.error(`[production-bundle-scan] ERROR: dist directory not found: ${result.root}`);
    process.exitCode = 1;
    return;
  }
  if (result.files.length === 0) {
    console.error(`[production-bundle-scan] ERROR: no .js/.css/.html/.map artifacts found under: ${result.root}`);
    process.exitCode = 1;
    return;
  }
  if (result.findings.length > 0) {
    console.error(`[production-bundle-scan] FAIL: forbidden production signatures found (${result.findings.length})`);
    for (const finding of result.findings) {
      console.error(`  ${finding.file}:${finding.line} ${finding.signature}`);
    }
    process.exitCode = 1;
    return;
  }

  console.log(`[production-bundle-scan] PASS: ${result.files.length} artifacts scanned under ${result.root}`);
}

const invokedScript = process.argv[1] ? pathToFileURL(resolve(process.argv[1])).href : "";
if (invokedScript === import.meta.url) run();
