import path from "node:path";
import { pathToFileURL } from "node:url";
const repository = process.env.NOVEL_GRAPH_STUDIO_REPO;
if (!repository) throw new Error("NOVEL_GRAPH_STUDIO_REPO must select the reviewed 86 checkout");
const moduleAt = (name) => import(pathToFileURL(path.join(repository, name)).href);
import fs from "node:fs";
import { randomUUID } from "node:crypto";
const { handoffDrawingPlan } = await moduleAt("server/drawing-plan-handoff.mjs");
const { normalizeDrawingPlan, drawingPlanSha256 } = await moduleAt("shared/drawing-plan.mjs");
const [baseUrl, fixturePath] = process.argv.slice(2);
if (!/^http:\/\/127\.0\.0\.1:\d+$/.test(baseUrl)) throw new Error("Dedicated loopback server required");
const golden = JSON.parse(fs.readFileSync(fixturePath, "utf8"));
const plan = normalizeDrawingPlan(golden.plan);
plan.sha256 = drawingPlanSha256(plan);
// Each isolated HTTP fixture owns a distinct operation; first/replay share it.
const options = {baseUrl, imageModelSelectionId:"ims_syntheticreview", timeoutMs:10000, operationKey: `synthetic-handoff-${randomUUID()}`};
const first = await handoffDrawingPlan(plan, options);
const replay = await handoffDrawingPlan(plan, options);
console.log(JSON.stringify({first,replay,sent_plan_sha256:plan.sha256}));
