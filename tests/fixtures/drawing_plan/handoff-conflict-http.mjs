import path from "node:path";
import { pathToFileURL } from "node:url";
const repository = process.env.NOVEL_GRAPH_STUDIO_REPO;
if (!repository) throw new Error("NOVEL_GRAPH_STUDIO_REPO must select the reviewed 86 checkout");
const moduleAt = (name) => import(pathToFileURL(path.join(repository, name)).href);
import { randomUUID } from "node:crypto";
import fs from "node:fs";
const { handoffDrawingPlan } = await moduleAt("server/drawing-plan-handoff.mjs");
const { normalizeDrawingPlan, drawingPlanSha256 } = await moduleAt("shared/drawing-plan.mjs");
const [baseUrl, fixturePath] = process.argv.slice(2);
if (!/^http:\/\/127\.0\.0\.1:\d+$/.test(baseUrl)) throw new Error("Dedicated loopback server required");
const golden = JSON.parse(fs.readFileSync(fixturePath, "utf8"));
const plan = normalizeDrawingPlan(golden.plan);
plan.sha256 = drawingPlanSha256(plan);
const competing = structuredClone(plan);
competing.title = "Synthetic concurrent editor change";
competing.sha256 = drawingPlanSha256(competing);
let injected = false, competingReceipt, sequenceId, result, failure;
const trace = [];
async function concurrentFetch(url, options) {
  if (options.method === "PUT" && url.endsWith("/drawing-plan") && !injected) {
    injected = true;
    sequenceId = decodeURIComponent(url.split("/").at(-2));
    const original = JSON.parse(options.body);
    const written = await fetch(url, {...options,body:JSON.stringify({...original,plan:competing})});
    competingReceipt = {status:written.status,payload:await written.json()};
    if (!written.ok) throw new Error("Competing fixture save failed: " + written.status);
  }
  const response = await fetch(url, options);
  trace.push({method:options.method,path:new URL(url).pathname,status:response.status});
  return response;
}
try {
  result = await handoffDrawingPlan(plan, {baseUrl,imageModelSelectionId:"ims_syntheticreview",timeoutMs:10000,fetchImpl:concurrentFetch,operationKey:`synthetic-conflict-${randomUUID()}`});
} catch (error) {
  failure = {status:error.status,code:error.code,message:error.message};
}
console.log(JSON.stringify({sequenceId,result,failure,competingReceipt,trace,original_sha:plan.sha256,competing_sha:competing.sha256,competing_title:competing.title}));
