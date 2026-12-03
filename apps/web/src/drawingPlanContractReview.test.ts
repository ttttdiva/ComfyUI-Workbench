import {describe,it,expect} from "vitest";
import {createHash} from "node:crypto";
import {buildManuscriptSourceDocument} from "./drawingPlanLogic";
import {normalizeDrawingPlan} from "./api/drawingPlanTypes";
describe("independent drawing plan cross-boundary integrity",()=>{
 it("keeps structured unconfirmed utterance reasons through read normalization",()=>{
  const raw={schema:"drawing_plan.v1",plan_id:"dp_review",mode:"manga",render_method:"page_direct",dialogue_policy:"faithful",source_ranges:[],characters:[],pages:[],utterance_inventory_status:"partial",unconfirmed_utterances:[{utterance_id:"u_review",reason:"speaker and source span require review"}]};
  expect(normalizeDrawingPlan(raw).unconfirmed_utterances).toEqual(raw.unconfirmed_utterances);
 });
 it("does not collapse distinct manuscript identities to the same snapshot SHA",async()=>{
  const hasher=async(text:string)=>createHash("sha256").update(text,"utf8").digest("hex");
  const one=await buildManuscriptSourceDocument({workId:"work_1",episodeId:"episode_1",text:"synthetic same text",currentRevNo:1},hasher);
  const two=await buildManuscriptSourceDocument({workId:"work_2",episodeId:"episode_2",text:"synthetic same text",currentRevNo:2},hasher);
  expect(one.passages[0].text_sha256).toBe(two.passages[0].text_sha256);
  expect(one.snapshot_sha256).not.toBe(two.snapshot_sha256);
 });
});
