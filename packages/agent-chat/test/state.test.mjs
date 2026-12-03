import { test } from "node:test";
import assert from "node:assert/strict";
import { chatReducer, initialChatState } from "../dist/state.js";
const messages = [
  { id: "m1", role: "user", text: "smile", createdAt: "2026-10-10T00:00:00Z" },
  { id: "m2", role: "assistant", text: "edit", createdAt: "2026-10-10T00:01:00Z", proposal: { id: "p1", name: "edit", summary: "smile", status: "applied", context: [] }, run: { id: "r1", status: "succeeded", outputs: [] } },
  { id: "m3", role: "tool", text: "done", createdAt: "2026-10-10T00:02:00Z", result: { proposalId: "p1", status: "succeeded", text: "done", outputs: [] } },
];
const conversation = { version: 1, id: "c1", sessionId: "s1", context: [], messages };
test("stream/replayのupsertは既存message位置を保つ", () => {
  let state = chatReducer(initialChatState, { type: "snapshot", conversation });
  state = chatReducer(state, { type: "message", message: { ...messages[0], text: "smile, softly" } });
  assert.deepEqual(state.conversation.messages.map((m) => m.id), ["m1", "m2", "m3"]);
  assert.equal(state.conversation.messages[0].text, "smile, softly");
  assert.equal(conversation.messages[0].text, "smile");
});
test("再接続snapshotはdurable messageからproposal/result/run索引を復元する", () => {
  const state = chatReducer(initialChatState, { type: "snapshot", conversation });
  assert.deepEqual(state.proposals, { p1: messages[1].proposal });
  assert.deepEqual(state.runs, { r1: messages[1].run });
  assert.deepEqual(state.results, { p1: messages[2].result });
  assert.deepEqual(chatReducer(state, { type: "snapshot", conversation }), state);
  const empty = chatReducer(state, { type: "snapshot", conversation: { ...conversation, messages: [] } });
  assert.deepEqual([empty.proposals, empty.runs, empty.results], [{}, {}, {}]);
});
