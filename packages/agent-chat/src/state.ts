import type { Conversation, ConversationEvent, RunEvent, ToolProposal, ToolResult } from "./contracts.js";

export interface ChatState {
  conversation?: Conversation;
  phase: "idle" | "loading" | "sending" | "stopping" | "failed";
  error?: string;
  runs: Record<string, RunEvent>;
  proposals: Record<string, ToolProposal>;
  results: Record<string, ToolResult>;
}
export const initialChatState: ChatState = { phase: "idle", runs: {}, proposals: {}, results: {} };
export type ChatAction = ConversationEvent | { type: "phase"; phase: ChatState["phase"]; error?: string };
/** A disposable projection, never an additional durable transcript/job store. */
export function chatReducer(state: ChatState, action: ChatAction): ChatState {
  switch (action.type) {
    case "phase": return { ...state, phase: action.phase, error: action.error };
    case "snapshot": {
      const next: ChatState = { phase: "idle", conversation: action.conversation, runs: {}, proposals: {}, results: {} };
      for (const message of action.conversation.messages) {
        if (message.run) next.runs[message.run.id] = message.run;
        if (message.proposal) next.proposals[message.proposal.id] = message.proposal;
        if (message.result) next.results[message.result.proposalId] = message.result;
      }
      return next;
    }
    case "message": {
      if (!state.conversation) return state;
      const index = state.conversation.messages.findIndex((message) => message.id === action.message.id);
      const messages = [...state.conversation.messages];
      if (index < 0) messages.push(action.message);
      else messages[index] = action.message;
      return { ...state, conversation: { ...state.conversation, messages },
        runs: action.message.run ? { ...state.runs, [action.message.run.id]: action.message.run } : state.runs,
        proposals: action.message.proposal ? { ...state.proposals, [action.message.proposal.id]: action.message.proposal } : state.proposals,
        results: action.message.result ? { ...state.results, [action.message.result.proposalId]: action.message.result } : state.results };
    }
    case "run": return { ...state, runs: { ...state.runs, [action.run.id]: action.run } };
    case "proposal": return { ...state, proposals: { ...state.proposals, [action.proposal.id]: action.proposal } };
    case "result": return { ...state, results: { ...state.results, [action.result.proposalId]: action.result } };
  }
}
