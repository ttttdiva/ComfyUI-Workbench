import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ConversationView, chatReducer, initialChatState, type Conversation } from "@studio/agent-chat";

const conversation: Conversation = { version: 1, id: "conversation", sessionId: "session", context: [], messages: [{ id: "one", role: "user", text: "Keep the lighting", createdAt: "2026-10-10T00:00:00Z" }] };

describe("shared conversation projection", () => {
  it("reconciles reconnect snapshots and duplicate messages without a second transcript", () => {
    let state = chatReducer(initialChatState, { type: "snapshot", conversation });
    state = chatReducer(state, { type: "message", message: conversation.messages[0] });
    expect(state.conversation?.messages).toHaveLength(1);
    state = chatReducer(state, { type: "snapshot", conversation: { ...conversation, messages: [...conversation.messages, { id: "two", role: "assistant", text: "Lighting preserved", createdAt: "2026-10-10T00:01:00Z" }] } });
    expect(state.conversation?.messages.map((message) => message.id)).toEqual(["one", "two"]);
  });

  it("escapes provider text, announces sending, and supports app-owned rendering", () => {
    const renderer = vi.fn(() => <button onClick={() => undefined}>Open selected output</button>);
    const { rerender } = render(<ConversationView messages={[{ ...conversation.messages[0], text: "<script>secret()</script>" }]} pending="Preparing edit…" />);
    expect(screen.getByRole("log").querySelector("script")).toBeNull();
    expect(screen.getByRole("log")).toHaveTextContent("<script>secret()</script>");
    expect(screen.getByRole("log").querySelector('[aria-busy="true"]')).toBeTruthy();
    rerender(<ConversationView messages={conversation.messages} renderMessage={renderer} />);
    fireEvent.click(screen.getByRole("button", { name: "Open selected output" }));
    expect(renderer).toHaveBeenCalledWith(conversation.messages[0]);
  });

  it("preserves message order on stream replay and rebuilds tool/run indexes on reconnect", () => {
    const messages: Conversation["messages"] = [conversation.messages[0], { id: "two", role: "assistant", text: "Proposed", createdAt: "2026-10-10T00:01:00Z", proposal: { id: "edit", name: "edit", summary: "smile", status: "applied", context: [] }, run: { id: "run", status: "succeeded", outputs: [] } }, { id: "three", role: "tool", text: "Done", createdAt: "2026-10-10T00:02:00Z", result: { proposalId: "edit", status: "succeeded", text: "Done", outputs: [] } }];
    const original = { ...conversation, messages };
    let state = chatReducer(initialChatState, { type: "snapshot", conversation: original });
    expect(state.proposals.edit.status).toBe("applied");
    expect(state.runs.run.status).toBe("succeeded");
    expect(state.results.edit.status).toBe("succeeded");
    state = chatReducer(state, { type: "message", message: { ...messages[0], text: "Updated stream" } });
    expect(state.conversation?.messages.map((message) => message.id)).toEqual(["one", "two", "three"]);
    const restored = chatReducer(state, { type: "snapshot", conversation: state.conversation! });
    expect(restored.runs).toEqual(state.runs);
    expect(restored.proposals).toEqual(state.proposals);
    expect(restored.results).toEqual(state.results);
  });
});
