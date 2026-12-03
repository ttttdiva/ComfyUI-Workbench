import type { Conversation, Message } from "@studio/agent-chat";
import type { AssistantArtifact, AssistantSessionWithTurns } from "../api";
import { scrubCanvasDisplayText } from "../canvas/semanticDisplay";

/** 永続AssistantTurnを表示用に投影する。JSON/opaque lineageは本文に出さない。 */
export function assistantConversation(session: AssistantSessionWithTurns, artifact: AssistantArtifact): Conversation {
  const messages: Message[] = session.turns.map((turn) => {
    let text = turn.content;
    if (turn.role === "assistant") {
      try {
        const body = JSON.parse(text) as Record<string, unknown>;
        const changed = turn.changedFields.length ? turn.changedFields : Array.isArray(body.changed_fields) ? body.changed_fields.filter((field): field is string => typeof field === "string") : [];
        const preserved = turn.preservedFields;
        text = `${changed.length ? `Updated ${changed.map((field) => field.replace(/_/g, " ")).join(", ")}.` : "Creative edit prepared."}${preserved.length ? ` Kept ${preserved.map((field) => field.replace(/_/g, " ")).join(", ")}.` : ""}`;
      } catch { /* 旧text turnもescape済み表示へ */ }
    }
    return { id: turn.turnId, role: turn.role, text: scrubCanvasDisplayText(text), createdAt: turn.createdAt };
  });
  return { version: 1, id: artifact.artifactId, sessionId: session.sessionId, messages, context: [{ kind: artifact.media, id: artifact.artifactId, revision: artifact.currentRevisionId, checksum: artifact.currentRevisionChecksum }] };
}
