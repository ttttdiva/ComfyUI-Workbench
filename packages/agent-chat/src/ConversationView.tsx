import { useEffect, useRef, type ReactNode } from "react";
import type { ContextRef, Message } from "./contracts.js";

export interface ConversationViewProps {
  messages: readonly Message[];
  pending?: string;
  emptyText?: string;
  labels?: { user: string; assistant: string; tool: string; system: string };
  renderMessage?: (message: Message) => ReactNode;
  renderContext?: (context: ContextRef) => ReactNode;
}
export function ConversationView({ messages, pending, emptyText = "Describe what you want to change in the selected work.", labels = { user: "You", assistant: "Assistant", tool: "Tool", system: "Studio" }, renderMessage, renderContext }: ConversationViewProps) {
  const log = useRef<HTMLDivElement>(null);
  const nearBottom = useRef(true);
  useEffect(() => {
    if (log.current && nearBottom.current) log.current.scrollTop = log.current.scrollHeight;
  }, [messages, pending]);
  return <div className="agent-chat-log" role="log" aria-label="Conversation history" aria-live="polite" aria-relevant="additions text" ref={log} onScroll={() => { const el = log.current; if (el) nearBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80; }}>
    {!messages.length && !pending && <p className="agent-chat-empty">{emptyText}</p>}
    {messages.map((message) => <article className={`agent-chat-message agent-chat-message-${message.role}`} key={message.id}>
      <strong>{labels[message.role]}</strong>
      {renderMessage ? renderMessage(message) : <p>{message.text}</p>}
      {renderContext && message.context?.map((context) => <div key={`${context.kind}:${context.id}`}>{renderContext(context)}</div>)}
    </article>)}
    {pending && <article className="agent-chat-message agent-chat-message-pending" aria-busy="true"><strong>{labels.assistant}</strong><p>{pending}</p></article>}
  </div>;
}
