/** v1: host-owned durable history and execution; no database or provider dependency. */
export interface ContextRef {
  kind: string;
  id: string;
  revision?: string;
  checksum?: string;
  label?: string;
}
export interface ToolProposal {
  id: string;
  name: string;
  summary: string;
  status: "proposed" | "applying" | "applied" | "discarded" | "stale";
  context: ContextRef[];
}
export interface ToolResult {
  proposalId: string;
  status: "succeeded" | "failed" | "cancelled";
  text: string;
  outputs: ContextRef[];
}
export interface RunEvent {
  id: string;
  status: "queued" | "running" | "recovering" | "succeeded" | "failed" | "cancelled" | "stale";
  label?: string;
  outputs?: ContextRef[];
}
export interface Message {
  id: string;
  role: "user" | "assistant" | "tool" | "system";
  text: string;
  createdAt: string;
  context?: ContextRef[];
  proposal?: ToolProposal;
  result?: ToolResult;
  run?: RunEvent;
}
export interface Conversation {
  version: 1;
  id: string;
  sessionId: string;
  messages: Message[];
  context: ContextRef[];
  cursor?: string;
}
export type ConversationEvent =
  | { type: "snapshot"; conversation: Conversation }
  | { type: "message"; message: Message }
  | { type: "run"; run: RunEvent }
  | { type: "proposal"; proposal: ToolProposal }
  | { type: "result"; result: ToolResult };
export interface SendRequest {
  conversationId: string;
  sessionId: string;
  requestId: string;
  text: string;
  context: ContextRef[];
}
export interface TransportOptions {
  signal: AbortSignal;
  onEvent: (event: ConversationEvent) => void;
}
/** load/reconnect always replace the projection with host history. send must
 * resolve after durable acceptance/completion; stop cancels host work too.
 * Hosts may poll or stream events. Message deltas are deliberately optional. */
export interface ConversationTransport {
  load(conversationId: string, options: TransportOptions): Promise<Conversation>;
  send(request: SendRequest, options: TransportOptions): Promise<Conversation>;
  stop(request: SendRequest): Promise<void>;
  reconnect?(conversationId: string, cursor: string | undefined, options: TransportOptions): Promise<Conversation>;
  apply?(proposal: ToolProposal, options: TransportOptions): Promise<ToolResult>;
}
