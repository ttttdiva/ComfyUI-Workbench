# @studio/agent-chat 0.1.0

73/41のcloneやbackendを要求しない、React 18.3/19向けの小さな会話表示・headless状態・transport契約。履歴、session、provider、tool適用、Runは導入アプリが所有する。二重DB・ジョブキュー・localStorage履歴は作らない。

export: `ConversationView`, `chatReducer`, `initialChatState` と `Conversation`, `Message`, `ContextRef`, `ToolProposal`, `ToolResult`, `RunEvent`, `ConversationEvent`, `SendRequest`, `TransportOptions`, `ConversationTransport`, `ChatState`, `ChatAction`, `ConversationViewProps`。

Conversationは `version: 1`、id/sessionId/messages/context/cursor。Messageはuser/assistant/tool/systemのtext、hostの永続idと時刻、任意のcontext/proposal/result/run。ContextRefはkind/id/revision/checksum/labelでbytes・URL・秘密値を含めない。ToolProposalは対象revision参照とproposed/applying/applied/discarded/stale、ToolResultは成功/失敗/停止とoutput参照。RunEventは既存jobの投影のみ。

hostは `load(id, options)`、`send(request, options)`、`stop(request)` を実装する。任意の `reconnect(id, cursor, options)`、`apply(proposal, options)` も交換可能。optionsはAbortSignalとonEvent。イベントはsnapshot/message/run/proposal/result。load/reconnectのsnapshotはhost履歴を正本として置き換える。送信停止はAbortだけでなくhost jobも停止し、host adapterが選択変更時のepoch/CASを守る。token streamingを要求しない。schemaは `contract.schema.json`。

UIはtextをReactでescapeし、markdown/HTMLを実行しない。renderMessage/renderContextとCSS変数でアプリの専門編集UIや成果物導線を注入する。stylesheetは任意。

`pnpm --filter @studio/agent-chat build`、package directoryで `pnpm pack --pack-destination ../../.local/agent-chat-release`。生成tarballを各アプリの配布物に同梱できる。公開npmへのpublishは不要。固定0.1.0配布物とsource commit/checksumで導入する。distは再現ビルドし、Gitへ追跡しない。
