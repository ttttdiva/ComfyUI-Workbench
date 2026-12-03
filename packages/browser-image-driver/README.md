# Browser image driver

Gemini Nano Banana Web／ChatGPT Webを、ログイン済みブラウザの公開CUA操作で利用する固定ドライバー。Python workerが専用MCPセッションへ`driver.js`を読み込み、画像を受領してStudioのAsset／Outputへ保存する。API版とは別の実行経路であり、ブラウザ実行の失敗時にAPIへ自動切替しない。

## 実受入範囲（2026-09-07）

| 対象 | runtime QAの結果 |
| --- | --- |
| Gemini通常生成 | Studio Runから生成・画像受領・Asset／Output保存まで成功。1024×1024、Asset `ast_VqpmkhN73KVuAp8C_MOon7DW`、Output `outv_TfSdLZvw3ANU2en1jeB33cTQ`。 |
| Gemini Canvas画像編集 | Canvasからsource画像を添付して編集生成に成功。Output `outv_kyZZULI_BvKJ3Lb68gYbrYRd`。親画像を維持し、再読み込み後も子出力がreadyであることを確認。 |
| ChatGPT | 了解dialogを繰り返し閉じ、送信1回・実生成・通常CUAで1254×1254原PNG取得を確認。独立MCPではpageAssets.bundleのmkdirがEPERMとなり、Studio自動保存・参照画像編集の受入は未完了。 |

製品全体の状況、Runの詳細、受入証拠の正本は[Master Plan](../../docs/GENERATION_STUDIO_MASTER_PLAN.md)。このREADMEは現在のドライバー契約と検証範囲を記録する。

## 実行契約

初回は単独の`await cua.getState()`で公開API documentationを取得する。その後、固定ソースを読み込み、入力はJSONデータとしてメソッドへ渡す。プロンプトをコードとして評価しない。通常のmarker envelopeはPython transportが付与する。

- `prepare({provider, browserId, runId, outputDir, sourcePaths})`: `gemini`／`chatgpt`の専用タブを作成。入力・出力指定の絶対パスを検証する。transportがさらにjob境界と許可済み入力を検証する。
- `submit({prompt})`: 1回だけ送信。送信後の通信状態が不明でも自動再送しない。
- `poll()`: `running`／`complete`／`failed`を返す。生成ラベルだけでは完了にしない。
- `download()`: 公開の画像コピーUIからPNGを取得し、正式MCP ImageContent 1件と小さなreceiptを返す。ブラウザ側のファイル書き込みは行わない。
- `cancel()`／`cleanup()`: 専用タブの実行停止と閉鎖。
- `diagnose()`: スクリーンショットのImageContentと安全なAPI・失敗段階情報を返す。全文DOMや会話履歴は保存しない。

### 画像の受け渡し

PNGは`nodeRepl.emitImage({bytes, mimeType:'image/png'})`で返す。テキストmarkerには以下のreceiptだけを含める。

```text
state: downloaded
mimeType: image/png
acquisition: clipboard-image または generated-image
width, height, sha256, byteLength
```

Python workerは受領byte列のSHA-256、長さ、画像形式、寸法を検証して保存する。画像データをtext markerやログへ出さない。PNG上限は16MiB。Buffer変換前のbase64長と変換後の実byte数を確認する。

コピー前にRun固有sentinelを書き込み、以前のクリップボード内容は読まない。PNG署名とIHDR寸法が対象生成画像の自然寸法と一致する場合だけ採用する。取得方式は`clipboard-image`であり、サイトのフルサイズダウンロードと同一視しない。

## UIの準備・完了判定

Geminiではcomposerの可視化を待ち、画像chipが既に選択されていればToolsを再操作しない。画像モードは実観測した`menuitemcheckbox`で選ぶ。短期のtimeout／no_matches時はDOMを再取得して最大3回確認する。選択clickが不明な場合はchipとメニューを再確認し、未選択かつメニュー可視の場合だけ1回再試行する。

生成画像は「（AI 生成）」suffixを照合する。pollと画像click直前に`complete`、自然寸法（両辺256以上）、可視性を確認し、placeholderは`running`とする。画像click後は`running / image-dialog`を返し、後続downloadでライトボックス内の可視Copyを操作する。timeoutした画像click／Copyは再送しない。locatorの短期読み取り失敗は最大12回、ダイアログ／コピー待ちは最大120回とする。

ChatGPTはmain内の生成画像ラベル、自然寸法、可視性とuser画像の除外で対象を特定する。生成画像の「この画像を共有する」をEnterで開き、共有dialog内でもcurrentSrcと寸法を照合する。公開pageAssetsの一意な画像assetだけをbundleし、返されたartifactだけを読み込む。共有リンクの送信はしない。通常CUAでは取得できたが、独立MCPではbundle内部の一時フォルダ作成がEPERMとなるため、Studioでの自動取得はまだ受入できていない。

## 診断と証拠

失敗情報は`failure: {subphase, category, errorName, errorCode}`。固定subphaseにはcomposer_ready、image_mode_visible、image_mode_select、clipboard_read、buffer_import、buffer_decode、png_signature、png_dimensions、image_emit等を使う。categoryはtimeout／no_matches／strict_mode／intercepted／unsupported_api／unclassified。例外本文、stack、パス、クリップボード本文は返さない。エラー名・codeも許可リストで制限する。

過去のブラウザ側fs書き込みは外部MCPでEPERMとなったため廃止済み。現在の保存境界は正式ImageContent→Python workerである。画像API、private endpoint、cookie／profile読出し、一般Downloads走査、スクリーンショットによる画像代用は使わない。

補助検証と詳細な試行記録は`.runtime/browser-image-qa/driver/`に保存する。QA専用スクリプトも`.runtime`内で管理し、製品ソースに含めない。

- `external-copy-16723a02d13d4897a39458b62d76a262/`: 外部MCPで522,088 bytes／1024×559のPNGを受領。元PNGと受領PNGのSHA-256一致、worker保存、目視確認済み。
- `external-copy-7a0f6dcda6b7482aa45383a240005b3e/`、`external-copy-a99d180064974abf847b31bc3d0dacf2/`、`external-copy-278ad424fa5f4b9c974dd119dfd9f53a/`: 固定driverのprepare→ready→cleanupが3回連続成功。同じ実ロードsource SHA-256をreceiptへ記録。

これらの保存のみ・prepareのみの検証は補助証拠。Studio通常生成とCanvas編集の実受入結果は冒頭の表とMaster Planを参照する。

## ChatGPTのdialogと再開

可視dialogのheading「リクエストが多すぎます」とbutton「了解」を完全一致で特定し、Enterで閉じる。本文に同じ文字列があるだけでは失敗扱いしない。dismiss回数上限・専用backoffは設けず、同sessionでprepare、送信後の観測、画像取得へ戻る。Send試行後はユーザーメッセージの一致を観測するだけで、同promptを再送しない。通常Run期限とcancelは維持する。「回答を停止」も生成中判定・対象cancelに含める。

復帰証拠は `.runtime/browser-image-qa/chatgpt-resume/checkpoint.json` と同ディレクトリのPNG。旧unknown Runの書換えや再送はしていない。MCPのartifact権限問題と、通常操作で解除できるdialogを混同しない。
