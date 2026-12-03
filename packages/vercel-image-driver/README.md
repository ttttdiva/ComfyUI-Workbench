# Vercel AI Gateway 画像 driver

このpackageは、workerが生成した1リクエストをNode child processへ渡す薄い
stdio transport adapterです。Vercel AI SDKのglobal providerへ、worker設定から
受け取ったAI Gateway `creator/model`文字列をそのまま渡します。provider packageへ
直接接続したり、filesystem path・URL・Run/DB/CAS/scope情報を受け取ったりしません。

## wire protocol

stdinには1つのJSON objectだけを渡します。

```json
{
  "model": "creator/model",
  "prompt": "a scene",
  "images": [{"base64": "...", "mime": "image/png"}],
  "aspectRatio": "16:9",
  "timeout": 120000
}
```

`images`は省略可能で、0〜3個のcanonical base64画像（1個あたり8 MiB、合計16
MiB以下）です。`aspectRatio`と`timeout`も省略できます。modelに既定値はなく、
worker設定が必ず指定します。

成功時はstdoutへ1行だけ次を出力します。

```json
{"ok":true,"image":{"base64":"...","mime":"image/png"},"model":"creator/model","usage":{"imagesGenerated":1}}
```

失敗時は同じく1行のsafe errorを出力し、終了コード1になります。providerのraw
response、headers、metadata、credentialは出力しません。`AI_GATEWAY_API_KEY`は
child processの環境変数からAI SDKが読むため、wireへは決して含めません。

```powershell
Get-Content request.json | node packages/vercel-image-driver/dist/cli.js
```
