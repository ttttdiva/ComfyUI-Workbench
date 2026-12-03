# ComfyUI Workbench / Generation Studio

A Windows-oriented, responsive workspace for managing local ComfyUI image and video generation, prompt libraries, reference assets, presets, generation queues, and output history. The web application is shared between desktop and mobile browsers.

## 主な機能

- 画像・動画生成、モデル・LoRA・参照画像・Presetの管理
- 画像生成用のキャラクターと衣装の独立したサムネイルカタログ、ドラッグ＆ドロップによる素材登録
- MOSS-Image / SnapRef Moss PRE1を利用したキャラクター参照と着せ替え。衣装画像はタグ抽出と表示に使い、衣装条件はテキストで渡します。
- Canvas、Prompt Library、Queue、History、Gallery、Project単位の素材管理
- React / TypeScript / Vite、Python / FastAPI、PostgreSQL、ComfyUI

## Windows setup

1. Install the local prerequisites: Python 3.13+, uv, Node.js, pnpm, PowerShell, and PostgreSQL 16. Prepare a compatible ComfyUI installation and any model weights / custom nodes required by the workflows you intend to use.
2. Copy `.env.example` to `.env` and configure only the providers you intend to use. Set `GENERATION_STUDIO_COMFY_ROOT` (or `COMFYUI_PORTABLE_ROOT`) to your own ComfyUI directory. Configure your own storage paths and model locations; never commit credentials.
3. Run `setup.bat` from the repository root, then `run.bat`. Stop the owned services with `stop.bat`.
4. The normal direct entry is the local/LAN HTTPS endpoint on port 6013; it does not require sign-in. **Do not expose this port to the internet.** The authenticated entry is on port 6003; configure your own authentication and TLS before external access. Trust your own local Caddy CA on client devices.

Optional model integrations require independently obtained, compatible models and custom nodes. This repository does not distribute model weights or a ComfyUI portable installation.

## SnapRef Moss PRE1

Obtain the upstream node and weights from [SnapRef-Moss-PRE1](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-PRE1/tree/0ab7cee434c3171cbd3378e60496f159d30610af). Use a compatible ComfyUI version. The bundled upstream workflows are from that fixed revision, with their Apache-2.0 license in `docs/licenses/SnapRef-Moss-PRE1.txt`.

Select **MOSS-Image Base BF16 · SnapRef Moss PRE1** in Image Create and open the wardrobe tool in Prompt Tools. Select or register a character and an outfit separately; add the desired scene and generate. Non-transparent reference images may retain their background. Outfit cut and pattern fidelity are not guaranteed.

## Development

```powershell
pnpm install --frozen-lockfile
pnpm typecheck
pnpm build
```

The public repository is a source snapshot, not a full mirror of private development history or a packaged release. See [PUBLICATION.md](PUBLICATION.md) for scope and limitations.
