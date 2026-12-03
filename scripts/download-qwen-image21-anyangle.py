"""QI 2.1 AnyAngle LoRAアダプターを取得する。既定はmetadata確認のみ、--downloadで取得・検証。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ADAPTER_REPOSITORY = "lilylilith/QI_2.1_AnyAngle"
ADAPTER_REVISION = "e42ac7827e2cad7ce22dc099109ae29681239eba"
ADAPTER_FILENAME = "QI2.1_AnyAngle.safetensors"
ADAPTER_SIZE = 119590312
ADAPTER_SHA256 = "e4d7a0d44a45ed62daabd0f2484a1a59046618a4c47e76b1eab5e386a7a35d8a"
ADAPTER_LICENSE = "apache-2.0"

DEFAULT_ADAPTER_DIR = (
    Path("D:/AI/models/Hot/image/Qwen-Image-2.1/adapters/QI_2.1_AnyAngle")
    / ADAPTER_REVISION
)

METADATA_URL = (
    f"https://huggingface.co/api/models/{ADAPTER_REPOSITORY}"
    f"/revision/{ADAPTER_REVISION}?blobs=true"
)


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)


def verify_metadata() -> dict:
    with urllib.request.urlopen(METADATA_URL, timeout=30) as response:
        metadata = json.load(response)
    if metadata.get("sha") != ADAPTER_REVISION:
        raise RuntimeError("Hugging Faceのrevisionが固定値と一致しません。")
    siblings = metadata.get("siblings") or []
    entry = next(
        (item for item in siblings if item.get("rfilename") == ADAPTER_FILENAME),
        None,
    )
    if entry is None:
        raise RuntimeError("固定ファイル名がsiblingsにありません。")
    name = entry["rfilename"]
    if "/" in name or "\\" in name or ".." in Path(name).parts or Path(name).is_absolute():
        raise RuntimeError("ファイル名が不正です（path traversalを拒否）。")
    size = entry.get("size")
    sha256 = (entry.get("lfs") or {}).get("sha256")
    if size != ADAPTER_SIZE:
        raise RuntimeError("metadataのsizeが固定値と一致しません。")
    if sha256 != ADAPTER_SHA256:
        raise RuntimeError("metadataのlfs.sha256が固定値と一致しません。")
    return entry


def download_adapter(adapter_dir: Path) -> None:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    target = adapter_dir / ADAPTER_FILENAME
    if target.exists():
        actual_size = target.stat().st_size
        actual_sha = digest(target)
        if actual_size != ADAPTER_SIZE or actual_sha != ADAPTER_SHA256:
            raise RuntimeError(
                "既存ファイルが固定値と一致しないため上書きしません: " + ADAPTER_FILENAME
            )
        print("既存ファイルは検証済みです: " + ADAPTER_FILENAME, flush=True)
    else:
        partial = target.with_name(target.name + ".partial")
        if partial.exists():
            prefix = partial.stat().st_size
            if prefix > ADAPTER_SIZE:
                raise RuntimeError("既存の取得途中ファイルが不正です: " + ADAPTER_FILENAME)
            print(
                f"途中ファイルから再開します: {ADAPTER_FILENAME} ({prefix} / {ADAPTER_SIZE} bytes)",
                flush=True,
            )
        else:
            prefix = 0
            print("取得を開始します: " + ADAPTER_FILENAME, flush=True)

        url = (
            f"https://huggingface.co/{ADAPTER_REPOSITORY}"
            f"/resolve/{ADAPTER_REVISION}/{ADAPTER_FILENAME}"
        )
        request = urllib.request.Request(url)
        if prefix > 0:
            request.add_header("Range", f"bytes={prefix}-")
        with urllib.request.urlopen(request, timeout=120) as response:
            if prefix > 0:
                if response.status != 206:
                    raise RuntimeError("HTTP Rangeの再開応答が不正です。")
            mode = "ab" if prefix > 0 else "wb"
            with partial.open(mode) as handle:
                while block := response.read(8 * 1024**2):
                    handle.write(block)

        if partial.stat().st_size != ADAPTER_SIZE:
            raise RuntimeError("取得サイズが固定値と一致しません。完了扱いしません。")
        actual_sha = digest(partial)
        if actual_sha != ADAPTER_SHA256:
            raise RuntimeError("取得SHA-256が固定値と一致しません。完了扱いしません。")
        partial.replace(target)
        print("SHA-256検証完了: " + ADAPTER_FILENAME, flush=True)

    receipt = {
        "kind": "qwen_image21_lora",
        "repository": ADAPTER_REPOSITORY,
        "revision": ADAPTER_REVISION,
        "filename": ADAPTER_FILENAME,
        "size": ADAPTER_SIZE,
        "sha256": ADAPTER_SHA256,
        "license": ADAPTER_LICENSE,
        "verified": True,
    }
    atomic_write_text(
        adapter_dir / "studio-adapter-receipt.json",
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n",
    )
    print("アダプターの取得・検証が完了しました。", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=DEFAULT_ADAPTER_DIR,
        help="アダプター保存先ディレクトリ",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="指定時のみアダプターを取得する",
    )
    args = parser.parse_args()

    print(
        f"repository={ADAPTER_REPOSITORY} revision={ADAPTER_REVISION} "
        f"filename={ADAPTER_FILENAME}",
        flush=True,
    )
    verify_metadata()
    print(
        f"metadata照合成功: size={ADAPTER_SIZE} sha256={ADAPTER_SHA256} "
        f"license={ADAPTER_LICENSE}",
        flush=True,
    )
    if not args.download:
        print("取得する場合は --download を指定してください。")
        return
    download_adapter(args.adapter_dir)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
