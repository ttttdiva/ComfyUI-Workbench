"""共有ディレクトリの検証済みWD bundleを既存の外部manifestへ登録する。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages"))
from generation_studio.reference_tagging import _sha256_file
from generation_studio.wd_tagger import (
    WD_FILES,
    WD_HASHES,
    WD_REPOSITORY,
    WD_REVISION,
    default_wd_manifest_path,
    load_wd_labels,
    validate_wd_config,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="共有済みWDモデルをhash検証してmanifestを作成します。重みの取得や複製は行いません。"
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path(r"E:\AI\models\Cold_E\taggers\wd-eva02-tagger-2026-canary"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=default_wd_manifest_path(Path(__file__).resolve().parents[1]),
    )
    args = parser.parse_args()
    try:
        bundle = args.bundle.resolve(strict=True)
        validate_wd_config(bundle)
        load_wd_labels(bundle / "selected_tags.csv")
        files = {}
        for name in WD_FILES:
            path = bundle / name
            digest = _sha256_file(path)
            if digest != WD_HASHES[name]:
                raise ValueError(f"hash mismatch: {name}")
            files[name] = {"size": path.stat().st_size, "sha256": digest}
        payload = {
            "repository": WD_REPOSITORY,
            "revision": WD_REVISION,
            "bundlePath": str(bundle),
            "files": files,
        }
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"WD登録失敗: {exc}", file=sys.stderr)
        return 1
    print(f"WD manifestを作成しました: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
