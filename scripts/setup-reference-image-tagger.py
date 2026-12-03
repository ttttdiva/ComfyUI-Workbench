from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "packages"))

from generation_studio.reference_tagger_provision import (
    ProvisioningError,
    provision_reference_tagger,
)
from generation_studio.reference_tagging import MODEL_LICENSE_URL


def main() -> int:
    parser = argparse.ArgumentParser(
        description=("公式Hugging Faceキャッシュから選定済みCL Tagger v2 v2_01aを登録します。"),
        epilog=(
            f"実行前に公式ライセンスを確認してください: {MODEL_LICENSE_URL}\n"
            "v2_01aは暫定版のため、毎回公式mainの最新revisionを取得します。"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="公式リポジトリから許可済みHFキャッシュへ取得します（約2.2 GBの重みを含みます）。",
    )
    parser.add_argument(
        "--accept-license",
        action="store_true",
        help="現在の公式CL Tagger v2 Model License v1.0を確認して同意したことを明示します。",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="既存のHugging Face Hub cacheを使う場合のcache root。省略時はHF標準設定を使います。",
    )
    args = parser.parse_args()
    if not args.download:
        parser.error(
            "取得を明示する --download が必要です。既存キャッシュの再利用時もこの指定を使います。"
        )
    if not args.accept_license:
        parser.error(
            "公式ライセンスを確認し、同意した場合だけ --accept-license を指定してください。"
        )
    try:
        result = provision_reference_tagger(
            REPOSITORY_ROOT,
            accept_license=args.accept_license,
            cache_dir=args.cache_dir,
        )
    except ProvisioningError as exc:
        print(f"CL Tagger登録失敗: {exc}", file=sys.stderr)
        return 2
    print(
        "CL Tagger v2 v2_01aを登録しました。"
        f" revision={result['revision']} SHA/size検証={result['filesVerified']}件 PASS"
    )
    print("モデル本体はHugging Face公式cache上にあり、73へコピー・Git追跡していません。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
