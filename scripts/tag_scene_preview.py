"""tag-scene-jsonl のpreview CLI。既定はdry-run(stdoutへ出力のみ)。

例: python scripts/tag_scene_preview.py --profile profile.json --input rows.jsonl --seed 1 --count 3
入力 `-` または省略でstdin。--write は --output と併用し、既存ファイルは上書きしない。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for candidate in (REPO_ROOT, REPO_ROOT / "packages"):
    path = str(candidate)
    if path not in sys.path:
        sys.path.insert(0, path)

from generation_studio.tag_scene_import import (
    MAX_INPUT_BYTES,
    MAX_PROFILE_BYTES,
    TagSceneError,
    build_preview,
    parse_profile,
    parse_rows,
    preview_jsonl,
    read_limited,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--input", default="-")
    parser.add_argument("--require", action="append", default=[], metavar="TAG")
    parser.add_argument("--exclude", action="append", default=[], metavar="TAG")
    parser.add_argument("--rating", action="append", default=[], choices=["g", "s", "q", "e"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--mode", choices=["oc_override", "cosplay"], default="oc_override")
    parser.add_argument("--write", action="store_true", help="--output へ書き出す(既定はdry-run)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.write and args.output is None:
            raise TagSceneError("--write requires --output")
        with args.profile.open("rb") as handle:
            profile = parse_profile(read_limited(handle, MAX_PROFILE_BYTES, "profile"))
        if args.input == "-":
            raw = read_limited(sys.stdin.buffer, MAX_INPUT_BYTES, "input")
        else:
            with open(args.input, "rb") as handle:
                raw = read_limited(handle, MAX_INPUT_BYTES, "input")
        text = preview_jsonl(
            build_preview(
                parse_rows(raw),
                profile,
                required_tags=args.require,
                exclude_tags=args.exclude,
                ratings=args.rating,
                seed=args.seed,
                count=args.count,
                mode=args.mode,
            )
        )
        if args.write:
            with args.output.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
        else:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stdout.write(text)
    except (TagSceneError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
