#!/usr/bin/env python
"""取得済み tags.gallery JSON を Tag Dictionary の import API に送る。"""

from __future__ import annotations

import argparse
import json
import ssl
import sys
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages"))

from generation_studio.tag_dictionary import MAX_IMPORT_BYTES, MAX_IMPORT_ROWS, normalize_tag_name  # noqa: E402
from generation_studio.tag_sources.tags_gallery import convert_tags_gallery  # noqa: E402


def chunks(entries: list[dict]) -> list[str]:
    """各 content が API の行数・UTF-8 バイト数の上限内となるよう分割する。"""
    result = []
    rows = []
    size = 2  # []
    for entry in entries:
        row = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
        row_size = len(row.encode("utf-8"))
        if row_size + 2 > MAX_IMPORT_BYTES:
            raise ValueError("1 行のサイズが import の上限を超えています")
        if rows and (len(rows) >= MAX_IMPORT_ROWS or size + 1 + row_size > MAX_IMPORT_BYTES):
            result.append("[" + ",".join(rows) + "]")
            rows = []
            size = 2
        size += row_size + (1 if rows else 0)
        rows.append(row)
    if rows:
        result.append("[" + ",".join(rows) + "]")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_path", type=Path, help="取得済み tags.gallery JSON")
    parser.add_argument("--api-base-url", default="https://127.0.0.1:6013", help="API のベース URL")
    parser.add_argument("--insecure", action="store_true", help="TLS 証明書検証を無効化する")
    parser.add_argument("--dry-run", action="store_true", help="API を呼ばず入力内の重複統計を表示する")
    args = parser.parse_args(argv)
    try:
        payload = json.loads(args.json_path.read_text(encoding="utf-8-sig"))
        entries = convert_tags_gallery(payload)
        batches = chunks(entries)
        if args.dry_run:
            counts = Counter(entry["name"] for entry in entries)
            names = set(counts)
            alias_links = sum(1 for entry in entries for alias in entry["aliases"] if normalize_tag_name(alias) in names and normalize_tag_name(alias) != entry["name"])
            print(json.dumps({"entries": len(entries), "unique_names": len(counts), "duplicate_rows": len(entries) - len(counts), "alias_name_matches": alias_links, "chunks": len(batches)}, ensure_ascii=False))
            return 0
        totals = {"imported": 0, "merged": 0, "alias_merged": 0, "skipped": 0, "errors": []}
        context = ssl._create_unverified_context() if args.insecure else None
        for batch in batches:
            body = json.dumps({"format": "json", "content": batch}, ensure_ascii=False).encode("utf-8")
            request = Request(args.api_base_url.rstrip("/") + "/api/v1/tag-dictionary/import", data=body, headers={"Content-Type": "application/json"}, method="POST")
            with urlopen(request, context=context) as response:
                result = json.load(response)
            for key in ("imported", "merged", "alias_merged", "skipped"):
                totals[key] += result.get(key, 0)
            totals["errors"].extend(result.get("errors", []))
        print(json.dumps(totals, ensure_ascii=False))
        return 1 if totals["skipped"] or totals["errors"] else 0
    except (ValueError, OSError) as exc:
        print(f"取込に失敗しました: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


