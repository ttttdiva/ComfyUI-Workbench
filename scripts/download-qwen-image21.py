"""公式の固定revisionを取得する。既定は確認のみ、--downloadで取得・SHA-256検証。"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPOSITORY = "Qwen/Qwen-Image-2.1"
REVISION = "b3179ad355be050328e483a9dfdd9e60cd62adfa"
CHUNK = 256 * 1024**2


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch_chunk(task: tuple[str, Path, int, int, int]) -> None:
    url, target, start, end, size = task
    for attempt in range(4):
        offset = target.stat().st_size if target.exists() else 0
        if offset == end - start + 1:
            return
        if offset > end - start + 1:
            raise RuntimeError("取得断片のサイズが不正です。")
        try:
            request = urllib.request.Request(
                url, headers={"Range": f"bytes={start + offset}-{end}"}
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range")
                    != f"bytes {start + offset}-{end}/{size}"
                ):
                    raise RuntimeError("HTTP Rangeの応答が一致しません。")
                with target.open("ab") as handle:
                    while block := response.read(8 * 1024**2):
                        handle.write(block)
            if target.stat().st_size != end - start + 1:
                raise RuntimeError("取得断片のサイズが一致しません。")
            print("取得済み: " + target.parent.name + "/" + target.name, flush=True)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", type=Path, default=Path("D:/AI/models/Hot/image/Qwen-Image-2.1") / REVISION
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=12)
    args = parser.parse_args()
    with urllib.request.urlopen(
        f"https://huggingface.co/api/models/{REPOSITORY}/revision/{REVISION}?blobs=true", timeout=30
    ) as response:
        metadata = json.load(response)
    if metadata["sha"] != REVISION:
        raise RuntimeError("公式revisionが一致しません。")
    entries = metadata["siblings"]
    print(
        f"{REPOSITORY} @ {REVISION}: {sum(entry['size'] for entry in entries) / 1024**3:.2f} GiB",
        flush=True,
    )
    print(
        "Qwen Research License: 研究・評価目的の非商用利用。商用には別途ライセンスが必要です。",
        flush=True,
    )
    if not args.download:
        print("取得する場合は --download を指定してください。")
        return
    root = args.model_dir
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 70 * 1024**3:
        raise RuntimeError("検証・一時断片用に70GiB以上の空き容量が必要です。")
    plans, tasks = [], []
    for entry in entries:
        name, size = entry["rfilename"], entry["size"]
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise RuntimeError("公式ファイル一覧のパスが不正です。")
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = entry.get("lfs", {}).get("sha256")
        if target.exists():
            if target.stat().st_size != size or (expected and digest(target) != expected):
                raise RuntimeError("既存ファイルを上書きしません: " + name)
            continue
        partial = target.with_name(target.name + ".partial")
        prefix = partial.stat().st_size if partial.exists() else 0
        if prefix > size:
            raise RuntimeError("既存の取得途中ファイルが不正です: " + name)
        url = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{name}"
        if size < CHUNK:
            with urllib.request.urlopen(url, timeout=120) as response:
                data = response.read(size + 1)
            if len(data) != size or (expected and hashlib.sha256(data).hexdigest() != expected):
                raise RuntimeError("公式小ファイルの照合に失敗しました。")
            partial.write_bytes(data)
            partial.rename(target)
            continue
        segments = target.with_name(target.name + ".segments")
        segments.mkdir(exist_ok=True)
        plan_path = segments / "plan.json"
        plan = {"prefix": prefix, "size": size}
        if plan_path.exists() and json.loads(plan_path.read_text("utf-8")) != plan:
            raise RuntimeError("前回の取得計画と一致しません。")
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        parts = []
        for start in range(prefix, size, CHUNK):
            end = min(start + CHUNK, size) - 1
            part = segments / f"{start:012d}.part"
            parts.append(part)
            tasks.append((url, part, start, end, size))
        plans.append((entry, target, partial, parts, segments))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(fetch_chunk, tasks))
    for entry, target, partial, parts, segments in plans:
        assembled = target.with_name(target.name + ".assembled")
        with assembled.open("wb") as output:
            if partial.exists():
                with partial.open("rb") as source:
                    shutil.copyfileobj(source, output, 8 * 1024**2)
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, output, 8 * 1024**2)
        if assembled.stat().st_size != entry["size"] or digest(assembled) != entry["lfs"]["sha256"]:
            raise RuntimeError("公式SHA-256と一致しません: " + entry["rfilename"])
        assembled.rename(target)
        partial.unlink(missing_ok=True)
        shutil.rmtree(segments)
        print("SHA-256検証完了: " + entry["rfilename"], flush=True)
    receipt = {
        "repository": REPOSITORY,
        "revision": REVISION,
        "verified": True,
        "files": [
            {"path": e["rfilename"], "size": e["size"], "sha256": digest(root / e["rfilename"])}
            for e in entries
        ],
    }
    (root / "studio-model-receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("全モデルファイルの取得・検証が完了しました。", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
