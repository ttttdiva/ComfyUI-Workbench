"""CLI for planning/applying a Variation V2 library import.

Dry-run is the default.  Applying requires ``--apply`` and a database-backed
store supplied by the embedding application; the standalone command never
falls back to filesystem or in-memory runtime resolution.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

# Executing ``python scripts/import_variation_library.py`` sets ``sys.path``
# to the scripts directory.  Add the repository root explicitly so the
# documented CLI works without relying on an editable install.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from generation_studio.variation_import import (
    VariationImportError,
    VariationImportStoreError,
    VariationLibraryImporter,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Import a Variation V2 component library")
    parser.add_argument("--root", required=True, type=Path, help="clean-room library root")
    parser.add_argument("--workspace-id", required=True)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--principal-id", required=True)
    parser.add_argument("--format", choices=("auto", "generic", "legacy-toml"), default="auto")
    parser.add_argument("--idempotency-key")
    parser.add_argument("--report-json", type=Path, help="write only the sanitized report JSON")
    parser.add_argument("--strict", action="store_true", help="fail on the first malformed source entry")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="plan only (default)")
    mode.add_argument("--apply", action="store_true", help="apply through an injected store")
    return parser


def _write_report(report: dict[str, Any], target: Path | None) -> None:
    encoded = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if target is None:
        print(encoded, end="")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(encoded, encoding="utf-8")


async def _run(args: argparse.Namespace) -> int:
    importer = VariationLibraryImporter(
        args.root,
        workspace_id=args.workspace_id,
        project_id=args.project_id,
        principal_id=args.principal_id,
        format=args.format,
        strict=args.strict,
        idempotency_key=args.idempotency_key,
    )
    plan = importer.plan()
    if args.apply:
        # A production command may be embedded with a store by calling the
        # library API.  The CLI intentionally refuses to invent one.
        raise VariationImportStoreError("--apply requires a database-backed store injection")
    report = importer.dry_run(plan)
    _write_report(report.to_dict(), args.report_json)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except (VariationImportError, VariationImportStoreError) as exc:
        print(f"variation import failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover - exercised by CLI smoke tests
    raise SystemExit(main())
