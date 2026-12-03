"""CLI wrapper for local prompt-corpus scanning."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for candidate in (REPO_ROOT, REPO_ROOT / "packages"):
    path = str(candidate)
    if path not in sys.path:
        sys.path.insert(0, path)

from generation_studio.prompt_corpus import main


if __name__ == "__main__":
    raise SystemExit(main())
