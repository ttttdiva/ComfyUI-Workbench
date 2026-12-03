"""Adopt one NovelAI V5 page candidate as page-NN.png."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages"))

from generation_studio.novel_manga_v5 import main_adopt

if __name__ == "__main__":
    raise SystemExit(main_adopt())
