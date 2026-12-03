"""Turn a novel text file into a manga script and a NovelAI V5 prompt."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages"))

from generation_studio.novel_manga_v5 import main_convert

if __name__ == "__main__":
    raise SystemExit(main_convert())
