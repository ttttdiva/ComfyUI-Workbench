"""Send a NovelAI V5 manga prompt markdown to the official image API.

Does not open or automate the NovelAI website. A real persistent token is
read from the environment or a gitignored env file. ``--dry-run`` needs no token.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages"))

from generation_studio.novel_manga_v5 import main_generate

if __name__ == "__main__":
    raise SystemExit(main_generate())
