"""Anima参照の外部runtime診断CLI。StudioのPython環境で実行する。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages"))
from generation_studio.anima_reference_runtime import main

if __name__ == "__main__":
    raise SystemExit(main())
