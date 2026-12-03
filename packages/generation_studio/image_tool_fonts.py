"""Server-owned font registry for Image Tools text overlays.

Browsers select a stable ``font_id``; font files are resolved on the server
from the operating system font directories and never cross the HTTP contract.
A font whose file is missing is reported as unavailable instead of silently
rendering with a different face.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import sys
from typing import Any

from PIL import ImageFont


@dataclass(frozen=True)
class ImageToolFont:
    font_id: str
    label: str
    candidates: tuple[str, ...]
    japanese: bool = False


_FONTS = (
    ImageToolFont("default", "Default sans (built-in)", ()),
    ImageToolFont("sans_jp", "Sans JP (Noto / Yu Gothic / Meiryo)", ("NotoSansJP-VF.ttf", "NotoSansCJK-Regular.ttc", "YuGothM.ttc", "meiryo.ttc", "msgothic.ttc"), True),
    ImageToolFont("sans_jp_bold", "Sans JP Bold", ("YuGothB.ttc", "meiryob.ttc", "BIZ-UDGothicB.ttc", "NotoSansCJK-Bold.ttc"), True),
    ImageToolFont("serif_jp", "Serif JP (Noto / Yu Mincho)", ("NotoSerifJP-VF.ttf", "yumin.ttf", "BIZ-UDMinchoM.ttc", "NotoSerifCJK-Regular.ttc"), True),
    ImageToolFont("sans", "Sans (Arial / DejaVu)", ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf")),
    ImageToolFont("sans_bold", "Sans Bold", ("arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf")),
    ImageToolFont("impact", "Impact", ("impact.ttf",)),
    ImageToolFont("comic", "Comic", ("comic.ttf", "comicbd.ttf")),
)


def _font_dirs() -> list[Path]:
    dirs: list[Path] = []
    if sys.platform == "win32":
        windir = os.environ.get("WINDIR") or os.environ.get("SYSTEMROOT") or "C:\\Windows"
        dirs.append(Path(windir) / "Fonts")
        local = os.environ.get("LOCALAPPDATA")
        if local:
            dirs.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
    else:
        dirs.extend(Path(p) for p in ("/usr/share/fonts", "/usr/local/share/fonts", "/System/Library/Fonts", "/Library/Fonts"))
        dirs.append(Path.home() / ".fonts")
    return [path for path in dirs if path.is_dir()]


@lru_cache(maxsize=64)
def _resolve_file(name: str) -> str | None:
    for directory in _font_dirs():
        direct = directory / name
        if direct.is_file():
            return str(direct)
        if sys.platform != "win32":
            for match in directory.rglob(name):
                if match.is_file():
                    return str(match)
    return None


def _font_path(font: ImageToolFont) -> str | None:
    for name in font.candidates:
        resolved = _resolve_file(name)
        if resolved:
            return resolved
    return None


def font_available(font_id: str) -> bool:
    font = next((item for item in _FONTS if item.font_id == font_id), None)
    if font is None:
        return False
    return font.font_id == "default" or _font_path(font) is not None


def font_capabilities() -> list[dict[str, Any]]:
    return [
        {
            "font_id": font.font_id,
            "label": font.label,
            "available": font_available(font.font_id),
            "japanese": font.japanese,
        }
        for font in _FONTS
    ]


def load_font(font_id: str, size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    font = next((item for item in _FONTS if item.font_id == font_id), None)
    if font is None:
        raise ValueError("text overlay font is unknown")
    if font.font_id == "default":
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # pragma: no cover - Pillow < 10.1
            return ImageFont.load_default()
    path = _font_path(font)
    if path is None:
        raise ValueError("text overlay font is unavailable on this runtime")
    return ImageFont.truetype(path, size=size)
