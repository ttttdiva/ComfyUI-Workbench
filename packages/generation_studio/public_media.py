"""公開event用の派生メディア。原本とprivate backupは変更しない。"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

from .animation_metadata import clean_apng, clean_gif, clean_webp, clear_avif_movie_dates


class PublicMediaError(RuntimeError):
    """公開コピーの作成・検証に失敗した。原本へのfallbackはしない。"""


_IMAGE_FORMATS = {
    ".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP",
    ".bmp": "BMP", ".avif": "AVIF", ".gif": "GIF",
}
_VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".mkv", ".avi"}
_FORMAT_TAGS = {"major_brand", "minor_version", "compatible_brands", "encoder"}
_STREAM_TAGS = {"language", "handler_name", "vendor_id", "encoder", "duration"}


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _run_media_tool(args: list[str]) -> bytes:
    try:
        result = subprocess.run(
            args, stdin=subprocess.DEVNULL, capture_output=True, timeout=180,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False,
        )
    except (OSError, subprocess.SubprocessError):
        raise PublicMediaError("公開メディアの変換ツールを実行できません") from None
    if result.returncode:
        # stderrには元のmetadataやローカルpathが含まれ得る。
        raise PublicMediaError("公開メディアの変換・検証に失敗しました")
    return result.stdout


def _clean_image(source: Path, target: Path, extension: str) -> None:
    with Image.open(source) as image:
        if getattr(image, "n_frames", 1) != 1:
            _clean_animation(source, target, extension)
            return
        oriented = ImageOps.exif_transpose(image)
        # info/EXIF/XMPを継承しない新しい画素オブジェクトを作る。
        mode = "RGBA" if "A" in oriented.getbands() or "transparency" in oriented.info else "RGB"
        pixels = oriented.convert(mode)
        clean = Image.frombytes(mode, pixels.size, pixels.tobytes())
        options = {}
        if extension in {".jpg", ".jpeg"}:
            clean = clean.convert("RGB")
            options = {"quality": 95, "subsampling": 0}
        elif extension == ".webp":
            options = {"lossless": True}
        clean.save(target, format=_IMAGE_FORMATS[extension], **options)
    with Image.open(target) as verified:
        if verified.getexif() or any(
            k not in {
                "transparency", "background", "version", "jfif", "jfif_version",
                "jfif_unit", "jfif_density", "loop",
            } for k in verified.info
        ):
            raise PublicMediaError("公開画像に不要なmetadataが残っています")


def _clean_animation(source: Path, target: Path, extension: str) -> None:
    cleaners = {".gif": clean_gif, ".png": clean_apng, ".webp": clean_webp}
    if extension in cleaners:
        cleaners[extension](source, target)
    elif extension == ".avif":
        # AVIFはdecoderが合成した各frameからEXIF/XMPを継承せず再構築する。
        frames, durations = [], []
        with Image.open(source) as image:
            for index in range(image.n_frames):
                image.seek(index)
                rgba = image.convert("RGBA")
                frames.append(Image.frombytes("RGBA", rgba.size, rgba.tobytes()))
                durations.append(image.info.get("duration", 0))
        frames[0].save(
            target, format="AVIF", save_all=True, append_images=frames[1:],
            duration=durations, quality=100, subsampling="4:4:4",
        )
        clear_avif_movie_dates(target)
    else:
        raise PublicMediaError("このアニメーション画像形式には対応していません")
    allowed = {
        "version", "background", "loop", "duration", "timestamp", "extension", "transparency",
        "default_image", "disposal", "blend", "bbox", "gamma", "chromaticity", "srgb",
    }
    with Image.open(source) as original, Image.open(target) as public:
        if original.n_frames != public.n_frames or original.size != public.size:
            raise PublicMediaError("公開アニメーションのframe構成が変わりました")
        for key in ("loop", "default_image"):
            if original.info.get(key) != public.info.get(key):
                raise PublicMediaError("公開アニメーションの再生条件が変わりました")
        for index in range(original.n_frames):
            original.seek(index)
            public.seek(index)
            original.load()
            public.load()
            if original.info.get("duration") != public.info.get("duration"):
                raise PublicMediaError("公開アニメーションのframe時間が変わりました")
            if extension != ".avif" and original.convert("RGBA").tobytes() != public.convert("RGBA").tobytes():
                raise PublicMediaError("公開アニメーションの画素が変わりました")
            if public.getexif() or set(public.info) - allowed:
                raise PublicMediaError("公開アニメーションに不要なmetadataが残っています")
            app = public.info.get("extension")
            if app is not None and app[0] not in {b"NETSCAPE2.0", b"ANIMEXTS1.0"}:
                raise PublicMediaError("公開アニメーションに未知のapplication extensionがあります")


def _clean_video(source: Path, target: Path) -> None:
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise PublicMediaError("動画公開にはffmpegとffprobeが必要です")
    _run_media_tool([
        ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(source),
        "-map", "0:v:0", "-map", "0:a?", "-c", "copy",
        "-map_metadata", "-1", "-map_metadata:s", "-1", "-map_chapters", "-1",
        "-fflags", "+bitexact", "-metadata", "encoder=", str(target),
    ])
    try:
        info = json.loads(_run_media_tool([
            ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(target),
        ]))
        format_tags = {key.lower() for key in info.get("format", {}).get("tags", {})}
        streams = info["streams"]
        if not streams or any(s.get("codec_type") not in {"video", "audio"} for s in streams):
            raise PublicMediaError("公開動画のstream構成が不正です")
        if format_tags - _FORMAT_TAGS or any(
            {key.lower() for key in s.get("tags", {})} - _STREAM_TAGS for s in streams
        ):
            raise PublicMediaError("公開動画に不要なmetadataが残っています")
    except (ValueError, KeyError, TypeError):
        raise PublicMediaError("公開動画のmetadataを検証できません") from None


def prepare_public_media(source: Path, directory: Path) -> Path:
    """安定したhash名の公開コピーを作る。失敗した一時ファイルは必ず除去する。"""
    extension = source.suffix.lower()
    if extension not in _IMAGE_FORMATS and extension not in _VIDEO_EXTENSIONS:
        raise PublicMediaError("公開対象は画像・動画に限ります")
    directory.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=directory, prefix=".public-media-", suffix=extension, delete=False,
        ) as stream:
            temporary = Path(stream.name)
        before = _hash(source)
        if extension in _IMAGE_FORMATS:
            _clean_image(source, temporary, extension)
        else:
            _clean_video(source, temporary)
        if _hash(source) != before:
            raise PublicMediaError("公開コピー作成中に原本が変更されました")
        checksum = _hash(temporary)
        target = directory / f"{checksum}{extension}"
        if target.exists():
            if (
                target.is_symlink() or getattr(target.lstat(), "st_file_attributes", 0) & 0x400
                or not target.is_file() or _hash(target) != checksum
            ):
                raise PublicMediaError("既存の公開コピーのhashが一致しません")
        else:
            with temporary.open("rb+") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        return target
    except PublicMediaError:
        raise
    except (OSError, ValueError, KeyError, TypeError):
        raise PublicMediaError("公開コピーを作成できません") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
