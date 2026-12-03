from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from generation_studio.image_metadata import (
    ImageMetadataBundle,
    embed_jpeg_metadata,
    extract_image_metadata,
)
from generation_studio.public_media import PublicMediaError, prepare_public_media
from PIL import Image, PngImagePlugin
from PIL.ExifTags import IFD as ExifIFD
from PIL.ExifTags import Base as ExifBase


def _metadata_rich_jpeg_fixture() -> tuple[bytes, str, bytes]:
    icc_profile = b"ICC_PROFILE-private-profile-" + bytes(range(64))
    exif = Image.Exif()
    exif[ExifBase.Model] = "private camera model"
    exif.get_ifd(ExifIFD.Exif)[ExifBase.UserComment] = (
        b"ASCII\x00\x00\x00private usercomment"
    )
    base = io.BytesIO()
    Image.new("RGB", (16, 16), (80, 120, 160)).save(
        base,
        format="JPEG",
        quality=94,
        exif=exif.tobytes(),
        icc_profile=icc_profile,
    )
    workflow = json.dumps(
        {
            "nodes": [
                {
                    "id": 1,
                    "class_type": "KSampler",
                    "private_graph": "private graph " + ("x" * 70_000),
                }
            ]
        },
        separators=(",", ":"),
    )
    bundle = ImageMetadataBundle(
        text={"private_text": "private prompt"},
        comfy={"prompt": "private prompt", "workflow": workflow},
        a1111_parameters="private usercomment",
        novelai={},
        exif_bytes=exif.tobytes(),
        icc_profile=icc_profile,
        xmp=b"<x:xmpmeta>private xmp prompt</x:xmpmeta>",
        detected=(),
        warnings=(),
        studio={"prompt": "private studio prompt"},
    )
    content = embed_jpeg_metadata(
        base.getvalue(),
        bundle,
        source_checksum=hashlib.sha256(base.getvalue()).hexdigest(),
    )
    return content, workflow, icc_profile


@pytest.mark.parametrize("extension", [".png", ".jpg", ".webp"])
def test_public_image_removes_metadata_and_preserves_source(tmp_path: Path, extension: str) -> None:
    source = tmp_path / f"original{extension}"
    image = Image.new("RGB", (16, 16), "red")
    exif = Image.Exif()
    exif[270] = "私的なprompt"
    options = {"exif": exif}
    if extension == ".png":
        info = PngImagePlugin.PngInfo()
        info.add_text("prompt", "private workflow and token")
        options["pnginfo"] = info
    image.save(source, **options)
    before = source.read_bytes()
    target = prepare_public_media(source, tmp_path / "public")
    assert source.read_bytes() == before
    with Image.open(target) as result:
        assert not result.getexif()
        assert "prompt" not in result.info
        assert result.size == image.size
        if extension != ".jpg":
            with Image.open(source) as original:
                assert result.convert("RGB").tobytes() == original.convert("RGB").tobytes()
    assert prepare_public_media(source, target.parent) == target
    assert not list(target.parent.glob(".public-media-*"))


def test_public_jpeg_removes_exif_icc_and_extended_xmp_without_mutating_source(
    tmp_path: Path,
) -> None:
    source = tmp_path / "metadata-rich.jpg"
    content, workflow, icc_profile = _metadata_rich_jpeg_fixture()
    source.write_bytes(content)
    before = source.read_bytes()
    before_hash = hashlib.sha256(before).hexdigest()

    assert len(workflow.encode("utf-8")) > 64 * 1024
    assert b"private camera model" in before
    assert b"prompt:private prompt" in before
    assert b"private usercomment" in before
    assert b"ICC_PROFILE" in before
    assert b"http://ns.adobe.com/xap/1.0/\x00" in before
    assert b"http://ns.adobe.com/xmp/extension/\x00" in before
    with Image.open(io.BytesIO(before)) as original:
        exif = original.getexif()
        assert exif[ExifBase.Model] == "private camera model"
        assert b"private usercomment" in exif.get_ifd(ExifIFD.Exif)[ExifBase.UserComment]
        assert original.info["icc_profile"] == icc_profile

    target = prepare_public_media(source, tmp_path / "public")

    assert source.read_bytes() == before
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before_hash
    assert target.suffix == ".jpg"
    raw = target.read_bytes()
    assert all(
        marker not in raw
        for marker in (
            b"private camera model",
            b"private prompt",
            b"private graph",
            b"private usercomment",
            b"ICC_PROFILE",
            b"http://ns.adobe.com/xap/1.0/\x00",
            b"http://ns.adobe.com/xmp/extension/\x00",
        )
    )
    with Image.open(target) as public:
        assert not public.getexif()
        assert not any(
            key in public.info for key in ("exif", "icc_profile", "xmp", "XML:com.adobe.xmp")
        )
        restored = extract_image_metadata(public)
        assert not restored.text
        assert not restored.comfy
        assert restored.a1111_parameters is None
        assert not restored.studio
        assert restored.icc_profile is None
        assert restored.xmp is None
    assert not list(target.parent.glob(".public-media-*"))


@pytest.mark.parametrize("extension", [".gif", ".png", ".webp", ".avif"])
def test_animated_image_removes_metadata_and_keeps_playback(tmp_path: Path, extension: str) -> None:
    source = tmp_path / f"animated{extension}"
    frames = [Image.new("RGBA", (24, 24), color) for color in ("red", "blue", "green")]
    options = {"save_all": True, "append_images": frames[1:], "duration": [80, 120, 160]}
    if extension != ".avif":
        options["loop"] = 2
    if extension == ".gif":
        options["comment"] = b"private prompt and workflow"
        options["disposal"] = [1, 2, 3]
    elif extension == ".png":
        info = PngImagePlugin.PngInfo()
        info.add_text("prompt", "private prompt and workflow")
        options.update(pnginfo=info, disposal=[0, 1, 2], blend=[0, 1, 0])
    else:
        options.update(exif=Image.Exif(), xmp=b"private prompt and workflow")
        if extension == ".webp":
            options["lossless"] = True
    frames[0].save(source, **options)
    before = source.read_bytes()
    target = prepare_public_media(source, tmp_path / "public")
    assert source.read_bytes() == before
    assert b"private prompt and workflow" not in target.read_bytes()
    with Image.open(source) as original, Image.open(target) as public:
        assert original.n_frames == public.n_frames == 3
        assert original.info.get("loop") == public.info.get("loop")
        for index in range(3):
            original.seek(index)
            public.seek(index)
            original.load()
            public.load()
            assert original.info.get("duration") == public.info.get("duration")
            if extension != ".avif":
                assert original.convert("RGBA").tobytes() == public.convert("RGBA").tobytes()
    if extension == ".avif":
        time.sleep(1.1)
    assert prepare_public_media(source, target.parent) == target
    assert not list(target.parent.glob(".public-media-*"))


def test_public_video_missing_tools_fails_closed(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "original.mp4"
    source.write_bytes(b"private video")
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(PublicMediaError, match="ffmpeg"):
        prepare_public_media(source, tmp_path / "public")
    assert not list((tmp_path / "public").iterdir())


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="動画tool未導入")
def test_real_video_remux_removes_prompt_and_keeps_audio_video(tmp_path: Path) -> None:
    source = tmp_path / "original.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=32x32:r=10",
        "-f", "lavfi", "-i", "sine=frequency=440", "-t", "0.3", "-c:v", "libx264",
        "-c:a", "aac", "-metadata", "prompt=private workflow", "-movflags", "use_metadata_tags",
        str(source),
    ], check=True, capture_output=True)
    before = source.read_bytes()
    target = prepare_public_media(source, tmp_path / "public")
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(target),
    ], check=True, capture_output=True)
    info = json.loads(probe.stdout)
    assert "prompt" not in info["format"].get("tags", {})
    assert {s["codec_type"] for s in info["streams"]} == {"video", "audio"}
    assert source.read_bytes() == before
