from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

from generation_studio.prompt_corpus import (
    extract_from_png,
    extract_from_sidecar,
    scan_roots,
    tokenize_prompt,
)


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def _png_with_text(chunks: dict[str, str]) -> bytes:
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\xff\x00\x00")
    parts = [b"\x89PNG\r\n\x1a\n", _chunk(b"IHDR", ihdr)]
    for key, value in chunks.items():
        parts.append(_chunk(b"tEXt", key.encode("latin-1") + b"\x00" + value.encode("utf-8")))
    parts.extend([_chunk(b"IDAT", idat), _chunk(b"IEND", b"")])
    return b"".join(parts)


def test_scan_roots_reads_png_text_and_sidecar(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    root.mkdir()
    png = root / "portrait.png"
    png.write_bytes(
        _png_with_text(
            {
                "parameters": "1girl, looking at viewer, smile\nNegative prompt: blur, lowres\nSteps: 20",
                "Software": "AUTOMATIC1111",
            }
        )
    )
    sidecar = root / "notes.txt"
    sidecar.write_text("sitting, indoor, window light", encoding="utf-8")
    report = scan_roots([root], include_filename_fallback=False)
    assert report.files_seen == 2
    assert report.png_seen == 1
    assert report.prompts_extracted == 2
    assert report.png_text_prompts == 1
    assert report.sidecar_prompts == 1
    assert report.disallowed_excluded == 0
    tokens = {token for token, _count in report.token_counts.most_common()}
    assert "smile" in tokens
    assert "sitting" in tokens
    extracted = extract_from_png(png)
    assert extracted is not None
    assert extracted.source_kind == "a1111-parameters"
    assert "looking at viewer" in extracted.positive
    assert extracted.negative == "blur, lowres"
    sidecar_prompt = extract_from_sidecar(sidecar)
    assert sidecar_prompt is not None
    assert sidecar_prompt.positive == "sitting, indoor, window light"


def test_scan_roots_excludes_disallowed_subject_and_tokenizes(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "ok.json").write_text(json.dumps({"prompt": "1girl, smile, looking at viewer", "negative": "blur"}), encoding="utf-8")
    (root / "blocked.json").write_text(json.dumps({"prompt": "loli, child, smile"}), encoding="utf-8")
    report = scan_roots([root])
    assert report.prompts_extracted == 1
    assert report.disallowed_excluded == 1
    assert tokenize_prompt("1girl, smile, looking at viewer") == ["1girl", "smile", "looking at viewer"]
