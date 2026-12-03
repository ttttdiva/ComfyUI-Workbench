"""GIF/APNG/WebPの描画・再生データを保持し、付随metadataを取り除く。"""

from __future__ import annotations

import binascii
import io
import struct
from pathlib import Path


def _read(stream: io.BytesIO, size: int) -> bytes:
    value = stream.read(size)
    if len(value) != size:
        raise ValueError("画像データが途中で切れています")
    return value


def _blocks(stream: io.BytesIO) -> bytes:
    result = bytearray()
    while True:
        length = _read(stream, 1)
        result.extend(length)
        if length == b"\0":
            return bytes(result)
        result.extend(_read(stream, length[0]))


def clean_gif(source: Path, target: Path) -> None:
    stream = io.BytesIO(source.read_bytes())
    header = _read(stream, 13)
    if header[:6] not in {b"GIF87a", b"GIF89a"}:
        raise ValueError("GIF headerが不正です")
    result = bytearray(header)
    if header[10] & 0x80:
        result.extend(_read(stream, 3 * 2 ** ((header[10] & 7) + 1)))
    while True:
        marker = _read(stream, 1)
        if marker == b";":
            result.extend(marker)
            break
        if marker == b",":
            descriptor = _read(stream, 9)
            result.extend(marker + descriptor)
            if descriptor[8] & 0x80:
                result.extend(_read(stream, 3 * 2 ** ((descriptor[8] & 7) + 1)))
            result.extend(_read(stream, 1) + _blocks(stream))
        elif marker == b"!":
            label = _read(stream, 1)
            data = _blocks(stream)
            if label == b"\xf9":
                if len(data) != 6 or data[0] != 4:
                    raise ValueError("GIF描画制御が不正です")
                result.extend(marker + label + data)
            elif label == b"\xff" and data[:12] in {
                b"\x0bNETSCAPE2.0", b"\x0bANIMEXTS1.0",
            }:
                if len(data) != 17 or data[12:14] != b"\x03\x01":
                    raise ValueError("GIFループ制御が不正です")
                result.extend(marker + label + data)
            elif label == b"\x01":
                raise ValueError("描画用Plain Textを含むGIFには対応していません")
            # comment、XMP、未知のapplication extensionは保持しない。
        else:
            raise ValueError("GIF blockが不正です")
    target.write_bytes(result)


def clean_apng(source: Path, target: Path) -> None:
    stream = io.BytesIO(source.read_bytes())
    signature = _read(stream, 8)
    if signature != b"\x89PNG\r\n\x1a\n":
        raise ValueError("PNG headerが不正です")
    allowed = {b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"cICP", b"acTL", b"fcTL", b"fdAT"}
    result = bytearray(signature)
    while True:
        length_bytes = _read(stream, 4)
        length = struct.unpack(">I", length_bytes)[0]
        chunk = _read(stream, 4)
        data = _read(stream, length)
        crc = _read(stream, 4)
        if struct.pack(">I", binascii.crc32(chunk + data) & 0xFFFFFFFF) != crc:
            raise ValueError("PNG chunkのCRCが不正です")
        if chunk in allowed:
            result.extend(length_bytes + chunk + data + crc)
        elif chunk[0] & 0x20 == 0:
            raise ValueError("未知のPNG描画chunkには対応していません")
        if chunk == b"IEND":
            break
    target.write_bytes(result)


def _webp_chunks(payload: bytes, *, frame: bool = False) -> bytes:
    stream = io.BytesIO(payload)
    result = bytearray()
    while stream.tell() < len(payload):
        header = _read(stream, 8)
        kind, length = header[:4], struct.unpack("<I", header[4:])[0]
        data = _read(stream, length)
        padding = _read(stream, length & 1)
        if kind == b"VP8X" and not frame:
            if length != 10:
                raise ValueError("WebP拡張headerが不正です")
            data = bytes([data[0] & ~0x2C]) + data[1:]
        elif kind == b"ANMF" and not frame:
            if length < 16:
                raise ValueError("WebP frameが不正です")
            data = data[:16] + _webp_chunks(data[16:], frame=True)
        elif kind not in ({b"ALPH", b"VP8 ", b"VP8L"} if frame else {b"ANIM", b"ALPH", b"VP8 ", b"VP8L"}):
            continue
        result.extend(kind + struct.pack("<I", len(data)) + data)
        if len(data) & 1:
            result.extend(padding or b"\0")
    return bytes(result)


def clean_webp(source: Path, target: Path) -> None:
    data = source.read_bytes()
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        raise ValueError("WebP headerが不正です")
    length = struct.unpack("<I", data[4:8])[0]
    if length != len(data) - 8:
        raise ValueError("WebPファイル長が不正です")
    payload = _webp_chunks(data[12:])
    target.write_bytes(b"RIFF" + struct.pack("<I", len(payload) + 4) + b"WEBP" + payload)


def clear_avif_movie_dates(target: Path) -> None:
    """encoderが毎回追加する作成・更新日時を消し、公開コピーを再現可能にする。"""
    data = bytearray(target.read_bytes())

    def visit(start: int, end: int) -> None:
        while start < end:
            if start + 8 > end:
                raise ValueError("AVIF box headerが途中で切れています")
            length = int.from_bytes(data[start:start + 4], "big")
            kind = bytes(data[start + 4:start + 8])
            header = 8
            if length == 1:
                if start + 16 > end:
                    raise ValueError("AVIF拡張box headerが不正です")
                length = int.from_bytes(data[start + 8:start + 16], "big")
                header = 16
            elif length == 0:
                length = end - start
            if length < header or start + length > end:
                raise ValueError("AVIF box長が不正です")
            if kind in {b"moov", b"trak", b"mdia"}:
                visit(start + header, start + length)
            elif kind in {b"mvhd", b"tkhd", b"mdhd"}:
                offset = start + header
                if offset + 4 > start + length or data[offset] not in {0, 1}:
                    raise ValueError("AVIF日時box versionが不正です")
                width = 8 if data[offset] == 1 else 4
                offset += 4
                if offset + 2 * width > start + length:
                    raise ValueError("AVIF日時fieldが途中で切れています")
                data[offset:offset + 2 * width] = b"\0" * (2 * width)
            start += length

    visit(0, len(data))
    target.write_bytes(data)
