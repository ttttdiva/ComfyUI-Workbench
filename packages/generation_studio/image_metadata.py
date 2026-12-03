"""AI生成画像の埋め込みメタデータを形式間で移送する。

このモジュールは画像ファイル内/sidecarのみにraw metadataを扱い、Run/DBの
公開metadataへworkflow/prompt本文を返さない。ComfyUI/A1111/NovelAIの
既知の格納方式だけを明示的に変換し、それ以外はgeneric EXIF/ICCとして扱う。
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import math
import re
import struct
from collections.abc import Mapping
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from PIL import Image, PngImagePlugin
from PIL.ExifTags import IFD as ExifIFD
from PIL.ExifTags import Base as ExifBase

_MAX_METADATA_BYTES = 8 * 1024 * 1024
_MAX_TEXT_ITEM_BYTES = _MAX_METADATA_BYTES
_MAX_TEXT_TOTAL_BYTES = _MAX_METADATA_BYTES
_MAX_ENVELOPE_BYTES = 6 * 1024 * 1024
_JPEG_APP1_MAX_DATA = 65_533
_JPEG_XMP_STANDARD_MAX = 65_502
_JPEG_COMPAT_TEXT_MAX = 16 * 1024
_XMP_STANDARD_IDENTIFIER = b"http://ns.adobe.com/xap/1.0/\x00"
_XMP_EXTENDED_IDENTIFIER = b"http://ns.adobe.com/xmp/extension/\x00"
_XMP_NS = "https://generation-studio.local/xmp/1.0/"
_XMP_NOTE_NS = "http://ns.adobe.com/xmp/note/"
_XMP_NAMESPACE_DECLARATION = re.compile(
    r"(\bxmlns(?::[A-Za-z_][A-Za-z0-9_.-]*)?\s*=\s*)(['\"])(.*?)\2",
    re.DOTALL,
)
_METADATA_SCHEMA = "generation-studio-image-metadata/v1"
_METADATA_VERSION = 1
_UNSAFE_METADATA_KEY = re.compile(
    r"(?:access[_-]?token|token|secret|password|cookie|authorization|api[_-]?key|credential|signature)",
    re.IGNORECASE,
)
_UNSAFE_METADATA_CREDENTIAL_VALUE = re.compile(
    r"(?:\b(?:access[_-]?token|token|secret|password|api[_-]?key|credential)\s*[:=]|\bbearer\s+[A-Za-z0-9._~+/-]{8,})",
    re.IGNORECASE,
)
_UNSAFE_METADATA_VALUE = re.compile(
    r"(?:https?://|file://|bearer\s+|(?:[A-Za-z]:[\\/]|^[/\\]{1,2}|(?:^|\s)\.\.?[\\/]))",
    re.IGNORECASE,
)
_PRIVATE_XMP_PATH_SEGMENT = re.compile(
    r"(?:^|/)(?:users|home|root|private|tmp|var|mnt|media|volumes|appdata|"
    r"application[ _-]support|documents[ _-]and[ _-]settings|program[ _-]files|"
    r"windows|comfyui)(?:/|$)",
    re.IGNORECASE,
)
_DROP = object()
_NOVELAI_TEXT_KEYS = (
    "Title",
    "Description",
    "Software",
    "Source",
    "Generation time",
    "Generation_time",
    "Artist",
    "Copyright",
    "Comment",
)
# NovelAI keys that have a dedicated WebP EXIF slot.  Source/Software share
# the single EXIF Software tag, so only one of them can round-trip in-image.
_NOVELAI_WEBP_EXIF_KEYS = frozenset({"Title", "Description", "Artist", "Copyright", "Comment"})


def _safe_metadata_value(value: Any, *, depth: int = 0, budget: list[int] | None = None) -> Any:
    if budget is None:
        budget = [_MAX_METADATA_BYTES]
    if depth > 20:
        return _DROP
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value if not isinstance(value, float) or math.isfinite(value) else _DROP
    if isinstance(value, str):
        encoded = value.encode("utf-8", errors="replace")
        if (
            len(encoded) > _MAX_TEXT_ITEM_BYTES
            or _UNSAFE_METADATA_VALUE.search(value)
            or _UNSAFE_METADATA_CREDENTIAL_VALUE.search(value)
        ):
            return _DROP
        if len(encoded) > budget[0]:
            return _DROP
        budget[0] -= len(encoded)
        return value
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        if len(value) > 4096:
            return _DROP
        for raw_key, child in value.items():
            key = str(raw_key)
            if not key or len(key) > 160 or _UNSAFE_METADATA_KEY.search(key):
                continue
            safe_child = _safe_metadata_value(child, depth=depth + 1, budget=budget)
            if safe_child is not _DROP:
                result[key] = safe_child
        return result
    if isinstance(value, (list, tuple)):
        if len(value) > 4096:
            return _DROP
        result = []
        for child in value:
            safe_child = _safe_metadata_value(child, depth=depth + 1, budget=budget)
            if safe_child is not _DROP:
                result.append(safe_child)
        return result
    return _DROP


def _safe_metadata_mapping(value: Any) -> dict[str, Any]:
    safe = _safe_metadata_value(value)
    return safe if isinstance(safe, dict) else {}


def _safe_xmp_namespace_uri(value: str) -> bool:
    """Allow standard HTTP namespace identifiers, never private paths or credentials."""

    decoded_value = value
    for _ in range(8):
        if (
            _UNSAFE_METADATA_KEY.search(decoded_value)
            or _UNSAFE_METADATA_CREDENTIAL_VALUE.search(decoded_value)
        ):
            return False
        next_value = unquote(decoded_value)
        if next_value == decoded_value:
            break
        decoded_value = next_value
    else:
        # Reject unusually deep escaping instead of leaving a hidden value unchecked.
        return False
    try:
        parsed = urlsplit(value)
    except ValueError:
        return False
    if (
        parsed.scheme.lower() not in {"", "http", "https", "urn", "adobe"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or "=" in parsed.fragment
    ):
        return False
    path = parsed.path
    for _ in range(8):
        next_path = unquote(path)
        if next_path == path:
            break
        path = next_path
    else:
        return False
    if (
        "\\" in path
        or re.search(r"(?:^|/)[A-Za-z]:[\\/]", path)
        or _PRIVATE_XMP_PATH_SEGMENT.search(path)
    ):
        return False
    uri_without_web_scheme = re.sub(
        r"^https?://", "", value, count=1, flags=re.IGNORECASE
    )
    return not _UNSAFE_METADATA_VALUE.search(uri_without_web_scheme)


def _safe_xmp_packet(raw: bytes) -> bool:
    """Allow standard XML namespace URIs while rejecting unsafe XMP values."""

    if not isinstance(raw, bytes) or not raw or len(raw) > _MAX_TEXT_ITEM_BYTES:
        return False
    if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
        return False
    try:
        probe = raw.decode("utf-8")
        for _event, (_prefix, namespace_uri) in ElementTree.iterparse(
            BytesIO(raw), events=("start-ns",)
        ):
            if not _safe_xmp_namespace_uri(namespace_uri):
                return False
        namespace_masked_probe = _XMP_NAMESPACE_DECLARATION.sub(
            lambda match: match.group(1) + match.group(2) + match.group(2),
            probe,
        )
        if (
            _UNSAFE_METADATA_KEY.search(namespace_masked_probe)
            or _UNSAFE_METADATA_VALUE.search(namespace_masked_probe)
        ):
            return False
        parser = ElementTree.XMLParser(
            target=ElementTree.TreeBuilder(insert_comments=True, insert_pis=True)
        )
        root = ElementTree.fromstring(raw, parser=parser)
    except (UnicodeDecodeError, ElementTree.ParseError, RecursionError):
        return False
    for element in root.iter():
        local_name = element.tag.rsplit("}", 1)[-1] if isinstance(element.tag, str) else ""
        if _UNSAFE_METADATA_KEY.search(local_name):
            return False
        for text in (element.text, element.tail):
            if isinstance(text, str) and (
                _UNSAFE_METADATA_VALUE.search(text) or _UNSAFE_METADATA_KEY.search(text)
            ):
                return False
        for raw_key, value in element.attrib.items():
            key = str(raw_key).rsplit("}", 1)[-1]
            if _UNSAFE_METADATA_KEY.search(key) or _UNSAFE_METADATA_KEY.search(value):
                return False
            if _UNSAFE_METADATA_VALUE.search(value):
                return False
    return True


def _flatten_flux3_studio_projection(value: Mapping[str, Any]) -> dict[str, Any]:
    """Expose the bounded FLUX3 receipt beside the existing Studio fields.

    JPEG/XMP preservation stores the worker receipt under
    ``generation_studio.flux3_klein``.  Image Tools and metadata restore use
    the established flat projection, so copy only the documented scalar
    fields after the generic metadata sanitizer has run.  Keep the nested
    receipt for forward compatibility while refusing graph/path-like values.
    """

    result = dict(value)
    raw_receipt = value.get("flux3_klein")
    if not isinstance(raw_receipt, Mapping):
        return result

    def safe_text(item: Any, *, limit: int = 100_000) -> str | None:
        if not isinstance(item, str) or not item or len(item) > limit or "\x00" in item:
            return None
        if _UNSAFE_METADATA_VALUE.search(item):
            return None
        return item

    def safe_integer(item: Any, *, minimum: int, maximum: int) -> int | None:
        if isinstance(item, bool) or not isinstance(item, int) or not minimum <= item <= maximum:
            return None
        return item

    def safe_number(item: Any, *, minimum: float, maximum: float) -> int | float | None:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
            return None
        if not minimum <= float(item) <= maximum:
            return None
        return item

    for source_key, target_key in (
        ("original_prompt", "original_prompt"),
        ("expanded_prompt", "expanded_prompt"),
        ("prompt_upsampler_model", "prompt_upsampler_model"),
        ("workflow_key", "workflow_key"),
    ):
        text = safe_text(raw_receipt.get(source_key), limit=240 if source_key in {"prompt_upsampler_model", "workflow_key"} else 100_000)
        if text is not None:
            result[target_key] = text
    for key in ("prompt_upsampling_enabled", "face_refine_enabled", "hand_refine_enabled"):
        item = raw_receipt.get(key)
        if isinstance(item, bool):
            result[key] = item
    workflow_version_id = raw_receipt.get("workflow_version_id")
    if isinstance(workflow_version_id, str) and re.fullmatch(r"^wfv_[A-Za-z0-9_-]{8,160}$", workflow_version_id):
        result["workflow_version_id"] = workflow_version_id
    workflow_definition_id = raw_receipt.get("workflow_definition_id")
    if isinstance(workflow_definition_id, str) and re.fullmatch(r"^wfd_[A-Za-z0-9_-]{8,160}$", workflow_definition_id):
        result["workflow_definition_id"] = workflow_definition_id
    for key, minimum, maximum in (
        ("seed", 0, 2**63 - 1),
        ("steps", 1, 150),
        ("width", 1, 16_384),
        ("height", 1, 16_384),
    ):
        number = safe_integer(raw_receipt.get(key), minimum=minimum, maximum=maximum)
        if number is not None:
            result[key] = number
    cfg = safe_number(raw_receipt.get("cfg"), minimum=0, maximum=30)
    if cfg is not None:
        result["cfg"] = cfg
    if any(key in result for key in ("original_prompt", "expanded_prompt", "prompt_upsampling_enabled", "prompt_upsampler_model")):
        result.setdefault("history_projection", True)
    return result


def _safe_adapter_mapping(value: Any) -> dict[str, str]:
    if not isinstance(value, Mapping):
        return {}
    result: dict[str, str] = {}
    for raw_key, raw_value in value.items():
        key = str(raw_key)
        if not isinstance(raw_value, str) or _UNSAFE_METADATA_KEY.search(key):
            continue
        try:
            parsed = json.loads(raw_value)
        except (TypeError, ValueError, RecursionError):
            safe_value = _safe_metadata_value(raw_value)
            if isinstance(safe_value, str):
                result[key] = safe_value
            continue
        safe_parsed = _safe_metadata_value(parsed)
        if safe_parsed is not _DROP:
            if key in {"prompt", "workflow"} and safe_parsed != parsed:
                continue
            if safe_parsed == parsed:
                result[key] = raw_value
            else:
                result[key] = json.dumps(
                    safe_parsed,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
    return result


def _metadata_has_content(bundle: ImageMetadataBundle) -> bool:
    return bool(
        bundle.text
        or bundle.comfy
        or bundle.a1111_parameters
        or bundle.novelai
        or bundle.studio
        or bundle.xmp
    )


def _metadata_safety_warnings(bundle: ImageMetadataBundle) -> list[str]:
    warnings: list[str] = []
    for label, raw, safe in (
        ("ComfyUI", bundle.comfy, _safe_adapter_mapping(bundle.comfy)),
        ("NovelAI", bundle.novelai, _safe_adapter_mapping(bundle.novelai)),
        ("text", bundle.text, _safe_adapter_mapping(bundle.text)),
    ):
        dropped = sorted(str(key) for key in raw if str(key) not in safe)
        if dropped:
            warnings.append(f"unsafe {label} metadata fields were omitted: {', '.join(dropped)}")
    if bundle.a1111_parameters is not None and not isinstance(
        _safe_metadata_value(bundle.a1111_parameters), str
    ):
        warnings.append("unsafe Automatic1111 metadata was omitted")
    raw_studio = bundle.studio if isinstance(bundle.studio, Mapping) else {}
    studio = _safe_metadata_mapping(raw_studio)
    dropped_studio = sorted(str(key) for key in raw_studio if str(key) not in studio)
    if dropped_studio:
        warnings.append(f"unsafe Generation Studio metadata fields were omitted: {', '.join(dropped_studio)}")
    return warnings


@dataclass(frozen=True)
class ImageMetadataBundle:
    text: dict[str, str]
    comfy: dict[str, str]
    a1111_parameters: str | None
    novelai: dict[str, str]
    exif_bytes: bytes | None
    icc_profile: bytes | None
    xmp: bytes | None
    detected: tuple[str, ...]
    warnings: tuple[str, ...]
    studio: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MetadataSidecar:
    role: str
    payload: bytes
    label_suffix: str = ".metadata.json"
    mime_type: str = "application/json"


@dataclass(frozen=True)
class MetadataWritePlan:
    pnginfo: PngImagePlugin.PngInfo | None
    exif_bytes: bytes | None
    icc_profile: bytes | None
    xmp: bytes | None
    detected: tuple[str, ...]
    embedded: tuple[str, ...]
    sidecars: tuple[MetadataSidecar, ...]
    warnings: tuple[str, ...]


def _bounded_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    encoded = value.encode("utf-8", errors="replace")
    if len(encoded) > _MAX_TEXT_ITEM_BYTES:
        return None
    return value


def _metadata_envelope(bundle: ImageMetadataBundle, *, source_checksum: str) -> bytes:
    metadata: dict[str, Any] = {}
    comfy = _safe_adapter_mapping(bundle.comfy)
    if comfy:
        metadata["comfyui"] = comfy
    if bundle.a1111_parameters is not None:
        safe_a1111 = _safe_metadata_value(bundle.a1111_parameters)
        if isinstance(safe_a1111, str):
            metadata["automatic1111"] = {"parameters": safe_a1111}
    novelai = _safe_adapter_mapping(bundle.novelai)
    if novelai:
        metadata["novelai"] = novelai
    studio = _flatten_flux3_studio_projection(_safe_metadata_mapping(bundle.studio))
    if studio:
        metadata["generation_studio"] = studio
    text = _safe_adapter_mapping(
        {
            key: value
            for key, value in bundle.text.items()
            if str(key).lower() not in {"xmp", "xml:com.adobe.xmp"}
        }
    )
    if text:
        metadata["text"] = text
    envelope: dict[str, Any] = {
        "schema": _METADATA_SCHEMA,
        "version": _METADATA_VERSION,
        "source_checksum": str(source_checksum)[:128],
        "metadata": metadata,
    }
    if _UNSAFE_METADATA_VALUE.search(envelope["source_checksum"]):
        raise ValueError("image metadata source checksum is unsafe")
    if (
        bundle.xmp
        and len(bundle.xmp) <= _MAX_TEXT_ITEM_BYTES
        and _XMP_NS.encode("ascii") not in bundle.xmp
        and _safe_xmp_packet(bundle.xmp)
    ):
        envelope["xmp_b64"] = base64.b64encode(bundle.xmp).decode("ascii")
    canonical = json.dumps(
        envelope,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    envelope["payload_hash"] = hashlib.sha256(canonical).hexdigest()
    encoded = json.dumps(
        envelope,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(encoded) > _MAX_ENVELOPE_BYTES:
        raise ValueError("image metadata exceeds the embedded preservation limit")
    return encoded


def _decode_metadata_envelope(raw: bytes) -> dict[str, Any] | None:
    if not raw or len(raw) > _MAX_ENVELOPE_BYTES:
        return None
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        return None
    if not isinstance(parsed, dict):
        return None
    if parsed.get("schema") != _METADATA_SCHEMA or parsed.get("version") != _METADATA_VERSION:
        return None
    payload_hash = parsed.get("payload_hash")
    if not isinstance(payload_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", payload_hash):
        return None
    unsigned = dict(parsed)
    unsigned.pop("payload_hash", None)
    canonical = json.dumps(
        unsigned,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    if hashlib.sha256(canonical).hexdigest() != payload_hash:
        return None
    metadata = parsed.get("metadata")
    if not isinstance(metadata, dict):
        return None
    parsed["metadata"] = _safe_metadata_mapping(metadata)
    source_checksum = parsed.get("source_checksum")
    if source_checksum is not None and (
        not isinstance(source_checksum, str)
        or len(source_checksum) > 128
        or _UNSAFE_METADATA_VALUE.search(source_checksum)
    ):
        parsed.pop("source_checksum", None)
    xmp_b64 = parsed.get("xmp_b64")
    if xmp_b64 is not None:
        if not isinstance(xmp_b64, str) or len(xmp_b64) > 4 * _MAX_TEXT_ITEM_BYTES:
            parsed.pop("xmp_b64", None)
        else:
            try:
                decoded = base64.b64decode(xmp_b64.encode("ascii"), validate=True)
            except (ValueError, UnicodeEncodeError):
                parsed.pop("xmp_b64", None)
            else:
                if len(decoded) > _MAX_TEXT_ITEM_BYTES:
                    parsed.pop("xmp_b64", None)
    return parsed


def _xmp_packet(
    payload_b64: str,
    *,
    extended_guid: str | None = None,
    extended_length: int | None = None,
    extended_hash: str | None = None,
) -> bytes:
    attributes = [
        'xmlns:gs="' + _XMP_NS + '"',
        'gs:version="1"',
        'gs:encoding="base64"',
    ]
    if extended_guid is not None:
        attributes.extend(
            [
                'xmlns:xmpNote="' + _XMP_NOTE_NS + '"',
                'xmpNote:HasExtendedXMP="' + extended_guid + '"',
                f'gs:extended_length="{extended_length}"',
                'gs:extended_encoding="base64"',
                'gs:extended_hash="' + str(extended_hash or "") + '"',
            ]
        )
    escaped_payload = html.escape(payload_b64, quote=True)
    attribute_text = " ".join(attributes)
    return (
        '<?xpacket begin="\\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description '
        + attribute_text
        + ' gs:payload="'
        + escaped_payload
        + '"/></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
    ).encode("utf-8")


def _xmp_artifacts(
    bundle: ImageMetadataBundle,
    *,
    source_checksum: str,
) -> tuple[bytes | None, bytes | None, str | None]:
    if not _metadata_has_content(bundle):
        return None, None, None
    envelope = _metadata_envelope(bundle, source_checksum=source_checksum)
    encoded = base64.b64encode(envelope).decode("ascii")
    standard = _xmp_packet(encoded)
    if len(standard) <= _JPEG_XMP_STANDARD_MAX:
        return standard, None, None
    extended = _xmp_packet(encoded)
    if len(extended) > _MAX_METADATA_BYTES:
        raise ValueError("image metadata exceeds the extended XMP limit")
    guid = hashlib.md5(extended).hexdigest().upper()
    stub = _xmp_packet(
        "",
        extended_guid=guid,
        extended_length=len(extended),
        extended_hash=hashlib.sha256(extended).hexdigest(),
    )
    if len(stub) > _JPEG_XMP_STANDARD_MAX:
        raise ValueError("image metadata XMP stub exceeds the JPEG segment limit")
    return stub, extended, guid


def _xmp_payload_from_packet(raw: bytes) -> bytes | None:
    if not raw or len(raw) > _MAX_METADATA_BYTES:
        return None
    if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
        return None
    try:
        root = ElementTree.fromstring(raw)
    except (ElementTree.ParseError, RecursionError):
        return None
    for element in root.iter():
        for key, value in element.attrib.items():
            local_key = key.rsplit("}", 1)[-1]
            if local_key == "payload" and isinstance(value, str) and value:
                try:
                    decoded = base64.b64decode(value.encode("ascii"), validate=True)
                except (UnicodeEncodeError, ValueError):
                    continue
                if len(decoded) <= _MAX_ENVELOPE_BYTES:
                    return decoded
    return None


def _xmp_extended_reference(raw: bytes) -> tuple[str, int, str] | None:
    if not raw or len(raw) > _JPEG_XMP_STANDARD_MAX:
        return None
    if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
        return None
    try:
        root = ElementTree.fromstring(raw)
    except (ElementTree.ParseError, RecursionError):
        return None
    values: dict[str, str] = {}
    for element in root.iter():
        for key, value in element.attrib.items():
            values[key.rsplit("}", 1)[-1]] = value
    guid = values.get("HasExtendedXMP")
    length = values.get("extended_length")
    digest = values.get("extended_hash")
    if (
        not isinstance(guid, str)
        or not re.fullmatch(r"[0-9A-F]{32}", guid)
        or not isinstance(length, str)
        or not length.isdigit()
        or not isinstance(digest, str)
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
    ):
        return None
    return guid, int(length), digest


def _read_generation_envelope(image: Image.Image) -> tuple[dict[str, Any] | None, list[str]]:
    packets: list[bytes] = []
    warnings: list[str] = []
    info = getattr(image, "info", {}) or {}
    for key in ("xmp", "XML:com.adobe.xmp"):
        value = info.get(key)
        if isinstance(value, str):
            value = value.encode("utf-8")
        if isinstance(value, bytes) and value and len(value) <= _MAX_METADATA_BYTES:
            packets.append(value)
    extended: dict[str, tuple[int, dict[int, bytes]]] = {}
    references: dict[str, tuple[int, str]] = {}
    applist = getattr(image, "applist", ()) or ()
    if len(applist) > 4096:
        warnings.append("JPEG metadata segment count exceeded the preservation limit")
        applist = applist[:4096]
    for marker, data in applist:
        if marker != "APP1" or not isinstance(data, bytes):
            continue
        if data.startswith(_XMP_STANDARD_IDENTIFIER):
            packet = data[len(_XMP_STANDARD_IDENTIFIER):]
            if len(packet) <= _MAX_METADATA_BYTES:
                packets.append(packet)
                reference = _xmp_extended_reference(packet)
                if reference is not None:
                    guid, total_length, digest = reference
                    if guid in references:
                        warnings.append("duplicate Adobe Extended XMP reference was ignored")
                    else:
                        references[guid] = (total_length, digest)
            continue
        if not data.startswith(_XMP_EXTENDED_IDENTIFIER):
            continue
        header_start = len(_XMP_EXTENDED_IDENTIFIER)
        if len(data) < header_start + 40:
            warnings.append("invalid Adobe Extended XMP header was ignored")
            continue
        guid_bytes = data[header_start:header_start + 32]
        try:
            guid = guid_bytes.decode("ascii")
        except UnicodeDecodeError:
            continue
        if not re.fullmatch(r"[0-9A-F]{32}", guid):
            warnings.append("invalid Adobe Extended XMP GUID was ignored")
            continue
        total_length, offset = struct.unpack(">II", data[header_start + 32:header_start + 40])
        chunk = data[header_start + 40:]
        if total_length <= 0 or total_length > _MAX_METADATA_BYTES or offset >= total_length or offset + len(chunk) > total_length:
            warnings.append("invalid Adobe Extended XMP chunk bounds were ignored")
            continue
        length, chunks = extended.setdefault(guid, (total_length, {}))
        if length != total_length or offset in chunks:
            warnings.append("duplicate Adobe Extended XMP chunk was ignored")
            continue
        chunks[offset] = chunk
    for guid, (total_length, chunks) in extended.items():
        offset = 0
        assembled = bytearray()
        valid = True
        for chunk_offset in sorted(chunks):
            if chunk_offset != offset:
                valid = False
                break
            assembled.extend(chunks[chunk_offset])
            offset += len(chunks[chunk_offset])
        if valid and offset == total_length:
            assembled_bytes = bytes(assembled)
            reference = references.get(guid)
            if reference is not None and (
                reference[0] != total_length
                or hashlib.sha256(assembled_bytes).hexdigest() != reference[1]
            ):
                warnings.append("Adobe Extended XMP reference hash mismatch was ignored")
                continue
            if hashlib.md5(assembled_bytes).hexdigest().upper() != guid:
                warnings.append("Adobe Extended XMP GUID hash mismatch was ignored")
                continue
            packets.append(assembled_bytes)
        else:
            warnings.append("incomplete Adobe Extended XMP payload was ignored")
    for packet in packets:
        envelope = _decode_metadata_envelope(packet)
        if envelope is not None:
            return envelope, warnings
        decoded = _xmp_payload_from_packet(packet)
        if decoded is not None:
            envelope = _decode_metadata_envelope(decoded)
            if envelope is not None:
                return envelope, warnings
    return None, warnings


def _decode_exif_text(value: Any) -> str | None:
    if isinstance(value, str):
        return _bounded_text(value)
    if isinstance(value, bytes):
        for encoding in ("utf-8", "ascii", "latin-1"):
            try:
                return _bounded_text(value.rstrip(b"\x00").decode(encoding))
            except UnicodeDecodeError:
                continue
    return None


def _user_comment(raw: bytes | None) -> str | None:
    if not raw or len(raw) < 8:
        return None
    prefix, content = raw[:8], raw[8:]
    try:
        if prefix == b"ASCII\x00\x00\x00":
            value = content.rstrip(b"\x00").decode("ascii")
        elif prefix == b"UNICODE\x00":
            value = content.rstrip(b"\x00").decode("utf-16-be")
        else:
            return None
    except UnicodeDecodeError:
        return None
    bounded = _bounded_text(value)
    if bounded is None or _UNSAFE_METADATA_VALUE.search(bounded) or _UNSAFE_METADATA_KEY.search(bounded):
        return None
    return bounded


def _encode_user_comment(value: str, *, ascii_only: bool) -> bytes:
    if ascii_only:
        normalized = value.encode("ascii", errors="backslashreplace")
        return b"ASCII\x00\x00\x00" + normalized
    return b"UNICODE\x00" + value.encode("utf-16-be")


def _looks_like_novelai_comment(value: str | None) -> bool:
    if not value:
        return False
    try:
        parsed = json.loads(value)
    except Exception:
        return False
    return isinstance(parsed, dict) and any(
        key in parsed
        for key in (
            "prompt",
            "uc",
            "steps",
            "sampler",
            "signed_hash",
            "width",
            "height",
        )
    )


def _png_text(image: Image.Image) -> tuple[dict[str, str], list[str]]:
    candidates: dict[str, Any] = {}
    raw_text = getattr(image, "text", None)
    if isinstance(raw_text, dict):
        candidates.update(raw_text)
    for key, value in image.info.items():
        if isinstance(key, str) and isinstance(value, str):
            candidates.setdefault(key, value)

    result: dict[str, str] = {}
    warnings: list[str] = []
    total = 0
    for key, value in candidates.items():
        safe = _bounded_text(value)
        if safe is None:
            warnings.append(f"metadata text field {key!r} exceeded the preservation limit")
            continue
        size = len(key.encode("utf-8", errors="replace")) + len(
            safe.encode("utf-8", errors="replace")
        )
        if total + size > _MAX_TEXT_TOTAL_BYTES:
            warnings.append("metadata text total exceeded the preservation limit")
            break
        result[str(key)] = safe
        total += size
    return result, warnings


def _exif_bytes(image: Image.Image) -> bytes | None:
    raw = image.info.get("exif")
    if isinstance(raw, bytes) and raw:
        safe_exif, warnings = _load_exif(raw)
        if warnings:
            return None
        try:
            payload = safe_exif.tobytes()
        except (OSError, ValueError, TypeError, KeyError):
            return None
        return payload or None
    try:
        exif = image.getexif()
        if exif:
            payload = exif.tobytes()
            if payload:
                safe_exif, warnings = _load_exif(payload)
                if warnings:
                    return None
                try:
                    safe_payload = safe_exif.tobytes()
                except (OSError, ValueError, TypeError, KeyError):
                    return None
                return safe_payload or None
    except (OSError, ValueError, TypeError):
        return None
    return None


def _extract_exif_metadata(
    image: Image.Image,
    exif_bytes: bytes | None,
) -> tuple[dict[str, str], str | None, dict[str, str], list[str]]:
    comfy: dict[str, str] = {}
    a1111: str | None = None
    novelai: dict[str, str] = {}
    warnings: list[str] = []

    try:
        exif = image.getexif()
    except Exception:
        exif = None

    if exif:
        # ComfyUI WebP uses Model for prompt and descending 0th-IFD tags for
        # extra_pnginfo.  Parse only key:JSON-shaped values so ordinary camera
        # Make/Model strings are not mistaken for workflow data.
        for _tag, raw_value in exif.items():
            text = _decode_exif_text(raw_value)
            if not text or ":" not in text:
                continue
            key, raw = text.split(":", 1)
            if not key or len(key) > 80:
                continue
            if key in {"prompt", "workflow"}:
                comfy[key] = raw
                continue
            try:
                json.loads(raw)
            except (OSError, ValueError, TypeError, KeyError):
                continue
            if all(char.isalnum() or char in "_.-" for char in key):
                comfy.setdefault(key, raw)

        for tag, key in (
            (ExifBase.DocumentName, "Title"),
            (ExifBase.ImageDescription, "Description"),
            (ExifBase.Software, "Source"),
            (ExifBase.Artist, "Artist"),
            (ExifBase.Copyright, "Copyright"),
        ):
            if tag in exif:
                value = _decode_exif_text(exif[tag])
                if value:
                    novelai[key] = value

    user_comment: str | None = None
    if exif:
        try:
            sub_ifd = exif.get_ifd(ExifIFD.Exif)
            raw_comment = sub_ifd.get(ExifBase.UserComment) if sub_ifd else None
            if isinstance(raw_comment, bytes):
                user_comment = _user_comment(raw_comment)
        except Exception:
            warnings.append("generic EXIF could not be parsed completely")

    if user_comment:
        if _looks_like_novelai_comment(user_comment):
            novelai["Comment"] = user_comment
        else:
            a1111 = user_comment

    if "Comment" not in novelai:
        # NovelAI explicitly reads the EXIF sub-IFD.  Pillow can sometimes
        # expose it even when piexif rejected unrelated malformed tags.
        try:
            if exif:
                sub_ifd = exif.get_ifd(ExifIFD.Exif)
                raw_comment = sub_ifd.get(ExifBase.UserComment) if sub_ifd else None
                if isinstance(raw_comment, bytes):
                    candidate = _user_comment(raw_comment)
                    if _looks_like_novelai_comment(candidate):
                        novelai["Comment"] = candidate or ""
                    elif candidate and a1111 is None:
                        a1111 = candidate
        except Exception:
            pass

    if "Comment" not in novelai:
        # Do not classify ordinary EXIF camera fields as NovelAI.
        novelai = {}

    return comfy, a1111, novelai, warnings


def extract_image_metadata(image: Image.Image) -> ImageMetadataBundle:
    text, warnings = _png_text(image)
    envelope, envelope_warnings = _read_generation_envelope(image)
    warnings.extend(envelope_warnings)
    exif_bytes = _exif_bytes(image)
    exif_comfy, exif_a1111, exif_novelai, exif_warnings = _extract_exif_metadata(
        image,
        exif_bytes,
    )
    warnings.extend(exif_warnings)

    comfy: dict[str, str] = dict(exif_comfy)
    for key in ("prompt", "workflow"):
        value = text.get(key)
        if value is not None:
            comfy[key] = value

    envelope_metadata = envelope.get("metadata", {}) if envelope else {}
    if isinstance(envelope_metadata, Mapping):
        envelope_comfy = envelope_metadata.get("comfyui")
        if isinstance(envelope_comfy, Mapping):
            comfy.update(
                {
                    str(key): value
                    for key, value in envelope_comfy.items()
                    if isinstance(key, str) and isinstance(value, str)
                }
            )
        envelope_text = envelope_metadata.get("text")
        if isinstance(envelope_text, Mapping):
            text = {
                **{
                    str(key): value
                    for key, value in envelope_text.items()
                    if isinstance(key, str) and isinstance(value, str)
                },
                **text,
            }

    a1111 = text.get("parameters") or exif_a1111
    if isinstance(envelope_metadata, Mapping):
        envelope_a1111 = envelope_metadata.get("automatic1111")
        if isinstance(envelope_a1111, Mapping) and isinstance(envelope_a1111.get("parameters"), str):
            a1111 = a1111 or envelope_a1111["parameters"]

    novelai = dict(exif_novelai)
    comment = text.get("Comment")
    has_nai_text = _looks_like_novelai_comment(comment) and any(
        key in text for key in ("Software", "Source", "Description")
    )
    if has_nai_text:
        for key in _NOVELAI_TEXT_KEYS:
            value = text.get(key)
            if value is not None:
                novelai[key] = value
    if isinstance(envelope_metadata, Mapping):
        envelope_novelai = envelope_metadata.get("novelai")
        if isinstance(envelope_novelai, Mapping):
            novelai.update(
                {
                    str(key): value
                    for key, value in envelope_novelai.items()
                    if isinstance(key, str) and isinstance(value, str)
                }
            )

    detected: list[str] = []
    if comfy:
        detected.append("comfyui")
    if a1111:
        detected.append("automatic1111")
    if novelai:
        detected.append("novelai")
    studio = {}
    if isinstance(envelope_metadata, Mapping):
        studio = _flatten_flux3_studio_projection(_safe_metadata_mapping(envelope_metadata.get("generation_studio")))
        if studio:
            detected.append("generation_studio")

    icc = image.info.get("icc_profile")
    icc_profile = icc if isinstance(icc, bytes) and icc else None
    xmp_value = image.info.get("xmp") or image.info.get("XML:com.adobe.xmp")
    if isinstance(xmp_value, str):
        xmp = xmp_value.encode("utf-8")
    elif isinstance(xmp_value, bytes):
        xmp = xmp_value
    else:
        xmp = None
    if xmp:
        if len(xmp) > _MAX_TEXT_ITEM_BYTES:
            warnings.append("XMP metadata exceeded the preservation limit")
            xmp = None
        elif not _safe_xmp_packet(xmp):
            xmp = None
    if envelope and isinstance(envelope.get("xmp_b64"), str):
        try:
            original_xmp = base64.b64decode(envelope["xmp_b64"].encode("ascii"), validate=True)
        except (UnicodeEncodeError, ValueError):
            original_xmp = None
        if isinstance(original_xmp, bytes) and original_xmp:
            xmp = original_xmp

    return ImageMetadataBundle(
        text=text,
        comfy=comfy,
        a1111_parameters=a1111,
        novelai=novelai,
        exif_bytes=exif_bytes,
        icc_profile=icc_profile,
        xmp=xmp,
        detected=tuple(detected),
        warnings=tuple(dict.fromkeys(warnings)),
        studio=studio,
    )


def _load_exif(raw: bytes | None) -> tuple[Image.Exif, list[str]]:
    exif = Image.Exif()
    if not raw:
        return exif, []
    try:
        probe = raw.decode("latin-1")
    except UnicodeDecodeError:
        probe = ""
    if _UNSAFE_METADATA_KEY.search(probe) or _UNSAFE_METADATA_VALUE.search(probe):
        return exif, ["generic EXIF contained unsafe metadata"]
    try:
        exif.load(raw)
        for value in exif.values():
            text = _decode_exif_text(value)
            if text and (_UNSAFE_METADATA_KEY.search(text) or _UNSAFE_METADATA_VALUE.search(text)):
                return Image.Exif(), ["generic EXIF contained unsafe metadata"]
        try:
            sub_ifd = exif.get_ifd(ExifIFD.Exif)
            raw_comment = sub_ifd.get(ExifBase.UserComment) if sub_ifd else None
            if isinstance(raw_comment, bytes) and _user_comment(raw_comment) is None:
                return Image.Exif(), ["generic EXIF contained unsafe metadata"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return exif, []
    except Exception:
        return Image.Exif(), ["generic EXIF could not be preserved"]


def _canonical_novelai_comment(value: str) -> str:
    try:
        parsed = json.loads(value)
    except Exception:
        return value.encode("ascii", errors="backslashreplace").decode("ascii")
    return json.dumps(parsed, ensure_ascii=True, separators=(",", ":"))


def _build_exif(
    bundle: ImageMetadataBundle,
    *,
    target: str,
) -> tuple[bytes | None, set[str], set[str], list[str]]:
    exif, warnings = _load_exif(bundle.exif_bytes)
    comfy = _safe_adapter_mapping(bundle.comfy)
    novelai = _safe_adapter_mapping(bundle.novelai)
    a1111_parameters = _safe_metadata_value(bundle.a1111_parameters)
    embedded: set[str] = set()
    sidecar: set[str] = set()

    if target == "webp" and novelai:
        mapping = {
            "Title": ExifBase.DocumentName,
            "Description": ExifBase.ImageDescription,
            "Artist": ExifBase.Artist,
            "Copyright": ExifBase.Copyright,
        }
        for key, tag in mapping.items():
            if key in novelai and tag not in exif:
                exif[tag] = novelai[key]
        source = novelai.get("Source") or novelai.get("Software")
        if source and ExifBase.Software not in exif:
            exif[ExifBase.Software] = source
        comment = novelai.get("Comment")
        if comment:
            sub_ifd = exif.get_ifd(ExifIFD.Exif)
            if ExifBase.UserComment not in sub_ifd:
                sub_ifd[ExifBase.UserComment] = _encode_user_comment(
                    _canonical_novelai_comment(comment),
                    ascii_only=True,
                )
        embedded.add("novelai")
        exif_source_key = "Source" if "Source" in novelai else "Software"
        unmapped = sorted(
            key
            for key in novelai
            if key not in _NOVELAI_WEBP_EXIF_KEYS and key != exif_source_key
        )
        if unmapped:
            # Real NovelAI PNGs carry both Software and Source plus
            # Generation_time.  Keep the complete text set in the related
            # sidecar instead of silently dropping fields without an EXIF slot.
            sidecar.add("novelai")
            warnings.append(
                "NovelAI metadata fields without a WebP EXIF slot were preserved "
                "in the related metadata sidecar: " + ", ".join(unmapped)
            )

    if isinstance(a1111_parameters, str) and a1111_parameters:
        if target == "webp" and novelai:
            # Both conventions own EXIF UserComment. Preserve NovelAI's slot
            # and keep A1111 in the related sidecar.
            sidecar.add("automatic1111")
        else:
            sub_ifd = exif.get_ifd(ExifIFD.Exif)
            if ExifBase.UserComment not in sub_ifd:
                sub_ifd[ExifBase.UserComment] = _encode_user_comment(
                    a1111_parameters,
                    ascii_only=False,
                )
                embedded.add("automatic1111")
            else:
                sidecar.add("automatic1111")

    if target == "jpeg":
        compatibility = (
            ("prompt", ExifBase.Model),
            ("workflow", ExifBase.Make),
        )
        for key, tag in compatibility:
            value = comfy.get(key)
            if isinstance(value, str) and len(value.encode("utf-8")) <= _JPEG_COMPAT_TEXT_MAX:
                exif[tag] = f"{key}:{value}"
        if isinstance(a1111_parameters, str) and len(a1111_parameters.encode("utf-8")) <= _JPEG_COMPAT_TEXT_MAX:
            sub_ifd = exif.get_ifd(ExifIFD.Exif)
            sub_ifd[ExifBase.UserComment] = _encode_user_comment(
                a1111_parameters,
                ascii_only=False,
            )
        if novelai:
            mapping = {
                "Title": ExifBase.DocumentName,
                "Description": ExifBase.ImageDescription,
                "Source": ExifBase.Software,
                "Software": ExifBase.Software,
                "Artist": ExifBase.Artist,
                "Copyright": ExifBase.Copyright,
            }
            for key, tag in mapping.items():
                value = novelai.get(key)
                if isinstance(value, str) and len(value.encode("utf-8")) <= _JPEG_COMPAT_TEXT_MAX:
                    exif[tag] = value
            comment = novelai.get("Comment")
            if isinstance(comment, str) and len(comment.encode("utf-8")) <= _JPEG_COMPAT_TEXT_MAX:
                sub_ifd = exif.get_ifd(ExifIFD.Exif)
                sub_ifd[ExifBase.UserComment] = _encode_user_comment(
                    _canonical_novelai_comment(comment),
                    ascii_only=True,
                )
        embedded.update(
            adapter
            for adapter, present in (
                ("comfyui", bool(comfy)),
                ("automatic1111", bool(a1111_parameters)),
                ("novelai", bool(novelai)),
            )
            if present
        )

    if target == "webp" and comfy:
        try:
            prompt = comfy.get("prompt")
            if prompt is not None and 0x0110 not in exif:
                exif[0x0110] = f"prompt:{prompt}"
            extras = [
                (key, value)
                for key, value in comfy.items()
                if key != "prompt"
            ]
            if novelai:
                workflow = comfy.get("workflow")
                if workflow is not None and 0x010F not in exif:
                    exif[0x010F] = f"workflow:{workflow}"
                if any(key != "workflow" for key, _value in extras):
                    sidecar.add("comfyui")
            else:
                tag = 0x010F
                for key, value in extras:
                    while tag in exif and tag >= 0x0100:
                        tag -= 1
                    if tag < 0x0100:
                        sidecar.add("comfyui")
                        break
                    exif[tag] = f"{key}:{value}"
                    tag -= 1
            embedded.add("comfyui")
        except Exception:
            sidecar.add("comfyui")
            warnings.append("ComfyUI EXIF overlay failed; metadata was moved to sidecar")

    try:
        # Pillow keeps a newly-created Exif sub-IFD in its internal IFD cache
        # without making the top-level mapping truthy until serialization.
        # A1111 metadata can therefore consist only of Exif/UserComment.
        # Serialize whenever this function embedded AI metadata, even if the
        # top-level EXIF mapping is otherwise empty.
        payload = exif.tobytes() if (exif or embedded) else None
        if payload and (
            (target == "jpeg" and len(payload) > _JPEG_APP1_MAX_DATA)
            or (target == "webp" and len(payload) > _MAX_METADATA_BYTES)
        ):
            payload = None
            warnings.append(
                "EXIF exceeded the JPEG APP1 limit; XMP remains authoritative"
                if target == "jpeg"
                else "EXIF exceeded the WebP preservation limit"
            )
    except Exception:
        payload = None
        warnings.append("EXIF serialization failed; AI EXIF overlay was omitted")
    return payload, embedded, sidecar, warnings


def _build_pnginfo(
    bundle: ImageMetadataBundle,
    *,
    xmp: bytes | None = None,
) -> tuple[PngImagePlugin.PngInfo | None, set[str]]:
    values = {
        key: value
        for key, value in _safe_adapter_mapping(bundle.text).items()
        if str(key).lower() not in {"xmp", "xml:com.adobe.xmp"}
    }
    values.update(_safe_adapter_mapping(bundle.comfy))
    if bundle.a1111_parameters is not None:
        safe_a1111 = _safe_metadata_value(bundle.a1111_parameters)
        if isinstance(safe_a1111, str):
            values["parameters"] = safe_a1111
    values.update(_safe_adapter_mapping(bundle.novelai))
    if xmp and "XML:com.adobe.xmp" not in values:
        try:
            values["XML:com.adobe.xmp"] = xmp.decode("utf-8")
        except UnicodeDecodeError:
            pass
    if not values:
        return None, set()
    pnginfo = PngImagePlugin.PngInfo()
    for key, value in values.items():
        if isinstance(key, str) and isinstance(value, str):
            pnginfo.add_text(key, value)
    embedded: set[str] = set()
    if _safe_adapter_mapping(bundle.comfy):
        embedded.add("comfyui")
    if isinstance(_safe_metadata_value(bundle.a1111_parameters), str):
        embedded.add("automatic1111")
    if _safe_adapter_mapping(bundle.novelai):
        embedded.add("novelai")
    if _safe_metadata_mapping(bundle.studio):
        embedded.add("generation_studio")
    return pnginfo, embedded


def _sidecar_payload(
    bundle: ImageMetadataBundle,
    adapters: set[str],
    *,
    source_checksum: str,
) -> bytes:
    metadata: dict[str, Any] = {}
    if "comfyui" in adapters and bundle.comfy:
        metadata["comfyui"] = _safe_adapter_mapping(bundle.comfy)
    if "automatic1111" in adapters and bundle.a1111_parameters is not None:
        safe_parameters = _safe_metadata_value(bundle.a1111_parameters)
        if isinstance(safe_parameters, str):
            metadata["automatic1111"] = {"parameters": safe_parameters}
    if "novelai" in adapters and bundle.novelai:
        metadata["novelai"] = _safe_adapter_mapping(bundle.novelai)
    studio = _flatten_flux3_studio_projection(_safe_metadata_mapping(bundle.studio))
    if studio:
        metadata["generation_studio"] = studio
    return json.dumps(
        {
            "schema": "generation-studio-image-metadata/v1",
            "source_checksum": source_checksum,
            "metadata": metadata,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def plan_metadata_write(
    bundle: ImageMetadataBundle,
    *,
    target: str,
    source_checksum: str,
    preserve: bool,
) -> MetadataWritePlan:
    if not preserve:
        return MetadataWritePlan(
            pnginfo=None,
            exif_bytes=None,
            icc_profile=bundle.icc_profile,
            xmp=None,
            detected=bundle.detected,
            embedded=(),
            sidecars=(),
            warnings=(),
        )

    warnings = list(bundle.warnings)
    warnings.extend(_metadata_safety_warnings(bundle))
    safe_exif_bytes: bytes | None = None
    if bundle.exif_bytes:
        safe_exif, exif_warnings = _load_exif(bundle.exif_bytes)
        warnings.extend(exif_warnings)
        if not exif_warnings:
            try:
                safe_exif_bytes = safe_exif.tobytes() or None
            except (OSError, ValueError, TypeError, KeyError):
                warnings.append("generic EXIF could not be preserved")
    sidecar_adapters: set[str] = set()
    xmp: bytes | None = None
    extended_xmp: bytes | None = None
    try:
        xmp, extended_xmp, _guid = _xmp_artifacts(bundle, source_checksum=source_checksum)
    except ValueError as exc:
        warnings.append(str(exc))
        xmp = None
    if target == "png":
        pnginfo, embedded = _build_pnginfo(bundle, xmp=extended_xmp or xmp)
        exif_bytes = safe_exif_bytes
        if _metadata_has_content(bundle):
            embedded.update(
                adapter
                for adapter, present in (
                    ("comfyui", bool(_safe_adapter_mapping(bundle.comfy))),
                    (
                        "automatic1111",
                        isinstance(_safe_metadata_value(bundle.a1111_parameters), str),
                    ),
                    ("novelai", bool(_safe_adapter_mapping(bundle.novelai))),
                    ("generation_studio", bool(_safe_metadata_mapping(bundle.studio))),
                )
                if present
            )
    else:
        pnginfo = None
        exif_bytes, embedded, sidecar_adapters, exif_warnings = _build_exif(
            bundle,
            target=target,
        )
        warnings.extend(exif_warnings)
        if _metadata_has_content(bundle):
            embedded.update(
                adapter
                for adapter, present in (
                    ("comfyui", bool(_safe_adapter_mapping(bundle.comfy))),
                    (
                        "automatic1111",
                        isinstance(_safe_metadata_value(bundle.a1111_parameters), str),
                    ),
                    ("novelai", bool(_safe_adapter_mapping(bundle.novelai))),
                    ("generation_studio", bool(_safe_metadata_mapping(bundle.studio))),
                )
                if present
            )

    sidecars: tuple[MetadataSidecar, ...] = ()
    if sidecar_adapters and target != "jpeg":
        sidecars = (
            MetadataSidecar(
                role="generation_metadata",
                payload=_sidecar_payload(
                    bundle,
                    sidecar_adapters,
                    source_checksum=source_checksum,
                ),
            ),
        )

    return MetadataWritePlan(
        pnginfo=pnginfo,
        exif_bytes=exif_bytes,
        icc_profile=bundle.icc_profile,
        xmp=(extended_xmp or xmp) if target == "webp" else xmp,
        detected=bundle.detected,
        embedded=tuple(sorted(embedded)),
        sidecars=sidecars,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def _jpeg_app1(data: bytes) -> bytes:
    if not data or len(data) > _JPEG_APP1_MAX_DATA:
        raise ValueError("JPEG APP1 metadata exceeds the segment limit")
    return b"\xff\xe1" + struct.pack(">H", len(data) + 2) + data


def _jpeg_metadata_segments(
    bundle: ImageMetadataBundle,
    *,
    source_checksum: str,
) -> list[bytes]:
    standard, extended, guid = _xmp_artifacts(bundle, source_checksum=source_checksum)
    exif_bytes, _embedded, _sidecar, _warnings = _build_exif(bundle, target="jpeg")
    segments: list[bytes] = []
    if exif_bytes:
        segments.append(_jpeg_app1(exif_bytes))
    if standard:
        segments.append(_jpeg_app1(_XMP_STANDARD_IDENTIFIER + standard))
    if extended and guid:
        total_length = len(extended)
        chunk_size = _JPEG_APP1_MAX_DATA - len(_XMP_EXTENDED_IDENTIFIER) - 32 - 8
        for offset in range(0, total_length, chunk_size):
            chunk = extended[offset:offset + chunk_size]
            data = (
                _XMP_EXTENDED_IDENTIFIER
                + guid.encode("ascii")
                + struct.pack(">II", total_length, offset)
                + chunk
            )
            segments.append(_jpeg_app1(data))
    return segments


def _jpeg_header_without_own_xmp(
    content: bytes,
    *,
    own_exif: bytes | None = None,
) -> tuple[bytes, bytes]:
    if len(content) < 2 or content[:2] != b"\xff\xd8":
        raise ValueError("JPEG metadata embedding requires a JPEG payload")
    retained: list[bytes] = []
    own_extended_guids: set[bytes] = set()
    position = 2
    first_frame = len(content)
    while position + 4 <= len(content) and content[position] == 0xFF:
        marker_start = position
        while position < len(content) and content[position] == 0xFF:
            position += 1
        if position >= len(content):
            break
        marker = content[position]
        position += 1
        if marker in {0xD8, 0xD9} or 0xD0 <= marker <= 0xD7:
            first_frame = marker_start
            break
        if marker == 0xDA or position + 2 > len(content):
            first_frame = marker_start
            break
        length = struct.unpack(">H", content[position:position + 2])[0]
        end = position + length
        if length < 2 or end > len(content):
            first_frame = marker_start
            break
        data = content[position + 2:end]
        segment = content[marker_start:end]
        if own_exif and marker == 0xE1 and data == own_exif:
            position = end
            continue
        if marker == 0xE1 and data.startswith(_XMP_STANDARD_IDENTIFIER):
            packet = data[len(_XMP_STANDARD_IDENTIFIER):]
            if _XMP_NS.encode("ascii") in packet:
                reference = _xmp_extended_reference(packet)
                if reference is not None:
                    own_extended_guids.add(reference[0].encode("ascii"))
                position = end
                continue
        if marker == 0xE1 and data.startswith(_XMP_EXTENDED_IDENTIFIER):
            guid_start = len(_XMP_EXTENDED_IDENTIFIER)
            guid = data[guid_start:guid_start + 32]
            if guid in own_extended_guids:
                position = end
                continue
        retained.append(segment)
        position = end
    else:
        first_frame = position
    return b"\xff\xd8" + b"".join(retained), content[first_frame:]


def embed_jpeg_metadata(
    content: bytes,
    bundle: ImageMetadataBundle,
    *,
    source_checksum: str,
) -> bytes:
    if not isinstance(content, bytes) or len(content) < 2 or content[:2] != b"\xff\xd8":
        raise ValueError("JPEG metadata embedding requires a JPEG payload")
    if len(content) > 128 * 1024 * 1024:
        raise ValueError("JPEG payload exceeds the image tool byte limit")
    segments = _jpeg_metadata_segments(bundle, source_checksum=source_checksum)
    if not segments:
        return content
    own_exif = None
    if segments and segments[0].startswith(b"\xff\xe1"):
        segment_length = struct.unpack(">H", segments[0][2:4])[0]
        segment_data = segments[0][4:2 + segment_length]
        if segment_data.startswith(b"Exif\x00\x00"):
            own_exif = segment_data
    header, remainder = _jpeg_header_without_own_xmp(content, own_exif=own_exif)
    return header + b"".join(segments) + remainder


__all__ = [
    "ImageMetadataBundle",
    "MetadataSidecar",
    "MetadataWritePlan",
    "embed_jpeg_metadata",
    "extract_image_metadata",
    "plan_metadata_write",
]
