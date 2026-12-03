"""Local prompt-corpus scanner for reusable Prompt Component extraction.

The scanner reads PNG text chunks, NovelAI Comment JSON, AUTOMATIC1111
parameters, and sidecar files.  It never copies raw prompt dumps into Git.
Reports keep counts, token frequencies, and sanitized directory stats only.
Disallowed-subject tags are counted then excluded from adopted candidates.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import unicodedata
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})
SIDECAR_SUFFIXES = frozenset({".txt", ".json", ".caption", ".yaml", ".yml"})
TOKEN_SPLIT = re.compile(r"\s*,\s*")
WEIGHT_RE = re.compile(
    r"^(?:\{+|\[+|\(+)?\s*(.+?)\s*(?:\}+|\]+|\)+)?(?:\s*[:=]\s*[-+]?\d+(?:\.\d+)?)?$"
)
BRACE_STRIP = re.compile(r"^[\{\[\(]+|[\}\]\)]+$")
WHITESPACE_RE = re.compile(r"\s+")
DISALLOWED_SUBJECT = re.compile(
    r"\b(?:loli|loli[sz]e|shota|shotacon|lolicon|child|children|infant|toddler|"
    r"underage|under[\s-]?age|little[\s-]?girl|little[\s-]?boy|kid|kids|"
    r"preteen|pre-teen|young[\s-]?child)\b",
    re.I,
)
QUALITY_TOKENS = frozenset(
    {
        "masterpiece",
        "best quality",
        "amazing quality",
        "very aesthetic",
        "absurdres",
        "highres",
        "newest",
        "newest",
        "year 2023",
        "year 2024",
        "year 2025",
        "year 2026",
        "ai-generated",
        "stable diffusion",
        "novelai",
    }
)
SYNONYM_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("looking at viewer", ("eye contact", "looking toward viewer", "looking to viewer", "staring at viewer", "gaze at viewer")),
    ("from below", ("low angle", "low-angle", "worm's eye view", "worms eye view")),
    ("from above", ("high angle", "high-angle", "bird's eye view", "birds eye view", "top-down")),
    ("cowboy shot", ("cowboy-shot", "thigh-up", "thighs up", "waist-up adjacent")),
    ("upper body", ("bust shot", "bust", "chest-up")),
    ("full body", ("full-body", "whole body", "full figure")),
    ("close-up", ("close up", "closeup", "face close-up")),
    ("blush", ("blushing", "flushed", "flushed face")),
    ("open mouth", ("mouth open", "parted lips")),
    ("closed mouth", ("mouth closed", "lips closed")),
    ("smile", ("smiling", "gentle smile", "soft smile")),
    ("bedroom", ("in bedroom", "on bed", "bed room")),
    ("bathroom", ("in bathroom", "bath room")),
    ("shower", ("in shower", "taking a shower")),
    ("nude", ("naked", "completely nude", "fully nude")),
    ("lingerie", ("sexy lingerie", "lace lingerie")),
    ("panties", ("underwear", "undies")),
    ("bra", ("brassiere",)),
    ("from behind", ("rear view", "back view", "seen from behind")),
    ("from side", ("side view", "profile view", "side profile")),
    ("sitting", ("sit", "seated")),
    ("lying", ("lying down", "lying on back", "on back")),
    ("kneeling", ("on knees", "seiza")),
    ("1girl", ("1 girl", "one girl", "solo girl")),
    ("2girls", ("2 girls", "two girls")),
    ("1boy", ("1 boy", "one boy")),
    ("hetero", ("male/female", "mf")),
    ("yuri", ("girls love", "female/female", "ff")),
    ("yaoi", ("boys love", "male/male", "mm")),
    ("pov", ("point of view", "first person", "viewer pov")),
    ("night", ("at night", "nighttime", "night time")),
    ("indoors", ("indoor", "interior")),
    ("outdoors", ("outdoor", "outside")),
)

_SYNONYM_LOOKUP: dict[str, str] = {}
for canonical, aliases in SYNONYM_GROUPS:
    _SYNONYM_LOOKUP[canonical] = canonical
    for alias in aliases:
        _SYNONYM_LOOKUP[alias] = canonical


@dataclass(frozen=True)
class ExtractedPrompt:
    source_kind: str
    positive: str
    negative: str = ""
    software: str = ""
    directory: str = ""
    disallowed: bool = False


@dataclass
class CorpusReport:
    roots: list[str]
    files_seen: int = 0
    images_seen: int = 0
    png_seen: int = 0
    prompts_extracted: int = 0
    prompts_with_negative: int = 0
    sidecar_prompts: int = 0
    png_text_prompts: int = 0
    filename_prompts: int = 0
    disallowed_excluded: int = 0
    extract_failures: int = 0
    by_extension: dict[str, int] = field(default_factory=dict)
    by_directory: dict[str, int] = field(default_factory=dict)
    by_software: dict[str, int] = field(default_factory=dict)
    token_counts: Counter[str] = field(default_factory=Counter)
    grouped_token_counts: Counter[str] = field(default_factory=Counter)
    negative_token_counts: Counter[str] = field(default_factory=Counter)
    pair_counts: Counter[str] = field(default_factory=Counter)

    def to_sanitized_dict(self, *, top_n: int = 80) -> dict[str, Any]:
        return {
            "roots": list(self.roots),
            "files_seen": self.files_seen,
            "images_seen": self.images_seen,
            "png_seen": self.png_seen,
            "prompts_extracted": self.prompts_extracted,
            "prompts_with_negative": self.prompts_with_negative,
            "sidecar_prompts": self.sidecar_prompts,
            "png_text_prompts": self.png_text_prompts,
            "filename_prompts": self.filename_prompts,
            "disallowed_excluded": self.disallowed_excluded,
            "extract_failures": self.extract_failures,
            "by_extension": dict(sorted(self.by_extension.items(), key=lambda item: (-item[1], item[0]))),
            "by_directory": dict(sorted(self.by_directory.items(), key=lambda item: (-item[1], item[0]))[:40]),
            "by_software": dict(sorted(self.by_software.items(), key=lambda item: (-item[1], item[0]))),
            "top_tokens": self.token_counts.most_common(top_n),
            "top_grouped_tokens": self.grouped_token_counts.most_common(top_n),
            "top_negative_tokens": self.negative_token_counts.most_common(40),
            "top_token_pairs": self.pair_counts.most_common(40),
            "synonym_groups": {canonical: list(aliases) for canonical, aliases in SYNONYM_GROUPS},
        }


def normalize_token(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).strip().casefold()
    text = BRACE_STRIP.sub("", text)
    match = WEIGHT_RE.match(text)
    if match:
        text = match.group(1).strip()
    text = WHITESPACE_RE.sub(" ", text).strip(" _-")
    return text


def tokenize_prompt(value: str) -> list[str]:
    if not value:
        return []
    tokens: list[str] = []
    seen: set[str] = set()
    for raw in TOKEN_SPLIT.split(value.replace("\n", ",")):
        token = normalize_token(raw)
        if not token or token in QUALITY_TOKENS or len(token) > 80:
            continue
        if token in seen:
            continue
        seen.add(token)
        tokens.append(token)
    return tokens


def group_token(token: str) -> str:
    return _SYNONYM_LOOKUP.get(token, token)


def _decode_png_text(kind: bytes, payload: bytes) -> tuple[str, str] | None:
    try:
        if kind == b"tEXt":
            key, _, rest = payload.partition(b"\x00")
            return key.decode("latin-1"), rest.decode("utf-8", "replace")
        if kind == b"zTXt":
            key, _, rest = payload.partition(b"\x00")
            if not rest:
                return None
            method, compressed = rest[0], rest[1:]
            text = zlib.decompress(compressed).decode("utf-8", "replace") if method == 0 else compressed.decode("utf-8", "replace")
            return key.decode("latin-1"), text
        if kind == b"iTXt":
            key, _, rest = payload.partition(b"\x00")
            if len(rest) < 3:
                return None
            compressed_flag, compress_method = rest[0], rest[1]
            rest = rest[2:]
            _, _, rest = rest.partition(b"\x00")  # language
            _, _, rest = rest.partition(b"\x00")  # translated keyword
            text_bytes = zlib.decompress(rest) if compressed_flag == 1 and compress_method == 0 else rest
            return key.decode("utf-8", "replace"), text_bytes.decode("utf-8", "replace")
    except (ValueError, zlib.error, UnicodeError):
        return None
    return None


def iter_png_text_chunks(path: Path) -> Iterator[tuple[str, str]]:
    with path.open("rb") as handle:
        signature = handle.read(8)
        if signature != PNG_SIGNATURE:
            return
        while True:
            header = handle.read(8)
            if len(header) < 8:
                break
            length, ctype = struct.unpack(">I4s", header)
            if length > 16_000_000:
                break
            data = handle.read(length)
            handle.read(4)
            if len(data) < length:
                break
            if ctype in {b"tEXt", b"zTXt", b"iTXt"}:
                decoded = _decode_png_text(ctype, data)
                if decoded:
                    yield decoded
            if ctype == b"IEND":
                break


def _from_novelai_comment(payload: str) -> tuple[str, str] | None:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, Mapping):
        return None
    prompt = str(data.get("prompt") or data.get("v4_prompt") or "")
    if isinstance(data.get("v4_prompt"), Mapping):
        caption = data["v4_prompt"].get("caption")
        if isinstance(caption, Mapping):
            prompt = str(caption.get("base_caption") or prompt)
            char_captions = caption.get("char_captions") or []
            extras = [
                str(item.get("char_caption") or "")
                for item in char_captions
                if isinstance(item, Mapping)
            ]
            prompt = ", ".join(part for part in [prompt, *extras] if part)
        else:
            prompt = str(caption or prompt)
    negative = str(data.get("uc") or data.get("negative_prompt") or data.get("v4_negative_prompt") or "")
    if isinstance(data.get("v4_negative_prompt"), Mapping):
        caption = data["v4_negative_prompt"].get("caption")
        if isinstance(caption, Mapping):
            negative = str(caption.get("base_caption") or negative)
        else:
            negative = str(caption or negative)
    if not prompt.strip() and not negative.strip():
        return None
    return prompt.strip(), negative.strip()


def _from_a1111_parameters(payload: str) -> tuple[str, str] | None:
    text = payload.replace("\r\n", "\n")
    if "Negative prompt:" in text:
        positive, rest = text.split("Negative prompt:", 1)
        negative = rest.split("\n", 1)[0] if "\nSteps:" in rest or "\n" in rest else rest
        if "\nSteps:" in rest:
            negative = rest.split("\nSteps:", 1)[0]
        elif "\n" in rest:
            first, remainder = rest.split("\n", 1)
            negative = first if ":" not in remainder.split("\n", 1)[0] else first
        return positive.strip(), negative.strip()
    first_line, _, _ = text.partition("\nSteps:")
    prompt = first_line.strip()
    return (prompt, "") if prompt else None


def extract_from_png(path: Path) -> ExtractedPrompt | None:
    texts: dict[str, str] = {}
    for key, value in iter_png_text_chunks(path):
        texts[key] = value
    software = texts.get("Software") or texts.get("software") or ""
    comment = texts.get("Comment") or texts.get("comment") or ""
    parameters = texts.get("parameters") or texts.get("Parameters") or ""
    description = texts.get("Description") or texts.get("description") or ""
    positive = ""
    negative = ""
    kind = "png-text"
    parsed = _from_novelai_comment(comment) if comment else None
    if parsed:
        positive, negative = parsed
        kind = "novelai-comment"
        if not software:
            software = "NovelAI"
    elif parameters:
        parsed = _from_a1111_parameters(parameters)
        if parsed:
            positive, negative = parsed
            kind = "a1111-parameters"
            if not software:
                software = "AUTOMATIC1111"
    if not positive and description.strip():
        positive = description.strip()
        kind = "png-description"
    if not positive:
        return None
    return ExtractedPrompt(
        source_kind=kind,
        positive=positive,
        negative=negative,
        software=software,
        disallowed=bool(DISALLOWED_SUBJECT.search(positive)),
    )


def extract_from_sidecar(path: Path) -> ExtractedPrompt | None:
    try:
        if path.stat().st_size > 2_000_000:
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    suffix = path.suffix.casefold()
    if suffix in {".json", ".naiv4vibe"}:
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return None
        if isinstance(data, Mapping):
            if str(data.get("identifier") or "") == "novelai-vibe-transfer":
                return None
            parsed = _from_novelai_comment(text)
            if parsed:
                positive, negative = parsed
                return ExtractedPrompt("sidecar-json", positive, negative)
            prompt = str(data.get("prompt") or data.get("positive") or data.get("positive_prompt") or "")
            negative = str(data.get("negative") or data.get("negative_prompt") or data.get("uc") or "")
            if prompt:
                return ExtractedPrompt("sidecar-json", prompt, negative)
        return None
    parsed = _from_a1111_parameters(text)
    if parsed and (parsed[0] or parsed[1]):
        return ExtractedPrompt("sidecar-text", parsed[0], parsed[1])
    stripped = text.strip()
    if stripped:
        return ExtractedPrompt("sidecar-text", stripped)
    return None


def extract_from_filename(path: Path) -> ExtractedPrompt | None:
    stem = path.stem
    stem = re.sub(r"[\s_-]*s-\d+(?:_\d+)?$", "", stem)
    stem = stem.replace("_", " ").replace("{{", "").replace("}}", "")
    stem = WHITESPACE_RE.sub(" ", stem).strip(" ,")
    if len(stem) < 12 or stem.count(",") < 1:
        return None
    return ExtractedPrompt("filename", stem)


def relative_directory(path: Path, root: Path) -> str:
    try:
        rel = path.parent.relative_to(root)
    except ValueError:
        return path.parent.name
    parts = [unicodedata.normalize("NFKC", part) for part in rel.parts[:3]]
    return "/".join(parts) if parts else root.name


def scan_roots(roots: Sequence[Path], *, include_filename_fallback: bool = True) -> CorpusReport:
    report = CorpusReport(roots=[str(root) for root in roots])
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            suffix = path.suffix.casefold()
            report.files_seen += 1
            report.by_extension[suffix] = report.by_extension.get(suffix, 0) + 1
            extracted: ExtractedPrompt | None = None
            try:
                if suffix == ".png":
                    report.png_seen += 1
                    report.images_seen += 1
                    extracted = extract_from_png(path)
                    if extracted:
                        report.png_text_prompts += 1
                elif suffix in IMAGE_SUFFIXES:
                    report.images_seen += 1
                elif suffix in SIDECAR_SUFFIXES or suffix == ".naiv4vibe":
                    extracted = extract_from_sidecar(path)
                    if extracted:
                        report.sidecar_prompts += 1
                if extracted is None and include_filename_fallback and suffix in IMAGE_SUFFIXES:
                    extracted = extract_from_filename(path)
                    if extracted:
                        report.filename_prompts += 1
            except OSError:
                report.extract_failures += 1
                continue
            if extracted is None:
                continue
            directory = relative_directory(path, root)
            report.by_directory[directory] = report.by_directory.get(directory, 0) + 1
            if extracted.software:
                report.by_software[extracted.software] = report.by_software.get(extracted.software, 0) + 1
            if DISALLOWED_SUBJECT.search(extracted.positive):
                report.disallowed_excluded += 1
                continue
            report.prompts_extracted += 1
            if extracted.negative:
                report.prompts_with_negative += 1
            tokens = tokenize_prompt(extracted.positive)
            report.token_counts.update(tokens)
            grouped = [group_token(token) for token in tokens]
            report.grouped_token_counts.update(grouped)
            report.negative_token_counts.update(tokenize_prompt(extracted.negative))
            unique_pairs = {tuple(sorted(pair)) for pair in zip(grouped, grouped[1:]) if pair[0] != pair[1]}
            report.pair_counts.update(f"{left} + {right}" for left, right in unique_pairs)
    return report


def write_report(report: CorpusReport, target: Path, *, top_n: int = 80) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = report.to_sanitized_dict(top_n=top_n)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Scan local image folders for sanitized prompt statistics")
    parser.add_argument("--root", action="append", type=Path, required=True, help="corpus root; repeatable")
    parser.add_argument("--report-json", type=Path, required=True, help="sanitized JSON report path")
    parser.add_argument("--top-n", type=int, default=80)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = scan_roots(tuple(path.resolve() for path in args.root))
    write_report(report, args.report_json, top_n=max(10, args.top_n))
    print(json.dumps({
        "files_seen": report.files_seen,
        "prompts_extracted": report.prompts_extracted,
        "disallowed_excluded": report.disallowed_excluded,
        "report": str(args.report_json),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
