"""設定済みLoRAと同名sidecar画像の読み取り専用projection。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import yaml
from generation_studio.comfy import comfy_lora_adapter_id
from generation_studio.image_recommendations import (
    CatalogRecommendationDefinition,
    ImageRecommendationProjection,
    recommendation_projection,
)
from PIL import Image, ImageOps, UnidentifiedImageError

MODEL_SUFFIXES = {".safetensors", ".ckpt", ".pt", ".bin"}
IMAGE_SUFFIXES = (".png", ".webp", ".jpg", ".jpeg")
MAX_PREVIEW_BYTES = 20 * 1024 * 1024
MAX_PREVIEW_PIXELS = 32_000_000
MAX_CIVITAI_SIDECAR_BYTES = 2 * 1024 * 1024
_CIVITAI_SIDECAR_SUFFIXES = (".civitai.info", ".json")
_MODEL_SIDECAR_DIRECTORIES = ("checkpoints", "unet", "diffusion_models")


def configured_lora_roots(env: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    env = os.environ if env is None else env
    roots: list[Path] = []

    def add(path: Path) -> None:
        try:
            resolved = path.expanduser().resolve(strict=True)
            if resolved.is_dir() and resolved not in roots:
                roots.append(resolved)
        except (OSError, ValueError, RuntimeError):
            pass

    for key in ("GENERATION_STUDIO_COMFY_ROOT", "COMFYUI_PORTABLE_ROOT"):
        raw = env.get(key, "").strip()
        if not raw:
            continue
        root = Path(raw).expanduser()
        for ui in (root / "ComfyUI", root):
            configured = str(env.get("GENERATION_STUDIO_COMFY_MODELS_DIRECTORY") or "").strip()
            models = Path(configured) if configured else ui / "models"
            if models.is_absolute():
                add(models / "loras")
            try:
                extra = ui / "extra_model_paths.yaml"
                if extra.stat().st_size > 1_000_000:
                    continue
                document = yaml.safe_load(extra.read_text(encoding="utf-8-sig"))
            except (OSError, UnicodeError, yaml.YAMLError):
                continue
            if not isinstance(document, dict):
                continue
            for section in document.values():
                if not isinstance(section, dict):
                    continue
                base = Path(str(section.get("base_path") or ui)).expanduser()
                if not base.is_absolute():
                    base = ui / base
                configured = section.get("loras", "")
                values = (
                    configured if isinstance(configured, list) else str(configured).splitlines()
                )
                for value in values:
                    if isinstance(value, str) and value.strip():
                        add(base / value.strip())
    return tuple(roots)


def lora_roots_fingerprint(roots: Iterable[Path]) -> str:
    """ディレクトリの追加・削除を bounded なメタデータ走査で検出する。"""
    digest = hashlib.sha256()
    remaining = 2000
    for root in sorted(roots, key=str):
        pending = [(Path(root), 0)]
        while pending and remaining:
            path, depth = pending.pop()
            remaining -= 1
            try:
                stat = path.stat()
                digest.update(os.fsencode(str(path)))
                digest.update(str(stat.st_mtime_ns).encode())
                if depth < 32:
                    with os.scandir(path) as entries:
                        children = sorted(
                            (Path(entry.path) for entry in entries
                             if entry.name != ".git" and entry.is_dir(follow_symlinks=False)),
                            key=str, reverse=True,
                        )
                    pending.extend((child, depth + 1) for child in children)
            except (OSError, ValueError):
                continue
    return digest.hexdigest()


def configured_model_roots(env: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    """Return bounded Comfy checkpoint/UNET roots for read-only metadata lookup."""

    env = os.environ if env is None else env
    roots: list[Path] = []

    def add(path: Path) -> None:
        try:
            resolved = path.expanduser().resolve(strict=True)
            if resolved.is_dir() and resolved not in roots:
                roots.append(resolved)
        except (OSError, ValueError, RuntimeError):
            pass

    for key in ("GENERATION_STUDIO_COMFY_ROOT", "COMFYUI_PORTABLE_ROOT"):
        raw = env.get(key, "").strip()
        if not raw:
            continue
        root = Path(raw).expanduser()
        for ui in (root / "ComfyUI", root):
            configured = str(env.get("GENERATION_STUDIO_COMFY_MODELS_DIRECTORY") or "").strip()
            models = Path(configured) if configured else ui / "models"
            if models.is_absolute():
                for directory in _MODEL_SIDECAR_DIRECTORIES:
                    add(models / directory)
            try:
                extra = ui / "extra_model_paths.yaml"
                if extra.stat().st_size > 1_000_000:
                    continue
                document = yaml.safe_load(extra.read_text(encoding="utf-8-sig"))
            except (OSError, UnicodeError, yaml.YAMLError):
                continue
            if not isinstance(document, Mapping):
                continue
            for section in document.values():
                if not isinstance(section, Mapping):
                    continue
                base = Path(str(section.get("base_path") or ui)).expanduser()
                if not base.is_absolute():
                    base = ui / base
                for directory in _MODEL_SIDECAR_DIRECTORIES:
                    configured = section.get(directory, "")
                    values = configured if isinstance(configured, (list, tuple)) else str(configured).splitlines()
                    for value in values:
                        if isinstance(value, str) and value.strip():
                            add(base / value.strip())
    return tuple(roots)


def _inside(path: Path, root: Path) -> Path | None:
    try:
        resolved = path.resolve(strict=True)
        return resolved if resolved.is_relative_to(root) and resolved.is_file() else None
    except (OSError, ValueError, RuntimeError):
        return None


def _preview(model: Path, root: Path) -> Path | None:
    for stem in (model.stem + ".preview", model.stem, model.name + ".preview"):
        for suffix in IMAGE_SUFFIXES:
            candidate = _inside(model.with_name(stem + suffix), root)
            try:
                if candidate and candidate.stat().st_size <= MAX_PREVIEW_BYTES:
                    return candidate
            except OSError:
                continue
    return None


@dataclass(frozen=True)
class LoraRecommendationMetadata:
    """Explicit CivitAI sidecar metadata safe for catalog projection."""

    base_model_label: str | None = None
    source_ref: str | None = None
    revision: str | None = None
    settings: Mapping[str, object] = field(default_factory=dict)
    positive_prompt: str = ""
    negative_prompt: str = ""

    @property
    def available(self) -> bool:
        return bool(self.settings or self.positive_prompt or self.negative_prompt)


@dataclass(frozen=True)
class LoraLibraryEntry:
    adapter_id: str
    label: str
    root: Path
    model: Path
    preview: Path | None
    recommendation: LoraRecommendationMetadata | None = None

    def recommendation_projection(self) -> ImageRecommendationProjection:
        metadata = self.recommendation
        if metadata is None:
            return ImageRecommendationProjection()
        definition = CatalogRecommendationDefinition(
            resource_kind="lora",
            resource_id=self.adapter_id,
            source_ref=metadata.source_ref,
            revision=metadata.revision,
            settings=dict(metadata.settings),
            positive_prompt=metadata.positive_prompt,
            negative_prompt=metadata.negative_prompt,
            base_model_label=metadata.base_model_label,
        )
        return recommendation_projection(definition)

    def public(self) -> dict[str, object]:
        projection = self.recommendation_projection()
        recommendation = projection.model_dump(mode="json")
        return {
            "adapter_id": self.adapter_id,
            "label": self.label,
            "display_name": Path(self.label).stem,
            "category": self.label.split("/", 1)[0] if "/" in self.label else None,
            "preview_url": f"/api/v1/image-generation/loras/{self.adapter_id}/preview"
            if self.preview
            else None,
            "base_model_label": projection.base_model_label,
            "recommendation_available": projection.available,
            "recommendation_source_ref": projection.source_ref,
            "recommendation_revision": projection.revision,
            "recommendation_settings": dict(projection.settings),
            "positive_prompt": projection.positive_prompt,
            "negative_prompt": projection.negative_prompt,
            "recommendation": recommendation if projection.available or projection.source_ref else None,
        }


def _short_base_model_label(value: object) -> str | None:
    """Keep only an explicit, useful family label from a CivitAI sidecar."""

    if not isinstance(value, str):
        return None
    text = " ".join(value.strip().split())
    if not text or len(text) > 120 or "\x00" in text:
        return None
    folded = text.casefold()
    for marker, label in (
        ("sdxl", "SDXL"),
        ("sd 1.5", "SD1.5"),
        ("sd1.5", "SD1.5"),
        ("sd 2", "SD2"),
        ("flux", "Flux"),
        ("anima", "Anima"),
        ("pony", "Pony"),
        ("illustrious", "Illustrious"),
    ):
        if marker in folded:
            return label
    # Do not turn an arbitrary creator/model title into a permanent card
    # label. Only known short families are safe to expose here; callers may
    # still display the raw sidecar on an authenticated detail surface later.
    return None


def _sidecar_candidates(model: Path) -> tuple[Path, ...]:
    candidates: list[Path] = []
    # CivitAI's downloader has emitted both ``file.safetensors.civitai.info``
    # and ``file.civitai.info`` over time.  The generic JSON suffix is kept
    # for existing sidecars that use the model stem.
    for suffix in _CIVITAI_SIDECAR_SUFFIXES:
        candidates.extend((model.with_name(model.name + suffix), model.with_suffix(suffix)))
    return tuple(dict.fromkeys(candidates))


def _explicit_sidecar_value(document: Mapping[str, object], *keys: str) -> object:
    for key in keys:
        if key in document:
            return document[key]
    return None


def _read_civitai_sidecar(
    model: Path,
    root: Path,
    resource_id: str,
    resource_kind: str = "lora",
) -> LoraRecommendationMetadata | None:
    """Read only explicit sidecar fields; image sample metadata is ignored."""

    for candidate in _sidecar_candidates(model):
        sidecar = _inside(candidate, root)
        if sidecar is None:
            continue
        try:
            if sidecar.stat().st_size > MAX_CIVITAI_SIDECAR_BYTES:
                continue
            document = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(document, Mapping):
            continue
        base_model = _explicit_sidecar_value(document, "baseModel", "base_model", "baseModelType")
        source_ref = _explicit_sidecar_value(document, "sourceUrl", "source_ref", "modelUrl", "url")
        revision = _explicit_sidecar_value(document, "revision", "modelVersionId", "model_version_id", "versionId")
        # ``recommendSettings`` is intentionally the only settings source.
        # Values embedded in a sample image's metadata are not author
        # recommendations and must never be promoted here.
        raw_settings = _explicit_sidecar_value(document, "recommendSettings")
        settings = dict(raw_settings) if isinstance(raw_settings, Mapping) else {}
        positive = _explicit_sidecar_value(document, "positivePrompt", "positive_prompt", "prompt")
        negative = _explicit_sidecar_value(document, "negativePrompt", "negative_prompt")
        if not isinstance(positive, str):
            positive = ""
        if not isinstance(negative, str):
            negative = ""
        source_text = source_ref.strip() if isinstance(source_ref, str) and source_ref.strip() else None
        if source_text is not None and not source_text.startswith(("http://", "https://")):
            source_text = None
        revision_text = str(revision) if isinstance(revision, (str, int)) and str(revision).strip() else None
        try:
            # Constructing the typed definition applies the same JSON/path
            # checks as preset metadata.  Invalid explicit fields make this
            # sidecar unavailable instead of projecting unsafe values.
            definition = CatalogRecommendationDefinition(
                resource_kind=resource_kind,
                resource_id=resource_id,
                source_ref=source_text,
                revision=revision_text,
                settings=settings,
                positive_prompt=positive,
                negative_prompt=negative,
                base_model_label=_short_base_model_label(base_model),
            )
        except (TypeError, ValueError):
            continue
        return LoraRecommendationMetadata(
            base_model_label=definition.base_model_label,
            source_ref=definition.source_ref,
            revision=definition.revision,
            settings=dict(definition.settings),
            positive_prompt=definition.positive_prompt,
            negative_prompt=definition.negative_prompt,
        )
    return None


def model_recommendation_metadata(
    provider_model_id: str,
    resource_id: str,
    *,
    env: Mapping[str, str] | None = None,
    roots: Iterable[Path] | None = None,
) -> tuple[LoraRecommendationMetadata | None, str | None]:
    """Read one explicit model sidecar; ambiguous duplicate roots fail closed."""

    if not isinstance(provider_model_id, str) or not provider_model_id.strip():
        return None, "model_id_missing"
    relative = provider_model_id.strip().replace("\\", "/")
    if (
        relative.startswith(("/", "//"))
        or re.match(r"^[A-Za-z]:", relative)
        or "\x00" in relative
        or any(part in {"", ".", ".."} for part in relative.split("/"))
    ):
        return None, "model_id_invalid"
    candidates: list[Path] = []
    for root in configured_model_roots(env) if roots is None else roots:
        path = _inside(root / relative, root)
        if path is not None:
            candidates.append(path)
    if len(candidates) > 1:
        return None, "ambiguous_model_inventory"
    if not candidates:
        return None, "model_missing"
    metadata = _read_civitai_sidecar(candidates[0], candidates[0].parent, resource_id, "model")
    return metadata, None if metadata is not None else "recommendation_sidecar_missing"


def scan_lora_library(roots: tuple[Path, ...]) -> dict[str, LoraLibraryEntry]:
    entries: dict[str, LoraLibraryEntry] = {}
    ambiguous: set[str] = set()
    for root in roots:
        for directory, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = [
                name
                for name in dirs
                if not (Path(directory) / name).is_symlink()
                and not (Path(directory) / name).is_junction()
            ]
            for name in files:
                path = Path(directory) / name
                if path.suffix.lower() not in MODEL_SUFFIXES or not _inside(path, root):
                    continue
                label = path.relative_to(root).as_posix()
                try:
                    adapter_id = comfy_lora_adapter_id(label)
                except ValueError:
                    continue
                entry = LoraLibraryEntry(
                    adapter_id,
                    label,
                    root,
                    path,
                    _preview(path, root),
                    _read_civitai_sidecar(path, root, adapter_id, "lora"),
                )
                previous = entries.get(adapter_id)
                if previous and previous.model.resolve() != path.resolve():
                    ambiguous.add(adapter_id)
                entries[adapter_id] = entry
    return {
        key: value
        for key, value in sorted(entries.items(), key=lambda item: item[1].label.casefold())
        if key not in ambiguous
    }


@lru_cache(maxsize=2)
def _snapshot(roots: tuple[Path, ...], interval: int, fingerprint: str) -> dict[str, LoraLibraryEntry]:
    del interval, fingerprint
    return scan_lora_library(roots)


def lora_library_snapshot(*, refresh: bool = False) -> dict[str, LoraLibraryEntry]:
    roots = configured_lora_roots()
    if refresh:
        _snapshot.cache_clear()
    return _snapshot(roots, int(time.monotonic() // 15), lora_roots_fingerprint(roots))


def with_lora_previews(catalog: dict, entries: dict[str, LoraLibraryEntry]) -> dict:
    result = {key: value for key, value in catalog.items() if not key.startswith("_")}
    for key in ("selections", "models"):
        result[key] = [
            {
                **row,
                "lora_options": [
                    {**option, **entries[option["adapter_id"]].public()}
                    if option.get("adapter_id") in entries
                    else option
                    for option in (row.get("lora_options") or ())
                ],
            }
            for row in (result.get(key) or ())
        ]
    return result


@lru_cache(maxsize=128)
def _thumbnail(path: str, modified: int, size: int) -> bytes:
    del modified
    if size > MAX_PREVIEW_BYTES:
        raise ValueError("preview unavailable")
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Path(path).open("rb") as stream:
            data = stream.read(MAX_PREVIEW_BYTES + 1)
        if len(data) > MAX_PREVIEW_BYTES:
            raise ValueError("preview unavailable")
        with Image.open(BytesIO(data)) as source:
            if source.width * source.height > MAX_PREVIEW_PIXELS:
                raise ValueError("preview unavailable")
            source.seek(0)
            image = ImageOps.exif_transpose(source)
            image.thumbnail((384, 384))
            image = image.convert("RGBA")
            image.info.clear()
            output = BytesIO()
            image.save(output, format="WEBP", quality=82)
            return output.getvalue()


def lora_preview(entry: LoraLibraryEntry) -> bytes | None:
    if not entry.preview or not _inside(entry.model, entry.root):
        return None
    preview = _inside(entry.preview, entry.root)
    if not preview:
        return None
    try:
        stat = preview.stat()
        return _thumbnail(str(preview), stat.st_mtime_ns, stat.st_size)
    except (
        OSError,
        ValueError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ):
        return None
