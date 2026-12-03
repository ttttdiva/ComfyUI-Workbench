"""WD EVA02 2026 canary adapter for an explicitly configured shared bundle."""

from __future__ import annotations

import csv
import importlib
import importlib.util
import io
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .reference_tagging import (
    MAX_IMAGE_BYTES,
    MAX_IMAGE_PIXELS,
    ReferenceImageTaggerService,
    ReferenceTaggerError,
    TagDefinition,
    _sha256_file,
    select_predictions,
    stable_sigmoid,
)

WD_ID = "wd-eva02-tagger-2026-canary"
WD_REPOSITORY = "ashen-sensored/wd-eva02-tagger-2026-canary"
WD_COUNT = 16473
WD_FILES = ("config.json", "export.json", "selected_tags.csv", "model.safetensors")
WD_DEFAULT_THRESHOLD = 0.35
WD_MANIFEST_FILENAME = "wd-reference-image-tagger.json"
WD_REVISION = "c45a59a3f17c0ca6066072b1c213e0c12a90e242"
WD_HASHES = {
    "model.safetensors": "85b3e260415826ecee98b1619cccf37560937b431633791361ebc28fad02d351",
    "selected_tags.csv": "3f78c28ee0d50779edb320733f76aeaf4184694cbd09c631deef6889865f9178",
    "config.json": "38366122ec9f9e8e604ad73d4a292edae32e2bf2471be7baa8266bd1e990dadd",
    "export.json": "7fad512f46108f852ea2c1274539af3fb3891cd0d685a0147359f40d4fbc6239",
}


def default_wd_manifest_path(repository_root: Path) -> Path:
    configured = os.environ.get("GENERATION_STUDIO_WD_TAGGER_MANIFEST", "").strip()
    return (
        Path(configured).expanduser().resolve(strict=False)
        if configured
        else repository_root.resolve() / "runtime" / "generation-studio" / WD_MANIFEST_FILENAME
    )


def preprocess_wd(image_bytes: bytes) -> np.ndarray:
    if not isinstance(image_bytes, bytes) or not image_bytes:
        raise ReferenceTaggerError("invalid_image", "image bytes are empty", status_code=422)
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ReferenceTaggerError(
            "image_too_large", "image exceeds the analysis size limit", status_code=413
        )
    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            if source.format not in {"PNG", "JPEG", "WEBP"}:
                raise ReferenceTaggerError(
                    "unsupported_image", "unsupported image", status_code=415
                )
            if (
                min(source.size) < 1
                or source.width * source.height > MAX_IMAGE_PIXELS
                or max(source.size) ** 2 > MAX_IMAGE_PIXELS
            ):
                raise ReferenceTaggerError(
                    "image_dimensions_invalid", "invalid image dimensions", status_code=422
                )
            source.load()
            oriented = ImageOps.exif_transpose(source).convert("RGBA")
            background = Image.new("RGBA", oriented.size, "white")
            background.alpha_composite(oriented)
            rgb = background.convert("RGB")
            side = max(rgb.size)
            square = Image.new("RGB", (side, side), "white")
            square.paste(rgb, ((side - rgb.width) // 2, (side - rgb.height) // 2))
            pixels = np.asarray(
                square.resize((448, 448), Image.Resampling.BICUBIC), dtype=np.float32
            )
    except ReferenceTaggerError:
        raise
    except Exception as exc:
        raise ReferenceTaggerError(
            "invalid_image", "image could not be decoded", status_code=422
        ) from exc
    return np.ascontiguousarray(
        (pixels[:, :, ::-1].transpose(2, 0, 1) / 255.0 - 0.5) / 0.5, dtype=np.float32
    )


def load_wd_labels(path: Path) -> tuple[TagDefinition, ...]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        groups = {"0": "general", "4": "character", "9": "rating"}
        if len(rows) != WD_COUNT or any(
            not row.get("name", "").strip() or row.get("category") not in groups for row in rows
        ):
            raise ValueError("invalid labels")
        names = [row["name"] for row in rows]
        if len(set(names)) != len(names):
            raise ValueError("duplicate labels")
        return tuple(
            TagDefinition(i, row["name"], groups[row["category"]]) for i, row in enumerate(rows)
        )
    except (OSError, UnicodeError, csv.Error, ValueError, KeyError) as exc:
        raise ReferenceTaggerError("model_bundle_invalid", "WD vocabulary invalid") from exc


def validate_wd_config(bundle: Path) -> None:
    try:
        cfg = json.loads((bundle / "config.json").read_text(encoding="utf-8"))
        export = json.loads((bundle / "export.json").read_text(encoding="utf-8"))
        pre = cfg["pretrained_cfg"]
        if not (
            cfg["architecture"] == "eva02_large_patch14_448"
            and cfg["num_classes"] == WD_COUNT
            and cfg["model_args"]["img_size"] == 448
            and cfg["model_args"]["ref_feat_shape"] == [32, 32]
            and cfg["global_pool"] == "avg"
            and pre["input_size"] == [3, 448, 448]
            and pre["interpolation"] == "bicubic"
            and pre["crop_pct"] == 1.0
            and pre["mean"] == [0.5] * 3
            and pre["std"] == [0.5] * 3
            and export["tag_outputs"] == WD_COUNT
            and export["artist_outputs"] == 0
        ):
            raise ValueError("unexpected config")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ReferenceTaggerError(
            "model_bundle_invalid", "WD model configuration invalid"
        ) from exc


class WdCanaryService(ReferenceImageTaggerService):
    """CPU adapter; manifest points to an immutable externally managed shared bundle."""

    def __init__(
        self,
        repository_root: Path,
        *,
        manifest_path: Path | None = None,
        runtime_loader: Any = None,
    ) -> None:
        super().__init__(repository_root, runtime_loader=runtime_loader)
        self.manifest_path = manifest_path or default_wd_manifest_path(repository_root)

    def _bundle(
        self, verify_hashes: bool = False
    ) -> tuple[Path, str, tuple[tuple[str, str], ...]] | None:
        try:
            if self.manifest_path is None:
                return None
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            revision = manifest["revision"]
            bundle = Path(manifest["bundlePath"]).resolve(strict=True)
            if manifest["repository"] != WD_REPOSITORY or revision != WD_REVISION:
                return None
            entries = manifest["files"]
            signature = []
            for name in WD_FILES:
                entry = entries[name]
                digest, size = entry["sha256"], entry["size"]
                path = bundle / name
                if (
                    not isinstance(digest, str)
                    or not re.fullmatch(r"[0-9a-f]{64}", digest)
                    or type(size) is not int
                    or size <= 0
                    or not path.is_file()
                    or path.stat().st_size != size
                ):
                    return None
                if digest != WD_HASHES[name]:
                    return None
                if verify_hashes and _sha256_file(path) != digest:
                    return None
                signature.append((name, digest))
            validate_wd_config(bundle)
            return bundle, revision, tuple(signature)
        except (OSError, ValueError, TypeError, KeyError, ReferenceTaggerError):
            return None

    def capabilities(self) -> dict[str, Any]:
        bundle = self._bundle()
        available_runtime = self.runtime_loader is not None or all(
            importlib.util.find_spec(x) is not None for x in ("torch", "timm", "safetensors")
        )
        return {
            "taggerId": WD_ID,
            "displayName": "WD EVA02 Tagger 2026 Canary",
            "repository": WD_REPOSITORY,
            "variant": "canary",
            "resolvedRevision": bundle[1] if bundle else None,
            "defaultThreshold": WD_DEFAULT_THRESHOLD,
            "installed": bundle is not None,
            "runtimeAvailable": available_runtime,
            "available": bundle is not None and available_runtime,
            "unavailableReason": "model_bundle_missing"
            if bundle is None
            else (None if available_runtime else "wd_runtime_not_installed"),
            "supportedProvider": "cpu",
            "license": {"id": "apache-2.0", "acceptanceRequiredForEachAnalysis": False},
        }

    def _load_wd(self) -> tuple[Any, tuple[TagDefinition, ...], str]:
        with self._lock:
            current = self._bundle()
            if current is None:
                self._loaded = None
                raise ReferenceTaggerError("model_bundle_unavailable", "WD bundle unavailable")
            bundle, revision, signature = current
            if self._loaded is not None and self._loaded[2:] == (revision, signature, str(bundle)):
                return self._loaded[:3]
            self._loaded = None
            if self._bundle(verify_hashes=True) != current:
                raise ReferenceTaggerError("model_bundle_invalid", "WD bundle hash mismatch")
            tags = load_wd_labels(bundle / "selected_tags.csv")
            try:
                if self.runtime_loader is not None:
                    model = self.runtime_loader(bundle)
                else:
                    timm = importlib.import_module("timm")
                    safetensors = importlib.import_module("safetensors.torch")
                    model = timm.create_model(
                        "eva02_large_patch14_448",
                        pretrained=False,
                        num_classes=WD_COUNT,
                        img_size=448,
                        ref_feat_shape=(32, 32),
                        global_pool="avg",
                    )
                    model.load_state_dict(
                        safetensors.load_file(str(bundle / "model.safetensors"), device="cpu"),
                        strict=True,
                    )
                    model.eval()
            except Exception as exc:
                raise ReferenceTaggerError(
                    "model_load_failed", "WD CPU model could not be loaded"
                ) from exc
            self._loaded = (model, tags, revision, signature, str(bundle))
            return model, tags, revision

    def analyze_image_bytes(
        self,
        image_bytes: bytes,
        *,
        threshold: float = WD_DEFAULT_THRESHOLD,
        include_group_labels: bool = True,
    ) -> dict[str, Any]:
        return super().analyze_image_bytes(
            image_bytes, threshold=threshold, include_group_labels=include_group_labels
        )

    async def analyze_image_bytes_async(
        self,
        image_bytes: bytes,
        *,
        threshold: float = WD_DEFAULT_THRESHOLD,
        include_group_labels: bool = True,
    ) -> dict[str, Any]:
        return await super().analyze_image_bytes_async(
            image_bytes, threshold=threshold, include_group_labels=include_group_labels
        )

    def _analyze_image_bytes(
        self,
        image_bytes: bytes,
        *,
        threshold: float = WD_DEFAULT_THRESHOLD,
        include_group_labels: bool = True,
    ) -> dict[str, Any]:
        pixels = preprocess_wd(image_bytes)
        model, tags, revision = self._load_wd()
        try:
            if self.runtime_loader is not None:
                output = model(pixels[None])
            else:
                torch = importlib.import_module("torch")
                with torch.inference_mode():
                    output = model(torch.from_numpy(pixels[None])).cpu().numpy()
            values = np.asarray(output, dtype=np.float32)
            if values.shape != (1, len(tags)) or not np.isfinite(values).all():
                raise ValueError("invalid output")
        except Exception as exc:
            raise ReferenceTaggerError(
                "inference_failed", "WD model returned invalid scores"
            ) from exc
        predictions, groups, truncated = select_predictions(
            stable_sigmoid(values[0]),
            tags,
            threshold=threshold,
            include_group_labels=include_group_labels,
        )
        return {
            "model": {
                "taggerId": WD_ID,
                "variant": "canary",
                "resolvedRevision": revision,
                "provider": "cpu",
            },
            "threshold": threshold,
            "tags": predictions,
            "groups": groups if include_group_labels else None,
            "truncated": truncated,
        }
