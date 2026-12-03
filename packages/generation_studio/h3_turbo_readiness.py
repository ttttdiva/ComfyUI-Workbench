"""Read-only checks of the installed H3 Turbo dependency files and schema.

A matching disk snapshot does not establish which code a running Comfy process
has loaded. This module deliberately makes no eligibility or Registry claim.
The caller must obtain fresh object_info, run file hashing off the event loop
under its lease, and independently prove loaded code and Registry provenance.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .comfy import resolve_comfy_diffusion_enum_file, resolve_comfy_lora_enum_file
from .h3_turbo import BASE_MODEL_FILENAME, MODEL_FILENAME, MODEL_SHA256, NODE_COMMIT

NODE_SOURCE_SHA256 = "a22f222f11dfc337552371f7f288bf5928cb1fa80a6afb3f24075a8315d02f06"
GRID_FILENAME = "h3_silu_temb_grid.safetensors"
GRID_SHA256 = "30eb3c2cc7fb6b470d9717ff840d359313ac27cd64b705e32da1baa10f72d6a8"
BASE_MODEL_SHA256 = "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a"


class H3TurboReadinessError(ValueError):
    """The current dependency snapshot cannot be established."""


@dataclass(frozen=True)
class H3TurboDependencySnapshot:
    node_commit: str
    node_source_sha256: str
    node_source_file_sha256: str
    grid_sha256: str
    lora_sha256: str
    base_sha256: str
    object_info_sha256: str
    # object_info and on-disk files alone cannot attest in-memory code.
    loaded_code_verified: bool = False
    base_name: str = BASE_MODEL_FILENAME


def _file_digest(path: Path | None, expected: str, *, source_text: bool = False) -> str:
    if path is None:
        raise H3TurboReadinessError("required dependency is unavailable")
    try:
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            digest = hashlib.sha256()
            canonical = None
            if source_text:
                # Git's Windows checkout may convert LF to CRLF.  Verify the
                # exact upstream source after only that reversible conversion,
                # and also retain the actual bytes' digest in the snapshot.
                content = stream.read(1024 * 1024 + 1)
                if len(content) > 1024 * 1024 or b"\r" in content.replace(b"\r\n", b""):
                    raise H3TurboReadinessError("node source encoding is invalid")
                digest.update(content)
                canonical = hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()
            else:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            after = os.fstat(stream.fileno())
        current = path.stat()
    except OSError as exc:
        raise H3TurboReadinessError("required dependency cannot be read") from exc
    def identity(stat: Any) -> tuple[int, int, int, int]:
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns
    if identity(before) != identity(after) or identity(after) != identity(current) or (canonical or digest.hexdigest()) != expected:
        raise H3TurboReadinessError("required dependency changed or failed its hash")
    return digest.hexdigest()


def _validate_object_info(info: Mapping[str, Any]) -> str:
    try:
        lora = info["MiniMaxH3TurboLoRA"]
        sampler = info["MiniMaxH3TurboSampler"]
        required = lora["input"]["required"]
        sampler_input = sampler["input"]
        base_names = info["UNETLoader"]["input"]["required"]["unet_name"][0]
        strength_options = required["strength"][1]
        vram_options = required["low_vram"][1]
        if (set(required) != {"model", "lora_name", "strength", "low_vram"}
                or lora["input"].get("optional", {}) != {}
                or required["model"][0] != "MODEL"
                or not isinstance(required["lora_name"][0], list)
                or MODEL_FILENAME not in required["lora_name"][0]
                or required["strength"][0] != "FLOAT"
                or not isinstance(strength_options, Mapping)
                or type(strength_options.get("default")) not in (int, float)
                or strength_options.get("default") != 1.0
                or type(strength_options.get("min")) not in (int, float)
                or strength_options["min"] > 1.0
                or type(strength_options.get("max")) not in (int, float)
                or strength_options["max"] < 1.0
                or required["low_vram"][0] != "BOOLEAN"
                or not isinstance(vram_options, Mapping)
                or vram_options.get("default") is not False
                or lora["output"] != ["MODEL"]
                or sampler_input.get("required") != {}
                or sampler_input.get("optional", {}) != {}
                or sampler["output"] != ["SAMPLER"]
                or not isinstance(base_names, list)
                or BASE_MODEL_FILENAME not in base_names):
            raise H3TurboReadinessError("live Turbo node schema or model enum mismatch")
        encoded = json.dumps(info, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise H3TurboReadinessError("live Turbo node schema is invalid") from exc
    return hashlib.sha256(encoded).hexdigest()


def inspect_h3_turbo_dependencies(*, node_directory: Path, object_info: Mapping[str, Any],
                                  lora_search_roots: Sequence[Path],
                                  diffusion_search_roots: Sequence[Path]) -> H3TurboDependencySnapshot:
    """Hash the actual Comfy loader winners and pinned official node resources.

    All arguments are server-owned; never accept paths or object_info from a
    browser. No cached success is returned and absolute paths are not exposed.
    """
    if not isinstance(object_info, Mapping) or not isinstance(node_directory, Path):
        raise H3TurboReadinessError("server-owned dependency evidence required")
    object_hash = _validate_object_info(object_info)
    node_file_hash = _file_digest(node_directory / "__init__.py", NODE_SOURCE_SHA256, source_text=True)
    grid_hash = _file_digest(node_directory / GRID_FILENAME, GRID_SHA256)
    lora_hash = _file_digest(resolve_comfy_lora_enum_file(MODEL_FILENAME, lora_search_roots), MODEL_SHA256)
    base_hash = _file_digest(resolve_comfy_diffusion_enum_file(BASE_MODEL_FILENAME, diffusion_search_roots), BASE_MODEL_SHA256)
    return H3TurboDependencySnapshot(NODE_COMMIT, NODE_SOURCE_SHA256, node_file_hash, grid_hash, lora_hash, base_hash, object_hash)
