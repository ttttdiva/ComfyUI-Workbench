"""Server-owned advanced Image Tool runtime/profile registry.

Builtin profiles are deterministic and implemented inside the Workbench.
Optional external AI profiles are operator-configured; their commands/paths
never cross the HTTP contract or immutable Run snapshot.

Operator profiles come from ``GENERATION_STUDIO_IMAGE_TOOL_PROFILES_JSON`` or,
when that is unset, from the Git-ignored runtime file named by
``GENERATION_STUDIO_IMAGE_TOOL_PROFILES_FILE`` (default
``runtime/generation-studio/image-tool-profiles.json`` under the Workbench).
A profile is available only when its executable and every ``required_paths``
entry (for example model weights) exist; otherwise it is reported as
unavailable and never silently replaced by a builtin.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Mapping

from .image_tool_fonts import font_capabilities
from .security import reject_secret_or_path

_PROFILE_ID = re.compile(r"^[a-z][a-z0-9._-]{1,63}$")
_EXTERNAL_OPERATIONS = frozenset({"background_remove", "upscale", "denoise", "deblur", "jpeg_artifact"})
IMAGE_TOOL_RUNTIME_MAX_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True)
class ImageToolProfile:
    profile_id: str
    operation: str
    label: str
    available: bool
    verification: str
    builtin: bool = False
    command: tuple[str, ...] = ()
    timeout_seconds: int = 180
    required_paths: tuple[str, ...] = ()

    def public_payload(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "operation": self.operation,
            "label": self.label,
            "available": self.available,
            "verification": self.verification,
            "builtin": self.builtin,
        }


def _command_available(command: tuple[str, ...]) -> bool:
    if not command:
        return False
    executable = command[0]
    if Path(executable).is_absolute():
        return Path(executable).is_file()
    return shutil.which(executable) is not None


def _builtin_profiles() -> list[ImageToolProfile]:
    # Deterministic Pillow fallbacks. They are not AI models; the label says so
    # and ``verification`` is ``builtin`` rather than a model verification.
    return [
        ImageToolProfile("solid_color", "background_remove", "Solid / corner color (non-AI)", True, "builtin", True),
        ImageToolProfile("local_lanczos", "upscale", "Lanczos resample (non-AI)", True, "builtin", True),
        ImageToolProfile("local_median", "denoise", "Median filter (non-AI)", True, "builtin", True),
        ImageToolProfile("local_unsharp", "deblur", "Unsharp mask (non-AI)", True, "builtin", True),
        ImageToolProfile("local_jpeg_cleanup", "jpeg_artifact", "Median + unsharp cleanup (non-AI)", True, "builtin", True),
    ]


def _default_profiles_file() -> Path:
    configured = os.environ.get("GENERATION_STUDIO_IMAGE_TOOL_PROFILES_FILE")
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[2] / "runtime" / "generation-studio" / "image-tool-profiles.json"


def _operator_profile_source(raw: str | None) -> str | None:
    if raw is not None:
        return raw
    env_raw = os.environ.get("GENERATION_STUDIO_IMAGE_TOOL_PROFILES_JSON")
    if env_raw:
        return env_raw
    path = _default_profiles_file()
    try:
        if path.is_file() and path.stat().st_size <= 256 * 1024:
            return path.read_text(encoding="utf-8-sig")
    except OSError:
        return None
    return None


def _operator_profiles(raw: str | None = None) -> list[ImageToolProfile]:
    raw = _operator_profile_source(raw)
    if not raw:
        return []
    try:
        document = json.loads(raw)
    except (TypeError, ValueError):
        return []
    values = document.get("profiles") if isinstance(document, Mapping) else None
    if not isinstance(values, list):
        return []
    profiles: list[ImageToolProfile] = []
    for item in values[:32]:
        if not isinstance(item, Mapping):
            continue
        profile_id = item.get("profile_id")
        operation = item.get("operation")
        label = item.get("label")
        command = item.get("command")
        timeout = item.get("timeout_seconds", 180)
        required = item.get("required_paths", [])
        if (
            not isinstance(profile_id, str)
            or not _PROFILE_ID.fullmatch(profile_id)
            or operation not in _EXTERNAL_OPERATIONS
            or not isinstance(label, str)
            or not label.strip()
            or not isinstance(command, list)
            or not command
            or any(not isinstance(part, str) or not part or "\x00" in part for part in command)
            or isinstance(timeout, bool)
            or not isinstance(timeout, int)
            or not 5 <= timeout <= 1800
            or not isinstance(required, list)
            or any(not isinstance(part, str) or not part or "\x00" in part for part in required)
        ):
            continue
        available = _command_available(tuple(command)) and all(Path(part).exists() for part in required)
        profiles.append(
            ImageToolProfile(
                profile_id=profile_id,
                operation=str(operation),
                label=label.strip()[:120],
                available=available,
                verification="configured" if available else "unavailable",
                builtin=False,
                command=tuple(command),
                timeout_seconds=timeout,
                required_paths=tuple(required),
            )
        )
    return profiles


def image_tool_profiles(raw: str | None = None) -> list[ImageToolProfile]:
    by_id: dict[str, ImageToolProfile] = {profile.profile_id: profile for profile in _builtin_profiles()}
    for profile in _operator_profiles(raw):
        # Builtins cannot be shadowed by operator configuration.
        by_id.setdefault(profile.profile_id, profile)
    return list(by_id.values())


def image_tool_capabilities(raw: str | None = None) -> dict[str, Any]:
    profiles = image_tool_profiles(raw)
    return {
        "operations": {
            operation: [profile.public_payload() for profile in profiles if profile.operation == operation]
            for operation in sorted({profile.operation for profile in profiles})
        },
        "external_profiles_configured": any(not profile.builtin for profile in profiles),
        "fonts": font_capabilities(),
        "metadata_preserving_formats": ["jpeg", "png", "webp"],
    }


def resolve_profile(operation: str, profile_id: str | None, raw: str | None = None) -> ImageToolProfile | None:
    if profile_id is None:
        return None
    for profile in image_tool_profiles(raw):
        if profile.profile_id == profile_id and profile.operation == operation:
            return profile
    return None


def run_external_profile(
    profile: ImageToolProfile,
    source_bytes: bytes,
    options: Mapping[str, Any],
) -> bytes:
    if profile.builtin or not profile.command or not profile.available:
        raise ValueError("external image tool profile is unavailable")
    if len(source_bytes) > IMAGE_TOOL_RUNTIME_MAX_BYTES:
        raise ValueError("source exceeds the image tool byte limit")
    safe_options = dict(options)
    reject_secret_or_path(safe_options, "image_tool_external_options")
    with tempfile.TemporaryDirectory(prefix="studio-image-tool-") as directory:
        root = Path(directory)
        source = root / "input.png"
        output = root / "output.png"
        options_path = root / "options.json"
        source.write_bytes(source_bytes)
        options_path.write_text(json.dumps(safe_options, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        command = [
            *profile.command,
            "--operation", profile.operation,
            "--profile", profile.profile_id,
            "--input", str(source),
            "--output", str(output),
            "--options", str(options_path),
        ]
        completed = subprocess.run(
            command,
            cwd=str(root),
            env={
                "PATH": os.environ.get("PATH", ""),
                "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
                "WINDIR": os.environ.get("WINDIR", ""),
                "TEMP": str(root),
                "TMP": str(root),
                "PYTHONUTF8": "1",
                **{
                    name: os.environ[name]
                    for name in ("CUDA_VISIBLE_DEVICES", "CUDA_PATH", "USERPROFILE", "LOCALAPPDATA")
                    if name in os.environ
                },
            },
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=profile.timeout_seconds,
            check=False,
        )
        if completed.returncode != 0 or not output.is_file():
            raise ValueError("external image tool profile failed")
        payload = output.read_bytes()
        if len(payload) > IMAGE_TOOL_RUNTIME_MAX_BYTES:
            raise ValueError("external image tool output exceeds the byte limit")
        return payload
