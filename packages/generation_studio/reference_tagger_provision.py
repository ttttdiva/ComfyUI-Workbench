"""Explicit provisioning for the official, gated CL Tagger v2 HF cache."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .reference_tagging import (
    CONFIG_FILENAME,
    MODEL_LICENSE_ID,
    MODEL_REPOSITORY,
    MODEL_VARIANT,
    REQUIRED_BUNDLE_FILES,
    TAGGER_ID,
    ReferenceTaggerError,
    load_vocabulary,
    validate_model_metadata,
)

_SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LICENSE_TITLE = "CL Tagger v2 Model License v1.0"


class ProvisioningError(RuntimeError):
    """Safe error for the optional model setup command."""


def _read_field(item: Any, field: str) -> Any:
    if isinstance(item, Mapping):
        return item.get(field)
    return getattr(item, field, None)


def _source_digest_metadata(sibling: Any) -> tuple[str, str] | None:
    lfs = _read_field(sibling, "lfs")
    lfs_sha256 = _read_field(lfs, "sha256") if lfs is not None else None
    if lfs_sha256 is not None:
        if isinstance(lfs_sha256, str):
            digest = lfs_sha256.lower()
            if _SHA256_RE.fullmatch(digest):
                return "sha256", digest
        return None
    oid = _read_field(lfs, "oid") if lfs is not None else None
    if isinstance(oid, str) and oid.startswith("sha256:"):
        digest = oid.partition(":")[2].lower()
        return ("sha256", digest) if _SHA256_RE.fullmatch(digest) else None
    blob_id = _read_field(sibling, "blob_id")
    if isinstance(blob_id, str):
        value = blob_id.lower()
        if _SHA256_RE.fullmatch(value):
            return "sha256", value
        if _SHA1_RE.fullmatch(value):
            return "git-sha1", value
    return None


def _hash_file(path: Path) -> tuple[str, str, int]:
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    git_sha1 = hashlib.sha1()
    git_sha1.update(f"blob {size}\0".encode("ascii"))
    observed_size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            observed_size += len(chunk)
            sha256.update(chunk)
            git_sha1.update(chunk)
    if observed_size != size:
        raise OSError("file size changed while hashing")
    return sha256.hexdigest(), git_sha1.hexdigest(), observed_size


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(dict(payload), handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def provision_reference_tagger(
    repository_root: Path,
    *,
    accept_license: bool,
    cache_dir: Path | None = None,
    hub_module: Any | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Fetch the current official v2_01a revision and verify every cached file.

    No weights are copied or linked out of the Hugging Face cache. The operation
    requires an explicit license acknowledgement and a logged-in, authorized HF
    account; neither the token nor absolute cache paths enter the API response.
    """

    if accept_license is not True:
        raise ProvisioningError("review the official license and pass --accept-license")
    if hub_module is None:
        try:
            import huggingface_hub as hub_module
        except ImportError as exc:
            raise ProvisioningError(
                "install the optional reference-tagger dependencies first"
            ) from exc

    config_path = repository_root.resolve() / "runtime" / "generation-studio" / CONFIG_FILENAME

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        try:
            token = str(hub_module.get_token() or "").strip()
        except Exception:  # noqa: BLE001 - auth details must not leak to terminal output
            token = ""
    if not token:
        raise ProvisioningError(
            "sign in to Hugging Face with an account authorized for the official gated repository"
        )

    try:
        api = hub_module.HfApi()
        info = api.model_info(
            MODEL_REPOSITORY,
            revision="main",
            files_metadata=True,
            token=token,
        )
        revision = str(_read_field(info, "sha") or "").lower()
        if not _SHA1_RE.fullmatch(revision):
            raise ProvisioningError("official repository did not return an immutable revision")
        siblings = {
            str(_read_field(item, "rfilename") or ""): item
            for item in (_read_field(info, "siblings") or ())
        }
        expected_names = [f"{MODEL_VARIANT}/{name}" for name in REQUIRED_BUNDLE_FILES] + [
            "LICENSE.md"
        ]
        if any(name not in siblings for name in expected_names):
            raise ProvisioningError("the official revision is missing one or more required files")
        gated = _read_field(info, "gated")
        if gated is False:
            raise ProvisioningError("the official repository is not the expected gated model")

        # Do not replace the previous valid manifest until the gated download,
        # license check, metadata validation, sizes, and every digest pass.
        # model_info provides an early authenticated repository preflight; the
        # snapshot request itself confirms file access under the gated terms.
        snapshot_root_value = hub_module.snapshot_download(
            repo_id=MODEL_REPOSITORY,
            revision=revision,
            allow_patterns=expected_names,
            token=token,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            max_workers=1,
        )
    except ProvisioningError:
        raise
    except Exception as exc:
        raise ProvisioningError(
            f"official gated model access failed ({type(exc).__name__})"
        ) from exc
    finally:
        token = ""

    snapshot_root = Path(snapshot_root_value).resolve(strict=True)
    if (
        snapshot_root.name.casefold() != revision
        or snapshot_root.parent.name.casefold() != "snapshots"
        or snapshot_root.parent.parent.name.casefold() != "models--cella110n--cl_tagger_v2"
    ):
        raise ProvisioningError(
            "Hugging Face returned a cache path for a different repository or revision"
        )
    bundle_path = snapshot_root / MODEL_VARIANT
    license_path = snapshot_root / "LICENSE.md"
    try:
        license_text = license_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ProvisioningError("the official model license file is unavailable") from exc
    if _LICENSE_TITLE not in license_text:
        raise ProvisioningError(
            "the current official license identifier changed; review and update the adapter contract"
        )
    file_records: dict[str, dict[str, Any]] = {}
    for relative in [*REQUIRED_BUNDLE_FILES, "LICENSE.md"]:
        file_path = (
            (snapshot_root / relative) if relative == "LICENSE.md" else (bundle_path / relative)
        )
        sibling_name = relative if relative == "LICENSE.md" else f"{MODEL_VARIANT}/{relative}"
        sibling = siblings[sibling_name]
        source_digest = _source_digest_metadata(sibling)
        expected_size = _read_field(sibling, "size")
        lfs_size = _read_field(_read_field(sibling, "lfs"), "size")
        if (
            source_digest is None
            or isinstance(expected_size, bool)
            or not isinstance(expected_size, int)
            or expected_size < 1
            or (
                lfs_size is not None
                and (
                    isinstance(lfs_size, bool)
                    or not isinstance(lfs_size, int)
                    or lfs_size != expected_size
                )
            )
        ):
            raise ProvisioningError("official file metadata has no verifiable size and digest")
        try:
            local_sha256, local_git_sha1, local_size = _hash_file(file_path)
        except OSError as exc:
            raise ProvisioningError("a required official cache file could not be read") from exc
        if local_size != expected_size:
            raise ProvisioningError("a cached file size does not match the official repository")
        algorithm, expected_digest = source_digest
        observed_digest = local_sha256 if algorithm == "sha256" else local_git_sha1
        if observed_digest != expected_digest:
            raise ProvisioningError("a cached file digest does not match the official repository")
        file_records[relative] = {
            "size": local_size,
            "sha256": local_sha256,
            "verifiedSourceDigest": f"{algorithm}:{expected_digest}",
        }

    try:
        tag_count = validate_model_metadata(bundle_path / "model_metadata.json")
    except ReferenceTaggerError as exc:
        raise ProvisioningError("official model metadata is invalid") from exc
    try:
        load_vocabulary(bundle_path / "model_vocabulary.json", expected_count=tag_count)
    except ReferenceTaggerError as exc:
        raise ProvisioningError("official model vocabulary is invalid") from exc

    accepted_at = (now or datetime.now(UTC)).astimezone(UTC).isoformat()
    config = {
        "schemaVersion": 1,
        "taggerId": TAGGER_ID,
        "repository": MODEL_REPOSITORY,
        "variant": MODEL_VARIANT,
        "resolvedRevision": revision,
        "bundlePath": str(bundle_path),
        "license": {"id": MODEL_LICENSE_ID, "acceptedAt": accepted_at},
        "files": file_records,
    }
    _atomic_json(config_path, config)
    return {"configPath": config_path, "revision": revision, "filesVerified": len(file_records)}


__all__ = ["ProvisioningError", "provision_reference_tagger"]
