"""MOSS-Image の2ファイルと再利用VAEだけを導入・検証するオペレーター。

既定は読み取り専用の ``--check`` です。``--apply`` を明示した場合だけ
Hugging Face CLI を使って固定された revision の2ファイルを取得します。
リポジトリ全体は取得しません。ライセンスは Apache-2.0 です。
ComfyUI、GPU、portable 本体、custom node、root ``.env`` には触れません。

VAE ``flux2-vae.safetensors`` は取得対象ではありません。既定では既存
FLUX3 の vae mapping を再利用し、size/SHA-256 が一致しない場合は
書き込みせず失敗します。MOSS 配下に vae フォルダは作りません。

HF のローカルキャッシュは CLI が管理するため、途中取得の再開は
``<model-root>/<category>/.cache/huggingface/download`` に委ねます。完成済み
ファイルが不一致または検証根拠不明の場合は、既存データを上書きせず失敗します。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPOSITORY = "Comfy-Org/MOSS-Image"
EXPECTED_REVISION = "6c170adf6af419f9877872ae9c7d397fcb341b99"
DEFAULT_MODEL_ROOT = Path(r"D:\AI\models\Cold_F\image\MOSS")
PHYSICAL_MODEL_ROOT = Path(r"F:\AI\models\Cold_F\image\MOSS")
DEFAULT_VAE_PATH = Path(r"F:\AI\models\Cold_F\image\FLUX3\vae\flux2-vae.safetensors")
RECEIPT_NAME = "moss-image-receipt.json"
RECEIPT_SCHEMA = "moss-image-provision.v1"
OWNED_YAML_KEY = "workbench_owned_moss_image"
MAX_SAFETENSORS_HEADER_BYTES = 100_000_000
SAFETENSORS_DTYPE_BITS = {
    "BOOL": 8,
    "F4": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
    "U8": 8,
    "I8": 8,
    "F8_E5M2": 8,
    "F8_E4M3": 8,
    "F8_E8M0": 8,
    "F8_E4M3FNUZ": 8,
    "F8_E5M2FNUZ": 8,
    "I16": 16,
    "U16": 16,
    "F16": 16,
    "BF16": 16,
    "I32": 32,
    "U32": 32,
    "F32": 32,
    "C64": 64,
    "I64": 64,
    "U64": 64,
    "F64": 64,
}
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
REVISION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")
TOP_LEVEL_YAML_KEY_RE = re.compile(r"^([A-Za-z0-9_./-]+)\s*:")


@dataclass(frozen=True)
class FileSpec:
    category: str
    filename: str
    size: int
    sha256: str

    @property
    def key(self) -> str:
        return f"{self.category}/{self.filename}"


FILE_SPECS: tuple[FileSpec, ...] = (
    FileSpec(
        "diffusion_models",
        "moss_image_sft_bf16.safetensors",
        10164655808,
        "f96738d8116d78b7316b57c663d8c98591ddafab7488f48e3099b7655e34ab6f",
    ),
    FileSpec(
        "text_encoders",
        "qwen3.5_9b_int8_convrot.safetensors",
        9748121532,
        "32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a",
    ),
)
VAE_SPEC = FileSpec(
    "vae",
    "flux2-vae.safetensors",
    336211292,
    "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3",
)
SPEC_BY_KEY = {item.key: item for item in FILE_SPECS}
TARGET_FILENAMES = frozenset(item.filename for item in FILE_SPECS)


class ProvisionError(RuntimeError):
    """安全に表示できる導入阻害条件。"""


class SafetensorsValidationError(ValueError):
    """safetensors headerまたはtensor intervalの検証エラー。"""


@dataclass(frozen=True)
class RemoteFile:
    spec: FileSpec
    size: int | None = None
    sha256: str | None = None


@dataclass(frozen=True)
class RemotePlan:
    requested_revision: str
    resolved_revision: str
    files: Mapping[str, RemoteFile]
    source: str


@dataclass(frozen=True)
class FileStatus:
    spec: FileSpec
    state: str
    path: Path | None = None
    size: int | None = None
    sha256: str | None = None
    verification: str | None = None
    reason: str | None = None
    header_length: int | None = None
    tensor_count: int | None = None

    @property
    def ready(self) -> bool:
        return self.state in {"canonical", "shared", "reused"}


def _normalise_sha(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    candidate = value.strip().lower()
    return candidate if SHA256_RE.fullmatch(candidate) else None


def _normalise_commit(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    candidate = value.strip().lower()
    return candidate if COMMIT_RE.fullmatch(candidate) else None


def _safe_revision(value: str) -> str:
    candidate = value.strip()
    if not REVISION_RE.fullmatch(candidate):
        raise ProvisionError("revision の形式が不正です。branch/tag または40桁のcommitを指定してください。")
    return candidate


def _entry_size(entry: Mapping[str, Any]) -> int | None:
    for raw in (entry.get("size"), (entry.get("lfs") or {}).get("size")):
        if isinstance(raw, bool):
            continue
        try:
            value = int(raw)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return None


def _entry_sha256(entry: Mapping[str, Any]) -> str | None:
    lfs = entry.get("lfs")
    if isinstance(lfs, Mapping):
        value = _normalise_sha(lfs.get("sha256"))
        if value:
            return value
    for key in ("sha256", "sha"):
        value = _normalise_sha(entry.get(key))
        if value:
            return value
    return None


def parse_remote_metadata(payload: Mapping[str, Any], requested_revision: str) -> RemotePlan:
    """Parse an ``hf models info``-compatible response without exposing it."""

    if payload.get("id") not in (None, REPOSITORY):
        raise ProvisionError("HF metadataのrepositoryが対象repositoryと一致しません。")
    resolved = _normalise_commit(payload.get("sha"))
    if resolved is None:
        raise ProvisionError("HF metadataに固定commitがありません。moving revisionを採用しません。")
    if resolved != EXPECTED_REVISION:
        raise ProvisionError("HF metadataのcommitが固定revisionと一致しません。")

    raw_entries: list[Mapping[str, Any]] = []
    files_payload = payload.get("files")
    if isinstance(files_payload, Mapping):
        for name, value in files_payload.items():
            if isinstance(value, Mapping):
                raw_entries.append({"rfilename": name, **value})
    elif isinstance(files_payload, Sequence) and not isinstance(files_payload, (str, bytes)):
        raw_entries.extend(item for item in files_payload if isinstance(item, Mapping))
    siblings = payload.get("siblings")
    if isinstance(siblings, Sequence) and not isinstance(siblings, (str, bytes)):
        raw_entries.extend(item for item in siblings if isinstance(item, Mapping))

    entries: dict[str, Mapping[str, Any]] = {}
    for entry in raw_entries:
        name = entry.get("rfilename")
        if isinstance(name, str):
            entries[name] = entry

    missing = [spec.key for spec in FILE_SPECS if spec.key not in entries]
    if missing:
        raise ProvisionError("HF metadataに必要な2ファイルが揃っていません。")

    files: dict[str, RemoteFile] = {}
    for spec in FILE_SPECS:
        size = _entry_size(entries[spec.key])
        sha = _entry_sha256(entries[spec.key])
        if size is not None and size != spec.size:
            raise ProvisionError(f"HF metadataのsizeが固定値と一致しません: {spec.filename}")
        if sha is not None and sha != spec.sha256:
            raise ProvisionError(f"HF metadataのSHA-256が固定値と一致しません: {spec.filename}")
        files[spec.key] = RemoteFile(spec, size=spec.size, sha256=spec.sha256)
    return RemotePlan(
        requested_revision=requested_revision,
        resolved_revision=resolved,
        files=files,
        source="hf-metadata",
    )


def parse_fixture_metadata(path: Path, requested_revision: str) -> RemotePlan:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ProvisionError("metadata fixtureを読み込めません。") from exc
    if not isinstance(payload, Mapping):
        raise ProvisionError("metadata fixtureの形式が不正です。")
    plan = parse_remote_metadata(payload, requested_revision)
    return RemotePlan(
        requested_revision=plan.requested_revision,
        resolved_revision=plan.resolved_revision,
        files=plan.files,
        source="fixture",
    )


def _hidden_creation_flags() -> int:
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) if os.name == "nt" else 0


def run_hf_command(
    executable: str,
    arguments: Sequence[str],
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> subprocess.CompletedProcess[str]:
    """Run HF without printing command output or credential-bearing errors."""

    command = [executable, *arguments]
    environment = os.environ.copy()
    environment["HF_HUB_DISABLE_TELEMETRY"] = "1"
    environment["DO_NOT_TRACK"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    try:
        result = runner(
            command,
            cwd=Path(__file__).resolve().parents[1],
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            creationflags=_hidden_creation_flags(),
        )
    except (OSError, ValueError) as exc:
        raise ProvisionError("hf CLIを起動できません。hf CLIの導入を確認してください。") from exc
    return result


def load_remote_plan(
    executable: str,
    requested_revision: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> RemotePlan:
    requested = _safe_revision(requested_revision)
    result = run_hf_command(
        executable,
        [
            "models",
            "info",
            REPOSITORY,
            "--revision",
            requested,
            "--expand",
            "sha,siblings",
            "--format",
            "json",
        ],
        runner=runner,
    )
    if result.returncode != 0:
        raise ProvisionError(
            "HF metadata/accessを確認できません。モデル承認とhf CLIの認証状態を確認してください。"
        )
    try:
        payload = json.loads(result.stdout)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ProvisionError("HF metadataのJSON応答を検証できません。") from exc
    if not isinstance(payload, Mapping):
        raise ProvisionError("HF metadataの形式が不正です。")
    return parse_remote_metadata(payload, requested)


def _read_json(path: Path) -> Mapping[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, Mapping) else None


def load_receipt(path: Path) -> Mapping[str, Any] | None:
    value = _read_json(path)
    if value is None or value.get("schema_version") != RECEIPT_SCHEMA:
        return None
    if value.get("repository") != REPOSITORY:
        return None
    return value


def receipt_entries(receipt: Mapping[str, Any] | None) -> dict[str, Mapping[str, Any]]:
    if receipt is None:
        return {}
    raw = receipt.get("files")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return {}
    entries: dict[str, Mapping[str, Any]] = {}
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        category = item.get("category")
        filename = item.get("filename")
        if isinstance(category, str) and isinstance(filename, str):
            entries[f"{category}/{filename}"] = item
    return entries


def _download_metadata_candidates(path: Path, model_root: Path | None = None) -> tuple[Path, ...]:
    # ``hf download --local-dir <model-root> category/file`` writes the sidecar
    # below the root using the same category/file relative path.  The legacy
    # adjacent form is retained only for explicitly created old receipts.
    candidates: list[Path] = []
    if model_root is not None:
        try:
            relative = path.resolve(strict=False).relative_to(model_root.resolve(strict=False))
        except ValueError:
            relative = None
        if relative is not None:
            candidates.append(
                model_root.resolve(strict=False)
                / ".cache"
                / "huggingface"
                / "download"
                / f"{relative}.metadata"
            )
    candidates.append(path.parent / ".cache" / "huggingface" / "download" / f"{path.name}.metadata")
    return tuple(dict.fromkeys(candidates))


def local_hf_etag(path: Path, resolved_revision: str, model_root: Path | None = None) -> str | None:
    for metadata_path in _download_metadata_candidates(path, model_root):
        # huggingface_hub's local-dir metadata is a three-line file
        # (commit_hash, etag, timestamp).  Accept the JSON shape used by the
        # CPU mock as well, but never print either representation.
        metadata = _read_json(metadata_path)
        if metadata is not None:
            commit_hash = metadata.get("commit_hash")
            raw_etag = metadata.get("etag")
        else:
            try:
                lines = metadata_path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError):
                continue
            commit_hash = lines[0].strip() if len(lines) >= 1 else None
            raw_etag = lines[1].strip() if len(lines) >= 2 else None
        if commit_hash != resolved_revision:
            continue
        etag = _normalise_sha(raw_etag)
        if etag:
            return etag
    return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while block := handle.read(16 * 1024 * 1024):
                digest.update(block)
    except OSError as exc:
        raise ProvisionError("モデルファイルを読み込めません。") from exc
    return digest.hexdigest()


def _json_object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SafetensorsValidationError("safetensors headerに重複keyがあります")
        result[key] = value
    return result


def validate_safetensors_header(path: Path) -> dict[str, int]:
    """Read and validate only the bounded safetensors header.

    Tensor bytes are never loaded.  ``data_offsets`` are relative to the
    payload immediately after the header and must cover that payload exactly,
    in ordered non-overlapping intervals.
    """

    try:
        file_size = path.stat().st_size
        with path.open("rb") as handle:
            length_raw = handle.read(8)
            if len(length_raw) != 8:
                raise SafetensorsValidationError("safetensors header lengthが不足しています")
            header_length = struct.unpack("<Q", length_raw)[0]
            if not 2 <= header_length <= MAX_SAFETENSORS_HEADER_BYTES:
                raise SafetensorsValidationError("safetensors header lengthが範囲外です")
            header_end = 8 + header_length
            if header_end > file_size:
                raise SafetensorsValidationError("safetensors headerがfile末尾を越えています")
            header_raw = handle.read(header_length)
            if len(header_raw) != header_length:
                raise SafetensorsValidationError("safetensors headerが途中で終わっています")
    except SafetensorsValidationError:
        raise
    except (OSError, OverflowError, struct.error) as exc:
        raise SafetensorsValidationError("safetensors headerを読み込めません") from exc

    try:
        header = json.loads(
            header_raw.decode("utf-8"),
            object_pairs_hook=_json_object_without_duplicates,
        )
    except (UnicodeDecodeError, ValueError, SafetensorsValidationError) as exc:
        raise SafetensorsValidationError("safetensors header JSONが不正です") from exc
    if not isinstance(header, dict):
        raise SafetensorsValidationError("safetensors headerはJSON objectである必要があります")

    metadata = header.get("__metadata__")
    if metadata is not None and (
        not isinstance(metadata, dict)
        or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in metadata.items()
        )
    ):
        raise SafetensorsValidationError("safetensors __metadata__ が文字列mapではありません")

    body_size = file_size - header_end
    intervals: list[tuple[int, int]] = []
    tensor_count = 0
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        tensor_count += 1
        if not isinstance(name, str) or not name:
            raise SafetensorsValidationError("safetensors tensor nameが不正です")
        if not isinstance(tensor, dict) or set(tensor) != {"dtype", "shape", "data_offsets"}:
            raise SafetensorsValidationError("safetensors tensor metadataが不正です")

        dtype = tensor["dtype"]
        shape = tensor["shape"]
        offsets = tensor["data_offsets"]
        if not isinstance(dtype, str) or dtype not in SAFETENSORS_DTYPE_BITS:
            raise SafetensorsValidationError("safetensors dtypeが不正です")
        if (
            not isinstance(shape, list)
            or any(isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in shape)
        ):
            raise SafetensorsValidationError("safetensors shapeが不正です")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(
                isinstance(offset, bool) or not isinstance(offset, int) or offset < 0
                for offset in offsets
            )
        ):
            raise SafetensorsValidationError("safetensors data_offsetsが不正です")
        start, end = offsets
        if start > end or end > body_size:
            raise SafetensorsValidationError("safetensors data_offsetsがfile body範囲外です")
        element_count = 1
        for dimension in shape:
            element_count *= dimension
        bits = element_count * SAFETENSORS_DTYPE_BITS[dtype]
        if bits % 8 != 0 or (end - start) != bits // 8:
            raise SafetensorsValidationError("safetensors shape/dtypeとdata_offsets長が不一致です")
        intervals.append((start, end))

    if tensor_count == 0:
        raise SafetensorsValidationError("safetensors tensor entryがありません")
    intervals.sort()
    previous_end = 0
    for start, end in intervals:
        if start != previous_end:
            raise SafetensorsValidationError("safetensors tensor intervalが連続していません")
        previous_end = end
    if previous_end != body_size:
        raise SafetensorsValidationError("safetensors tensor intervalがfile body全体を被覆していません")

    return {"header_length": header_length, "tensor_count": tensor_count}


def _is_regular_file(path: Path) -> bool:
    try:
        return path.is_file() and not path.is_symlink()
    except OSError:
        return False


def _entry_for_spec(
    entries: Mapping[str, Mapping[str, Any]], spec: FileSpec
) -> Mapping[str, Any] | None:
    entry = entries.get(spec.key)
    return entry if isinstance(entry, Mapping) else None


def inspect_file(
    path: Path,
    remote: RemoteFile,
    resolved_revision: str,
    *,
    receipt_entry: Mapping[str, Any] | None = None,
    require_trusted_hash: bool = True,
    model_root: Path | None = None,
) -> FileStatus:
    """Verify one exact path.  No caller may replace a non-ready file."""

    if not path.exists():
        return FileStatus(remote.spec, "missing", path=path)
    if not _is_regular_file(path):
        return FileStatus(remote.spec, "invalid", path=path, reason="regular fileではありません")

    try:
        actual_size = path.stat().st_size
    except OSError:
        return FileStatus(remote.spec, "invalid", path=path, reason="sizeを読めません")

    expected_size = remote.size if remote.size is not None else remote.spec.size
    if expected_size is None and receipt_entry is not None:
        raw_size = receipt_entry.get("size")
        if isinstance(raw_size, int) and raw_size > 0:
            expected_size = raw_size
    if expected_size is not None and actual_size != expected_size:
        return FileStatus(
            remote.spec,
            "invalid",
            path=path,
            size=actual_size,
            reason="sizeが公式metadataと一致しません",
        )

    try:
        header_facts = validate_safetensors_header(path)
    except SafetensorsValidationError as exc:
        return FileStatus(
            remote.spec,
            "invalid",
            path=path,
            size=actual_size,
            reason=str(exc),
        )

    expected_sha = remote.sha256 if remote.sha256 is not None else remote.spec.sha256
    if expected_sha is None and receipt_entry is not None:
        expected_sha = _normalise_sha(receipt_entry.get("sha256"))
    if expected_sha is None:
        expected_sha = local_hf_etag(path, resolved_revision, model_root)
    if expected_sha is None and require_trusted_hash:
        return FileStatus(
            remote.spec,
            "unverified",
            path=path,
            size=actual_size,
            reason="公式hashまたは同一revisionのHF local metadataがありません",
            header_length=header_facts["header_length"],
            tensor_count=header_facts["tensor_count"],
        )

    actual_sha = sha256_file(path)
    if expected_sha is not None and actual_sha != expected_sha:
        return FileStatus(
            remote.spec,
            "invalid",
            path=path,
            size=actual_size,
            sha256=actual_sha,
            reason="SHA-256が一致しません。既存ファイルを上書きしません",
            header_length=header_facts["header_length"],
            tensor_count=header_facts["tensor_count"],
        )
    return FileStatus(
        remote.spec,
        "canonical",
        path=path,
        size=actual_size,
        sha256=actual_sha,
        verification=(
            "safetensors-header+remote-metadata"
            if remote.sha256
            else "safetensors-header+hf-local-metadata/receipt"
        ),
        header_length=header_facts["header_length"],
        tensor_count=header_facts["tensor_count"],
    )


def _same_file_or_path(left: Path, right: Path) -> bool:
    try:
        if left.resolve(strict=False) == right.resolve(strict=False):
            return True
        if left.exists() and right.exists():
            return os.path.samefile(left, right)
    except OSError:
        return False
    return False


def inspect_installation(
    model_root: Path,
    plan: RemotePlan,
    *,
    reuse_roots: Sequence[Path] = (),
    receipt: Mapping[str, Any] | None = None,
) -> tuple[FileStatus, ...]:
    """Inspect only the two download target paths and explicitly supplied candidates."""

    root = model_root.resolve(strict=False)
    model_entries = receipt_entries(receipt)
    statuses: list[FileStatus] = []
    for spec in FILE_SPECS:
        remote = plan.files[spec.key]
        target = root / spec.category / spec.filename
        target_status = inspect_file(
            target,
            remote,
            plan.resolved_revision,
            receipt_entry=_entry_for_spec(model_entries, spec),
            model_root=root,
        )
        if target_status.state in {"invalid", "unverified"}:
            statuses.append(target_status)
            continue
        if target_status.ready:
            statuses.append(target_status)
            continue

        shared_status: FileStatus | None = None
        for candidate_root in reuse_roots:
            candidate_root = candidate_root.resolve(strict=False)
            candidate = candidate_root / spec.category / spec.filename
            if _same_file_or_path(candidate, target):
                continue
            candidate_receipt = load_receipt(candidate_root / RECEIPT_NAME)
            if candidate_receipt is not None and candidate_receipt.get("resolved_revision") != plan.resolved_revision:
                candidate_receipt = None
            candidate_entry = _entry_for_spec(receipt_entries(candidate_receipt), spec)
            candidate_status = inspect_file(
                candidate,
                remote,
                plan.resolved_revision,
                receipt_entry=candidate_entry,
                model_root=candidate_root,
            )
            if candidate_status.state == "canonical":
                shared_status = FileStatus(
                    spec,
                    "shared",
                    path=candidate_status.path,
                    size=candidate_status.size,
                    sha256=candidate_status.sha256,
                    verification=candidate_status.verification,
                    header_length=candidate_status.header_length,
                    tensor_count=candidate_status.tensor_count,
                )
                break
        statuses.append(shared_status or target_status)
    return tuple(statuses)


def inspect_reused_vae(path: Path) -> FileStatus:
    """Verify the reused FLUX3 VAE.  Never download or copy it."""

    remote = RemoteFile(VAE_SPEC, size=VAE_SPEC.size, sha256=VAE_SPEC.sha256)
    status = inspect_file(
        path,
        remote,
        EXPECTED_REVISION,
        require_trusted_hash=True,
        model_root=None,
    )
    if status.state == "canonical":
        return FileStatus(
            VAE_SPEC,
            "reused",
            path=status.path,
            size=status.size,
            sha256=status.sha256,
            verification=status.verification,
            header_length=status.header_length,
            tensor_count=status.tensor_count,
        )
    if status.state == "missing":
        return FileStatus(
            VAE_SPEC,
            "missing",
            path=path,
            reason="再利用VAEが見つかりません。取得対象ではないため導入を中止します",
        )
    reason = status.reason or "再利用VAEを検証できません"
    if status.state == "invalid" and (
        "size" in reason or "SHA-256" in reason
    ):
        reason = "再利用VAEのsizeまたはSHA-256が一致しません。書き込みしません"
    return FileStatus(
        VAE_SPEC,
        "invalid",
        path=status.path,
        size=status.size,
        sha256=status.sha256,
        reason=reason,
        header_length=status.header_length,
        tensor_count=status.tensor_count,
    )


def inspect_targets(
    model_root: Path,
    plan: RemotePlan,
    *,
    vae_path: Path,
    reuse_roots: Sequence[Path] = (),
    receipt: Mapping[str, Any] | None = None,
) -> tuple[FileStatus, ...]:
    downloads = inspect_installation(
        model_root,
        plan,
        reuse_roots=reuse_roots,
        receipt=receipt,
    )
    return (*downloads, inspect_reused_vae(vae_path))


def _download_statuses(statuses: Sequence[FileStatus]) -> tuple[FileStatus, ...]:
    return tuple(status for status in statuses if status.spec.key in SPEC_BY_KEY)


def _hf_download_args(
    plan: RemotePlan,
    spec: FileSpec,
    destination_directory: Path | None,
    *,
    dry_run: bool,
) -> list[str]:
    args = [
        "download",
        REPOSITORY,
        spec.key,
        "--revision",
        plan.resolved_revision,
    ]
    if destination_directory is not None:
        args.extend(["--local-dir", str(destination_directory)])
    args.extend(["--format", "quiet"])
    if dry_run:
        args.append("--dry-run")
    return args


def preflight_downloads(
    executable: str,
    plan: RemotePlan,
    statuses: Sequence[FileStatus],
    model_root: Path,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> None:
    """Check all missing download files before starting any download."""

    del model_root
    for status in _download_statuses(statuses):
        if status.state != "missing":
            continue
        result = run_hf_command(
            executable,
            _hf_download_args(plan, status.spec, None, dry_run=True),
            runner=runner,
        )
        if result.returncode != 0:
            raise ProvisionError(
                f"HF gate/accessを確認できないため取得を開始しません: {status.spec.filename}"
            )


def download_missing(
    executable: str,
    plan: RemotePlan,
    statuses: Sequence[FileStatus],
    model_root: Path,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> None:
    for status in _download_statuses(statuses):
        if status.state != "missing":
            continue
        assert status.path is not None
        status.path.parent.mkdir(parents=True, exist_ok=True)
        result = run_hf_command(
            executable,
            _hf_download_args(plan, status.spec, model_root, dry_run=False),
            runner=runner,
        )
        if result.returncode != 0:
            raise ProvisionError(f"HF取得に失敗しました: {status.spec.filename}")


def _validate_statuses_before_apply(statuses: Sequence[FileStatus]) -> None:
    for status in statuses:
        if status.spec.key == VAE_SPEC.key:
            if status.state != "reused":
                raise ProvisionError(
                    status.reason
                    or "再利用VAEのsizeまたはSHA-256が一致しません。書き込みしません"
                )
            continue
        if status.state in {"invalid", "unverified"}:
            raise ProvisionError(
                f"既存ファイルを保護するため取得を中止します: {status.spec.filename}（{status.reason}）"
            )


def _receipt_payload(plan: RemotePlan, statuses: Sequence[FileStatus]) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for status in statuses:
        if (
            not status.ready
            or status.path is None
            or status.size is None
            or status.sha256 is None
            or status.header_length is None
            or status.tensor_count is None
            or status.tensor_count <= 0
        ):
            raise ProvisionError("2ファイルと再利用VAEすべての検証が完了していません。")
        if status.spec.key == VAE_SPEC.key:
            source = "reused"
        elif status.state == "shared":
            source = "shared"
        else:
            source = "canonical"
        files.append(
            {
                "category": status.spec.category,
                "filename": status.spec.filename,
                "relative_path": (
                    str(status.path)
                    if status.spec.key == VAE_SPEC.key
                    else f"{status.spec.category}/{status.spec.filename}"
                ),
                "size": status.size,
                "sha256": status.sha256,
                "safetensors": {
                    "header_length": status.header_length,
                    "tensor_count": status.tensor_count,
                },
                "source": source,
                "verification": status.verification,
                "verified": True,
            }
        )
    download_count = sum(1 for status in statuses if status.spec.key in SPEC_BY_KEY)
    vae_count = sum(1 for status in statuses if status.spec.key == VAE_SPEC.key)
    return {
        "schema_version": RECEIPT_SCHEMA,
        "repository": REPOSITORY,
        "requested_revision": plan.requested_revision,
        "resolved_revision": plan.resolved_revision,
        "files": files,
        "exact_file_count": download_count,
        "reused_vae": vae_count == 1,
        "verified": download_count == len(FILE_SPECS) and vae_count == 1,
        "secret_free": True,
    }


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _yaml_scalar(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _normcase_path(path: Path) -> str:
    return os.path.normcase(str(path))


def _is_default_model_root(path: Path) -> bool:
    candidate = _normcase_path(path)
    if candidate in {_normcase_path(DEFAULT_MODEL_ROOT), _normcase_path(PHYSICAL_MODEL_ROOT)}:
        return True
    try:
        resolved = _normcase_path(path.resolve(strict=False))
    except OSError:
        return False
    aliases = {_normcase_path(PHYSICAL_MODEL_ROOT)}
    try:
        aliases.add(_normcase_path(DEFAULT_MODEL_ROOT.resolve(strict=False)))
    except OSError:
        pass
    try:
        aliases.add(_normcase_path(PHYSICAL_MODEL_ROOT.resolve(strict=False)))
    except OSError:
        pass
    return resolved in aliases


def yaml_model_base(model_root: Path) -> Path:
    """Launcher rejects reparse points, so default D: root is emitted as F:."""

    if _is_default_model_root(model_root):
        return PHYSICAL_MODEL_ROOT
    return model_root.resolve(strict=False)


def split_top_level_yaml_blocks(text: str) -> list[tuple[str | None, str]]:
    blocks: list[tuple[str | None, list[str]]] = []
    current_key: str | None = None
    current: list[str] = []
    for line in text.splitlines(keepends=True):
        if line[:1] not in {" ", "\t", "-"}:
            match = TOP_LEVEL_YAML_KEY_RE.match(line)
            if match:
                if current:
                    blocks.append((current_key, "".join(current)))
                current_key = match.group(1)
                current = [line]
                continue
        current.append(line)
    if current:
        blocks.append((current_key, "".join(current)))
    return [(key, body) for key, body in blocks]


def _is_owned_yaml_key(key: str | None) -> bool:
    return key == OWNED_YAML_KEY or (isinstance(key, str) and key.startswith(OWNED_YAML_KEY + "_"))


def render_extra_model_paths(statuses: Sequence[FileStatus], model_root: Path) -> str:
    """Render only verified download paths.  Never emit a vae folder."""

    groups: dict[str, list[str]] = {}
    for status in _download_statuses(statuses):
        if not status.ready or status.path is None:
            raise ProvisionError("未検証ファイルをextra-model-pathsへ出力できません。")
        if status.spec.category == "vae":
            raise ProvisionError("MOSS配下へvaeフォルダを出力しません。")
        category_root = status.path.resolve(strict=False).parent
        base_root = category_root.parent
        if _is_default_model_root(base_root):
            base_root = PHYSICAL_MODEL_ROOT
        elif _is_default_model_root(model_root) and _same_file_or_path(
            base_root, model_root.resolve(strict=False)
        ):
            base_root = PHYSICAL_MODEL_ROOT
        key = str(base_root)
        categories = groups.setdefault(key, [])
        if status.spec.category not in categories:
            categories.append(status.spec.category)

    if not groups:
        raise ProvisionError("検証済みのdiffusion_models/text_encodersがありません。")

    lines = [
        "# MOSS-Image（diffusion_models / text_encoders）。vaeは既存FLUX3 mappingを再利用。",
    ]
    items = list(groups.items())
    for index, (base_root, categories) in enumerate(items, start=1):
        key = OWNED_YAML_KEY if len(items) == 1 else f"{OWNED_YAML_KEY}_{index}"
        lines.append(f"{key}:")
        lines.append(f"  base_path: {_yaml_scalar(base_root)}")
        for category in categories:
            if category == "vae":
                raise ProvisionError("MOSS配下へvaeフォルダを出力しません。")
            lines.append(f"  {category}: {_yaml_scalar(category)}")
    return "\n".join(lines) + "\n"


def merge_extra_model_paths(existing: str | None, moss_block: str) -> str:
    """Keep existing top-level YAML keys.  Replace only the MOSS-owned key."""

    moss = moss_block if moss_block.endswith("\n") else moss_block + "\n"
    if existing is None or not existing.strip():
        return moss
    blocks = split_top_level_yaml_blocks(existing)
    if not any(key is not None and not _is_owned_yaml_key(key) for key, _body in blocks):
        if not any(key is not None for key, _body in blocks) and existing.strip():
            raise ProvisionError("既存extra-model-pathsのtop-level keyを保持できないため書き込みしません。")
    merged: list[str] = []
    replaced = False
    for key, body in blocks:
        if _is_owned_yaml_key(key):
            if not replaced:
                merged.append(moss)
                replaced = True
            continue
        merged.append(body if body.endswith("\n") else body + "\n")
    if not replaced:
        if merged and not merged[-1].endswith("\n"):
            merged[-1] += "\n"
        merged.append(moss)
    return "".join(merged)


def write_extra_model_paths(path: Path, moss_block: str) -> None:
    existing: str | None = None
    if path.exists():
        if not _is_regular_file(path):
            raise ProvisionError("既存extra-model-pathsを共有ファイルとして読めません。")
        try:
            existing = path.read_text(encoding="utf-8-sig")
        except OSError as exc:
            raise ProvisionError("既存extra-model-pathsを読み込めません。") from exc
    content = merge_extra_model_paths(existing, moss_block)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    try:
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _receipt_plan(receipt: Mapping[str, Any], requested_revision: str) -> RemotePlan:
    resolved = _normalise_commit(receipt.get("resolved_revision"))
    if resolved is None:
        raise ProvisionError("receiptのresolved_revisionが不正です。")
    if resolved != EXPECTED_REVISION:
        raise ProvisionError("receiptのresolved_revisionが固定revisionと一致しません。")
    entries = receipt_entries(receipt)
    download_keys = set(SPEC_BY_KEY)
    present = set(entries) & download_keys
    if present != download_keys:
        raise ProvisionError("receiptが2ファイルの完全な集合ではありません。")
    vae_entry = entries.get(VAE_SPEC.key)
    if not isinstance(vae_entry, Mapping):
        raise ProvisionError("receiptに再利用VAEがありません。")
    if vae_entry.get("source") != "reused":
        raise ProvisionError("receiptのVAEはreusedである必要があります。")
    vae_sha = _normalise_sha(vae_entry.get("sha256"))
    vae_size = vae_entry.get("size")
    if vae_sha != VAE_SPEC.sha256 or vae_size != VAE_SPEC.size:
        raise ProvisionError("receiptの再利用VAEが固定size/SHA-256と一致しません。")
    files: dict[str, RemoteFile] = {}
    for spec in FILE_SPECS:
        entry = entries[spec.key]
        size = entry.get("size")
        if not isinstance(size, int) or size <= 0:
            raise ProvisionError("receiptのsizeが不正です。")
        if size != spec.size:
            raise ProvisionError("receiptのsizeが固定値と一致しません。")
        sha = _normalise_sha(entry.get("sha256"))
        if sha is None or sha != spec.sha256:
            raise ProvisionError("receiptのSHA-256が不正です。")
        files[spec.key] = RemoteFile(spec, size=size, sha256=sha)
    return RemotePlan(requested_revision=requested_revision, resolved_revision=resolved, files=files, source="receipt")


def _format_statuses(statuses: Sequence[FileStatus]) -> None:
    for status in statuses:
        detail = status.state
        if status.verification:
            detail += f" ({status.verification})"
        print(f"{status.spec.key}: {detail}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="読み取り専用で検証する（既定）")
    mode.add_argument("--apply", action="store_true", help="2ファイルの取得・配置を明示実行する")
    parser.add_argument("--offline", action="store_true", help="ネットワーク/HF CLIを使わずreceiptだけで確認する")
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument(
        "--revision",
        default=EXPECTED_REVISION,
        help="HF branch/tag/40桁commit（取得時に固定commitへ照合）",
    )
    parser.add_argument("--reuse-root", action="append", type=Path, default=[], help="同名公式file再利用候補root（必要な回数だけ指定）")
    parser.add_argument(
        "--vae-path",
        type=Path,
        default=DEFAULT_VAE_PATH,
        help="再利用するflux2-vae.safetensors（既定は既存FLUX3 vae）",
    )
    parser.add_argument("--metadata-json", type=Path, help="CPU test用のHF metadata fixture（ネットワーク不要）")
    parser.add_argument("--hf-executable", default="hf", help="利用するHF CLIの実行ファイル")
    parser.add_argument("--write-path-config", type=Path, help="検証済みpathだけでextra-model-paths YAMLを生成/merge")
    return parser


def run_operator(
    args: argparse.Namespace,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> int:
    apply = bool(args.apply)
    if args.offline and apply:
        raise ProvisionError("--offline と --apply は併用できません。")
    if args.write_path_config and not apply:
        raise ProvisionError("--write-path-config は --apply と併用してください。")

    model_root = Path(args.model_root).resolve(strict=False)
    vae_path = Path(args.vae_path)
    receipt_path = model_root / RECEIPT_NAME
    requested_revision = _safe_revision(str(args.revision))
    if args.metadata_json:
        plan = parse_fixture_metadata(Path(args.metadata_json), requested_revision)
    elif args.offline:
        receipt = load_receipt(receipt_path)
        if receipt is None:
            raise ProvisionError("offline確認には検証済みreceiptが必要です。")
        plan = _receipt_plan(receipt, requested_revision)
    else:
        plan = load_remote_plan(str(args.hf_executable), requested_revision, runner=runner)

    receipt = load_receipt(receipt_path)
    if receipt is not None and receipt.get("resolved_revision") != plan.resolved_revision:
        # A receipt from a different immutable revision cannot establish the
        # identity of the current plan.  Keep the file untouched and require
        # HF local metadata or a fresh download to prove it.
        receipt = None
    reuse_roots = tuple(Path(item) for item in args.reuse_root)
    statuses = inspect_targets(
        model_root,
        plan,
        vae_path=vae_path,
        reuse_roots=reuse_roots,
        receipt=receipt,
    )
    _validate_statuses_before_apply(statuses)

    if apply:
        missing = [status for status in _download_statuses(statuses) if status.state == "missing"]
        if missing:
            preflight_downloads(str(args.hf_executable), plan, statuses, model_root, runner=runner)
            download_missing(str(args.hf_executable), plan, statuses, model_root, runner=runner)
            receipt = load_receipt(receipt_path)
            statuses = inspect_targets(
                model_root,
                plan,
                vae_path=vae_path,
                reuse_roots=reuse_roots,
                receipt=receipt,
            )
            _validate_statuses_before_apply(statuses)
        if any(not status.ready for status in statuses):
            raise ProvisionError("2ファイルと再利用VAEすべてが検証済みになるまで完了扱いにしません。")
        write_json_atomic(receipt_path, _receipt_payload(plan, statuses))
        if args.write_path_config:
            write_extra_model_paths(
                Path(args.write_path_config), render_extra_model_paths(statuses, model_root)
            )
    elif not args.offline and not args.metadata_json and any(
        status.state == "missing" for status in _download_statuses(statuses)
    ):
        # A real online check also performs a no-write dry-run for every
        # missing exact repo path so an approved gate is distinguishable from
        # metadata-only visibility.  No local-dir is passed here.
        preflight_downloads(str(args.hf_executable), plan, statuses, model_root, runner=runner)

    _format_statuses(statuses)
    ready = all(status.ready for status in statuses)
    if ready:
        print("MOSS-Image readiness: READY (2 files verified; VAE reused; GPU/runtime update not performed)")
        return 0
    print("MOSS-Image readiness: NOT_READY (no file or trusted metadata)")
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run_operator(args)
    except ProvisionError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
