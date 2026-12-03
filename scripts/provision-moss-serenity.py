"""MOSS Serenity の固定公開 safetensors だけを検証・取得する。

既定は読み取り専用の ``--check`` で、Serenity INT8だけを必須資産として確認する。
``--turbo`` を付けた場合だけBase DMD LoRAも確認対象になり、``--download`` を
明示した場合だけHugging Faceの固定 revisionから選択済み資産を取得する。API metadata、hf CLI、
token、login、custom node、ComfyUI、GPU、既存のMOSS SFT DMD LoRAには触れない。

既存の対象ファイルは size と SHA-256 が一致する場合だけ再利用する。不一致の
ファイル、途中ファイル、path traversal、symlink、空き容量不足が一つでもある
場合は、どのファイルも書き込まずに停止する。取得中のファイルは同じ保存先の
``.part`` に作り、検証後に同一ボリューム上で原子的に配置する。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

SERENITY_REPOSITORY = "malcolmrey/moss-serenity"
SERENITY_REVISION = "70f37fc5c222d41effff29e6a6a666e8064f6599"
SERENITY_FILENAME = "serenity_base_v1_24000_int8_convrot.safetensors"
SERENITY_SIZE = 5_413_708_446
SERENITY_SHA256 = "521a740fdb89e8c021ba37356eee7f07f8cab2a4be100db0ad1381bcd6d0ac68"

TURBO_REPOSITORY = "lodestones/MOSS-Image-Base-8-steps-dmd"
TURBO_REVISION = "b9ea04f07123bc4e80b2e07a6eea756b92b25ef5"
TURBO_FILENAME = "lora.safetensors"
TURBO_SIZE = 1_189_176_800
TURBO_SHA256 = "f0e6cd07f222dfaea798afe3b796e2c2995cadfd44ad56e02ca616f0467aec28"

DEFAULT_MODEL_ROOT = Path(r"D:\AI\models\Cold_F\image\MOSS")
DEFAULT_LORA_ROOT = DEFAULT_MODEL_ROOT
SERENITY_RELATIVE_PATH = PurePosixPath("diffusion_models") / SERENITY_FILENAME
TURBO_RELATIVE_PATH = PurePosixPath("loras/moss-serenity-dmd") / TURBO_FILENAME
MIN_FREE_SPACE_MARGIN = 256 * 1024**2
READ_CHUNK_BYTES = 8 * 1024**2
URL_TIMEOUT_SECONDS = 120
MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024


class ProvisionError(RuntimeError):
    """安全に表示できる導入阻害条件。"""


class SafetensorsValidationError(ValueError):
    """safetensors の bounded header 検証エラー。"""


@dataclass(frozen=True)
class AssetSpec:
    """固定された公開ファイルとそのローカル配置。"""

    key: str
    repository: str
    revision: str
    filename: str
    relative_path: PurePosixPath
    root_key: str
    size: int
    sha256: str
    license: str = "Apache-2.0"

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repository}/resolve/{self.revision}/{self.filename}"

    @property
    def destination(self) -> PurePosixPath:
        return self.relative_path


SERENITY_ASSET = AssetSpec(
    key="serenity-base-int8",
    repository=SERENITY_REPOSITORY,
    revision=SERENITY_REVISION,
    filename=SERENITY_FILENAME,
    relative_path=SERENITY_RELATIVE_PATH,
    root_key="model",
    size=SERENITY_SIZE,
    sha256=SERENITY_SHA256,
)
TURBO_ASSET = AssetSpec(
    key="serenity-turbo-dmd",
    repository=TURBO_REPOSITORY,
    revision=TURBO_REVISION,
    filename=TURBO_FILENAME,
    relative_path=TURBO_RELATIVE_PATH,
    root_key="lora",
    size=TURBO_SIZE,
    sha256=TURBO_SHA256,
)
ASSETS: tuple[AssetSpec, ...] = (SERENITY_ASSET, TURBO_ASSET)
REQUIRED_ASSETS: tuple[AssetSpec, ...] = (SERENITY_ASSET,)
OPTIONAL_ASSETS: tuple[AssetSpec, ...] = (TURBO_ASSET,)
# Alias kept explicit for small callers and tests that expect a file-spec list.
FILE_SPECS = ASSETS


def selected_assets(*, turbo: bool = False) -> tuple[AssetSpec, ...]:
    """Return the required Full asset, plus Turbo only when explicitly requested."""

    return (*REQUIRED_ASSETS, *OPTIONAL_ASSETS) if turbo else REQUIRED_ASSETS


@dataclass(frozen=True)
class AssetStatus:
    spec: AssetSpec
    state: str
    path: Path
    size: int | None = None
    sha256: str | None = None
    reason: str | None = None

    @property
    def ready(self) -> bool:
        return self.state == "verified"


@dataclass(frozen=True)
class Preflight:
    roots: Mapping[str, Path]
    statuses: tuple[AssetStatus, ...]
    missing_bytes_by_root: Mapping[str, int]
    free_bytes_by_root: Mapping[str, int]
    required_bytes_by_root: Mapping[str, int]

    @property
    def root(self) -> Path:
        """Compatibility alias for callers that only use the model root."""

        return self.roots["model"]

    @property
    def missing_bytes(self) -> int:
        return sum(self.missing_bytes_by_root.values())

    @property
    def free_bytes(self) -> int:
        return sum(self.free_bytes_by_root.values())

    @property
    def required_bytes(self) -> int:
        return sum(self.required_bytes_by_root.values())

    @property
    def ready(self) -> bool:
        return all(status.ready for status in self.statuses)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while block := handle.read(READ_CHUNK_BYTES):
                digest.update(block)
    except OSError as exc:
        raise ProvisionError(f"既存ファイルを読み込めません: {path.name}") from exc
    return digest.hexdigest()


def _json_object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SafetensorsValidationError("safetensors header に重複keyがあります")
        result[key] = value
    return result


def validate_safetensors(path: Path) -> None:
    """ヘッダーだけを読み、対象が safetensors として解釈可能か確認する。"""

    try:
        file_size = path.stat().st_size
        with path.open("rb") as handle:
            raw_length = handle.read(8)
            if len(raw_length) != 8:
                raise SafetensorsValidationError("safetensors header length が不足しています")
            header_length = struct.unpack("<Q", raw_length)[0]
            if not 2 <= header_length <= MAX_SAFETENSORS_HEADER_BYTES:
                raise SafetensorsValidationError("safetensors header length が範囲外です")
            header_end = 8 + header_length
            if header_end > file_size:
                raise SafetensorsValidationError("safetensors header が末尾を越えています")
            header_raw = handle.read(header_length)
    except SafetensorsValidationError:
        raise
    except (OSError, OverflowError, struct.error) as exc:
        raise SafetensorsValidationError("safetensors header を読み込めません") from exc

    if len(header_raw) != header_length:
        raise SafetensorsValidationError("safetensors header が途中で終わっています")
    try:
        header = json.loads(
            header_raw.decode("utf-8"), object_pairs_hook=_json_object_without_duplicates
        )
    except (UnicodeDecodeError, ValueError, SafetensorsValidationError) as exc:
        raise SafetensorsValidationError("safetensors header JSON が不正です") from exc
    if not isinstance(header, dict):
        raise SafetensorsValidationError("safetensors header はJSON objectである必要があります")
    tensor_names = [name for name in header if name != "__metadata__"]
    if not tensor_names:
        raise SafetensorsValidationError("safetensors tensor entry がありません")
    for name in tensor_names:
        tensor = header[name]
        if not isinstance(name, str) or not name:
            raise SafetensorsValidationError("safetensors tensor name が不正です")
        if not isinstance(tensor, dict):
            raise SafetensorsValidationError("safetensors tensor metadata が不正です")
        if not {"dtype", "shape", "data_offsets"}.issubset(tensor):
            raise SafetensorsValidationError("safetensors tensor metadata が不足しています")


def _lexists(path: Path) -> bool:
    return os.path.lexists(path)


def _resolved_root(root: Path) -> Path:
    resolved = Path(root).expanduser().resolve(strict=False)
    if _lexists(resolved) and not resolved.is_dir():
        raise ProvisionError(f"model root がディレクトリではありません: {resolved}")
    return resolved


def _target_path(root: Path, spec: AssetSpec) -> Path:
    """Resolve a target and reject escape through relative paths or symlinks."""

    relative = Path(spec.relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ProvisionError(f"保存先相対パスが不正です: {spec.relative_path}")
    if relative.name != spec.filename or Path(spec.filename).name != spec.filename:
        raise ProvisionError(f"allowlist filename が不正です: {spec.filename}")
    root_resolved = _resolved_root(root)
    candidate = root_resolved.joinpath(relative)
    resolved_candidate = candidate.resolve(strict=False)
    try:
        resolved_candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ProvisionError(f"保存先がmodel rootの外側です: {spec.relative_path}") from exc
    return candidate


def _nearest_existing_directory(path: Path) -> Path:
    current = path if path.is_dir() else path.parent
    while not _lexists(current):
        if current == current.parent:
            return current
        current = current.parent
    if current.is_file():
        current = current.parent
    return current.resolve(strict=False)


def _free_bytes(root: Path, disk_usage: Callable[[str | os.PathLike[str]], Any]) -> int:
    try:
        return int(disk_usage(_nearest_existing_directory(root)).free)
    except (OSError, AttributeError, TypeError, ValueError) as exc:
        raise ProvisionError("保存先ボリュームの空き容量を確認できません") from exc


def _inspect_target(root: Path, spec: AssetSpec) -> AssetStatus:
    target = _target_path(root, spec)
    partial = target.with_name(target.name + ".part")
    if _lexists(partial):
        return AssetStatus(
            spec,
            "partial",
            target,
            reason="既存の.partを自動削除・上書きしないため停止します",
        )
    if not _lexists(target):
        return AssetStatus(spec, "missing", target)
    if target.is_symlink():
        return AssetStatus(spec, "invalid", target, reason="対象ファイルがsymlinkです")
    if not target.is_file():
        return AssetStatus(spec, "invalid", target, reason="対象パスがregular fileではありません")
    try:
        actual_size = target.stat().st_size
    except OSError:
        return AssetStatus(spec, "invalid", target, reason="対象ファイルのsizeを確認できません")
    if actual_size != spec.size:
        return AssetStatus(
            spec,
            "invalid",
            target,
            size=actual_size,
            reason=f"sizeが一致しません（expected={spec.size}, actual={actual_size}）",
        )
    try:
        actual_sha256 = sha256_file(target)
    except ProvisionError as exc:
        return AssetStatus(spec, "invalid", target, size=actual_size, reason=str(exc))
    if actual_sha256 != spec.sha256:
        return AssetStatus(
            spec,
            "invalid",
            target,
            size=actual_size,
            sha256=actual_sha256,
            reason="SHA-256が一致しません",
        )
    try:
        validate_safetensors(target)
    except SafetensorsValidationError as exc:
        return AssetStatus(
            spec,
            "invalid",
            target,
            size=actual_size,
            sha256=actual_sha256,
            reason=f"safetensors検証に失敗しました: {exc}",
        )
    return AssetStatus(spec, "verified", target, actual_size, actual_sha256)


def preflight(
    model_root: Path,
    *,
    lora_root: Path | None = None,
    assets: Sequence[AssetSpec] | None = None,
    turbo: bool = False,
    disk_usage: Callable[[str | os.PathLike[str]], Any] = shutil.disk_usage,
) -> Preflight:
    """全対象の既存状態・path containment・空き容量を一度に確認する。"""

    selected = tuple(assets) if assets is not None else selected_assets(turbo=turbo)
    roots: dict[str, Path] = {
        "model": _resolved_root(Path(model_root)),
        "lora": _resolved_root(Path(lora_root if lora_root is not None else model_root)),
    }
    statuses = tuple(_inspect_target(roots[spec.root_key], spec) for spec in selected)
    problems = [
        f"{status.spec.filename}: {status.reason or status.state}"
        for status in statuses
        if status.state in {"invalid", "partial"}
    ]
    if problems:
        raise ProvisionError("事前検証に失敗しました。書き込みは行いません: " + "; ".join(problems))
    missing_bytes_by_root = {
        key: sum(
            status.spec.size
            for status in statuses
            if status.state == "missing" and status.spec.root_key == key
        )
        for key in roots
    }
    free_bytes_by_root = {key: _free_bytes(root, disk_usage) for key, root in roots.items()}
    required_bytes_by_root = {
        key: missing_bytes_by_root[key] + (MIN_FREE_SPACE_MARGIN if missing_bytes_by_root[key] else 0)
        for key in roots
    }
    insufficient = [
        f"{key}: required={required_bytes_by_root[key]} bytes, free={free_bytes_by_root[key]} bytes"
        for key in roots
        if free_bytes_by_root[key] < required_bytes_by_root[key]
    ]
    if insufficient:
        raise ProvisionError("空き容量が不足しています。" + "; ".join(insufficient))
    return Preflight(
        roots,
        statuses,
        missing_bytes_by_root,
        free_bytes_by_root,
        required_bytes_by_root,
    )


def _read_response_chunks(response: Any) -> Iterator[bytes]:
    while True:
        block = response.read(READ_CHUNK_BYTES)
        if not block:
            return
        yield block


def _download_to_part(
    spec: AssetSpec,
    target: Path,
    *,
    opener: Callable[..., Any] = urllib.request.urlopen,
    timeout: int = URL_TIMEOUT_SECONDS,
) -> None:
    partial = target.with_name(target.name + ".part")
    if _lexists(partial):
        raise ProvisionError(f"既存の.partを上書きしません: {partial.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    written = 0
    request = urllib.request.Request(
        spec.url,
        headers={"User-Agent": "ComfyUI-Workbench/moss-serenity-provisioner"},
    )
    try:
        with opener(request, timeout=timeout) as response, partial.open("xb") as handle:
            for block in _read_response_chunks(response):
                written += len(block)
                if written > spec.size:
                    raise ProvisionError(f"取得sizeが大きすぎます: {spec.filename}")
                digest.update(block)
                handle.write(block)
            handle.flush()
            os.fsync(handle.fileno())
    except ProvisionError:
        raise
    except Exception as exc:  # urllib errors vary by Python/platform.
        raise ProvisionError(f"公開HFファイルを取得できません: {spec.filename}") from exc

    actual_sha256 = digest.hexdigest()
    if written != spec.size or actual_sha256 != spec.sha256:
        raise ProvisionError(
            f"取得ファイルの検証に失敗しました: {spec.filename} "
            f"(size={written}, sha256={actual_sha256})"
        )
    try:
        validate_safetensors(partial)
    except SafetensorsValidationError as exc:
        raise ProvisionError(f"取得ファイルのsafetensors検証に失敗しました: {spec.filename}") from exc

    # A target appearing after preflight is a race.  Never replace it.
    if _lexists(target):
        raise ProvisionError(f"取得中に既存ファイルが作成されたため配置しません: {target.name}")
    try:
        os.replace(partial, target)
    except OSError as exc:
        raise ProvisionError(f"検証済みファイルを原子的に配置できません: {target.name}") from exc


def download_missing(
    plan: Preflight,
    *,
    opener: Callable[..., Any] = urllib.request.urlopen,
    timeout: int = URL_TIMEOUT_SECONDS,
) -> tuple[AssetStatus, ...]:
    """Preflight済みのmissingだけを順番に取得する。"""

    for root in plan.roots.values():
        if not root.exists():
            root.mkdir(parents=True, exist_ok=True)
    for status in plan.statuses:
        if status.state == "missing":
            _download_to_part(status.spec, status.path, opener=opener, timeout=timeout)
    return tuple(
        _inspect_target(plan.roots[status.spec.root_key], status.spec)
        for status in plan.statuses
    )


def _format_status(status: AssetStatus) -> str:
    detail = status.state
    if status.reason:
        detail += f" ({status.reason})"
    return f"{status.spec.key}: {detail} -> {status.path}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="既存ファイルと空き容量だけを確認する（既定）")
    mode.add_argument(
        "--download",
        "--apply",
        dest="download",
        action="store_true",
        help="固定URLから選択済みのmissingファイルだけを取得する",
    )
    parser.add_argument(
        "--turbo",
        action="store_true",
        help="任意のBase DMD Turbo LoRAも確認・取得対象に含める",
    )
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--lora-root", type=Path, default=DEFAULT_LORA_ROOT)
    return parser


def run_operator(
    args: argparse.Namespace,
    *,
    opener: Callable[..., Any] = urllib.request.urlopen,
    disk_usage: Callable[[str | os.PathLike[str]], Any] = shutil.disk_usage,
) -> int:
    turbo = bool(getattr(args, "turbo", False))
    plan = preflight(
        Path(args.model_root),
        lora_root=Path(getattr(args, "lora_root", DEFAULT_LORA_ROOT)),
        turbo=turbo,
        disk_usage=disk_usage,
    )
    for status in plan.statuses:
        print(_format_status(status))
    print(
        f"preflight: missing_bytes={plan.missing_bytes} free_bytes={plan.free_bytes} "
        f"required_bytes={plan.required_bytes}"
    )
    if not args.download:
        if plan.ready:
            label = "Full + Turbo files" if turbo else "Full Serenity file"
            print(f"MOSS Serenity readiness: READY ({label} verified; no download/runtime performed)")
            return 0
        print("MOSS Serenity readiness: NOT_READY (download not requested)")
        return 1
    statuses = download_missing(plan, opener=opener)
    if not all(status.ready for status in statuses):
        raise ProvisionError("選択済みファイルの配置後検証が完了しませんでした")
    label = "Full + Turbo files" if turbo else "Full Serenity file"
    print(f"MOSS Serenity readiness: READY ({label} verified; runtime/GPU update not performed)")
    return 0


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
