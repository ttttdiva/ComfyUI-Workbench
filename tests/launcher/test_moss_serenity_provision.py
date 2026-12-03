"""MOSS Serenity provisioner のCPU/no-network契約を検証する。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "provision-moss-serenity.py"
SPEC = importlib.util.spec_from_file_location("moss_serenity_provision_test", SCRIPT)
assert SPEC and SPEC.loader
PROVISION = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = PROVISION
SPEC.loader.exec_module(PROVISION)


@pytest.fixture
def work_root() -> Path:
    base = ROOT / ".runtime" / "moss-serenity-provision"
    root = base / f"pytest-{uuid4().hex}"
    root.mkdir(parents=True, exist_ok=False)
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)
        try:
            base.rmdir()
        except OSError:
            pass


def _safetensors(payload: bytes) -> bytes:
    header = {
        "__metadata__": {"fixture": "moss-serenity"},
        "tensor": {
            "dtype": "U8",
            "shape": [len(payload)],
            "data_offsets": [0, len(payload)],
        },
    }
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw + payload


def _asset(
    name: str,
    payload: bytes,
    *,
    root_key: str,
    relative_path: str,
    url: str | None = None,
) -> PROVISION.AssetSpec:
    del url
    return PROVISION.AssetSpec(
        key=name,
        repository="fixture/publisher",
        revision="a" * 40,
        filename=name + ".safetensors",
        relative_path=PROVISION.PurePosixPath(relative_path) / (name + ".safetensors"),
        root_key=root_key,
        size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )


def _free_disk(value: int):
    return lambda _path: SimpleNamespace(free=value)


def test_allowlist_uses_fixed_public_revisions_and_distinct_turbo_directory() -> None:
    assert PROVISION.FILE_SPECS == (PROVISION.SERENITY_ASSET, PROVISION.TURBO_ASSET)
    assert PROVISION.REQUIRED_ASSETS == (PROVISION.SERENITY_ASSET,)
    assert PROVISION.OPTIONAL_ASSETS == (PROVISION.TURBO_ASSET,)
    assert PROVISION.selected_assets() == (PROVISION.SERENITY_ASSET,)
    assert PROVISION.selected_assets(turbo=True) == PROVISION.FILE_SPECS
    assert PROVISION.SERENITY_ASSET.repository == "malcolmrey/moss-serenity"
    assert PROVISION.SERENITY_ASSET.revision == "70f37fc5c222d41effff29e6a6a666e8064f6599"
    assert PROVISION.SERENITY_ASSET.filename == "serenity_base_v1_24000_int8_convrot.safetensors"
    assert PROVISION.SERENITY_ASSET.size == 5_413_708_446
    assert PROVISION.SERENITY_ASSET.sha256 == (
        "521a740fdb89e8c021ba37356eee7f07f8cab2a4be100db0ad1381bcd6d0ac68"
    )
    assert PROVISION.TURBO_ASSET.repository == "lodestones/MOSS-Image-Base-8-steps-dmd"
    assert PROVISION.TURBO_ASSET.revision == "b9ea04f07123bc4e80b2e07a6eea756b92b25ef5"
    assert PROVISION.TURBO_ASSET.size == 1_189_176_800
    assert PROVISION.TURBO_ASSET.sha256 == (
        "f0e6cd07f222dfaea798afe3b796e2c2995cadfd44ad56e02ca616f0467aec28"
    )
    assert str(PROVISION.TURBO_ASSET.relative_path) == "loras/moss-serenity-dmd/lora.safetensors"
    assert "moss-dmd" not in str(PROVISION.TURBO_ASSET.relative_path)
    assert PROVISION.SERENITY_ASSET.url.endswith(
        "/resolve/70f37fc5c222d41effff29e6a6a666e8064f6599/"
        "serenity_base_v1_24000_int8_convrot.safetensors"
    )


def test_full_only_readiness_does_not_require_absent_turbo_lora(work_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_root = work_root / "moss"
    lora_root = work_root / "portable" / "models"
    first_payload = _safetensors(b"serenity")
    second_payload = _safetensors(b"turbo")
    first = _asset("serenity", first_payload, root_key="model", relative_path="diffusion_models")
    second = _asset("turbo", second_payload, root_key="lora", relative_path="loras/moss-serenity-dmd")
    monkeypatch.setattr(PROVISION, "REQUIRED_ASSETS", (first,))
    monkeypatch.setattr(PROVISION, "OPTIONAL_ASSETS", (second,))
    target = model_root / first.relative_path
    target.parent.mkdir(parents=True)
    target.write_bytes(first_payload)

    full_plan = PROVISION.preflight(
        model_root,
        lora_root=lora_root,
        disk_usage=_free_disk(PROVISION.MIN_FREE_SPACE_MARGIN),
    )

    assert full_plan.ready
    assert [status.spec for status in full_plan.statuses] == [first]
    assert not (lora_root / second.relative_path).exists()
    turbo_plan = PROVISION.preflight(
        model_root,
        lora_root=lora_root,
        turbo=True,
        disk_usage=_free_disk(second.size + PROVISION.MIN_FREE_SPACE_MARGIN),
    )
    assert [status.spec for status in turbo_plan.statuses] == [first, second]
    assert [status.state for status in turbo_plan.statuses] == ["verified", "missing"]


def test_turbo_requires_explicit_opt_in_for_check_and_download(monkeypatch: pytest.MonkeyPatch) -> None:
    default_args = PROVISION.build_parser().parse_args(["--check"])
    turbo_check_args = PROVISION.build_parser().parse_args(["--check", "--turbo"])
    turbo_download_args = PROVISION.build_parser().parse_args(["--download", "--turbo"])

    assert default_args.turbo is False
    assert turbo_check_args.turbo is True
    assert turbo_download_args.turbo is True


def test_preflight_checks_both_roots_and_free_space_before_creating_directories(
    work_root: Path,
) -> None:
    model_root = work_root / "moss"
    lora_root = work_root / "portable" / "models"
    first = _asset("serenity", b"a", root_key="model", relative_path="diffusion_models")
    second = _asset("turbo", b"b", root_key="lora", relative_path="loras/moss-serenity-dmd")
    free = max(first.size, second.size) + PROVISION.MIN_FREE_SPACE_MARGIN

    plan = PROVISION.preflight(
        model_root,
        lora_root=lora_root,
        assets=(first, second),
        disk_usage=_free_disk(free),
    )

    assert plan.roots == {"model": model_root.resolve(), "lora": lora_root.resolve()}
    assert [status.state for status in plan.statuses] == ["missing", "missing"]
    assert plan.missing_bytes == first.size + second.size
    assert plan.required_bytes_by_root == {
        "model": first.size + PROVISION.MIN_FREE_SPACE_MARGIN,
        "lora": second.size + PROVISION.MIN_FREE_SPACE_MARGIN,
    }
    assert not model_root.exists()
    assert not lora_root.exists()


def test_existing_mismatch_in_any_target_aborts_without_writing_other_target(work_root: Path) -> None:
    model_root = work_root / "moss"
    lora_root = work_root / "portable" / "models"
    first = _asset("serenity", b"expected", root_key="model", relative_path="diffusion_models")
    second = _asset("turbo", b"expected-too", root_key="lora", relative_path="loras/moss-serenity-dmd")
    bad_lora = lora_root / second.relative_path
    bad_lora.parent.mkdir(parents=True)
    bad_lora.write_bytes(b"operator-owned-file")

    with pytest.raises(PROVISION.ProvisionError, match="書き込みは行いません"):
        PROVISION.preflight(
            model_root,
            lora_root=lora_root,
            assets=(first, second),
            disk_usage=_free_disk(10_000_000),
        )

    assert not model_root.exists()
    assert bad_lora.read_bytes() == b"operator-owned-file"
    assert not bad_lora.with_name(bad_lora.name + ".part").exists()


def test_low_disk_preflight_does_not_create_roots(work_root: Path) -> None:
    model_root = work_root / "moss"
    lora_root = work_root / "portable" / "models"
    first = _asset("serenity", b"expected", root_key="model", relative_path="diffusion_models")
    second = _asset("turbo", b"expected-too", root_key="lora", relative_path="loras/moss-serenity-dmd")

    with pytest.raises(PROVISION.ProvisionError, match="空き容量"):
        PROVISION.preflight(
            model_root,
            lora_root=lora_root,
            assets=(first, second),
            disk_usage=_free_disk(0),
        )

    assert not model_root.exists()
    assert not lora_root.exists()


class _Response:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> object:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self, size: int) -> bytes:
        block, self._body = self._body[:size], self._body[size:]
        return block


def test_download_writes_only_allowlisted_assets_atomically_and_keeps_sft_dmd(
    work_root: Path,
) -> None:
    model_root = work_root / "moss"
    lora_root = work_root / "portable" / "models"
    first_payload = _safetensors(b"serenity")
    second_payload = _safetensors(b"turbo")
    first = _asset("serenity", first_payload, root_key="model", relative_path="diffusion_models")
    second = _asset("turbo", second_payload, root_key="lora", relative_path="loras/moss-serenity-dmd")
    old_lora = lora_root / "loras" / "moss-dmd" / "lora.safetensors"
    old_lora.parent.mkdir(parents=True)
    old_lora.write_bytes(b"keep-existing-sft-dmd")
    bodies = {first.url: first_payload, second.url: second_payload}
    calls: list[tuple[str, str | None]] = []

    def opener(request: object, *, timeout: int) -> _Response:
        del timeout
        url = request.full_url
        calls.append((url, request.headers.get("User-agent")))
        return _Response(bodies[url])

    plan = PROVISION.preflight(
        model_root,
        lora_root=lora_root,
        assets=(first, second),
        disk_usage=_free_disk(first.size + second.size + PROVISION.MIN_FREE_SPACE_MARGIN),
    )
    statuses = PROVISION.download_missing(plan, opener=opener)

    assert all(status.ready for status in statuses)
    assert (model_root / first.relative_path).read_bytes() == first_payload
    assert (lora_root / second.relative_path).read_bytes() == second_payload
    assert old_lora.read_bytes() == b"keep-existing-sft-dmd"
    assert not list(work_root.rglob("*.part"))
    assert [url for url, _user_agent in calls] == [first.url, second.url]
    assert all("Authorization" not in (user_agent or "") for _url, user_agent in calls)


def test_bad_download_keeps_part_and_never_creates_target(work_root: Path) -> None:
    model_root = work_root / "moss"
    lora_root = work_root / "portable" / "models"
    expected = _safetensors(b"expected")
    wrong = _safetensors(b"wrong")
    first = _asset("serenity", expected, root_key="model", relative_path="diffusion_models")
    second = _asset("turbo", b"unused", root_key="lora", relative_path="loras/moss-serenity-dmd")

    def opener(_request: object, *, timeout: int) -> _Response:
        del timeout
        return _Response(wrong)

    plan = PROVISION.preflight(
        model_root,
        lora_root=lora_root,
        assets=(first, second),
        disk_usage=_free_disk(first.size + second.size + PROVISION.MIN_FREE_SPACE_MARGIN),
    )
    with pytest.raises(PROVISION.ProvisionError, match="検証に失敗"):
        PROVISION.download_missing(plan, opener=opener)

    target = model_root / first.relative_path
    assert not target.exists()
    assert target.with_name(target.name + ".part").exists()


def test_path_escape_and_existing_part_are_rejected_without_deletion(work_root: Path) -> None:
    escaping = PROVISION.AssetSpec(
        key="escape",
        repository="fixture/publisher",
        revision="a" * 40,
        filename="escape.safetensors",
        relative_path=PROVISION.PurePosixPath("..") / "escape.safetensors",
        root_key="model",
        size=1,
        sha256="0" * 64,
    )
    with pytest.raises(PROVISION.ProvisionError, match="保存先相対パス|model rootの外側"):
        PROVISION.preflight(work_root / "moss", assets=(escaping,), disk_usage=_free_disk(10_000_000))

    first = _asset("serenity", b"expected", root_key="model", relative_path="diffusion_models")
    target = work_root / "moss" / first.relative_path
    target.parent.mkdir(parents=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(b"preserve-me")
    with pytest.raises(PROVISION.ProvisionError, match=r"\.part"):
        PROVISION.preflight(
            work_root / "moss",
            assets=(first,),
            disk_usage=_free_disk(10_000_000),
        )
    assert partial.read_bytes() == b"preserve-me"
