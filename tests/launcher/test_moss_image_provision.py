"""MOSS-Image導入scriptのCPU/no-network契約を検証する。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "provision-moss-image.py"
TEMPLATE = ROOT / "scripts" / "moss-image-extra-model-paths.yaml"
SPEC = importlib.util.spec_from_file_location("moss_image_provision_test", SCRIPT)
assert SPEC and SPEC.loader
PROVISION = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = PROVISION
SPEC.loader.exec_module(PROVISION)


def _fixture_payload(contents: dict[str, bytes]) -> dict[str, object]:
    siblings = []
    for spec in PROVISION.FILE_SPECS:
        payload = contents[spec.key]
        siblings.append(
            {
                "rfilename": spec.key,
                "size": len(payload),
                "lfs": {"sha256": hashlib.sha256(payload).hexdigest()},
            }
        )
    siblings.append({"rfilename": "README.md", "size": 12})
    return {
        "id": PROVISION.REPOSITORY,
        "sha": PROVISION.EXPECTED_REVISION,
        "siblings": siblings,
    }


@pytest.fixture
def work_root() -> Path:
    base = ROOT / ".runtime" / "moss-image-provision"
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


@pytest.fixture
def fixture_files(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    contents: dict[str, bytes] = {}
    specs = []
    for index, spec in enumerate(PROVISION.FILE_SPECS, start=1):
        payload = _minimal_safetensors(f"fixture:{index}:{spec.filename}\n".encode("ascii"))
        contents[spec.key] = payload
        specs.append(
            PROVISION.FileSpec(
                spec.category,
                spec.filename,
                len(payload),
                hashlib.sha256(payload).hexdigest(),
            )
        )
    vae_payload = _minimal_safetensors(b"fixture:vae:flux2-vae.safetensors\n")
    contents[PROVISION.VAE_SPEC.key] = vae_payload
    vae_spec = PROVISION.FileSpec(
        "vae",
        "flux2-vae.safetensors",
        len(vae_payload),
        hashlib.sha256(vae_payload).hexdigest(),
    )
    monkeypatch.setattr(PROVISION, "FILE_SPECS", tuple(specs))
    monkeypatch.setattr(PROVISION, "SPEC_BY_KEY", {item.key: item for item in specs})
    monkeypatch.setattr(PROVISION, "TARGET_FILENAMES", frozenset(item.filename for item in specs))
    monkeypatch.setattr(PROVISION, "VAE_SPEC", vae_spec)
    return contents


def _contents() -> dict[str, bytes]:
    return {
        spec.key: _minimal_safetensors(f"fixture:{index}:{spec.filename}\n".encode("ascii"))
        for index, spec in enumerate(PROVISION.FILE_SPECS, start=1)
    }


def _minimal_safetensors(payload: bytes) -> bytes:
    return _safetensors_from_header(
        {
            "__metadata__": {"fixture": "moss-image"},
            "tensor": {
                "dtype": "U8",
                "shape": [len(payload)],
                "data_offsets": [0, len(payload)],
            },
        },
        payload,
    )


def _safetensors_from_header(header: dict[str, object], payload: bytes = b"x") -> bytes:
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + payload


def _write_files(root: Path, contents: dict[str, bytes]) -> None:
    for spec in PROVISION.FILE_SPECS:
        target = root / spec.category / spec.filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents[spec.key])


def _write_vae(root: Path, contents: dict[str, bytes]) -> Path:
    path = root / "reused-vae" / PROVISION.VAE_SPEC.filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents[PROVISION.VAE_SPEC.key])
    return path


def _plan(contents: dict[str, bytes]) -> PROVISION.RemotePlan:
    return PROVISION.parse_remote_metadata(_fixture_payload(contents), PROVISION.EXPECTED_REVISION)


def _completed(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["hf-mock"], returncode, stdout, stderr)


def test_download_specs_are_exactly_two_pinned_files() -> None:
    assert [spec.key for spec in PROVISION.FILE_SPECS] == [
        "diffusion_models/moss_image_sft_bf16.safetensors",
        "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
    ]
    assert {spec.category for spec in PROVISION.FILE_SPECS} == {"diffusion_models", "text_encoders"}
    assert PROVISION.FILE_SPECS[0].size == 10164655808
    assert PROVISION.FILE_SPECS[0].sha256 == "f96738d8116d78b7316b57c663d8c98591ddafab7488f48e3099b7655e34ab6f"
    assert PROVISION.FILE_SPECS[1].size == 9748121532
    assert PROVISION.FILE_SPECS[1].sha256 == "32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a"
    assert PROVISION.VAE_SPEC.key == "vae/flux2-vae.safetensors"
    assert PROVISION.VAE_SPEC.size == 336211292
    assert PROVISION.VAE_SPEC.sha256 == "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3"
    assert PROVISION.EXPECTED_REVISION == "6c170adf6af419f9877872ae9c7d397fcb341b99"
    assert PROVISION.REPOSITORY == "Comfy-Org/MOSS-Image"
    assert PROVISION.RECEIPT_SCHEMA == "moss-image-provision.v1"
    assert "Apache-2.0" in SCRIPT.read_text(encoding="utf-8")


def test_yaml_template_uses_physical_f_root_without_vae() -> None:
    text = TEMPLATE.read_text(encoding="utf-8")
    assert "F:\\AI\\models\\Cold_F\\image\\MOSS" in text
    assert "  vae:" not in text
    assert "diffusion_models" in text
    assert "text_encoders" in text
    assert "FLUX3 vae mapping" in text or "FLUX3" in text


def test_metadata_requires_the_two_download_files_and_pinned_revision(fixture_files: dict[str, bytes]) -> None:
    plan = _plan(fixture_files)
    assert set(plan.files) == {spec.key for spec in PROVISION.FILE_SPECS}
    assert {item.spec.filename for item in plan.files.values()} == PROVISION.TARGET_FILENAMES
    assert plan.resolved_revision == PROVISION.EXPECTED_REVISION
    assert PROVISION.VAE_SPEC.key not in plan.files

    payload = _fixture_payload(fixture_files)
    payload["siblings"] = [
        item for item in payload["siblings"] if item["rfilename"] != PROVISION.FILE_SPECS[1].key
    ]
    with pytest.raises(PROVISION.ProvisionError):
        PROVISION.parse_remote_metadata(payload, PROVISION.EXPECTED_REVISION)

    payload = _fixture_payload(fixture_files)
    payload["sha"] = "a" * 40
    with pytest.raises(PROVISION.ProvisionError, match="固定revision"):
        PROVISION.parse_remote_metadata(payload, PROVISION.EXPECTED_REVISION)

    payload = _fixture_payload(fixture_files)
    payload["siblings"][0]["lfs"]["sha256"] = "b" * 64
    with pytest.raises(PROVISION.ProvisionError, match="SHA-256"):
        PROVISION.parse_remote_metadata(payload, PROVISION.EXPECTED_REVISION)


def test_minimal_safetensors_header_is_validated_without_loading_payload() -> None:
    payload = b"payload"
    path = ROOT / ".runtime" / "moss-image-provision" / f"header-{uuid4().hex}.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.write_bytes(_minimal_safetensors(payload))
        facts = PROVISION.validate_safetensors_header(path)
        assert facts["header_length"] > 0
        assert facts["tensor_count"] == 1
    finally:
        path.unlink(missing_ok=True)
        try:
            path.parent.rmdir()
        except OSError:
            pass
        try:
            (ROOT / ".runtime" / "moss-image-provision").rmdir()
        except OSError:
            pass


@pytest.mark.parametrize(
    "payload",
    [
        b"short",
        struct.pack("<Q", PROVISION.MAX_SAFETENSORS_HEADER_BYTES + 1),
        struct.pack("<Q", 20) + b"{}",
        struct.pack("<Q", 2) + b"[]",
        struct.pack("<Q", 56)
        + json.dumps(
            {"tensor": {"dtype": "U8", "shape": [1], "data_offsets": [0, 99]}},
            separators=(",", ":"),
        ).encode("utf-8")
        + b"x",
    ],
)
def test_malformed_safetensors_headers_are_rejected(work_root: Path, payload: bytes) -> None:
    path = work_root / "malformed.safetensors"
    path.write_bytes(payload)
    with pytest.raises(PROVISION.SafetensorsValidationError):
        PROVISION.validate_safetensors_header(path)


@pytest.mark.parametrize(
    "header",
    [
        {"tensor": {"dtype": 1, "shape": [1], "data_offsets": [0, 1]}},
        {"tensor": {"dtype": "U8", "shape": "[1]", "data_offsets": [0, 1]}},
        {"tensor": {"dtype": "U8", "shape": [1], "data_offsets": [0]}},
        {"tensor": {"dtype": "U8", "shape": [1], "data_offsets": [1, 0]}},
        {
            "first": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
            "second": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
        },
    ],
)
def test_tensor_metadata_and_intervals_are_validated(work_root: Path, header: dict[str, object]) -> None:
    path = work_root / "bad-tensor-metadata.safetensors"
    path.write_bytes(_safetensors_from_header(header))
    with pytest.raises(PROVISION.SafetensorsValidationError):
        PROVISION.validate_safetensors_header(path)


def test_huge_json_integer_is_normalized_to_safe_validation_error(work_root: Path) -> None:
    header = (
        b'{"tensor":{"dtype":"U8","shape":['
        + b"9" * 5000
        + b'],"data_offsets":[0,1]}}'
    )
    path = work_root / "huge-integer.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"x")
    with pytest.raises(PROVISION.SafetensorsValidationError):
        PROVISION.validate_safetensors_header(path)


def test_malformed_header_cannot_be_verified_even_when_size_and_hash_match(
    work_root: Path, fixture_files: dict[str, bytes]
) -> None:
    spec = PROVISION.FILE_SPECS[0]
    malformed = struct.pack("<Q", 2) + b"{}"
    path = work_root / spec.category / spec.filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(malformed)
    remote = PROVISION.RemoteFile(
        spec,
        size=len(malformed),
        sha256=hashlib.sha256(malformed).hexdigest(),
    )
    status = PROVISION.inspect_file(path, remote, PROVISION.EXPECTED_REVISION)
    assert status.state == "invalid"
    assert "tensor entry" in (status.reason or "")


def test_check_preserves_unrelated_model_files(work_root: Path, fixture_files: dict[str, bytes]) -> None:
    _write_files(work_root, fixture_files)
    unrelated = work_root / "diffusion_models" / "unrelated-model.safetensors"
    unrelated.write_bytes(b"keep-me")

    statuses = PROVISION.inspect_installation(work_root, _plan(fixture_files))

    assert all(item.ready for item in statuses)
    assert unrelated.read_bytes() == b"keep-me"
    assert not (work_root / "vae").exists()


def test_shared_reuse_requires_explicit_candidate_and_skips_same_path(
    work_root: Path, fixture_files: dict[str, bytes]
) -> None:
    candidate_root = work_root / "shared"
    candidate_spec = PROVISION.FILE_SPECS[1]
    candidate = candidate_root / candidate_spec.category / candidate_spec.filename
    candidate.parent.mkdir(parents=True, exist_ok=True)
    candidate.write_bytes(fixture_files[candidate_spec.key])
    plan = _plan(fixture_files)

    missing = PROVISION.inspect_installation(work_root / "target", plan)
    assert missing[1].state == "missing"
    reused = PROVISION.inspect_installation(work_root / "target", plan, reuse_roots=(candidate_root,))
    assert reused[1].state == "shared"
    assert reused[1].path == candidate

    local_candidate = work_root / PROVISION.FILE_SPECS[1].category / PROVISION.FILE_SPECS[1].filename
    local_candidate.parent.mkdir(parents=True, exist_ok=True)
    local_candidate.write_bytes(fixture_files[PROVISION.FILE_SPECS[1].key])
    same_path = PROVISION.inspect_installation(work_root, plan, reuse_roots=(work_root / "alias" / "..",))
    assert same_path[1].state == "canonical"


def test_mismatched_vae_fails_without_writing(work_root: Path, fixture_files: dict[str, bytes]) -> None:
    metadata = work_root / "metadata.json"
    metadata.write_text(json.dumps(_fixture_payload(fixture_files)), encoding="utf-8")
    model_root = work_root / "target"
    yaml_path = work_root / "shared-extra-model-paths.yaml"
    yaml_path.write_text("checkpoints:\n  base_path: 'C:\\\\models'\n  checkpoints: 'checkpoints'\n", encoding="utf-8")
    original_yaml = yaml_path.read_text(encoding="utf-8")
    bad_vae = work_root / "bad-vae.safetensors"
    bad_vae.write_bytes(_minimal_safetensors(b"wrong-vae-payload\n"))

    args = PROVISION.build_parser().parse_args(
        [
            "--apply",
            "--metadata-json",
            str(metadata),
            "--model-root",
            str(model_root),
            "--vae-path",
            str(bad_vae),
            "--write-path-config",
            str(yaml_path),
            "--hf-executable",
            "hf-mock",
        ]
    )
    with pytest.raises(PROVISION.ProvisionError, match="再利用VAE"):
        PROVISION.run_operator(args, runner=lambda *_args, **_kwargs: _completed())
    assert not model_root.exists()
    assert yaml_path.read_text(encoding="utf-8") == original_yaml


def test_apply_reuses_shared_files_with_header_receipt_and_merged_yaml(
    work_root: Path, fixture_files: dict[str, bytes]
) -> None:
    metadata = work_root / "metadata.json"
    metadata.write_text(json.dumps(_fixture_payload(fixture_files)), encoding="utf-8")
    shared_root = work_root / "shared"
    _write_files(shared_root, fixture_files)
    vae_path = _write_vae(work_root, fixture_files)
    model_root = work_root / "target"
    yaml_path = work_root / "shared-extra-model-paths.yaml"
    yaml_path.write_text(
        "checkpoints:\n"
        "  base_path: 'C:\\\\models'\n"
        "  checkpoints: 'checkpoints'\n"
        "workbench_owned_flux3_klein:\n"
        "  base_path: 'F:\\\\AI\\\\models\\\\Cold_F\\\\image\\\\FLUX3'\n"
        "  diffusion_models: 'diffusion_models'\n"
        "  text_encoders: 'text_encoders'\n"
        "  vae: 'vae'\n",
        encoding="utf-8",
    )
    calls: list[list[str]] = []

    def unexpected_hf(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del kwargs
        calls.append(command)
        raise AssertionError("shared reuse must not call hf download")

    args = PROVISION.build_parser().parse_args(
        [
            "--apply",
            "--metadata-json",
            str(metadata),
            "--model-root",
            str(model_root),
            "--reuse-root",
            str(shared_root),
            "--vae-path",
            str(vae_path),
            "--write-path-config",
            str(yaml_path),
            "--hf-executable",
            "hf-mock",
        ]
    )
    assert PROVISION.run_operator(args, runner=unexpected_hf) == 0
    assert calls == []
    receipt = PROVISION.load_receipt(model_root / PROVISION.RECEIPT_NAME)
    assert receipt is not None and receipt["verified"] is True
    assert receipt["schema_version"] == "moss-image-provision.v1"
    assert receipt["exact_file_count"] == 2
    assert receipt["reused_vae"] is True
    sources = {item["filename"]: item["source"] for item in receipt["files"]}
    assert sources[PROVISION.FILE_SPECS[0].filename] == "shared"
    assert sources[PROVISION.FILE_SPECS[1].filename] == "shared"
    assert sources[PROVISION.VAE_SPEC.filename] == "reused"
    assert all(
        item["safetensors"]["header_length"] > 0 and item["safetensors"]["tensor_count"] == 1
        for item in receipt["files"]
    )
    yaml_text = yaml_path.read_text(encoding="utf-8")
    assert "checkpoints:" in yaml_text
    assert "workbench_owned_flux3_klein:" in yaml_text
    assert "  vae: 'vae'" in yaml_text
    assert "workbench_owned_moss_image:" in yaml_text
    moss_block = yaml_text.split("workbench_owned_moss_image:", 1)[1]
    assert "  vae:" not in moss_block
    assert yaml_text.strip() != moss_block.strip()
    assert not (model_root / "vae").exists()


def test_mismatched_existing_file_is_never_overwritten(
    work_root: Path, fixture_files: dict[str, bytes]
) -> None:
    plan = _plan(fixture_files)
    target = work_root / plan.files[PROVISION.FILE_SPECS[0].key].spec.category / PROVISION.FILE_SPECS[0].filename
    target.parent.mkdir(parents=True, exist_ok=True)
    original = b"operator-owned-invalid-file"
    target.write_bytes(original)
    metadata = work_root / "metadata.json"
    metadata.write_text(json.dumps(_fixture_payload(fixture_files)), encoding="utf-8")
    vae_path = _write_vae(work_root, fixture_files)
    args = PROVISION.build_parser().parse_args(
        [
            "--apply",
            "--metadata-json",
            str(metadata),
            "--model-root",
            str(work_root),
            "--vae-path",
            str(vae_path),
        ]
    )

    with pytest.raises(PROVISION.ProvisionError) as error:
        PROVISION.run_operator(args, runner=lambda *_args, **_kwargs: _completed())
    assert "既存ファイル" in str(error.value)
    assert target.read_bytes() == original


def test_apply_mock_hf_contract_downloads_only_two_files_and_writes_receipt(
    work_root: Path, fixture_files: dict[str, bytes]
) -> None:
    metadata = work_root / "metadata.json"
    metadata.write_text(json.dumps(_fixture_payload(fixture_files)), encoding="utf-8")
    model_root = work_root / "model"
    yaml_path = work_root / "owned-extra-model-paths.yaml"
    yaml_path.write_text(
        "checkpoints:\n  base_path: 'C:\\\\models'\n  checkpoints: 'checkpoints'\n",
        encoding="utf-8",
    )
    vae_path = _write_vae(work_root, fixture_files)
    calls: list[list[str]] = []

    def fake_hf(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del kwargs
        calls.append(command)
        if "download" not in command:
            raise AssertionError(f"unexpected hf command: {command}")
        filename = command[3]
        payload = fixture_files[filename]
        if "--dry-run" not in command:
            destination = Path(command[command.index("--local-dir") + 1])
            destination.mkdir(parents=True, exist_ok=True)
            target = destination / Path(filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            sidecar = destination / ".cache" / "huggingface" / "download" / f"{filename}.metadata"
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            sidecar.write_text(
                PROVISION.EXPECTED_REVISION + "\n" + hashlib.sha256(payload).hexdigest() + "\n0\n",
                encoding="utf-8",
            )
        return _completed()

    args = PROVISION.build_parser().parse_args(
        [
            "--apply",
            "--metadata-json",
            str(metadata),
            "--model-root",
            str(model_root),
            "--vae-path",
            str(vae_path),
            "--hf-executable",
            "hf-mock",
            "--write-path-config",
            str(yaml_path),
        ]
    )
    assert PROVISION.run_operator(args, runner=fake_hf) == 0
    assert len(calls) == 4  # preflight two + download two
    assert all(command[0] == "hf-mock" for command in calls)
    assert {command[3] for command in calls} == {spec.key for spec in PROVISION.FILE_SPECS}
    assert all(PROVISION.VAE_SPEC.filename not in command for command in calls)
    assert all("--local-dir" not in command for command in calls[:2])
    assert all("--local-dir" in command for command in calls[2:])
    assert all(
        Path(command[command.index("--local-dir") + 1]) == model_root
        for command in calls[2:]
    )
    assert all("--force-download" not in command for command in calls)
    assert all(
        "--revision" in command and command[command.index("--revision") + 1] == PROVISION.EXPECTED_REVISION
        for command in calls
    )
    assert all(
        (model_root / spec.category / spec.filename).read_bytes() == fixture_files[spec.key]
        for spec in PROVISION.FILE_SPECS
    )
    assert not (model_root / "vae").exists()
    receipt = PROVISION.load_receipt(model_root / PROVISION.RECEIPT_NAME)
    assert receipt is not None and receipt["exact_file_count"] == 2 and receipt["verified"] is True
    assert receipt["schema_version"] == "moss-image-provision.v1"
    assert all(
        isinstance(item.get("safetensors"), dict) and item["safetensors"]["tensor_count"] == 1
        for item in receipt["files"]
    )
    yaml_text = yaml_path.read_text(encoding="utf-8")
    assert "checkpoints:" in yaml_text
    assert yaml_text.count("workbench_owned_moss_image:") == 1
    assert "  vae:" not in yaml_text.split("workbench_owned_moss_image:", 1)[1]

    offline_args = PROVISION.build_parser().parse_args(
        [
            "--check",
            "--offline",
            "--model-root",
            str(model_root),
            "--vae-path",
            str(vae_path),
        ]
    )
    assert PROVISION.run_operator(offline_args, runner=fake_hf) == 0


def test_gate_failure_leaves_model_root_untouched(
    work_root: Path, fixture_files: dict[str, bytes]
) -> None:
    metadata = work_root / "metadata.json"
    metadata.write_text(json.dumps(_fixture_payload(fixture_files)), encoding="utf-8")
    model_root = work_root / "model"
    vae_path = _write_vae(work_root, fixture_files)
    args = PROVISION.build_parser().parse_args(
        [
            "--apply",
            "--metadata-json",
            str(metadata),
            "--model-root",
            str(model_root),
            "--vae-path",
            str(vae_path),
        ]
    )

    calls = 0

    def denied(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        return _completed(1, stderr="access denied token=hf_should-never-be-printed")

    with pytest.raises(PROVISION.ProvisionError, match="gate/access"):
        PROVISION.run_operator(args, runner=denied)
    assert calls == 1
    assert not model_root.exists()


def test_online_check_classifies_gate_after_resolving_repo_paths(
    work_root: Path, monkeypatch: pytest.MonkeyPatch, fixture_files: dict[str, bytes]
) -> None:
    plan = _plan(fixture_files)
    model_root = work_root / "model"
    vae_path = _write_vae(work_root, fixture_files)
    args = PROVISION.build_parser().parse_args(
        [
            "--check",
            "--model-root",
            str(model_root),
            "--vae-path",
            str(vae_path),
            "--hf-executable",
            "hf-mock",
        ]
    )
    monkeypatch.setattr(PROVISION, "load_remote_plan", lambda *_args, **_kwargs: plan)
    calls: list[list[str]] = []

    def denied(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del kwargs
        calls.append(command)
        return _completed(1, stderr="access denied token=hf_should-never-be-printed")

    with pytest.raises(PROVISION.ProvisionError, match="gate/access"):
        PROVISION.run_operator(args, runner=denied)
    assert len(calls) == 1
    assert calls[0][3] == PROVISION.FILE_SPECS[0].key
    assert "--local-dir" not in calls[0]
    assert PROVISION.VAE_SPEC.filename not in calls[0]
    assert not model_root.exists()


def test_hf_error_does_not_echo_secret_bearing_cli_stderr() -> None:
    def denied(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return _completed(1, stderr="token=hf_secret_should_not_escape")

    with pytest.raises(PROVISION.ProvisionError) as error:
        PROVISION.load_remote_plan("hf-mock", PROVISION.EXPECTED_REVISION, runner=denied)
    assert "hf_secret" not in str(error.value)


def test_write_path_config_merges_existing_top_level_keys(work_root: Path) -> None:
    existing = (
        "checkpoints:\n"
        "  base_path: 'C:\\\\models'\n"
        "  checkpoints: 'checkpoints'\n"
        "workbench_owned_flux3_klein:\n"
        "  base_path: 'F:\\\\AI\\\\models\\\\Cold_F\\\\image\\\\FLUX3'\n"
        "  vae: 'vae'\n"
    )
    moss = (
        "workbench_owned_moss_image:\n"
        "  base_path: 'F:\\\\AI\\\\models\\\\Cold_F\\\\image\\\\MOSS'\n"
        "  diffusion_models: 'diffusion_models'\n"
        "  text_encoders: 'text_encoders'\n"
    )
    merged = PROVISION.merge_extra_model_paths(existing, moss)
    assert "checkpoints:" in merged
    assert "workbench_owned_flux3_klein:" in merged
    assert "  vae: 'vae'" in merged
    assert merged.count("workbench_owned_moss_image:") == 1
    moss_only = PROVISION.merge_extra_model_paths(None, moss)
    assert "checkpoints:" not in moss_only
    replaced = PROVISION.merge_extra_model_paths(merged, moss)
    assert replaced.count("workbench_owned_moss_image:") == 1
    assert replaced.split("workbench_owned_moss_image:", 1)[1].count("  vae:") == 0


def test_yaml_model_base_uses_physical_f_for_default_root() -> None:
    assert PROVISION.yaml_model_base(PROVISION.DEFAULT_MODEL_ROOT) == PROVISION.PHYSICAL_MODEL_ROOT
    assert PROVISION.yaml_model_base(PROVISION.PHYSICAL_MODEL_ROOT) == PROVISION.PHYSICAL_MODEL_ROOT


def test_script_has_no_gpu_or_runtime_update_path() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert "torch" not in source.lower()
    assert "nvidia-smi" not in source.lower()
    assert "run_nvidia_gpu" not in source
    assert "git pull" not in source
    assert "provision-flux3-klein" not in source
