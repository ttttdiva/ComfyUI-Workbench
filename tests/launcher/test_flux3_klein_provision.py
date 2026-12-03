"""FLUX3 Klein導入scriptのCPU/no-network契約を検証する。"""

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
SCRIPT = ROOT / "scripts" / "provision-flux3-klein.py"
SPEC = importlib.util.spec_from_file_location("flux3_klein_provision_test", SCRIPT)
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
    return {
        "id": PROVISION.REPOSITORY,
        "sha": "a" * 40,
        "siblings": siblings,
    }


@pytest.fixture
def work_root() -> Path:
    base = ROOT / ".runtime" / "flux3-klein-provision"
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


def _contents() -> dict[str, bytes]:
    return {
        spec.key: _minimal_safetensors(f"fixture:{index}:{spec.filename}\n".encode("ascii"))
        for index, spec in enumerate(PROVISION.FILE_SPECS, start=1)
    }


def _minimal_safetensors(payload: bytes) -> bytes:
    return _safetensors_from_header(
        {
            "__metadata__": {"fixture": "flux3-klein"},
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


def _plan(contents: dict[str, bytes]) -> PROVISION.RemotePlan:
    return PROVISION.parse_remote_metadata(_fixture_payload(contents), "main")


def _completed(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["hf-mock"], returncode, stdout, stderr)


def test_metadata_is_exactly_the_five_required_files() -> None:
    contents = _contents()
    plan = _plan(contents)
    assert set(plan.files) == {spec.key for spec in PROVISION.FILE_SPECS}
    assert {item.spec.filename for item in plan.files.values()} == PROVISION.TARGET_FILENAMES
    upsampler = next(
        item for item in PROVISION.FILE_SPECS if "upsampler_w4a8" in item.filename
    )
    assert upsampler.category == "text_encoders"
    assert PROVISION.UPSAMPLER_FILE_SIZE_BYTES == 6_724_090_780
    payload = _fixture_payload(contents)
    payload["siblings"] = [
        item for item in payload["siblings"] if item["rfilename"] != "vae/flux2-vae.safetensors"
    ]
    with pytest.raises(PROVISION.ProvisionError):
        PROVISION.parse_remote_metadata(payload, "main")


def test_current_main_remote_diffusion_aliases_map_to_preserved_local_names() -> None:
    contents = _contents()
    payload = _fixture_payload(contents)
    for item in payload["siblings"]:
        spec = next(spec for spec in PROVISION.FILE_SPECS if spec.key == item["rfilename"])
        item["rfilename"] = spec.remote_key
    plan = PROVISION.parse_remote_metadata(payload, "main")
    for spec in PROVISION.FILE_SPECS:
        remote = plan.files[spec.key]
        assert remote.remote_key == spec.remote_key


def test_remote_alias_is_localised_without_overwriting_existing_target(work_root: Path) -> None:
    spec = PROVISION.FILE_SPECS[0]
    remote_key = spec.remote_key
    remote_path = work_root / remote_key
    remote_path.parent.mkdir(parents=True, exist_ok=True)
    remote_path.write_bytes(b"remote-payload")
    metadata = work_root / ".cache" / "huggingface" / "download" / f"{remote_key}.metadata"
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text("a" * 40 + "\n" + "b" * 64 + "\n0\n", encoding="utf-8")

    PROVISION._localise_downloaded_alias(work_root, spec, remote_key)

    local_path = work_root / spec.key
    assert local_path.read_bytes() == b"remote-payload"
    assert not remote_path.exists()
    assert (work_root / ".cache" / "huggingface" / "download" / f"{spec.key}.metadata").exists()


def test_apply_current_main_aliases_download_remote_names_and_preserve_local_names(
    work_root: Path,
) -> None:
    contents = _contents()
    payload = _fixture_payload(contents)
    for item in payload["siblings"]:
        spec = next(spec for spec in PROVISION.FILE_SPECS if spec.key == item["rfilename"])
        item["rfilename"] = spec.remote_key
    metadata = work_root / "metadata-current-main.json"
    metadata.write_text(json.dumps(payload), encoding="utf-8")
    model_root = work_root / "model"
    calls: list[list[str]] = []
    by_remote = {
        spec.remote_key: contents[spec.key]
        for spec in PROVISION.FILE_SPECS
    }

    def fake_hf(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del kwargs
        calls.append(command)
        remote_key = command[3]
        if "--dry-run" not in command:
            destination = Path(command[command.index("--local-dir") + 1])
            target = destination / remote_key
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(by_remote[remote_key])
        return _completed()

    args = PROVISION.build_parser().parse_args(
        [
            "--apply",
            "--metadata-json",
            str(metadata),
            "--model-root",
            str(model_root),
            "--hf-executable",
            "hf-mock",
        ]
    )
    assert PROVISION.run_operator(args, runner=fake_hf) == 0
    assert {command[3] for command in calls} == {
        spec.remote_key for spec in PROVISION.FILE_SPECS
    }
    assert all(
        (model_root / spec.category / spec.filename).read_bytes() == contents[spec.key]
        for spec in PROVISION.FILE_SPECS
    )
    assert all(
        not (model_root / spec.remote_key).exists()
        for spec in PROVISION.FILE_SPECS
        if spec.remote_key != spec.key
    )
    receipt = PROVISION.load_receipt(model_root / PROVISION.RECEIPT_NAME)
    assert receipt is not None
    assert {
        item["remote_relative_path"] for item in receipt["files"]
    } == {spec.remote_key for spec in PROVISION.FILE_SPECS}

def test_minimal_safetensors_header_is_validated_without_loading_payload() -> None:
    payload = b"payload"
    path = ROOT / ".runtime" / "flux3-klein-provision" / f"header-{uuid4().hex}.safetensors"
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
            (ROOT / ".runtime" / "flux3-klein-provision").rmdir()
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


def test_malformed_header_cannot_be_verified_even_when_size_and_hash_match(work_root: Path) -> None:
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
    status = PROVISION.inspect_file(path, remote, "a" * 40)
    assert status.state == "invalid"
    assert "tensor entry" in (status.reason or "")


def test_check_preserves_unrelated_model_files(work_root: Path) -> None:
    contents = _contents()
    _write_files(work_root, contents)
    unrelated = work_root / "diffusion_models" / "unrelated-model.safetensors"
    unrelated.write_bytes(b"keep-me")

    statuses = PROVISION.inspect_installation(work_root, _plan(contents))

    assert all(item.ready for item in statuses)
    assert unrelated.read_bytes() == b"keep-me"


def test_shared_reuse_requires_explicit_candidate_and_skips_same_path(work_root: Path) -> None:
    contents = _contents()
    candidate_root = work_root / "shared"
    candidate_spec = PROVISION.FILE_SPECS[2]
    candidate = candidate_root / candidate_spec.category / candidate_spec.filename
    candidate.parent.mkdir(parents=True, exist_ok=True)
    candidate.write_bytes(contents[candidate_spec.key])
    plan = _plan(contents)

    missing = PROVISION.inspect_installation(work_root / "target", plan)
    assert missing[2].state == "missing"
    reused = PROVISION.inspect_installation(work_root / "target", plan, reuse_roots=(candidate_root,))
    assert reused[2].state == "shared"
    assert reused[2].path == candidate

    local_candidate = work_root / PROVISION.FILE_SPECS[2].category / PROVISION.FILE_SPECS[2].filename
    local_candidate.parent.mkdir(parents=True, exist_ok=True)
    local_candidate.write_bytes(contents[PROVISION.FILE_SPECS[2].key])
    same_path = PROVISION.inspect_installation(work_root, plan, reuse_roots=(work_root / "alias" / "..",))
    assert same_path[2].state == "canonical"


def test_apply_reuses_all_five_shared_files_with_header_receipt_and_yaml(work_root: Path) -> None:
    contents = _contents()
    metadata = work_root / "metadata.json"
    metadata.write_text(json.dumps(_fixture_payload(contents)), encoding="utf-8")
    shared_root = work_root / "shared"
    _write_files(shared_root, contents)
    model_root = work_root / "target"
    yaml_path = work_root / "shared-extra-model-paths.yaml"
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
    assert {item["source"] for item in receipt["files"]} == {"shared"}
    assert all(
        item["safetensors"]["header_length"] > 0
        and item["safetensors"]["tensor_count"] == 1
        for item in receipt["files"]
    )
    assert yaml_path.read_text(encoding="utf-8").count("workbench_owned_flux3_klein_") == 3


def test_mismatched_existing_file_is_never_overwritten(work_root: Path) -> None:
    contents = _contents()
    plan = _plan(contents)
    target = work_root / plan.files[PROVISION.FILE_SPECS[0].key].spec.category / PROVISION.FILE_SPECS[0].filename
    target.parent.mkdir(parents=True, exist_ok=True)
    original = b"operator-owned-invalid-file"
    target.write_bytes(original)
    metadata = work_root / "metadata.json"
    metadata.write_text(json.dumps(_fixture_payload(contents)), encoding="utf-8")
    args = PROVISION.build_parser().parse_args(
        ["--apply", "--metadata-json", str(metadata), "--model-root", str(work_root)]
    )

    with pytest.raises(PROVISION.ProvisionError) as error:
        PROVISION.run_operator(args, runner=lambda *_args, **_kwargs: _completed())
    assert "既存ファイル" in str(error.value)
    assert target.read_bytes() == original


def test_apply_mock_hf_contract_downloads_only_five_files_and_writes_receipt(work_root: Path) -> None:
    contents = _contents()
    metadata = work_root / "metadata.json"
    metadata.write_text(json.dumps(_fixture_payload(contents)), encoding="utf-8")
    model_root = work_root / "model"
    yaml_path = work_root / "owned-extra-model-paths.yaml"
    calls: list[list[str]] = []

    def fake_hf(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del kwargs
        calls.append(command)
        if "download" not in command:
            raise AssertionError(f"unexpected hf command: {command}")
        filename = command[3]
        payload = contents[filename]
        if "--dry-run" not in command:
            destination = Path(command[command.index("--local-dir") + 1])
            destination.mkdir(parents=True, exist_ok=True)
            target = destination / Path(filename)
            target.write_bytes(payload)
            sidecar = destination / ".cache" / "huggingface" / "download" / f"{filename}.metadata"
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            sidecar.write_text(
                "a" * 40 + "\n" + hashlib.sha256(payload).hexdigest() + "\n0\n",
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
            "--hf-executable",
            "hf-mock",
            "--write-path-config",
            str(yaml_path),
        ]
    )
    assert PROVISION.run_operator(args, runner=fake_hf) == 0
    assert len(calls) == len(PROVISION.FILE_SPECS) * 2
    assert all(command[0] == "hf-mock" for command in calls)
    assert {command[3] for command in calls} == {spec.key for spec in PROVISION.FILE_SPECS}
    split = len(PROVISION.FILE_SPECS)
    assert all("--local-dir" not in command for command in calls[:split])
    assert all("--local-dir" in command for command in calls[split:])
    assert all(
        Path(command[command.index("--local-dir") + 1]) == model_root
        for command in calls[split:]
    )
    assert all("--force-download" not in command for command in calls)
    assert all("--revision" in command and command[command.index("--revision") + 1] == "a" * 40 for command in calls)
    assert all((model_root / spec.category / spec.filename).read_bytes() == contents[spec.key] for spec in PROVISION.FILE_SPECS)
    receipt = PROVISION.load_receipt(model_root / PROVISION.RECEIPT_NAME)
    assert (
        receipt is not None
        and receipt["exact_file_count"] == len(PROVISION.FILE_SPECS)
        and receipt["verified"] is True
    )
    assert all(
        isinstance(item.get("safetensors"), dict)
        and item["safetensors"]["tensor_count"] == 1
        for item in receipt["files"]
    )
    assert yaml_path.read_text(encoding="utf-8").count("workbench_owned_flux3_klein_") == 3

    offline_args = PROVISION.build_parser().parse_args(
        ["--check", "--offline", "--model-root", str(model_root)]
    )
    assert PROVISION.run_operator(offline_args, runner=fake_hf) == 0


def test_gate_failure_leaves_model_root_untouched(work_root: Path) -> None:
    contents = _contents()
    metadata = work_root / "metadata.json"
    metadata.write_text(json.dumps(_fixture_payload(contents)), encoding="utf-8")
    model_root = work_root / "model"
    args = PROVISION.build_parser().parse_args(
        ["--apply", "--metadata-json", str(metadata), "--model-root", str(model_root)]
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
    work_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contents = _contents()
    plan = _plan(contents)
    model_root = work_root / "model"
    args = PROVISION.build_parser().parse_args(
        ["--check", "--model-root", str(model_root), "--hf-executable", "hf-mock"]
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
    assert not model_root.exists()


def test_hf_error_does_not_echo_secret_bearing_cli_stderr() -> None:
    def denied(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return _completed(1, stderr="token=hf_secret_should_not_escape")

    with pytest.raises(PROVISION.ProvisionError) as error:
        PROVISION.load_remote_plan("hf-mock", "main", runner=denied)
    assert "hf_secret" not in str(error.value)


def test_script_has_no_gpu_or_runtime_update_path() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert "torch" not in source.lower()
    assert "nvidia-smi" not in source.lower()
    assert "run_nvidia_gpu" not in source
    assert "git pull" not in source
