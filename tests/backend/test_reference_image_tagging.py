from __future__ import annotations

import asyncio
import hashlib
import io
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import generation_studio.reference_tagging as reference_tagging_module
import numpy as np
import pytest
from fastapi.testclient import TestClient
from generation_studio.auth_lifecycle import InMemoryAuthLifecycle, ScopeMembership
from generation_studio.companion_sessions import operation_for
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.reference_tagger_provision import (
    ProvisioningError,
    _source_digest_metadata,
    provision_reference_tagger,
)
from generation_studio.reference_tagging import (
    DEFAULT_THRESHOLD,
    MODEL_LICENSE_ID,
    MODEL_VARIANT,
    REQUIRED_BUNDLE_FILES,
    ReferenceImageTaggerService,
    ReferenceTaggerError,
    TagDefinition,
    load_vocabulary,
    preprocess_reference_image,
    select_predictions,
    validate_model_metadata,
)
from generation_studio.security import FakeScopeResolver, TokenService
from PIL import Image


@dataclass(frozen=True)
class _HubLfsMetadata:
    """Current huggingface_hub BlobLfsInfo fields used by RepoSibling.lfs."""

    sha256: str
    size: int


@dataclass(frozen=True)
class _HubRepoSibling:
    """Realistic RepoSibling(files_metadata=True) projection."""

    rfilename: str
    size: int
    blob_id: str | None
    lfs: _HubLfsMetadata | None


from apps.api.direct_entry import DirectEntryConfig
from apps.api.local_auth import LocalDirectConfig
from apps.api.main import create_app


def _png_bytes() -> bytes:
    image = Image.new("RGB", (2, 2), (255, 128, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


MODEL_TAG_COUNT = 108139


def test_cl_preprocessing_is_fixed_384_rgb_bicubic_and_siglip_normalized() -> None:
    image_bytes = _png_bytes()
    actual = preprocess_reference_image(image_bytes)
    with Image.open(io.BytesIO(image_bytes)) as source:
        expected = np.asarray(
            source.convert("RGB").resize((384, 384), Image.Resampling.BICUBIC),
            dtype=np.float32,
        ) / np.float32(255.0)
    expected = ((expected.transpose(2, 0, 1) - np.float32(0.5)) / np.float32(0.5)).astype(
        np.float32
    )
    assert actual.shape == (3, 384, 384)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)


def test_official_three_field_metadata_is_accepted_and_explicit_preprocessing_is_checked(
    tmp_path: Path,
) -> None:
    path = tmp_path / "model_metadata.json"
    path.write_text(
        json.dumps(
            {
                "vision_encoder_repo": "google/siglip2-so400m-patch14-384",
                "is_naflex": False,
                "num_tags": 108139,
            }
        ),
        encoding="utf-8",
    )
    validate_model_metadata(path)

    enriched = json.loads(path.read_text(encoding="utf-8")) | {
        "image_size": [384, 384],
        "interpolation": "bicubic",
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
    }
    path.write_text(json.dumps(enriched), encoding="utf-8")
    validate_model_metadata(path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("vision_encoder_repo", "google/siglip2-so400m-patch16-384"),
        ("is_naflex", 0),
        ("is_naflex", True),
        ("is_naflex", "false"),
        ("num_tags", 0),
        ("num_tags", 108139.0),
        ("num_tags", True),
        ("num_tags", "108139"),
        ("interpolation", "bilinear"),
        ("resize", "bilinear"),
        ("mean", [0.485, 0.456, 0.406]),
        ("std", [0.229, 0.224, 0.225]),
        ("image_size", [224, 224]),
    ],
)
def test_official_metadata_rejects_schema_type_or_preprocessing_mismatch(
    tmp_path: Path, field: str, value: object
) -> None:
    payload = {
        "vision_encoder_repo": "google/siglip2-so400m-patch14-384",
        "is_naflex": False,
        "num_tags": 108139,
    }
    payload[field] = value
    path = tmp_path / "model_metadata.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ReferenceTaggerError, match="model metadata"):
        validate_model_metadata(path)


@pytest.mark.parametrize("count", [108036, 106536])
def test_metadata_accepts_published_version_counts(tmp_path: Path, count: int) -> None:
    path = tmp_path / "model_metadata.json"
    path.write_text(
        json.dumps(
            {
                "vision_encoder_repo": "google/siglip2-so400m-patch14-384",
                "is_naflex": False,
                "num_tags": count,
            }
        ),
        encoding="utf-8",
    )
    assert validate_model_metadata(path) == count


def test_vocabulary_count_is_checked_against_metadata(tmp_path: Path) -> None:
    path = tmp_path / "model_vocabulary.json"
    path.write_text(
        json.dumps(
            {
                "tag_to_idx": {"sample": 0},
                "idx_to_tag": {"0": "sample"},
                "tag_to_category": {"sample": "General"},
                "categories": {
                    "General": ["sample"],
                    "Character": [],
                    "Copyright": [],
                    "Meta": [],
                    "Rating": [],
                    "Quality": [],
                },
            }
        ),
        encoding="utf-8",
    )
    assert [tag.name for tag in load_vocabulary(path, expected_count=1)] == ["sample"]
    with pytest.raises(ReferenceTaggerError, match="vocabulary length"):
        load_vocabulary(path, expected_count=2)


def test_vocabulary_length_must_match_official_num_tags(tmp_path: Path) -> None:
    path = tmp_path / "model_vocabulary.json"
    path.write_text(
        json.dumps(
            {
                "tag_to_idx": {"short_vocab": 0},
                "idx_to_tag": {"0": "short_vocab"},
                "tag_to_category": {"short_vocab": "General"},
                "categories": {
                    "General": ["short_vocab"],
                    "Character": [],
                    "Copyright": [],
                    "Meta": [],
                    "Rating": [],
                    "Quality": [],
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ReferenceTaggerError, match="vocabulary length"):
        load_vocabulary(path, expected_count=108036)


def test_onnx_session_contract_requires_fixed_float_inputs_and_outputs() -> None:
    ReferenceImageTaggerService._validate_session(_FakeSession(), MODEL_TAG_COUNT)


@pytest.mark.parametrize(
    "overrides",
    [
        {"input_name": "images"},
        {"input_type": "tensor(double)"},
        {"input_shape": [None, 3, 224, 224]},
        {"input_shape": [None, "channels", 384, 384]},
        {"input_shape": [2, 3, 384, 384]},
        {"output_name": "scores"},
        {"output_type": "tensor(double)"},
        {"output_shape": [None, MODEL_TAG_COUNT - 1]},
        {"output_shape": [None, "tags"]},
        {"output_shape": [2, MODEL_TAG_COUNT]},
    ],
)
def test_onnx_session_contract_rejects_actual_shape_or_type_mismatch(
    overrides: dict[str, object],
) -> None:
    with pytest.raises(ReferenceTaggerError, match="model"):
        ReferenceImageTaggerService._validate_session(_FakeSession(**overrides), MODEL_TAG_COUNT)


def test_predictions_use_inclusive_global_threshold_stable_order_and_optional_groups() -> None:
    tags = (
        TagDefinition(0, "first_tag", "general"),
        TagDefinition(1, "character_name", "character"),
        TagDefinition(2, "below_threshold", "meta"),
        TagDefinition(3, "same_score_later", "copyright"),
    )
    predictions, groups, truncated = select_predictions(
        (0.55, 0.9, 0.5499, 0.9), tags, threshold=DEFAULT_THRESHOLD
    )
    assert [item["tag"] for item in predictions] == [
        "character_name",
        "same_score_later",
        "first_tag",
    ]
    assert [item["group"] for item in predictions] == ["character", "copyright", "general"]
    assert list(groups) == ["character", "copyright", "general"]
    assert truncated is False

    no_groups, groups, _ = select_predictions(
        (0.55, 0.0, 0.0, 0.0), tags, include_group_labels=False
    )
    assert no_groups == [{"tag": "first_tag", "confidence": 0.55}]
    assert groups == {}


def test_predictions_reject_invalid_score_or_threshold() -> None:
    with pytest.raises(ReferenceTaggerError, match="threshold"):
        select_predictions((0.4,), (TagDefinition(0, "tag", "general"),), threshold=1.1)
    with pytest.raises(ReferenceTaggerError, match="invalid score"):
        select_predictions((float("nan"),), (TagDefinition(0, "tag", "general"),))


def _write_fake_vocabulary(bundle: Path) -> None:
    special_tags = (
        ("general_tag", "General"),
        ("character_tag", "Character"),
        ("rating_tag", "Rating"),
        ("copyright_tag", "Copyright"),
        ("meta_tag", "Meta"),
        ("quality_tag", "Quality"),
    )
    tag_names = [name for name, _ in special_tags]
    category_names = [group for _, group in special_tags]
    for index in range(len(tag_names), MODEL_TAG_COUNT):
        tag_names.append(f"tag_{index:06d}")
        category_names.append("General")
    vocabulary = {
        "tag_to_idx": {name: index for index, name in enumerate(tag_names)},
        "idx_to_tag": {str(index): name for index, name in enumerate(tag_names)},
        "tag_to_category": {name: category_names[index] for index, name in enumerate(tag_names)},
        "categories": {
            group: [name for index, name in enumerate(tag_names) if category_names[index] == group]
            for group in ("General", "Character", "Copyright", "Meta", "Rating", "Quality")
        },
    }
    (bundle / "model_vocabulary.json").write_text(json.dumps(vocabulary), encoding="utf-8")


def _fake_bundle(tmp_path: Path) -> Path:
    revision = "a" * 40
    bundle = tmp_path / "models--cella110n--cl_tagger_v2" / "snapshots" / revision / MODEL_VARIANT
    bundle.mkdir(parents=True)
    snapshot_root = bundle.parent
    (snapshot_root / "LICENSE.md").write_text("CL Tagger v2 Model License v1.0", encoding="utf-8")
    _write_fake_vocabulary(bundle)
    (bundle / "model_metadata.json").write_text(
        json.dumps(
            {
                "vision_encoder_repo": "google/siglip2-so400m-patch14-384",
                "is_naflex": False,
                "num_tags": MODEL_TAG_COUNT,
            }
        ),
        encoding="utf-8",
    )
    for name in REQUIRED_BUNDLE_FILES:
        if name not in {"model_vocabulary.json", "model_metadata.json"}:
            (bundle / name).write_bytes(b"fixture")
    return bundle


class _FakeSession:
    def __init__(
        self,
        *,
        input_name: str = "pixel_values",
        input_type: str = "tensor(float)",
        input_shape: list[object] | None = None,
        output_name: str = "logits",
        output_type: str = "tensor(float)",
        output_shape: list[object] | None = None,
    ) -> None:
        self.received: np.ndarray | None = None
        self.input_name = input_name
        self.input_type = input_type
        self.input_shape = input_shape or [None, 3, 384, 384]
        self.output_name = output_name
        self.output_type = output_type
        self.output_shape = output_shape or [None, MODEL_TAG_COUNT]

    def get_inputs(self):
        return [SimpleNamespace(name=self.input_name, type=self.input_type, shape=self.input_shape)]

    def get_outputs(self):
        return [
            SimpleNamespace(name=self.output_name, type=self.output_type, shape=self.output_shape)
        ]

    def run(self, names, feeds):
        assert names == ["logits"]
        self.received = feeds["pixel_values"]
        logits = np.full((1, MODEL_TAG_COUNT), -10.0, dtype=np.float32)
        logits[0, :3] = (2.0, 1.0, -1.0)
        return [logits]


def _write_manifest(config_path: Path, bundle: Path) -> None:
    files: dict[str, dict[str, object]] = {}
    for name in (*REQUIRED_BUNDLE_FILES, "LICENSE.md"):
        path = bundle.parent / name if name == "LICENSE.md" else bundle / name
        files[name] = {
            "size": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    config_path.write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "taggerId": "cl-tagger-v2-v2_01a",
                "repository": "cella110n/cl_tagger_v2",
                "variant": "v2_01a",
                "resolvedRevision": "a" * 40,
                "bundlePath": str(bundle),
                "license": {"id": MODEL_LICENSE_ID, "acceptedAt": "2026-10-25T00:00:00+00:00"},
                "files": files,
            }
        ),
        encoding="utf-8",
    )


def test_service_lazily_runs_mock_session_on_cpu_and_returns_groups(tmp_path: Path) -> None:
    bundle = _fake_bundle(tmp_path)
    config_path = tmp_path / "reference-image-tagger.json"
    _write_manifest(config_path, bundle)
    session = _FakeSession()
    service = ReferenceImageTaggerService(
        tmp_path,
        config_path=config_path,
        runtime_loader=lambda _bundle: session,
    )

    status = service.capabilities()
    assert status["available"] is True
    assert status["supportedProvider"] == "cpu"
    analysis = service.analyze_image_bytes(_png_bytes(), threshold=0.5)
    assert analysis["model"]["provider"] == "cpu"
    assert analysis["model"]["variant"] == "v2_01a"
    assert [item["tag"] for item in analysis["tags"]] == ["general_tag", "character_tag"]
    assert set(analysis["groups"]) == {"general", "character"}
    assert session.received is not None
    assert session.received.shape == (1, 3, 384, 384)


def test_model_metadata_mismatch_fails_closed_before_runtime_load(tmp_path: Path) -> None:
    bundle = _fake_bundle(tmp_path)
    config_path = tmp_path / "reference-image-tagger.json"
    _write_manifest(config_path, bundle)
    (bundle / "model_metadata.json").write_text(
        json.dumps(
            {
                "input_size": [224, 224],
                "interpolation": "bilinear",
                "mean": [0.5, 0.5, 0.5],
                "std": [0.5, 0.5, 0.5],
            }
        ),
        encoding="utf-8",
    )
    loader_called = False

    def runtime_loader(_bundle: Path):
        nonlocal loader_called
        loader_called = True
        return _FakeSession()

    service = ReferenceImageTaggerService(
        tmp_path,
        config_path=config_path,
        runtime_loader=runtime_loader,
    )
    assert service.capabilities()["available"] is False
    assert service.capabilities()["unavailableReason"] == "model_bundle_invalid"
    with pytest.raises(ReferenceTaggerError, match="not installed"):
        service.analyze_image_bytes(_png_bytes(), threshold=0.5)
    assert loader_called is False


def test_runtime_load_rechecks_every_manifest_sha_before_new_session_load(
    tmp_path: Path,
) -> None:
    bundle = _fake_bundle(tmp_path)
    config_path = tmp_path / "reference-image-tagger.json"
    _write_manifest(config_path, bundle)
    session = _FakeSession()
    service = ReferenceImageTaggerService(
        tmp_path,
        config_path=config_path,
        runtime_loader=lambda _bundle: session,
    )
    service.analyze_image_bytes(_png_bytes(), threshold=0.5)
    vocabulary_path = bundle / "model_vocabulary.json"
    original = vocabulary_path.read_bytes()
    vocabulary_path.write_bytes(original.replace(b"general_tag", b"general_bad"))
    service._loaded = None
    with pytest.raises(ReferenceTaggerError, match="not installed"):
        service.analyze_image_bytes(_png_bytes(), threshold=0.5)


def test_cached_runtime_does_not_rehash_large_model_files(tmp_path: Path, monkeypatch) -> None:
    bundle = _fake_bundle(tmp_path)
    config_path = tmp_path / "reference-image-tagger.json"
    _write_manifest(config_path, bundle)
    service = ReferenceImageTaggerService(
        tmp_path,
        config_path=config_path,
        runtime_loader=lambda _bundle: _FakeSession(),
    )
    service.analyze_image_bytes(_png_bytes(), threshold=0.5)
    monkeypatch.setattr(
        reference_tagging_module,
        "_sha256_file",
        lambda _path: pytest.fail("cached inference must not hash model files again"),
    )
    result = service.analyze_image_bytes(_png_bytes(), threshold=0.5)
    assert result["model"]["provider"] == "cpu"


def test_analysis_is_thread_serialized_with_one_bounded_waiter_and_async_entrypoint(
    tmp_path: Path,
) -> None:
    bundle = _fake_bundle(tmp_path)
    config_path = tmp_path / "reference-image-tagger.json"
    _write_manifest(config_path, bundle)
    started = threading.Event()
    release = threading.Event()
    state_lock = threading.Lock()
    active = 0
    maximum_active = 0

    class BlockingSession(_FakeSession):
        def run(self, names, feeds):
            nonlocal active, maximum_active
            with state_lock:
                active += 1
                maximum_active = max(maximum_active, active)
            started.set()
            assert release.wait(timeout=5)
            try:
                return super().run(names, feeds)
            finally:
                with state_lock:
                    active -= 1

    service = ReferenceImageTaggerService(
        tmp_path,
        config_path=config_path,
        runtime_loader=lambda _bundle: BlockingSession(),
    )
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(service.analyze_image_bytes, _png_bytes()) for _ in range(3)]
        assert started.wait(timeout=5)
        time.sleep(0.05)
        release.set()
        results = []
        for future in futures:
            try:
                results.append(future.result(timeout=5))
            except ReferenceTaggerError as exc:
                results.append(exc)
    assert sum(isinstance(result, ReferenceTaggerError) for result in results) == 1
    assert maximum_active == 1
    assert any(
        isinstance(result, ReferenceTaggerError) and result.code == "reference_tagger_busy"
        for result in results
    )

    async_result = asyncio.run(service.analyze_image_bytes_async(_png_bytes()))
    assert async_result["model"]["provider"] == "cpu"


def test_service_disables_cached_runtime_while_new_provisioning_is_incomplete(
    tmp_path: Path,
) -> None:
    bundle = _fake_bundle(tmp_path)
    config_path = tmp_path / "reference-image-tagger.json"
    _write_manifest(config_path, bundle)
    session = _FakeSession()
    service = ReferenceImageTaggerService(
        tmp_path,
        config_path=config_path,
        runtime_loader=lambda _bundle: session,
    )
    service.analyze_image_bytes(_png_bytes(), threshold=0.5)
    config_path.write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "state": "provisioning",
                "taggerId": "cl-tagger-v2-v2_01a",
                "repository": "cella110n/cl_tagger_v2",
                "variant": "v2_01a",
            }
        ),
        encoding="utf-8",
    )

    assert service.capabilities()["unavailableReason"] == "model_provisioning_incomplete"
    with pytest.raises(ReferenceTaggerError, match="not installed"):
        service.analyze_image_bytes(_png_bytes(), threshold=0.5)


def test_capabilities_fail_closed_without_model_and_do_not_publish_paths(tmp_path: Path) -> None:
    service = ReferenceImageTaggerService(tmp_path, config_path=tmp_path / "missing.json")
    status = service.capabilities()
    assert status["available"] is False
    assert status["unavailableReason"] == "model_bundle_missing"
    assert str(tmp_path) not in json.dumps(status)


def test_provisioning_requires_license_ack_and_pins_verified_official_hf_cache(
    tmp_path: Path, monkeypatch
) -> None:
    revision = "b" * 40
    snapshot = tmp_path / "hf" / "hub" / "models--cella110n--cl_tagger_v2" / "snapshots" / revision
    bundle = snapshot / MODEL_VARIANT
    bundle.mkdir(parents=True)
    (snapshot / "LICENSE.md").write_text("CL Tagger v2 Model License v1.0", encoding="utf-8")
    for index, name in enumerate(REQUIRED_BUNDLE_FILES):
        if name == "model_metadata.json":
            (bundle / name).write_text(
                json.dumps(
                    {
                        "vision_encoder_repo": "google/siglip2-so400m-patch14-384",
                        "is_naflex": False,
                        "num_tags": MODEL_TAG_COUNT,
                    }
                ),
                encoding="utf-8",
            )
        elif name == "model_vocabulary.json":
            _write_fake_vocabulary(bundle)
        else:
            (bundle / name).write_bytes(f"official-fixture-{index}".encode("ascii"))

    class FakeApi:
        def model_info(self, repo_id, *, revision, files_metadata, token):
            assert repo_id == "cella110n/cl_tagger_v2"
            assert revision == "main"
            assert files_metadata is True
            assert token == "temporary-test-token"
            siblings = []
            for relative in [*REQUIRED_BUNDLE_FILES, "LICENSE.md"]:
                path = snapshot / relative if relative == "LICENSE.md" else bundle / relative
                data = path.read_bytes()
                siblings.append(
                    _HubRepoSibling(
                        rfilename=relative
                        if relative == "LICENSE.md"
                        else f"{MODEL_VARIANT}/{relative}",
                        size=len(data),
                        blob_id=None,
                        lfs=_HubLfsMetadata(
                            sha256=hashlib.sha256(data).hexdigest(),
                            size=len(data),
                        ),
                    )
                )
            return SimpleNamespace(sha="b" * 40, siblings=siblings)

    class FakeHub:
        @staticmethod
        def HfApi():
            return FakeApi()

        @staticmethod
        def get_token():
            return None

        @staticmethod
        def snapshot_download(*, repo_id, revision, allow_patterns, token, cache_dir, max_workers):
            assert repo_id == "cella110n/cl_tagger_v2"
            assert revision == "b" * 40
            assert token == "temporary-test-token"
            assert max_workers == 1
            assert "v2_01a/model.onnx.data" in allow_patterns
            return str(snapshot)

    monkeypatch.setenv("HF_TOKEN", "temporary-test-token")
    with pytest.raises(ProvisioningError, match="accept-license"):
        provision_reference_tagger(tmp_path, accept_license=False, hub_module=FakeHub)

    result = provision_reference_tagger(
        tmp_path,
        accept_license=True,
        hub_module=FakeHub,
        now=datetime(2026, 10, 25, tzinfo=UTC),
    )
    stored = Path(result["configPath"]).read_text(encoding="utf-8")
    document = json.loads(stored)
    assert document["resolvedRevision"] == revision
    assert document["variant"] == "v2_01a"
    assert document["bundlePath"] == str(bundle)
    assert result["filesVerified"] == len(REQUIRED_BUNDLE_FILES) + 1
    assert "temporary-test-token" not in stored


def test_huggingface_source_digest_accepts_sdk_sha256_and_keeps_legacy_hashes() -> None:
    digest = "a" * 64
    sibling = _HubRepoSibling(
        rfilename="v2_01a/model.onnx.data",
        size=123,
        blob_id="c" * 40,
        lfs=_HubLfsMetadata(sha256=digest, size=123),
    )
    assert _source_digest_metadata(sibling) == ("sha256", digest)

    legacy_oid = SimpleNamespace(lfs=SimpleNamespace(oid=f"sha256:{digest}"))
    assert _source_digest_metadata(legacy_oid) == ("sha256", digest)

    legacy_blob = SimpleNamespace(blob_id="b" * 40, lfs=None)
    assert _source_digest_metadata(legacy_blob) == ("git-sha1", "b" * 40)

    malformed_lfs = SimpleNamespace(
        blob_id="b" * 40,
        lfs=SimpleNamespace(sha256="invalid", size=123),
    )
    assert _source_digest_metadata(malformed_lfs) is None


def test_failed_hf_permission_preflight_preserves_prior_valid_manifest(
    tmp_path: Path, monkeypatch
) -> None:
    bundle = _fake_bundle(tmp_path)
    config_path = tmp_path / "runtime" / "generation-studio" / "reference-image-tagger.json"
    config_path.parent.mkdir(parents=True)
    _write_manifest(config_path, bundle)
    before = config_path.read_text(encoding="utf-8")

    class DeniedApi:
        def model_info(self, *_args, **_kwargs):
            raise PermissionError("gated license permission denied")

    class DeniedHub:
        @staticmethod
        def HfApi():
            return DeniedApi()

        @staticmethod
        def get_token():
            return "temporary-test-token"

    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(ProvisioningError, match="official gated model access failed"):
        provision_reference_tagger(tmp_path, accept_license=True, hub_module=DeniedHub)
    assert config_path.read_text(encoding="utf-8") == before


def test_hf_token_missing_preserves_prior_valid_manifest(tmp_path: Path, monkeypatch) -> None:
    bundle = _fake_bundle(tmp_path)
    config_path = tmp_path / "runtime" / "generation-studio" / "reference-image-tagger.json"
    config_path.parent.mkdir(parents=True)
    _write_manifest(config_path, bundle)
    before = config_path.read_text(encoding="utf-8")

    class NoTokenHub:
        @staticmethod
        def get_token():
            return None

    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(ProvisioningError, match="sign in to Hugging Face"):
        provision_reference_tagger(tmp_path, accept_license=True, hub_module=NoTokenHub)
    assert config_path.read_text(encoding="utf-8") == before


def test_gated_snapshot_permission_failure_preserves_prior_valid_manifest(
    tmp_path: Path, monkeypatch
) -> None:
    bundle = _fake_bundle(tmp_path)
    config_path = tmp_path / "runtime" / "generation-studio" / "reference-image-tagger.json"
    config_path.parent.mkdir(parents=True)
    _write_manifest(config_path, bundle)
    before = config_path.read_text(encoding="utf-8")

    class PermissionDeniedHub:
        @staticmethod
        def HfApi():
            class Api:
                def model_info(self, _repo_id, *, revision, files_metadata, token):
                    assert revision == "main"
                    assert files_metadata is True
                    assert token == "temporary-test-token"
                    names = [f"{MODEL_VARIANT}/{name}" for name in REQUIRED_BUNDLE_FILES] + [
                        "LICENSE.md"
                    ]
                    return SimpleNamespace(
                        sha="b" * 40,
                        gated="auto",
                        siblings=[SimpleNamespace(rfilename=name) for name in names],
                    )

            return Api()

        @staticmethod
        def snapshot_download(**_kwargs):
            raise PermissionError("gated license permission denied")

    monkeypatch.setenv("HF_TOKEN", "temporary-test-token")
    with pytest.raises(ProvisioningError, match="official gated model access failed"):
        provision_reference_tagger(
            tmp_path,
            accept_license=True,
            hub_module=PermissionDeniedHub,
        )
    assert config_path.read_text(encoding="utf-8") == before


def test_asset_tag_analysis_requires_license_and_checksum_identity() -> None:
    class FakeTagger:
        calls = 0

        def capabilities(self):
            return {"available": True, "unavailableReason": None}

        def analyze_image_bytes(self, image_bytes: bytes, **kwargs):
            self.calls += 1
            return {
                "model": {
                    "taggerId": "cl-tagger-v2-v2_01a",
                    "variant": "v2_01a",
                    "resolvedRevision": "a" * 40,
                    "provider": "cpu",
                },
                "threshold": kwargs["threshold"],
                "tags": [{"tag": "test_tag", "confidence": 0.9, "group": "general"}],
                "groups": {"general": [{"tag": "test_tag", "confidence": 0.9}]},
                "truncated": False,
            }

    tagger = FakeTagger()
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    lifecycle = InMemoryAuthLifecycle(
        TokenService(pepper="reference-tagger-test"),
        membership_resolver=lambda principal, workspace, project: (
            ScopeMembership(principal, workspace, project, MembershipRole.OWNER)
            if (principal, workspace, project)
            == (scope.principal_id, scope.workspace_id, scope.project_id)
            else None
        ),
    )
    app = create_app(
        app_entrypoint="direct",
        direct_entry_config=DirectEntryConfig(
            principal_id=scope.principal_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
        ),
        auth_lifecycle=lifecycle,
        scope=scope,
        reference_tagger_service=tagger,
        database_url="",
    )
    client = TestClient(app, base_url="http://127.0.0.1:8001", client=("192.168.0.8", 51000))
    source = _png_bytes()
    uploaded = client.post(
        "/api/v1/assets/upload?label=reference.png",
        content=source,
        headers={"content-type": "image/png"},
    )
    assert uploaded.status_code == 201
    asset = uploaded.json()
    route = f"/api/v1/assets/{asset['asset_id']}/tag-analysis"
    body = {
        "expected_checksum": asset["checksum"],
        "threshold": 0.55,
        "include_group_labels": True,
        "license_acknowledged": True,
    }

    no_consent = client.post(route, json=body | {"license_acknowledged": False})
    assert no_consent.status_code == 428, no_consent.text
    assert tagger.calls == 0

    mismatch = client.post(route, json=body | {"expected_checksum": "0" * 64})
    assert mismatch.status_code == 409
    assert tagger.calls == 0

    analyzed = client.post(route, json=body)
    assert analyzed.status_code == 200
    payload = analyzed.json()
    assert payload["source"] == {"assetId": asset["asset_id"], "checksum": asset["checksum"]}
    assert payload["model"]["variant"] == "v2_01a"
    assert payload["tags"][0]["tag"] == "test_tag"
    assert tagger.calls == 1

    wd = FakeTagger()
    app.state.studio.wd_tagger_service = wd
    wd_capability = client.get(
        "/api/v1/reference-image-tagging/capabilities",
        params={"model_id": "wd-eva02-tagger-2026-canary"},
    )
    assert wd_capability.status_code == 200
    wd_result = client.post(
        route,
        json={"expected_checksum": asset["checksum"], "model_id": "wd-eva02-tagger-2026-canary"},
    )
    assert wd_result.status_code == 200
    assert wd_result.json()["threshold"] == 0.35
    assert wd.calls == 1 and tagger.calls == 1
    initial = client.get(f"/api/v1/assets/{asset['asset_id']}/tags").json()
    revision = initial["revision"]
    saved = client.put(
        f"/api/v1/assets/{asset['asset_id']}/tags",
        json={
            "expected_checksum": asset["checksum"],
            "expected_revision": revision,
            "tags": ["synthetic_a", "synthetic_b"],
        },
    )
    assert saved.status_code == 200, saved.text
    loaded = client.get(f"/api/v1/assets/{asset['asset_id']}/tags")
    assert loaded.status_code == 200 and loaded.json()["tags"] == ["synthetic_a", "synthetic_b"]
    mismatch = client.put(
        f"/api/v1/assets/{asset['asset_id']}/tags",
        json={"expected_checksum": "0" * 64, "expected_revision": revision, "tags": ["changed"]},
    )
    assert mismatch.status_code == 409
    stale = client.put(
        f"/api/v1/assets/{asset['asset_id']}/tags",
        json={
            "expected_checksum": asset["checksum"],
            "expected_revision": revision,
            "tags": ["changed"],
        },
    )
    assert stale.status_code == 409
    assert client.get(f"/api/v1/assets/{asset['asset_id']}/tags").json()["tags"] == [
        "synthetic_a",
        "synthetic_b",
    ]


def test_public_multi_user_entry_disables_reference_tagger() -> None:
    class FakeTagger:
        def capabilities(self):
            return {"available": True, "unavailableReason": None}

        def analyze_image_bytes(self, image_bytes: bytes, **kwargs):
            raise AssertionError("public entry must not invoke tag inference")

    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    client = TestClient(
        create_app(
            app_entrypoint="public",
            auth_resolver=FakeScopeResolver(scope),
            reference_tagger_service=FakeTagger(),
        )
    )
    capabilities = client.get("/api/v1/reference-image-tagging/capabilities")
    assert capabilities.status_code == 200, capabilities.text
    assert capabilities.json()["available"] is False
    assert capabilities.json()["unavailableReason"] == "personal_local_entry_required"

    rejected = client.post(
        f"/api/v1/assets/{opaque_id('ast')}/tag-analysis",
        json={"expected_checksum": "a" * 64, "license_acknowledged": True},
    )
    assert rejected.status_code == 403
    assert rejected.json()["error"]["code"] == "personal_local_entry_required"


def test_local_entrypoint_allows_reference_tagger_after_local_cookie_entry() -> None:
    class FakeTagger:
        def capabilities(self):
            return {"available": True, "unavailableReason": None}

    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    membership = ScopeMembership(
        scope.principal_id,
        scope.workspace_id,
        scope.project_id,
        MembershipRole.OWNER,
    )
    lifecycle = InMemoryAuthLifecycle(
        TokenService(pepper="reference-tagger-local-test"),
        membership_resolver=lambda principal, workspace, project: (
            membership
            if (principal, workspace, project)
            == (scope.principal_id, scope.workspace_id, scope.project_id)
            else None
        ),
    )
    config = LocalDirectConfig(
        enabled=True,
        principal_id=scope.principal_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
    )
    client = TestClient(
        create_app(
            app_entrypoint="local",
            local_direct_config=config,
            auth_lifecycle=lifecycle,
            scope=scope,
            reference_tagger_service=FakeTagger(),
            database_url="",
        ),
        base_url="https://127.0.0.1:18073",
        client=("127.0.0.1", 51000),
    )
    entry = client.get(
        "/api/v1/auth/local/entry",
        headers={
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Dest": "document",
        },
    )
    assert entry.status_code == 200, entry.text
    nonce_match = re.search(r'name="studio-auth-nonce" content="([^"]+)"', entry.text)
    assert nonce_match is not None
    complete = client.post(
        "/api/v1/auth/local/complete",
        headers={"Origin": "https://127.0.0.1:18073", "Sec-Fetch-Site": "same-origin"},
        json={"nonce": nonce_match.group(1)},
    )
    assert complete.status_code == 200, complete.text
    capabilities = client.get("/api/v1/reference-image-tagging/capabilities")
    assert capabilities.status_code == 200, capabilities.text
    assert capabilities.json()["available"] is True


def test_companion_permission_is_exact_scoped_asset_read() -> None:
    asset_id = opaque_id("ast")
    assert operation_for("GET", "/api/v1/reference-image-tagging/capabilities") == "assets.read"
    assert operation_for("POST", f"/api/v1/assets/{asset_id}/tag-analysis") == "assets.read"
    assert operation_for("POST", f"/api/v1/assets/{asset_id}/tag-analysis/extra") is None
