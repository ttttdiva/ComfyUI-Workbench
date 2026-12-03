"""FeiHou v0.6 の未検証 Registry 候補。昇格は専用実生成証拠が必要。"""
from __future__ import annotations

import re
from typing import Any

from .comfy import comfy_unet_model_id
from .feihou_video_execution import feihou_schema_hash
from .h3_feihou_graph import build_feihou_graph
from .workflow import WorkflowDefinitionInput, _assert_immutable_hashes

MODELS = {
    "v0.6-bf16": "FeiHou_MiniMax-H3_Remix_v0.6.safetensors",
    "v0.6-int8-convrot-v2": "FeiHou_MiniMax-H3_Remix_v0.6_int8_convrot_v2.safetensors",
}
ADAPTER_ID = "wad_h3_feihou_v06"
ROLES = ["first_frame", "last_frame"] + [f"reference_picture_{i}" for i in range(1, 10)] + [f"reference_video_{i}" for i in range(1, 4)] + [f"reference_audio_{i}" for i in range(1, 4)]
NODES = ("FeiHouEasyH3RemixLoader", "FeiHouEasyH3MediaBridge", "FeiHouEasyH3Setup",
         "FeiHouEasyH3SampleEnhancer1st", "FeiHouEasyH3SampleEnhancer2nd", "FeiHouEasyH3Output")


def validate_feihou_dependencies(fingerprints: Any, model: str) -> None:
    model_hashes = {"v0.6-int8-convrot-v2": "cff5558af4cbebb06447c2ab8f5ca2e97ccceb4fa3b9fdc0af0d6e546170bf53",
                    "v0.6-bf16": "b54bafa601ef7808d2573f1505e128dd8f81478cd6f08b7ba5166acedc548895"}
    if (model not in model_hashes or not isinstance(fingerprints, dict) or fingerprints.get("model_sha256") != model_hashes[model]
            or fingerprints.get("text_encoder_sha256") != "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6"
            or fingerprints.get("node_revision") != "f56dabe1e235144817936647c93c839769f683ae"
            or fingerprints.get("core_revision") != "10570b911c2e5201a7f5217fd59fb5386d2eb19a"
            or fingerprints.get("core_diff_blob") != "2d4c057e667fcae6d99f8c76f6587f011367474d"
            or fingerprints.get("video_vae_sha256") != "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"
            or fingerprints.get("audio_vae_sha256") != "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"
            or fingerprints.get("latent_upscaler_sha256") != "043e5a48e161610ef6c3ea974645220354d06fa618abca15f76d084812eb55c2"):
        raise ValueError("FeiHou dependency fingerprints mismatch")
    identities = fingerprints.get("file_identities")
    keys = {"model_name", "text_encoder_name", "video_vae_name", "audio_vae_name", "latent_upscaler_name"}
    if (not isinstance(identities, dict) or set(identities) != keys or any(
            not isinstance(item, dict) or set(item) != {"size", "mtime_ns", "dev", "ino"}
            or any(type(value) is not int or value < 0 for value in item.values()) or item["size"] == 0
            for item in identities.values())):
        raise ValueError("FeiHou dependency identities invalid")


def build_feihou_definition(object_info: dict, *, model: str, text_encoder_name: str,
                            video_vae_name: str, audio_vae_name: str,
                            latent_upscaler_name: str) -> WorkflowDefinitionInput:
    """実 schema から固定の二段階テンプレートを構成する。実行確認は行わない。"""
    if model not in MODELS:
        raise ValueError("unsupported FeiHou model")
    names = [MODELS[model], text_encoder_name, video_vae_name, audio_vae_name, latent_upscaler_name]
    if any(not isinstance(n, str) or not n or "/" in n or "\\" in n or ".." in n for n in names):
        raise ValueError("invalid model filename")
    schema_hash = feihou_schema_hash(object_info)
    binding = {"model_name": names[0], "text_encoder_name": names[1], "video_vae_name": names[2],
                   "audio_vae_name": names[3], "latent_upscaler_name": names[4], "object_info_hash": schema_hash}
    graph = build_feihou_graph(object_info, **{k: v for k, v in binding.items() if k != "object_info_hash"},
                               prompt="A steady cinematic shot.", seed=1, width=256, height=256, seconds=5,
                               output_prefix="codex_validation/feihou_v06_" + ("int8" if model.endswith("v2") else "bf16"))
    return WorkflowDefinitionInput(name=f"FeiHou Remix {model} Cinematic 2-Pass",
        description="未検証の FeiHou v0.6 二段階候補", output_slots=("final",),
        required_models=tuple(dict.fromkeys(names)), required_custom_nodes=NODES,
        runtime_bindings={"feihou": binding}, graph_template=graph)


async def stage_feihou_variant(session: Any, scope: Any, *, object_info: dict, model: str,
                                text_encoder_name: str, video_vae_name: str, audio_vae_name: str,
                                latent_upscaler_name: str, workflow_id: str, render_id: str, video_id: str) -> dict[str, str]:
    """既に Registry 登録された候補に無効 profile を追加する。commit は呼出側。"""
    from sqlalchemy import select

    from .core import _workflow_selector_id
    from .models import RenderProfileRecord, VideoProfileRecord, WorkflowVersion
    if not scope.can_admin():
        raise ValueError("administrator required")
    if not all(isinstance(v, str) and re.fullmatch(p + r"[A-Za-z0-9_-]{8,60}", v)
               for v, p in ((workflow_id, "wfv_"), (render_id, "rpf_"), (video_id, "vpf_"))):
        raise ValueError("invalid profile identity")
    definition = build_feihou_definition(object_info, model=model, text_encoder_name=text_encoder_name,
        video_vae_name=video_vae_name, audio_vae_name=audio_vae_name, latent_upscaler_name=latent_upscaler_name)
    bindings = definition.runtime_bindings
    feihou = bindings.get("feihou") if set(bindings) == {"feihou"} else None
    if not isinstance(feihou, dict) or feihou.get("model_name") not in MODELS.values():
        raise ValueError("invalid FeiHou definition")
    workflow = await session.scalar(select(WorkflowVersion).where(WorkflowVersion.id == workflow_id,
        WorkflowVersion.workspace_id == scope.workspace_id, WorkflowVersion.project_id == scope.project_id).with_for_update())
    if workflow is None or workflow.immutable is not True:
        raise ValueError("immutable workflow required")
    _assert_immutable_hashes(workflow)
    if workflow.studio_definition_json != definition.model_dump(mode="json") or workflow.compiled_graph_json != definition.graph_template:
        raise ValueError("registered definition differs from candidate")
    for cls, identifier in ((RenderProfileRecord, render_id), (VideoProfileRecord, video_id)):
        if await session.scalar(select(cls).where(cls.id == identifier)) is not None:
            raise ValueError("profile identity already exists")
    selector = _workflow_selector_id(workflow_id, render_id)
    model_id = comfy_unet_model_id(feihou["model_name"])
    common = {"workspace_id": scope.workspace_id, "project_id": scope.project_id}
    session.add(RenderProfileRecord(id=render_id, label=definition.name, workflow_version_id=workflow_id,
        required_models_json=list(definition.required_models), required_custom_nodes_json=list(definition.required_custom_nodes),
        capability_ids_json=[], enabled=False, verification="unverified",
        evidence_json={"selector_id": selector, "source": "feihou_candidate"}, **common))
    session.add(VideoProfileRecord(id=video_id, label=definition.name, purpose="video_prompt",
        workflow_selector_id=selector, workflow_version_id=workflow_id, render_profile_id=render_id,
        generation_model_ids_json=[model_id], adapter_ids_json=[ADAPTER_ID], pipeline_preset_ids_json=[],
        supported_binding_roles_json=ROLES, supported_codecs_json=["h264"], supports_audio=True,
        supports_poster=True, verification="unverified", enabled=False, **common))
    await session.flush()
    return {"status": "STAGED_DISABLED_UNVERIFIED", "selector_id": selector, "model_id": model_id}

async def promote_feihou_variant(session: Any, scope: Any, *, object_info: dict, model: str,
        text_encoder_name: str, video_vae_name: str, audio_vae_name: str, latent_upscaler_name: str,
        workflow_id: str, render_id: str, video_id: str, adapter: Any,
        check_dependencies: Any, probe_output: Any) -> dict[str, str]:
    """専用の固定 graph と実出力を再照合して昇格する。transaction は呼出側が所有。"""
    from sqlalchemy import select

    from .comfy import OutputReference
    from .core import _workflow_selector_id
    from .models import (
        RenderProfileRecord,
        VideoCapabilityRecord,
        VideoProfileRecord,
        WorkflowCapability,
        WorkflowDefinition,
        WorkflowVersion,
    )
    from .video_media import VideoMetadata, VideoProbePolicy
    from .workflow import _verify_runtime_evidence
    if not scope.can_admin() or not callable(check_dependencies) or not callable(probe_output):
        raise ValueError("administrator and trusted dependency and video checks required")
    expected = build_feihou_definition(object_info, model=model, text_encoder_name=text_encoder_name,
        video_vae_name=video_vae_name, audio_vae_name=audio_vae_name, latent_upscaler_name=latent_upscaler_name)
    async def row(cls, identifier):
        return await session.scalar(select(cls).where(cls.id == identifier, cls.workspace_id == scope.workspace_id,
            cls.project_id == scope.project_id).with_for_update())
    workflow, render, video = await row(WorkflowVersion, workflow_id), await row(RenderProfileRecord, render_id), await row(VideoProfileRecord, video_id)
    if workflow is None or render is None or video is None or workflow.immutable is not True:
        raise ValueError("staged candidate missing")
    _assert_immutable_hashes(workflow)
    selector = _workflow_selector_id(workflow_id, render_id)
    model_id = comfy_unet_model_id(MODELS[model])
    if (workflow.studio_definition_json != expected.model_dump(mode="json") or workflow.compiled_graph_json != expected.graph_template
            or render.workflow_version_id != workflow_id or video.workflow_version_id != workflow_id
            or video.render_profile_id != render_id or video.workflow_selector_id != selector
            or render.enabled is not False or video.enabled is not False or render.verification != "unverified" or video.verification != "unverified"
            or render.required_models_json != list(expected.required_models) or render.required_custom_nodes_json != list(expected.required_custom_nodes)
            or render.capability_ids_json or render.evidence_json != {"selector_id": selector, "source": "feihou_candidate"}
            or video.generation_model_ids_json != [model_id] or video.adapter_ids_json != [ADAPTER_ID]
            or video.supported_binding_roles_json != ROLES or video.pipeline_preset_ids_json != []
            or video.purpose != "video_prompt" or video.supported_codecs_json != ["h264"]
            or video.supports_audio is not True or video.supports_poster is not True):
        raise ValueError("staged FeiHou candidate differs from canonical definition")
    definition = await row(WorkflowDefinition, workflow.definition_id)
    smoke = await session.scalar(select(WorkflowCapability).where(WorkflowCapability.workflow_version_id == workflow_id,
        WorkflowCapability.capability == "runtime_smoke").with_for_update())
    if definition is None or definition.active_version_id != workflow_id or smoke is None or smoke.available is not True:
        raise ValueError("active workflow and verified runtime smoke required")
    evidence = smoke.evidence_json
    from .h3_feihou_proof import feihou_normalized_graph_hash

    if (not isinstance(evidence, dict) or evidence.get("status") != "verified"
            or any(evidence.get(k) != workflow.compiled_graph_hash for k in ("source_hash", "compiled_graph_hash"))
            or evidence.get("provider_graph_hash") not in {workflow.compiled_graph_hash,
                feihou_normalized_graph_hash(workflow.compiled_graph_json)}
            or (evidence.get("output_reference") or {}).get("node_id") != "output"):
        raise ValueError("FeiHou smoke scope mismatch")
    checked = await _verify_runtime_evidence({"compiled_graph_hash": workflow.compiled_graph_hash,
        "compiled_graph": workflow.compiled_graph_json,
        "studio_definition": workflow.studio_definition_json}, evidence, adapter, scope=scope)
    if (checked.get("output_sha256") != evidence.get("output_sha256")
            or checked.get("provider_graph_hash") != evidence.get("provider_graph_hash")
            or checked.get("prompt_id") != evidence.get("prompt_id")):
        raise ValueError("FeiHou output changed")
    ref = checked["output_reference"]
    payload = await adapter.fetch_output(OutputReference(checked["prompt_id"], ref["node_id"], ref["filename"], ref["subfolder"], ref["type"]))
    metadata = await probe_output(payload)
    if not isinstance(metadata, VideoMetadata) or metadata.probe_source != "ffprobe":
        raise ValueError("FeiHou video requires ffprobe")
    metadata.validate(payload, policy=VideoProbePolicy(require_video_codec=True))
    from .feihou_video_execution import feihou_expected_output
    setup = expected.graph_template["setup"]["inputs"]
    upscale = expected.graph_template["second"]["inputs"]["upscale_by"]
    expected_output = feihou_expected_output(setup["width"], setup["height"], setup["seconds"], upscale)
    if (metadata.width != expected_output["width"] or metadata.height != expected_output["height"]
            or metadata.frame_rate is None or abs(metadata.frame_rate - setup["fps"]) > 0.01
            or metadata.duration_ms is None or abs(metadata.duration_ms - expected_output["duration_ms"]) > 42
            or metadata.video_codec != "h264" or metadata.has_audio is not True):
        raise ValueError("FeiHou smoke video geometry, timing or streams differ from the fixed graph")
    fingerprints = await check_dependencies(expected.runtime_bindings["feihou"])
    validate_feihou_dependencies(fingerprints, model)
    capabilities = list((await session.scalars(select(VideoCapabilityRecord).where(
        VideoCapabilityRecord.workspace_id == scope.workspace_id, VideoCapabilityRecord.project_id == scope.project_id,
        VideoCapabilityRecord.name.in_(["image_to_video", "text_to_video", "poster_generation", "cancel", "retry"]),
        VideoCapabilityRecord.enabled.is_(True), VideoCapabilityRecord.verification == "verified").with_for_update())).all())
    if not any(c.name == "image_to_video" for c in capabilities):
        raise ValueError("verified video capability missing")
    for capability in capabilities:
        for field, additions in (("workflow_selector_ids_json", [selector]), ("workflow_version_ids_json", [workflow_id]),
            ("render_profile_ids_json", [render_id]), ("generation_model_ids_json", [model_id]),
            ("adapter_ids_json", [ADAPTER_ID]), ("supported_binding_roles_json", ROLES)):
            setattr(capability, field, list(dict.fromkeys([*(getattr(capability, field) or []), *additions])))
    render.capability_ids_json = [c.id for c in capabilities]
    render.evidence_json = {**render.evidence_json, "source": "feihou_runtime", "dependency_fingerprints": fingerprints,
                            "output_sha256": checked["output_sha256"], "video_probe": metadata.to_storage_metadata()}
    render.enabled = video.enabled = True
    render.verification = video.verification = "verified"
    await session.flush()
    return {"status": "PROMOTED", "selector_id": selector, "output_sha256": checked["output_sha256"]}
