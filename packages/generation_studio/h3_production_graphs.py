"""Context Loop 0.7のserver-owned API graph。GPU実行・登録・検証済み昇格は行わない。"""
from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from .h3_production import ProductionError, canonical, digest
from .h3_production_runtime import InputTarget, ReferenceSlot, WorkflowPin


@dataclass(frozen=True)
class GraphTemplate:
    graph: dict[str, dict]
    output_node: str
    run_name: list[InputTarget] = field(default_factory=list)
    plan_node: str | None = None
    loop_node: str | None = None
    references: list[ReferenceSlot] = field(default_factory=list)
    prompt_role: str | None = None

    def pin(self, version_id: str) -> WorkflowPin:
        return WorkflowPin(version_id=version_id, compiled_graph_hash=digest(self.graph),
            output_node=self.output_node, run_name=self.run_name, plan_node=self.plan_node,
            loop_node=self.loop_node, references=self.references, prompt_role=self.prompt_role)


def schema_nodes(templates: dict[str, GraphTemplate]) -> list[str]:
    return sorted({node["class_type"] for template in templates.values() for node in template.graph.values()})


def node_from_schema(object_info: dict, class_type: str, **inputs: Any) -> dict:
    """実schemaの必須defaultを埋め、未知input/required欠落を投入前に拒否する。"""
    schema = object_info.get(class_type)
    if not isinstance(schema, dict) or not isinstance(schema.get("input"), dict):
        raise ProductionError("runtime_schema_drift", f"必要なnode {class_type} がありません。")
    required = schema["input"].get("required", {})
    allowed = {**required, **schema["input"].get("optional", {})}
    resolved = {}
    for key, spec in required.items():
        options = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
        if "default" in options:
            resolved[key] = deepcopy(options["default"])
        elif isinstance(spec[0], list) and spec[0]:
            resolved[key] = spec[0][0]
        elif spec[0] == "COMBO" and options.get("options"):
            resolved[key] = options["options"][0]
    for key, val in inputs.items():
        if key not in allowed:
            # AutogrowのAPI形式はrefs_image.ref_image_0へflattenする。
            base, separator, child = key.partition(".")
            grow = allowed.get(base)
            template = grow[1].get("template", {}) if isinstance(grow, list) and len(grow) > 1 and isinstance(grow[1], dict) else {}
            prefix = template.get("prefix", "\0")
            if not (separator and isinstance(grow, list) and grow[0] == "COMFY_AUTOGROW_V3"
                    and child.startswith(prefix) and child[len(prefix):].isdigit()
                    and int(child[len(prefix):]) < template.get("max", 0)):
                raise ProductionError("binding_missing", f"{class_type}.{key} は実schemaにありません。")
        resolved[key] = deepcopy(val)
    if missing := set(required) - resolved.keys():
        raise ProductionError("binding_missing", f"{class_type}の必須inputが不足しています: {','.join(sorted(missing))}")
    return {"class_type": class_type, "inputs": resolved}


def _staged_media_basename(value: str, extension: str, label: str) -> str:
    """Accept only a hash-safe filename label for a staged media enum slot."""
    if (not isinstance(value, str) or len(value) > 240 or value != value.strip()
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\." + extension, value)
            or ".." in value or value.endswith((".", " "))):
        raise ProductionError("staged_media_name_invalid", f"{label}のstaged filenameが不正です。", 422)
    return value


def build_graphs(object_info: dict, *, model_name: str, text_encoder_name: str,
                 video_vae_name: str, audio_vae_name: str, width: int = 256,
                 height: int = 256, steps: int = 4, frame_count: int = 56,
                 context_length: int = 5, audio_context_length: int = 5,
                 max_total_tokens: int = 5120, refmod_slots: int = 1,
                 ref_resolution: int = 320, pool_h: int = 8, pool_w: int = 8,
                 refinement_steps: int = 10, generation_fingerprint: str | None = None,
                 reference_video_input: bool = False,
                 include_refmod_creation: bool = True,
                 masked_video_inpaint: bool = False,
                 masked_appearance_file: str = "studio_appearance.png",
                 masked_extra_appearance_files: tuple[str, ...] = (),
                 masked_source_input_frame0_reference: bool = False,
                 masked_source_input_frame0_apply_mask: bool = False,
                 masked_source_video_file: str = "studio_source.mp4",
                 masked_mask_video_file: str = "studio_mask.mp4",
                 masked_source_crop: str = "center",
                 masked_motion_guide_file: str | None = None,
                 masked_motion_guide_role: str = "derived",
                 masked_motion_guide_base_fingerprint: str | None = None,
                 masked_depth_guide_file: str | None = None) -> dict[str, GraphTemplate]:
    """小規模validationの既定値。Depth guideは既存の任意soft-video slotへ接続する。"""
    if masked_motion_guide_role not in ("derived", "source-motion"):
        raise ProductionError("motion_guide_role_invalid", "motion guide roleが不正です。", 422)
    if masked_motion_guide_role == "source-motion":
        if not masked_video_inpaint:
            raise ProductionError("motion_guide_requires_masked_inpaint", "source motionはMasked Video Inpaint専用です。", 422)
        if masked_motion_guide_file is not None or masked_depth_guide_file is not None or masked_motion_guide_base_fingerprint is not None:
            raise ProductionError("motion_guide_role_conflict", "source motionに別guideやbase fingerprintは指定できません。", 422)
    if masked_depth_guide_file is not None:
        if masked_motion_guide_file is not None:
            raise ProductionError("depth_guide_conflict",
                "Depth guideと一般motion guideは同時指定できません。", 422)
        masked_motion_guide_file = masked_depth_guide_file
    if masked_video_inpaint and reference_video_input:
        raise ProductionError("reference_conditioning_conflict",
            "Masked Video InpaintはSource AV targetを使い、同じsource videoをRef2VAへ重ねて接続できません。", 422)
    if masked_extra_appearance_files and not masked_video_inpaint:
        raise ProductionError("appearance_reference_requires_masked_inpaint",
            "追加appearance referenceはMasked Video Inpaint専用です。", 422)
    if not isinstance(masked_source_input_frame0_reference, bool):
        raise ProductionError("source_frame_reference_invalid", "source入力の先頭frame参照はbooleanで指定してください。", 422)
    if not isinstance(masked_source_input_frame0_apply_mask, bool):
        raise ProductionError("source_frame_mask_invalid", "source先頭frameのマスク指定はbooleanで指定してください。", 422)
    if masked_source_input_frame0_apply_mask and not masked_source_input_frame0_reference:
        raise ProductionError("source_frame_mask_requires_reference", "source先頭frameのマスクには先頭frame参照が必要です。", 422)
    if masked_source_input_frame0_reference and not masked_video_inpaint:
        raise ProductionError("source_frame_reference_requires_masked_inpaint", "source入力の先頭frame参照はMasked Video Inpaint専用です。", 422)
    if masked_source_input_frame0_reference and masked_extra_appearance_files:
        raise ProductionError("source_frame_reference_conflict", "source入力の先頭frame参照と追加appearance画像は同時指定できません。", 422)
    if masked_motion_guide_file is not None and not masked_video_inpaint:
        raise ProductionError("motion_guide_requires_masked_inpaint",
            "追加motion guideはMasked Video Inpaint専用です。", 422)
    if (masked_motion_guide_base_fingerprint is not None
            and (masked_motion_guide_file is None
                 or not re.fullmatch(r"[0-9a-f]{64}", masked_motion_guide_base_fingerprint))):
        raise ProductionError("motion_guide_fingerprint_invalid",
            "motion guideのbase fingerprintには既存graphのSHA-256が必要です。", 422)
    if len(masked_extra_appearance_files) > 9:
        raise ProductionError("appearance_reference_slots_invalid",
            "H3はappearance referenceを合計10枚まで受け付けます。", 422)
    if masked_video_inpaint:
        if masked_source_crop not in ("disabled", "center"):
            raise ProductionError("masked_source_crop_invalid",
                "Masked source cropはdisabledまたはcenterを指定してください。", 422)
        masked_appearance_file = _staged_media_basename(masked_appearance_file, "png", "appearance reference")
        masked_extra_appearance_files = tuple(
            _staged_media_basename(name, "png", f"additional appearance reference {index + 2}")
            for index, name in enumerate(masked_extra_appearance_files)
        )
        masked_source_video_file = _staged_media_basename(masked_source_video_file, "mp4", "source video")
        masked_mask_video_file = _staged_media_basename(masked_mask_video_file, "mp4", "mask video")
        if masked_motion_guide_file is not None:
            masked_motion_guide_file = _staged_media_basename(
                masked_motion_guide_file, "mp4", "masked motion guide")
            if masked_motion_guide_file == masked_source_video_file:
                raise ProductionError("motion_guide_duplicates_source",
                    "motion guideはtarget source videoと別の派生assetである必要があります。", 422)
    if (width < 32 or height < 32 or width % 32 or height % 32 or steps < 1
            or frame_count < 5 or frame_count > 3592 or frame_count % 17 != 5
            or context_length < 1 or context_length >= frame_count
            or audio_context_length < 0 or not 1 <= refmod_slots <= 8):
        raise ProductionError("graph_settings_invalid", "H3 graphの解像度・長さ・context・slot数が不正です。", 422)
    n = lambda kind, **kw: node_from_schema(object_info, kind, **kw)
    initial_plan = {"shots": [{"id": "scene_1", "prompt": "A steady cinematic scene.",
                    "length": frame_count, "seed": 1}],
                    "chapters": [{"id": "delivery_1", "title": "Scene 1", "start_scene_id": "scene_1", "text": ""}]}
    fingerprint = generation_fingerprint or digest({"model": model_name, "clip": text_encoder_name,
        "video_vae": video_vae_name, "audio_vae": audio_vae_name, "width": width, "height": height,
        "steps": steps, "context": context_length, "audio_context": audio_context_length,
        "refmod_slots": refmod_slots, "max_tokens": max_total_tokens,
        "reference_video_input": reference_video_input,
        "masked_video_inpaint": masked_video_inpaint,
        "adapter": "context-loop/0.7"})
    if masked_extra_appearance_files:
        fingerprint = digest({"base_generation_fingerprint": fingerprint,
            "masked_extra_appearance_count": len(masked_extra_appearance_files)})
    if masked_video_inpaint and masked_source_crop != "center":
        fingerprint = digest({"base_generation_fingerprint": fingerprint,
            "masked_source_crop": masked_source_crop})
    if masked_video_inpaint and masked_motion_guide_file is not None:
        fingerprint = digest({"base_generation_fingerprint":
            masked_motion_guide_base_fingerprint or fingerprint,
            "masked_motion_guide": "ref2va_video_reference"})
    if masked_motion_guide_role == "source-motion":
        fingerprint = digest({"base_generation_fingerprint": fingerprint,
            "masked_motion_guide_role": "source-motion", "prompt_role_contract": "source-motion-v1"})
    if masked_depth_guide_file is not None:
        fingerprint = digest({"base_generation_fingerprint": fingerprint,
            "masked_depth_guide": "depth_anything_v2_soft_video_reference"})
    if masked_source_input_frame0_reference:
        fingerprint = digest({"base_generation_fingerprint": fingerprint,
            "masked_source_input_frame0_reference": True})
    if masked_source_input_frame0_apply_mask:
        fingerprint = digest({"base_generation_fingerprint": fingerprint,
            "masked_source_input_frame0_apply_mask": True})
    plan = n("MiniMaxH3ChainPlan", plan_json=canonical(initial_plan), run_name="studio_profile_template",
        generation_fingerprint=fingerprint, width=width, height=height, context_length=context_length,
        audio_context_length=audio_context_length, default_steps=steps, default_duration_seconds=frame_count / 24,
        encode_mode="video", anchor_mode="head", crop="disabled", audio_mode="generated_audio",
        continuation_mode="guide", video_blend_frames=0, segment_crf=18, base_seed=0)
    assemble = lambda manifest, filename: n("MiniMaxH3ChainAssemble", manifest=manifest,
        audio_source="plan", filename=filename, audio_bitrate=256, copy_to_output=True,
        output_subfolder="codex_validation/h3_production", blend_schedule="plan",
        boundary_tone_match="off", color_stabilization="off", delete_checkpoints_after_assembly=False)
    conditioning = (
        n("MiniMaxH3ReferenceToVideo", clip=["clip", 0], vae=["video_vae", 0],
            audio_vae=["audio_vae", 0], prompt=["current", 4], width=["current", 8],
            height=["current", 9], length=["current", 6], ref_image_size="match",
            **{
                f"ref_images.ref_image_{index}": [
                    "appearance_reference" if index == 0 else f"appearance_reference_{index + 1}", 0
                ]
                for index in range(1 + len(masked_extra_appearance_files))
            },
            **({"ref_images.ref_image_1": ["source_input_frame0_masked" if masked_source_input_frame0_apply_mask else "source_input_frame0", 0]}
               if masked_source_input_frame0_reference else {}),
            # Native Ref2VA treats this derived guide as a soft Video reference;
            # it is not a pixel-locked pose/controlnet path.
            **({"ref_videos.ref_video_0": ["source_motion_interval", 0]}
               if masked_motion_guide_role == "source-motion" else
               {"ref_videos.ref_video_0": ["motion_guide_components", 0]}
               if masked_motion_guide_file is not None else {}))
        if masked_video_inpaint
        else
        n("MiniMaxH3ReferenceToVideo", clip=["clip", 0], vae=["video_vae", 0],
            audio_vae=["audio_vae", 0], prompt=["current", 4], width=["current", 8],
            height=["current", 9], length=["current", 6], ref_image_size="match",
            **{"ref_videos.ref_video_0": ["video_components", 0],
               "ref_video_audios.ref_video_audio_0": ["video_components", 1]})
        if reference_video_input
        else n("MiniMaxH3ImageToVideo", clip=["clip", 0], vae=["video_vae", 0],
            prompt=["current", 4], width=["current", 8], height=["current", 9], length=["current", 6])
    )
    generation = {
        "model": n("UNETLoader", unet_name=model_name, weight_dtype="default"),
        "clip": n("CLIPLoader", clip_name=text_encoder_name, type="minimax", device="default"),
        "video_vae": n("VAELoader", vae_name=video_vae_name),
        "audio_vae": n("VAELoader", vae_name=audio_vae_name),
        "plan": plan,
        "start": n("MiniMaxH3ChainLoopStart", plan=["plan", 0], start_clip=1,
                   scene_range="1", verify_resume_history=True),
        "current": n("MiniMaxH3ChainCurrent", state=["start", 1], align_audio_reference=False),
        **({
            "reference_video": n("LoadVideo", file="studio_reference.mp4"),
            "video_components": n("GetVideoComponents", video=["reference_video", 0]),
        } if reference_video_input else {}),
        **({
            "appearance_reference": n("LoadImage", image=masked_appearance_file),
            **{
                f"appearance_reference_{index + 2}": n("LoadImage", image=filename)
                for index, filename in enumerate(masked_extra_appearance_files)
            },
            "source_video": n("LoadVideo", file=masked_source_video_file),
            "source_video_components": n("GetVideoComponents", video=["source_video", 0]),
            # source入力のframe 0であり、Scene選択後のframeやpixel anchorではない。
            **({"source_input_frame0": n("ImageFromBatch", image=["source_video_components", 0],
                batch_index=0, length=1)} if masked_source_input_frame0_reference else {}),
            "mask_video": n("LoadVideo", file=masked_mask_video_file),
            "mask_video_components": n("GetVideoComponents", video=["mask_video", 0]),
            **({
                "source_input_mask_frame0": n("ImageFromBatch", image=["mask_video_components", 0], batch_index=0, length=1),
                "source_input_mask": n("ImageToMask", image=["source_input_mask_frame0", 0], channel="red"),
                "source_input_mask_fill": n("EmptyImage", width=width, height=height, batch_size=1, color=0),
                "source_input_frame0_masked": n("ImageCompositeMasked", destination=["source_input_frame0", 0],
                    source=["source_input_mask_fill", 0], x=0, y=0, resize_source=True, mask=["source_input_mask", 0]),
            } if masked_source_input_frame0_apply_mask else {}),
            **({
                # This is a registry-template placeholder only. The guide is
                # staged and bound from its Profile reference slot immediately
                # before /prompt; use the already registered source filename
                # here so the registry's live LoadVideo.file enum preflight
                # does not reject a not-yet-staged guide asset.
                "motion_guide_video": n("LoadVideo", file=masked_source_video_file),
                "motion_guide_components": n("GetVideoComponents", video=["motion_guide_video", 0]),
            } if masked_motion_guide_file is not None else {}),
            **({"source_motion_interval": n("MiniMaxH3ContexLoopSourceVideoInterval",
                state=["current", 0], source_frames=["source_video_components", 0],
                source_fps=["source_video_components", 2], width=["current", 8],
                height=["current", 9], crop=masked_source_crop)}
                if masked_motion_guide_role == "source-motion" else {}),
            "mask": n("ImageToMask", image=["mask_video_components", 0], channel="red"),
            "source_target": n("MiniMaxH3ContexLoopSourceAVTarget", state=["current", 0],
                latent=["conditioning", 1], vae=["video_vae", 0], audio_vae=["audio_vae", 0],
                source_frames=["source_video_components", 0],
                source_audio=["source_video_components", 1],
                source_fps=["source_video_components", 2], crop=masked_source_crop),
            "mask_slice": n("MiniMaxH3ContexLoopMaskSlice", state=["current", 0],
                mask=["mask", 0], source_fps=["mask_video_components", 2]),
            "mask_preview": n("MiniMaxH3ContexMaskGridPreview",
                image=["source_target", 1], mask=["mask_slice", 0],
                cell_selection="runtime exact (latent max)", cell_adjust=0,
                preview_frame=0, overlay_opacity=0.38, show_grid=True,
                show_source_outline=True, mask_meaning="white = generate"),
            "masked_target": n("MiniMaxH3ContexMaskedTarget",
                target_latent=["context", 3], mask=["mask_preview", 0],
                mask_meaning="white = generate", audio_mode="preserve source audio",
                mask_conversion="H3 exact (causal/token max)"),
        } if masked_video_inpaint else {}),
        "conditioning": conditioning,
        **({} if (reference_video_input or masked_video_inpaint) else {
            "refmods": n("MiniMaxH3RefModsLoader", show_info=False, max_total_tokens=max_total_tokens),
            "apply_refmods": n("MiniMaxH3RefModApply", conditioning=["conditioning", 0], mods=["refmods", 0],
                override=False, retention=1.0, curve_direction="constant", scramble_seed=-1,
                curve_shape="linear", curve_value=1.0),
        }),
        "context": n("MiniMaxH3ChainContext", state=["current", 0],
            conditioning=["conditioning", 0] if (reference_video_input or masked_video_inpaint) else ["apply_refmods", 0],
            vae=["video_vae", 0], audio_vae=["audio_vae", 0],
            latent=["source_target", 0] if masked_video_inpaint else ["conditioning", 1]),
        "shift": n("MiniMaxH3SigmaShift", model=["model", 0], shift_video=12.0, shift_audio=3.0),
        "guider": n("BasicGuider", model=["shift", 0], conditioning=["context", 0]),
        "noise": n("RandomNoise", noise_seed=["current", 5]),
        "sampler": n("KSamplerSelect", sampler_name="res_multistep"),
        "scheduler": n("BasicScheduler", model=["shift", 0], scheduler="simple", steps=["current", 7], denoise=1.0),
        "sample": n("SamplerCustomAdvanced", noise=["noise", 0], guider=["guider", 0], sampler=["sampler", 0],
            sigmas=["scheduler", 0], latent_image=["masked_target", 0] if masked_video_inpaint else ["context", 3]),
        "decode": n("VAEDecode", samples=["sample", 0], vae=["video_vae", 0]),
        "decode_audio": n("VAEDecodeAudio", samples=["sample", 0], vae=["audio_vae", 0]),
        "trim": n("MiniMaxH3LoopTrim", images=["decode", 0], trim_frames=["context", 1], audio=["decode_audio", 0],
            fps=24.0, match_tail=True, state=["current", 0], audio_trim_mode="sync_with_video"),
        "segment": n("MiniMaxH3ChainSegmentSave", state=["current", 0], images=["trim", 0], sampled_latent=["sample", 0],
            audio=["trim", 1], images_with_overlap=["trim", 2], denoised_latent=["sample", 1]),
        "review": n("MiniMaxH3ChainReview", state=["current", 0], segment=["segment", 0], audio=["trim", 1],
            enabled=True, candidate_count=1, review_each_candidate=False, play_notification_sound=False,
            auto_continue_timeout_minutes=0.0, unload_models_while_waiting=masked_video_inpaint,
            assemble_partial_on_stop=True, partial_audio_source="checkpointed"),
        "end": n("MiniMaxH3ChainLoopEnd", flow=["start", 0], state=["current", 0], images=["trim", 0],
            sampled_latent=["sample", 0], segment=["review", 0],
            between_scene_cleanup="unload_models" if masked_video_inpaint else "off", execution_mode="recursive"),
        "delivery": n("MiniMaxH3ChainChapterDelivery", manifest=["end", 0], enabled=True),
        "output": assemble(["delivery", 0], "studio_scene"),
    }
    assembly = {"plan": deepcopy(plan), "load": n("MiniMaxH3ChainManifestLoad", plan=["plan", 0]),
                "output": assemble(["load", 0], "studio_assembly")}
    creation = {
        "source": n("LoadImage", image="studio_reference.png"),
        "video_vae": n("VAELoader", vae_name=video_vae_name),
        "extract": n("MiniMaxH3RefModExtract", name="studio_refmod_template", subfolder="studio",
            mode="Full Reference", concept_type="identity", ref_resolution=ref_resolution, pool_h=pool_h,
            pool_w=pool_w, latent_frames=1, identity=refinement_steps, max_tokens=max_total_tokens,
            save=True, extraction_preset="manual", budget_policy="error", vae=["video_vae", 0],
            **{"refs_image.ref_image_0": ["source", 0]}),
    }
    run_name = [InputTarget(node="plan", input="run_name")]
    templates = {
        "generation": GraphTemplate(
            generation,
            "output",
            run_name,
            "plan",
            "start",
            ([
                ReferenceSlot(media="image", source=InputTarget(node="appearance_reference", input="image")),
                *[
                    ReferenceSlot(media="image", source=InputTarget(node=f"appearance_reference_{index + 2}", input="image"))
                    for index, _ in enumerate(masked_extra_appearance_files)
                ],
                ReferenceSlot(media="video", source=InputTarget(node="source_video", input="file")),
                ReferenceSlot(media="video", source=InputTarget(node="mask_video", input="file")),
                *([ReferenceSlot(media="video", source=InputTarget(node="motion_guide_video", input="file"))]
                  if masked_motion_guide_file is not None else []),
            ] if masked_video_inpaint else
             [ReferenceSlot(media="video", source=InputTarget(node="reference_video", input="file"))]
             if reference_video_input else [
                ReferenceSlot(media="refmod", source=InputTarget(node="refmods", input=f"mod_{i}"),
                    strength=InputTarget(node="refmods", input=f"strength_{i}"))
                for i in range(1, refmod_slots + 1)
             ]),
            prompt_role="source-motion-v1" if masked_motion_guide_role == "source-motion" else None,
        ),
        "assembly": GraphTemplate(assembly, "output", run_name, "plan"),
    }
    if include_refmod_creation:
        templates["refmod_creation"] = GraphTemplate(creation, "extract", references=[
            ReferenceSlot(media="image", source=InputTarget(node="source", input="image"))])
    for template in templates.values():
        for node in template.graph.values():
            for value in node["inputs"].values():
                if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
                    target = template.graph.get(value[0])
                    if target is None or not 0 <= value[1] < len(object_info[target["class_type"]].get("output", [])):
                        raise ProductionError("binding_missing", "graphのoutput bindingが実schemaと一致しません。")
    return templates
