"""V2 Component/Previewとcanonical Image callbackを結ぶStyle比較adapter。"""
from __future__ import annotations
from copy import deepcopy
from collections.abc import Mapping
import inspect
from typing import Any

from apps.api.image_generation_contracts import ImageGenerationSemanticRequest
from apps.api.variation_program_routes import _json_safe, _plan_combinations, _renderer_target_from_snapshot, _saved_structured_prompt, _trace_checksum
from generation_studio.image_semantics import ImageGenerationSemantics, ImageStructuredCapabilities, project_saved_combination_to_image_semantics
from generation_studio.variation_program import (
    PromptComponentRevision, PromptProgramRevision, PromptProgramStage, PromptProgramSolveRequest,
    PromptStageOverride, PromptSchemaRevision, PromptProgramSolver, CompiledPromptSection,
)
from generation_studio.variation_style import (
    StyleBinding, StyleComparisonCreate, StyleError, canonical, digest, identity,
    comparison_seeds, fixed_snapshot, set_image_seed, synchronize_prompt, style_program_definition,
    apply_preset_settings, execution_fingerprint, assert_seed_supported, assert_common_geometry,
)
from generation_studio.variation_style_service import field
from generation_studio.variation_style_store import now


def mapping(value: Any) -> dict[str, Any]:
    normalized = _json_safe(value)
    return dict(normalized) if isinstance(normalized, Mapping) else {}


async def call(method: Any, *args: Any, **kwargs: Any) -> Any:
    result=method(*args,**kwargs)
    return await result if inspect.isawaitable(result) else result


def join(*values: str) -> str:
    return ", ".join(x.strip() for x in values if x and x.strip())


def rerender(section: dict[str, Any], target: str, version: str) -> dict[str, Any]:
    """再抽選せず、既存atomと配置を保ったままrendererだけを差し替える。"""
    section = deepcopy(section)
    section["renderer_target"], section["renderer_version"] = target, version
    return CompiledPromptSection.model_validate(section).model_dump(mode="json")


def section_prompt(section: dict[str, Any], channel: str) -> str:
    typed = CompiledPromptSection.model_validate(section)
    return typed.positive_prompt() if channel == "positive" else typed.negative_prompt()


def source_semantic(public: dict, source: dict, canonical_base: dict, selection: dict) -> dict:
    """Project frozen source atoms without calling a solver or fragment evaluator."""
    target=_renderer_target_from_snapshot(selection,canonical_base) or source.get("renderer_target","plain")
    compiled=source.get("compiled_plan_json",{})
    version=compiled.get("renderer_version","typed-prompt-v1")
    semantic={k:deepcopy(v) for k,v in public.items() if k in ImageGenerationSemanticRequest.model_fields}
    for k in ("preset_ids","prompt_fragments","assistant_artifact_id","assistant_revision_id","assistant_revision_checksum","creation_artifact_pin"):
        semantic.pop(k,None)
    semantic["generation_settings"]=deepcopy(canonical_base.get("generation_settings",semantic.get("generation_settings",{})))
    semantic["input_asset_ids"]=deepcopy(canonical_base.get("input_asset_ids",semantic.get("input_asset_ids",[])))
    semantic["attachment_roles"]=deepcopy(canonical_base.get("attachment_roles",semantic.get("attachment_roles",{})))
    semantic["image_semantics"]=deepcopy(canonical_base.get("image_semantics",semantic.get("image_semantics",{})))
    # Prompt/seed aliases are not allowed to become a second authority.
    for k in ("seed","prompt","positive","positive_prompt","negative","negative_prompt"):
        semantic["generation_settings"].pop(k,None)
    semantic.pop("seed",None)
    structured=_saved_structured_prompt(source)
    if structured:
        common=rerender(mapping(structured["common"]),target,version)
        slots=[rerender(mapping(s),target,version) for s in structured.get("slots",[])]
        basep=source.get("base_positive_prompt",compiled.get("base_positive_prompt",canonical_base.get("prompt","")))
        basen=source.get("base_negative_prompt",compiled.get("base_negative_prompt",canonical_base.get("negative_prompt","")))
        if not compiled.get("fragments_compiled_into_base",source.get("fragments_compiled_into_base",False)):
            basep=join(basep,compiled.get("fragment_positive_prompt",""))
            basen=join(basen,compiled.get("fragment_negative_prompt",""))
        semantic["prompt"]=join(basep,section_prompt(common,"positive"))
        semantic["negative_prompt"]=join(basen,section_prompt(common,"negative"))
        # Direct Composeは全roleがOffでも空のslot sectionを保存する。
        # 空slotをCharacter入力へ昇格させず、実際のatomがある場合だけ投影する。
        if any(section_prompt(s, "positive") or section_prompt(s, "negative") for s in slots):
            original=ImageGenerationSemantics.model_validate(semantic["image_semantics"])
            if original.characters:
                raise StyleError("style_character_ownership","V2とAdvanced Charactersが重複しています。")
            caps=ImageStructuredCapabilities.model_validate(selection.get("structured_capabilities",{}))
            semantic["image_semantics"]=project_saved_combination_to_image_semantics(
                original,slots,party_size=source["party_size"],capabilities=caps,
                renderer_target=target,renderer_version=version,
            ).model_dump(mode="json")
    else:
        semantic["prompt"],semantic["negative_prompt"]=source["positive_prompt"],source.get("negative_prompt","")
    return semantic


class WorkbenchStyleBridge:
    def __init__(self, *, program_store: Any, preset_store: Any, run_store: Any,
                 prepare: Any, enqueue: Any, lookup: Any, selection: Any, project_job: Any):
        self.variation,self.presets,self.runs=program_store,preset_store,run_store
        self.prepare_callback,self.enqueue_callback,self.lookup_callback=prepare,enqueue,lookup
        self.selection_callback,self.project_callback=selection,project_job

    async def enable_program(self, scope, revision_id):
        source=await self.variation.get_program_revision(scope,revision_id)
        definition=style_program_definition(mapping(source))
        created=await self.variation.create_program(scope,definition,idempotency_key=identity("style-program",revision_id))
        return {"program_id":field(created,"program_id",field(created,"prompt_program_id",field(created,"id")))}

    async def lookup(self,scope,*,run_id=None,idempotency_key=None):
        # Named keyword call avoids the existing legacy positional-key ambiguity.
        return await self.lookup_callback(scope,run_id=run_id,idempotency_key=idempotency_key)

    async def project_job(self,scope,job):
        return await call(self.project_callback,job)

    async def enqueue(self,scope,prepared,key,lineage):
        return await self.enqueue_callback(prepared,idempotency_key=key,current_scope=scope,server_provenance=lineage)

    async def bind_variation(self,scope,plan,cell,attempt,run_id):
        await self.variation.bind_run(scope,preview_id=plan["derived_preview_id"],combination_id=cell["combination_id"],
            run_id=run_id,operation_idempotency_key=attempt["attempt_id"],derived_run_idempotency_key=attempt["run_key"])

    async def preflight(self,scope,cell,prepared,consent):
        semantic=deepcopy(cell["semantic_request"])
        semantic["seed"]=prepared["seed"]
        semantic["accept_metered_generation"]=consent
        semantic["generation_settings"].pop("accept_metered_generation",None)
        for ref in cell["reference_pins"]:
            meta=await self.runs.resolve_asset_metadata(scope,ref["asset_id"])
            if field(meta,"checksum")!=ref["checksum"]:
                raise StyleError("style_reference_changed","参照Assetのchecksumが変わりました。",409)
        current=await self.prepare_callback(ImageGenerationSemanticRequest.model_validate(semantic),scope,allow_empty_prompt=False)
        current=synchronize_prompt(dict(current),semantic["prompt"],semantic.get("negative_prompt",""))
        current=set_image_seed(current,semantic["seed"])
        if execution_fingerprint(current)!=execution_fingerprint(prepared):
            raise StyleError("style_execution_changed","Model/Workflow/既定設定が保存時と異なります。新しい比較を作成してください。",409)
        return current

    async def build(self,scope,request:StyleComparisonCreate,comparison_id:str)->dict:
        preview=await self.variation.get_preview(scope,request.source_preview_id)
        source=mapping(await self.variation.get_combination(scope,request.source_preview_id,request.source_combination_id))
        public=mapping(field(preview,"public_image_request") or field(preview,"image_request"))
        canonical_base=mapping(field(preview,"canonical_image_request"))
        if not canonical_base or not public:
            raise StyleError("style_source_unavailable","保存済みV2 Previewの実行Snapshotが必要です。",409)
        fixed=fixed_snapshot(source,canonical_base)
        asset_pins=[]
        for asset_id in canonical_base.get("input_asset_ids",[]):
            meta=await self.runs.resolve_asset_metadata(scope,asset_id)
            asset_pins.append({"asset_id":asset_id,"checksum":field(meta,"checksum")})
        fixed["asset_pins"]=asset_pins
        fixed["checksum"]=digest({k:v for k,v in fixed.items() if k!="checksum"})
        if request.preservation=="reference":
            sem=canonical_base.get("image_semantics",{})
            roles=set(canonical_base.get("attachment_roles",{}).values())
            if not sem.get("image_to_image") and not roles.intersection({"pose","control","depth","edge"}):
                raise StyleError("style_structure_unavailable","共通入力に対応済みの構図参照がありません。通常Referenceを構図固定として扱いません。")
        program_id=field(preview,"program_revision_id") or field(preview,"prompt_program_revision_id")
        schema_id=field(preview,"prompt_schema_revision_id")
        program=await self.variation.get_program_revision(scope,program_id)
        schema_raw=await self.variation.get_schema_revision(scope,schema_id)
        schema=schema_raw if isinstance(schema_raw,PromptSchemaRevision) else PromptSchemaRevision.model_validate(schema_raw)
        style_program=PromptProgramRevision(
            prompt_program_id="vpg_style_overlay_v1",prompt_program_revision_id="vpgr_style_overlay_v1",
            label="Style overlay",program_kind="direct_compose",max_party_size=1,
            stages=(PromptProgramStage(stage_id="style",role_id="style",kind="select_optional",required=False,render_order=0),),
        )
        # The overlay compiler uses the saved tag dictionary/category order,
        # but cannot fire scene/slot transforms or alter any fixed source atom.
        style_schema=schema.model_copy(update={"prompt_schema_id":identity("vps", "style-overlay", schema.checksum), "prompt_schema_revision_id":identity("vpsr", "style-overlay", schema.checksum), "transform_rules":(),"checksum":""})
        style_schema=PromptSchemaRevision.model_validate(style_schema.model_dump())
        stable_rows=await self.variation.list_components(scope,include_revisions=True)
        stable_by_id={field(s,"component_id",field(s,"id")):mapping(s) for s in stable_rows}
        fragments=[]
        for stable in stable_by_id.values():
            if stable.get("component_kind")=="fragment" and stable.get("status")=="active":
                latest=mapping(stable.get("latest_revision"))
                values={**stable,**latest}
                fragments.append(PromptComponentRevision.model_validate({k:v for k,v in values.items() if k in PromptComponentRevision.model_fields}))
        source_context=set(field(preview,"context_labels",()) or ())
        source_excludes=set()
        for member in source.get("members",[]):
            parent=stable_by_id.get(member.get("component_id"),{})
            wanted=member.get("component_revision_id")
            revision_row=next((mapping(x) for x in parent.get("revisions",[]) if field(x,"component_revision_id")==wanted),None)
            if revision_row is None and field(parent.get("latest_revision"),"component_revision_id")==wanted:
                revision_row=mapping(parent["latest_revision"])
            if revision_row is None:
                raise StyleError("style_source_revision_unavailable","固定条件のRevisionを取得できません。",409)
            comp=revision_row.get("compatibility",{})
            source_context.update(comp.get("provides",[]))
            source_excludes.update(comp.get("excludes",[]))
        seeds=comparison_seeds(request,comparison_id)
        variants=[]
        combinations=[]
        for index,pin in enumerate(request.styles):
            stable=stable_by_id.get(pin.component_id)
            if not stable or stable.get("status")!="active" or stable.get("role_id")!="style":
                raise StyleError("style_component_unavailable","指定Styleが利用できません。",409)
            raw=next((mapping(r) for r in stable.get("revisions",[]) if field(r,"component_revision_id")==pin.component_revision_id),None)
            if raw is None and field(stable.get("latest_revision"),"component_revision_id")==pin.component_revision_id:
                raw=mapping(stable["latest_revision"])
            if raw is None:
                raise StyleError("style_revision_unavailable","指定Style Revisionが見つかりません。",404)
            values={**stable,**raw}
            revision=PromptComponentRevision.model_validate({k:v for k,v in values.items() if k in PromptComponentRevision.model_fields})
            binding=StyleBinding.model_validate(raw.get("metadata",{}).get("style_binding") or {})
            if source_excludes.intersection(revision.compatibility.provides):
                raise StyleError("style_compatibility_conflict","Styleと共通条件の互換条件が矛盾しています。")
            if binding.loras:
                # Current image catalog has no attested image-LoRA lane. An
                # H3 video adapter is not an image adapter. Never ignore this.
                raise StyleError("style_lora_not_exposed","このbaselineには検証済みImage LoRA実行経路がありません。Prompt/Model/Referenceを使用するか、Image LoRA capabilityを実装・検証してください。")
            selection_id=canonical_base.get("image_model_selection_id")
            preset=None
            if binding.preset:
                preset=mapping(await call(self.presets.get_revision,scope,binding.preset.preset_id,binding.preset.revision))
                if preset.get("checksum")!=binding.preset.checksum:
                    raise StyleError("style_preset_changed","Style Presetのchecksumが一致しません。",409)
                if preset.get("model_id"):
                    selection_id=preset["model_id"]
            if binding.image_model_selection_id:
                if preset and preset.get("model_id") not in (None,binding.image_model_selection_id):
                    raise StyleError("style_model_conflict","StyleとPresetのModelが矛盾しています。")
                selection_id=binding.image_model_selection_id
            if request.comparison_mode=="same_model" and selection_id!=canonical_base.get("image_model_selection_id"):
                raise StyleError("style_model_conflict","同一Model比較ではModelを変更できません。")
            selection=await self.selection_callback(selection_id)
            target=_renderer_target_from_snapshot(selection,canonical_base) or "plain"
            seed=int(digest([comparison_id,pin.component_revision_id,"style-selection"])[:15],16)
            solver=PromptProgramSolver(program_revision=style_program,schema_revision=style_schema,
                                      components=(revision,*fragments))
            style_plan=solver.solve(PromptProgramSolveRequest(master_seed=seed,sample_count=1,requested_party_size=1,
                stage_overrides={"style":PromptStageOverride(mode="fixed",component_revision_id=pin.component_revision_id)},context_labels=tuple(sorted(source_context)),renderer_target=target))[0]
            semantic=source_semantic(public,source,canonical_base,selection)
            if preset:
                semantic=apply_preset_settings(semantic,preset,request.comparison_mode)
            semantic["image_model_selection_id"]=selection_id
            semantic["prompt"]=join(semantic["prompt"],style_plan.common_prompt)
            semantic["negative_prompt"]=join(semantic.get("negative_prompt",""),style_plan.common_negative_prompt)
            reference_pins=deepcopy(asset_pins)
            mechanisms=["Prompt"] if raw.get("template_source") or raw.get("positive_segments") or raw.get("negative_template_source") else []
            if preset: mechanisms.append("Preset")
            if selection_id!=canonical_base.get("image_model_selection_id"): mechanisms.append("Model")
            caps=ImageStructuredCapabilities.model_validate(selection.get("structured_capabilities",{}))
            for ref in binding.references:
                meta=await self.runs.resolve_asset_metadata(scope,ref.asset_id)
                if field(meta,"checksum")!=ref.checksum:
                    raise StyleError("style_reference_changed","Style Referenceのchecksumが一致しません。",409)
                reference_pins.append(ref.model_dump(mode="json"))
                if ref.asset_id in semantic["input_asset_ids"] or ref.asset_id in [x.get("asset_id") for x in semantic.get("image_semantics",{}).get("vibes",[])]:
                    raise StyleError("style_reference_conflict","共通参照とStyle Referenceが重複しています。")
                if ref.role=="vibe":
                    if not caps.vibe_transfer:
                        raise StyleError("style_vibe_unsupported","選択ModelはVibeに対応していません。")
                    semantic.setdefault("image_semantics",{}).setdefault("vibes",[]).append({k:v for k,v in ref.model_dump().items() if k in {"asset_id","strength","information_extracted"}})
                else:
                    roles=selection.get("supported_attachment_roles",[])
                    if "style" not in roles:
                        raise StyleError("style_reference_unsupported","選択ModelはStyle Referenceの役割を公開していません。")
                    semantic.setdefault("attachment_roles",{})[ref.asset_id]="style"
                semantic["input_asset_ids"].append(ref.asset_id)
                mechanisms.append("Reference")
            # Preview validates paid capability but never performs inference.
            semantic["accept_metered_generation"]=True
            semantic["seed"]=seeds[0]
            prepared=await self.prepare_callback(ImageGenerationSemanticRequest.model_validate(semantic),scope,allow_empty_prompt=False)
            prepared=synchronize_prompt(dict(prepared),semantic["prompt"],semantic["negative_prompt"])
            prepared=set_image_seed(prepared,seeds[0])
            for image_seed in seeds: assert_seed_supported(prepared,image_seed)
            assert_common_geometry(canonical_base, prepared)
            common_plan=deepcopy(source.get("compiled_plan_json",{}))
            if not common_plan:
                raise StyleError("style_source_unavailable","typed compiled planがありません。",409)
            # The base program remains pinned; overlay provenance is explicit
            # in common_execution, not a fabricated revision of that program.
            common_plan["common_prompt"]=join(common_plan.get("common_prompt",""),style_plan.common_prompt)
            common_plan["common_negative_prompt"]=join(common_plan.get("common_negative_prompt",""),style_plan.common_negative_prompt)
            common_plan["flat_positive_prompt"]=join(common_plan["common_prompt"],*common_plan.get("slot_prompts",[]))
            common_plan["flat_negative_prompt"]=join(common_plan["common_negative_prompt"],*common_plan.get("slot_negative_prompts",[]))
            common_plan.setdefault("members",[]).extend([m.model_dump(mode="json") for m in style_plan.members])
            common_plan["renderer_target"]=target
            common_plan["renderer_version"]=style_plan.renderer_version
            if common_plan.get("structured"):
                common_plan["structured"]["renderer_target"]=target
                common_plan["structured"]["renderer_version"]=style_plan.renderer_version
                common_plan["structured"]["slots"]=[rerender(mapping(s),target,style_plan.renderer_version) for s in common_plan["structured"].get("slots",[])]
                common_plan["slot_prompts"]=[section_prompt(s,"positive") for s in common_plan["structured"]["slots"]]
                common_plan["slot_negative_prompts"]=[section_prompt(s,"negative") for s in common_plan["structured"]["slots"]]
            if common_plan.get("structured") and style_plan.structured:
                common=common_plan["structured"]["common"]
                common.setdefault("positive_atoms",[]).extend([a.model_dump(mode="json") for a in style_plan.structured.common.positive_atoms])
                common.setdefault("negative_atoms",[]).extend([a.model_dump(mode="json") for a in style_plan.structured.common.negative_atoms])
                common_plan["structured"]["common"]=rerender(common,target,style_plan.renderer_version)
            if common_plan.get("structured"):
                cs=common_plan["structured"]["common"]
                common_plan["common_prompt"]=section_prompt(cs,"positive")
                common_plan["common_negative_prompt"]=section_prompt(cs,"negative")
            common_plan["flat_positive_prompt"]=join(common_plan.get("common_prompt",""),*common_plan.get("slot_prompts",[]))
            common_plan["flat_negative_prompt"]=join(common_plan.get("common_negative_prompt",""),*common_plan.get("slot_negative_prompts",[]))
            pins={x["namespace_path"]:x for x in common_plan.get("pinned_fragment_revisions",[])}
            for fragment in style_plan.pinned_fragment_revisions:
                value=fragment.model_dump(mode="json")
                if value["namespace_path"] in pins and pins[value["namespace_path"]].get("component_revision_id") != value["component_revision_id"]:
                    raise StyleError("style_fragment_revision_conflict","共通条件とStyleが同じFragmentの異なるRevisionを参照しています。新しい比較を作成してください。",409)
                pins[value["namespace_path"]]=value
            common_plan["pinned_fragment_revisions"]=list(pins.values())
            common_plan.setdefault("common_execution",{})["style_comparison"]={
                "comparison_id":comparison_id,"fixed_snapshot_checksum":fixed["checksum"],
                "style_revision_id":pin.component_revision_id,"style_compiler_checksum":style_plan.plan_checksum,
            }
            common_plan["plan_checksum"]=digest({k:v for k,v in common_plan.items() if k!="plan_checksum"})
            generated=_plan_combinations([common_plan],ImageGenerationSemanticRequest.model_validate(public),{pin.component_revision_id},master_seed=seed)[0]
            generated["ordinal"]=index
            generated["positive_prompt"],generated["negative_prompt"]=semantic["prompt"],semantic["negative_prompt"]
            generated.setdefault("compiled_plan_json",{}).setdefault("common_execution",{})["style_comparison"]=common_plan["common_execution"]["style_comparison"]
            for member in generated["members"]:
                if member.get("component_revision_id")==pin.component_revision_id:
                    member["label"]=revision.label
            combinations.append(generated)
            variants.append({"semantic_request":semantic,"canonical_request":prepared,"reference_pins":reference_pins,
                "style_label":revision.label,"style_component_id":pin.component_id,"style_revision_id":pin.component_revision_id,
                "style_checksum":revision.checksum,"style_index":index,"model_selection_id":selection_id,
                "model_label":str(selection.get("label") or selection.get("model_label") or "Catalog Model"),
                "mechanisms":list(dict.fromkeys(mechanisms)),"positive_prompt":semantic["prompt"],"negative_prompt":semantic["negative_prompt"],
                "requires_metered_confirmation":bool(selection.get("requires_metered_confirmation") or prepared.get("accept_metered_generation")),
                "style_binding_snapshot":binding.model_dump(mode="json"),"style_compiled_snapshot":style_plan.model_dump(mode="json")})
        data={"schema_version":"2.0","program_revision_id":program_id,"prompt_schema_revision_id":schema_id,
            "sample_count":len(combinations),"master_seed":int(field(preview,"master_seed",0)),
            "stage_overrides":[],"context_labels":[],"scoring":{},"image_request":public,
            "parent_preview_id":request.source_preview_id,"source_combination_id":request.source_combination_id,
            "idempotency_key":identity("style-preview",comparison_id),"combinations":combinations,
            "program_checksum":field(program,"checksum"),"prompt_schema_checksum":schema.checksum}
        saved=await self.variation.save_preview(scope,data,public_image_request=public,canonical_image_request=canonical_base,max_prompt_length=32000)
        saved_id=field(saved,"preview_id",field(saved,"id"))
        saved=await self.variation.get_preview(scope,saved_id)
        saved_combinations=sorted([mapping(c) for c in field(saved,"combinations",[])],key=lambda c:c["ordinal"])
        if len(saved_combinations)!=len(variants):
            raise StyleError("style_preview_invalid","保存したStyleの件数が一致しません。",503)
        cells=[]
        for seed_index,image_seed in enumerate(seeds):
            for style_index,(variant,combination) in enumerate(zip(variants,saved_combinations,strict=True)):
                cell=deepcopy(variant)
                cid=combination["combination_id"]
                cell.update({"cell_id":identity("vscel",comparison_id,variant["style_revision_id"],str(image_seed)),
                    "ordinal":len(cells),"seed_index":seed_index,"image_seed":str(image_seed),"combination_id":cid})
                cell["canonical_request"]=set_image_seed(cell["canonical_request"],image_seed)
                cell["semantic_request"]["seed"]=image_seed
                members=[]
                for m in combination.get("members",[]):
                    members.append({"stage_id":m["stage_id"],"role_id":m["role_id"],"slot_index":m.get("slot_index"),
                        "component_id":m["component_id"],"component_revision_id":m["component_revision_id"],
                        "component_checksum":m.get("component_checksum") or m.get("checksum"),
                        "namespace_path":m["namespace_path"],"label":m.get("label") or m["namespace_path"],"selection_mode":"fixed","score":{}})
                cell["variation_lineage"]={"schema_version":"2.0","preview_id":saved_id,"combination_id":cid,
                    "parent_preview_id":request.source_preview_id,"source_combination_id":request.source_combination_id,
                    "program_id":field(program,"prompt_program_id"),"program_revision_id":program_id,"program_checksum":field(program,"checksum"),
                    "prompt_schema_id":schema.prompt_schema_id,"prompt_schema_revision_id":schema_id,"prompt_schema_checksum":schema.checksum,
                    "compiler_version":"prompt-program-v2","master_seed":data["master_seed"],"sample_seed":combination["sample_seed"],
                    "combination_checksum":combination["combination_checksum"],"compiled_plan_checksum":combination.get("compiled_plan_checksum"),
                    "trace_checksum":_trace_checksum(combination),"ordinal":style_index,"party_size":combination["party_size"],
                    "members":members,"pinned_fragments":[{k:v for k,v in mapping(x).items() if k in {"namespace_path","component_id","component_revision_id","checksum"}} for x in combination.get("compiled_plan_json",{}).get("pinned_fragment_revisions",[])],
                    "renderer_target":variant["style_compiled_snapshot"].get("renderer_target","plain"),
                    "renderer_version":variant["style_compiled_snapshot"].get("renderer_version","typed-prompt-v1"),
                    "structured_prompt":deepcopy(combination.get("compiled_plan_json",{}).get("structured",{}))}
                cells.append(cell)
        plan={"comparison_id":comparison_id,"source_preview_id":request.source_preview_id,"source_combination_id":request.source_combination_id,
            "derived_preview_id":saved_id,"fixed_snapshot":fixed,"fixed_snapshot_checksum":fixed["checksum"],
            "comparison_mode":request.comparison_mode,"preservation":request.preservation,"image_seeds":[str(s) for s in seeds],
            "cells":cells,"created_at":now(),"warnings":["同一Seedは構図やidentityの完全一致を保証しません。", "Styleの自由記述に含まれる内容指定は自動削除しません。"]}
        if len(canonical(plan).encode("utf-8"))>16*1024*1024:
            raise StyleError("style_plan_too_large","比較Snapshotが16 MiBを超えています。対象を減らしてください。")
        return plan
