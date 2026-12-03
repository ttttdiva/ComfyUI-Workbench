"""追加Anima profileのmock inventory/graph/永続化契約。実GPU検証ではない。"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from generation_studio.comfy import ComfyCapabilities, FakeComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.image_catalog import (
    ImageCatalogRegistry,
    body_repair_anima_selection_id,
    deterministic_image_id,
)
from generation_studio.image_profile_rules import (
    ANIMA_MODEL_PROFILES,
    anima_profile_for_checkpoint,
    lavender_author_recommendation_metadata,
)
from generation_studio.image_workflows import (
    ANIMA_RUNTIME_BINDINGS,
    BUILTIN_ANIMA_WORKFLOW_DEFINITION_ID,
    BUILTIN_LAVENDER_WORKFLOW_DEFINITION_ID,
    LAVENDER_RUNTIME_BINDINGS,
    ImageWorkflowBindingError,
    bind_anima_image_graph,
    build_anima_image_graph,
    build_lavender_image_graph,
    ensure_builtin_image_workflows,
)
from generation_studio.preset import InMemoryPresetStore
from generation_studio.queue import InMemoryRunQueue
from generation_studio.security import FakeScopeResolver
from generation_studio.storage import CasStorage
from generation_studio.variation_program import (
    GenericComponentMetadata,
    PromptComponentKind,
    PromptComponentRevision,
)
from generation_studio.workflow import WorkflowRegistry

from apps.api.main import build_core_image_execution_binding, create_app
from apps.worker.runner import StudioWorker, WorkerConfig

CAT, BF16, FP8, NYA = ANIMA_MODEL_PROFILES[:4]
PPP = next(profile for profile in ANIMA_MODEL_PROFILES if profile.family_key == 'anima-ppp')


def capabilities(*, names=None, missing_nodes=(), checkpoint_names=()):
    graph = build_lavender_image_graph()
    inputs = {node['class_type']: tuple(node['inputs']) for node in graph.values()}
    enums = {
        'UNETLoader': {'unet_name': tuple(names if names is not None else (p.filename for p in ANIMA_MODEL_PROFILES))},
        'CLIPLoader': {'clip_name': ('qwen_3_06b_base.safetensors',)},
        'VAELoader': {'vae_name': ('qwen_image_vae.safetensors',)},
        'KSampler': {'sampler_name': ('er_sde', 'euler', 'euler_ancestral', 'dpmpp_2m_sde_gpu'), 'scheduler': ('simple', 'normal', 'sgm_uniform')},
        'DanbooruCaptionJSON': {'preference_level': ('normal', 'high', 'very_high', 'best')},
        'CheckpointLoaderSimple': {'ckpt_name': checkpoint_names},
    }
    nodes = tuple(node for node in inputs if node not in missing_nodes)
    if checkpoint_names:
        nodes += ('CheckpointLoaderSimple',)
    return ComfyCapabilities('fixture', 'f' * 64, nodes, available=True, node_inputs=inputs, node_input_enums=enums)


def resolve(profile=BF16, caps=None, settings=None):
    caps = caps or capabilities()
    registry = ImageCatalogRegistry(capabilities=caps)
    public = next(x for x in registry.snapshot().selections if x.label == profile.label)
    return registry, public, registry.resolve({'image_model_selection_id': public.image_model_selection_id, 'generation_settings': settings or {}})


def scope():
    return ScopeContext(principal_id=opaque_id('prn'), session_id=opaque_id('ses'), workspace_id=opaque_id('wsp'), project_id=opaque_id('prj'), role=MembershipRole.OWNER)


class Adapter(FakeComfyAdapter):
    async def capabilities(self):
        return capabilities()


class FragmentStore:
    def __init__(self, current_scope):
        self.revision = PromptComponentRevision(
            component_revision_id='vpcr_anima_negative', component_id='vpc_anima_negative',
            workspace_id=current_scope.workspace_id, project_id=current_scope.project_id, revision=1, label='Negative fragment',
            template_source='', default_category='positive', negative_template_source='fragment negative',
            component_kind=PromptComponentKind.FRAGMENT, namespace_path='snippets/anima',
            metadata=GenericComponentMetadata(mode='literal'),
        )
        self.component = SimpleNamespace(
            component_id='vpc_anima_negative', workspace_id=current_scope.workspace_id, project_id=current_scope.project_id,
            component_kind='fragment', status='active', namespace_path='snippets/anima',
            latest_revision=self.revision, revisions=(self.revision,),
        )

    def list_components(self, *_args, **_kwargs):
        return (self.component,)

    def get_component(self, *_args, **_kwargs):
        return self.component

    def get_component_revision(self, *_args, **_kwargs):
        return self.revision


def test_old_cat_tower_identity_graph_stays_separate_from_new_body_repair():
    _, public, selected = resolve(CAT)
    assert public.image_model_selection_id != body_repair_anima_selection_id()
    assert public.image_model_selection_id == deterministic_image_id('ims', 'comfyui-local:anima-cat-tower:animaCatTower_v01.safetensors')
    assert selected.workflow_binding == {'workflow': 'builtin_anima'}
    graph = bind_anima_image_graph(build_anima_image_graph(), selection=selected, capabilities=capabilities())
    assert len(graph) == 9
    assert graph['7']['inputs']['model'] == ['1', 0]
    assert graph['7']['inputs']['steps'] == 30
    assert graph['7']['inputs']['sampler_name'] == 'er_sde'
    assert public.defaults['width'] == 1536
    assert {c.control_id for c in public.controls} >= {'reference_mode', 'reference_patch_id'}


@pytest.mark.parametrize('profile', ANIMA_MODEL_PROFILES)
def test_each_profile_has_matching_control_and_resolution_defaults(profile):
    _, public, selected = resolve(profile)
    for control in public.controls:
        if control.control_id in public.defaults:
            assert control.default == public.defaults[control.control_id]
    assert dict(selected.settings) == dict(public.defaults)
    assert public.available
    controls = {control.control_id: control for control in public.controls}
    assert 'anima_ref_adapter_v2' in {option.option_id for option in controls['reference_mode'].options}
    for control_id, default, minimum, maximum in (
        ('reference_v2_strength', 1.0, 0, 2),
        ('reference_v2_guidance', 4.5, 0, 20),
        ('reference_v2_end', 1.0, 0, 1),
    ):
        control = controls[control_id]
        assert (control.default, control.minimum, control.maximum) == (default, minimum, maximum)
    correction = controls['reference_v2_correction']
    assert correction.default == 'apg'
    assert {option.option_id for option in correction.options} == {'apg', 'rescale', 'none'}

    # 対応未検証の profile でも公開し、必要 node 不在時は実行時に拒否する。
    if not profile.reference_supported and not profile.kawai_inpaint_supported:
        assert public.max_input_assets == public.max_reference_assets == 0
        graph = build_lavender_image_graph() if profile.workflow == 'builtin_anima_lavender' else build_anima_image_graph()
        with pytest.raises(ImageWorkflowBindingError, match='anima_reference_node_missing') as error:
            bind_anima_image_graph(graph, selection=selected, capabilities=capabilities(),
                                   settings={'reference_mode': 'anima_ref_adapter_v2'}, reference_image_name='fixture.png')
        assert error.value.code == 'unsupported_reference_mode'


@pytest.mark.parametrize('profile', (BF16, FP8, NYA))
@pytest.mark.parametrize('prefix', ('anime/', 'anime\\'))
def test_exact_relative_enum_preserved_and_not_misclassified_sdxl(profile, prefix):
    name = prefix + profile.filename
    caps = capabilities(names=(CAT.filename, name), checkpoint_names=(name, 'legitimate-sdxl.safetensors'))
    registry, public, selected = resolve(profile, caps)
    assert selected.provider_model_id == name
    assert sum(e.provider_model_id == name for e in registry._entries) == 1
    assert registry.resolve(public.image_model_selection_id).provider_model_id == name
    assert anima_profile_for_checkpoint('D:\\models\\' + profile.filename) is None
    assert anima_profile_for_checkpoint('../' + profile.filename) is None
    assert anima_profile_for_checkpoint(profile.filename + '.backup') is None


def test_missing_precision_and_duplicate_inventory_are_model_specific():
    caps = capabilities(names=(CAT.filename, BF16.filename, 'other/' + BF16.filename, NYA.filename))
    registry = ImageCatalogRegistry(capabilities=caps)
    entries = {x.label: x for x in registry.snapshot().selections}
    assert entries[CAT.label].available and entries[NYA.label].available
    assert not entries[FP8.label].available
    assert any(i.code == 'model_missing' for i in entries[FP8.label].issues)
    assert not entries[BF16.label].available
    assert entries[BF16.label].issues[0].code == 'workflow_unavailable'
    with pytest.raises(ValueError, match='workflow_unavailable'):
        registry.resolve(entries[BF16.label].image_model_selection_id)


@pytest.mark.parametrize('missing', ('CFGZeroStar',))
def test_missing_official_node_does_not_disable_cat_tower_or_nya(missing):
    registry = ImageCatalogRegistry(capabilities=capabilities(missing_nodes=(missing,)))
    entries = {x.label: x for x in registry.snapshot().selections}
    assert entries[CAT.label].available and entries[NYA.label].available
    for profile in (BF16, FP8):
        assert not entries[profile.label].available
        assert entries[profile.label].issues[0].code == 'required_node_missing'


def test_lavender_stale_node_contract_is_not_advertised_ready():
    caps = replace(capabilities(), node_inputs={'CFGZeroStar': ('unexpected',)})
    entries = {x.label: x for x in ImageCatalogRegistry(capabilities=caps).snapshot().selections}
    assert not entries[BF16.label].available
    assert entries[BF16.label].issues[0].code == 'workflow_unavailable'
    assert entries[CAT.label].available


@pytest.mark.parametrize('profile', (BF16, FP8))
def test_lavender_official_graph_defaults_with_raw_partial_settings(profile):
    # catalogを経由しない部分settingでもCat Towerへ戻らない。
    selection = {'executor_kind': 'comfy', 'model_id': 'imd_fixture', 'provider_model_id': profile.filename, 'settings': {}}
    graph = bind_anima_image_graph(build_lavender_image_graph(), selection=selection, capabilities=capabilities(), settings={'positive_prompt': '静かな庭の自然文'})
    assert graph['7']['inputs']['model'] == ['10', 0]
    assert graph['10'] == {'class_type': 'CFGZeroStar', 'inputs': {'model': ['1', 0]}}
    assert graph['11']['inputs']['image_description'] == '静かな庭の自然文'
    assert graph['11']['inputs']['artist'] == graph['11']['inputs']['character'] == ''
    assert graph['4']['inputs']['text'] == ['11', 0]
    assert graph['5']['inputs']['text'] == ''
    assert (graph['6']['inputs']['width'], graph['6']['inputs']['height'], graph['6']['inputs']['batch_size']) == (1280, 1280, 1)
    assert (graph['7']['inputs']['steps'], graph['7']['inputs']['sampler_name'], graph['7']['inputs']['scheduler'], graph['7']['inputs']['cfg']) == (25, 'euler', 'simple', 4)
    assert not any(n['class_type'] in {'DanbooruPromptExtend', 'PreviewAny'} for n in graph.values())


def test_explicit_settings_override_defaults_and_legacy_graph_cannot_bind_lavender():
    _, _, selected = resolve(BF16, settings={'steps': 17, 'sampler_name': 'er_sde', 'negative_prompt': 'keep this'})
    graph = bind_anima_image_graph(build_lavender_image_graph(), selection=selected, capabilities=capabilities(), settings={'width': 1024})
    assert graph['7']['inputs']['steps'] == 17 and graph['7']['inputs']['sampler_name'] == 'er_sde'
    assert graph['5']['inputs']['text'] == 'keep this' and graph['6']['inputs']['width'] == 1024
    with pytest.raises(ImageWorkflowBindingError, match='workflow revision'):
        bind_anima_image_graph(build_anima_image_graph(), selection=selected, capabilities=capabilities())
    with pytest.raises(ImageWorkflowBindingError, match='runtime bindings'):
        bind_anima_image_graph(build_lavender_image_graph(), selection=selected, capabilities=capabilities(), runtime_bindings=ANIMA_RUNTIME_BINDINGS)


@pytest.mark.parametrize('profile', (BF16, FP8, NYA))
def test_unverified_reference_modes_fail_closed_per_profile(profile):
    _, _, selected = resolve(profile)
    graph = build_lavender_image_graph() if profile in (BF16, FP8) else build_anima_image_graph()
    with pytest.raises(ImageWorkflowBindingError) as error:
        bind_anima_image_graph(graph, selection=selected, capabilities=capabilities(), reference_image_name='fixture.png')
    assert error.value.code == 'unsupported_reference_mode'


@pytest.mark.parametrize('class_name,input_name', (('UNETLoader', 'unet_name'), ('CLIPLoader', 'clip_name'), ('VAELoader', 'vae_name')))
def test_worker_checks_fresh_inventory_without_model_fallback(class_name, input_name):
    caps = capabilities()
    _, _, selected = resolve(BF16, caps)
    stale = replace(caps, node_input_enums={**caps.node_input_enums, class_name: {input_name: ()}})
    with pytest.raises(ImageWorkflowBindingError) as error:
        bind_anima_image_graph(build_lavender_image_graph(), selection=selected, capabilities=stale)
    assert error.value.code == 'model_missing'


def test_nya_publisher_hash_and_author_preset_are_recorded():
    assert NYA.publisher_sha256 == NYA.local_sha256 == '93fac132463e00eca6c5308478a4654b173a4299ee2f5cc7da2223ed061b09ae'
    assert NYA.local_sha256 == '93fac132463e00eca6c5308478a4654b173a4299ee2f5cc7da2223ed061b09ae'
    assert NYA.defaults == {
        'width': 1536, 'height': 1280, 'steps': 30, 'cfg': 5.5,
        'sampler_name': 'dpmpp_2m_sde_gpu', 'scheduler': 'sgm_uniform',
        'denoise': 1.0, 'negative_prompt': (
            'score_1, score_2, score_3, worst quality, low quality, blurry, lowres, '
            'extra fingers, bad feets, bad eyes, logo, noisy, watermark, signature'
        ), 'seed': 0,
    }
    assert 'author sampling' in NYA.label and 'app resolution' in NYA.label


def test_lavender_author_recommendation_pin_matches_only_known_profiles():
    expected_source = (
        'https://huggingface.co/Johnny-Z/Anima-Light-Lavender/'
        'blob/28bffb64500395361020adc25d056a55ed1f48cc/README.md'
    )
    expected_settings = {
        'sampler_name': 'euler',
        'scheduler': 'simple',
        'steps': 25,
        'cfg': 4.0,
    }
    expected_selection_ids = {
        BF16.filename: 'ims_8fd6a065bede5adead3bbea0759ec6b3',
        FP8.filename: 'ims_ae0879fafae5bf0c3b5c819811e46baa',
    }
    expected_hashes = {
        BF16.filename: '2bc7a1d7d3e2a5484d06d720a0845e72d346e664ae6b6d3ccce9e74f95331a55',
        FP8.filename: 'ce743ff0fac155ab9872134bcb4aab8686e74cd756748ecf0a46f59f0b08d3a7',
    }
    for profile in (BF16, FP8):
        metadata = lavender_author_recommendation_metadata(
            profile.filename,
            selection_id=expected_selection_ids[profile.filename],
        )
        assert metadata == {
            'source_ref': expected_source,
            'revision': '28bffb64500395361020adc25d056a55ed1f48cc',
            'settings': expected_settings,
        }
        assert profile.publisher_sha256 == expected_hashes[profile.filename]
    assert lavender_author_recommendation_metadata(
        'animaCatTower_v01.safetensors',
        selection_id='ims_8fd6a065bede5adead3bbea0759ec6b3',
    ) is None
    assert lavender_author_recommendation_metadata(
        'nested/anima-light-lavender.safetensors',
        selection_id='ims_other_resource_01',
    ) is None


def test_ppp_profile_uses_published_identity_and_public_example_preset():
    assert PPP.publisher_sha256 == '3168385ae92a6b08126635d6afa9a78b8f97f6260a795e737659c1a9c49d90a1'
    assert PPP.local_sha256 is None and not PPP.compatibility_verified
    assert PPP.defaults == {
        'width': 1024, 'height': 1472, 'steps': 30, 'cfg': 5.0,
        'sampler_name': 'euler', 'scheduler': 'normal', 'denoise': 1.0,
        'negative_prompt': '', 'seed': 0,
    }
    assert PPP.workflow == 'builtin_anima'


def test_nya_and_ppp_sampling_defaults_fail_closed_when_live_enum_is_missing():
    caps = capabilities()
    enums = dict(caps.node_input_enums)
    enums['KSampler'] = {
        'sampler_name': ('er_sde', 'euler'),
        'scheduler': ('simple', 'normal', 'sgm_uniform'),
    }
    refreshed = ImageCatalogRegistry(capabilities=replace(caps, node_input_enums=enums)).snapshot()
    entries = {item.label: item for item in refreshed.selections}
    assert not entries[NYA.label].available
    assert any(issue.code == 'workflow_unavailable' for issue in entries[NYA.label].issues)
    assert entries[PPP.label].available


def test_nya_scheduler_default_fails_closed_when_live_enum_is_missing():
    caps = capabilities()
    enums = dict(caps.node_input_enums)
    enums['KSampler'] = {
        'sampler_name': ('er_sde', 'euler', 'dpmpp_2m_sde_gpu'),
        'scheduler': ('simple', 'normal'),
    }
    entries = {
        item.label: item
        for item in ImageCatalogRegistry(capabilities=replace(caps, node_input_enums=enums)).snapshot().selections
    }
    assert not entries[NYA.label].available
    assert any(issue.code == 'workflow_unavailable' for issue in entries[NYA.label].issues)


def test_nya_partial_ksampler_schema_fails_closed_when_scheduler_key_is_absent():
    caps = capabilities()
    enums = dict(caps.node_input_enums)
    enums['KSampler'] = {'sampler_name': ('er_sde', 'euler', 'dpmpp_2m_sde_gpu')}
    entries = {
        item.label: item
        for item in ImageCatalogRegistry(capabilities=replace(caps, node_input_enums=enums)).snapshot().selections
    }
    assert not entries[NYA.label].available
    assert any(issue.code == 'workflow_unavailable' for issue in entries[NYA.label].issues)


def test_ppp_disables_lora_picker_and_rejects_explicit_lora_binding():
    _, public, selected = resolve(PPP)
    assert public.lora_options == () and public.max_loras == 0
    with pytest.raises(ImageWorkflowBindingError, match='remapping'):
        bind_anima_image_graph(
            build_anima_image_graph(),
            selection=selected,
            capabilities=capabilities(),
            settings={'lora_1_id': 'unmapped-ppp-lora'},
        )


def test_original_cat_tower_identity_and_body_repair_defaults_stay_distinct_from_plus():
    assert CAT.publisher_sha256 == 'f6dd341c93f1283885d7e4e529b1175a8e58f267e86326ab6f1e5851d4ed65df'
    assert CAT.defaults['sampler_name'] == 'er_sde'
    assert CAT.defaults['width'] == 1536 and CAT.defaults['height'] == 1280


@pytest.mark.asyncio
async def test_workflow_versions_are_separate_and_render_profiles_reject_wrong_revision():
    registry = WorkflowRegistry()
    records = {}
    for profile in (CAT, BF16, NYA):
        _, _, selected = resolve(profile)
        record = await ensure_builtin_image_workflows(registry, family_id=profile.workflow)
        records[profile.filename] = record
        payload = {'workflow_definition_id': record.definition_id, 'workflow_version_id': record.version_id,
                   'workflow_definition_hash': record.definition_hash, 'compiled_graph_hash': record.compiled_graph_hash,
                   'compiler_version': record.compiler_version, 'compiled_graph': record.compiled_graph,
                   'name': record.definition.name}
        binding = build_core_image_execution_binding(selected.model_dump(), payload)
        assert binding.image_selection.settings['steps'] == profile.defaults['steps']
    assert records[CAT.filename].definition_id == BUILTIN_ANIMA_WORKFLOW_DEFINITION_ID
    assert records[NYA.filename] == records[CAT.filename]
    assert records[BF16.filename].definition_id == BUILTIN_LAVENDER_WORKFLOW_DEFINITION_ID
    _, _, lavender = resolve(BF16)
    cat = records[CAT.filename]
    with pytest.raises(HTTPException):
        build_core_image_execution_binding(lavender.model_dump(), {'definition_id': cat.definition_id, 'name': cat.definition.name, 'compiled_graph': cat.compiled_graph})


@pytest.mark.parametrize('extra, expected_steps', (({}, 25), ({'generation_settings': {'steps': 19}, 'width': 1024, 'height': 1280, 'size_preset_id': 'custom', 'seed': 7, 'negative_prompt': 'retain'}, 19)))
def test_api_omitted_settings_pin_run_and_manifest(tmp_path, extra, expected_steps):
    current_scope = scope()
    queue = InMemoryRunQueue()
    adapter = Adapter()
    app = create_app(queue=queue, scope=current_scope, auth_resolver=FakeScopeResolver(current_scope), adapter=adapter)
    with TestClient(app) as client:
        catalog = client.get('/api/v1/image-generation/catalog')
        assert catalog.status_code == 200
        selected = next(x for x in catalog.json()['selections'] if x['label'] == BF16.label)
        response = client.post('/api/v1/image-generations', json={
            'image_model_selection_id': selected['image_model_selection_id'], 'prompt': 'a garden',
            'idempotency_key': 'lavender-omitted-settings', **extra,
        })
        assert response.status_code == 202, response.text
        run = queue._runs[response.json()['run_id']]
    settings = run.request_json['generation_settings']
    assert settings['steps'] == expected_steps and settings['sampler_name'] == 'euler'
    assert settings['width'] == extra.get('width', 1280)
    assert settings['height'] == 1280
    assert settings == run.request_json['image_selection']['settings']
    assert run.request_json['workflow_definition_id'] == BUILTIN_LAVENDER_WORKFLOW_DEFINITION_ID
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), current_scope.model_copy(update={'role': MembershipRole.WORKER}), WorkerConfig('lavender-manifest-fixture'))
    manifest = worker._manifest(run)
    assert manifest.image_selection.settings == settings
    assert manifest.image_selection.settings['width'] == settings['width']
    assert run.request_json['width'] == settings['width'] and run.request_json['height'] == 1280
    assert manifest.image_selection.settings['negative_prompt'] == extra.get('negative_prompt', '')
    assert manifest.seed == settings['seed'] == extra.get('seed', 0)


@pytest.mark.asyncio
async def test_sequence_canonical_enricher_keeps_explicit_scene_seed_negative_and_all_snapshots(tmp_path):
    from generation_studio.scenario import SceneRunRequest, resolve_image_selection
    from generation_studio.sequence_postgres import PostgresSequenceService

    from apps.worker.runner import _image_settings

    current_scope = scope()
    queue = InMemoryRunQueue()
    adapter = Adapter()
    # DBを呼ばず、本番Sequence enricherとqueue境界をin-memory Run storeで検証する。
    sequence_store = PostgresSequenceService(lambda: None, run_store=queue)
    sequence_store._scope = current_scope
    create_app(queue=queue, scope=current_scope, adapter=adapter, sequence_store=sequence_store)
    _, _, resolved = resolve(BF16)
    selected = resolve_image_selection(resolved.image_model_selection_id, resolved_selection=resolved)
    request = SceneRunRequest(
        run_id=opaque_id('run'), scenario_id=opaque_id('scn'), scene_id=opaque_id('sce'),
        scene_ordinal=1, image_model_selection_id=selected.image_model_selection_id,
        selection=selected, executor_kind='comfy', provider_model_id=BF16.filename,
        prompt='scene garden', negative_prompt='avoid blur', seed=77,
        generation_settings={'steps': 33}, idempotency_key='sequence-lavender-canonical',
    )
    result = await sequence_store._queue_existing_run(request)
    run = queue._runs[result['run_id']]
    for alias in ('image_selection', 'semantic_image_selection', 'selection'):
        settings = run.request_json[alias]['settings']
        assert settings['seed'] == 77 and settings['negative_prompt'] == 'avoid blur'
        assert settings['steps'] == 33 and settings['sampler_name'] == 'euler'
    assert _image_settings(run.request_json)['seed'] == 77
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), current_scope.model_copy(update={'role': MembershipRole.WORKER}), WorkerConfig('lavender-sequence-fixture'))
    bound = await worker._bind_image_graph(build_lavender_image_graph(), run.request_json, runtime_bindings=LAVENDER_RUNTIME_BINDINGS)
    assert bound['7']['inputs']['seed'] == 77 and bound['7']['inputs']['steps'] == 33
    assert bound['5']['inputs']['text'] == 'avoid blur'
    assert bound['11']['inputs']['image_description'] == 'scene garden'
    manifest = worker._manifest(run)
    assert manifest.image_selection.settings['seed'] == manifest.seed == 77
    assert manifest.image_selection.settings['negative_prompt'] == 'avoid blur'
    assert request.selection.settings['seed'] == 0  # 入力snapshotは不変


@pytest.mark.asyncio
async def test_worker_and_api_sequence_prepare_match_for_local_anima(tmp_path):
    """同じlocal inventoryとSequence入力で両経路の実行payloadを比較する。"""
    from apps.worker.main import build_storyboard_automation_coordinator
    from generation_studio.scenario import SceneRunRequest, resolve_image_selection
    from generation_studio.sequence_postgres import PostgresSequenceService

    current_scope = scope()
    adapter = Adapter()
    api_queue, worker_queue = InMemoryRunQueue(), InMemoryRunQueue()
    api_sequence = PostgresSequenceService(lambda: None, run_store=api_queue)
    api_sequence._scope = current_scope
    app = create_app(queue=api_queue, scope=current_scope, adapter=adapter, sequence_store=api_sequence)
    _, public, resolved = resolve(BF16)
    selected = resolve_image_selection(public.image_model_selection_id, resolved_selection=resolved)
    _, worker_sequence = build_storyboard_automation_coordinator(
        factory=lambda: None, scope=current_scope, run_store=worker_queue,
        core_store=app.state.studio.core_store, prompt_store=app.state.studio.llm_store,
        storage=CasStorage(tmp_path), moss_caption_service=None, adapter=adapter,
        workflow_registry=app.state.studio.workflow_registry,
        preset_store=app.state.studio.preset_store,
    )
    api_selection = await api_sequence.selection_resolver_async(public.image_model_selection_id)
    worker_selection = await worker_sequence.selection_resolver_async(public.image_model_selection_id)
    # recommendation_catalog は各経路のlive catalog（registry実体を含む）なので、
    # 同じselection IDを指すことだけ確かめ、それ以外の投影が一致することを比べる。
    for selection in (worker_selection, api_selection):
        catalog = selection.pop('recommendation_catalog')
        assert any(entry.get('image_model_selection_id') == public.image_model_selection_id for entry in catalog.get('selections', ()))
    assert worker_selection == api_selection
    assert worker_selection['base_model_label'] == 'Anima' and worker_selection['recommendation'] is not None
    request = SceneRunRequest(
        run_id=opaque_id('run'), scenario_id=opaque_id('scn'), scene_id=opaque_id('sce'),
        scene_ordinal=1, image_model_selection_id=selected.image_model_selection_id,
        selection=selected, executor_kind='comfy', provider_model_id=BF16.filename,
        prompt='scene garden', negative_prompt='avoid blur', seed=77,
        generation_settings={'steps': 33}, idempotency_key='sequence-local-parity',
    )
    api_payload = await api_sequence.run_request_enricher(request, current_scope)
    worker_payload = await worker_sequence.run_request_enricher(request, current_scope)
    assert worker_payload == api_payload


@pytest.mark.parametrize(
    'profile, sampler, scheduler, cfg, negative',
    (
        (CAT, 'er_sde', 'simple', 4.0, ''),
        (NYA, 'dpmpp_2m_sde_gpu', 'sgm_uniform', 5.5, (
            'score_1, score_2, score_3, worst quality, low quality, blurry, lowres, '
            'extra fingers, bad feets, bad eyes, logo, noisy, watermark, signature'
        )),
        (PPP, 'euler', 'normal', 5.0, ''),
    ),
)
def test_generic_anima_api_pins_all_implicit_sampling_values(profile, sampler, scheduler, cfg, negative):
    current_scope = scope()
    queue = InMemoryRunQueue()
    app = create_app(queue=queue, scope=current_scope, adapter=Adapter())
    _, public, _ = resolve(profile)
    with TestClient(app) as client:
        response = client.post('/api/v1/image-generations', json={
            'image_model_selection_id': public.image_model_selection_id,
            'prompt': 'a quiet garden', 'idempotency_key': 'generic-anima-defaults',
        })
        assert response.status_code == 202, response.text
        run = queue._runs[response.json()['run_id']]
    settings = run.request_json['image_selection']['settings']
    assert settings['steps'] == 30 and settings['sampler_name'] == sampler
    assert settings['scheduler'] == scheduler and settings['cfg'] == cfg
    assert settings['denoise'] == 1 and settings['seed'] == 0
    assert settings['negative_prompt'] == negative
    assert run.request_json['workflow_definition_id'] == BUILTIN_ANIMA_WORKFLOW_DEFINITION_ID


def test_nya_explicit_empty_negative_clears_author_default():
    current_scope = scope()
    queue = InMemoryRunQueue()
    app = create_app(queue=queue, scope=current_scope, adapter=Adapter())
    _, public, _ = resolve(NYA)
    with TestClient(app) as client:
        response = client.post('/api/v1/image-generations', json={
            'image_model_selection_id': public.image_model_selection_id,
            'prompt': 'a quiet garden', 'negative_prompt': '',
            'idempotency_key': 'nya-explicit-empty-negative',
        })
        assert response.status_code == 202, response.text
        run = queue._runs[response.json()['run_id']]
    assert run.request_json['image_selection']['settings']['negative_prompt'] == ''


@pytest.mark.parametrize('nested_key', ('negative_prompt', 'negative'))
def test_nya_nested_negative_setting_overrides_profile_default(nested_key):
    current_scope = scope()
    queue = InMemoryRunQueue()
    app = create_app(queue=queue, scope=current_scope, adapter=Adapter())
    _, public, _ = resolve(NYA)
    with TestClient(app) as client:
        response = client.post('/api/v1/image-generations', json={
            'image_model_selection_id': public.image_model_selection_id,
            'prompt': 'a quiet garden',
            'generation_settings': {nested_key: 'nested negative'},
            'idempotency_key': f'nya-nested-negative-{nested_key}',
        })
        assert response.status_code == 202, response.text
        run = queue._runs[response.json()['run_id']]
    assert run.request_json['image_selection']['settings']['negative_prompt'] == 'nested negative'


def test_nya_preset_negative_overrides_profile_default_when_manual_field_is_omitted():
    current_scope = scope()
    queue = InMemoryRunQueue()
    preset_store = InMemoryPresetStore()
    _, public, _ = resolve(NYA)
    preset = preset_store.create(current_scope, {
        'name': 'Nya negative preset',
        'prompt': {'negative': 'preset negative'},
    })
    app = create_app(queue=queue, scope=current_scope, adapter=Adapter(), preset_store=preset_store)
    with TestClient(app) as client:
        response = client.post('/api/v1/image-generations', json={
            'image_model_selection_id': public.image_model_selection_id,
            'prompt': 'a quiet garden', 'preset_ids': [preset.preset_id],
            'idempotency_key': 'nya-preset-negative',
        })
        assert response.status_code == 202, response.text
        run = queue._runs[response.json()['run_id']]
    assert run.request_json['image_selection']['settings']['negative_prompt'] == 'preset negative'


def test_nya_fragment_negative_is_not_lost_to_profile_default():
    current_scope = scope()
    queue = InMemoryRunQueue()
    _, public, _ = resolve(NYA)
    app = create_app(queue=queue, scope=current_scope, adapter=Adapter(), variation_program_store=FragmentStore(current_scope))
    with TestClient(app) as client:
        response = client.post('/api/v1/image-generations', json={
            'image_model_selection_id': public.image_model_selection_id,
            'prompt': 'a quiet garden',
            'prompt_fragments': [{
                'component_id': 'vpc_anima_negative',
                'component_revision_id': 'vpcr_anima_negative',
            }],
            'idempotency_key': 'nya-fragment-negative',
        })
        assert response.status_code == 202, response.text
        run = queue._runs[response.json()['run_id']]
    assert run.request_json['image_selection']['settings']['negative_prompt'] == 'fragment negative'


def test_disappeared_model_keeps_selection_identity_and_other_models_ready():
    registry, selected, _ = resolve(BF16)
    refreshed = registry.snapshot(capabilities=capabilities(names=(CAT.filename, NYA.filename)))
    missing = next(item for item in refreshed.selections if item.image_model_selection_id == selected.image_model_selection_id)
    assert not missing.available and any(i.code == 'model_missing' for i in missing.issues)
    assert next(item for item in refreshed.selections if item.label == NYA.label).available
    with pytest.raises(ValueError, match='model_missing'):
        registry.resolve(selected.image_model_selection_id)


def test_lavender_explicit_negative_alias_is_not_hidden_by_empty_default():
    _, _, selected = resolve(BF16, settings={'negative': 'avoid blur'})
    assert selected.settings['negative_prompt'] == 'avoid blur'
    graph = bind_anima_image_graph(build_lavender_image_graph(), selection=selected, capabilities=capabilities(), settings={'negative': 'avoid artifacts'})
    assert graph['5']['inputs']['text'] == 'avoid artifacts'


def test_explicit_canonical_negative_overrides_raw_selection_alias():
    selection = {'executor_kind': 'comfy', 'model_id': 'imd_fixture', 'provider_model_id': BF16.filename, 'settings': {'negative': 'old'}}
    graph = bind_anima_image_graph(build_lavender_image_graph(), selection=selection, capabilities=capabilities(), settings={'negative_prompt': 'explicit'})
    assert graph['5']['inputs']['text'] == 'explicit'

def test_turbo_v12_uses_distilled_generation_defaults():
    profile = anima_profile_for_checkpoint("anima-turbo-v1.2.safetensors")
    assert profile is not None
    _, public, selected = resolve(profile)
    assert public.available
    assert selected.provider_model_id == profile.filename
    assert selected.workflow_binding == {"workflow": "builtin_anima"}
    graph = bind_anima_image_graph(build_anima_image_graph(), selection=selected, capabilities=capabilities())
    assert graph["7"]["inputs"]["steps"] == 10
    assert graph["7"]["inputs"]["cfg"] == 1.0
    assert graph["7"]["inputs"]["sampler_name"] == "euler"
    assert not profile.kawai_inpaint_supported
    assert public.image_model_selection_id != body_repair_anima_selection_id()
