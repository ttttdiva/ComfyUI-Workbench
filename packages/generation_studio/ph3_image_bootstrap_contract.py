"""P-H3 初回 proof の候補契約。未接続・非デプロイ用。

Registry row はロック済み DB transaction から server が取得すること。
この関数は Run 投入・モデル証明・lease・DB commit を行わない。
"""
from collections.abc import Mapping
from generation_studio.ph3_image_verification import is_ph3_image_verification_candidate


def require_candidate(record: Mapping, *, workspace_id: str, project_id: str, version_id: str) -> None:
    if not isinstance(record, Mapping):
        raise ValueError('candidate missing')
    if (record.get('workspace_id') != workspace_id or record.get('project_id') != project_id
            or record.get('workflow_version_id') != version_id):
        raise ValueError('candidate scope mismatch')
    if (record.get('immutable') is not True or record.get('active') is not False
            or record.get('verification') != 'unverified'):
        raise ValueError('candidate state mismatch')
    if not is_ph3_image_verification_candidate(record):
        raise ValueError('candidate graph identity mismatch')


def require_live_readiness(receipt: Mapping) -> None:
    # Worker invokes the trusted verifier itself immediately before POST;
    # never accept this receipt from API clients or as a stale stored claim.
    if (not isinstance(receipt, Mapping) or receipt.get('ready') is not True
            or receipt.get('runtime_roots_attested') is not True
            or receipt.get('root_source') not in {'live_comfy_probe', 'server_injected'}):
        raise ValueError('P-H3 live runtime is not attested')


def build_server_request(record: Mapping, *, proof_id: str, run_key: str) -> dict:
    """候補専用 T2I envelope。呼出元は先にロック済み row の require_candidate を行う。

    この単体 helper は admission ではない。API payload の内容を展開してはならない。
    """
    import re
    from generation_studio.ph3_image_profiles import (PH3_IMAGE_WORKFLOW, PH3_IMAGE_ENGINE_ID,
        PH3_IMAGE_FAMILY_ID, PH3_IMAGE_MODEL_ID, PH3_IMAGE_SELECTION_ID)
    if (not isinstance(proof_id, str) or not re.fullmatch(r'h3proof_[A-Za-z0-9_-]{8,160}', proof_id)
            or not isinstance(run_key, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:-]{7,127}', run_key)):
        raise ValueError('proof identity invalid')
    settings={'width':1024,'height':1024,'seed':730501,'prompt_upsampling_enabled':False}
    selection={'image_model_selection_id':PH3_IMAGE_SELECTION_ID,'engine_id':PH3_IMAGE_ENGINE_ID,
               'family_id':PH3_IMAGE_FAMILY_ID,'model_id':PH3_IMAGE_MODEL_ID,
               'max_input_assets':8,'max_reference_assets':8,'settings':settings.copy()}
    return {'purpose':'image_generation','executor_kind':'comfy','output_kind':'image',
            'prompt':'A blue ceramic cube on a plain gray background.',
            'seed':730501,'input_asset_ids':[],'attachment_roles':{},
            'image_model_selection_id':PH3_IMAGE_SELECTION_ID,'image_selection':selection,
            'generation_settings':settings.copy(),'workflow_key':PH3_IMAGE_WORKFLOW,
            'workflow_definition_id':record['workflow_definition_id'],
            'workflow_version_id':record['workflow_version_id'],
            'workflow_definition_hash':record['definition_hash'],
            'compiled_graph_hash':record['compiled_graph_hash'],
            'compiler_version':record['compiler_version'],
            'ph3_image_technical':{'proof_id':proof_id,'run_key':run_key}}
