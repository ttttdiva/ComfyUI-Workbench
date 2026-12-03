"""H3 masked initial-validation候補をCPUで構築・登録・永続化するローカル入口。"""
from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'packages'))
from generation_studio.comfy import HttpComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.h3_production import digest
from generation_studio.h3_production_graphs import build_graphs, schema_nodes
from generation_studio.h3_production_runtime import (
    DEFAULT_PRODUCTION_CONFIG,
    Profile,
    build_graph,
    schema_hash,
)
from generation_studio.h3_production_execution import validate_reference_slots
from generation_studio.workflow import validate_api_graph

DEFAULT_OPERATOR_CONFIG = Path(__file__).resolve().parents[1] / 'runtime' / 'generation-studio' / 'config.json'


def media(path: Path | str, mime: str) -> dict[str, Any]:
    """ローカルファイルからCPU候補用descriptorを構築する。実Assetではないためasset_idはNone。"""
    path = Path(path)
    extension = {'image/png': '.png', 'video/mp4': '.mp4'}[mime]
    if path.suffix.lower() != extension or not path.is_file():
        raise ValueError('media file extension or file is invalid')
    with path.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {
        'mime_type': mime,
        'checksum': checksum,
        'strength': 1,
        'refmod': None,
        'asset_id': None,
        'descriptor_kind': 'cpu_file_candidate',
        'filename': f'studio-{checksum}{extension}',
        'path': str(path),
    }


def bind_reference_assets(
    references: list[dict[str, Any]],
    spec_assets: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """提供metadataの一致を記録する。Assetの存在やscopeは検証しない。"""
    if not spec_assets:
        return references
    resolved = []
    for ref in references:
        item = dict(ref)
        matched = next(
            (
                a
                for a in spec_assets
                if isinstance(a, dict)
                and a.get('checksum') == ref['checksum']
                and a.get('mime_type') == ref['mime_type']
            ),
            None,
        )
        if matched and matched.get('asset_id'):
            item['asset_id'] = matched['asset_id']
            item['descriptor_kind'] = 'provided_asset_candidate'
        resolved.append(item)
    return resolved


def build_candidate(spec: dict, info: dict, references: list[dict]) -> dict[str, Any]:
    """specはoperatorが用意するJSON。promptおよびscene値は変換しない。"""
    if len(references) < 3 or [r['mime_type'] for r in references] != (
        ['image/png'] * (len(references) - 2) + ['video/mp4', 'video/mp4']
    ):
        raise ValueError('references must be images followed by source and mask')

    spec_assets = spec.get('assets') or spec.get('references')
    bound_refs = bind_reference_assets(references, spec_assets)

    settings = dict(spec['graph_settings'])
    templates = build_graphs(info, **settings, include_refmod_creation=False,
        masked_video_inpaint=True, reference_video_input=False,
        masked_appearance_file=bound_refs[0]['filename'],
        masked_extra_appearance_files=tuple(r['filename'] for r in bound_refs[1:-2]),
        masked_source_video_file=bound_refs[-2]['filename'],
        masked_mask_video_file=bound_refs[-1]['filename'])
    nodes = schema_nodes(templates)
    values = dict(spec['profile'])
    values.update(adapter_revision='context-loop/0.7', purpose='validation',
        schema_nodes=nodes, object_info_hash=schema_hash(info, nodes),
        generation=templates['generation'].pin('wfv_CPU_UNREGISTERED').model_dump(mode='json'),
        assembly=templates['assembly'].pin('wfv_CPU_UNREGISTERED_ASSEMBLY').model_dump(mode='json'),
        refmod_creation=None)
    profile = Profile.model_validate(values)
    validate_reference_slots(profile.generation, bound_refs)
    snapshot = spec['snapshot']
    effective = build_graph(templates['generation'].graph, profile.generation, snapshot)
    for graph in (templates['generation'].graph, templates['assembly'].graph, effective):
        validate_api_graph(graph, allow_empty=False)
    return {'templates': templates, 'profile': profile, 'effective': effective, 'references': bound_refs}


async def stage_references(adapter: Any, references: list[dict]) -> list[str]:
    """メディア入力をComfyUIランタイムへステージングする。
    Reference checksum の整合性を検証し、不一致時は即座に中断する。
    実ComfyHTTPadapterのメソッドシグネチャ (filename, data, mime) に接続。
    """
    staged_names = []
    for ref in references:
        path_val = ref.get('path')
        if path_val is not None:
            path = Path(path_val)
            data = path.read_bytes()
        else:
            raise ValueError(f"reference path missing for {ref.get('filename')}")
        actual_checksum = hashlib.sha256(data).hexdigest()
        if actual_checksum != ref['checksum']:
            raise ValueError(
                f"reference checksum mismatch for {ref['filename']}: expected {ref['checksum']}, got {actual_checksum}"
            )
        mime = ref['mime_type']
        if mime.startswith('image/'):
            staged = await adapter.stage_image_input(ref['filename'], data, mime)
        elif mime.startswith('video/'):
            staged = await adapter.stage_video_input(ref['filename'], data, mime)
        else:
            raise ValueError(f"unsupported media mime type: {mime}")
        if staged != ref['filename']:
            raise ValueError(f"runtime modified staged filename: {staged} != {ref['filename']}")
        staged_names.append(staged)
    return staged_names


async def register_candidate(
    candidate: dict,
    registry: Any,
    scope: ScopeContext,
    adapter: Any = None,
    *,
    idempotency_prefix: str,
) -> tuple[Profile, dict[str, Any]]:
    """正規Registryへ新規immutable versionを作成。認証済みscopeは呼出側が渡す。"""
    profile = candidate['profile']
    if (scope.workspace_id, scope.project_id) != (profile.workspace_id, profile.project_id):
        raise ValueError('profile scope mismatch')
    versions = {}
    for kind, template in candidate['templates'].items():
        graph = template.graph
        body = {
            'name': f'{profile.title} {kind}',
            'api_graph': graph,
            'description': 'H3 masked initial validation',
        }
        resp = await registry.create_definition(
            scope,
            body,
            idempotency_key=f'{idempotency_prefix}-{kind}-{digest(graph)[:16]}',
            adapter=adapter,
        )
        version_id = resp.get('workflow_version_id') or resp.get('id')
        compiled_hash = resp.get('compiled_graph_hash')
        if not version_id or not compiled_hash:
            raise ValueError('registry response missing workflow_version_id or compiled_graph_hash')
        if compiled_hash != digest(graph):
            raise ValueError('registry compiled graph mismatch')
        versions[kind] = resp
    values = profile.model_dump(mode='json')
    for kind, version in versions.items():
        version_id = version.get('workflow_version_id') or version.get('id')
        values[kind] = candidate['templates'][kind].pin(version_id).model_dump(mode='json')
    return Profile.model_validate(values), versions


def persist_profile_to_config(config_path: Path | str, profile: Profile) -> dict[str, Any]:
    """runtime config の profiles セクションのみに profile を追記/更新保存する。
    他設定（auth, bootstrap, repository_roots等）および既存別profileは完全保持。
    親ディレクトリの自動作成（mkdir）は行わず、既存正常ディレクトリのみ受け付ける。
    ユニークな一時ファイルを用いた atomic replace と mtime/hash 競合検査を実施。
    """
    config_path = Path(config_path)
    if not config_path.parent.is_dir():
        raise FileNotFoundError(f"config parent directory does not exist: {config_path.parent}")

    initial_exists = config_path.exists()
    initial_content: bytes = b""
    initial_hash: str | None = None
    existing_config: dict[str, Any] = {}

    if initial_exists:
        initial_content = config_path.read_bytes()
        initial_hash = hashlib.sha256(initial_content).hexdigest()
        existing_config = json.loads(initial_content.decode('utf-8'))
        if not isinstance(existing_config, dict):
            raise ValueError('runtime config must be a JSON object')

    new_profile_data = profile.model_dump(mode='json') if hasattr(profile, 'model_dump') else dict(profile)
    target_id = new_profile_data.get('profile_id')
    if not target_id:
        raise ValueError('profile must have a profile_id')

    updated_config = copy.deepcopy(existing_config)
    profiles = list(updated_config.get('profiles', []))

    existing_idx = None
    for idx, item in enumerate(profiles):
        if isinstance(item, dict) and item.get('profile_id') == target_id:
            existing_idx = idx
            break

    if existing_idx is not None:
        existing_item = profiles[existing_idx]
        if existing_item == new_profile_data:
            # Idempotent replay: identical profile already exists
            return updated_config
        else:
            raise ValueError(f"profile '{target_id}' already exists with different contents (conflict)")
    else:
        profiles.append(new_profile_data)

    updated_config['profiles'] = profiles

    text = json.dumps(updated_config, ensure_ascii=False, indent=2) + '\n'

    # ユニークな一時ファイルを作成して書き込み、直前に競合検査して atomic replace
    fd, temp_file_path = tempfile.mkstemp(
        prefix=f"{config_path.stem}.",
        suffix=".tmp",
        dir=config_path.parent,
    )
    temp_path = Path(temp_file_path)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write(text)

        # replace 直前再チェック（初期存在/不存在変化も含む）
        if initial_exists:
            if not config_path.exists():
                raise RuntimeError('runtime config was removed concurrently')
            current_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
            if current_hash != initial_hash:
                raise RuntimeError('runtime config was modified concurrently')
        else:
            if config_path.exists():
                raise RuntimeError('runtime config was created concurrently')

        os.replace(temp_path, config_path)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass

    return updated_config


async def provision_candidate(
    candidate: dict[str, Any],
    *,
    registry: Any,
    scope: ScopeContext,
    adapter: Any = None,
    config_path: Path | str | None = None,
    idempotency_prefix: str = 'h3-masked-initial',
    stage_media: bool = False,
) -> dict[str, Any]:
    """Register workflow candidate definitions and persist the pinned profile to config."""
    if stage_media and adapter is not None:
        await stage_references(adapter, candidate['references'])

    pinned_profile, versions = await register_candidate(
        candidate,
        registry,
        scope,
        adapter,
        idempotency_prefix=idempotency_prefix,
    )

    persisted_config = None
    if config_path is not None:
        persisted_config = persist_profile_to_config(config_path, pinned_profile)

    return {
        'profile': pinned_profile,
        'versions': versions,
        'config': persisted_config,
    }


apply_candidate = provision_candidate


class ApiWorkflowRegistryClient:
    """HTTP client for the server-owned Workflow Registry authoring API."""

    def __init__(self, base_url: str, bearer_token: str, client: httpx.AsyncClient | None = None) -> None:
        self.base_url = base_url.rstrip('/')
        self.bearer_token = bearer_token
        self._client = client

    async def create_definition(
        self,
        scope: ScopeContext,
        payload: dict[str, Any],
        *,
        idempotency_key: str | None = None,
        adapter: Any = None,
    ) -> dict[str, Any]:
        headers = {
            'Accept': 'application/json',
            'Authorization': f'Bearer {self.bearer_token}',
        }
        if idempotency_key:
            headers['Idempotency-Key'] = idempotency_key
        body = {
            'workspace_id': scope.workspace_id,
            'project_id': scope.project_id,
            'name': payload.get('name'),
            'description': payload.get('description', ''),
            'api_graph': payload.get('api_graph'),
        }
        url = f'{self.base_url}/api/v1/workflow-definitions'
        if self._client is not None:
            resp = await self._client.post(url, json=body, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(url, json=body, headers=headers)
        if resp.status_code not in {200, 201}:
            raise RuntimeError(f'Workflow registry registration failed with HTTP {resp.status_code}')
        return resp.json()


async def bootstrap_operator_session(
    api_url: str,
    config_path: Path,
    *,
    client: httpx.AsyncClient | None = None,
) -> tuple[str, ScopeContext]:
    """Issue authenticated operator session using bootstrap_token in config, returning token and verified ScopeContext."""
    config = json.loads(config_path.read_text(encoding='utf-8-sig' if config_path.suffix == '.json' else 'utf-8'))
    bootstrap_token = config.get('bootstrap_token')
    if not bootstrap_token and isinstance(config.get('auth'), dict):
        bootstrap_token = config['auth'].get('bootstrap_token')
    if not isinstance(bootstrap_token, str) or not bootstrap_token:
        raise RuntimeError('bootstrap authentication token is unavailable in config')

    url = f"{api_url.rstrip('/')}/api/v1/auth/session"
    body = {
        'schema_version': '1.0',
        'grant_type': 'bootstrap_token',
        'bootstrap_token': bootstrap_token,
    }
    if client is not None:
        resp = await client.post(url, json=body)
    else:
        async with httpx.AsyncClient(timeout=30.0) as http_client:
            resp = await http_client.post(url, json=body)
    if resp.status_code != 201:
        raise RuntimeError(f'bootstrap authentication returned HTTP {resp.status_code}')
    payload = resp.json()
    token = payload.get('access_token')
    session = payload.get('session')
    if not isinstance(token, str) or not isinstance(session, dict):
        raise RuntimeError('bootstrap authentication response is missing access_token or session')

    try:
        role = MembershipRole(str(session.get('role')))
    except (TypeError, ValueError) as exc:
        raise RuntimeError('bootstrap session role is invalid') from exc
    if any(not isinstance(session.get(key), str) or not session[key] for key in ('principal_id', 'session_id', 'workspace_id', 'project_id')):
        raise RuntimeError('bootstrap session scope is incomplete')
    scope = ScopeContext(
        principal_id=str(session['principal_id']),
        session_id=str(session['session_id']),
        workspace_id=str(session['workspace_id']),
        project_id=str(session['project_id']),
        role=role,
    )
    return token, scope


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True, type=Path, help='Spec JSON path')
    parser.add_argument('--object-info', required=True, type=Path, help='object_info JSON path')
    parser.add_argument('--appearance', required=True, type=Path, help='Primary appearance image PNG')
    parser.add_argument('--extra-appearance', action='append', type=Path, default=[], help='Additional appearance image PNG')
    parser.add_argument('--source', required=True, type=Path, help='Source video MP4')
    parser.add_argument('--mask', required=True, type=Path, help='Mask video MP4')
    parser.add_argument('--output-dir', type=Path, default=None, help='既存ディレクトリのみ')
    parser.add_argument('--config', type=Path, default=None, help='Runtime profiles config JSON path')
    parser.add_argument('--operator-config', type=Path, default=None, help='Operator authentication config JSON path')
    parser.add_argument('--api-url', default=None, help='Generation Studio API base URL')
    parser.add_argument('--comfy-url', default=None, help='ComfyUI base URL')
    parser.add_argument('--apply', action='store_true', default=False, help='Registry登録とProfile保存を実行')
    parser.add_argument('--stage-media', action='store_true', default=False, help='ComfyUIへメディアをステージング')
    parser.add_argument('--idempotency-prefix', default='h3-masked-initial', help='Registry登録のidempotency key prefix')
    return parser


def main(
    argv: list[str] | None = None,
    *,
    registry: Any = None,
    scope: ScopeContext | None = None,
    adapter: Any = None,
    config_path: Path | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.output_dir is not None and not args.output_dir.is_dir():
        parser.error('output directory must already exist')

    refs = [media(p, 'image/png') for p in [args.appearance, *args.extra_appearance]]
    refs += [media(args.source, 'video/mp4'), media(args.mask, 'video/mp4')]

    candidate = build_candidate(
        json.loads(args.spec.read_text(encoding='utf-8')),
        json.loads(args.object_info.read_text(encoding='utf-8')),
        refs,
    )

    target_config_path = config_path or args.config
    if target_config_path is None and os.environ.get('GENERATION_STUDIO_H3_PRODUCTION_CONFIG'):
        target_config_path = Path(os.environ['GENERATION_STUDIO_H3_PRODUCTION_CONFIG'])
    if target_config_path is None and args.apply:
        target_config_path = DEFAULT_PRODUCTION_CONFIG

    if args.apply:
        # DIが指定されていない場合、スタンドアロンCLIとして既存のnormal operator authから組み立てる
        if registry is None or scope is None or adapter is None:
            config_for_auth = args.operator_config or DEFAULT_OPERATOR_CONFIG
            if not config_for_auth.is_file():
                raise FileNotFoundError(f'Operator config file not found: {config_for_auth}')

            cfg_dict = json.loads(config_for_auth.read_text(encoding='utf-8-sig' if config_for_auth.suffix == '.json' else 'utf-8'))
            api_url = args.api_url or cfg_dict.get('api_url') or f"http://{cfg_dict.get('api_host') or '127.0.0.1'}:{int(cfg_dict.get('api_port') or 8000)}"
            comfy_url = args.comfy_url or cfg_dict.get('comfy_url') or 'http://127.0.0.1:8188'

            if registry is None or scope is None:
                token, auth_scope = asyncio.run(bootstrap_operator_session(api_url, config_for_auth, client=http_client))
                if scope is None:
                    scope = auth_scope
                if registry is None:
                    registry = ApiWorkflowRegistryClient(api_url, token, client=http_client)
            if adapter is None:
                adapter = HttpComfyAdapter(comfy_url, client=http_client)

        result_dto = asyncio.run(
            provision_candidate(
                candidate,
                registry=registry,
                scope=scope,
                adapter=adapter,
                config_path=target_config_path,
                idempotency_prefix=args.idempotency_prefix,
                stage_media=args.stage_media,
            )
        )
        status_str = 'PROVISIONED_UNVERIFIED'
        profile_dump = result_dto['profile'].model_dump(mode='json')
    else:
        status_str = 'CPU_ONLY_UNREGISTERED'
        profile_dump = candidate['profile'].model_dump(mode='json')

    result = {
        'status': status_str,
        'profile': profile_dump,
        'graphs': {k: v.graph for k, v in candidate['templates'].items()},
        'effective_graph': candidate['effective'],
        'references': candidate['references'],
    }

    if args.output_dir is not None:
        target = args.output_dir / 'masked-initial-validation-candidate.json'
        if target.exists():
            try:
                existing_data = json.loads(target.read_text(encoding='utf-8'))
            except Exception:
                existing_data = None
            if existing_data != result:
                raise FileExistsError(f"Candidate file already exists with different contents: {target.name}")
        else:
            temp_out = target.with_suffix(f'.tmp.{os.getpid()}')
            try:
                with temp_out.open('w', encoding='utf-8', newline='\n') as stream:
                    json.dump(result, stream, ensure_ascii=False, indent=2, default=str)
                    stream.write('\n')
                os.replace(temp_out, target)
            finally:
                if temp_out.exists():
                    try:
                        temp_out.unlink()
                    except OSError:
                        pass

    print(status_str)
    return result


if __name__ == '__main__':
    main()
