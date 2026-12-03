"""41の検証済み版を明示的に採用し、制作素材と関連付ける。"""
from __future__ import annotations

import asyncio
import hashlib
import json
from uuid import uuid4

from sqlalchemy import bindparam, text

from .shared_character_client import SharedCharacterClient, SharedCharacterClientError
from .shared_character_contract import SharedCharactersError, verify_adopted_payload

FIELDS = ('name', 'description', 'personality_summary', 'tone', 'example_messages', 'appearance')
CHARACTER_COMPONENT_SQL = "(material_category='character' OR role_id='character')"
ASSETS = {'prompt_component': ('variation_prompt_components', 'id', 'component_id'), 'identity_pack': ('character_identity_packs', 'id', 'identity_pack_id'), 'catalog_character': ('character_catalog_characters', 'character_id', 'catalog_character_id')}

class SharedCharacterError(Exception):
    def __init__(self, code, message, status=400):
        super().__init__(message)
        self.code, self.status = code, status

def diff(before, after):
    return [{'field': key, 'before': (before or {}).get(key), 'after': (after or {}).get(key)} for key in FIELDS if (before or {}).get(key) != (after or {}).get(key)]

def identity(base_url, owner):
    return hashlib.sha256((base_url + '\n' + str(owner)).encode()).hexdigest()

class SharedCharacterService:
    def __init__(self, session_factory, client=None):
        self.session_factory = session_factory
        self.client = client or SharedCharacterClient.from_env()

    async def remote_call(self, method, *args):
        try:
            return await asyncio.to_thread(getattr(self.client, method), *args)
        except SharedCharacterClientError as exc:
            raise SharedCharacterError(exc.code, str(exc), 503 if exc.code in ('unavailable', 'not_configured') else 403 if exc.code == 'forbidden' else 404 if exc.code == 'not_found' else 422 if exc.code in ('invalid_payload', 'invalid_config') else 502) from None

    def write(self, scope):
        if not scope.can_write():
            raise SharedCharacterError('forbidden', '編集権限が必要です。', 403)

    def session(self):
        if self.session_factory is None:
            raise SharedCharacterError('unavailable', '保存先を利用できません。', 503)
        return self.session_factory()

    async def status(self):
        try:
            c = await self.remote_call('context')
            return {'status': 'connected', 'connection': {'connection_id': identity(self.client.base_url, c['owner_user_id']), 'base_url': self.client.base_url, 'owner_user_id': c['owner_user_id']}}
        except SharedCharacterError as exc:
            if exc.code in ('unavailable', 'not_configured'):
                return {'status': exc.code}
            raise

    async def remote(self):
        try:
            data = await self.remote_call('list_profiles')
            return {'status': 'connected', 'connection_id': identity(self.client.base_url, data['_connection_owner_user_id']), 'profiles': data.get('shared_characters', [])}
        except SharedCharacterError as exc:
            if exc.code in ('not_configured', 'unavailable'):
                return {'status': exc.code, 'profiles': []}
            raise

    async def adopted(self, scope):
        async with self.session() as s:
            rows = (await s.execute(text('''SELECT a.connection_id, a.shared_id, a.revision_id, a.version, a.adopted_at,
                s.base_url, s.owner_user_id, s.revision, s.profile, s.canonical_checksum
                FROM shared_character_adoptions a JOIN shared_character_snapshots s USING (workspace_id, connection_id, shared_id, revision_id)
                WHERE a.workspace_id=:w ORDER BY s.profile->>'name', a.connection_id'''), {'w': scope.workspace_id})).mappings().all()
            return {'items': [dict(row) for row in rows]}

    async def get_adopted(self, scope, connection_id, shared_id):
        items = (await self.adopted(scope))['items']
        item = next((i for i in items if i['connection_id'] == connection_id and i['shared_id'] == shared_id), None)
        if item is None:
            raise SharedCharacterError('not_found', '採用済みキャラクターが見つかりません。', 404)
        return item

    async def preview(self, scope, revision_id):
        self.write(scope)
        return await self._remote_preview(scope, await self.remote_call('get_revision', revision_id))

    async def preview_number(self, scope, shared_id, number):
        """41から版番号で旧版を含む版を取得し、比較用previewを作る。採用はしない。"""
        self.write(scope)
        return await self._remote_preview(scope, await self.remote_call('get_revision_by_number', shared_id, number))

    async def _remote_preview(self, scope, data):
        rev = data['revision']
        owner = data.get('_connection_owner_user_id')
        if not owner:
            raise SharedCharacterError('invalid_response', '接続先所有者を確認できません。', 502)
        return await self._store_preview(scope, rev, self.client.base_url, str(owner))

    async def snapshots(self, scope, connection_id, shared_id):
        """このworkspaceに保存済みの版（41不通でも参照できる不変snapshot）を新しい順に返す。"""
        current = await self.get_adopted(scope, connection_id, shared_id)
        async with self.session() as s:
            rows = (await s.execute(text('''SELECT revision_id, revision, profile, canonical_checksum, fetched_at FROM shared_character_snapshots
                WHERE workspace_id=:w AND connection_id=:c AND shared_id=:id ORDER BY revision DESC'''), {'w': scope.workspace_id, 'c': connection_id, 'id': shared_id})).mappings().all()
        return {'items': [{**dict(row), 'adopted': row['revision_id'] == current['revision_id']} for row in rows]}

    async def preview_snapshot(self, scope, connection_id, shared_id, revision_id):
        """保存済みsnapshotから比較用previewを作る。41へは接続しない。"""
        self.write(scope)
        async with self.session() as s:
            row = (await s.execute(text('''SELECT * FROM shared_character_snapshots
                WHERE workspace_id=:w AND connection_id=:c AND shared_id=:id AND revision_id=:rid'''), {'w': scope.workspace_id, 'c': connection_id, 'id': shared_id, 'rid': revision_id})).mappings().first()
        if row is None:
            raise SharedCharacterError('not_found', '保存済みの版が見つかりません。', 404)
        try:
            # 保存後の改変を検出するため、checksumを再計算して照合する。
            verify_adopted_payload(row['profile'], row['revision'], row['canonical_checksum'])
        except (SharedCharactersError, ValueError):
            raise SharedCharacterError('checksum_mismatch', '保存済みの版を検証できません。', 409) from None
        rev = {'shared_id': row['shared_id'], 'revision_id': row['revision_id'], 'revision': row['revision'], 'profile': row['profile'], 'canonical_checksum': row['canonical_checksum']}
        return await self._store_preview(scope, rev, row['base_url'], row['owner_user_id'])

    async def generation_pins(self, scope, component_ids):
        """生成に使う素材にリンクされた採用版を、Run固定用のpinとして返す。41へは接続しない。"""
        ids = sorted({str(i) for i in component_ids if isinstance(i, str) and i})
        if not ids or self.session_factory is None or not getattr(scope, 'project_id', None):
            return []
        async with self.session() as s:
            # 共有キャラクター表は専用PostgreSQLのmigrationだけが持つ。
            if s.bind is None or s.bind.dialect.name != 'postgresql':
                return []
            rows = (await s.execute(text('''SELECT l.component_id, a.connection_id, a.shared_id, a.revision_id, s.revision, s.canonical_checksum, s.profile->>'name' AS name
                FROM shared_character_links l
                JOIN shared_character_adoptions a USING (workspace_id, connection_id, shared_id)
                JOIN shared_character_snapshots s ON (s.workspace_id, s.connection_id, s.shared_id, s.revision_id)=(a.workspace_id, a.connection_id, a.shared_id, a.revision_id)
                WHERE l.workspace_id=:w AND l.project_id=:p AND l.component_id IN :ids
                ORDER BY l.component_id, a.shared_id''').bindparams(bindparam('ids', expanding=True)), {'w': scope.workspace_id, 'p': scope.project_id, 'ids': ids})).mappings().all()
        return [{'component_id': r['component_id'], 'connection_id': r['connection_id'], 'shared_id': r['shared_id'], 'revision_id': r['revision_id'],
                 'revision': r['revision'], 'canonical_checksum': r['canonical_checksum'], 'name': (r['name'] or '')[:200]} for r in rows]

    async def _store_preview(self, scope, rev, base, owner):
        cid = identity(base, owner)
        try:
            current = await self.get_adopted(scope, cid, rev['shared_id'])
        except SharedCharacterError as exc:
            if exc.code != 'not_found': raise
            current = None
        pid = 'scp_' + uuid4().hex
        async with self.session() as s:
            async with s.begin():
                await s.execute(text('''INSERT INTO shared_character_previews(preview_id,workspace_id,principal_id,connection_id,base_url,owner_user_id,revision_data)
                    VALUES (:id,:w,:p,:c,:b,:o,CAST(:r AS jsonb))'''), {'id': pid, 'w':scope.workspace_id,'p':scope.principal_id,'c':cid,'b':base,'o':str(owner),'r':json.dumps(rev, ensure_ascii=False)})
        return {'preview_id': pid, 'connection_id': cid, 'revision': rev, 'diff': diff(current and current['profile'], rev['profile']), 'expected_version': current['version'] if current else 0,
                'current_revision': current['revision'] if current else None, 'is_current': bool(current and current['revision_id'] == rev['revision_id'])}

    async def adopt(self, scope, preview_id, checksum, expected_version, key):
        self.write(scope)
        digest = hashlib.sha256(json.dumps([preview_id, checksum, expected_version], separators=(',', ':')).encode()).hexdigest()
        async with self.session() as s:
            async with s.begin():
                p = {'w':scope.workspace_id,'p':scope.principal_id,'id':preview_id,'k':key}
                # serializes retries and competing updates for the same workspace
                await s.execute(text('SELECT pg_advisory_xact_lock(hashtext(:w))'), p)
                receipt = (await s.execute(text('SELECT request_digest,result FROM shared_character_receipts WHERE workspace_id=:w AND principal_id=:p AND idempotency_key=:k'), p)).mappings().first()
                if receipt:
                    if receipt['request_digest'] != digest: raise SharedCharacterError('idempotency_conflict', '同じ操作キーが別の操作に使われています。', 409)
                    return receipt['result']
                preview = (await s.execute(text('SELECT * FROM shared_character_previews WHERE workspace_id=:w AND principal_id=:p AND preview_id=:id'), p)).mappings().first()
                if not preview: raise SharedCharacterError('not_found', 'プレビューが見つかりません。', 404)
                rev = preview['revision_data']; profile = rev['profile']
                if checksum != rev['canonical_checksum']: raise SharedCharacterError('checksum_mismatch', 'プレビューのchecksumが一致しません。', 409)
                p.update(c=preview['connection_id'], b=preview['base_url'], o=preview['owner_user_id'], shared=rev['shared_id'], rid=rev['revision_id'], revision=rev['revision'], kind=profile['kind'], base=profile['base_shared_id'], profile=json.dumps(profile, ensure_ascii=False), checksum=checksum, version=expected_version)
                row = (await s.execute(text('SELECT version FROM shared_character_adoptions WHERE workspace_id=:w AND connection_id=:c AND shared_id=:shared FOR UPDATE'), p)).first()
                if (row[0] if row else 0) != expected_version: raise SharedCharacterError('stale', '採用版が更新されています。再確認してください。', 409)
                await s.execute(text('''INSERT INTO shared_character_snapshots(workspace_id,connection_id,base_url,owner_user_id,shared_id,revision_id,revision,kind,base_shared_id,profile,canonical_checksum)
                    VALUES(:w,:c,:b,:o,:shared,:rid,:revision,:kind,:base,CAST(:profile AS jsonb),:checksum) ON CONFLICT DO NOTHING'''), p)
                # A reused revision ID must identify exactly the same immutable data.
                stored = (await s.execute(text('SELECT shared_id,revision,profile,canonical_checksum FROM shared_character_snapshots WHERE workspace_id=:w AND connection_id=:c AND revision_id=:rid'), p)).mappings().one()
                if stored['shared_id'] != rev['shared_id'] or stored['revision'] != rev['revision'] or stored['profile'] != profile or stored['canonical_checksum'] != checksum:
                    raise SharedCharacterError('revision_conflict', '保存済みrevisionと一致しません。', 409)
                await s.execute(text('''INSERT INTO shared_character_adoptions(workspace_id,connection_id,shared_id,revision_id,principal_id,version)
                    VALUES(:w,:c,:shared,:rid,:p,1) ON CONFLICT(workspace_id,connection_id,shared_id) DO UPDATE SET revision_id=EXCLUDED.revision_id, principal_id=EXCLUDED.principal_id, adopted_at=now(), version=shared_character_adoptions.version+1'''), p)
                result = {'connection_id':p['c'], 'shared_id':p['shared'], 'revision_id':p['rid'], 'version':expected_version + 1}
                p.update(digest=digest, result=json.dumps(result))
                await s.execute(text('INSERT INTO shared_character_receipts(workspace_id,principal_id,idempotency_key,preview_id,request_digest,result) VALUES(:w,:p,:k,:id,:digest,CAST(:result AS jsonb))'), p)
                return result

    async def check_update(self, scope, connection_id, shared_id):
        current = await self.get_adopted(scope, connection_id, shared_id)
        update = await self.remote_call('check_update_with_revision', shared_id, current['revision'])
        if identity(self.client.base_url, update.get('_connection_owner_user_id')) != connection_id:
            raise SharedCharacterError('owner_mismatch', '接続先所有者が変更されました。', 502)
        head = update.get('head')
        if head and head['shared_id'] != shared_id:
            raise SharedCharacterError('invalid_response', '版の対象が一致しません。', 502)
        return {'head': head, 'diff': diff(current['profile'], head['profile']) if head else [], 'withdrawn': update.get('withdrawn', False), 'has_update': update.get('has_update', False)}

    async def links(self, scope, connection_id, shared_id):
        await self.get_adopted(scope, connection_id, shared_id)
        async with self.session() as s:
            rows = (await s.execute(text('''SELECT project_id,component_id,identity_pack_id,catalog_character_id FROM shared_character_links
                WHERE workspace_id=:w AND connection_id=:c AND shared_id=:id AND (project_id IS NULL OR project_id=:p)'''), {'w':scope.workspace_id,'c':connection_id,'id':shared_id,'p':scope.project_id})).mappings().all()
            return {'items': [{'asset_type': kind, 'asset_id': row[column], 'project_id':row['project_id']} for row in rows for kind, (_, _, column) in ASSETS.items() if row[column]]}

    async def _link(self, s, scope, connection_id, shared_id, asset_type, asset_id):
        if asset_type not in ASSETS: raise SharedCharacterError('invalid_asset', '素材種別が不正です。', 422)
        table, id_col, col = ASSETS[asset_type]
        p = {'w':scope.workspace_id,'c':connection_id,'shared':shared_id,'id':asset_id,'project':scope.project_id}
        if asset_type != 'catalog_character' and not scope.project_id: raise SharedCharacterError('project_required', 'プロジェクトを選択してください。', 422)
        where = ' AND project_id=:project' if asset_type != 'catalog_character' else ''
        if asset_type == 'prompt_component': where += ' AND ' + CHARACTER_COMPONENT_SQL
        exists = (await s.execute(text(f'SELECT 1 FROM {table} WHERE workspace_id=:w AND {id_col}=:id' + where), p)).first()
        adopted = (await s.execute(text('SELECT 1 FROM shared_character_adoptions WHERE workspace_id=:w AND connection_id=:c AND shared_id=:shared'), p)).first()
        if not exists or not adopted: raise SharedCharacterError('not_found', '対象が見つかりません。', 404)
        project = ':project' if asset_type != 'catalog_character' else 'NULL'
        await s.execute(text(f'INSERT INTO shared_character_links(workspace_id,connection_id,shared_id,project_id,{col}) VALUES(:w,:c,:shared,{project},:id) ON CONFLICT DO NOTHING'), p)

    async def link(self, scope, connection_id, shared_id, asset_type, asset_id):
        self.write(scope)
        async with self.session() as s:
            async with s.begin(): await self._link(s, scope, connection_id, shared_id, asset_type, asset_id)
        return {'ok':True}

    async def unlink(self, scope, connection_id, shared_id, asset_type, asset_id):
        self.write(scope)
        if asset_type not in ASSETS: raise SharedCharacterError('invalid_asset', '素材種別が不正です。', 422)
        col = ASSETS[asset_type][2]
        async with self.session() as s:
            async with s.begin():
                await s.execute(text(f'DELETE FROM shared_character_links WHERE workspace_id=:w AND connection_id=:c AND shared_id=:shared AND {col}=:id AND (project_id IS NULL OR project_id=:project)'), {'w':scope.workspace_id,'c':connection_id,'shared':shared_id,'id':asset_id,'project':scope.project_id})
        return {'ok':True}

    async def reverse(self, scope, asset_type, asset_id):
        if asset_type not in ASSETS: raise SharedCharacterError('invalid_asset', '素材種別が不正です。', 422)
        col = ASSETS[asset_type][2]
        async with self.session() as s:
            rows = (await s.execute(text(f'SELECT connection_id,shared_id FROM shared_character_links WHERE workspace_id=:w AND {col}=:id AND (project_id IS NULL OR project_id=:p)'), {'w':scope.workspace_id,'id':asset_id,'p':scope.project_id})).mappings().all()
        adopted = (await self.adopted(scope))['items']
        keys = {(r['connection_id'], r['shared_id']) for r in rows}
        return {'items':[i for i in adopted if (i['connection_id'],i['shared_id']) in keys]}

    async def reverse_all(self, scope):
        async with self.session() as s:
            rows = (await s.execute(text('''SELECT connection_id,shared_id,project_id,component_id,identity_pack_id,catalog_character_id
                FROM shared_character_links WHERE workspace_id=:w AND (project_id IS NULL OR project_id=:p)'''),
                {'w': scope.workspace_id, 'p': scope.project_id})).mappings().all()
        adopted = {(i['connection_id'], i['shared_id']): i for i in (await self.adopted(scope))['items']}
        return {'items': [{'asset_type': kind, 'asset_id': row[column], 'character': adopted[(row['connection_id'], row['shared_id'])]}
                          for row in rows for kind, (_, _, column) in ASSETS.items()
                          if row[column] and (row['connection_id'], row['shared_id']) in adopted]}

    async def candidates(self, scope):
        adopted = (await self.adopted(scope))['items']
        async with self.session() as s:
            rows = (await s.execute(text("""SELECT c.id, r.label, c.aliases_json, c.handle FROM variation_prompt_components c
                JOIN variation_prompt_component_revisions r ON (r.workspace_id,r.project_id,r.id)=(c.workspace_id,c.project_id,c.latest_revision_id)
                WHERE c.workspace_id=:w AND c.project_id=:p AND """ + CHARACTER_COMPONENT_SQL + " AND c.status='active'"), {'w':scope.workspace_id,'p':scope.project_id})).mappings().all()
            linked = (await s.execute(text("""SELECT connection_id,shared_id,component_id FROM shared_character_links
                WHERE workspace_id=:w AND project_id=:p AND component_id IS NOT NULL"""), {'w':scope.workspace_id,'p':scope.project_id})).all()
        linked = {(r[0], r[1], r[2]) for r in linked}
        profiles = {(a['connection_id'], a['shared_id']): (a['profile'], True) for a in adopted}
        # 41 の一覧は既定で撤回済みを除外し、照合に必要な名前と別名を含む。
        remote = await self.remote()
        if remote['status'] == 'connected':
            cid = remote['connection_id']
            for item in remote['profiles']:
                key = (cid, item['shared_id'])
                if key in profiles:
                    continue
                profiles[key] = (item, False)
        out = []
        for (cid, shared_id), (profile, is_adopted) in profiles.items():
            names = {str(n).strip().casefold() for n in [profile['name'], *profile.get('aliases', [])] if n and str(n).strip()}
            for row in rows:
                labels = {str(n).strip().casefold() for n in [row['label'], row['handle'], *(row['aliases_json'] or [])] if n and str(n).strip()}
                if names & labels and (cid, shared_id, row['id']) not in linked:
                    out.append({'connection_id':cid,'shared_id':shared_id,'asset_type':'prompt_component','asset_id':row['id'],'name':row['label'], 'management_name':profile.get('management_name', profile['name']), 'kind':profile['kind'], 'adopted':is_adopted})
        out.sort(key=lambda x: (x['name'], x['kind'] != 'general', x['management_name']))
        return {'items':out}

    async def apply_candidates(self, scope, items):
        self.write(scope)
        candidates = (await self.candidates(scope))['items']
        valid = {(i['connection_id'],i['shared_id'],i['asset_type'],i['asset_id']): i for i in candidates}
        keys = [(i['connection_id'],i['shared_id'],i['asset_type'],i['asset_id']) for i in items]
        if len(set(keys)) != len(keys) or any(key not in valid for key in keys):
            raise SharedCharacterError('stale', '候補が変更されています。再確認してください。', 409)
        # 未採用のものだけ現 head を取得し、checksum 検証済み revision を採用する。
        for cid, shared_id in {(key[0], key[1]) for key in keys if not valid[key]['adopted']}:
            head = await self.remote_call('get_head', shared_id)
            if identity(self.client.base_url, head.get('_connection_owner_user_id')) != cid or head.get('shared_id') != shared_id:
                raise SharedCharacterError('owner_mismatch', '接続先またはキャラクターが一致しません。', 502)
            preview = await self.preview(scope, head['head_revision_id'])
            revision = preview['revision']
            if preview['connection_id'] != cid or revision['shared_id'] != shared_id or revision['canonical_checksum'] != head['head_checksum'] or preview['expected_version'] != 0:
                raise SharedCharacterError('stale', '共有キャラクターが更新されています。再確認してください。', 409)
            await self.adopt(scope, preview['preview_id'], head['head_checksum'], 0, 'candidate-' + uuid4().hex)
        async with self.session() as s:
            async with s.begin():
                for key in keys:
                    await self._link(s, scope, *key)
        return {'linked':len(keys)}
