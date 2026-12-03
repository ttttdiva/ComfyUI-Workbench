"""隔離PGで採用とリンクの契約を検証する。"""
import asyncio
import os
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from generation_studio.domain import ScopeContext, MembershipRole
from generation_studio.shared_character_service import SharedCharacterService

@pytest.mark.skipif(not os.getenv('GENERATION_STUDIO_TEST_DATABASE_URL'), reason='isolated PG required')
def test_adopt_and_link_pg():
    async def run():
        engine = create_async_engine(os.environ['GENERATION_STUDIO_TEST_DATABASE_URL'])
        factory = async_sessionmaker(engine, expire_on_commit=False)
        scope = ScopeContext(principal_id='prn_core_contract_owner',session_id='ses_core_contract_fixture',workspace_id='wsp_core_contract_fixture',project_id='prj_core_contract_fixture',role=MembershipRole.OWNER)
        shared='00000000-0000-4000-8000-000000000001'; revision='00000000-0000-4000-8000-000000000002'; checksum='a'*64
        profile={'shared_id':shared,'kind':'general','base_shared_id':None,'name':'検証','aliases':[]}
        other='00000000-0000-4000-8000-000000000003'; other_revision='00000000-0000-4000-8000-000000000004'
        other_profile={**profile,'shared_id':other,'kind':'u1','name':'別キャラ','management_name':'検証_U1','aliases':['別名']}
        class Client:
            base_url='https://example.test'
            calls=[]
            head_checksum=checksum
            def list_profiles(self): return {'_connection_owner_user_id':'owner', 'shared_characters': [{'shared_id':other,'kind':'u1','base_shared_id':None,'management_name':'検証_U1','name':'別キャラ','aliases':['別名'],'revision':1,'representative_asset':None}]}
            def context(self): return {'owner_user_id':'owner'}
            def get_head(self, sid):
                self.calls.append(('head', sid))
                return {'_connection_owner_user_id':'owner','shared_id':sid,'head_revision_id':other_revision,'head_checksum':self.head_checksum}
            def get_revision(self, rid):
                self.calls.append(('revision', rid))
                sid, value = (other, other_profile) if rid == other_revision else (shared, profile)
                return {'_connection_owner_user_id':'owner', 'revision':{'revision_id':rid,'shared_id':sid,'revision':1,'profile':value,'canonical_checksum':checksum}}
        service = SharedCharacterService(factory, Client())
        preview = await service.preview(scope, revision)
        result = await service.adopt(scope, preview['preview_id'], checksum, 0, 'test-key-0001')
        assert await service.adopt(scope, preview['preview_id'], checksum, 0, 'test-key-0001') == result
        async with factory() as s:
            async with s.begin():
                await s.execute(text("INSERT INTO character_catalog_characters(character_id,workspace_id,name,canonical_tag,ja_aliases,search_text) VALUES ('chr_sharedfixture',:w,'検証','fixture_shared','[]'::jsonb,'検証')"), {'w':scope.workspace_id})
        async with factory() as s:
            async with s.begin():
                await s.execute(text("""INSERT INTO variation_prompt_components
                    (id,workspace_id,project_id,component_kind,role_id,namespace_path,latest_revision_id,created_by_principal_id,handle,aliases_json)
                    VALUES ('cmp_sharedfixture',:w,:project,'selectable','character','character/sharedfixture','rev_sharedfixture',:principal,'fixture_handle','["別名"]'::jsonb)"""), {'w':scope.workspace_id,'project':scope.project_id,'principal':scope.principal_id})
                await s.execute(text("""INSERT INTO variation_prompt_component_revisions
                    (id,workspace_id,project_id,component_id,revision,label,checksum,created_by_principal_id)
                    VALUES ('rev_sharedfixture',:w,:project,'cmp_sharedfixture',1,'検証',:checksum,:principal)"""), {'w':scope.workspace_id,'project':scope.project_id,'principal':scope.principal_id,'checksum':'a'*64})
        service.client.calls.clear()
        candidates = (await service.candidates(scope))['items']
        assert service.client.calls == []
        candidate = next(i for i in candidates if i['asset_id'] == 'cmp_sharedfixture' and i['shared_id'] == shared)
        assert candidate['name'] == '検証' and candidate['adopted']
        await service.apply_candidates(scope, [{k:candidate[k] for k in ('connection_id','shared_id','asset_type','asset_id')}])
        remaining = (await service.candidates(scope))['items']
        assert len(remaining) == 1 and remaining[0]['kind'] == 'u1' and not remaining[0]['adopted']
        assert service.client.calls == []
        service.client.head_checksum = 'b' * 64
        with pytest.raises(Exception) as exc:
            await service.apply_candidates(scope, [{k:remaining[0][k] for k in ('connection_id','shared_id','asset_type','asset_id')}])
        assert exc.value.code == 'stale'
        assert service.client.calls == [('head', other), ('revision', other_revision)]
        service.client.calls.clear()
        service.client.head_checksum = checksum
        await service.apply_candidates(scope, [{k:remaining[0][k] for k in ('connection_id','shared_id','asset_type','asset_id')}])
        assert service.client.calls == [('head', other), ('revision', other_revision)]
        assert not (await service.candidates(scope))['items']
        assert len((await service.reverse(scope,'prompt_component','cmp_sharedfixture'))['items']) == 2
        assert len((await service.reverse_all(scope))['items']) == 2
        await service.link(scope,result['connection_id'],shared,'catalog_character','chr_sharedfixture')
        assert len((await service.reverse(scope,'catalog_character','chr_sharedfixture'))['items']) == 1
        async with factory() as s:
            with pytest.raises(Exception):
                async with s.begin(): await s.execute(text("UPDATE shared_character_snapshots SET revision=2"))
        await service.unlink(scope,result['connection_id'],shared,'catalog_character','chr_sharedfixture')
        assert not (await service.reverse(scope,'catalog_character','chr_sharedfixture'))['items']
        await engine.dispose()
    asyncio.run(run())


@pytest.mark.skipif(not os.getenv('GENERATION_STUDIO_TEST_DATABASE_URL'), reason='isolated PG required')
def test_old_revision_adoption_offline_and_generation_pins_pg():
    from tests.unit.test_shared_character_client import CHECKSUM, PROFILE, RID
    from generation_studio.shared_character_contract import validate_shared_profile
    async def run():
        engine = create_async_engine(os.environ['GENERATION_STUDIO_TEST_DATABASE_URL'])
        factory = async_sessionmaker(engine, expire_on_commit=False)
        scope = ScopeContext(principal_id='prn_core_contract_owner',session_id='ses_core_contract_fixture',workspace_id='wsp_core_contract_fixture',project_id='prj_core_contract_fixture',role=MembershipRole.OWNER)
        profile2 = {**PROFILE, 'appearance': '合成の更新外見'}
        rid2 = '11111111-2222-3333-4444-555555555555'
        revisions = {1: {'revision_id': RID, 'shared_id': PROFILE['shared_id'], 'revision': 1, 'profile': PROFILE, 'canonical_checksum': CHECKSUM},
                     2: {'revision_id': rid2, 'shared_id': PROFILE['shared_id'], 'revision': 2, 'profile': profile2, 'canonical_checksum': validate_shared_profile(profile2).canonical_checksum(2)}}
        class Client:
            base_url = 'https://offline.example.test'
            online = True
            def _check(self):
                if not self.online:
                    from generation_studio.shared_character_client import SharedCharacterClientError
                    raise SharedCharacterClientError('unavailable', '41に接続できません')
            def get_revision(self, rid):
                self._check()
                return {'_connection_owner_user_id': 'owner', 'revision': next(r for r in revisions.values() if r['revision_id'] == rid)}
            def get_revision_by_number(self, sid, number):
                self._check()
                return {'_connection_owner_user_id': 'owner', 'revision': revisions[number]}
        client = Client()
        service = SharedCharacterService(factory, client)
        # 旧版を版番号で取得して採用し、更新版は差分確認後に明示採用する。
        first = await service.preview_number(scope, PROFILE['shared_id'], 1)
        assert first['revision']['revision'] == 1 and first['expected_version'] == 0
        adopted = await service.adopt(scope, first['preview_id'], CHECKSUM, 0, 'old-rev-key-0001')
        cid = adopted['connection_id']
        update = await service.preview_number(scope, PROFILE['shared_id'], 2)
        assert [d['field'] for d in update['diff']] == ['appearance'] and update['current_revision'] == 1
        assert (await service.get_adopted(scope, cid, PROFILE['shared_id']))['revision'] == 1  # previewだけでは採用しない
        await service.adopt(scope, update['preview_id'], revisions[2]['canonical_checksum'], 1, 'old-rev-key-0002')
        async with factory() as s:
            async with s.begin():
                await s.execute(text("""INSERT INTO variation_prompt_components
                    (id,workspace_id,project_id,component_kind,role_id,namespace_path,latest_revision_id,created_by_principal_id,handle,aliases_json)
                    VALUES ('vpc_sharedpinfixture',:w,:project,'selectable','character','character/sharedpin','vpcr_sharedpinfixture',:principal,'pin_handle','[]'::jsonb)"""), {'w':scope.workspace_id,'project':scope.project_id,'principal':scope.principal_id})
                await s.execute(text("""INSERT INTO variation_prompt_component_revisions
                    (id,workspace_id,project_id,component_id,revision,label,checksum,created_by_principal_id)
                    VALUES ('vpcr_sharedpinfixture',:w,:project,'vpc_sharedpinfixture',1,'合成テスト太郎',:checksum,:principal)"""), {'w':scope.workspace_id,'project':scope.project_id,'principal':scope.principal_id,'checksum':'d'*64})
        await service.link(scope, cid, PROFILE['shared_id'], 'prompt_component', 'vpc_sharedpinfixture')
        pins = await service.generation_pins(scope, ['vpc_sharedpinfixture', 'vpc_unlinked00'])
        assert [(p['revision'], p['revision_id'], p['name']) for p in pins] == [(2, rid2, '合成テスト太郎')]
        # 41不通でも保存済みの旧版から比較・採用でき、生成pinも旧版になる。
        client.online = False
        saved = (await service.snapshots(scope, cid, PROFILE['shared_id']))['items']
        assert [(i['revision'], i['adopted']) for i in saved] == [(2, True), (1, False)]
        back = await service.preview_snapshot(scope, cid, PROFILE['shared_id'], RID)
        assert back['revision']['revision'] == 1 and [d['field'] for d in back['diff']] == ['appearance']
        await service.adopt(scope, back['preview_id'], CHECKSUM, 2, 'old-rev-key-0003')
        pins = await service.generation_pins(scope, ['vpc_sharedpinfixture'])
        assert [(p['revision'], p['canonical_checksum']) for p in pins] == [(1, CHECKSUM)]
        with pytest.raises(Exception) as exc:
            await service.preview_number(scope, PROFILE['shared_id'], 2)
        assert exc.value.code == 'unavailable'
        # 保存済みsnapshotは書き換えられない。
        async with factory() as s:
            with pytest.raises(Exception):
                async with s.begin(): await s.execute(text("UPDATE shared_character_snapshots SET profile='{}'::jsonb WHERE revision_id=:r"), {'r': RID})
        assert len((await service.snapshots(scope, cid, PROFILE['shared_id']))['items']) == 2
        await engine.dispose()
    asyncio.run(run())
