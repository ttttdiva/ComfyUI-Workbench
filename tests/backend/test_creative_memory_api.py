from __future__ import annotations

from fastapi.testclient import TestClient
from generation_studio.creative_memory import InMemoryCreativeMemoryStore
from generation_studio.domain import MembershipRole, ScopeContext

from apps.api.main import create_app


def _scope(project: str = "prj_creativememoryapi01") -> ScopeContext:
    return ScopeContext(principal_id="prn_creativememoryapi01", session_id="ses_creativememoryapi01",
        workspace_id="wsp_creativememoryapi01", project_id=project, role=MembershipRole.EDITOR)


def test_creative_memory_api_cross_goal_and_correction():
    store = InMemoryCreativeMemoryStore()
    app = create_app(scope=_scope(), creative_memory_store=store)
    with TestClient(app) as client:
        goal = client.post("/api/v1/creative-memory/goals", json={
            "title": "Tokyo rain", "description": "woman walking in rainy Tokyo", "modality": "video",
            "facets": [{"label":"camera push in","canonical":"camera_push_in"},{"label":"identity","canonical":"identity_similarity"}]
        })
        assert goal.status_code == 201, goal.text
        goal_id = goal.json()["goal_id"]
        intervention = client.post("/api/v1/creative-memory/interventions", json={
            "kind":"positive_prompt_fragment","semantic_concept":"camera_push_in","exact_text":"slow cinematic push-in"
        })
        assert intervention.status_code == 201, intervention.text
        iid = intervention.json()["intervention_id"]
        attempt = client.post("/api/v1/creative-memory/attempts", json={
            "goal_id":goal_id,"modality":"video","final_prompt_snapshot":"slow cinematic push-in","intervention_ids":[iid],"context":{"model":"h3"}
        })
        assert attempt.status_code == 201, attempt.text
        aid = attempt.json()["attempt_id"]
        feedback = client.post("/api/v1/creative-memory/feedback", json={
            "goal_id":goal_id,"attempt_id":aid,"raw_text":"寄り方は良い","claims":[{
                "facet":{"label":"camera push in","canonical":"camera_push_in"},"verdict":"positive","text":"寄り方は良い","intervention_ids":[iid]
            }]
        })
        assert feedback.status_code == 201, feedback.text
        old_id = feedback.json()["feedback_id"]
        history = client.get(f"/api/v1/creative-memory/feedback?goal_id={goal_id}")
        assert history.status_code == 200, history.text
        assert history.json()[0]["claims"][0]["canonical"] == "camera_push_in"
        assert history.json()[0]["claims"][0]["verdict"] == "positive"
        goal_b = client.post("/api/v1/creative-memory/goals", json={
            "title":"robot","modality":"video","facets":[{"label":"camera push in","canonical":"camera_push_in"}]
        }).json()
        result = client.post("/api/v1/creative-memory/retrieve", json={"goal_id":goal_b["goal_id"],"modality":"video","model":"h3"})
        assert result.status_code == 200, result.text
        assert result.json()["positive"][0]["intervention_id"] == iid
        correction = client.post(f"/api/v1/creative-memory/feedback/{old_id}/corrections", json={"feedback":{
            "goal_id":goal_id,"attempt_id":aid,"raw_text":"寄りではなくreflectionが良かった","claims":[{
                "facet":{"label":"reflection","canonical":"wet_neon_reflection"},"verdict":"positive","text":"reflectionが良かった","intervention_ids":[iid]
            }]
        }})
        assert correction.status_code == 201, correction.text
        stale = client.post("/api/v1/creative-memory/retrieve", json={"facets":["camera_push_in"]})
        assert stale.status_code == 200
        assert stale.json()["positive"] == []


def test_creative_memory_scope_is_not_shared_between_apps():
    store = InMemoryCreativeMemoryStore()
    with TestClient(create_app(scope=_scope("prj_creativememoryapi01"), creative_memory_store=store)) as first:
        created = first.post("/api/v1/creative-memory/goals", json={"title":"secret project goal","modality":"image"})
        assert created.status_code == 201
        goal_id = created.json()["goal_id"]
    with TestClient(create_app(scope=_scope("prj_creativememoryapi02"), creative_memory_store=store)) as second:
        assert second.get(f"/api/v1/creative-memory/goals/{goal_id}").status_code == 404
        assert second.get("/api/v1/creative-memory/goals").json() == []


def test_deprecated_memory_is_not_returned_by_api():
    store = InMemoryCreativeMemoryStore()
    with TestClient(create_app(scope=_scope(), creative_memory_store=store)) as client:
        goal = client.post("/api/v1/creative-memory/goals", json={"title":"hair","modality":"image","facets":[{"label":"hair","canonical":"hair"}]}).json()
        intervention = client.post("/api/v1/creative-memory/interventions", json={"kind":"positive_prompt_fragment","semantic_concept":"hair","exact_text":"wispy hair"}).json()
        attempt = client.post("/api/v1/creative-memory/attempts", json={"goal_id":goal["goal_id"],"modality":"image","intervention_ids":[intervention["intervention_id"]]}).json()
        client.post("/api/v1/creative-memory/feedback", json={"goal_id":goal["goal_id"],"attempt_id":attempt["attempt_id"],"raw_text":"good hair","claims":[{"facet":{"label":"hair","canonical":"hair"},"verdict":"positive","intervention_ids":[intervention["intervention_id"]]}]})
        assert client.patch(f"/api/v1/creative-memory/interventions/{intervention['intervention_id']}", json={"do_not_use":True}).status_code == 200
        result = client.post("/api/v1/creative-memory/retrieve", json={"facets":["hair"]})
        assert result.status_code == 200
        assert result.json()["positive"] and all(item.get("intervention_id") is None for item in result.json()["positive"])


def test_lesson_merge_split_scope_and_soft_delete_preserve_sources():
    store = InMemoryCreativeMemoryStore()
    with TestClient(create_app(scope=_scope(), creative_memory_store=store)) as client:
        goal = client.post("/api/v1/creative-memory/goals", json={"title":"camera lesson","modality":"video","facets":[{"label":"camera","canonical":"camera_push_in"}]}).json()
        intervention = client.post("/api/v1/creative-memory/interventions", json={"kind":"positive_prompt_fragment","semantic_concept":"camera_push_in","exact_text":"slow push-in"}).json()
        attempt = client.post("/api/v1/creative-memory/attempts", json={"goal_id":goal["goal_id"],"modality":"video","intervention_ids":[intervention["intervention_id"]]}).json()
        client.post("/api/v1/creative-memory/feedback", json={"goal_id":goal["goal_id"],"attempt_id":attempt["attempt_id"],"raw_text":"camera good","claims":[{"facet":{"label":"camera","canonical":"camera_push_in"},"verdict":"positive","intervention_ids":[intervention["intervention_id"]]}]})
        detail = client.get(f"/api/v1/creative-memory/interventions/{intervention['intervention_id']}/memory").json()
        evidence_id = detail["evidence"][0]["evidence_id"]
        first = client.post("/api/v1/creative-memory/lessons", json={"statement":"slow push-in helps","facet_canonicals":["camera_push_in"],"supporting_evidence_ids":[evidence_id]}).json()
        second = client.post("/api/v1/creative-memory/lessons", json={"statement":"camera approach is reusable","facet_canonicals":["camera_push_in"],"supporting_evidence_ids":[evidence_id]}).json()

        merged_response = client.post("/api/v1/creative-memory/lessons/merge", json={"lesson_ids":[first["lesson_id"],second["lesson_id"]],"statement":"slow camera approach has reusable evidence"})
        assert merged_response.status_code == 201, merged_response.text
        merged = merged_response.json()["lesson"]
        assert merged["provenance"] == {"operation":"merge","source_lesson_ids":[first["lesson_id"],second["lesson_id"]]}
        rows = {row["lesson_id"]: row for row in client.get("/api/v1/creative-memory/lessons").json()}
        assert rows[first["lesson_id"]]["status"] == "active" and rows[second["lesson_id"]]["status"] == "active"

        split_response = client.post(f"/api/v1/creative-memory/lessons/{merged['lesson_id']}/split", json={"parts":[{"statement":"camera motion lesson"},{"statement":"cinematic approach lesson"}]})
        assert split_response.status_code == 201, split_response.text
        children = split_response.json()["lessons"]
        assert len(children) == 2
        assert all(child["provenance"]["operation"] == "split" for child in children)
        assert all(child["supporting_evidence_ids"] == [evidence_id] for child in children)

        scope_patch = client.patch(f"/api/v1/creative-memory/lessons/{children[0]['lesson_id']}", json={"memory_scope":{"kind":"model","ref_id":"model-h3"}})
        assert scope_patch.status_code == 200, scope_patch.text
        assert scope_patch.json()["memory_scope"] == {"kind":"model","ref_id":"model-h3"}

        deleted = client.delete(f"/api/v1/creative-memory/lessons/{children[1]['lesson_id']}")
        assert deleted.status_code == 200 and deleted.json()["hard_deleted"] is False
        assert deleted.json()["lesson"]["status"] == "deprecated"
        assert deleted.json()["lesson"]["do_not_use"] is True
        # The source Evidence is still visible after deleting derived knowledge from reuse.
        assert client.get(f"/api/v1/creative-memory/interventions/{intervention['intervention_id']}/memory").json()["evidence"]
