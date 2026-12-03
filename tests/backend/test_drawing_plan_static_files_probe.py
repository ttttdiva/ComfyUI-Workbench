"""StaticFiles同居時のPOST endpoint誤判定の回帰。合成のみ。

実環境の web 入口は製品 App の後ろに StaticFiles を mount する。
その状態で GET /plan, /prepare, /execute は StaticFiles の 404
(plain text "Not Found") になるが、POST は API ルートが先に照合
されるため到達する。UI のプローブが 404 だけで未登録と誤判定しない
ことと、POST が実際に API ルートで処理されることを確認する。
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from fastapi.staticfiles import StaticFiles

from tests.backend.test_drawing_plan_main_wiring_review import _fixture


def test_static_files_does_not_shadow_drawing_plan_post_routes(monkeypatch):
    with tempfile.TemporaryDirectory(prefix="drawing-plan-static-review-") as temp:
        monkeypatch.setenv("GENERATION_STUDIO_DATABASE_URL", "")
        monkeypatch.setenv("GENERATION_STUDIO_CAS_ROOT", str(Path(temp) / "cas"))
        client, sequence_id, _, _, requests = _fixture()
        web = Path(temp) / "web"
        web.mkdir()
        (web / "index.html").write_text("<html>synthetic</html>")
        base = f"/api/v1/sequences/{sequence_id}/drawing-plan"
        suffixes = ["/plan", "/prepare", "/execute"]
        before = {suffix: client.get(base + suffix).status_code for suffix in suffixes}
        assert all(status == 405 for status in before.values())

        client.app.mount("/", StaticFiles(directory=web, html=True), name="synthetic-web")
        paths = client.get("/openapi.json").json()["paths"]
        registered = {
            suffix: "post" in paths.get("/api/v1/sequences/{sequence_id}/drawing-plan" + suffix, {})
            for suffix in suffixes
        }
        assert all(registered.values())
        # 404 になっても、登録済みであることに変わりはない。実環境の 404 は
        # FastAPI 既定の {"detail": "Not Found"} ではなく製品 App の envelope
        # ({"error": {"code": "not_found", ...}}) になるため、UI のプローブは
        # これを未登録の証拠にしない (unknown = 未確定)。
        after = {suffix: client.get(base + suffix).status_code for suffix in suffixes}
        assert all(status == 404 for status in after.values())
        for suffix in suffixes:
            try:
                detail = json.loads(client.get(base + suffix).text).get("detail")
            except ValueError:
                detail = None
            assert detail != "Not Found"
        # POST は API ルートが StaticFiles より先に照合される。不正 payload は
        # 422 で API ルートが応答し、生成はキューされない。
        invalid = client.post(base + "/plan", json={})
        assert invalid.status_code == 422, invalid.text
        assert requests == []
        # 未登録 path への POST は 405。クライアントはこれを未登録の証拠にする。
        bogus = client.post(base + "/bogus", json={})
        assert bogus.status_code == 405, bogus.text
        assert requests == []
        # 存在しない sequence への POST は 404 envelope。未登録 path の 404 と
        # 区別できないため、クライアントはこれを未登録の証拠にしない。
        missing = client.post(
            "/api/v1/sequences/no-such-seq/drawing-plan/plan",
            json={"source_ranges": [{"episode_id": "ep1", "start": 0, "end": 1}]},
        )
        assert missing.status_code == 404, missing.text
        assert requests == []
        assert client.get(base).status_code == 200
