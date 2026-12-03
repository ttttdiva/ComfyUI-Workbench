from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.novel_manga_v5 import (
    LAYOUTS,
    NovelMangaV5Error,
    adopt_candidate,
    build_api_body,
    generate_from_markdown,
    novel_to_markdown,
    parse_prompt_markdown,
)
from generation_studio.queue import InMemoryRunQueue
from generation_studio.security import FakeScopeResolver

from apps.api.main import create_app

ROOT = Path(__file__).resolve().parents[2]
NOVEL = """灯りの落ちたカウンターに、二十八歳の女と三十二歳の男が並んで座っていた。女はブラウス姿で、男はシャツの袖をまくっている。
女「今日はこれでいい」
男はカップから手を離し、女の顔を見た。
男「分かった。それで頼む」
女は小さく息を吐いた。
女「じゃあ、奥の席にしよう」
"""


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def test_novel_text_becomes_script_and_v5_prompt_without_coordinates_in_the_script() -> None:
    bundle = novel_to_markdown(NOVEL, title="カウンター")
    script = bundle["script_markdown"]
    prompt = bundle["prompt_markdown"]
    assert bundle["page_count"] >= 2
    assert all(left != right for left, right in zip(bundle["layouts"], bundle["layouts"][1:], strict=False))
    assert "adult-novel-manga-v5" in script
    assert "| pin |" not in script
    assert "center.x" not in script
    quotes = [line.split("「", 1)[1].split("」", 1)[0] for line in script.splitlines() if "「" in line and "」" in line]
    assert quotes == ["今日はこれでいい", "分かった。それで頼む", "じゃあ、奥の席にしよう"]
    assert "並んで座っていた" not in "".join(quotes)
    assert "女: ブラウス" in script
    assert "男: シャツ" in script
    assert "女 → 男" in script
    pages = parse_prompt_markdown(prompt)
    assert [page.number for page in pages] == list(range(1, len(pages) + 1))
    for page in pages:
        assert page.layout in LAYOUTS
        assert page.geometry not in {"2koma", "3koma", "4koma"}
        assert page.position_source == "table"
        body = build_api_body(page, seed=7)
        assert body["model"] == "nai-diffusion-5-full"
        assert body["parameters"]["width"] == 832
        assert body["parameters"]["height"] == 1216
        assert body["parameters"]["steps"] == 23
        assert body["parameters"]["scale"] == 5
        assert body["parameters"]["sampler"] == "k_euler_ancestral"
        assert body["parameters"]["qualityToggle"] is False
        assert body["parameters"]["ucPreset"] == 4
        assert body["parameters"]["n_samples"] == 1
        by_panel: dict[int, list[tuple[int, int]]] = {}
        for card in page.cards:
            assert "x=" not in card.tags
            center = page.centers[card.pin]
            percent = (round(center[0] * 100), round(center[1] * 100))
            assert center == (percent[0] / 100, percent[1] / 100)
            by_panel.setdefault(card.panel, []).append(percent)
            if card.dialogue:
                caption = next(
                    item["char_caption"]
                    for item in body["parameters"]["v4_prompt"]["caption"]["char_captions"]
                    if item["char_caption"].endswith(card.dialogue) or f"Text: {card.dialogue}" in item["char_caption"]
                )
                assert f"Text: {card.dialogue}" in caption
                assert "「" not in caption
        for points in by_panel.values():
            for index, point in enumerate(points):
                for earlier in points[:index]:
                    assert max(abs(point[0] - earlier[0]), abs(point[1] - earlier[1])) >= 15


def test_published_layout_pins_and_minor_or_real_person_refusal() -> None:
    assert LAYOUTS["縦2（上大）"].pins == ((50, 32), (50, 82))
    assert LAYOUTS["縦2（下大）"].pins == ((50, 18), (50, 68))
    assert LAYOUTS["上大＋下2"].pins == ((50, 28), (75, 78), (25, 78))
    assert LAYOUTS["縦3（中大）"].pins == ((50, 12), (50, 48), (50, 88))
    assert LAYOUTS["縦4"].pins == ((50, 12), (50, 37), (50, 62), (50, 88))
    assert LAYOUTS["2×2"].pins == ((75, 25), (25, 25), (75, 75), (25, 75))
    assert LAYOUTS["左2＋右縦長＋下横長"].pins == ((22, 22), (22, 48), (72, 35), (50, 85))
    single = novel_to_markdown("二十八歳の女が夜のカウンターに一人で座っている。", title="挿絵")
    assert single["layouts"] == ["挿絵"]
    for sample in ("十七歳の女が話す。", "17 years old girl", "高校生の男", "実写の本人を描く"):
        try:
            novel_to_markdown(sample)
        except NovelMangaV5Error:
            continue
        raise AssertionError(sample)
    allowed = novel_to_markdown("実在の人物とは無関係な、二十八歳の女。\n女「今夜はここまで」\n")
    assert allowed["page_count"] >= 1


def test_dry_run_skip_existing_and_adopt_do_not_call_the_network(tmp_path: Path) -> None:
    bundle = novel_to_markdown(NOVEL, title="カウンター")
    prompt = tmp_path / "story.nai-v5.md"
    prompt.write_text(bundle["prompt_markdown"], encoding="utf-8")
    calls: list[str] = []

    def poster(body: dict, token: str) -> bytes:
        calls.append(token)
        assert body["parameters"]["n_samples"] == 1
        return f"png-{len(calls)}".encode()

    dry = generate_from_markdown(
        bundle["prompt_markdown"],
        prompt,
        dry_run=True,
        out_root=tmp_path / "generated",
        token="pst-do-not-print",
        poster=poster,
    )
    assert calls == []
    encoded = json.dumps(dry)
    assert "pst-do-not-print" not in encoded
    assert "Bearer " not in encoded
    assert all(item["action"] == "dry-run" for item in dry["pages"])
    assert any(item["position_source"] == "table" for item in dry["pages"])

    first = generate_from_markdown(
        bundle["prompt_markdown"],
        prompt,
        page=1,
        count=1,
        out_root=tmp_path / "generated",
        token="test-token",
        poster=poster,
        seed=11,
    )
    assert len(calls) == 1
    page_path = tmp_path / "generated" / "story.nai-v5" / "page-01.png"
    assert page_path.read_bytes() == b"png-1"
    assert first["pages"][0]["action"] == "wrote"

    resumed = generate_from_markdown(
        bundle["prompt_markdown"],
        prompt,
        skip_existing=True,
        out_root=tmp_path / "generated",
        token="test-token",
        poster=poster,
        seed=12,
    )
    assert resumed["pages"][0]["skip"] is True
    assert calls[-1] == "test-token"
    assert page_path.read_bytes() == b"png-1"
    assert len(calls) == bundle["page_count"]

    before = len(calls)
    candidates = generate_from_markdown(
        bundle["prompt_markdown"],
        prompt,
        page=1,
        count=3,
        skip_existing=True,
        out_root=tmp_path / "generated",
        token="test-token",
        poster=poster,
        seed=21,
    )
    assert len(calls) == before + 3
    assert page_path.read_bytes() == b"png-1"
    assert [item["kind"] for item in candidates["pages"]] == ["candidate", "candidate", "candidate"]
    again = generate_from_markdown(
        bundle["prompt_markdown"],
        prompt,
        page=1,
        count=3,
        skip_existing=True,
        out_root=tmp_path / "generated",
        token="test-token",
        poster=poster,
    )
    assert len(calls) == before + 3
    assert all(item["skip"] for item in again["pages"])
    adopted = adopt_candidate(stem="story.nai-v5", page=1, take=2, out_root=tmp_path / "generated")
    chosen = (tmp_path / "generated" / "story.nai-v5" / "page-01.candidate-2.png").read_bytes()
    assert adopted.read_bytes() == chosen
    assert chosen != b"png-1"
    note = (tmp_path / "generated" / "story.nai-v5" / "page-01.adopted.txt").read_text(encoding="utf-8")
    assert note == "take=2\n"


def test_cli_dry_run_prints_no_token(tmp_path: Path) -> None:
    bundle = novel_to_markdown(NOVEL, title="カウンター")
    prompt = tmp_path / "story.nai-v5.md"
    prompt.write_text(bundle["prompt_markdown"], encoding="utf-8")
    env = os.environ.copy()
    env["NOVELAI_PERSISTENT_API_TOKEN"] = "pst-cli-secret-value"
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "nai_generate.py"), "--dry-run", str(prompt)],
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "pst-cli-secret-value" not in completed.stdout
    assert "pst-cli-secret-value" not in completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["dry_run"] is True
    assert payload["token_required"] is False
    assert payload["pages"][0]["position_source"] == "table"
    missing = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "nai_generate.py"), str(prompt)],
        cwd=tmp_path,
        env={key: value for key, value in env.items() if key != "NOVELAI_PERSISTENT_API_TOKEN"},
        check=False,
        capture_output=True,
        text=True,
    )
    assert missing.returncode == 2
    assert "templates/nai-api.env.example" in missing.stderr
    assert "pst-cli-secret-value" not in missing.stderr


def test_novel_to_v5_api_accepts_novel_text_and_refuses_minors() -> None:
    scope = _scope()
    client = TestClient(
        create_app(
            queue=InMemoryRunQueue(),
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
        )
    )
    response = client.post(
        "/api/v1/manga/novel-to-v5",
        json={
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "title": "カウンター",
            "novel_text": NOVEL,
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["audience"] == "fictional-adults-only"
    assert payload["page_count"] >= 2
    assert "今日はこれでいい" in payload["script_markdown"]
    assert "nai-diffusion-5-full" in payload["prompt_markdown"]
    assert "pst-" not in response.text
    refused = client.post(
        "/api/v1/manga/novel-to-v5",
        json={"workspace_id": scope.workspace_id, "project_id": scope.project_id, "novel_text": "十五歳の少女が教室にいる。"},
    )
    assert refused.status_code == 422
    capability = client.get("/api/v1/manga/capabilities")
    assert capability.json()["novel_to_v5"]["endpoint"] == "/api/v1/manga/novel-to-v5"
    assert capability.json()["panel_strategy"] == "individual_panels_then_rtl_2x2"
