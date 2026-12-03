"""tags.gallery 取得結果の変換と CLI。"""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

from generation_studio.tag_dictionary import parse_tag_import
from generation_studio.tag_sources.tags_gallery import convert_tags_gallery

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "import-tags-gallery.py"


def sample():
    return {"retrieved_at": "2026-11-03T00:00:00Z", "tags": [
        {"tag": "Bee (Deadflow)", "slug": "bee_(deadflow)", "category": "artist", "aliases": ["noconol"],
         "models": {"v5": {"post_count": 1106, "top_score": 685, "up": 155, "down": 0, "images": ["v5"]},
                    "v4-5": {"post_count": 1200, "top_score": 200, "up": 3, "down": 1, "images": []}}},
        {"tag": "Bee (Deadflow)", "slug": "bee_(deadflow)", "category": "hair", "models": {}},
    ]}


def test_convert_tags_gallery():
    first, second = convert_tags_gallery(sample())
    assert (first["name"], first["category"], first["post_count"], first["aliases"]) == ("bee_(deadflow)", "artist", 1200, ["noconol"])
    metadata = first["sources"]["tags_gallery"]
    assert metadata["url"] == "https://tags.gallery/artist/bee_(deadflow)"
    assert metadata["models"]["v5"]["has_sample"] is True
    assert metadata["models"]["v4_5"]["has_sample"] is False
    assert metadata["retrieved_at"] == "2026-11-03T00:00:00Z"
    assert second["category"] == "general"
    rows, errors, skipped = parse_tag_import(json.dumps([first, second]), "json")
    assert len(rows) == 2 and not errors and skipped == 0
    assert rows[0][1].sources["tags_gallery"] == metadata


def test_cli_dry_run(tmp_path):
    path = tmp_path / "tags.json"
    path.write_text(json.dumps(sample()), encoding="utf-8")
    result = subprocess.run([sys.executable, str(SCRIPT), str(path), "--dry-run", "--api-base-url", "http://127.0.0.1:1"], capture_output=True, text=True, check=True, cwd=ROOT)
    assert json.loads(result.stdout) == {"entries": 2, "unique_names": 1, "duplicate_rows": 1, "alias_name_matches": 0, "chunks": 1}


def test_chunk_limits(monkeypatch):
    spec = importlib.util.spec_from_file_location("tags_gallery_cli", SCRIPT)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli, "MAX_IMPORT_ROWS", 2)
    monkeypatch.setattr(cli, "MAX_IMPORT_BYTES", 32)
    batches = cli.chunks([{"name": "あ"}] * 5)
    assert [len(json.loads(batch)) for batch in batches] == [2, 2, 1]
    assert all(len(batch.encode("utf-8")) <= 32 for batch in batches)


def test_negative_top_score_is_kept():
    payload = sample()
    payload["tags"][0]["models"]["v5"]["top_score"] = -4
    first, _ = convert_tags_gallery(payload)
    assert first["sources"]["tags_gallery"]["models"]["v5"]["top_score"] == -4
    payload["tags"][0]["models"]["v5"]["up"] = -1
    try:
        convert_tags_gallery(payload)
    except ValueError as exc:
        assert "up" in str(exc)
    else:
        raise AssertionError("up の負値は拒否する")


def test_cli_partial_failure_returns_nonzero(tmp_path, monkeypatch, capsys):
    import io

    spec = importlib.util.spec_from_file_location("tags_gallery_cli_failure", SCRIPT)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    path = tmp_path / "tags.json"
    path.write_text(json.dumps(sample()), encoding="utf-8")
    calls = []

    def fake_urlopen(request, context=None):
        calls.append(json.loads(request.data))
        return io.BytesIO(json.dumps({"imported": 1, "merged": 0, "alias_merged": 0, "skipped": 1, "errors": ["row 2: invalid"]}).encode())

    monkeypatch.setattr(cli, "urlopen", fake_urlopen)
    assert cli.main([str(path)]) == 1
    assert len(calls) == 1 and calls[0]["format"] == "json"
    result = json.loads(capsys.readouterr().out)
    assert result["imported"] == 1 and result["skipped"] == 1
    assert result["errors"] == ["row 2: invalid"]
