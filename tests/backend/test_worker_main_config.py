from __future__ import annotations

import pytest

from apps.worker import main as worker_main


@pytest.mark.parametrize("value", ["", "   "])
def test_worker_config_tolerates_empty_max_poll_seconds(monkeypatch, value):
    # 以前は float('') で worker 起動が ValueError になり freeze した。
    monkeypatch.setenv("GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS", value)
    assert worker_main._worker_max_poll_seconds() == 1800.0


def test_worker_config_max_poll_seconds_reads_explicit_and_default(monkeypatch):
    monkeypatch.setenv("GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS", "42.5")
    assert worker_main._worker_max_poll_seconds() == 42.5
    monkeypatch.delenv("GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS", raising=False)
    assert worker_main._worker_max_poll_seconds() == 1800.0
