"""失敗した fixture setup がプロセス全体の状態を残さないことを確認する。"""

import socket
import unittest
from unittest.mock import AsyncMock, patch

from sqlalchemy import event

from tests.h3_contract import test_h3_official_alias_profile_codec as codec


def _socket_functions():
    return socket.socket.connect, socket.socket.connect_ex, socket.create_connection


def test_missing_test_dir_restores_socket_guards():
    original = _socket_functions()
    case = codec.CodecTests("test_saved_reloaded_canvas_defaults")
    result = unittest.TestResult()

    case.run(result)

    assert len(result.errors) == 1
    assert "test_dir" in result.errors[0][1]
    assert all(current is before for current, before in zip(_socket_functions(), original))


def test_failed_engine_setup_disposes_and_removes_listeners(tmp_path):
    original = _socket_functions()
    listeners = []
    real_listen = event.listen

    def listen(target, name, callback):
        real_listen(target, name, callback)
        if (target is codec.RunEvent or target is codec.OutboxEvent) and name == "before_insert":
            listeners.append((target, name, callback))

    class BrokenEngine:
        dispose = AsyncMock()

        def begin(self):
            raise RuntimeError("forced setup failure")

    engine = BrokenEngine()
    case = codec.CodecTests("test_saved_reloaded_canvas_defaults")
    case.test_dir = tmp_path
    result = unittest.TestResult()
    with patch.object(codec, "create_async_engine", return_value=engine), patch.object(
        event, "listen", side_effect=listen
    ):
        case.run(result)

    assert len(result.errors) == 1
    assert "forced setup failure" in result.errors[0][1]
    assert len(listeners) == 2
    assert all(not event.contains(*listener) for listener in listeners)
    engine.dispose.assert_awaited_once()
    assert all(current is before for current, before in zip(_socket_functions(), original))
