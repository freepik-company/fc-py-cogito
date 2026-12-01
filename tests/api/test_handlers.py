import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cogito.api.handlers import create_health_check_handler
from cogito.core.utils import readiness_context


def _call_health_check(readiness_file: str):
    handler = create_health_check_handler(readiness_file)
    return asyncio.run(handler(MagicMock()))


def test_health_check_returns_ok_when_readiness_file_is_ready(tmp_path):
    readiness_file = tmp_path / "readiness.lock"
    readiness_file.write_text("ready")

    response = _call_health_check(str(readiness_file))

    assert response.status_code == 200
    assert json.loads(response.body) == {"status": "OK"}


def test_health_check_returns_503_when_readiness_file_is_missing(tmp_path):
    readiness_file = tmp_path / "readiness.lock"

    response = _call_health_check(str(readiness_file))

    assert response.status_code == 503
    assert json.loads(response.body) == {
        "status": "ERROR",
        "message": "Service is not ready",
    }


def test_health_check_returns_503_when_readiness_file_content_is_invalid(tmp_path):
    readiness_file = tmp_path / "readiness.lock"
    readiness_file.write_text("not-ready")

    response = _call_health_check(str(readiness_file))

    assert response.status_code == 503


def test_health_check_returns_503_when_readiness_file_is_a_directory(tmp_path):
    readiness_file = tmp_path / "readiness.lock"
    readiness_file.mkdir()

    response = _call_health_check(str(readiness_file))

    assert response.status_code == 503


def test_health_check_expands_env_vars_in_readiness_file_path(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "readiness.lock").write_text("ready")

    response = _call_health_check("$HOME/readiness.lock")

    assert response.status_code == 200


def test_health_check_expands_user_home_in_readiness_file_path(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "readiness.lock").write_text("ready")

    response = _call_health_check("~/readiness.lock")

    assert response.status_code == 200


def test_health_check_follows_readiness_context_lifecycle(tmp_path):
    readiness_file = str(tmp_path / "readiness.lock")

    assert _call_health_check(readiness_file).status_code == 503

    with readiness_context(readiness_file):
        assert _call_health_check(readiness_file).status_code == 200

    assert _call_health_check(readiness_file).status_code == 503


class FakeSupervisor:
    def __init__(self, available, busy=False):
        self._workers = [
            SimpleNamespace(
                spec=SimpleNamespace(name=name),
                is_available=lambda up=up: up,
            )
            for name, up in available.items()
        ]
        self._busy = busy

    def __iter__(self):
        return iter(self._workers)

    def is_ready(self):
        return not self._busy and all(w.is_available() for w in self._workers)


@pytest.mark.parametrize(
    "file_content, available, busy, status",
    [
        ("ready", {"a": True, "b": True}, False, 200),
        ("ready", {"a": True, "b": False}, False, 503),
        # A GPU fault restart under way, even with every worker still up.
        ("ready", {"a": True, "b": True}, True, 503),
        (None, {"a": True, "b": True}, False, 503),
    ],
)
def test_health_check_in_worker_mode_aggregates_every_predictor(
    tmp_path, file_content, available, busy, status
):
    readiness_file = tmp_path / "readiness.lock"
    if file_content is not None:
        readiness_file.write_text(file_content)
    handler = create_health_check_handler(
        str(readiness_file), FakeSupervisor(available, busy)
    )

    response = asyncio.run(handler(MagicMock()))

    assert response.status_code == status
    body = json.loads(response.body)
    assert body["status"] == ("OK" if status == 200 else "ERROR")
    assert body["predictors"] == {
        name: "ready" if up else "unavailable" for name, up in available.items()
    }
