import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parents[2] / "scripts"


@pytest.fixture(scope="module")
def script():
    # The script imports validate_mig_isolation from its own directory.
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(
            "validate_mps_fault_recovery", SCRIPTS / "validate_mps_fault_recovery.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPTS))
    return module


def test_mps_clients_lists_the_clients_of_every_server(script, monkeypatch):
    answers = {
        "get_server_list": ["100", "200"],
        "get_client_list 100": ["11", "12"],
        "get_client_list 200": [],
    }
    monkeypatch.setattr(script, "_mps_control", answers.__getitem__)

    assert script._mps_clients() == {100: [11, 12], 200: []}


def test_mps_clients_reports_why_it_cannot_read_them(script, monkeypatch):
    def fail(command):
        raise subprocess.CalledProcessError(1, "nvidia-cuda-mps-control")

    monkeypatch.setattr(script, "_mps_control", fail)

    assert "CalledProcessError" in script._mps_clients()["error"]


def test_wait_for_file(script, tmp_path):
    marker = tmp_path / "busy"

    assert script._wait_for_file(str(marker), 0.2) is False
    marker.write_text("1")
    assert script._wait_for_file(str(marker), 0.2) is True
