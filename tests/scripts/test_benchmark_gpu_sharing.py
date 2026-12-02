import http.client
import importlib.util
import os
import signal
import subprocess
import threading
import time
import types
from pathlib import Path

import pytest
import yaml

from cogito.core.config.file import ConfigFile

SCRIPT = Path(__file__).parents[2] / "scripts" / "benchmark_gpu_sharing.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("benchmark_gpu_sharing", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _metrics(**overrides):
    metrics = {
        "requests": 10,
        "errors": 0,
        "oom": 0,
        "p50_ms": 100.0,
        "p95_ms": 120.0,
        "p99_ms": 130.0,
        "rps": 10.0,
        "restarted": False,
        "vram_max_observed_mb": 2000,
        "torch_peak_reserved_mb": 1800,
        "cap_mb": None,
        "gpu_compute": None,
    }
    return {**metrics, **overrides}


@pytest.mark.parametrize("scenario", ["shared-2", "shared-3", "dedicated-vit_b_16"])
def test_build_config_is_a_valid_config_v2(script, scenario, tmp_path):
    config = script.build_config(script.SCENARIOS[scenario], 2, 8765, "/tmp/ready")
    path = tmp_path / "cogito.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))

    loaded = ConfigFile.load_from_file(str(path))

    assert loaded.config_version == 2
    predictors = loaded.cogito.get_predictors
    assert [predictor.name for predictor in predictors] == list(
        script.SCENARIOS[scenario]
    )
    assert sum(p.get_resources.gpus for p in predictors) <= 1
    assert all(p.get_threads == 2 for p in predictors)


def test_shared_scenarios_cap_every_predictor(script):
    for scenario in ("shared-2", "shared-3"):
        for resources in script.SCENARIOS[scenario].values():
            assert resources["gpu_memory"] and resources["gpu_compute"]


def test_percentile_interpolates(script):
    assert script.percentile([4, 1, 3, 2], 50) == 2.5
    assert script.percentile([1, 2, 3, 4, 5], 95) == pytest.approx(4.8)
    assert script.percentile([7], 99) == 7
    assert script.percentile([], 50) is None


def test_summarize_counts_errors_but_measures_successes(script):
    summary = script.summarize([10, 20, 30], errors=2, oom=1, duration=2)

    assert summary["requests"] == 5
    assert summary["errors"] == 2
    assert summary["oom"] == 1
    assert summary["p50_ms"] == 20
    assert summary["rps"] == 1.5


def test_aggregate_takes_medians_totals_and_maxima(script):
    runs = [
        {
            "predictors": {"a": _metrics(p50_ms=p50, errors=e, vram_max_observed_mb=v)},
            "device_vram_max_observed_mb": d,
        }
        for p50, e, v, d in [
            (100, 0, 2000, 5000),
            (300, 1, None, 6000),
            (110, 0, 2100, 5500),
        ]
    ]

    merged = script.aggregate(runs)

    assert merged["predictors"]["a"]["p50_ms"] == 110
    assert merged["predictors"]["a"]["errors"] == 1
    assert merged["predictors"]["a"]["requests"] == 30
    # None (N/A, e.g. under MPS) is skipped, never read as zero.
    assert merged["predictors"]["a"]["vram_max_observed_mb"] == 2100
    assert merged["device_vram_max_observed_mb"] == 6000


def test_aggregate_keeps_unknown_memory_unknown(script):
    runs = [
        {
            "predictors": {"a": _metrics(vram_max_observed_mb=None)},
            "device_vram_max_observed_mb": None,
        }
    ]

    merged = script.aggregate(runs)

    assert merged["predictors"]["a"]["vram_max_observed_mb"] is None


def test_compare_divides_shared_by_dedicated(script):
    scenarios = {
        "dedicated-a": {"predictors": {"a": _metrics(p50_ms=100, rps=20)}},
        "shared-2": {"predictors": {"a": _metrics(p50_ms=150, rps=10)}},
    }

    assert script.compare(scenarios) == {
        "shared-2": {"a": {"p50_ratio": 1.5, "rps_ratio": 0.5}}
    }


def test_overshoot_checks_pass(script):
    detail = (
        "Predictor resnet50 ran out of GPU memory (cap: 6900MB per device): "
        "CUDA out of memory."
    )
    checks = script.overshoot_checks(
        "resnet50",
        6900,
        (500, {"detail": detail}),
        {"vit_b_16": _metrics()},
        (200, {}),
        restarted=False,
    )

    assert all(checks.values())


def test_overshoot_checks_fail_on_a_sibling_error_and_a_wrong_cap(script):
    checks = script.overshoot_checks(
        "resnet50",
        6900,
        (500, {"detail": "Predictor resnet50 ran out of GPU memory (cap: 1MB …)"}),
        {"vit_b_16": _metrics(errors=1)},
        (200, {}),
        restarted=False,
    )

    assert not checks["its detail names the predictor and its cap"]
    assert not checks["siblings answer every request"]


def test_failures_lists_errors_restarts_and_overshoot(script):
    report = {
        "scenarios": {
            "shared-2": {"predictors": {"a": _metrics(errors=2, restarted=True)}}
        },
        "overshoot": {"checks": {"no worker restarted": False}},
    }

    assert script.failures(report) == [
        "shared-2/a: 2 failed requests",
        "shared-2/a: worker restarted",
        "overshoot: no worker restarted",
    ]


def _report(mps):
    return {
        "mps": mps,
        "gpu": {"name": "NVIDIA L4"},
        "repeats": 3,
        "duration": 30,
        "concurrency": 2,
        "threads": 2,
        "scenarios": {
            "dedicated-a": {
                "predictors": {"a": _metrics()},
                "device_vram_max_observed_mb": 3000,
            },
            "shared-2": {
                "predictors": {
                    "a": _metrics(
                        cap_mb=9200, gpu_compute=50, vram_max_observed_mb=None
                    )
                },
                "device_vram_max_observed_mb": 7000,
            },
        },
        "overshoot": {
            "target": "a",
            "response": {"detail": "Predictor a ran out of GPU memory"},
            "checks": {"overshooting request is a 500": True},
        },
    }


def test_render_table_marks_unknown_memory_and_unenforced_compute(script):
    table = script.render_table([_report(False), _report(True)])

    assert "Without CUDA MPS (degraded mode)" in table
    assert "9200 MB (PyTorch-only), compute not enforced (no MPS)" in table
    assert "With CUDA MPS" in table
    assert "9200 MB (hard), 50% compute" in table
    assert "| N/A |" in table
    assert "| 1.0x | 1.0x |" in table
    assert "✅ overshooting request is a 500" in table


def test_attempt_records_a_failing_run_and_goes_on(script):
    report = {}

    def crash():
        raise KeyError("pid")

    assert script.attempt(report, "run 1/3: shared-2", crash) is None
    assert script.attempt(report, "run 1/3: shared-3", lambda: {"ok": 1}) == {"ok": 1}
    assert report["errors"] == ["run 1/3: shared-2: KeyError: 'pid'"]


def test_failures_and_table_list_runs_that_failed(script):
    report = {**_report(True), "errors": ["overshoot: RuntimeError: died"]}

    assert script.failures(report)[0] == "overshoot: RuntimeError: died"
    assert "❌ overshoot: RuntimeError: died" in script.render_table([report])


def test_render_table_without_overshoot_result(script):
    table = script.render_table([{**_report(True), "overshoot": None}])

    assert "Induced OOM" not in table


def test_load_counts_only_requests_finished_before_the_deadline(script, monkeypatch):
    def slow_request(port, method, path, body=None, timeout=300):
        time.sleep(0.15)
        return 200, {"result": {"peak_reserved_mb": 10}}

    monkeypatch.setattr(script, "_request", slow_request)

    loaded = script._load(0, ["a"], concurrency=1, duration=0.4)

    # Requests end at 0.15, 0.30 and 0.45 s: the third ends after the deadline.
    assert len(loaded["a"]["latencies"]) == 2


def test_wait_group_gone_waits_for_every_process_in_the_group(script):
    # The group leader exits at once; its child keeps the group alive.
    process = subprocess.Popen(["sh", "-c", "sleep 30 &"], start_new_session=True)
    process.wait()

    assert not script._wait_group_gone(process, 0.5)
    os.killpg(process.pid, signal.SIGTERM)
    assert script._wait_group_gone(process, 5)


def test_failures_count_warmup_errors_and_the_overshoot_target(script):
    report = {
        "scenarios": {
            "shared-2": {"predictors": {"a": _metrics(warmup_errors=1)}},
        },
        "overshoot": {
            "run": {
                "predictors": {
                    "resnet50": _metrics(errors=1),
                    "b": _metrics(),
                }
            },
            "checks": {"siblings answer every request": True},
        },
    }

    assert script.failures(report) == [
        "shared-2/a: 1 failed warm-up requests",
        "overshoot/resnet50: 1 failed requests",
    ]


def test_aggregate_sums_warmup_errors(script):
    runs = [
        {
            "predictors": {"a": _metrics(warmup_errors=2)},
            "device_vram_max_observed_mb": 1,
        },
        {"predictors": {"a": _metrics()}, "device_vram_max_observed_mb": 1},
    ]

    assert script.aggregate(runs)["predictors"]["a"]["warmup_errors"] == 2


@pytest.mark.parametrize(
    "error",
    [
        http.client.IncompleteRead(b"partial"),
        http.client.RemoteDisconnected("closed"),
        ValueError("not JSON"),
    ],
)
def test_request_turns_any_failure_into_an_error_response(script, monkeypatch, error):
    def urlopen(request, timeout):
        raise error

    monkeypatch.setattr(script.urllib.request, "urlopen", urlopen)

    status, body = script._request(0, "GET", "/health-check")

    assert status is None
    assert type(error).__name__ in body["detail"]


def test_load_counts_a_200_without_a_result_as_an_error(script, monkeypatch):
    responses = iter([(200, ["not", "a", "dict"]), (None, {"detail": "boom"})])

    def request(port, method, path, body=None, timeout=300):
        time.sleep(0.05)
        return next(responses, (200, {"result": {"peak_reserved_mb": 1}}))

    monkeypatch.setattr(script, "_request", request)

    loaded = script._load(0, ["a"], concurrency=1, duration=0.3)

    assert loaded["a"]["errors"] == 2
    assert loaded["a"]["latencies"]


@pytest.mark.parametrize(
    "payload", [None, {}, {"detail": "boom"}, {"predictors": {"a": {}}}]
)
def test_workers_tolerate_an_invalid_resources_payload(script, payload):
    workers = script._workers(payload, ["a"])

    assert workers == {"a": {"pid": None, "cap_mb": None, "gpu_compute": None}}
    assert script._restarted({"pid": 10}, workers["a"])


def test_workers_read_pid_cap_and_compute(script):
    payload = {
        "predictors": {
            "a": {
                "usage": {"pid": 10},
                "allocation": {
                    "gpu_memory_limit": 2048 * 1024 * 1024,
                    "gpu_compute": 0.5,
                },
            }
        }
    }

    workers = script._workers(payload, ["a"])

    assert workers == {"a": {"pid": 10, "cap_mb": 2048, "gpu_compute": 0.5}}
    assert not script._restarted({"pid": 10}, workers["a"])


def test_load_counts_a_failure_that_ends_after_the_deadline(script, monkeypatch):
    def slow_failure(port, method, path, body=None, timeout=300):
        time.sleep(0.25)
        return 500, {"detail": "Predictor a ran out of GPU memory"}

    monkeypatch.setattr(script, "_request", slow_failure)

    loaded = script._load(0, ["a"], concurrency=1, duration=0.4)

    # Failures end at 0.25 and 0.50 s: the second, after the deadline, counts too.
    assert loaded["a"]["errors"] == 2
    assert loaded["a"]["oom"] == 2


def test_load_joins_its_clients_when_on_response_raises(script, monkeypatch):
    def request(port, method, path, body=None, timeout=300):
        time.sleep(0.05)
        return 200, {"result": {"peak_reserved_mb": 1}}

    monkeypatch.setattr(script, "_request", request)

    def on_response():
        raise TypeError("boom")

    existing = set(threading.enumerate())
    start = time.monotonic()
    with pytest.raises(TypeError):
        script._load(0, ["a"], concurrency=2, duration=30, on_response=on_response)
    # The clients stop at once, not at the 30 s deadline.
    assert time.monotonic() - start < 5
    # Only the threads _load started: other tests' threads are not its own.
    assert not [
        thread
        for thread in threading.enumerate()
        if thread not in existing and thread.is_alive()
    ]


class _FakeServer:
    stopped = False

    def __init__(self, predictors, threads, port, device):
        pass

    def wait_ready(self):
        pass

    def resources(self):
        return {"detail": "boom"}

    def stop(self):
        _FakeServer.stopped = True


def test_run_scenario_stops_on_an_unreadable_first_resources(script, monkeypatch):
    monkeypatch.setattr(script, "Server", _FakeServer)
    args = types.SimpleNamespace(
        threads=2, port=0, device="0", concurrency=1, warmup=0, duration=0
    )

    with pytest.raises(RuntimeError, match="does not report the worker"):
        script.run_scenario(script.SCENARIOS["shared-2"], args)
    assert _FakeServer.stopped


def test_compare_and_table_skip_a_scenario_with_no_runs(script):
    # Every run of dedicated-a failed, so main() leaves it out of the scenarios.
    report = _report(True)
    del report["scenarios"]["dedicated-a"]

    assert script.compare(report["scenarios"]) == {}
    table = script.render_table([report])
    assert "| shared-2 | a |" in table
    assert "| - | - |" in table


def test_load_keeps_the_memory_peak_of_a_late_success(script, monkeypatch):
    def slow_request(port, method, path, body=None, timeout=300):
        time.sleep(0.25)
        return 200, {"result": {"peak_reserved_mb": 99}}

    monkeypatch.setattr(script, "_request", slow_request)

    loaded = script._load(0, ["a"], concurrency=1, duration=0.2)

    assert loaded["a"]["latencies"] == []
    assert loaded["a"]["peak"] == 99
