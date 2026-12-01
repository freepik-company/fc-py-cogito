import importlib.util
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
