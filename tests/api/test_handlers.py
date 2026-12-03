import asyncio
import dataclasses
import gc
import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cogito.api import handlers
from prometheus_client.parser import text_string_to_metric_families

from cogito.api.handlers import (
    GPUResourcesReader,
    create_health_check_handler,
    create_metrics_handler,
    create_resources_handler,
)
from cogito.core.utils import readiness_context
from cogito.gpu import GPUDevice, GPUInventory, GPUUsage, MIGDevice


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


GB = 1024**3

TWO_GPUS = GPUInventory(
    devices=(
        GPUDevice(index=0, uuid="GPU-0", name="NVIDIA L40S", total_memory=48 * GB),
        GPUDevice(index=1, uuid="GPU-1", name="NVIDIA L40S", total_memory=48 * GB),
    )
)


def _install_gpus(monkeypatch, inventory, usage, host_pid_namespace=True):
    asked = []

    def fake_usage(indices, utilization_read_at=None):
        asked.append(indices)
        return usage

    monkeypatch.setattr(handlers, "gpu_inventory", lambda: inventory)
    monkeypatch.setattr(handlers, "gpu_usage", fake_usage)
    monkeypatch.setattr(handlers, "host_pid_namespace", lambda: host_pid_namespace)
    return asked


def _gpu(processes, used=0):
    return GPUUsage(
        memory_used=used,
        memory_free=48 * GB - used,
        utilization_gpu=None,
        utilization_memory=None,
        processes=processes,
    )


def _config(gpus):
    """A config v2 stand-in: the resources.gpus of each predictor, by name."""
    return SimpleNamespace(
        cogito=SimpleNamespace(
            get_predictor_names=list(gpus),
            get_predictor_config=lambda name: SimpleNamespace(
                get_resources=SimpleNamespace(gpus=gpus[name], isolation=None)
            ),
        )
    )


class ResourcesSupervisor:
    def __init__(self, workers):
        self._workers = [
            SimpleNamespace(spec=SimpleNamespace(**spec), pid=pid)
            for spec, pid in workers
        ]

    def __iter__(self):
        return iter(self._workers)


def _call_resources(config, supervisor=None):
    response = asyncio.run(create_resources_handler(config, supervisor)(MagicMock()))
    assert response.status_code == 200
    return json.loads(response.body)


def _spec(name, cuda_visible_devices, gpu_memory_limit=None, gpu_compute=None):
    return {
        "name": name,
        "cuda_visible_devices": cuda_visible_devices,
        "gpu_memory_limit": gpu_memory_limit,
        "gpu_compute": gpu_compute,
    }


def test_resources_on_a_cpu_only_host_lists_no_device(monkeypatch):
    asked = _install_gpus(monkeypatch, GPUInventory(), {})
    supervisor = ResourcesSupervisor([(_spec("echo", ""), 101)])

    body = _call_resources(_config({"echo": 0}), supervisor)

    assert body == {
        "devices": [],
        "predictors": {
            "echo": {
                "allocation": {
                    "gpus": 0,
                    "isolation": None,
                    "mig_instance": None,
                    "devices": [],
                    "cuda_visible_devices": "",
                    "gpu_memory_limit": None,
                    "gpu_compute": None,
                },
                "usage": {"pid": 101, "gpu_memory_used": None},
            }
        },
    }
    assert asked == [[]]


def test_resources_in_worker_mode_shows_allocation_and_usage(monkeypatch):
    _install_gpus(
        monkeypatch,
        TWO_GPUS,
        {
            0: GPUUsage(
                memory_used=20 * GB,
                memory_free=28 * GB,
                utilization_gpu=37,
                utilization_memory=12,
                processes={101: 9 * GB, 102: 8 * GB},
            ),
            # GPU 1 cannot be read: it keeps its total only.
        },
    )
    supervisor = ResourcesSupervisor(
        [
            (_spec("sdxl", "0", gpu_memory_limit=24 * GB, gpu_compute=0.5), 101),
            (_spec("upscaler", "0"), 102),
            # Inherits the GPUs of the gateway, and is not on any GPU yet.
            (_spec("tagger", None), 103),
            # Down: no PID.
            (_spec("ocr", "1"), None),
        ]
    )

    body = _call_resources(
        _config({"sdxl": 0.5, "upscaler": 0.5, "tagger": 0, "ocr": 1}), supervisor
    )

    assert body["devices"] == [
        {
            "index": 0,
            "uuid": "GPU-0",
            "name": "NVIDIA L40S",
            "memory": {"total": 48 * GB, "used": 20 * GB, "free": 28 * GB},
            "utilization": {"gpu": 37, "memory": 12},
            "mig_mode": False,
            "mig_instances": [],
        },
        {
            "index": 1,
            "uuid": "GPU-1",
            "name": "NVIDIA L40S",
            "memory": {"total": 48 * GB, "used": None, "free": None},
            "utilization": None,
            "mig_mode": False,
            "mig_instances": [],
        },
    ]
    predictors = body["predictors"]
    assert predictors["sdxl"] == {
        "allocation": {
            "gpus": 0.5,
            "isolation": None,
            "mig_instance": None,
            "devices": [0],
            "cuda_visible_devices": "0",
            "gpu_memory_limit": 24 * GB,
            "gpu_compute": 0.5,
        },
        "usage": {"pid": 101, "gpu_memory_used": 9 * GB},
    }
    assert predictors["upscaler"]["usage"] == {"pid": 102, "gpu_memory_used": 8 * GB}
    assert predictors["tagger"]["allocation"]["devices"] is None
    assert predictors["tagger"]["usage"] == {"pid": 103, "gpu_memory_used": None}
    assert predictors["ocr"]["allocation"]["devices"] == [1]
    assert predictors["ocr"]["usage"] == {"pid": None, "gpu_memory_used": None}


def test_resources_sums_a_predictor_over_its_gpus(monkeypatch):
    def device(processes):
        return GPUUsage(
            memory_used=0,
            memory_free=0,
            utilization_gpu=None,
            utilization_memory=None,
            processes=processes,
        )

    _install_gpus(monkeypatch, TWO_GPUS, {0: device({7: GB}), 1: device({7: 2 * GB})})
    supervisor = ResourcesSupervisor([(_spec("big", "0,1"), 7)])

    body = _call_resources(_config({"big": 2}), supervisor)

    assert body["predictors"]["big"]["allocation"]["devices"] == [0, 1]
    assert body["predictors"]["big"]["usage"] == {"pid": 7, "gpu_memory_used": 3 * GB}
    assert body["devices"][0]["utilization"] is None


def test_resources_hides_a_process_memory_nvml_cannot_tell(monkeypatch):
    usage = GPUUsage(
        memory_used=GB,
        memory_free=47 * GB,
        utilization_gpu=1,
        utilization_memory=1,
        processes={7: None},
    )
    _install_gpus(monkeypatch, TWO_GPUS, {0: usage})
    supervisor = ResourcesSupervisor([(_spec("sdxl", "0"), 7)])

    body = _call_resources(_config({"sdxl": 1}), supervisor)

    assert body["predictors"]["sdxl"]["usage"] == {"pid": 7, "gpu_memory_used": None}


def test_resources_in_process_has_no_allocation(monkeypatch):
    pid = 4242
    monkeypatch.setattr(handlers.os, "getpid", lambda: pid)
    # In process it sees every GPU: its usage adds them up.
    _install_gpus(monkeypatch, TWO_GPUS, {0: _gpu({pid: GB}), 1: _gpu({})})

    body = _call_resources(_config({"echo": 0}))

    assert body["predictors"] == {
        "echo": {"allocation": None, "usage": {"pid": pid, "gpu_memory_used": GB}}
    }


def test_resources_in_process_with_a_v1_config_names_the_predictor_class(
    monkeypatch,
):
    _install_gpus(monkeypatch, GPUInventory(), {})
    config = SimpleNamespace(cogito=SimpleNamespace(get_predictor="predict:Predictor"))

    body = _call_resources(config)

    assert list(body["predictors"]) == ["predict:Predictor"]


def test_resources_hides_a_partial_total_when_a_gpu_of_the_predictor_is_unreadable(
    monkeypatch,
):
    # GPU 1 has no usage (NVML cannot read it) and the predictor spans both.
    _install_gpus(monkeypatch, TWO_GPUS, {0: _gpu({7: GB})})
    supervisor = ResourcesSupervisor(
        [(_spec("big", "0,1"), 7), (_spec("small", "0"), 8)]
    )

    body = _call_resources(_config({"big": 2, "small": 0.5}), supervisor)

    assert body["predictors"]["big"]["usage"] == {"pid": 7, "gpu_memory_used": None}
    # NVML does not list PID 8 on its GPU: no reading, not 0 bytes.
    assert body["predictors"]["small"]["usage"] == {"pid": 8, "gpu_memory_used": None}


def test_resources_hides_a_partial_total_when_a_process_list_failed(monkeypatch):
    _install_gpus(monkeypatch, TWO_GPUS, {0: _gpu({7: GB}), 1: _gpu(None)})
    supervisor = ResourcesSupervisor(
        [(_spec("big", "0,1"), 7), (_spec("left", "0"), 7)]
    )

    body = _call_resources(_config({"big": 2, "left": 1}), supervisor)

    assert body["predictors"]["big"]["usage"]["gpu_memory_used"] is None
    # Only its own GPUs count: GPU 1 failing does not hide GPU 0's reading.
    assert body["predictors"]["left"]["usage"]["gpu_memory_used"] == GB


def test_resources_reads_a_uuid_entry_as_its_gpu(monkeypatch):
    _install_gpus(monkeypatch, TWO_GPUS, {0: _gpu({}), 1: _gpu({7: GB})})
    supervisor = ResourcesSupervisor(
        [(_spec("sdxl", "GPU-1"), 7), (_spec("lost", "GPU-9"), 8)]
    )

    body = _call_resources(_config({"sdxl": 1, "lost": 1}), supervisor)

    assert body["predictors"]["sdxl"]["allocation"]["devices"] == ["GPU-1"]
    assert body["predictors"]["sdxl"]["usage"]["gpu_memory_used"] == GB
    assert body["predictors"]["lost"]["usage"]["gpu_memory_used"] is None


def test_resources_outside_the_host_pid_namespace_shows_no_process_memory(
    monkeypatch,
):
    # PID 7 here may be another process's host PID 7: never matched.
    _install_gpus(
        monkeypatch, TWO_GPUS, {0: _gpu({7: GB}), 1: _gpu({})}, host_pid_namespace=False
    )
    supervisor = ResourcesSupervisor([(_spec("sdxl", "0"), 7)])

    body = _call_resources(_config({"sdxl": 1}), supervisor)

    assert body["predictors"]["sdxl"]["usage"] == {"pid": 7, "gpu_memory_used": None}
    # Device usage does not depend on PIDs.
    assert body["devices"][0]["memory"]["used"] == 0


def test_resources_reads_the_inventory_once_at_startup(monkeypatch):
    reads = []

    def inventory():
        reads.append(1)
        return TWO_GPUS

    _install_gpus(monkeypatch, TWO_GPUS, {})
    monkeypatch.setattr(handlers, "gpu_inventory", inventory)
    monkeypatch.setattr(handlers, "RESOURCES_CACHE_SECONDS", 0)
    handler = create_resources_handler(_config({"echo": 0}))

    for _ in range(3):
        asyncio.run(handler(MagicMock()))

    assert reads == [1]


def test_resources_runs_one_nvml_read_at_a_time_and_caches_it(monkeypatch):
    asked = _install_gpus(monkeypatch, TWO_GPUS, {})
    handler = create_resources_handler(_config({"echo": 0}))

    async def scenario():
        return await asyncio.gather(*(handler(MagicMock()) for _ in range(5)))

    responses = asyncio.run(scenario())
    asyncio.run(handler(MagicMock()))

    assert len(asked) == 1
    assert len({response.body for response in responses}) == 1


def test_resources_reads_nvml_again_once_the_cache_expires(monkeypatch):
    asked = _install_gpus(monkeypatch, TWO_GPUS, {})
    monkeypatch.setattr(handlers, "RESOURCES_CACHE_SECONDS", 0)
    handler = create_resources_handler(_config({"echo": 0}))

    asyncio.run(handler(MagicMock()))
    asyncio.run(handler(MagicMock()))

    assert len(asked) == 2


def test_resources_a_cancelled_request_leaves_its_read_to_the_next_one(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    reads = []

    def slow_usage(indices, utilization_read_at=None):
        reads.append(indices)
        started.set()
        # A hung NVML call, until released.
        release.wait(timeout=5)
        return {}

    _install_gpus(monkeypatch, TWO_GPUS, {})
    monkeypatch.setattr(handlers, "gpu_usage", slow_usage)
    handler = create_resources_handler(_config({"echo": 0}))

    async def scenario():
        first = asyncio.ensure_future(handler(MagicMock()))
        await asyncio.to_thread(started.wait, 5)
        # A request timeout, or a client gone.
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        second = asyncio.ensure_future(handler(MagicMock()))
        await asyncio.sleep(0.05)
        release.set()
        return await second

    response = asyncio.run(scenario())

    assert response.status_code == 200
    # The second request joined the read the first one started.
    assert len(reads) == 1


GPU_GAUGES = {
    "gpu_allocated_fraction",
    "gpu_memory_used_bytes",
    "gpu_utilization_percent",
    "gpu_device_utilization_percent",
}


def _scrape(monkeypatch, reader):
    """The GPU gauges of a real /metrics scrape, by (name, predictor, device)."""
    response = asyncio.run(create_metrics_handler(reader)(MagicMock()))
    assert response.status_code == 200
    return {
        (sample.name, sample.labels.get("predictor"), sample.labels["device"]): (
            sample.value
        )
        for family in text_string_to_metric_families(response.body.decode())
        for sample in family.samples
        if sample.name in GPU_GAUGES
    }


def _usage(processes, utilization=None, process_utilization=None):
    return GPUUsage(
        memory_used=0,
        memory_free=48 * GB,
        utilization_gpu=utilization,
        utilization_memory=None if utilization is None else 1,
        processes=processes,
        process_utilization=process_utilization,
    )


def test_metrics_label_each_predictor_and_device(monkeypatch):
    _install_gpus(
        monkeypatch,
        TWO_GPUS,
        {
            0: _usage(
                {101: 9 * GB, 102: 8 * GB},
                utilization=37,
                # NVML has no sample of 102 in the window: unknown, not idle.
                process_utilization={101: 30},
            ),
            # GPU 1 cannot be read.
        },
    )
    supervisor = ResourcesSupervisor(
        [
            (_spec("sdxl", "0"), 101),
            (_spec("upscaler", "0"), 102),
            # Not placed: no share, and NVML does not list it.
            (_spec("tagger", None), 103),
            # Down: no PID.
            (_spec("ocr", "1"), None),
        ]
    )
    reader = GPUResourcesReader(
        _config({"sdxl": 0.5, "upscaler": 0.5, "tagger": 0, "ocr": 1}), supervisor
    )

    assert _scrape(monkeypatch, reader) == {
        ("gpu_allocated_fraction", "sdxl", "0"): 0.5,
        ("gpu_allocated_fraction", "upscaler", "0"): 0.5,
        ("gpu_allocated_fraction", "ocr", "1"): 1.0,
        ("gpu_memory_used_bytes", "sdxl", "0"): 9 * GB,
        ("gpu_memory_used_bytes", "upscaler", "0"): 8 * GB,
        ("gpu_utilization_percent", "sdxl", "0"): 30,
        ("gpu_device_utilization_percent", None, "0"): 37,
    }


def test_metrics_of_a_whole_gpu_request_are_per_device(monkeypatch):
    _install_gpus(
        monkeypatch,
        TWO_GPUS,
        {
            0: _usage({7: GB}, process_utilization={7: 10}),
            1: _usage({7: 2 * GB}, process_utilization={7: 20}),
        },
    )
    supervisor = ResourcesSupervisor([(_spec("big", "GPU-0,1"), 7)])
    reader = GPUResourcesReader(_config({"big": 2}), supervisor)

    assert _scrape(monkeypatch, reader) == {
        ("gpu_allocated_fraction", "big", "0"): 1.0,
        ("gpu_allocated_fraction", "big", "1"): 1.0,
        ("gpu_memory_used_bytes", "big", "0"): GB,
        ("gpu_memory_used_bytes", "big", "1"): 2 * GB,
        ("gpu_utilization_percent", "big", "0"): 10,
        ("gpu_utilization_percent", "big", "1"): 20,
    }


def test_metrics_leave_out_what_nvml_cannot_tell(monkeypatch):
    _install_gpus(
        monkeypatch,
        TWO_GPUS,
        {
            # Process utilisation not supported, and an invalid sample.
            0: _usage({7: GB, 8: None}, process_utilization=None),
            1: _usage({9: GB}, process_utilization={9: None}),
        },
    )
    supervisor = ResourcesSupervisor(
        [(_spec("a", "0"), 7), (_spec("b", "0"), 8), (_spec("c", "1"), 9)]
    )
    reader = GPUResourcesReader(_config({"a": 0.5, "b": 0.5, "c": 1}), supervisor)

    scrape = _scrape(monkeypatch, reader)

    assert {key: value for key, value in scrape.items() if key[1] is not None} == {
        ("gpu_allocated_fraction", "a", "0"): 0.5,
        ("gpu_allocated_fraction", "b", "0"): 0.5,
        ("gpu_allocated_fraction", "c", "1"): 1.0,
        ("gpu_memory_used_bytes", "a", "0"): GB,
        ("gpu_memory_used_bytes", "c", "1"): GB,
    }


def test_metrics_outside_the_host_pid_namespace_have_no_process_usage(monkeypatch):
    _install_gpus(
        monkeypatch,
        TWO_GPUS,
        {0: _usage({7: GB}, utilization=5, process_utilization={7: 5})},
        host_pid_namespace=False,
    )
    supervisor = ResourcesSupervisor([(_spec("sdxl", "0"), 7)])
    reader = GPUResourcesReader(_config({"sdxl": 0.5}), supervisor)

    assert _scrape(monkeypatch, reader) == {
        ("gpu_allocated_fraction", "sdxl", "0"): 0.5,
        ("gpu_device_utilization_percent", None, "0"): 5,
    }


def test_metrics_in_process_with_one_predictor_show_its_usage(monkeypatch):
    pid = 4242
    monkeypatch.setattr(handlers.os, "getpid", lambda: pid)
    _install_gpus(
        monkeypatch,
        TWO_GPUS,
        {0: _usage({pid: GB}, process_utilization={pid: 3}), 1: _usage({})},
    )
    reader = GPUResourcesReader(_config({"echo": 0}))

    # No allocation in process: no share.
    assert _scrape(monkeypatch, reader) == {
        ("gpu_memory_used_bytes", "echo", "0"): GB,
        ("gpu_utilization_percent", "echo", "0"): 3,
    }


def test_metrics_in_process_with_several_predictors_count_no_process_twice(
    monkeypatch,
):
    pid = 4242
    monkeypatch.setattr(handlers.os, "getpid", lambda: pid)
    _install_gpus(
        monkeypatch, TWO_GPUS, {0: _usage({pid: GB}, process_utilization={pid: 3})}
    )
    reader = GPUResourcesReader(_config({"a": 0, "b": 0}))

    assert _scrape(monkeypatch, reader) == {}


def test_metrics_drop_a_series_once_its_value_is_unknown(monkeypatch):
    usage = {0: _usage({7: GB}, process_utilization={7: 50})}
    _install_gpus(monkeypatch, TWO_GPUS, usage)
    monkeypatch.setattr(handlers, "RESOURCES_CACHE_SECONDS", 0)
    supervisor = ResourcesSupervisor([(_spec("sdxl", "0"), 7)])
    reader = GPUResourcesReader(_config({"sdxl": 0.5}), supervisor)
    assert ("gpu_memory_used_bytes", "sdxl", "0") in _scrape(monkeypatch, reader)

    # NVML no longer lists the process (e.g. MPS took over).
    usage[0] = _usage({}, process_utilization={})

    assert _scrape(monkeypatch, reader) == {
        ("gpu_allocated_fraction", "sdxl", "0"): 0.5,
    }


def test_metrics_and_resources_share_one_nvml_read(monkeypatch):
    asked = _install_gpus(monkeypatch, TWO_GPUS, {})
    reader = GPUResourcesReader(_config({"echo": 0}))
    resources = create_resources_handler(None, reader=reader)

    _scrape(monkeypatch, reader)
    asyncio.run(resources(MagicMock()))

    assert len(asked) == 1


def test_a_hung_nvml_neither_blocks_metrics_nor_leaves_stale_gpu_metrics(
    monkeypatch,
):
    release = threading.Event()
    hung = []

    def usage(indices, utilization_read_at=None):
        if hung:
            release.wait(timeout=5)
        return {0: _usage({7: GB}, process_utilization={7: 1})}

    _install_gpus(monkeypatch, TWO_GPUS, {})
    monkeypatch.setattr(handlers, "gpu_usage", usage)
    monkeypatch.setattr(handlers, "RESOURCES_CACHE_SECONDS", 0)
    monkeypatch.setattr(handlers, "METRICS_GPU_WAIT_SECONDS", 0.05)
    supervisor = ResourcesSupervisor([(_spec("sdxl", "0"), 7)])
    reader = GPUResourcesReader(_config({"sdxl": 0.5}), supervisor)
    assert _scrape(monkeypatch, reader)

    hung.append(True)
    try:
        assert _scrape(monkeypatch, reader) == {}
    finally:
        release.set()


def test_metrics_answer_when_the_gpu_read_fails(monkeypatch):
    def usage(indices, utilization_read_at=None):
        raise RuntimeError("NVML exploded")

    _install_gpus(monkeypatch, TWO_GPUS, {})
    monkeypatch.setattr(handlers, "gpu_usage", usage)
    reader = GPUResourcesReader(_config({"echo": 0}))

    assert _scrape(monkeypatch, reader) == {}


def test_a_failed_read_after_a_good_one_exports_no_stale_gpu_metrics(monkeypatch):
    failing = []

    def usage(indices, utilization_read_at=None):
        if failing:
            raise RuntimeError("NVML exploded")
        return {0: _usage({7: GB}, process_utilization={7: 1})}

    _install_gpus(monkeypatch, TWO_GPUS, {})
    monkeypatch.setattr(handlers, "gpu_usage", usage)
    supervisor = ResourcesSupervisor([(_spec("sdxl", "0"), 7)])
    reader = GPUResourcesReader(_config({"sdxl": 0.5}), supervisor)
    assert _scrape(monkeypatch, reader)

    # The cache expired, and the next read fails well within the 3 s an
    # unanswered scrape still trusts a read for.
    monkeypatch.setattr(handlers, "RESOURCES_CACHE_SECONDS", 0)
    failing.append(True)

    assert _scrape(monkeypatch, reader) == {}


def test_metrics_of_a_scrape_that_timed_out_before_nvml_failed_log_no_error(
    monkeypatch,
):
    release = threading.Event()

    def usage(indices, utilization_read_at=None):
        release.wait(timeout=5)
        raise RuntimeError("NVML exploded")

    _install_gpus(monkeypatch, TWO_GPUS, {})
    monkeypatch.setattr(handlers, "gpu_usage", usage)
    monkeypatch.setattr(handlers, "METRICS_GPU_WAIT_SECONDS", 0.05)
    reader = GPUResourcesReader(_config({"echo": 0}))
    handler = create_metrics_handler(reader)
    unhandled = []

    async def scenario():
        asyncio.get_running_loop().set_exception_handler(
            lambda loop, context: unhandled.append(context)
        )
        response = await handler(MagicMock())
        # NVML fails once nobody awaits the read any more.
        release.set()
        while reader._reading is not None:
            await asyncio.sleep(0.01)
        gc.collect()
        await asyncio.sleep(0)
        return response

    response = asyncio.run(scenario())

    assert response.status_code == 200
    # shield() marks the read's exception retrieved once its waiter is gone: no
    # "Future exception was never retrieved".
    assert unhandled == []


def test_metrics_tell_a_measured_idle_process_from_one_without_a_sample(
    monkeypatch,
):
    _install_gpus(
        monkeypatch,
        TWO_GPUS,
        # 7 was sampled idle; 8 runs on the GPU but has no sample in the window.
        {0: _usage({7: GB, 8: GB}, process_utilization={7: 0})},
    )
    supervisor = ResourcesSupervisor(
        [(_spec("idle", "0"), 7), (_spec("unknown", "0"), 8)]
    )
    reader = GPUResourcesReader(_config({"idle": 0.5, "unknown": 0.5}), supervisor)

    utilization = {
        key: value
        for key, value in _scrape(monkeypatch, reader).items()
        if key[0] == "gpu_utilization_percent"
    }

    assert utilization == {("gpu_utilization_percent", "idle", "0"): 0}


A100_MIG = GPUDevice(0, "GPU-a100", "NVIDIA A100-SXM4-40GB", 40 * GB, mig_mode=True)
MIG_3G = MIGDevice(
    parent_index=0,
    parent_uuid="GPU-a100",
    uuid="MIG-3g",
    name="NVIDIA A100-SXM4-40GB MIG 3g.20gb",
    profile="3g.20gb",
    total_memory=20 * GB,
    parent_total_memory=40 * GB,
    gpu_slices=3,
    compute_slices=3,
    gpu_instance_id=2,
    compute_instance_id=0,
)
MIG_INVENTORY = GPUInventory(devices=(A100_MIG,), mig_devices=(MIG_3G,))


def _mig_config():
    resources = SimpleNamespace(gpus=0.45, isolation="mig")
    return SimpleNamespace(
        cogito=SimpleNamespace(
            get_predictor_names=["sdxl"],
            get_predictor_config=lambda name: SimpleNamespace(get_resources=resources),
        )
    )


def test_resources_list_mig_instances_and_the_instance_of_a_predictor(monkeypatch):
    _install_gpus(monkeypatch, MIG_INVENTORY, {0: _gpu({101: 3 * GB}, used=3 * GB)})
    supervisor = ResourcesSupervisor([(_spec("sdxl", "MIG-3g"), 101)])

    body = _call_resources(_mig_config(), supervisor)

    [device] = body["devices"]
    assert device["mig_mode"] is True
    assert device["mig_instances"] == [
        {
            "uuid": "MIG-3g",
            "name": "NVIDIA A100-SXM4-40GB MIG 3g.20gb",
            "profile": "3g.20gb",
            "memory_total": 20 * GB,
            "size": 0.5,
            "gpu_slices": 3,
            "compute_slices": 3,
            "gpu_instance_id": 2,
            "compute_instance_id": 0,
        }
    ]
    assert body["predictors"]["sdxl"] == {
        "allocation": {
            "gpus": 0.45,
            "isolation": "mig",
            "mig_instance": "MIG-3g",
            "devices": ["MIG-3g"],
            "cuda_visible_devices": "MIG-3g",
            "gpu_memory_limit": None,
            "gpu_compute": None,
        },
        # Its process is read on the GPU of its MIG instance.
        "usage": {"pid": 101, "gpu_memory_used": 3 * GB},
    }


def test_metrics_of_a_mig_predictor_show_its_instance_share(monkeypatch):
    _install_gpus(monkeypatch, MIG_INVENTORY, {0: _usage({101: 3 * GB})})
    supervisor = ResourcesSupervisor([(_spec("sdxl", "MIG-3g"), 101)])
    reader = GPUResourcesReader(_mig_config(), supervisor)

    gauges = _scrape(monkeypatch, reader)

    assert gauges[("gpu_allocated_fraction", "sdxl", "0")] == 0.5
    assert gauges[("gpu_memory_used_bytes", "sdxl", "0")] == 3 * GB


def test_resources_show_a_mig_size_rounded_down_to_what_fits():
    # 5888/24576 = 0.239583…: shown rounded up, it would no longer fit.
    mig = dataclasses.replace(
        MIG_3G, total_memory=5888 * 1024**2, parent_total_memory=24 * GB
    )

    assert handlers._mig_instance(mig)["size"] == 0.2395


def test_resources_show_the_pinned_instance_even_if_nvml_does_not_list_it(
    monkeypatch,
):
    inventory = GPUInventory(devices=(A100_MIG,), mig_devices=())
    _install_gpus(monkeypatch, inventory, {0: _gpu({101: 3 * GB}, used=3 * GB)})
    supervisor = ResourcesSupervisor([(_spec("sdxl", "MIG-3g"), 101)])

    body = _call_resources(_mig_config(), supervisor)

    assert body["predictors"]["sdxl"]["allocation"]["mig_instance"] == "MIG-3g"


def test_metrics_omit_the_share_of_a_mig_instance_nvml_does_not_list(monkeypatch):
    inventory = GPUInventory(devices=(A100_MIG,), mig_devices=())
    _install_gpus(monkeypatch, inventory, {0: _usage({101: 3 * GB})})
    supervisor = ResourcesSupervisor([(_spec("sdxl", "MIG-3g"), 101)])
    reader = GPUResourcesReader(_mig_config(), supervisor)

    gauges = _scrape(monkeypatch, reader)

    # Neither the request in place of the instance's size, nor a 0.
    assert not [key for key in gauges if key[0] == "gpu_allocated_fraction"]
