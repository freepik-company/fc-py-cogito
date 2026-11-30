"""
Restarting every worker on a GPU after a fatal fault, on CPU: the predictors raise
the errors a GPU fault produces, and mps=True stands for a GPU shared through MPS.
"""

import asyncio
import os
import textwrap
import threading
import time

import pytest

from cogito.core import worker as worker_module
from cogito.core.exceptions import (
    GPUFaultError,
    PredictorOutOfMemoryError,
    WorkerPredictionError,
    WorkerUnavailableError,
)
from cogito.core.worker import (
    GPU_FAULT_EXIT_CODE,
    RestartPolicy,
    WorkerSpec,
    WorkerSupervisor,
    _FaultEpisode,
    _GPUFaultCoordinator,
)

# A stand-in for torch inside the worker, whose CUDA context a fault breaks: as
# with a real sticky error, every later CUDA call fails.
FAKE_TORCH = textwrap.dedent(
    """
    import types

    FAULT = "CUDA error: an illegal memory access was encountered"
    state = {"faulted": False}


    def _synchronize():
        if state["faulted"]:
            raise RuntimeError(FAULT)


    cuda = types.SimpleNamespace(
        is_initialized=lambda: True,
        synchronize=_synchronize,
    )
    """
)

FAULTY_PREDICTOR = textwrap.dedent(
    """
    import os
    import time

    import torch


    class Predictor:
        def setup(self):
            pass

        def predict(
            self, fault=False, message=None, oom=False, exit_code=None, block=0.0
        ):
            if fault:
                torch.state["faulted"] = True
                raise RuntimeError(torch.FAULT)
            if message is not None:
                # E.g. a request input echoed in an exception: the GPU is fine.
                raise ValueError(message)
            if oom:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            if exit_code is not None:
                os._exit(exit_code)
            time.sleep(block)
            return os.getpid()
    """
)

FAST_RESTARTS = RestartPolicy(initial_delay=0.01, max_delay=0.05, reset_after=60.0)


@pytest.fixture(autouse=True)
def no_mps_daemon(tmp_path_factory, monkeypatch):
    # mps is set on every spec; keep a daemon on the test host out of the rest.
    monkeypatch.setenv(
        "CUDA_MPS_PIPE_DIRECTORY", str(tmp_path_factory.mktemp("no-mps"))
    )


@pytest.fixture
def faults(monkeypatch):
    """The GPU faults counted, as (devices, source)."""
    counted = []
    monkeypatch.setattr(
        worker_module,
        "_count_gpu_fault",
        lambda devices, source: counted.append((devices, source)),
    )
    return counted


@pytest.fixture
def supervisors(tmp_path, monkeypatch):
    """Start supervisors of faulty predictors, and stop them even on failure."""
    (tmp_path / "cogito_faulty_predictor.py").write_text(FAULTY_PREDICTOR)
    (tmp_path / "torch.py").write_text(FAKE_TORCH)
    monkeypatch.syspath_prepend(str(tmp_path))
    started = []

    def start(placements, mps=True, policy=FAST_RESTARTS):
        supervisor = WorkerSupervisor(
            [
                WorkerSpec(
                    name=name,
                    class_path="cogito_faulty_predictor:Predictor",
                    cuda_visible_devices=devices,
                    mps=mps,
                    concurrency=2,
                )
                for name, devices in placements.items()
            ],
            policy=policy,
            start_timeout=60.0,
        )
        started.append(supervisor)
        supervisor.start()
        return supervisor

    yield start
    for supervisor in started:
        supervisor.stop(timeout=5.0)


def wait_until(condition, timeout=60.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(0.02)


def pids(supervisor):
    return {worker.spec.name: worker.pid for worker in supervisor}


def restarted(supervisor, names, before):
    return all(
        supervisor[name].is_available() and supervisor[name].pid != before[name]
        for name in names
    )


GROUPS = {"a": "0", "b": "0", "c": "1"}


def test_a_cuda_fault_restarts_every_mps_worker_on_its_gpu(supervisors, faults):
    supervisor = supervisors(GROUPS)
    before = pids(supervisor)

    async def run():
        # A request in flight on the neighbour, that would otherwise run 30s.
        neighbour = asyncio.ensure_future(
            supervisor["b"].predict({"block": 30.0}, timeout=60.0)
        )
        await asyncio.sleep(0.5)
        with pytest.raises(GPUFaultError):
            await supervisor["a"].predict({"fault": True}, timeout=30.0)
        assert not supervisor.is_ready()
        with pytest.raises(WorkerUnavailableError) as error:
            await asyncio.wait_for(neighbour, timeout=10.0)
        return error.value

    neighbour_error = asyncio.run(run())

    assert isinstance(neighbour_error, GPUFaultError)
    assert "GPU fault on device 0" in str(neighbour_error)
    # Another request's error message never reaches it.
    assert "illegal memory access" not in str(neighbour_error)
    wait_until(lambda: restarted(supervisor, ["a", "b"], before))
    wait_until(supervisor.is_ready)
    assert supervisor["c"].pid == before["c"]
    assert supervisor["c"].restarts == 0
    assert supervisor["a"].restarts == 1 and supervisor["b"].restarts == 1
    # Once, though the worker also exits with GPU_FAULT_EXIT_CODE and both die.
    assert faults == [(["0"], "cuda_error")]
    assert asyncio.run(supervisor["b"].predict({}, timeout=30.0)) == supervisor["b"].pid


def test_requests_fail_at_once_during_a_gpu_fault_restart(supervisors, faults):
    supervisor = supervisors(
        {"a": "0", "b": "0"},
        policy=RestartPolicy(initial_delay=60.0, max_delay=60.0),
    )

    with pytest.raises(GPUFaultError):
        asyncio.run(supervisor["a"].predict({"fault": True}, timeout=30.0))

    async def run():
        return await asyncio.wait_for(supervisor["a"].predict({}), timeout=5.0)

    with pytest.raises(WorkerUnavailableError) as error:
        asyncio.run(run())
    assert error.value.detail in (
        "worker is restarting after a GPU fault",
        "worker is restarting",
    )
    # The neighbour does not back off: only the worker that hit the fault does.
    wait_until(lambda: supervisor["b"].is_available() and supervisor["b"].restarts)
    assert not supervisor["a"].is_available()
    assert not supervisor.is_ready()


def test_an_exit_after_a_gpu_fault_restarts_the_gpu(supervisors, faults):
    supervisor = supervisors(GROUPS)
    before = pids(supervisor)

    with pytest.raises(WorkerUnavailableError):
        asyncio.run(
            supervisor["a"].predict({"exit_code": GPU_FAULT_EXIT_CODE}, timeout=30.0)
        )

    wait_until(lambda: restarted(supervisor, ["a", "b"], before))
    wait_until(supervisor.is_ready)
    assert supervisor["c"].pid == before["c"]
    assert faults == [(["0"], "worker_exit")]


def test_an_nvml_xid_error_restarts_the_mps_workers_on_its_gpu(supervisors, faults):
    supervisor = supervisors(GROUPS)
    before = pids(supervisor)

    supervisor._coordinator.report_device(0, "GPU-aaaa-0000", 79)

    wait_until(lambda: restarted(supervisor, ["a", "b"], before))
    wait_until(supervisor.is_ready)
    assert supervisor["c"].pid == before["c"]
    assert supervisor["a"].restarts == 1 and supervisor["b"].restarts == 1
    assert faults == [(["0"], "nvml_xid")]


def test_an_xid_error_on_a_gpu_without_mps_workers_is_only_counted(supervisors, faults):
    supervisor = supervisors({"a": "0", "b": "0"}, mps=False)
    before = pids(supervisor)

    supervisor._coordinator.report_device(0, "GPU-aaaa-0000", 79)

    assert faults == [(["0"], "nvml_xid")]
    assert supervisor.is_ready()
    assert pids(supervisor) == before


def test_without_mps_a_cuda_fault_restarts_only_its_worker(supervisors, faults):
    supervisor = supervisors({"a": "0", "b": "0"}, mps=False)
    before = pids(supervisor)

    with pytest.raises(GPUFaultError):
        asyncio.run(supervisor["a"].predict({"fault": True}, timeout=30.0))

    wait_until(lambda: restarted(supervisor, ["a"], before))
    wait_until(supervisor.is_ready)
    assert supervisor["b"].pid == before["b"]
    assert supervisor["b"].restarts == 0
    assert faults == [(["0"], "cuda_error")]


def test_a_message_naming_a_cuda_fault_does_not_restart_the_gpu(supervisors, faults):
    supervisor = supervisors(GROUPS)
    before = pids(supervisor)

    with pytest.raises(WorkerPredictionError) as error:
        asyncio.run(
            supervisor["a"].predict(
                {"message": "CUDA: no preset named cudaErrorIllegalAddress"},
                timeout=30.0,
            )
        )

    assert not isinstance(error.value, GPUFaultError)
    assert pids(supervisor) == before
    assert supervisor.is_ready()
    assert faults == []


def test_an_out_of_memory_error_stays_in_its_worker(supervisors, faults):
    supervisor = supervisors(GROUPS)
    before = pids(supervisor)

    with pytest.raises(PredictorOutOfMemoryError):
        asyncio.run(supervisor["a"].predict({"oom": True}, timeout=30.0))

    assert pids(supervisor) == before
    assert supervisor.is_ready()
    assert faults == []


def test_a_plain_crash_restarts_only_its_worker(supervisors, faults):
    supervisor = supervisors(GROUPS)
    before = pids(supervisor)

    with pytest.raises(WorkerUnavailableError):
        asyncio.run(supervisor["a"].predict({"exit_code": 1}, timeout=30.0))

    wait_until(lambda: restarted(supervisor, ["a"], before))
    assert supervisor["b"].pid == before["b"]
    assert supervisor["b"].restarts == 0
    assert faults == []


def test_stop_during_a_gpu_fault_restart_does_not_hang(supervisors, faults):
    supervisor = supervisors(
        GROUPS, policy=RestartPolicy(initial_delay=60.0, max_delay=60.0)
    )
    worker_pids = list(pids(supervisor).values())

    with pytest.raises(GPUFaultError):
        asyncio.run(supervisor["a"].predict({"fault": True}, timeout=30.0))
    stopper = threading.Thread(target=supervisor.stop, args=(5.0,))
    stopper.start()
    stopper.join(timeout=30.0)

    assert not stopper.is_alive()
    for pid in worker_pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


class FakeMember:
    def __init__(self, name, devices, mps=True):
        self.spec = type("Spec", (), {"name": name})()
        self.devices = frozenset(devices) if devices is not None else None
        self.mps = mps
        self.stopping = False
        self.faulted = []

    def fault(self, episode, detail):
        self.faulted.append(detail)
        return True


def test_no_worker_restarts_before_every_worker_on_the_gpu_is_down(faults):
    first, second = FakeMember("first", ["0"]), FakeMember("second", ["0"])
    coordinator = _GPUFaultCoordinator([first, second])
    coordinator.report_device(0, "GPU-aaaa-0000", 43)
    (episode,) = coordinator._episodes
    released = threading.Event()

    def recover_first():
        coordinator.wait_all_down(episode, first)
        released.set()

    thread = threading.Thread(target=recover_first, daemon=True)
    thread.start()
    # Not before the second worker is down too.
    assert not released.wait(0.3)
    assert coordinator.busy()

    coordinator.wait_all_down(episode, second)

    assert released.wait(5.0)
    assert not coordinator.busy()
    assert first.faulted and second.faulted


def test_a_worker_that_stops_releases_the_others(faults):
    first, second = FakeMember("first", ["0"]), FakeMember("second", ["0"])
    coordinator = _GPUFaultCoordinator([first, second])
    coordinator.report_device(0, "GPU-aaaa-0000", 43)
    (episode,) = coordinator._episodes
    released = threading.Event()

    def recover_first():
        coordinator.wait_all_down(episode, first)
        released.set()

    threading.Thread(target=recover_first, daemon=True).start()
    assert not released.wait(0.3)

    coordinator.leave(second)

    assert released.wait(5.0)
    assert not coordinator.busy()


def test_the_same_fault_seen_twice_is_one_restart(faults):
    first, second = FakeMember("first", ["0"]), FakeMember("second", ["0"])
    coordinator = _GPUFaultCoordinator([first, second])

    coordinator.report_worker(first, "cuda_error", "illegal memory access")
    coordinator.report_worker(first, "worker_exit", "exited")
    coordinator.report_device(0, "GPU-aaaa-0000", 31)

    assert len(coordinator._episodes) == 1
    assert faults == [(["0"], "cuda_error")]
    assert len(first.faulted) == 1 and len(second.faulted) == 1


@pytest.mark.parametrize(
    "devices, index, uuid, affected",
    [
        (None, 3, "GPU-dddd", True),
        (["1"], 1, "GPU-bbbb", True),
        (["1"], 0, "GPU-aaaa", False),
        (["GPU-bbbb"], 1, "GPU-bbbb-1111", True),
        (["GPU-bbbb"], 0, "GPU-aaaa-0000", False),
        ([], 0, "GPU-aaaa-0000", False),
    ],
)
def test_an_xid_error_reaches_the_workers_that_see_its_gpu(
    faults, devices, index, uuid, affected
):
    member = FakeMember("member", devices)
    coordinator = _GPUFaultCoordinator([member])

    coordinator.report_device(index, uuid, 79)

    assert bool(member.faulted) == affected


def test_a_fault_reaches_every_mps_worker_sharing_a_gpu_with_its_origin(faults):
    origin = FakeMember("origin", ["0", "1"])
    on_one = FakeMember("on-one", ["1"])
    everywhere = FakeMember("everywhere", None)
    elsewhere = FakeMember("elsewhere", ["2"])
    without_mps = FakeMember("without-mps", ["0"], mps=False)
    cpu_only = FakeMember("cpu-only", [], mps=False)
    coordinator = _GPUFaultCoordinator(
        [origin, on_one, everywhere, elsewhere, without_mps, cpu_only]
    )

    coordinator.report_worker(origin, "cuda_error", "illegal memory access")

    (episode,) = coordinator._episodes
    assert isinstance(episode, _FaultEpisode)
    assert episode.members == {origin, on_one, everywhere}
    assert faults == [(["0", "1"], "cuda_error")]
