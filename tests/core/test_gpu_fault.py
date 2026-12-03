"""
Restarting every worker on a GPU after a fatal fault, on CPU: the predictors raise
the errors a GPU fault produces, and mps=True stands for a GPU shared through MPS.
"""

import asyncio
import logging
import os
import textwrap
import threading
import time
import types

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
    SupervisedWorker,
    WorkerSpec,
    WorkerSupervisor,
    _FaultEpisode,
    _GPUFaultCoordinator,
    spawn_worker,
)

# A stand-in for torch inside the worker, whose CUDA context a fault breaks: as
# with a real sticky error, every later CUDA call fails.
FAKE_TORCH = textwrap.dedent(
    """
    import types

    FAULT = "CUDA error: an illegal memory access was encountered"
    # The device whose context a fault broke; device 0 is the current one.
    state = {"faulted": None}


    def _synchronize(device=None):
        if state["faulted"] == (0 if device is None else device):
            raise RuntimeError(FAULT)


    cuda = types.SimpleNamespace(
        is_initialized=lambda: True,
        device_count=lambda: 2,
        current_device=lambda: 0,
        synchronize=_synchronize,
    )
    # The predictor uses both devices.
    _C = types.SimpleNamespace(_cuda_hasPrimaryContext=lambda device: True)
    """
)

FAULTY_PREDICTOR = textwrap.dedent(
    """
    import os
    import time

    import torch


    HERE = os.path.dirname(os.path.abspath(__file__))


    def _flag(name):
        return os.path.join(HERE, name)


    def _wait_while(name):
        while os.path.exists(_flag(name)):
            time.sleep(0.02)


    class Predictor:
        def setup(self):
            # A slow start, held for as long as the "slow-setup" flag exists.
            if os.path.exists(_flag("slow-setup")):
                open(_flag(f"setup-started-{os.getpid()}"), "w").close()
                _wait_while("slow-setup")

        def predict(
            self,
            fault=False,
            fault_device=0,
            message=None,
            oom=False,
            exit_code=None,
            block=0.0,
            started=None,
            hold=None,
        ):
            if started is not None:
                open(_flag(started), "w").close()
            if hold is not None:
                _wait_while(hold)
            if fault:
                torch.state["faulted"] = fault_device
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
    # Nor its GPUs: the workers' GPUs stay as the tests write them.
    monkeypatch.setattr(worker_module, "gpu_uuids", lambda: {})


def one_fault_on_gpu_0(faults):
    """
    The response and the exit of the worker that hit the fault race to report it:
    either reports it, once.
    """
    return len(faults) == 1 and faults[0] in (
        (["0"], "cuda_error"),
        (["0"], "worker_exit"),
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
    assert one_fault_on_gpu_0(faults), faults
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


def test_a_gpu_fault_nobody_waits_for_still_restarts_the_gpu(
    supervisors, faults, tmp_path
):
    supervisor = supervisors(GROUPS)
    before = pids(supervisor)
    process = supervisor["a"]._worker.process
    (tmp_path / "hold").touch()

    async def run():
        request = asyncio.ensure_future(
            supervisor["a"].predict(
                {"fault": True, "started": "started", "hold": "hold"}, timeout=60.0
            )
        )
        await asyncio.get_running_loop().run_in_executor(
            None, wait_until, (tmp_path / "started").exists
        )
        # The caller gives up while the request runs: its response is dropped.
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request

    asyncio.run(run())
    (tmp_path / "hold").unlink()

    wait_until(lambda: restarted(supervisor, ["a", "b"], before))
    wait_until(supervisor.is_ready)
    # The worker exited on its own, from a request thread.
    assert process.exitcode == GPU_FAULT_EXIT_CODE
    assert supervisor["c"].pid == before["c"]
    assert faults == [(["0"], "worker_exit")]


def test_an_exit_code_alone_is_a_plain_crash(supervisors, faults):
    supervisor = supervisors(GROUPS)
    before = pids(supervisor)

    with pytest.raises(WorkerUnavailableError) as error:
        asyncio.run(
            supervisor["a"].predict({"exit_code": GPU_FAULT_EXIT_CODE}, timeout=30.0)
        )

    assert not isinstance(error.value, GPUFaultError)
    wait_until(lambda: restarted(supervisor, ["a"], before))
    assert supervisor["b"].pid == before["b"]
    assert supervisor["b"].restarts == 0
    assert faults == []


def test_a_gpu_fault_fails_the_other_requests_of_its_worker_as_such(
    tmp_path, monkeypatch
):
    (tmp_path / "cogito_faulty_predictor.py").write_text(FAULTY_PREDICTOR)
    (tmp_path / "torch.py").write_text(FAKE_TORCH)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "hold").touch()
    spec = WorkerSpec(
        name="alone",
        class_path="cogito_faulty_predictor:Predictor",
        concurrency=2,
    )
    worker = spawn_worker(spec, start_timeout=60.0)
    try:

        async def run():
            other = asyncio.ensure_future(
                worker.predict({"started": "started", "hold": "hold"}, timeout=60.0)
            )
            await asyncio.get_running_loop().run_in_executor(
                None, wait_until, (tmp_path / "started").exists
            )
            with pytest.raises(GPUFaultError):
                await worker.predict({"fault": True}, timeout=60.0)
            with pytest.raises(GPUFaultError) as error:
                await asyncio.wait_for(other, timeout=30.0)
            return error.value

        error = asyncio.run(run())
        assert "illegal memory access" not in str(error)
        wait_until(lambda: not worker.process.is_alive())
        assert worker.process.exitcode == GPU_FAULT_EXIT_CODE
        assert worker.gpu_fault_reported
    finally:
        (tmp_path / "hold").unlink()
        worker.stop(timeout=5.0)


def test_a_fault_on_a_device_that_is_not_the_current_one_restarts_the_gpu(
    supervisors, faults
):
    supervisor = supervisors(GROUPS)
    before = pids(supervisor)

    with pytest.raises(GPUFaultError):
        asyncio.run(
            supervisor["a"].predict({"fault": True, "fault_device": 1}, timeout=30.0)
        )

    wait_until(lambda: restarted(supervisor, ["a", "b"], before))
    assert one_fault_on_gpu_0(faults), faults


def test_a_gpu_fault_aborts_a_neighbour_that_is_still_starting(
    supervisors, faults, tmp_path
):
    supervisor = supervisors({"a": "0", "b": "0"})
    before = pids(supervisor)
    (tmp_path / "slow-setup").touch()
    try:
        # b crashes, and its restart hangs in setup().
        with pytest.raises(WorkerUnavailableError):
            asyncio.run(supervisor["b"].predict({"exit_code": 1}, timeout=30.0))
        wait_until(lambda: list(tmp_path.glob("setup-started-*")))

        with pytest.raises(GPUFaultError):
            asyncio.run(supervisor["a"].predict({"fault": True}, timeout=30.0))

        # Well before the 60s start_timeout: b's start was abandoned, not waited for.
        # a starts again with the slow setup too, so its new process is the sign.
        wait_until(
            lambda: len(list(tmp_path.glob("setup-started-*"))) >= 3, timeout=30.0
        )
    finally:
        (tmp_path / "slow-setup").unlink()
    wait_until(lambda: restarted(supervisor, ["a", "b"], before))
    wait_until(supervisor.is_ready)
    assert one_fault_on_gpu_0(faults), faults


def test_after_an_nvml_report_every_worker_follows_the_restart_policy(
    supervisors, faults
):
    supervisor = supervisors(
        GROUPS,
        policy=RestartPolicy(initial_delay=0.01, max_delay=0.05, max_restarts=0),
    )
    before = pids(supervisor)

    supervisor._coordinator.report_device(0, "GPU-aaaa-0000", 79)

    # Nobody hit the fault: no worker restarts for free, so a GPU that keeps
    # failing ends up given up on.
    wait_until(lambda: supervisor["a"]._gave_up and supervisor["b"]._gave_up)
    assert supervisor["c"].pid == before["c"]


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
    assert one_fault_on_gpu_0(faults), faults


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
        self.gpus = self.devices
        self.mps = mps
        self.stopping = False
        self.faulted = []
        self.episodes = []

    def fault(self, episode, detail):
        self.faulted.append(detail)
        self.episodes.append(episode)
        return True


def test_an_xid_never_restarts_a_worker_on_a_mig_instance(faults):
    # MIG workers run without MPS: an Xid of their GPU is not matched to them by
    # its index; their own CUDA error restarts them.
    first = FakeMember("first", ["MIG-1g"], mps=False)
    second = FakeMember("second", ["MIG-3g"], mps=False)
    shared = FakeMember("shared", ["1"])
    coordinator = _GPUFaultCoordinator([first, second, shared])

    coordinator.report_device(0, "GPU-aaaa-0000", 79)

    assert (first.faulted, second.faulted) == ([], [])
    assert not coordinator.busy()


def test_a_fault_on_a_mig_instance_restarts_its_worker_alone(faults, caplog):
    caplog.set_level(logging.ERROR, logger="cogito.core.worker")
    first = FakeMember("first", ["MIG-1g"], mps=False)
    second = FakeMember("second", ["MIG-3g"], mps=False)
    coordinator = _GPUFaultCoordinator([first, second])

    coordinator.report_worker(first, "cuda_error", "illegal memory access")

    assert len(first.faulted) == 1 and second.faulted == []
    [record] = [r for r in caplog.records if r.getMessage().startswith("Fatal")]
    assert record.getMessage() == "Fatal GPU fault: restarting the worker"
    assert record.workers == ["first"]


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


def test_faults_on_two_gpus_a_worker_shares_wait_for_each_other(faults):
    a, b, c = (
        FakeMember("a", ["0"]),
        FakeMember("b", ["0", "1"]),
        FakeMember("c", ["1"]),
    )
    coordinator = _GPUFaultCoordinator([a, b, c])
    coordinator.report_device(0, "GPU-aaaa-0000", 79)
    coordinator.report_device(1, "GPU-bbbb-1111", 79)

    (episode,) = coordinator._episodes
    assert episode.members == {a, b, c}
    assert len(c.faulted) == 1 and len(b.faulted) == 1
    released = threading.Event()

    def recover_c():
        coordinator.wait_all_down(c.episodes[0], c)
        released.set()

    threading.Thread(target=recover_c, daemon=True).start()
    # a joined through its first episode, merged since.
    threading.Thread(
        target=coordinator.wait_all_down, args=(a.episodes[0], a), daemon=True
    ).start()
    # Not while b, a client of GPU 1 too, is still up.
    assert not released.wait(0.3)

    assert coordinator.wait_all_down(b.episodes[0], b) is episode
    assert released.wait(5.0)
    assert not coordinator.busy()


def _supervised(monkeypatch, devices="0", gpus=None, **env):
    monkeypatch.setattr(worker_module, "gpu_uuids", lambda: dict(gpus or {}))
    return SupervisedWorker(
        WorkerSpec(
            name="w",
            class_path="unused:Predictor",
            cuda_visible_devices=devices,
            mps=True,
            env=env,
        )
    )


HOST = {0: "GPU-aaaa-0000", 1: "GPU-bbbb-1111"}


@pytest.mark.parametrize(
    "devices, env, gpus",
    [
        ("1", {}, {"GPU-bbbb-1111"}),
        ("0,GPU-bbbb", {}, {"GPU-aaaa-0000", "GPU-bbbb-1111"}),
        # Unknown: taken to see every GPU.
        ("MIG-1234", {}, None),
        ("GPU-b", {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}, {"GPU-bbbb-1111"}),
        ("1", {"CUDA_DEVICE_ORDER": "FASTEST_FIRST"}, None),
        ("7", {}, None),
    ],
)
def test_worker_gpus_are_named_by_nvml_uuid(monkeypatch, devices, env, gpus):
    worker = _supervised(monkeypatch, devices, HOST, **env)

    assert worker.gpus == (frozenset(gpus) if gpus is not None else None)


def test_worker_gpus_stay_as_written_without_nvml(monkeypatch):
    assert _supervised(monkeypatch, "0").gpus == frozenset({"0"})


def test_an_index_and_a_uuid_share_a_gpu_when_nvml_cannot_tell(faults):
    by_index, by_uuid = FakeMember("by-index", ["0"]), FakeMember("by-uuid", ["GPU-a"])
    coordinator = _GPUFaultCoordinator([by_index, by_uuid])

    coordinator.report_worker(by_index, "cuda_error", "illegal memory access")

    assert by_uuid.faulted


@pytest.mark.parametrize(
    "first, second, shared",
    [
        ("GPU-aaaa", "GPU-aaaa-0000", True),
        ("GPU-aaaa-0000", "GPU-aaaa", True),
        ("GPU-aaaa", "GPU-bbbb-1111", False),
    ],
)
def test_a_uuid_prefix_shares_a_gpu_with_its_full_uuid_when_nvml_cannot_tell(
    faults, first, second, shared
):
    origin, neighbour = FakeMember("origin", [first]), FakeMember("other", [second])
    coordinator = _GPUFaultCoordinator([origin, neighbour])

    coordinator.report_worker(origin, "cuda_error", "illegal memory access")

    assert bool(neighbour.faulted) is shared


def test_an_xid_error_finds_a_worker_named_by_index_through_its_uuid(
    monkeypatch, faults
):
    worker = _supervised(monkeypatch, "1", HOST)
    member = FakeMember("member", None)
    member.gpus = worker.gpus
    coordinator = _GPUFaultCoordinator([member])

    coordinator.report_device(0, "GPU-aaaa-0000", 79)
    assert not member.faulted
    coordinator.report_device(1, "GPU-bbbb-1111", 79)
    assert member.faulted


def test_a_new_fault_finds_a_worker_whose_last_fault_is_over(monkeypatch):
    worker = _supervised(monkeypatch)
    worker._monitor = threading.Thread()
    over, ongoing = _FaultEpisode([worker], None), _FaultEpisode([worker], None)
    over.closed = True

    worker._fault = ongoing
    assert not worker.fault(_FaultEpisode([worker], None), "again")
    worker._fault = over
    assert worker.fault(ongoing, "new fault")
    assert worker._fault is ongoing


def test_recovery_waits_for_a_fault_that_came_once_the_last_one_was_over(
    monkeypatch,
):
    worker = _supervised(monkeypatch)
    coordinator = _GPUFaultCoordinator([worker])
    worker._coordinator = coordinator
    over = _FaultEpisode([worker], None)
    coordinator._episodes.append(over)
    worker._fault = _FaultEpisode([worker], None)

    assert worker._recover(over, 0) == (None, 0)
    assert over.closed


def test_a_monitor_that_exited_takes_no_fault(monkeypatch):
    worker = _supervised(monkeypatch)
    worker._monitor = threading.Thread()
    worker._monitor_exited = True

    assert not worker.fault(_FaultEpisode([worker], None), "late fault")
    assert worker._fault is None


def test_a_report_tying_two_restarting_episodes_merges_them(faults):
    a, b = FakeMember("a", ["0"]), FakeMember("b", ["0", "2"])
    c, d = FakeMember("c", ["1", "2"]), FakeMember("d", ["1"])
    coordinator = _GPUFaultCoordinator([a, b, c, d])
    coordinator.report_device(0, "GPU-aaaa-0000", 79)
    coordinator.report_device(1, "GPU-bbbb-1111", 79)
    assert len(coordinator._episodes) == 2

    # Every worker on GPU 2 is restarting already, in two separate episodes.
    coordinator.report_device(2, "GPU-cccc-2222", 79)

    (episode,) = coordinator._episodes
    assert episode.members == {a, b, c, d}
    released = threading.Event()

    def recover_b():
        coordinator.wait_all_down(b.episodes[0], b)
        released.set()

    threading.Thread(target=recover_b, daemon=True).start()
    coordinator.leave(a)
    # Not while c, a client of GPU 2 too, is still up.
    assert not released.wait(0.3)
    coordinator.leave(c)
    coordinator.leave(d)
    assert released.wait(5.0)


def test_an_interrupted_start_terminates_its_worker_once(tmp_path, monkeypatch):
    (tmp_path / "cogito_faulty_predictor.py").write_text(FAULTY_PREDICTOR)
    (tmp_path / "torch.py").write_text(FAKE_TORCH)
    monkeypatch.syspath_prepend(str(tmp_path))
    terminated = []
    real_terminate = worker_module.PredictorWorker.terminate

    def terminate(self, timeout=10.0):
        terminated.append(self)
        real_terminate(self, timeout)

    monkeypatch.setattr(worker_module.PredictorWorker, "terminate", terminate)
    worker = SupervisedWorker(
        WorkerSpec(name="alone", class_path="cogito_faulty_predictor:Predictor"),
        start_timeout=60.0,
    )
    watching = threading.Event()
    real_watch = worker._watch

    def watch(predictor_worker):
        watching.set()
        real_watch(predictor_worker)

    worker._watch = watch
    real_start = threading.Thread.start

    def start(thread):
        real_start(thread)
        if thread.name.startswith("cogito-supervisor-"):
            # Once the monitor watches the worker: it then sees the stop too.
            assert watching.wait(30.0)
            raise KeyboardInterrupt()

    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", start)
        with pytest.raises(KeyboardInterrupt):
            worker.start()

    # By start() alone: the monitor does not terminate a worker it did not kill.
    assert len(terminated) == 1
    worker.stop(timeout=5.0)


def test_a_worker_that_never_exits_does_not_hold_the_gpu_forever(faults, caplog):
    first, stuck = FakeMember("first", ["0"]), FakeMember("stuck", ["0"])
    coordinator = _GPUFaultCoordinator([first, stuck])
    coordinator.report_device(0, "GPU-aaaa-0000", 79)
    (episode,) = coordinator._episodes
    released = threading.Event()

    def recover_first():
        coordinator.wait_all_down(episode, first, timeout=0.5)
        released.set()

    threading.Thread(target=recover_first, daemon=True).start()

    assert released.wait(10.0)
    (record,) = [r for r in caplog.records if "still up" in r.getMessage()]
    assert record.waiting_for == ["stuck"]
    # Not ready until the stuck worker is gone too.
    assert coordinator.busy()
    # Its own next fault is a new one, not this one seen again.
    assert first not in episode.members
    coordinator.report_worker(first, "cuda_error", "illegal memory access")
    assert len(first.faulted) == 2
    coordinator.leave(first)
    coordinator.wait_all_down(episode, stuck)
    assert not coordinator.busy()


def _released_from_a_stuck_worker(monkeypatch, policy):
    """
    A worker whose GPU fault restart gave up waiting for "stuck", and a _spawn that
    fails, as under MPS, while the "attached" flag is set. While "hold" is set,
    _spawn sets "entered" and waits for "release" first.
    """
    worker = _supervised(monkeypatch)
    worker.policy = policy
    worker.start_timeout = 0.2
    stuck = FakeMember("stuck", ["0"])
    coordinator = _GPUFaultCoordinator([worker, stuck])
    worker._coordinator = coordinator
    episode = _FaultEpisode([worker, stuck], None)
    coordinator._episodes.append(episode)
    worker._fault = episode
    t = types.SimpleNamespace(
        worker=worker,
        coordinator=coordinator,
        episode=episode,
        stuck=stuck,
        attached=threading.Event(),
        hold=threading.Event(),
        entered=threading.Event(),
        release=threading.Event(),
        started=object(),
        starts=[],
    )
    t.attached.set()

    def spawn(spec, start_timeout, abort=()):
        if t.hold.is_set():
            t.entered.set()
            assert t.release.wait(timeout=30.0)
        t.starts.append(t.attached.is_set())
        if t.attached.is_set():
            raise worker_module.WorkerStartError(spec.name, "MPS refused the client")
        return t.started

    monkeypatch.setattr(worker_module, "_spawn", spawn)
    return t


def test_a_stuck_worker_does_not_use_up_the_restarts_of_the_others(monkeypatch, caplog):
    policy = RestartPolicy(initial_delay=0.01, max_delay=0.02, max_restarts=1)
    t = _released_from_a_stuck_worker(monkeypatch, policy)
    result = []
    recovering = threading.Thread(
        target=lambda: result.append(t.worker._recover(t.episode, 0)), daemon=True
    )
    recovering.start()

    # Far more failed starts than max_restarts, and still trying.
    wait_until(lambda: len(t.starts) >= 10, timeout=30.0)
    assert not t.worker._gave_up and recovering.is_alive()
    uncounted = [r for r in caplog.records if "without counting" in r.getMessage()]
    assert uncounted and uncounted[-1].waiting_for == ["stuck"]
    assert t.coordinator.busy()

    # Hold the next start, so it was chosen while the stuck worker was still up:
    # it does not count whatever the scheduling.
    t.hold.set()
    assert t.entered.wait(timeout=30.0)
    # The stuck worker exits at last: MPS takes clients again.
    t.attached.clear()
    t.coordinator.wait_all_down(t.episode, t.stuck)
    t.release.set()

    recovering.join(timeout=30.0)
    assert not recovering.is_alive()
    assert result == [(t.started, 0)]
    assert t.worker._worker is t.started and not t.worker._gave_up
    assert t.worker._open_faults == [] and t.worker._uncounted_restarts == 0
    assert not t.coordinator.busy()


def test_failed_starts_count_again_once_the_stuck_worker_is_gone(monkeypatch):
    policy = RestartPolicy(initial_delay=0.01, max_delay=0.02, max_restarts=2)
    t = _released_from_a_stuck_worker(monkeypatch, policy)
    result = []
    recovering = threading.Thread(
        target=lambda: result.append(t.worker._recover(t.episode, 0)), daemon=True
    )
    recovering.start()
    wait_until(lambda: len(t.starts) >= 5, timeout=30.0)

    # Gone, but the GPU still refuses the worker: the policy applies again.
    t.coordinator.wait_all_down(t.episode, t.stuck)

    recovering.join(timeout=30.0)
    assert result == [(worker_module._STOPPED, 2)]
    assert t.worker._gave_up


def test_a_crash_after_a_successful_start_counts_while_a_peer_is_still_stuck(
    monkeypatch,
):
    policy = RestartPolicy(initial_delay=0.01, max_delay=0.02, max_restarts=1)
    t = _released_from_a_stuck_worker(monkeypatch, policy)
    t.episode.down.add(t.worker)
    t.worker._fault = None
    t.worker._open_faults = [t.episode]

    # The GPU takes the worker although the stuck peer is still up.
    t.attached.clear()
    assert t.worker._restart(0) == (t.started, 0)
    assert t.worker._open_faults == [] and t.worker._uncounted_restarts == 0

    # A later ordinary crash follows the policy, the peer being still up.
    t.attached.set()
    assert t.worker._restart(0) == (worker_module._STOPPED, 1)
    assert t.worker._gave_up
    assert t.coordinator.still_up(t.episode) == ["stuck"]


def test_a_later_fault_on_another_gpu_does_not_hide_a_peer_still_stuck(monkeypatch):
    # A worker on GPUs 0 and 1: it timed out of the GPU 0 fault ("stuck" still up)
    # and a later fault on GPU 1 opened a separate episode, now over.
    policy = RestartPolicy(initial_delay=0.01, max_delay=0.02, max_restarts=1)
    t = _released_from_a_stuck_worker(monkeypatch, policy)
    t.episode.down.add(t.worker)
    t.worker._fault = None
    other = FakeMember("other", ["1"])
    later = _FaultEpisode([t.worker, other], None)
    later.down.update([t.worker, other])
    later.closed = True
    t.worker._open_faults = [t.episode, later]

    result = []
    restarting = threading.Thread(
        target=lambda: result.append(t.worker._restart(0)), daemon=True
    )
    restarting.start()
    wait_until(lambda: len(t.starts) >= 5, timeout=30.0)
    assert not t.worker._gave_up and restarting.is_alive()
    assert t.worker._open_faults == [t.episode]

    t.coordinator.wait_all_down(t.episode, t.stuck)
    restarting.join(timeout=30.0)
    assert result == [(worker_module._STOPPED, 1)]
    assert t.worker._gave_up
