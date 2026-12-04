import asyncio
import json
import logging
import os
import queue
import socket
import sys
import tempfile
import time
import types

import pytest

from cogito import gpu
from cogito.api import handlers
from cogito.gpu import (
    GPU_MEMORY_LIMIT_ENV,
    GPUDevice,
    GPUFaultWatcher,
    GPUInventory,
    GPUUsage,
    MIGDevice,
    apply_memory_limit,
    cuda_context_faulted,
    describe_memory_cap,
    format_active_thread_percentage,
    format_pinned_device_mem_limit,
    gpu_inventory,
    gpu_usage,
    gpu_uuids,
    host_pid_namespace,
    is_cuda_out_of_memory,
    is_fatal_gpu_error,
    mps_running,
)

GB = 1024**3


class FakeCuda:
    def __init__(self, totals, available=True, fail=False):
        self.totals = totals
        self.available = available
        self.fail = fail
        self.fractions = {}

    def is_available(self):
        return self.available

    def device_count(self):
        return len(self.totals)

    def get_device_properties(self, device):
        return types.SimpleNamespace(total_memory=self.totals[device])

    def set_per_process_memory_fraction(self, fraction, device):
        if self.fail:
            raise RuntimeError("CUDA error: no CUDA-capable device is detected")
        self.fractions[device] = fraction


@pytest.fixture
def fake_torch(monkeypatch):
    """Install a fake torch module and return a function that sets its devices."""

    def install(totals, **kwargs):
        cuda = FakeCuda(totals, **kwargs)
        monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
        return cuda

    return install


def test_format_pinned_device_mem_limit_names_devices_by_worker_ordinal():
    # Physical GPUs 3 and 5 are devices 0 and 1 inside the worker.
    assert format_pinned_device_mem_limit("3,5", 4 * GB) == "0=4096MB,1=4096MB"


def test_format_pinned_device_mem_limit_names_uuids_by_worker_ordinal():
    assert (
        format_pinned_device_mem_limit("GPU-8f3a, GPU-12bc", 512 * 1024**2)
        == "0=512MB,1=512MB"
    )


@pytest.mark.parametrize("devices", ["0,,1", "0,-1", "0,-1,2", "0, -1"])
def test_format_pinned_device_mem_limit_stops_where_cuda_stops(devices):
    # CUDA sees only device 0 in each of these: an entry for a second one would
    # make the driver drop every limit.
    assert format_pinned_device_mem_limit(devices, 4 * GB) == "0=4096MB"


def test_format_pinned_device_mem_limit_rounds_down_to_megabytes():
    assert format_pinned_device_mem_limit("1", 1024**2 * 3 + 1023) == "0=3MB"


def test_apply_memory_limit_sets_the_fraction_of_each_device(fake_torch):
    cuda = fake_torch([16 * GB, 8 * GB])

    assert apply_memory_limit(4 * GB) is True

    assert cuda.fractions == {0: 0.25, 1: 0.5}


def test_apply_memory_limit_never_goes_beyond_the_whole_device(fake_torch):
    cuda = fake_torch([8 * GB])

    assert apply_memory_limit(16 * GB) is True

    assert cuda.fractions == {0: 1.0}


def test_apply_memory_limit_reads_the_worker_env(fake_torch, monkeypatch):
    cuda = fake_torch([16 * GB])
    monkeypatch.setenv(GPU_MEMORY_LIMIT_ENV, str(8 * GB))

    assert apply_memory_limit() is True

    assert cuda.fractions == {0: 0.5}


def test_apply_memory_limit_without_a_limit_does_nothing(fake_torch, monkeypatch):
    cuda = fake_torch([16 * GB])
    monkeypatch.delenv(GPU_MEMORY_LIMIT_ENV, raising=False)

    assert apply_memory_limit() is False

    assert cuda.fractions == {}


@pytest.mark.parametrize("value", ["lots", "0", "-1"])
def test_apply_memory_limit_ignores_an_invalid_limit(
    fake_torch, monkeypatch, caplog, value
):
    cuda = fake_torch([16 * GB])
    monkeypatch.setenv(GPU_MEMORY_LIMIT_ENV, value)

    with caplog.at_level(logging.WARNING, logger="cogito.gpu"):
        assert apply_memory_limit() is False

    assert cuda.fractions == {}
    assert caplog.records


def test_apply_memory_limit_without_torch_does_nothing(monkeypatch):
    # None in sys.modules makes `import torch` raise ImportError.
    monkeypatch.setitem(sys.modules, "torch", None)

    assert apply_memory_limit(4 * GB) is False


def test_apply_memory_limit_survives_a_broken_torch_import(
    tmp_path, monkeypatch, caplog
):
    (tmp_path / "torch.py").write_text("raise OSError('libcudart.so: not found')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    with caplog.at_level(logging.WARNING, logger="cogito.gpu"):
        assert apply_memory_limit(4 * GB) is False

    assert "Unable to import torch" in caplog.text


def test_apply_memory_limit_without_cuda_does_nothing(fake_torch):
    cuda = fake_torch([16 * GB], available=False)

    assert apply_memory_limit(4 * GB) is False

    assert cuda.fractions == {}


def test_apply_memory_limit_logs_a_failure_instead_of_raising(fake_torch, caplog):
    fake_torch([16 * GB], fail=True)

    with caplog.at_level(logging.WARNING, logger="cogito.gpu"):
        assert apply_memory_limit(4 * GB) is False

    assert "Unable to cap the PyTorch allocator" in caplog.text


def test_mps_running_with_the_control_pipe(tmp_path):
    os.mkfifo(tmp_path / "control")

    assert mps_running(str(tmp_path)) is True


def test_mps_running_with_a_control_socket():
    # A short directory: a UNIX socket path has a small length limit.
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            server.bind(os.path.join(directory, "control"))

            assert mps_running(directory) is True
        finally:
            server.close()


def test_mps_running_without_the_control_pipe(tmp_path):
    assert mps_running(str(tmp_path)) is False


def test_mps_running_ignores_a_regular_control_file(tmp_path):
    (tmp_path / "control").write_text("")

    assert mps_running(str(tmp_path)) is False


def test_mps_running_without_the_pipe_directory(tmp_path):
    assert mps_running(str(tmp_path / "missing")) is False


def test_mps_running_reads_the_pipe_directory_from_the_env(tmp_path, monkeypatch):
    os.mkfifo(tmp_path / "control")
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", str(tmp_path))

    assert mps_running() is True


def test_mps_running_defaults_to_the_nvidia_pipe_directory(monkeypatch):
    monkeypatch.delenv("CUDA_MPS_PIPE_DIRECTORY", raising=False)
    checked = []

    def fake_stat(path):
        checked.append(path)
        raise FileNotFoundError(path)

    monkeypatch.setattr(gpu.os, "stat", fake_stat)

    assert mps_running() is False
    assert checked == ["/tmp/nvidia-mps/control"]


def test_mps_running_never_raises(monkeypatch):
    def fake_stat(path):
        raise PermissionError(path)

    monkeypatch.setattr(gpu.os, "stat", fake_stat)

    assert mps_running("/somewhere") is False


@pytest.mark.parametrize(
    "compute, percentage",
    [
        (1.0, "100"),
        (0.5, "50"),
        (0.29, "29"),
        (0.125, "13"),
        (0.145, "15"),
        (0.285, "29"),
        (0.575, "58"),
        (0.004, "1"),
        (0.001, "1"),
    ],
)
def test_format_active_thread_percentage(compute, percentage):
    assert format_active_thread_percentage(compute) == percentage


def torch_error(module, name="OutOfMemoryError"):
    """A class standing in for one of torch's, without importing torch."""
    return type(name, (RuntimeError,), {"__module__": module})


@pytest.mark.parametrize(
    "error",
    [
        torch_error("torch")("Allocation failed"),
        torch_error("torch.cuda")("Allocation failed"),
        type("Custom", (torch_error("torch.cuda"),), {})("Allocation failed"),
        RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"),
        RuntimeError("CUDA error: out of memory\nCUDA kernel errors might be ..."),
        RuntimeError("cuda out of memory"),
        RuntimeError("step 3 failed:\n  CUDA out of memory. Tried to allocate 2 GiB"),
        # A traceback re-raised in the message, as torch's ExceptionWrapper does.
        RuntimeError("Caught in replica 0.\nRuntimeError: CUDA out of memory. ..."),
        RuntimeError(
            "backend='inductor' raised:\nOutOfMemoryError: CUDA out of memory"
        ),
        RuntimeError("torch.OutOfMemoryError: CUDA error: out of memory"),
    ],
)
def test_is_cuda_out_of_memory(error):
    assert is_cuda_out_of_memory(error)


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("model exploded"),
        MemoryError("out of memory"),
        torch_error("not_torch")("Allocation failed"),
        torch_error("torchvision")("Allocation failed"),
        torch_error("torch", name="AcceleratorError")("device-side assert"),
        # Only quoting the message, e.g. echoing a request input.
        ValueError("unsupported prompt: CUDA out of memory"),
        RuntimeError("expected 'CUDA error: out of memory' in the log"),
        ValueError("bad prompt: RuntimeError: CUDA out of memory"),
    ],
)
def test_is_not_cuda_out_of_memory(error):
    assert not is_cuda_out_of_memory(error)


@pytest.mark.parametrize("raised", [RuntimeError, SystemExit])
def test_is_cuda_out_of_memory_never_raises(raised):
    class BrokenStr(Exception):
        def __str__(self):
            raise raised("cannot render")

    assert not is_cuda_out_of_memory(BrokenStr())


@pytest.mark.parametrize("raised", [KeyboardInterrupt, GeneratorExit])
def test_is_cuda_out_of_memory_lets_interruptions_through(raised):
    class BrokenStr(Exception):
        def __str__(self):
            raise raised("interrupted")

    with pytest.raises(raised):
        is_cuda_out_of_memory(BrokenStr())


def raised_from(error, cause=None, context=None, suppress_context=False):
    """error with the given chain, as raise ... from ... inside an except sets it."""
    error.__cause__ = cause
    error.__context__ = context
    error.__suppress_context__ = suppress_context
    return error


OOM = RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")


@pytest.mark.parametrize(
    "error",
    [
        raised_from(ValueError("predict failed"), cause=OOM, context=OOM),
        raised_from(
            ValueError("outer"),
            cause=raised_from(KeyError("inner"), cause=torch_error("torch")("x")),
        ),
        # The chain Python prints: __cause__ wins over __context__.
        raised_from(ValueError("outer"), cause=OOM, context=ValueError("other")),
    ],
)
def test_is_cuda_out_of_memory_follows_the_chain(error):
    assert is_cuda_out_of_memory(error)


@pytest.mark.parametrize(
    "error",
    [
        # Raised while handling an out-of-memory error, e.g. in a fallback.
        raised_from(ValueError("bad item"), context=OOM),
        raised_from(ValueError("bad item"), context=torch_error("torch")("x")),
        raised_from(ValueError("predict failed"), context=OOM, suppress_context=True),
    ],
)
def test_is_cuda_out_of_memory_does_not_follow_the_context(error):
    assert not is_cuda_out_of_memory(error)


@pytest.mark.parametrize(
    "error",
    [
        # raise RuntimeError(f"inference failed: {oom}"), without "from".
        raised_from(RuntimeError(f"inference failed: {OOM}"), context=OOM),
        raised_from(
            RuntimeError(f"step 3: step 2: {OOM}"),
            context=raised_from(RuntimeError(f"step 2: {OOM}"), context=OOM),
        ),
        raised_from(
            RuntimeError("retry failed: CUDA OOM"),
            context=torch_error("torch")("CUDA OOM"),
        ),
    ],
)
def test_is_cuda_out_of_memory_follows_a_context_its_message_quotes(error):
    assert is_cuda_out_of_memory(error)


@pytest.mark.parametrize(
    "error",
    [
        # Quoting it but suppressing it: raise ... from None.
        raised_from(
            RuntimeError(f"inference failed: {OOM}"), context=OOM, suppress_context=True
        ),
        # An empty message is in every message: it proves nothing.
        raised_from(RuntimeError("inference failed"), context=torch_error("torch")()),
        # Quoting only part of it.
        raised_from(RuntimeError("failed: CUDA out of memory"), context=OOM),
        # Only the inner link quotes its context: the walk stops at the outer one.
        raised_from(
            ValueError("predict failed"),
            context=raised_from(RuntimeError(f"step 2: {OOM}"), context=OOM),
        ),
    ],
)
def test_is_cuda_out_of_memory_does_not_follow_an_unquoted_context(error):
    assert not is_cuda_out_of_memory(error)


def test_is_cuda_out_of_memory_follows_a_quoted_context_outside_message_types():
    error = raised_from(KeyError(f"lookup: {OOM}"), context=OOM)
    assert is_cuda_out_of_memory(error, message_types=(RuntimeError,))


class BrokenStr(Exception):
    def __str__(self):
        raise AttributeError("cannot render")


def test_is_cuda_out_of_memory_walks_past_a_broken_str():
    assert is_cuda_out_of_memory(raised_from(BrokenStr(), cause=OOM))


class Falsy(RuntimeError):
    def __bool__(self):
        return False


def test_is_cuda_out_of_memory_follows_a_falsy_cause():
    oom = Falsy(OOM.args[0])

    assert is_cuda_out_of_memory(raised_from(ValueError("predict failed"), cause=oom))


def test_a_fatal_cuda_error_later_in_the_chain_takes_precedence():
    fault = raised_from(
        RuntimeError("CUDA error: an illegal memory access was encountered"),
        cause=OOM,
    )

    assert not is_cuda_out_of_memory(fault)
    assert not is_cuda_out_of_memory(raised_from(ValueError("outer"), cause=fault))


def test_is_cuda_out_of_memory_stops_on_a_cycle():
    first, second = ValueError("first"), ValueError("second")
    raised_from(first, cause=second)
    raised_from(second, cause=first)

    assert not is_cuda_out_of_memory(first)


def test_is_cuda_out_of_memory_follows_a_bounded_chain():
    def chain(length):
        error = OOM
        for index in range(length - 1):
            error = raised_from(ValueError(f"wrapper {index}"), cause=error)
        return error

    assert is_cuda_out_of_memory(chain(gpu._EXCEPTION_CHAIN_LIMIT))
    assert not is_cuda_out_of_memory(chain(gpu._EXCEPTION_CHAIN_LIMIT + 1))


def test_message_types_restrict_the_message_match_per_link():
    wrapped = raised_from(ValueError("predict failed"), cause=OOM)
    echoed = raised_from(ValueError(OOM.args[0]), cause=KeyError("input"))
    torch_oom = raised_from(ValueError("outer"), cause=torch_error("torch")("x"))

    assert is_cuda_out_of_memory(wrapped, message_types=(RuntimeError,))
    assert not is_cuda_out_of_memory(echoed, message_types=(RuntimeError,))
    assert is_cuda_out_of_memory(torch_oom, message_types=(RuntimeError,))


def test_message_types_restrict_the_fatal_check_per_link():
    echoed_fault = raised_from(
        ValueError("bad prompt: cuda an illegal memory access was encountered"),
        cause=OOM,
    )

    assert is_cuda_out_of_memory(echoed_fault, message_types=(RuntimeError,))


def test_describe_memory_cap():
    assert describe_memory_cap(1536 * 1024**2 + 1) == "cap: 1536MB per device"
    assert describe_memory_cap(None) == "no GPU memory cap set"


class FakeNvml(types.ModuleType):
    """A fake pynvml module serving the given (uuid, name, total memory) devices."""

    def __init__(
        self,
        devices,
        init_error=None,
        count_error=None,
        failing=(),
        as_bytes=False,
        usage=None,
    ):
        super().__init__("pynvml")
        self.devices = devices
        # By index: used, utilization (gpu, memory) or an exception, processes
        # [(pid, used memory)] or an exception.
        self.usage = usage or {}
        self.init_error = init_error
        self.count_error = count_error
        # Indices whose handle cannot be read, e.g. NVML_ERROR_NO_PERMISSION.
        self.failing = failing
        self.as_bytes = as_bytes
        self.shutdowns = 0

    def nvmlInit(self):
        if self.init_error:
            raise self.init_error

    def nvmlShutdown(self):
        self.shutdowns += 1

    def nvmlDeviceGetCount(self):
        if self.count_error:
            raise self.count_error
        return len(self.devices)

    def nvmlDeviceGetHandleByIndex(self, index):
        if index in self.failing:
            raise RuntimeError("Insufficient Permissions")
        return index

    def _string(self, value):
        return value.encode() if self.as_bytes else value

    def nvmlDeviceGetUUID(self, handle):
        return self._string(self.devices[handle][0])

    def nvmlDeviceGetName(self, handle):
        return self._string(self.devices[handle][1])

    def nvmlDeviceGetMemoryInfo(self, handle):
        total = self.devices[handle][2]
        used = self.usage.get(handle, {}).get("used", 0)
        return types.SimpleNamespace(total=total, used=used, free=total - used)

    def nvmlDeviceGetUtilizationRates(self, handle):
        rates = self.usage.get(handle, {}).get("utilization", (0, 0))
        if isinstance(rates, Exception):
            raise rates
        return types.SimpleNamespace(gpu=rates[0], memory=rates[1])

    def nvmlDeviceGetComputeRunningProcesses(self, handle):
        processes = self.usage.get(handle, {}).get("processes", [])
        if isinstance(processes, Exception):
            raise processes
        return [
            types.SimpleNamespace(pid=pid, usedGpuMemory=used)
            for pid, used in processes
        ]


THREE_GPUS = [
    ("GPU-aaaa-0000", "NVIDIA A100-SXM4-80GB", 80 * GB),
    ("GPU-bbbb-1111", "NVIDIA A100-SXM4-80GB", 80 * GB),
    ("GPU-bbbc-2222", "NVIDIA L4", 24 * GB),
]


@pytest.fixture
def fake_nvml(monkeypatch):
    """
    Install a fake pynvml module, unset CUDA_VISIBLE_DEVICES and order CUDA devices
    by PCI bus, as workers are.
    """
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    def install(devices=THREE_GPUS, **kwargs):
        nvml = FakeNvml(devices, **kwargs)
        monkeypatch.setitem(sys.modules, "pynvml", nvml)
        return nvml

    return install


def _indices(inventory):
    return [device.index for device in inventory.devices]


def test_gpu_inventory_lists_every_device(fake_nvml):
    nvml = fake_nvml()

    inventory = gpu_inventory()

    assert inventory == GPUInventory(
        devices=(
            GPUDevice(0, "GPU-aaaa-0000", "NVIDIA A100-SXM4-80GB", 80 * GB),
            GPUDevice(1, "GPU-bbbb-1111", "NVIDIA A100-SXM4-80GB", 80 * GB),
            GPUDevice(2, "GPU-bbbc-2222", "NVIDIA L4", 24 * GB),
        )
    )
    assert nvml.shutdowns == 1


def test_gpu_inventory_decodes_bytes_from_older_bindings(fake_nvml):
    fake_nvml(as_bytes=True)

    device = gpu_inventory().devices[0]

    assert (device.uuid, device.name) == ("GPU-aaaa-0000", "NVIDIA A100-SXM4-80GB")


def test_gpu_inventory_follows_cuda_visible_devices_from_env(fake_nvml, monkeypatch):
    fake_nvml()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")

    assert _indices(gpu_inventory()) == [2, 0]


def test_gpu_inventory_argument_overrides_env(fake_nvml, monkeypatch):
    fake_nvml()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")

    assert _indices(gpu_inventory("1")) == [1]


def test_gpu_inventory_is_empty_when_every_gpu_is_hidden(fake_nvml, monkeypatch):
    fake_nvml()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    assert gpu_inventory() == GPUInventory()


@pytest.mark.parametrize(
    "devices, expected",
    [
        ("GPU-bbbc-2222", [2]),
        ("GPU-aaaa, 1", [0, 1]),
        # CUDA stops at the first invalid entry.
        ("0,,1", [0]),
        ("0,-1,2", [0]),
        ("0,7,1", [0]),
        ("0,GPU-ffff,1", [0]),
        # Not documented by CUDA: never guess, never count a device twice.
        ("0,GPU-bbb,2", [0]),
        ("1,1,2", [1]),
        ("1,GPU-bbbb-1111,2", [1]),
        # A MIG entry must be the UUID of a MIG instance NVML lists.
        ("0,MIG-GPU-aaaa-0000/1/0,1", [0]),
        # Only ASCII digits make an index.
        ("0,\u00b2,1", [0]),
        ("0,\u0663,1", [0]),
    ],
)
def test_gpu_inventory_reads_cuda_visible_devices_like_cuda(
    fake_nvml, devices, expected
):
    fake_nvml()

    assert _indices(gpu_inventory(devices)) == expected


def test_gpu_uuids_maps_every_nvml_index_whatever_is_visible(fake_nvml, monkeypatch):
    fake_nvml()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")

    assert gpu_uuids() == {0: "GPU-aaaa-0000", 1: "GPU-bbbb-1111", 2: "GPU-bbbc-2222"}


def test_gpu_uuids_is_empty_without_nvml(fake_nvml):
    fake_nvml(init_error=RuntimeError("NVML Shared Library Not Found"))

    assert gpu_uuids() == {}


def test_gpu_inventory_is_empty_without_pynvml(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    # A None entry makes "import pynvml" raise ImportError.
    monkeypatch.setitem(sys.modules, "pynvml", None)

    assert gpu_inventory() == GPUInventory()


def test_gpu_inventory_is_empty_when_nvml_is_unavailable(fake_nvml):
    nvml = fake_nvml(init_error=RuntimeError("NVML Shared Library Not Found"))

    assert gpu_inventory() == GPUInventory()
    assert nvml.shutdowns == 0


def test_gpu_inventory_is_empty_and_shuts_nvml_down_when_counting_fails(fake_nvml):
    nvml = fake_nvml(count_error=RuntimeError("Unknown Error"))

    assert gpu_inventory() == GPUInventory()
    assert nvml.shutdowns == 1


def test_gpu_inventory_leaves_out_only_a_gpu_nvml_cannot_read(fake_nvml, caplog):
    nvml = fake_nvml(failing={1})

    with caplog.at_level(logging.WARNING, logger="cogito.gpu"):
        inventory = gpu_inventory()

    assert _indices(inventory) == [0, 2]
    assert "Leaving GPU 1 out of the inventory" in caplog.text
    assert nvml.shutdowns == 1


def test_gpu_inventory_logs_the_entry_that_ends_the_list(fake_nvml, caplog):
    fake_nvml()

    with caplog.at_level(logging.WARNING, logger="cogito.gpu"):
        gpu_inventory("0,GPU-ffff,1")

    assert "'GPU-ffff'" in caplog.text
    assert "GPU-ffff,1" in caplog.text


@pytest.mark.parametrize("devices", ["0,-1,1", "0,,1", "0,1"])
def test_gpu_inventory_does_not_log_a_list_cuda_reads_the_same_way(
    fake_nvml, caplog, devices
):
    fake_nvml()

    with caplog.at_level(logging.WARNING, logger="cogito.gpu"):
        gpu_inventory(devices)

    assert caplog.text == ""


def test_gpu_inventory_warns_about_indices_without_pci_bus_order(
    fake_nvml, monkeypatch, caplog
):
    fake_nvml()
    monkeypatch.delenv("CUDA_DEVICE_ORDER")

    with caplog.at_level(logging.WARNING, logger="cogito.gpu"):
        assert _indices(gpu_inventory("1")) == [1]

    assert "CUDA_DEVICE_ORDER is not PCI_BUS_ID" in caplog.text


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("CUDA error: an illegal memory access was encountered"),
        RuntimeError(
            "CUDA error: unspecified launch failure\nCompile with "
            "`TORCH_USE_CUDA_DSA` to enable device-side assertions."
        ),
        RuntimeError("Triton Error [CUDA]: misaligned address"),
        RuntimeError("CUDA error: uncorrectable ECC error encountered"),
        RuntimeError(
            "CUDA error: the remote procedural call between the MPS server and "
            "the MPS client failed"
        ),
        RuntimeError(
            "CUDA error: MPS server is not ready to accept new MPS client requests"
        ),
        RuntimeError("cudaErrorMpsClientTerminated"),
        RuntimeError("failed with cudaErrorIllegalAddress (700)"),
    ],
)
def test_is_fatal_gpu_error(error):
    assert is_fatal_gpu_error(error)


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("model exploded"),
        # The message alone, without CUDA: not a CUDA error.
        ValueError("misaligned address in the input buffer"),
        RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"),
        torch_error("torch.cuda")("an illegal memory access was encountered (CUDA)"),
        RuntimeError("CUDA error: device-side assert triggered"),
    ],
)
def test_is_not_fatal_gpu_error(error):
    assert not is_fatal_gpu_error(error)


@pytest.mark.parametrize("raised", [RuntimeError, SystemExit, KeyboardInterrupt])
def test_is_fatal_gpu_error_never_raises(raised):
    class BrokenStr(Exception):
        def __str__(self):
            raise raised("cannot render")

    assert not is_fatal_gpu_error(BrokenStr())


class FakeNvmlError(Exception):
    def __init__(self, value):
        super().__init__(f"NVML error {value}")
        self.value = value


class FakeEventNvml(FakeNvml):
    """FakeNvml with NVML events: wait() serves the queued (index, xid) events."""

    nvmlEventTypeXidCriticalError = 0x8
    NVML_ERROR_NOT_SUPPORTED = 3
    NVML_ERROR_TIMEOUT = 10
    NVMLError = FakeNvmlError

    def __init__(self, devices, unsupported=(), wait_error=None, **kwargs):
        super().__init__(devices, **kwargs)
        self.unsupported = unsupported
        self.wait_error = wait_error
        self.events = queue.Queue()
        self.registered = []
        self.freed = 0

    def nvmlEventSetCreate(self):
        return "event-set"

    def nvmlDeviceRegisterEvents(self, handle, event_types, event_set):
        if handle in self.unsupported:
            raise FakeNvmlError(self.NVML_ERROR_NOT_SUPPORTED)
        self.registered.append((handle, event_types, event_set))

    def nvmlEventSetWait_v2(self, event_set, timeout_ms):
        if self.wait_error is not None:
            raise self.wait_error
        try:
            index, event_type, xid = self.events.get(timeout=0.01)
        except queue.Empty:
            raise FakeNvmlError(self.NVML_ERROR_TIMEOUT) from None
        return types.SimpleNamespace(device=index, eventType=event_type, eventData=xid)

    def nvmlDeviceGetIndex(self, handle):
        return handle

    def nvmlEventSetFree(self, event_set):
        self.freed += 1


@pytest.fixture
def event_nvml(monkeypatch):
    def install(devices=THREE_GPUS, **kwargs):
        nvml = FakeEventNvml(devices, **kwargs)
        monkeypatch.setitem(sys.modules, "pynvml", nvml)
        return nvml

    return install


def _watch(nvml):
    faults = queue.Queue()
    watcher = GPUFaultWatcher(lambda *fault: faults.put(fault))
    return watcher, faults


def test_gpu_fault_watcher_reports_critical_xid_errors(event_nvml):
    nvml = event_nvml()
    watcher, faults = _watch(nvml)
    assert watcher.start()
    try:
        # Timeouts in between keep the watch going.
        time.sleep(0.05)
        nvml.events.put((1, nvml.nvmlEventTypeXidCriticalError, 79))
        assert faults.get(timeout=5.0) == (1, "GPU-bbbb-1111", 79)
    finally:
        watcher.stop(timeout=5.0)
    assert [handle for handle, _, _ in nvml.registered] == [0, 1, 2]
    assert nvml.freed == 1 and nvml.shutdowns == 1


def test_gpu_fault_watcher_ignores_other_events(event_nvml):
    nvml = event_nvml()
    watcher, faults = _watch(nvml)
    assert watcher.start()
    try:
        nvml.events.put((0, 0x1, 0))
        nvml.events.put((2, nvml.nvmlEventTypeXidCriticalError, 31))
        assert faults.get(timeout=5.0) == (2, "GPU-bbbc-2222", 31)
    finally:
        watcher.stop(timeout=5.0)


def test_gpu_fault_watcher_skips_gpus_without_xid_events(event_nvml, caplog):
    nvml = event_nvml(unsupported=(0,))
    watcher, _ = _watch(nvml)
    assert watcher.start()
    watcher.stop(timeout=5.0)
    assert [handle for handle, _, _ in nvml.registered] == [1, 2]
    assert "Not watching GPU 0 for faults" in caplog.text


def test_gpu_fault_watcher_watches_nothing_without_supported_gpus(event_nvml):
    nvml = event_nvml(unsupported=(0, 1, 2))
    watcher, _ = _watch(nvml)
    assert not watcher.start()
    watcher.stop(timeout=5.0)
    assert nvml.freed == 1 and nvml.shutdowns == 1


def test_gpu_fault_watcher_ends_on_an_nvml_failure(event_nvml, caplog):
    nvml = event_nvml(wait_error=FakeNvmlError(15))
    watcher, _ = _watch(nvml)
    assert watcher.start()
    watcher._thread.join(timeout=5.0)
    assert not watcher._thread.is_alive()
    assert "Stopped watching GPU faults" in caplog.text
    assert nvml.shutdowns == 1


def test_gpu_fault_watcher_without_pynvml_watches_nothing(monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", None)
    watcher = GPUFaultWatcher(lambda *fault: None)
    assert not watcher.start()
    watcher.stop()


def test_gpu_fault_watcher_without_nvml_watches_nothing(event_nvml):
    event_nvml(init_error=RuntimeError("NVML Shared Library Not Found"))
    watcher = GPUFaultWatcher(lambda *fault: None)
    assert not watcher.start()


def _torch_with_cuda(
    monkeypatch,
    initialized=True,
    sync_error=None,
    devices=1,
    faulted_device=0,
    contexts=None,
    current=0,
):
    """A torch whose synchronize() fails with sync_error on faulted_device only.
    contexts lists the devices with a CUDA context (every one by default); None
    for a torch without _cuda_hasPrimaryContext."""
    synchronized = []

    def synchronize(device=None):
        device = current if device is None else device
        synchronized.append(device)
        if sync_error is not None and device == faulted_device:
            raise sync_error

    cuda = types.SimpleNamespace(
        is_initialized=lambda: initialized,
        device_count=lambda: devices,
        current_device=lambda: current,
        synchronize=synchronize,
    )
    in_use = range(devices) if contexts is None else contexts
    _C = types.SimpleNamespace(_cuda_hasPrimaryContext=lambda device: device in in_use)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda, _C=_C))
    return synchronized


def test_cuda_context_faulted_when_the_sticky_error_comes_back(monkeypatch):
    _torch_with_cuda(
        monkeypatch,
        sync_error=RuntimeError("CUDA error: an illegal memory access was encountered"),
    )
    assert cuda_context_faulted()


def test_cuda_context_faulted_on_a_device_that_is_not_the_current_one(monkeypatch):
    synchronized = _torch_with_cuda(
        monkeypatch,
        sync_error=RuntimeError("CUDA error: an illegal memory access was encountered"),
        devices=3,
        faulted_device=2,
    )
    assert cuda_context_faulted()
    assert synchronized == [0, 1, 2]


def test_cuda_context_not_faulted_checks_every_device_in_use(monkeypatch):
    synchronized = _torch_with_cuda(monkeypatch, devices=2)
    assert not cuda_context_faulted()
    assert synchronized == [0, 1]


def test_cuda_context_faulted_creates_no_context_on_unused_devices(monkeypatch):
    synchronized = _torch_with_cuda(
        monkeypatch,
        sync_error=RuntimeError("CUDA error: an illegal memory access was encountered"),
        devices=4,
        faulted_device=3,
        contexts=[1, 3],
    )
    assert cuda_context_faulted()
    assert synchronized == [1, 3]


def test_cuda_context_faulted_checks_the_current_device_without_the_context_api(
    monkeypatch,
):
    synchronized = _torch_with_cuda(monkeypatch, devices=3, current=2)
    del sys.modules["torch"]._C._cuda_hasPrimaryContext
    assert not cuda_context_faulted()
    assert synchronized == [2]


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"initialized": False},
        {"sync_error": RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")},
        {"sync_error": SystemExit(1)},
    ],
)
def test_cuda_context_not_faulted(monkeypatch, options):
    _torch_with_cuda(monkeypatch, **options)
    assert not cuda_context_faulted()


def test_cuda_context_not_faulted_without_torch(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert not cuda_context_faulted()


def test_gpu_usage_reads_memory_utilization_and_processes(fake_nvml):
    nvml = fake_nvml(
        usage={
            0: {"used": 10 * GB, "utilization": (37, 12), "processes": [(11, 6 * GB)]},
            2: {
                "used": 3 * GB,
                "utilization": (5, 1),
                # Two contexts of the same process add up.
                "processes": [(11, GB), (11, GB), (22, 2**64 - 1), (33, None)],
            },
        }
    )

    usage = gpu_usage([0, 2])

    assert usage == {
        0: GPUUsage(
            memory_used=10 * GB,
            memory_free=70 * GB,
            utilization_gpu=37,
            utilization_memory=12,
            processes={11: 6 * GB},
        ),
        2: GPUUsage(
            memory_used=3 * GB,
            memory_free=21 * GB,
            utilization_gpu=5,
            utilization_memory=1,
            processes={11: 2 * GB, 22: None, 33: None},
        ),
    }
    assert nvml.shutdowns == 1


def test_gpu_usage_without_utilization_or_processes_keeps_the_memory(fake_nvml):
    fake_nvml(
        usage={
            0: {
                "used": GB,
                "utilization": RuntimeError("Not Supported"),
                "processes": RuntimeError("Not Supported"),
            }
        }
    )

    # processes None: NVML could not list them, unlike a GPU with no process.
    assert gpu_usage([0]) == {
        0: GPUUsage(
            memory_used=GB,
            memory_free=79 * GB,
            utilization_gpu=None,
            utilization_memory=None,
            processes=None,
        )
    }


def test_gpu_usage_of_a_gpu_without_processes_is_an_empty_list(fake_nvml):
    fake_nvml(usage={0: {"processes": []}})

    assert gpu_usage([0])[0].processes == {}


@pytest.mark.parametrize(
    "entries",
    [
        [(7, GB), (7, None)],
        [(7, None), (7, GB)],
        [(7, GB), (7, 2**64 - 1), (7, GB)],
    ],
)
def test_gpu_usage_keeps_a_pid_unknown_once_one_of_its_entries_is(fake_nvml, entries):
    fake_nvml(usage={0: {"processes": entries + [(8, GB)]}})

    assert gpu_usage([0])[0].processes == {7: None, 8: GB}


@pytest.mark.parametrize(
    "platform, namespace, host",
    [
        ("linux", "pid:[4026531836]", True),
        ("linux", "pid:[4026532561]", False),
        ("linux", OSError("No such file or directory"), False),
        ("darwin", OSError("never read"), True),
        ("win32", OSError("never read"), True),
    ],
)
def test_host_pid_namespace(monkeypatch, platform, namespace, host):
    def readlink(path):
        assert path == "/proc/self/ns/pid"
        if isinstance(namespace, Exception):
            raise namespace
        return namespace

    monkeypatch.setattr(gpu.sys, "platform", platform)
    monkeypatch.setattr(gpu.os, "readlink", readlink)

    assert host_pid_namespace() is host


def test_resources_keep_a_gpu_nvml_can_no_longer_read(fake_nvml, monkeypatch):
    nvml = fake_nvml(
        usage={0: {"used": GB, "processes": [(7, GB)]}, 1: {"processes": []}}
    )
    monkeypatch.setattr(gpu, "host_pid_namespace", lambda: True)
    monkeypatch.setattr(handlers, "host_pid_namespace", lambda: True)
    monkeypatch.setattr(handlers.os, "getpid", lambda: 7)
    config = types.SimpleNamespace(
        cogito=types.SimpleNamespace(get_predictor_names=["echo"])
    )
    # Built at startup, while every GPU can be read.
    handler = handlers.create_resources_handler(config)
    nvml.failing = (1,)

    response = asyncio.run(handler(None))
    body = json.loads(response.body)

    assert [device["index"] for device in body["devices"]] == [0, 1, 2]
    assert body["devices"][1]["memory"] == {
        "total": 80 * GB,
        "used": None,
        "free": None,
    }
    assert body["devices"][1]["utilization"] is None
    # The process sees every GPU, and GPU 1 cannot be told: no partial total.
    assert body["predictors"]["echo"]["usage"] == {"pid": 7, "gpu_memory_used": None}


def test_gpu_usage_leaves_out_a_gpu_nvml_cannot_read(fake_nvml):
    fake_nvml(failing=(1,))

    assert list(gpu_usage([0, 1, 2])) == [0, 2]


def test_gpu_usage_is_empty_when_nvml_cannot_start(fake_nvml):
    fake_nvml(init_error=RuntimeError("Driver Not Loaded"))

    assert gpu_usage([0]) == {}


def test_gpu_usage_is_empty_without_pynvml(monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", None)

    assert gpu_usage([0]) == {}


def test_gpu_usage_of_no_gpu_does_not_touch_nvml(fake_nvml):
    nvml = fake_nvml(init_error=AssertionError("NVML must not start"))

    assert gpu_usage([]) == {}
    assert nvml.shutdowns == 0


class FakeUtilizationNvml(FakeNvml):
    """FakeNvml with per-process utilisation samples, by index."""

    NVML_ERROR_NOT_FOUND = 6
    NVMLError = FakeNvmlError

    def __init__(self, devices, samples=None, **kwargs):
        super().__init__(devices, **kwargs)
        # By index: [(pid, timeStamp, smUtil)] or an exception.
        self.samples = samples or {}
        self.since = []

    def nvmlDeviceGetProcessUtilization(self, handle, timeStamp):
        self.since.append((handle, timeStamp))
        samples = self.samples.get(handle, [])
        if isinstance(samples, Exception):
            raise samples
        return [
            types.SimpleNamespace(pid=pid, timeStamp=at, smUtil=sm, memUtil=0)
            for pid, at, sm in samples
        ]


@pytest.fixture
def utilization_nvml(monkeypatch):
    def install(**kwargs):
        nvml = FakeUtilizationNvml(THREE_GPUS, **kwargs)
        monkeypatch.setitem(sys.modules, "pynvml", nvml)
        return nvml

    return install


def test_gpu_usage_reads_the_latest_utilisation_of_each_process(utilization_nvml):
    utilization_nvml(
        samples={
            0: [(11, 2, 40), (11, 1, 90), (22, 1, 5), (33, 1, 2**32 - 1)],
        }
    )

    # An invalid value is unknown, not a percentage.
    assert gpu_usage([0])[0].process_utilization == {11: 40, 22: 5, 33: None}


def test_gpu_usage_without_samples_has_no_process_utilisation(utilization_nvml):
    utilization_nvml(
        samples={0: FakeNvmlError(FakeUtilizationNvml.NVML_ERROR_NOT_FOUND)}
    )

    assert gpu_usage([0])[0].process_utilization == {}


def test_gpu_usage_without_process_utilisation_keeps_it_unknown(utilization_nvml):
    utilization_nvml(samples={0: FakeNvmlError(3)})

    usage = gpu_usage([0])[0]

    assert usage.process_utilization is None
    assert usage.processes == {}


@pytest.fixture
def clock(monkeypatch):
    """time.time() for gpu: each read takes the next value, the last one stays."""
    now = []
    # Patches time.time for everything: the last value stays for other callers.
    monkeypatch.setattr(
        gpu.time, "time", lambda: now.pop(0) if len(now) > 1 else now[0]
    )
    return now


def test_gpu_usage_reads_the_samples_since_the_previous_read(utilization_nvml, clock):
    nvml = utilization_nvml()
    clock.extend([100.0, 103.5])
    read_at = {}

    gpu_usage([0], read_at)
    gpu_usage([0], read_at)

    # The first read looks one second back, the next one since the first.
    assert nvml.since == [(0, 99_000_000), (0, 100_000_000)]
    assert read_at == {0: 103_500_000}


def test_gpu_usage_keeps_the_window_of_a_failed_utilisation_read(
    utilization_nvml, clock
):
    nvml = utilization_nvml(samples={0: FakeNvmlError(15)})
    clock.extend([100.0, 101.0, 102.0])
    read_at = {0: 99_000_000}

    assert gpu_usage([0], read_at)[0].process_utilization is None
    nvml.samples = {}
    gpu_usage([0], read_at)

    # The failed read moved nothing: the next one still asks from 99 s.
    assert nvml.since == [(0, 99_000_000), (0, 99_000_000)]
    assert read_at == {0: 101_000_000}


def test_gpu_usage_callers_keep_their_own_utilisation_window(utilization_nvml, clock):
    nvml = utilization_nvml()
    clock.extend([100.0, 101.0, 102.0])
    first, second = {}, {}

    gpu_usage([0], first)
    gpu_usage([0], second)
    gpu_usage([0], first)

    # The second caller's read does not move the first one's window.
    assert nvml.since == [(0, 99_000_000), (0, 100_000_000), (0, 100_000_000)]


class CursorNvml(FakeUtilizationNvml):
    """Returns only the samples after the cursor it is given, as NVML does."""

    def nvmlDeviceGetProcessUtilization(self, handle, timeStamp):
        self.since.append((handle, timeStamp))
        samples = [
            sample for sample in self.samples.get(handle, []) if sample[1] > timeStamp
        ]
        if not samples:
            raise FakeNvmlError(self.NVML_ERROR_NOT_FOUND)
        return [
            types.SimpleNamespace(pid=pid, timeStamp=at, smUtil=sm, memUtil=0)
            for pid, at, sm in samples
        ]


def test_gpu_usage_never_returns_a_sample_twice(monkeypatch, clock):
    # Taken while the first call ran: after the time read before it.
    nvml = CursorNvml(THREE_GPUS, samples={0: [(7, 100_500_000, 40)]})
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    clock.extend([100.0, 100.2])
    read_at = {}

    first = gpu_usage([0], read_at)[0].process_utilization
    second = gpu_usage([0], read_at)[0].process_utilization

    assert first == {7: 40}
    # No new sample: nothing to export, not the same sample again.
    assert second == {}
    assert nvml.since == [(0, 99_000_000), (0, 100_500_000)]
    # The cursor never goes back to the later, earlier clock reading.
    assert read_at == {0: 100_500_000}


def test_gpu_usage_recovers_after_the_clock_steps_back(monkeypatch, clock):
    # The cursor came from a clock an hour ahead (e.g. before an NTP step back).
    nvml = CursorNvml(THREE_GPUS, samples={0: [(7, 99_500_000, 40)]})
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    clock.extend([100.0])
    read_at = {0: 3_700_000_000}

    usage = gpu_usage([0], read_at)[0].process_utilization

    assert usage == {7: 40}
    # Read as a first read, and the cursor is back with the clock.
    assert nvml.since == [(0, 99_000_000)]
    assert read_at == {0: 100_000_000}


def test_gpu_usage_ignores_samples_stamped_past_the_clock(monkeypatch, clock):
    # NVML returns a sample stamped an hour ahead on every read, next to fresh ones.
    future = (7, 3_700_000_000, 40)
    nvml = CursorNvml(THREE_GPUS, samples={0: [future, (7, 99_500_000, 30)]})
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    clock.extend([100.0, 101.0])
    read_at = {}

    first = gpu_usage([0], read_at)[0].process_utilization
    nvml.samples[0].append((7, 100_500_000, 60))
    second = gpu_usage([0], read_at)[0].process_utilization

    # The fresh sample wins every time; the future one never moves the cursor.
    assert first == {7: 30}
    assert second == {7: 60}
    assert nvml.since == [(0, 99_000_000), (0, 100_000_000)]
    assert read_at == {0: 101_000_000}


class FakeNvmlNotFound(Exception):
    value = 6  # NVML_ERROR_NOT_FOUND


class FakeMigNvml(FakeNvml):
    """
    A fake pynvml whose GPUs listed in mig are in MIG mode, with the MIG instances
    given by instance index: None for an index without an instance, an exception
    for one NVML cannot read, else (uuid, profile, memory, gpu slices, compute
    slices, GPU instance id, compute instance id).
    """

    NVML_DEVICE_MIG_ENABLE = 1
    NVML_ERROR_NOT_FOUND = 6

    def __init__(self, devices, mig=None, unsupported=(), count_error=None, **kwargs):
        super().__init__(devices, **kwargs)
        self.mig = mig or {}
        # GPUs without MIG support: nvmlDeviceGetMigMode fails.
        self.unsupported = unsupported
        self.mig_count_error = count_error

    def _instance(self, handle):
        _kind, parent, position = handle
        return self.mig[parent][position]

    def nvmlDeviceGetMigMode(self, handle):
        if handle in self.unsupported:
            raise RuntimeError("Not Supported")
        return [1 if handle in self.mig else 0, 0]

    def nvmlDeviceGetMaxMigDeviceCount(self, handle):
        if self.mig_count_error:
            raise self.mig_count_error
        return len(self.mig[handle])

    def nvmlDeviceGetMigDeviceHandleByIndex(self, handle, position):
        instance = self.mig[handle][position]
        if instance is None:
            raise FakeNvmlNotFound("Not Found")
        if isinstance(instance, Exception):
            raise instance
        return ("mig", handle, position)

    def nvmlDeviceGetUUID(self, handle):
        if isinstance(handle, tuple):
            return self._string(self._instance(handle)[0])
        return super().nvmlDeviceGetUUID(handle)

    def nvmlDeviceGetName(self, handle):
        if isinstance(handle, tuple):
            parent = self.devices[handle[1]][1]
            return self._string(f"{parent} MIG {self._instance(handle)[1]}")
        return super().nvmlDeviceGetName(handle)

    def nvmlDeviceGetMemoryInfo(self, handle):
        if isinstance(handle, tuple):
            total = self._instance(handle)[2]
            return types.SimpleNamespace(total=total, used=0, free=total)
        return super().nvmlDeviceGetMemoryInfo(handle)

    def nvmlDeviceGetAttributes(self, handle):
        instance = self._instance(handle)
        return types.SimpleNamespace(
            gpuInstanceSliceCount=instance[3], computeInstanceSliceCount=instance[4]
        )

    def nvmlDeviceGetGpuInstanceId(self, handle):
        return self._instance(handle)[5]

    def nvmlDeviceGetComputeInstanceId(self, handle):
        return self._instance(handle)[6]


A100_40GB = 40 * GB
MIG_GPUS = [
    ("GPU-aaaa-0000", "NVIDIA A100-SXM4-40GB", A100_40GB),
    ("GPU-bbbb-1111", "NVIDIA L4", 24 * GB),
]
# GPU 0 in MIG mode: a 3g.20gb, no instance at index 1, a 1g.5gb.
A100_INSTANCES = {
    0: [
        ("MIG-1111", "3g.20gb", 19968 * 1024**2, 3, 3, 2, 0),
        None,
        ("MIG-2222", "1g.5gb", 4864 * 1024**2, 1, 1, 9, 0),
    ]
}


@pytest.fixture
def mig_nvml(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    def install(devices=MIG_GPUS, mig=A100_INSTANCES, **kwargs):
        nvml = FakeMigNvml(devices, mig=mig, **kwargs)
        monkeypatch.setitem(sys.modules, "pynvml", nvml)
        return nvml

    return install


def _mig(uuid, profile, memory, gpu_slices, gi, parent=0):
    return MIGDevice(
        parent_index=parent,
        parent_uuid=MIG_GPUS[parent][0],
        uuid=uuid,
        name=f"{MIG_GPUS[parent][1]} MIG {profile}",
        profile=profile,
        total_memory=memory,
        parent_total_memory=MIG_GPUS[parent][2],
        gpu_slices=gpu_slices,
        compute_slices=gpu_slices,
        gpu_instance_id=gi,
        compute_instance_id=0,
    )


MIG_3G = _mig("MIG-1111", "3g.20gb", 19968 * 1024**2, 3, 2)
MIG_1G = _mig("MIG-2222", "1g.5gb", 4864 * 1024**2, 1, 9)


def test_gpu_inventory_lists_mig_instances(mig_nvml):
    nvml = mig_nvml()

    inventory = gpu_inventory()

    assert inventory == GPUInventory(
        devices=(
            GPUDevice(0, "GPU-aaaa-0000", "NVIDIA A100-SXM4-40GB", A100_40GB, True),
            GPUDevice(1, "GPU-bbbb-1111", "NVIDIA L4", 24 * GB),
        ),
        mig_devices=(MIG_3G, MIG_1G),
    )
    assert nvml.shutdowns == 1


def test_mig_instance_size_is_its_share_of_the_gpu_memory():
    assert MIG_3G.size == pytest.approx(0.4875)
    assert MIG_1G.size == pytest.approx(0.11875)


def test_mig_profile_is_the_name_itself_without_the_mig_suffix(mig_nvml):
    assert gpu._mig_profile("NVIDIA H100 80GB HBM3 MIG 1g.10gb") == "1g.10gb"
    assert gpu._mig_profile("1g.10gb") == "1g.10gb"


def test_gpu_inventory_without_mig_support_has_no_instances(mig_nvml):
    mig_nvml(mig={}, unsupported={0, 1})

    inventory = gpu_inventory()

    assert [device.mig_mode for device in inventory.devices] == [False, False]
    assert inventory.mig_devices == ()


def test_gpu_inventory_leaves_out_a_mig_instance_nvml_cannot_read(mig_nvml, caplog):
    instances = {0: [A100_INSTANCES[0][0], RuntimeError("Insufficient Permissions")]}
    mig_nvml(mig=instances)

    with caplog.at_level(logging.WARNING, logger="cogito.gpu"):
        inventory = gpu_inventory()

    assert inventory.mig_devices == (MIG_3G,)
    assert "Leaving MIG instance 1 of GPU 0 out of the inventory" in caplog.text


def test_gpu_inventory_keeps_the_gpu_when_its_mig_instances_cannot_be_counted(
    mig_nvml, caplog
):
    mig_nvml(count_error=RuntimeError("Unknown Error"))

    with caplog.at_level(logging.WARNING, logger="cogito.gpu"):
        inventory = gpu_inventory()

    assert _indices(inventory) == [0, 1]
    assert inventory.mig_devices == ()
    assert "cannot count them" in caplog.text


@pytest.mark.parametrize(
    "devices, indices, instances",
    [
        # A GPU in MIG mode brings its instances.
        ("0", [0], [MIG_3G, MIG_1G]),
        ("1", [1], []),
        # A MIG UUID names that instance alone, listed with its GPU.
        ("MIG-2222", [0], [MIG_1G]),
        ("MIG-2222,1", [0, 1], [MIG_1G]),
        ("MIG-2222,MIG-1111", [0], [MIG_3G, MIG_1G]),
        # Unknown, partial or repeated MIG UUIDs end the list.
        ("MIG-9999,1", [], []),
        ("MIG-22,1", [], []),
        ("MIG-2222,MIG-2222,1", [0], [MIG_1G]),
    ],
)
def test_gpu_inventory_reads_mig_uuids_in_cuda_visible_devices(
    mig_nvml, devices, indices, instances
):
    mig_nvml()

    inventory = gpu_inventory(devices)

    assert _indices(inventory) == indices
    assert list(inventory.mig_devices) == instances


def test_gpu_uuids_lists_only_whole_gpus(mig_nvml):
    mig_nvml()

    assert gpu_uuids() == {0: "GPU-aaaa-0000", 1: "GPU-bbbb-1111"}
