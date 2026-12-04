"""
GPU memory cap and compute share of a predictor worker.

Each worker can be given a cap on the device memory it may allocate, in bytes per
visible device (WorkerSpec.gpu_memory_limit). It is enforced at two levels:

- With CUDA MPS running, the worker starts with CUDA_MPS_PINNED_DEVICE_MEM_LIMIT.
  The driver enforces it for every library in the process (PyTorch, cuDNN,
  TensorRT, JAX, custom kernels): an allocation beyond the cap fails in that
  worker only. This is the hard limit.
- In the worker, before the predictor is loaded, apply_memory_limit() caps the
  PyTorch caching allocator with torch.cuda.set_per_process_memory_fraction when
  torch is installed, so PyTorch fails early with a clear out-of-memory error.
  Without MPS this is the only limit, and a soft one: it binds PyTorch's
  allocator alone, not other libraries.

Other frameworks have their own knob, set through WorkerSpec.env, e.g. JAX:
XLA_PYTHON_CLIENT_MEM_FRACTION (a fraction of the device memory).

A worker can also be given a share of each GPU's streaming multiprocessors
(WorkerSpec.gpu_compute). Only CUDA MPS can enforce it, through
CUDA_MPS_ACTIVE_THREAD_PERCENTAGE; without MPS there is no compute limit.

mps_running() tells whether an MPS control daemon is reachable from this process.

is_cuda_out_of_memory() tells whether an exception is a CUDA out-of-memory error, so
the worker can report it as such, naming the predictor and its cap.

is_fatal_gpu_error() tells whether an exception is a fatal CUDA error, one that
leaves the CUDA context unusable (and, under MPS, every client on the GPU);
cuda_context_faulted() confirms that the context really is broken, and
GPUFaultWatcher reports the critical Xid errors NVML sees on each GPU.

gpu_inventory() lists the GPUs this process may use (index, UUID, name, total
memory, MIG mode) through NVML, with the pynvml module of the optional cogito[gpu]
extra (nvidia-ml-py), and the MIG instances of the GPUs in MIG mode (UUID,
profile, memory, slices). Instances are created by the operator: cogito only
reads them, it never reconfigures a GPU. Without pynvml, or without an NVIDIA
driver, the inventory is empty: the host is CPU-only.

gpu_usage() reads the current memory, utilisation and compute processes of the
GPUs given, and the utilisation of each process, through NVML too, and is empty
in the same cases. host_pid_namespace()
tells whether the PIDs NVML reports are this process's own.

cogito never depends on torch: without it apply_memory_limit() does nothing.
"""

import logging
import math
import os
import re
import stat
import sys
import threading
import time
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Tuple

# Cap in bytes per visible device, read by apply_memory_limit() in the worker.
GPU_MEMORY_LIMIT_ENV = "COGITO_GPU_MEMORY_LIMIT"
MPS_PINNED_DEVICE_MEM_LIMIT_ENV = "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"
MPS_ACTIVE_THREAD_PERCENTAGE_ENV = "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"
MPS_PIPE_DIRECTORY_ENV = "CUDA_MPS_PIPE_DIRECTORY"
DEFAULT_MPS_PIPE_DIRECTORY = "/tmp/nvidia-mps"

MB = 1024 * 1024

_logger = logging.getLogger(__name__)


def mps_running(pipe_directory: Optional[str] = None) -> bool:
    """
    Whether a CUDA MPS control daemon serves clients using pipe_directory.

    pipe_directory defaults to CUDA_MPS_PIPE_DIRECTORY, or /tmp/nvidia-mps when it
    is unset, the same directory a CUDA client looks in. The control daemon
    listens on the "control" pipe there; a regular file by that name does not
    count. The pipe is never opened, so the daemon sees nothing. A pipe left
    behind by a daemon that was killed still counts as running.
    It never raises: anything that cannot be checked means no MPS.
    """
    if pipe_directory is None:
        pipe_directory = (
            os.environ.get(MPS_PIPE_DIRECTORY_ENV) or DEFAULT_MPS_PIPE_DIRECTORY
        )
    try:
        mode = os.stat(os.path.join(pipe_directory, "control")).st_mode
    except (OSError, ValueError):
        return False
    return stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode)


def format_active_thread_percentage(compute: float) -> str:
    """
    Value of CUDA_MPS_ACTIVE_THREAD_PERCENTAGE for a compute share in (0, 1].

    The share is rounded half up to a whole percentage, and never below 1, e.g.
    "50" for 0.5 and "13" for 0.125. It is rounded from its decimal form, so
    0.145 gives "15" even though the float is slightly below it.
    """
    percentage = (Decimal(str(compute)) * 100).quantize(
        Decimal(1), rounding=ROUND_HALF_UP
    )
    return str(max(1, int(percentage)))


def format_pinned_device_mem_limit(devices: str, limit_bytes: int) -> str:
    """
    Value of CUDA_MPS_PINNED_DEVICE_MEM_LIMIT capping each of devices at limit_bytes.

    devices is the worker's CUDA_VISIBLE_DEVICES. The client reads the ordinals of
    CUDA_MPS_PINNED_DEVICE_MEM_LIMIT within the devices it sees, and an entry for
    a device it cannot see drops every limit, so each visible device is named by
    its ordinal inside the worker, e.g. "0=1024MB,1=1024MB" for "3,5". Ordinals
    also hold for a UUID, which CUDA_VISIBLE_DEVICES accepts as a prefix.
    CUDA stops reading CUDA_VISIBLE_DEVICES at its first invalid entry, so the
    count stops at the first empty one or negative index (e.g. "0,-1"); every
    device listed before it must exist, or the worker sees fewer devices than
    there are entries.
    The limit is rounded down to whole megabytes.
    """
    limit = f"{limit_bytes // MB}MB"
    count = 0
    for device in devices.split(","):
        device = device.strip()
        if not device or device.startswith("-"):
            break
        count += 1
    return ",".join(f"{ordinal}={limit}" for ordinal in range(count))


# Messages of a CUDA out-of-memory error: PyTorch's caching allocator, and the CUDA
# runtime outside it (e.g. when the MPS cap stops a kernel or library allocation).
# Both open a line of the message, maybe after the name of the exception that raised
# them (e.g. "RuntimeError: CUDA out of memory." in a traceback that torch's
# ExceptionWrapper re-raises), so one only quoting them further into a line (e.g. an
# error echoing a request input) does not match.
_CUDA_OUT_OF_MEMORY_MESSAGE = re.compile(
    r"^[ \t]*(?:[\w.]+(?:Error|Exception):[ \t]*)?"
    r"(?:cuda out of memory|cuda error: out of memory)",
    re.IGNORECASE | re.MULTILINE,
)

# How many exceptions of a chain is_cuda_out_of_memory looks at, at most.
_EXCEPTION_CHAIN_LIMIT = 32


def is_cuda_out_of_memory(
    error: BaseException,
    message_types: Tuple[type, ...] = (BaseException,),
) -> bool:
    """
    Whether error is a CUDA out-of-memory error, or was raised from one, without
    importing torch.

    A CUDA out-of-memory error is any torch OutOfMemoryError (torch.OutOfMemoryError,
    torch.cuda.OutOfMemoryError) or subclass, or an error of message_types (any
    exception by default) with a line of its message starting with "CUDA out of
    memory" or "CUDA error: out of memory", maybe after an exception name such as
    "RuntimeError: ", case ignored.

    Its explicit causes are followed (raise ... from oom), so an out-of-memory error
    re-raised as another one is found too. Its context (an error being handled when
    it was raised) is followed only when the error's message quotes the context's
    whole, non-empty message and the context is not suppressed (raise ... from None),
    as in raise RuntimeError(f"inference failed: {oom}"): an error raised while
    handling an out-of-memory error (e.g. in a fallback) was not caused by it. The
    chain is followed until an error of message_types naming a fatal CUDA error (see
    is_fatal_gpu_error), which takes precedence over an earlier out-of-memory error,
    and for at most _EXCEPTION_CHAIN_LIMIT exceptions, against a cycle. An error
    whose __str__ fails counts as one with an empty message.

    It never raises, except a KeyboardInterrupt or GeneratorExit raised by an
    error's __str__ while it runs.
    """
    seen = set()
    link: Optional[BaseException] = error
    while link is not None and id(link) not in seen:
        if len(seen) == _EXCEPTION_CHAIN_LIMIT:
            return False
        seen.add(id(link))
        if _is_torch_out_of_memory(link):
            return True
        message = None
        if isinstance(link, message_types):
            message = _message_of(link)
            if _CUDA_OUT_OF_MEMORY_MESSAGE.search(message):
                return True
            if _names_fatal_cuda_error(message):
                return False
        link = _next_link(link, message)
    return False


def _next_link(error: BaseException, message: Optional[str]) -> Optional[BaseException]:
    """
    The error is_cuda_out_of_memory looks at after error: its explicit cause, or
    else its context if error's message (message, when already read) quotes it.
    """
    if error.__cause__ is not None:
        return error.__cause__
    context = error.__context__
    if context is None or error.__suppress_context__:
        return None
    context_message = _message_of(context)
    if not context_message:
        return None
    if message is None:
        message = _message_of(error)
    return context if context_message in message else None


def _message_of(error: BaseException) -> str:
    try:
        return str(error)
    except (KeyboardInterrupt, GeneratorExit):
        raise
    except BaseException:
        # Even a SystemExit from a broken __str__: the caller is reporting a
        # failure already.
        return ""


def _is_torch_out_of_memory(error: BaseException) -> bool:
    return any(
        cls.__name__ == "OutOfMemoryError"
        and (cls.__module__ == "torch" or cls.__module__.startswith("torch."))
        for cls in type(error).__mro__
    )


# Fatal CUDA errors: the context that hit one is unusable, and under MPS the fault
# reaches every client on the GPU. Names and codes come from the cudaError enum in
# the CUDA runtime's include/driver_types.h, messages from the cudaGetErrorString
# table in libcudart.so (both in the nvidia-cuda-runtime-cu12 wheel).
_FATAL_CUDA_ERRORS = (
    ("cudaErrorECCUncorrectable", 214, "uncorrectable ECC error encountered"),
    ("cudaErrorIllegalAddress", 700, "an illegal memory access was encountered"),
    ("cudaErrorHardwareStackError", 714, "hardware stack error"),
    ("cudaErrorIllegalInstruction", 715, "an illegal instruction was encountered"),
    ("cudaErrorMisalignedAddress", 716, "misaligned address"),
    ("cudaErrorInvalidPc", 718, "invalid program counter"),
    ("cudaErrorLaunchFailure", 719, "unspecified launch failure"),
    (
        "cudaErrorMpsConnectionFailed",
        805,
        "MPS client failed to connect to the MPS control daemon or the MPS server",
    ),
    (
        "cudaErrorMpsRpcFailure",
        806,
        "the remote procedural call between the MPS server and the MPS client failed",
    ),
    (
        "cudaErrorMpsServerNotReady",
        807,
        "MPS server is not ready to accept new MPS client requests",
    ),
    (
        "cudaErrorMpsClientTerminated",
        810,
        "the MPS client has been terminated by the server",
    ),
)


def is_fatal_gpu_error(error: BaseException) -> bool:
    """
    Whether error is a fatal CUDA error (see _FATAL_CUDA_ERRORS), without
    importing torch.

    That is an error whose message names one by its cudaError name, or carries
    its message along with the word CUDA, as PyTorch ("CUDA error: an illegal
    memory access was encountered") and other frameworks report them. A CUDA
    out-of-memory error never is. It never raises.
    """
    try:
        if _is_torch_out_of_memory(error):
            return False
        message = str(error)
    except BaseException:
        # Even a SystemExit from a broken __str__: the caller is reporting a
        # failure already.
        return False
    if _CUDA_OUT_OF_MEMORY_MESSAGE.search(message):
        return False
    return _names_fatal_cuda_error(message)


def _names_fatal_cuda_error(message: str) -> bool:
    lowered = message.lower()
    for name, _code, text in _FATAL_CUDA_ERRORS:
        if name in message or ("cuda" in lowered and text.lower() in lowered):
            return True
    return False


def cuda_context_faulted() -> bool:
    """
    Whether this process's CUDA context is broken by a fatal error, checked through
    PyTorch when the predictor already uses CUDA with it.

    A fatal CUDA error is sticky: once a context hit one, every later CUDA call
    fails with it, so torch.cuda.synchronize() on the device fails with a fatal
    error too. A message that only mentions one (e.g. a request input echoed in an
    exception) leaves the context working. Without torch loaded or a CUDA context
    there is nothing to check and the answer is False. It never raises.
    """
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    try:
        cuda = torch.cuda
        if not cuda.is_initialized():
            return False
        devices = _devices_in_use(torch)
    except BaseException as error:
        return is_fatal_gpu_error(error)
    for device in devices:
        try:
            cuda.synchronize(device)
        except BaseException as error:
            if is_fatal_gpu_error(error):
                return True
    return False


def _devices_in_use(torch) -> List[int]:
    """
    The devices this process has a CUDA context on: a predictor using several may
    fault on one that is not the current one. synchronize() on any other would
    create a context there (memory, and one more MPS client of that GPU).

    torch._C._cuda_hasPrimaryContext is what torch.cuda uses itself to list them;
    without it, only the current device is checked.
    """
    has_context = getattr(torch._C, "_cuda_hasPrimaryContext", None)
    if has_context is None:
        return [torch.cuda.current_device()]
    return [
        device for device in range(torch.cuda.device_count()) if has_context(device)
    ]


def describe_memory_cap(limit_bytes: Optional[int]) -> str:
    """
    The memory cap of a worker for an error message, e.g. "cap: 1024MB per device"
    """
    if limit_bytes is None:
        return "no GPU memory cap set"
    return f"cap: {limit_bytes // MB}MB per device"


def apply_memory_limit(limit_bytes: Optional[int] = None) -> bool:
    """
    Cap the PyTorch caching allocator at limit_bytes on every visible device.

    limit_bytes defaults to COGITO_GPU_MEMORY_LIMIT. Workers call it before loading
    their predictor; an in-process predictor may call it at the top of setup().
    Returns whether the cap was applied. It never raises: without torch, without
    CUDA or without a limit there is nothing to do, and a failure is logged.
    """
    if limit_bytes is None:
        value = os.environ.get(GPU_MEMORY_LIMIT_ENV)
        if not value:
            return False
        try:
            limit_bytes = int(value)
        except ValueError:
            _logger.warning("Ignoring invalid %s=%r", GPU_MEMORY_LIMIT_ENV, value)
            return False
    if limit_bytes <= 0:
        _logger.warning("Ignoring non-positive GPU memory limit %r", limit_bytes)
        return False

    try:
        import torch
    except ImportError:
        return False
    except Exception:
        # An installed but broken torch (e.g. a missing shared library) must not
        # stop a predictor that may not even use it.
        _logger.warning("Unable to import torch", exc_info=True)
        return False

    try:
        if not torch.cuda.is_available():
            return False
        for device in range(torch.cuda.device_count()):
            # The physical total, not the one MPS may already cap: the fraction
            # must give the same limit in bytes with or without MPS.
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(
                min(1.0, limit_bytes / total), device
            )
    except Exception:
        _logger.warning(
            "Unable to cap the PyTorch allocator at %d bytes",
            limit_bytes,
            exc_info=True,
        )
        return False
    return True


@dataclass(frozen=True)
class GPUDevice:
    """
    A GPU as NVML reports it.

    index is the NVML index, which follows PCI bus order: the CUDA ordinal of the
    device under CUDA_DEVICE_ORDER=PCI_BUS_ID, which every worker is given, so it
    can be written as is into a worker's CUDA_VISIBLE_DEVICES. total_memory is in
    bytes.
    """

    index: int
    uuid: str
    name: str
    total_memory: int
    # In MIG mode the GPU is only usable through its MIG instances: CUDA cannot
    # run on it as a whole device.
    mig_mode: bool = False


@dataclass(frozen=True)
class MIGDevice:
    """
    A MIG instance (a compute instance of a GPU instance) as NVML reports it.

    uuid is the one NVML gives it, "MIG-..." on current drivers, which is what a
    worker's CUDA_VISIBLE_DEVICES takes to run on it alone. profile is the MIG
    profile, e.g. "1g.5gb", read from the end of its NVML name. total_memory and
    parent_total_memory are in bytes; gpu_slices and compute_slices are the
    slices of its GPU instance and of its compute instance.
    """

    parent_index: int
    parent_uuid: str
    uuid: str
    name: str
    profile: str
    total_memory: int
    parent_total_memory: int
    gpu_slices: int
    compute_slices: int
    gpu_instance_id: int
    compute_instance_id: int

    @property
    def size(self) -> float:
        """
        Its share of the GPU: its memory over the memory of the whole GPU, e.g.
        about 0.5 for a 3g.20gb of an A100-40GB. This is what a predictor's
        resources.gpus is compared with to place it on the instance.
        """
        if self.parent_total_memory <= 0:
            return 0.0
        return self.total_memory / self.parent_total_memory

    @property
    def schedulable_size(self) -> float:
        """
        Its size rounded down to 4 decimals, as /resources and allocation errors
        show it: a resources.gpus of this value always fits the instance.
        """
        if self.parent_total_memory <= 0:
            return 0.0
        exact = Fraction(self.total_memory, self.parent_total_memory)
        return math.floor(exact * 10_000) / 10_000


@dataclass(frozen=True)
class GPUInventory:
    """
    The GPUs a process may use, in CUDA_VISIBLE_DEVICES order, and the MIG
    instances it may use, by GPU and instance index; empty on a CPU-only host.
    """

    devices: Tuple[GPUDevice, ...] = ()
    mig_devices: Tuple[MIGDevice, ...] = ()


# An index in CUDA_VISIBLE_DEVICES: str.isdigit() would also accept other
# Unicode digits, which CUDA does not read as one.
_ASCII_INDEX = re.compile(r"[0-9]+")


def _text(value) -> str:
    # Older NVML bindings return bytes for strings.
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def _select_visible(
    devices: List[GPUDevice],
    mig_devices: List[MIGDevice],
    cuda_visible_devices: Optional[str],
) -> Tuple[Tuple[GPUDevice, ...], Tuple[MIGDevice, ...]]:
    """
    The devices and MIG instances named by cuda_visible_devices, in its order.

    None means every device and every MIG instance, and "" none. A GPU in MIG mode
    brings its MIG instances along. A MIG instance is named by its UUID
    ("MIG-..."), as on a Kubernetes node that hands a container one instance: it
    is listed with its GPU, which is listed once however many of its instances
    are named, and whose other instances stay out.
    As CUDA does, the list is read up to its first invalid entry: an empty one, a
    negative index, an index or UUID prefix that names no device. An entry naming
    more than one device (an ambiguous UUID prefix) or a device already listed
    also ends it: CUDA does not document these, so the inventory never counts a
    device twice nor guesses which one is meant. A MIG entry must be the whole
    UUID of a MIG instance NVML lists, or it ends the list too.
    Only ASCII digits make an index. Integer entries are NVML indices, which are
    CUDA ordinals only under CUDA_DEVICE_ORDER=PCI_BUS_ID: a warning is logged
    when this process runs with another order.
    An entry that ends the list, other than an empty one or a negative index, is
    logged as a warning with the entries it drops.
    """
    if cuda_visible_devices is None:
        return tuple(devices), tuple(mig_devices)
    visible: List[GPUDevice] = []
    named: List[MIGDevice] = []
    whole: List[GPUDevice] = []
    entries = [entry.strip() for entry in cuda_visible_devices.split(",")]
    for position, entry in enumerate(entries):
        if not entry or entry.startswith("-"):
            break
        if entry.startswith("MIG-"):
            instances = [mig for mig in mig_devices if mig.uuid == entry]
            if len(instances) == 1 and instances[0] not in named:
                named.append(instances[0])
                parent = [
                    device
                    for device in devices
                    if device.index == instances[0].parent_index
                ]
                if parent and parent[0] not in visible:
                    visible.append(parent[0])
                continue
            matches: List[GPUDevice] = []
        elif _ASCII_INDEX.fullmatch(entry):
            if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
                _logger.warning(
                    "CUDA_VISIBLE_DEVICES entry %r is read as an NVML (PCI bus) "
                    "index, but CUDA_DEVICE_ORDER is not PCI_BUS_ID: CUDA may "
                    "number this GPU differently",
                    entry,
                )
            matches = [device for device in devices if device.index == int(entry)]
        else:
            matches = [device for device in devices if device.uuid.startswith(entry)]
        if len(matches) != 1 or matches[0] in whole:
            _logger.warning(
                "CUDA_VISIBLE_DEVICES entry %r names no single new GPU or MIG "
                "instance (unknown, ambiguous or repeated): it and the entries "
                "after it are left out of the GPU inventory: %s",
                entry,
                ",".join(entries[position:]),
            )
            break
        whole.append(matches[0])
        if matches[0] not in visible:
            visible.append(matches[0])
    instances = [
        mig
        for mig in mig_devices
        if mig in named or any(device.index == mig.parent_index for device in whole)
    ]
    return tuple(visible), tuple(instances)


def gpu_inventory(cuda_visible_devices: Optional[str] = None) -> GPUInventory:
    """
    The GPUs this process may use, read through NVML.

    cuda_visible_devices defaults to CUDA_VISIBLE_DEVICES; NVML ignores it, so the
    devices are filtered here as described in _select_visible().
    It never raises: without the pynvml module (the cogito[gpu] extra), without an
    NVIDIA driver or when NVML cannot count the GPUs the inventory is empty, as on
    a CPU-only host. A GPU NVML cannot read (no permission, lost) is left out and
    logged; the others are kept.
    """
    if cuda_visible_devices is None:
        cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices, mig_devices = _nvml_inventory()
    visible, instances = _select_visible(devices, mig_devices, cuda_visible_devices)
    return GPUInventory(devices=visible, mig_devices=instances)


def gpu_uuids() -> Dict[int, str]:
    """
    The UUID of every GPU on the host, by NVML index; empty without NVML, as on a
    CPU-only host. CUDA_VISIBLE_DEVICES does not filter it. It never raises.
    """
    return {device.index: device.uuid for device in _nvml_inventory()[0]}


@dataclass(frozen=True)
class GPUUsage:
    """
    What a GPU is using now, as NVML reports it.

    memory_used and memory_free are in bytes. utilization_gpu and
    utilization_memory are the percent of time, over NVML's last sample period,
    the GPU computed and its memory was read or written; None when NVML does not
    report them (e.g. a GPU in MIG mode). processes maps the PID of every compute
    process on the GPU to the device memory it uses, in bytes, None for a PID when
    NVML cannot tell the memory of one of its entries; processes itself is None
    when NVML cannot list them, which is not the same as a GPU with none. The PIDs
    are the ones NVML sees, host PIDs: see host_pid_namespace().

    process_utilization maps the PID of every process NVML sampled since the
    caller's previous read of the GPU (see gpu_usage()) to the percent of
    time it used the streaming multiprocessors, in its latest sample, None for a
    PID when NVML reports an invalid value. A process missing from it has no
    sample in that window, which does not tell it was idle: the read may fall
    between two of the driver's samples. It is None when NVML cannot tell (e.g. not
    supported by the GPU or the driver).
    """

    memory_used: int
    memory_free: int
    utilization_gpu: Optional[int]
    utilization_memory: Optional[int]
    processes: Optional[Dict[int, Optional[int]]]
    process_utilization: Optional[Dict[int, Optional[int]]] = None


def gpu_usage(
    indices: List[int], utilization_read_at: Optional[Dict[int, int]] = None
) -> Dict[int, GPUUsage]:
    """
    The current usage of the GPUs with the given NVML indices, by index.

    utilization_read_at holds, by index, when the caller last read each GPU's
    process utilisation, in microseconds since the epoch (NVML's timestamps): the
    read returns the samples since then, the last second for a GPU it lacks, and
    updates it when NVML answers. Each caller keeps its own, so two callers never
    take each other's samples; without one every read looks one second back.

    It never raises: without the pynvml module (the cogito[gpu] extra) or an
    NVIDIA driver it is empty, as on a CPU-only host. A GPU NVML cannot read is
    left out and logged; the others are kept.
    """
    if not indices:
        return {}
    try:
        import pynvml
    except ImportError:
        return {}
    except Exception:
        _logger.warning("Unable to import pynvml", exc_info=True)
        return {}

    try:
        pynvml.nvmlInit()
    except Exception as error:
        _logger.info("NVML is not available, no GPU usage: %s", error)
        return {}
    usage = {}
    try:
        for index in indices:
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            except Exception as error:
                _logger.warning(
                    "Leaving GPU %d out of the usage: NVML cannot read it: %s",
                    index,
                    error,
                )
                continue
            try:
                rates = pynvml.nvmlDeviceGetUtilizationRates(handle)
                utilization_gpu, utilization_memory = int(rates.gpu), int(rates.memory)
            except Exception:
                _logger.debug("No utilisation for GPU %d", index, exc_info=True)
                utilization_gpu = utilization_memory = None
            usage[index] = GPUUsage(
                memory_used=int(memory.used),
                memory_free=int(memory.free),
                utilization_gpu=utilization_gpu,
                utilization_memory=utilization_memory,
                processes=_compute_processes(pynvml, handle, index),
                process_utilization=_process_utilization(
                    pynvml, handle, index, utilization_read_at
                ),
            )
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            _logger.debug("nvmlShutdown failed", exc_info=True)
    return usage


def _compute_processes(
    pynvml, handle, index: int
) -> Optional[Dict[int, Optional[int]]]:
    try:
        processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
    except Exception:
        _logger.debug("No compute processes for GPU %d", index, exc_info=True)
        return None
    memory: Dict[int, Optional[int]] = {}
    unknown = set()
    for process in processes:
        pid = int(process.pid)
        used = getattr(process, "usedGpuMemory", None)
        # NVML reports NVML_VALUE_NOT_AVAILABLE (pynvml: None, or 2**64 - 1 in
        # older bindings) when it cannot tell the memory of a process. One unknown
        # entry makes the PID's total unknown: a partial sum would understate it.
        if used is None or used >= 2**64 - 1:
            unknown.add(pid)
            memory[pid] = None
        elif pid not in unknown:
            memory[pid] = memory.get(pid, 0) + int(used)
    return memory


# How far back the first read of a GPU's process utilisation looks.
_FIRST_PROCESS_UTILIZATION_WINDOW_US = 1_000_000
# How far past the clock a utilisation sample or cursor may be. A sample taken
# while the NVML call ran is a little after the time read before it; anything
# further ahead comes from a wall clock stepped back (NTP) or a bogus timestamp:
# such a sample is ignored, and such a cursor is dropped, since it would hide every
# new sample until the clock caught up with it.
_CLOCK_SKEW_MARGIN_US = 5_000_000


def _process_utilization(
    pynvml, handle, index: int, read_at: Optional[Dict[int, int]]
) -> Optional[Dict[int, Optional[int]]]:
    if read_at is None:
        read_at = {}
    now = int(time.time() * 1_000_000)
    ahead_limit = now + _CLOCK_SKEW_MARGIN_US
    previous = read_at.get(index)
    if previous is not None and previous > ahead_limit:
        # The clock went back: start over as on a first read.
        previous = None
    since = (
        previous if previous is not None else now - _FIRST_PROCESS_UTILIZATION_WINDOW_US
    )
    try:
        samples = pynvml.nvmlDeviceGetProcessUtilization(handle, since)
    except Exception as error:
        # NOT_FOUND: no sample since then, of any process.
        not_found = getattr(pynvml, "NVML_ERROR_NOT_FOUND", None)
        if not_found is None or getattr(error, "value", None) != not_found:
            _logger.debug("No process utilisation for GPU %d", index, exc_info=True)
            return None
        samples = []
    latest: Dict[int, Tuple[int, Optional[int]]] = {}
    newest = now
    for sample in samples:
        pid, at, sm = int(sample.pid), int(sample.timeStamp), int(sample.smUtil)
        if at > ahead_limit:
            # Stamped by a clock since stepped back, or bogus: it would win over
            # every fresh sample of its process and freeze its value.
            continue
        newest = max(newest, at)
        if pid not in latest or at >= latest[pid][0]:
            latest[pid] = (at, sm if 0 <= sm <= 100 else None)
    # Only once NVML answered: a failed read leaves its samples to the next one.
    # Past every sample returned, even one taken while the call ran (after now),
    # so the next read never returns it again; never back, and never further than
    # the margin past the clock.
    read_at[index] = newest if previous is None else max(newest, previous)
    return {pid: sm for pid, (_at, sm) in latest.items()}


# The inode of the initial (host) PID namespace, PROC_PID_INIT_INO in Linux.
_HOST_PID_NAMESPACE = "pid:[4026531836]"


def host_pid_namespace() -> bool:
    """
    Whether this process runs in the host's PID namespace, where its PIDs are the
    ones NVML reports. In a container with its own PID namespace a local PID may
    equal the host PID of an unrelated process, so NVML's PIDs cannot be matched
    with it. Outside Linux there are no PID namespaces; on Linux, a namespace that
    cannot be read counts as a foreign one. It never raises.
    """
    if not sys.platform.startswith("linux"):
        return True
    try:
        return os.readlink("/proc/self/ns/pid") == _HOST_PID_NAMESPACE
    except OSError:
        return False


def _nvml_inventory() -> Tuple[List[GPUDevice], List[MIGDevice]]:
    """
    Every GPU NVML reads, in NVML index order, and the MIG instances of the ones
    in MIG mode; empty without NVML. It never raises.
    """
    try:
        import pynvml
    except ImportError:
        _logger.debug("pynvml is not installed: no GPU inventory")
        return [], []
    except Exception:
        _logger.warning("Unable to import pynvml", exc_info=True)
        return [], []

    try:
        pynvml.nvmlInit()
    except Exception as error:
        _logger.info("NVML is not available, no GPU inventory: %s", error)
        return [], []
    try:
        devices = []
        mig_devices = []
        for index in range(pynvml.nvmlDeviceGetCount()):
            # A GPU this process may not use, or that fell off the bus, fails on
            # its own: the others are still listed, with their NVML index.
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                device = GPUDevice(
                    index=index,
                    uuid=_text(pynvml.nvmlDeviceGetUUID(handle)),
                    name=_text(pynvml.nvmlDeviceGetName(handle)),
                    total_memory=int(pynvml.nvmlDeviceGetMemoryInfo(handle).total),
                    mig_mode=_mig_enabled(pynvml, handle),
                )
            except Exception as error:
                _logger.warning(
                    "Leaving GPU %d out of the inventory: NVML cannot read it: %s",
                    index,
                    error,
                )
                continue
            devices.append(device)
            if device.mig_mode:
                mig_devices.extend(_nvml_mig_devices(pynvml, handle, device))
    except Exception:
        _logger.warning("Unable to read the GPU inventory from NVML", exc_info=True)
        return [], []
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            _logger.debug("nvmlShutdown failed", exc_info=True)
    return devices, mig_devices


def _mig_enabled(pynvml, handle) -> bool:
    # A GPU without MIG support answers NVML_ERROR_NOT_SUPPORTED: not in MIG mode.
    try:
        current, _pending = pynvml.nvmlDeviceGetMigMode(handle)
    except Exception:
        return False
    return current == getattr(pynvml, "NVML_DEVICE_MIG_ENABLE", 1)


def _mig_profile(name: str) -> str:
    # NVML names a MIG instance after its GPU and profile, e.g.
    # "NVIDIA A100-SXM4-40GB MIG 1g.5gb".
    _gpu, separator, profile = name.rpartition(" MIG ")
    return profile.strip() if separator else name


def _nvml_mig_devices(pynvml, handle, device: GPUDevice) -> List[MIGDevice]:
    """
    The MIG instances of a GPU in MIG mode, by instance index. An index without
    an instance (NVML_ERROR_NOT_FOUND) is skipped; an instance NVML cannot read
    is left out and logged.
    """
    try:
        count = int(pynvml.nvmlDeviceGetMaxMigDeviceCount(handle))
    except Exception as error:
        _logger.warning(
            "Leaving the MIG instances of GPU %d out of the inventory: NVML "
            "cannot count them: %s",
            device.index,
            error,
        )
        return []
    not_found = getattr(pynvml, "NVML_ERROR_NOT_FOUND", None)
    instances = []
    for position in range(count):
        try:
            mig = pynvml.nvmlDeviceGetMigDeviceHandleByIndex(handle, position)
        except Exception as error:
            if not_found is not None and getattr(error, "value", None) == not_found:
                continue
            _logger.warning(
                "Leaving MIG instance %d of GPU %d out of the inventory: NVML "
                "cannot read it: %s",
                position,
                device.index,
                error,
            )
            continue
        try:
            name = _text(pynvml.nvmlDeviceGetName(mig))
            attributes = pynvml.nvmlDeviceGetAttributes(mig)
            instances.append(
                MIGDevice(
                    parent_index=device.index,
                    parent_uuid=device.uuid,
                    uuid=_text(pynvml.nvmlDeviceGetUUID(mig)),
                    name=name,
                    profile=_mig_profile(name),
                    total_memory=int(pynvml.nvmlDeviceGetMemoryInfo(mig).total),
                    parent_total_memory=device.total_memory,
                    gpu_slices=int(attributes.gpuInstanceSliceCount),
                    compute_slices=int(attributes.computeInstanceSliceCount),
                    gpu_instance_id=int(pynvml.nvmlDeviceGetGpuInstanceId(mig)),
                    compute_instance_id=int(pynvml.nvmlDeviceGetComputeInstanceId(mig)),
                )
            )
        except Exception as error:
            _logger.warning(
                "Leaving MIG instance %d of GPU %d out of the inventory: NVML "
                "cannot read it: %s",
                position,
                device.index,
                error,
            )
    return instances


# How long GPUFaultWatcher waits for an NVML event before checking it was stopped.
_FAULT_WAIT_MS = 1000


class GPUFaultWatcher:
    """
    Reports the critical Xid errors (nvmlEventTypeXidCriticalError) of every GPU.

    start() registers for the events and starts a thread that calls
    callback(index, uuid, xid) for each, with the NVML index and UUID of the GPU.
    Without the pynvml module (the cogito[gpu] extra), without an NVIDIA driver or
    without a GPU supporting the events it watches nothing, as on a CPU-only host.
    It never raises: a failure is logged and ends the watch.
    """

    def __init__(self, callback: Callable[[int, str, int], None]):
        self._callback = callback
        self._stopping = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> bool:
        """
        Start watching, and return whether any GPU is watched
        """
        try:
            import pynvml
        except ImportError:
            _logger.debug("pynvml is not installed: GPU faults are not watched")
            return False
        except Exception:
            _logger.warning("Unable to import pynvml", exc_info=True)
            return False
        try:
            pynvml.nvmlInit()
        except Exception as error:
            _logger.info("NVML is not available, GPU faults are not watched: %s", error)
            return False
        event_set = None
        try:
            event_set = pynvml.nvmlEventSetCreate()
            watched = 0
            for index in range(pynvml.nvmlDeviceGetCount()):
                try:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                    pynvml.nvmlDeviceRegisterEvents(
                        handle, pynvml.nvmlEventTypeXidCriticalError, event_set
                    )
                except Exception as error:
                    _logger.warning(
                        "Not watching GPU %d for faults: NVML cannot register its "
                        "Xid events: %s",
                        index,
                        error,
                    )
                    continue
                watched += 1
        except Exception:
            _logger.warning("Unable to watch GPU faults through NVML", exc_info=True)
            watched = 0
        if not watched:
            self._release(pynvml, event_set)
            return False
        self._thread = threading.Thread(
            target=self._watch,
            args=(pynvml, event_set),
            name="cogito-gpu-fault-watcher",
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self, timeout: Optional[float] = None) -> None:
        self._stopping.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def _watch(self, pynvml, event_set) -> None:
        try:
            while not self._stopping.is_set():
                try:
                    event = pynvml.nvmlEventSetWait_v2(event_set, _FAULT_WAIT_MS)
                except pynvml.NVMLError as error:
                    if getattr(error, "value", None) == pynvml.NVML_ERROR_TIMEOUT:
                        continue
                    _logger.error("Stopped watching GPU faults: NVML failed: %s", error)
                    return
                if not event.eventType & pynvml.nvmlEventTypeXidCriticalError:
                    continue
                try:
                    index = int(pynvml.nvmlDeviceGetIndex(event.device))
                    uuid = _text(pynvml.nvmlDeviceGetUUID(event.device))
                    self._callback(index, uuid, int(event.eventData))
                except Exception:
                    _logger.error("Unable to handle a GPU fault event", exc_info=True)
        except Exception:
            _logger.error("Stopped watching GPU faults", exc_info=True)
        finally:
            self._release(pynvml, event_set)

    @staticmethod
    def _release(pynvml, event_set) -> None:
        if event_set is not None:
            try:
                pynvml.nvmlEventSetFree(event_set)
            except Exception:
                _logger.debug("nvmlEventSetFree failed", exc_info=True)
        try:
            pynvml.nvmlShutdown()
        except Exception:
            _logger.debug("nvmlShutdown failed", exc_info=True)
