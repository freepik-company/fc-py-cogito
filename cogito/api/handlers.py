import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CollectorRegistry, generate_latest

from cogito._version import __version__
from cogito.core.metrics import GPUCollector
from cogito.core.utils import is_ready
from cogito.gpu import (
    GPUInventory,
    GPUUsage,
    MIGDevice,
    gpu_inventory,
    gpu_usage,
    host_pid_namespace,
)

_logger = logging.getLogger(__name__)


def create_health_check_handler(readiness_file: str, supervisor=None) -> Callable:
    """
    Build the /health-check handler bound to the configured readiness file.

    With a WorkerSupervisor (worker mode) the service is also ready only while
    every predictor's worker is, and the response lists each predictor's state.
    """

    def check() -> Tuple[bool, Optional[Dict[str, str]]]:
        ready = is_ready(readiness_file)
        if supervisor is None:
            return ready, None
        predictors = {
            worker.spec.name: "ready" if worker.is_available() else "unavailable"
            for worker in supervisor
        }
        return ready and supervisor.is_ready(), predictors

    async def health_check_handler(request: Request) -> JSONResponse:
        # is_ready() does blocking file I/O; run it off the event loop thread.
        ready, predictors = await asyncio.to_thread(check)
        if ready:
            content = {"status": "OK"}
            status_code = 200
        else:
            content = {"status": "ERROR", "message": "Service is not ready"}
            status_code = 503
        if predictors is not None:
            content["predictors"] = predictors

        return JSONResponse(content, status_code=status_code)

    return health_check_handler


async def version_handler(request: Request) -> JSONResponse:
    return JSONResponse({"version": __version__})


# How long a /resources response is served again before NVML is read anew.
RESOURCES_CACHE_SECONDS = 1.0
# How long a /metrics scrape waits for the NVML read before it answers without the
# GPU metrics.
METRICS_GPU_WAIT_SECONDS = 2.0


@dataclass(frozen=True)
class GPUSnapshot:
    """
    One NVML read: the /resources response (body) and the GPU metrics exported on
    /metrics, by gauge name, as (value, labels) pairs. at is time.monotonic().
    """

    at: float
    body: Dict[str, Any]
    metrics: Dict[str, List[Tuple[float, Dict[str, str]]]]


class GPUResourcesReader:
    """
    Reads the GPUs this process may use with their current usage, and each
    predictor's allocation and usage, from NVML: what /resources returns and the
    GPU metrics /metrics exports.

    The GPUs are the ones found when the reader is built, at startup, the same
    ones predictors are placed on: a GPU NVML can no longer read stays listed,
    without usage. In worker mode the allocation of a predictor is the one its
    worker was started with; in process there is none, the predictor uses the GPUs
    of the process.

    A predictor's usage is the device memory NVML reports for its process, summed
    over its GPUs. It is None when it cannot be told whole: a GPU of the predictor
    NVML cannot read, NVML not listing the PID (e.g. under CUDA MPS) or a process
    outside the host's PID namespace, whose PIDs NVML's cannot be matched with.

    One NVML read runs at a time, shared by every caller that comes while it runs,
    cancelled ones included, and it is served again for RESOURCES_CACHE_SECONDS,
    so callers polling /resources or /metrics, or an NVML call that hangs, hold at
    most one thread of the executor /health-check shares.
    """

    def __init__(self, config, supervisor=None):
        self._config = config
        self._supervisor = supervisor
        self._inventory = gpu_inventory()
        self._indices = [device.index for device in self._inventory.devices]
        self._snapshot: Optional[GPUSnapshot] = None
        # This reader's own process utilisation cursor, see gpu_usage().
        self._utilization_read_at: Dict[int, int] = {}
        # The NVML read in progress, shared by every caller that needs it.
        self._reading: Optional["asyncio.Future"] = None

    async def read(self) -> GPUSnapshot:
        snapshot = self._snapshot
        if (
            snapshot is not None
            and time.monotonic() - snapshot.at < RESOURCES_CACHE_SECONDS
        ):
            return snapshot
        # Nothing awaits between this check and storing the read: callers run on
        # one event loop, so two can never start a read each.
        if self._reading is None:
            self._reading = asyncio.ensure_future(self._refresh())
            # Once every caller gave up waiting (a scrape that timed out), nobody
            # retrieves a failure of the read: asyncio would log it as never
            # retrieved, on top of the warning the scrape already logged.
            self._reading.add_done_callback(_retrieve_exception)
        # shield: a cancelled caller (a timeout, a client gone) leaves the read
        # running for the next one instead of starting another thread.
        return await asyncio.shield(self._reading)

    def gpu_metrics(self) -> Dict[str, List[Tuple[float, Dict[str, str]]]]:
        """
        The GPU metrics of the last read, without reading NVML; empty when that
        read is older than a scrape waits for, so a hung NVML exports no GPU
        metric rather than stale ones.
        """
        snapshot = self._snapshot
        if snapshot is None or time.monotonic() - snapshot.at > (
            RESOURCES_CACHE_SECONDS + METRICS_GPU_WAIT_SECONDS
        ):
            return {}
        return snapshot.metrics

    async def _refresh(self) -> GPUSnapshot:
        try:
            # NVML calls block; run them off the event loop thread.
            snapshot = await asyncio.to_thread(self._read)
        except BaseException:
            # A failed read leaves nothing to export: never the previous values.
            self._snapshot = None
            raise
        else:
            self._snapshot = snapshot
            return snapshot
        finally:
            self._reading = None

    def _read(self) -> GPUSnapshot:
        inventory, config = self._inventory, self._config
        usage = gpu_usage(self._indices, self._utilization_read_at)
        own_pids = host_pid_namespace()
        devices = [
            {
                "index": device.index,
                "uuid": device.uuid,
                "name": device.name,
                **_device_usage(device.total_memory, usage.get(device.index)),
                "mig_mode": device.mig_mode,
                "mig_instances": [
                    _mig_instance(mig)
                    for mig in inventory.mig_devices
                    if mig.parent_index == device.index
                ],
            }
            for device in inventory.devices
        ]

        def process_usage(pid, visible) -> Dict[str, Any]:
            if not own_pids:
                return {"pid": pid, "gpu_memory_used": None}
            return _process_usage(pid, _device_indices(visible, inventory), usage)

        predictors = {}
        if self._supervisor is None:
            for name in _in_process_predictors(config):
                predictors[name] = {
                    "allocation": None,
                    "usage": process_usage(os.getpid(), None),
                }
        else:
            for worker in self._supervisor:
                spec = worker.spec
                visible = _visible_devices(spec.cuda_visible_devices)
                resources = config.cogito.get_predictor_config(spec.name).get_resources
                predictors[spec.name] = {
                    "allocation": {
                        "gpus": resources.gpus,
                        "isolation": resources.isolation,
                        "mig_instance": _mig_uuid(visible),
                        "devices": visible,
                        "cuda_visible_devices": spec.cuda_visible_devices,
                        "gpu_memory_limit": spec.gpu_memory_limit,
                        "gpu_compute": spec.gpu_compute,
                    },
                    "usage": process_usage(worker.pid, visible),
                }
        body = {"devices": devices, "predictors": predictors}
        return GPUSnapshot(
            at=time.monotonic(),
            body=body,
            metrics=_gpu_metrics(body, usage, own_pids, inventory),
        )


def _retrieve_exception(future: "asyncio.Future") -> None:
    if not future.cancelled():
        future.exception()


def create_resources_handler(config, supervisor=None, *, reader=None) -> Callable:
    """
    Build the /resources handler: what a GPUResourcesReader reads, the one given or
    a new one for config and supervisor.
    """
    if reader is None:
        reader = GPUResourcesReader(config, supervisor)

    async def resources_handler(request: Request) -> JSONResponse:
        return JSONResponse((await reader.read()).body)

    return resources_handler


def create_metrics_handler(reader: Optional[GPUResourcesReader] = None) -> Callable:
    """
    Build the /metrics handler. With a reader, each scrape first waits up to
    METRICS_GPU_WAIT_SECONDS for its shared NVML read, so the GPU gauges export
    a fresh one; past that, or when the read fails, the scrape answers anyway and
    the GPU gauges export nothing. The GPU gauges are this reader's alone: they
    are exported from a registry of the handler's own, after the process-wide
    metrics.
    """
    gpu_registry = None
    if reader is not None:
        gpu_registry = CollectorRegistry(auto_describe=False)
        gpu_registry.register(GPUCollector(reader.gpu_metrics))

    async def metrics_handler(request: Request) -> Response:
        if reader is not None:
            try:
                await asyncio.wait_for(reader.read(), METRICS_GPU_WAIT_SECONDS)
            except asyncio.TimeoutError:
                _logger.warning(
                    "NVML did not answer within %ss: no GPU metrics in this scrape",
                    METRICS_GPU_WAIT_SECONDS,
                )
            except Exception:
                _logger.warning("Unable to read the GPU metrics", exc_info=True)
        content = generate_latest()
        if gpu_registry is not None:
            content += generate_latest(gpu_registry)
        return Response(content=content, media_type="text/plain")

    return metrics_handler


def _gpu_metrics(
    body: Dict[str, Any],
    usage: Dict[int, GPUUsage],
    own_pids: bool,
    inventory: GPUInventory,
) -> Dict[str, List[Tuple[float, Dict[str, str]]]]:
    """
    The GPU gauges of one /resources read (see cogito.core.metrics), labelled with
    the NVML index of the device and the predictor. A value that cannot be told
    has no series, never 0: a GPU NVML cannot read, a PID NVML does not list on
    the GPU (e.g. under CUDA MPS) or a process outside the host's PID namespace.
    """
    metrics: Dict[str, List[Tuple[float, Dict[str, str]]]] = {
        "gpu_allocated_fraction": [],
        "gpu_memory_used_bytes": [],
        "gpu_utilization_percent": [],
        "gpu_device_utilization_percent": [],
    }
    for device in inventory.devices:
        device_usage = usage.get(device.index)
        if device_usage is not None and device_usage.utilization_gpu is not None:
            metrics["gpu_device_utilization_percent"].append(
                (device_usage.utilization_gpu, {"device": str(device.index)})
            )

    predictors = body["predictors"]
    # In process every predictor is the same process: its usage, under the label
    # of each of them, would be counted once per predictor.
    shared_process = len(predictors) > 1 and all(
        predictor["allocation"] is None for predictor in predictors.values()
    )
    for name, predictor in predictors.items():
        allocation = predictor["allocation"]
        visible = None if allocation is None else allocation["devices"]
        indices = _device_indices(visible, inventory)
        if indices is None:
            continue
        # gpus 0 is not placed: it inherits the GPUs of the gateway, no share.
        if allocation is not None and visible is not None and allocation["gpus"]:
            fraction = min(1.0, float(allocation["gpus"]))
            if allocation.get("mig_instance") is not None:
                # A whole MIG instance: its share of the GPU, not the request.
                # The inventory read must list it to resolve its index too.
                fraction = _mig_of(allocation["mig_instance"], inventory).size
            for index in indices:
                metrics["gpu_allocated_fraction"].append(
                    (fraction, {"predictor": name, "device": str(index)})
                )
        pid = predictor["usage"]["pid"]
        if not own_pids or pid is None or shared_process:
            continue
        for index in indices:
            device_usage = usage.get(index)
            if device_usage is None or device_usage.processes is None:
                continue
            if pid not in device_usage.processes:
                continue
            labels = {"predictor": name, "device": str(index)}
            memory = device_usage.processes[pid]
            if memory is not None:
                metrics["gpu_memory_used_bytes"].append((memory, labels))
            if device_usage.process_utilization is not None:
                # No sample of the process in the window is no evidence it was
                # idle (the read may fall between two driver samples): no series.
                utilization = device_usage.process_utilization.get(pid)
                if utilization is not None:
                    metrics["gpu_utilization_percent"].append((utilization, labels))
    return metrics


def _device_usage(total: int, usage: Optional[GPUUsage]) -> Dict[str, Any]:
    if usage is None:
        return {
            "memory": {"total": total, "used": None, "free": None},
            "utilization": None,
        }
    utilization = None
    if usage.utilization_gpu is not None:
        utilization = {
            "gpu": usage.utilization_gpu,
            "memory": usage.utilization_memory,
        }
    return {
        "memory": {
            "total": total,
            "used": usage.memory_used,
            "free": usage.memory_free,
        },
        "utilization": utilization,
    }


def _process_usage(
    pid: Optional[int],
    devices: Optional[List[int]],
    usage: Dict[int, GPUUsage],
) -> Dict[str, Any]:
    """
    The device memory NVML reports for pid on the GPUs devices, summed; None when
    any of them cannot be told (devices None, a GPU without usage or without its
    process list, or the PID's memory unknown on one of them).
    """
    if pid is None or devices is None:
        return {"pid": pid, "gpu_memory_used": None}
    used: Optional[int] = 0
    found = False
    for index in devices:
        device = usage.get(index)
        if device is None or device.processes is None:
            return {"pid": pid, "gpu_memory_used": None}
        if pid not in device.processes:
            continue
        found = True
        memory = device.processes[pid]
        if memory is None:
            return {"pid": pid, "gpu_memory_used": None}
        used += memory
    # Not on any of its GPUs: NVML does not list it (e.g. under CUDA MPS), or it
    # uses none yet.
    return {"pid": pid, "gpu_memory_used": used if found else None}


def _visible_devices(
    cuda_visible_devices: Optional[str],
) -> Optional[List[Union[int, str]]]:
    # None inherits the GPUs of the gateway: no device of its own.
    if cuda_visible_devices is None:
        return None
    return [
        int(entry) if re.fullmatch(r"[0-9]+", entry) else entry
        for entry in (entry.strip() for entry in cuda_visible_devices.split(","))
        if entry
    ]


def _mig_instance(mig: MIGDevice) -> Dict[str, Any]:
    return {
        "uuid": mig.uuid,
        "name": mig.name,
        "profile": mig.profile,
        "memory_total": mig.total_memory,
        "size": mig.schedulable_size,
        "gpu_slices": mig.gpu_slices,
        "compute_slices": mig.compute_slices,
        "gpu_instance_id": mig.gpu_instance_id,
        "compute_instance_id": mig.compute_instance_id,
    }


def _mig_of(uuid: Optional[str], inventory: GPUInventory) -> Optional[MIGDevice]:
    for mig in inventory.mig_devices:
        if mig.uuid == uuid:
            return mig
    return None


def _mig_uuid(visible) -> Optional[str]:
    # The MIG instance a worker is pinned to: its only device, a MIG UUID, as
    # its spec says, whether or not the inventory read lists it.
    if visible is None or len(visible) != 1 or not isinstance(visible[0], str):
        return None
    return visible[0] if visible[0].startswith("MIG-") else None


def _device_indices(visible, inventory: GPUInventory) -> Optional[List[int]]:
    """
    The NVML indices of the GPUs a process sees: every GPU of the inventory when
    it inherits them (visible None), else its entries, an NVML index, a UUID
    prefix or the UUID of a MIG instance (its GPU's index); None when an entry
    names no single GPU of the inventory.
    """
    if visible is None:
        return [device.index for device in inventory.devices]
    indices = []
    for entry in visible:
        if isinstance(entry, int):
            matches = [d.index for d in inventory.devices if d.index == entry]
        elif entry.startswith("MIG-"):
            matches = [
                mig.parent_index for mig in inventory.mig_devices if mig.uuid == entry
            ]
        else:
            matches = [d.index for d in inventory.devices if d.uuid.startswith(entry)]
        if len(matches) != 1:
            return None
        indices.append(matches[0])
    return indices


def _in_process_predictors(config) -> List[str]:
    names = getattr(config.cogito, "get_predictor_names", None)
    if names is not None:
        return list(names)
    return [config.cogito.get_predictor]
