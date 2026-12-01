import asyncio
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import generate_latest

from cogito._version import __version__
from cogito.core.utils import is_ready
from cogito.gpu import (
    GPUInventory,
    GPUUsage,
    gpu_inventory,
    gpu_usage,
    host_pid_namespace,
)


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


async def metrics_handler(request: Request) -> Response:
    return Response(content=generate_latest(), media_type="text/plain")


async def version_handler(request: Request) -> JSONResponse:
    return JSONResponse({"version": __version__})


# How long a /resources response is served again before NVML is read anew.
RESOURCES_CACHE_SECONDS = 1.0


def create_resources_handler(config, supervisor=None) -> Callable:
    """
    Build the /resources handler: the GPUs this process may use with their current
    usage, and each predictor's allocation and usage, read from NVML.

    The GPUs are the ones found when the handler is built, at startup, the same
    ones predictors are placed on: a GPU NVML can no longer read stays listed,
    without usage. In worker mode the allocation of a predictor is the one its
    worker was started with; in process there is none, the predictor uses the GPUs
    of the process.

    A predictor's usage is the device memory NVML reports for its process, summed
    over its GPUs. It is None when it cannot be told whole: a GPU of the predictor
    NVML cannot read, NVML not listing the PID (e.g. under CUDA MPS) or a process
    outside the host's PID namespace, whose PIDs NVML's cannot be matched with.

    One NVML read runs at a time, shared by every request that comes while it
    runs, cancelled ones included, and its response is served again for
    RESOURCES_CACHE_SECONDS, so callers polling the endpoint, or an NVML call that
    hangs, hold at most one thread of the executor /health-check shares.
    """
    inventory = gpu_inventory()
    indices = [device.index for device in inventory.devices]
    cached: Dict[str, Any] = {}
    # The NVML read in progress, shared by every request that needs it.
    reading: Dict[str, "asyncio.Future"] = {}

    def resources() -> Dict[str, Any]:
        usage = gpu_usage(indices)
        own_pids = host_pid_namespace()
        devices = [
            {
                "index": device.index,
                "uuid": device.uuid,
                "name": device.name,
                **_device_usage(device.total_memory, usage.get(device.index)),
            }
            for device in inventory.devices
        ]

        def process_usage(pid, visible) -> Dict[str, Any]:
            if not own_pids:
                return {"pid": pid, "gpu_memory_used": None}
            return _process_usage(pid, _device_indices(visible, inventory), usage)

        predictors = {}
        if supervisor is None:
            for name in _in_process_predictors(config):
                predictors[name] = {
                    "allocation": None,
                    "usage": process_usage(os.getpid(), None),
                }
        else:
            for worker in supervisor:
                spec = worker.spec
                visible = _visible_devices(spec.cuda_visible_devices)
                predictors[spec.name] = {
                    "allocation": {
                        "gpus": config.cogito.get_predictor_config(
                            spec.name
                        ).get_resources.gpus,
                        "devices": visible,
                        "cuda_visible_devices": spec.cuda_visible_devices,
                        "gpu_memory_limit": spec.gpu_memory_limit,
                        "gpu_compute": spec.gpu_compute,
                    },
                    "usage": process_usage(worker.pid, visible),
                }
        return {"devices": devices, "predictors": predictors}

    async def resources_handler(request: Request) -> JSONResponse:
        if (
            "body" in cached
            and time.monotonic() - cached["at"] < RESOURCES_CACHE_SECONDS
        ):
            return JSONResponse(cached["body"])
        # Nothing awaits between this check and storing the read: requests run on
        # one event loop, so two can never start a read each.
        if "task" not in reading:
            reading["task"] = asyncio.ensure_future(refresh())
        # shield: a cancelled request (a timeout, a client gone) leaves the read
        # running for the next request instead of starting another thread.
        return JSONResponse(await asyncio.shield(reading["task"]))

    async def refresh() -> Dict[str, Any]:
        try:
            # NVML calls block; run them off the event loop thread.
            body = await asyncio.to_thread(resources)
            cached["body"], cached["at"] = body, time.monotonic()
            return body
        finally:
            del reading["task"]

    return resources_handler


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


def _device_indices(visible, inventory: GPUInventory) -> Optional[List[int]]:
    """
    The NVML indices of the GPUs a process sees: every GPU of the inventory when
    it inherits them (visible None), else its entries, an NVML index or a UUID
    prefix; None when an entry names no single GPU of the inventory.
    """
    if visible is None:
        return [device.index for device in inventory.devices]
    indices = []
    for entry in visible:
        if isinstance(entry, int):
            matches = [d.index for d in inventory.devices if d.index == entry]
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
