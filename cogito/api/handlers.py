import asyncio
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import generate_latest

from cogito._version import __version__
from cogito.core.utils import is_ready
from cogito.gpu import GPUUsage, gpu_inventory, gpu_usage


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


def create_resources_handler(config, supervisor=None) -> Callable:
    """
    Build the /resources handler: the GPUs this process may use with their current
    usage, and each predictor's allocation and usage, read from NVML.

    In worker mode the allocation of a predictor is the one its worker was started
    with; in process there is none, the predictor uses the GPUs of the process.
    A predictor's usage is the device memory NVML reports for its process. It is
    None when NVML does not list that PID, e.g. in a container without the host's
    PID namespace, or under CUDA MPS. On a CPU-only host, or without the
    cogito[gpu] extra, devices is empty.
    """

    def resources() -> Dict[str, Any]:
        inventory = gpu_inventory()
        usage = gpu_usage([device.index for device in inventory.devices])
        devices = [
            {
                "index": device.index,
                "uuid": device.uuid,
                "name": device.name,
                **_device_usage(device.total_memory, usage.get(device.index)),
            }
            for device in inventory.devices
        ]

        predictors = {}
        if supervisor is None:
            for name in _in_process_predictors(config):
                predictors[name] = {
                    "allocation": None,
                    "usage": _process_usage(os.getpid(), usage),
                }
        else:
            for worker in supervisor:
                spec = worker.spec
                predictors[spec.name] = {
                    "allocation": {
                        "gpus": config.cogito.get_predictor_config(
                            spec.name
                        ).get_resources.gpus,
                        "devices": _visible_devices(spec.cuda_visible_devices),
                        "cuda_visible_devices": spec.cuda_visible_devices,
                        "gpu_memory_limit": spec.gpu_memory_limit,
                        "gpu_compute": spec.gpu_compute,
                    },
                    "usage": _process_usage(worker.pid, usage),
                }
        return {"devices": devices, "predictors": predictors}

    async def resources_handler(request: Request) -> JSONResponse:
        # NVML calls block; run them off the event loop thread.
        return JSONResponse(await asyncio.to_thread(resources))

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


def _process_usage(pid: Optional[int], usage: Dict[int, GPUUsage]) -> Dict[str, Any]:
    """The device memory NVML reports for pid, summed over every GPU"""
    used: Optional[int] = None
    if pid is not None:
        for device in usage.values():
            if pid not in device.processes:
                continue
            memory = device.processes[pid]
            if memory is None:
                used = None
                break
            used = (used or 0) + memory
    return {"pid": pid, "gpu_memory_used": used}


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


def _in_process_predictors(config) -> List[str]:
    names = getattr(config.cogito, "get_predictor_names", None)
    if names is not None:
        return list(names)
    return [config.cogito.get_predictor]
