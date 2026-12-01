"""
What the gateway runs in worker mode: one worker per predictor of the config.

build_worker_specs() turns each predictor's threads and resources into the
WorkerSpec of its worker, placing its GPU request with cogito.scheduler.
"""

import logging
from typing import List, Optional

from cogito.core.config.file import ConfigFile
from cogito.core.worker import WorkerSpec
from cogito.gpu import GPUInventory, gpu_inventory
from cogito.scheduler import allocate

_logger = logging.getLogger(__name__)


def build_worker_specs(
    config: ConfigFile, inventory: Optional[GPUInventory] = None
) -> List[WorkerSpec]:
    """
    The WorkerSpec of every predictor, in declaration order.

    inventory defaults to the GPUs this process may use. A predictor with gpus 0
    is not placed and inherits the GPUs of the gateway. gpu_memory, a fraction of
    the device memory, becomes a cap in bytes on the smallest device the worker
    sees, and gpu_compute, a percentage, a share in (0, 1].

    Raises AllocationError when the GPU requests do not fit the inventory.
    """
    if inventory is None:
        inventory = gpu_inventory()
    predictors = config.cogito.get_predictors
    placements = allocate(
        {predictor.name: predictor.get_resources.gpus for predictor in predictors},
        inventory,
    )

    specs = []
    for predictor in predictors:
        resources = predictor.get_resources
        placement = placements.get(predictor.name)
        if placement is None:
            visible = inventory.devices
            cuda_visible_devices = None
        else:
            visible = [
                device
                for device in inventory.devices
                if device.index in placement.devices
            ]
            cuda_visible_devices = placement.cuda_visible_devices

        gpu_memory_limit = None
        if resources.gpu_memory is not None:
            if visible:
                smallest = min(device.total_memory for device in visible)
                gpu_memory_limit = int(smallest * resources.gpu_memory)
            else:
                _logger.warning(
                    "No GPU to cap: gpu_memory is ignored",
                    extra={
                        "predictor": predictor.name,
                        "gpu_memory": resources.gpu_memory,
                    },
                )

        specs.append(
            WorkerSpec(
                name=predictor.name,
                class_path=predictor.get_class,
                cuda_visible_devices=cuda_visible_devices,
                concurrency=predictor.get_threads,
                gpu_memory_limit=gpu_memory_limit,
                gpu_compute=(
                    resources.gpu_compute / 100
                    if resources.gpu_compute is not None
                    else None
                ),
            )
        )
    return specs
