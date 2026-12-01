"""
What the gateway runs in worker mode: one worker per predictor of the config.

build_worker_specs() turns each predictor's threads and resources into the
WorkerSpec of its worker, placing its GPU request with cogito.scheduler, and
forward_to_worker() builds the function a predictor's route calls instead of its
predict(): same signature, run in the predictor's worker.
"""

import functools
import importlib
import inspect
import logging
from typing import Any, Callable, List, Optional

from cogito.core.config.file import ConfigFile
from cogito.core.worker import WorkerSpec
from cogito.gpu import GPUInventory, gpu_inventory
from cogito.scheduler import allocate

_logger = logging.getLogger(__name__)


def predictor_threads(config: ConfigFile, predictor) -> int:
    """
    How many requests a predictor runs at once: its own threads, else
    server.threads, as in process.
    """
    if "threads" in predictor.model_fields_set:
        return predictor.get_threads
    return config.cogito.server.threads or 1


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
                concurrency=predictor_threads(config, predictor),
                gpu_memory_limit=gpu_memory_limit,
                gpu_compute=(
                    resources.gpu_compute / 100
                    if resources.gpu_compute is not None
                    else None
                ),
            )
        )
    return specs


def load_predictor_class(class_path: str) -> type:
    """
    Import the predictor class without creating it: the gateway only reads the
    signature of its predict(), the worker loads and sets up the predictor.
    """
    path, class_name = class_path.split(":")
    module = importlib.import_module(path)
    if not hasattr(module, class_name):
        raise AttributeError(f"Class {class_name} not found in module {path}")
    return getattr(module, class_name)


def forward_to_worker(supervisor, name: str, predictor_class: type) -> Callable:
    """
    An async function with the signature and annotations of predictor_class's
    predict() (without self) that runs the prediction in the worker of predictor
    name, so wrap_handler builds the same request and response models as
    in-process.
    """
    predict = predictor_class.predict
    signature = inspect.signature(predict)

    @functools.wraps(predict)
    async def forward(**inputs: Any) -> Any:
        return await supervisor[name].predict(inputs)

    forward.__signature__ = signature.replace(
        parameters=list(signature.parameters.values())[1:]
    )
    return forward
