"""
What the gateway runs in worker mode: one worker per predictor of the config.

build_worker_specs() turns each predictor's threads and resources into the
WorkerSpec of its worker, placing its GPU request with cogito.scheduler, and
forward_to_worker() builds the function a predictor's route calls instead of its
predict(): same signature, run in the predictor's worker.
"""

import atexit
import functools
import importlib
import inspect
import logging
import shutil
import tempfile
from typing import Any, Callable, List, Optional

from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from cogito.core.config.file import ConfigFile
from cogito.core.config.v2.batching import BatchingConfig
from cogito.core.exceptions import AllocationError
from cogito.core.worker import WorkerSpec
from cogito.gpu import MPS_PIPE_DIRECTORY_ENV, GPUInventory, gpu_inventory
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


def predictor_batching(predictor) -> Optional[BatchingConfig]:
    """
    The batching config of a v2 predictor, or None if it does not enable it.

    Raises ValueError when it enables batching without max_batch_size or
    max_wait_ms.
    """
    batching = predictor.get_batching
    if batching is None or not batching.enabled:
        return None
    missing = [
        field
        for field in ("max_batch_size", "max_wait_ms")
        if getattr(batching, field) is None
    ]
    if missing:
        raise ValueError(
            f"predictor '{predictor.name}' enables batching without "
            f"{' and '.join(f'batching.{field}' for field in missing)}"
        )
    return batching


MPS_LOG_DIRECTORY_ENV = "CUDA_MPS_LOG_DIRECTORY"


@functools.lru_cache(maxsize=None)
def _no_mps_directory() -> str:
    """
    A private, empty directory no CUDA MPS daemon serves, created once per process
    and removed at exit. A MIG worker points its MPS pipe and log directories at it,
    so it never connects to an MPS daemon it would otherwise inherit.
    """
    directory = tempfile.mkdtemp(prefix="cogito-no-mps-")
    atexit.register(shutil.rmtree, directory, ignore_errors=True)
    return directory


def build_worker_specs(
    config: ConfigFile, inventory: Optional[GPUInventory] = None
) -> List[WorkerSpec]:
    """
    The WorkerSpec of every predictor, in declaration order.

    inventory defaults to the GPUs this process may use. A predictor with gpus 0
    is not placed and inherits the GPUs of the gateway, listed in its
    CUDA_VISIBLE_DEVICES when it caps gpu_memory or gpu_compute. gpu_memory, a
    fraction of the device memory, becomes a cap in bytes on the smallest device
    the worker sees, and gpu_compute, a percentage, a share in (0, 1].

    A predictor placed on a MIG instance sees that instance alone, its
    gpu_memory is a fraction of the instance's memory, and CUDA MPS never serves
    it (mps False, and its MPS pipe and log directories point to a private
    directory no daemon serves): the instance has its own compute and memory, so a
    fatal fault restarts its worker alone.

    Raises AllocationError when the GPU requests do not fit the inventory, and
    when a predictor with gpus 0 caps the GPUs it inherits while any of them is in
    MIG mode: CUDA cannot use such a GPU as a whole device, so neither the GPUs it
    would list nor a cap on their whole memory would be right.
    """
    if inventory is None:
        inventory = gpu_inventory()
    predictors = config.cogito.get_predictors
    placements = allocate(
        {predictor.name: predictor.get_resources.gpus for predictor in predictors},
        inventory,
        isolation={
            predictor.name: predictor.get_resources.isolation
            for predictor in predictors
        },
    )
    any_mig = bool(inventory.mig_devices) or any(
        device.mig_mode for device in inventory.devices
    )

    specs = []
    for predictor in predictors:
        resources = predictor.get_resources
        batching = predictor_batching(predictor)
        placement = placements.get(predictor.name)
        mps = None
        env = {}
        if (
            placement is None
            and any_mig
            and (resources.gpu_memory is not None or resources.gpu_compute is not None)
        ):
            raise AllocationError(
                f"Unable to cap predictor {predictor.name!r}: it requests no GPU "
                f"(gpus 0) but sets gpu_memory or gpu_compute, and a GPU it would "
                f"inherit is in MIG mode, which CUDA cannot use as a whole device. "
                f"Give it gpus > 0 to place it, or drop its caps."
            )
        if placement is not None and placement.mig is not None:
            visible = [placement.mig]
            cuda_visible_devices = placement.cuda_visible_devices
            mps = False
            env = {
                MPS_PIPE_DIRECTORY_ENV: _no_mps_directory(),
                MPS_LOG_DIRECTORY_ENV: _no_mps_directory(),
            }
        elif placement is None:
            visible = inventory.devices
            cuda_visible_devices = None
            if visible and (
                resources.gpu_memory is not None or resources.gpu_compute is not None
            ):
                # The same GPUs it would inherit, written down: MPS needs them
                # listed to cap the worker's memory on each one.
                cuda_visible_devices = ",".join(str(device.index) for device in visible)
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
                env=env,
                concurrency=predictor_threads(config, predictor),
                gpu_memory_limit=gpu_memory_limit,
                gpu_compute=(
                    resources.gpu_compute / 100
                    if resources.gpu_compute is not None
                    else None
                ),
                mps=mps,
                max_batch_size=batching.max_batch_size if batching else None,
                max_wait_ms=batching.max_wait_ms if batching else None,
            )
        )
    return specs


def load_predictor_class(class_path: str) -> type:
    """
    Import the predictor class without creating it: the gateway only reads the
    signature of its predict(), the worker loads and sets up the predictor.

    The module is imported in the gateway too, so whatever runs at import time
    runs twice. Workers are spawned, not forked: nothing the import initialises
    here (e.g. CUDA) reaches them.
    """
    path, class_name = class_path.split(":")
    module = importlib.import_module(path)
    if not hasattr(module, class_name):
        raise AttributeError(f"Class {class_name} not found in module {path}")
    return getattr(module, class_name)


def forward_to_worker(
    supervisor, name: str, predictor_class: type, item_model: Optional[type] = None
) -> Callable:
    """
    An async function with the signature and annotations of predictor_class's
    predict() (without self) that runs the prediction in the worker of predictor
    name, so wrap_handler builds the same request and response models as
    in-process.

    With item_model, the model of the items of predict_batch when the worker
    batches the requests, the inputs are checked as one item first, so an
    invalid one raises RequestValidationError (422) without reaching the
    worker. The worker still gets the original inputs and builds the item from
    them, once: a model dump is not always valid input to the same model
    (aliases, excluded fields, validators that change the value).
    """
    predict = predictor_class.predict
    signature = inspect.signature(predict)
    parameters = list(signature.parameters.values())
    # Only a plain method still has self here: a staticmethod has no first
    # parameter to drop, and a classmethod is already bound to the class.
    if not isinstance(
        inspect.getattr_static(predictor_class, "predict"),
        (staticmethod, classmethod),
    ):
        parameters = parameters[1:]

    @functools.wraps(predict)
    async def forward(**inputs: Any) -> Any:
        if item_model is not None:
            try:
                item_model(**inputs)
            except ValidationError as e:
                raise RequestValidationError(e.errors(), body=inputs) from e
        return await supervisor[name].predict(inputs)

    forward.__signature__ = signature.replace(parameters=parameters)
    return forward
