import asyncio
import inspect
import logging
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import List

import pytest
from fastapi.exceptions import RequestValidationError
from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from cogito.core.config.file import ConfigFile
from cogito.core.config.v2 import CogitoConfig
from cogito.core.exceptions import AllocationError
from cogito.core.gateway import build_worker_specs, forward_to_worker
from cogito.core.utils import batch_item_inputs, batch_item_model
from cogito.gpu import GPUDevice, GPUInventory, MIGDevice

GB = 1024**3
MULTI_MODEL_EXAMPLE = (
    Path(__file__).parents[2] / "examples" / "multi-model" / "cogito.yaml"
)


def inventory(*memories_gb):
    return GPUInventory(
        devices=tuple(
            GPUDevice(
                index=index,
                uuid=f"GPU-{index}",
                name="NVIDIA A100",
                total_memory=memory * GB,
            )
            for index, memory in enumerate(memories_gb)
        )
    )


def config(*predictors, **server):
    return SimpleNamespace(
        cogito=CogitoConfig(
            server={
                "name": "Multi",
                "description": "Several predictors",
                "fastapi": {"host": "0.0.0.0", "port": 8000},
                **server,
            },
            predictors=[
                {"name": name, "class": f"predict_{name}:Predictor", **fields}
                for name, fields in predictors
            ],
        )
    )


def specs_by_name(specs):
    return {spec.name: spec for spec in specs}


def test_one_spec_per_predictor_in_declaration_order():
    specs = build_worker_specs(
        config(("b", {}), ("a", {"threads": 3})), inventory=inventory()
    )

    assert [spec.name for spec in specs] == ["b", "a"]
    assert specs[0].class_path == "predict_b:Predictor"
    assert specs[0].concurrency == 1
    assert specs[1].concurrency == 3


def test_a_predictor_without_threads_takes_server_threads():
    specs = build_worker_specs(
        config(("own", {"threads": 2}), ("server", {}), threads=5),
        inventory=inventory(),
    )

    assert [spec.concurrency for spec in specs] == [2, 5]


def test_a_predictor_that_enables_batching_batches_in_its_worker():
    specs = build_worker_specs(
        config(
            (
                "batched",
                {"batching": {"enabled": True, "max_batch_size": 4, "max_wait_ms": 20}},
            ),
            (
                "disabled",
                {
                    "batching": {
                        "enabled": False,
                        "max_batch_size": 4,
                        "max_wait_ms": 20,
                    }
                },
            ),
            ("plain", {}),
        ),
        inventory=inventory(),
    )

    assert [(spec.max_batch_size, spec.max_wait_ms) for spec in specs] == [
        (4, 20),
        (None, None),
        (None, None),
    ]


def test_fractions_share_a_device_and_whole_gpus_take_their_own():
    specs = specs_by_name(
        build_worker_specs(
            config(
                ("big", {"resources": {"gpus": 2}}),
                ("half", {"resources": {"gpus": 0.5}}),
                ("quarter", {"resources": {"gpus": 0.25}}),
            ),
            inventory=inventory(80, 80, 80),
        )
    )

    assert specs["big"].cuda_visible_devices == "0,1"
    assert specs["half"].cuda_visible_devices == "2"
    assert specs["quarter"].cuda_visible_devices == "2"


def test_a_predictor_without_gpus_inherits_the_gateway_gpus():
    [spec] = build_worker_specs(config(("cpu", {})), inventory=inventory(80))

    assert spec.cuda_visible_devices is None
    assert spec.gpu_memory_limit is None
    assert spec.gpu_compute is None


def test_gpu_memory_is_a_fraction_of_the_smallest_device_the_worker_sees():
    specs = specs_by_name(
        build_worker_specs(
            config(
                ("placed", {"resources": {"gpus": 0.5, "gpu_memory": 0.25}}),
                ("inherits", {"resources": {"gpu_memory": 0.5}}),
            ),
            inventory=inventory(40, 80),
        )
    )

    # pack: the fraction goes to device 0, the 40GB one.
    assert specs["placed"].cuda_visible_devices == "0"
    assert specs["placed"].gpu_memory_limit == 10 * GB
    # It sees both devices, so it is capped on the smaller one.
    assert specs["inherits"].gpu_memory_limit == 20 * GB


@pytest.mark.parametrize("resources", [{"gpu_memory": 0.5}, {"gpu_compute": 50}])
def test_a_capped_predictor_without_gpus_lists_the_gpus_it_inherits(resources):
    # MPS caps the memory per device of CUDA_VISIBLE_DEVICES: it must be set even
    # when the gateway does not set it.
    [spec] = build_worker_specs(
        config(("capped", {"resources": resources})), inventory=inventory(40, 80)
    )

    assert spec.cuda_visible_devices == "0,1"


def test_gpu_compute_percentage_becomes_a_share():
    [spec] = build_worker_specs(
        config(("sdxl", {"resources": {"gpus": 1, "gpu_compute": 25}})),
        inventory=inventory(80),
    )

    assert spec.gpu_compute == 0.25


def test_gpu_memory_without_any_gpu_is_not_capped_and_warns(caplog):
    with caplog.at_level(logging.WARNING, logger="cogito.core.gateway"):
        [spec] = build_worker_specs(
            config(("cpu", {"resources": {"gpu_memory": 0.5}})), inventory=inventory()
        )

    assert spec.gpu_memory_limit is None
    [record] = caplog.records
    assert record.predictor == "cpu"


def test_requests_that_do_not_fit_raise_an_allocation_error():
    with pytest.raises(AllocationError):
        build_worker_specs(
            config(("sdxl", {"resources": {"gpus": 1}})), inventory=inventory()
        )


A100 = GPUDevice(0, "GPU-a100", "NVIDIA A100-SXM4-40GB", 40 * GB, mig_mode=True)
L4 = GPUDevice(1, "GPU-l4", "NVIDIA L4", 24 * GB)


def mig(uuid, profile, memory_gb, gpu_slices, gpu_instance_id):
    return MIGDevice(
        parent_index=0,
        parent_uuid=A100.uuid,
        uuid=uuid,
        name=f"{A100.name} MIG {profile}",
        profile=profile,
        total_memory=memory_gb * GB,
        parent_total_memory=A100.total_memory,
        gpu_slices=gpu_slices,
        compute_slices=gpu_slices,
        gpu_instance_id=gpu_instance_id,
        compute_instance_id=0,
    )


MIG_INVENTORY = GPUInventory(
    devices=(A100,),
    mig_devices=(mig("MIG-3g", "3g.20gb", 20, 3, 2), mig("MIG-1g", "1g.5gb", 5, 1, 9)),
)


def test_a_mig_predictor_is_pinned_to_its_instance_without_mps():
    specs = specs_by_name(
        build_worker_specs(
            config(
                ("small", {"resources": {"gpus": 0.1, "isolation": "mig"}}),
                (
                    "large",
                    {"resources": {"gpus": 0.5, "gpu_memory": 0.5, "isolation": "mig"}},
                ),
                ("cpu", {}),
            ),
            inventory=MIG_INVENTORY,
        )
    )

    assert specs["small"].cuda_visible_devices == "MIG-1g"
    assert specs["small"].mps is False
    assert specs["small"].gpu_memory_limit is None
    assert specs["large"].cuda_visible_devices == "MIG-3g"
    assert specs["large"].mps is False
    # gpu_memory is a fraction of the instance's memory, not of the GPU's.
    assert specs["large"].gpu_memory_limit == 10 * GB
    # Not placed: it inherits, and MPS is detected as before.
    assert specs["cpu"].cuda_visible_devices is None
    assert specs["cpu"].mps is None


def test_without_mig_mps_is_still_detected():
    [spec] = build_worker_specs(
        config(("sdxl", {"resources": {"gpus": 0.5}})), inventory=inventory(80)
    )

    assert spec.mps is None


def test_a_mig_host_places_a_gpu_request_without_isolation_on_an_instance():
    [spec] = build_worker_specs(
        config(("sdxl", {"resources": {"gpus": 0.1}})), inventory=MIG_INVENTORY
    )

    assert (spec.cuda_visible_devices, spec.mps) == ("MIG-1g", False)


def test_a_mig_predictor_that_does_not_fit_raises_an_allocation_error():
    with pytest.raises(AllocationError, match="no free MIG instance is that large"):
        build_worker_specs(
            config(("big", {"resources": {"gpus": 0.9, "isolation": "mig"}})),
            inventory=MIG_INVENTORY,
        )


MIXED_INVENTORY = GPUInventory(
    devices=(A100, L4), mig_devices=MIG_INVENTORY.mig_devices
)


@pytest.mark.parametrize("inventory", [MIG_INVENTORY, MIXED_INVENTORY])
@pytest.mark.parametrize("resources", [{"gpu_memory": 0.5}, {"gpu_compute": 50}])
def test_a_capped_predictor_without_gpus_cannot_inherit_a_gpu_in_mig_mode(
    resources, inventory
):
    # It would list the GPU in MIG mode as a whole device and cap its whole memory.
    with pytest.raises(AllocationError, match="a GPU it would inherit is in MIG mode"):
        build_worker_specs(
            config(("capped", {"resources": resources})), inventory=inventory
        )


def test_an_uncapped_predictor_without_gpus_on_a_mixed_host_still_inherits():
    [spec] = build_worker_specs(config(("plain", {})), inventory=MIXED_INVENTORY)

    assert spec.cuda_visible_devices is None


def test_a_mig_worker_never_connects_to_an_inherited_mps_daemon():
    [spec] = build_worker_specs(
        config(("isolated", {"resources": {"gpus": 0.1, "isolation": "mig"}})),
        inventory=MIG_INVENTORY,
    )

    directory = spec.env["CUDA_MPS_PIPE_DIRECTORY"]
    assert spec.env["CUDA_MPS_LOG_DIRECTORY"] == directory
    assert directory != "/tmp/nvidia-mps"
    # Private and served by no daemon.
    assert os.path.isdir(directory) and os.listdir(directory) == []
    assert stat.S_IMODE(os.stat(directory).st_mode) == 0o700


def test_a_worker_off_mig_keeps_the_inherited_mps_settings():
    [spec] = build_worker_specs(
        config(("shared", {"resources": {"gpus": 0.5}})),
        inventory=GPUInventory(devices=(L4,)),
    )

    assert spec.env == {}


def test_the_multi_model_example_shares_one_gpu():
    example = ConfigFile.load_from_file(str(MULTI_MODEL_EXAMPLE))

    # Two free GPUs: pack still puts both halves on the first one.
    specs = specs_by_name(build_worker_specs(example, inventory=inventory(24, 24)))

    assert set(specs) == {"classifier", "embedder"}
    for spec in specs.values():
        assert spec.cuda_visible_devices == "0"
        assert spec.gpu_memory_limit == int(24 * GB * 0.4)
        assert spec.gpu_compute == 0.5


class MethodPredictor:
    def predict(self, prompt: str, steps: int = 4) -> str: ...


class StaticPredictor:
    @staticmethod
    def predict(prompt: str, steps: int = 4) -> str: ...


class ClassPredictor:
    @classmethod
    def predict(cls, prompt: str, steps: int = 4) -> str: ...


class RecordingWorker:
    def __init__(self):
        self.inputs = None

    async def predict(self, inputs):
        self.inputs = inputs
        return "done"


@pytest.mark.parametrize(
    "predictor_class", [MethodPredictor, StaticPredictor, ClassPredictor]
)
def test_the_forward_function_takes_the_inputs_of_predict(predictor_class):
    worker = RecordingWorker()

    forward = forward_to_worker({"sdxl": worker}, "sdxl", predictor_class)

    assert list(inspect.signature(forward).parameters) == ["prompt", "steps"]
    assert asyncio.run(forward(prompt="cat", steps=2)) == "done"
    assert worker.inputs == {"prompt": "cat", "steps": 2}


class Item(BaseModel):
    prompt: str = Field(max_length=5)
    steps: int = 4


class BatchPredictor(MethodPredictor):
    def predict_batch(self, items: List[Item]) -> List[str]: ...


def test_the_item_model_of_a_batched_worker_comes_from_the_class():
    assert batch_item_model(BatchPredictor) is Item
    assert batch_item_model(MethodPredictor) is None


def test_a_batched_forward_validates_each_request_as_an_item():
    worker = RecordingWorker()
    forward = forward_to_worker({"sdxl": worker}, "sdxl", BatchPredictor, Item)

    assert asyncio.run(forward(prompt="cat", steps=2)) == "done"
    assert worker.inputs == {"prompt": "cat", "steps": 2}
    worker.inputs = None
    with pytest.raises(RequestValidationError):
        asyncio.run(forward(prompt="a long prompt", steps=2))
    assert worker.inputs is None


class AliasItem(BaseModel):
    value: int = Field(0, alias="v")


class ExcludedItem(BaseModel):
    prompt: str
    secret: str = Field(exclude=True)


class PrefixItem(BaseModel):
    prompt: str

    @field_validator("prompt", mode="before")
    @classmethod
    def add_prefix(cls, value):
        return f"x-{value}"


class ForbidItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str


@pytest.mark.parametrize(
    "item_model, inputs",
    [
        (AliasItem, {"v": 3}),
        # The check drops what the item lacks, but the worker still gets it.
        (ForbidItem, {"prompt": "cat", "seed": 7}),
        (ExcludedItem, {"prompt": "cat", "secret": "s3cret"}),
        (PrefixItem, {"prompt": "cat"}),
    ],
)
def test_a_batched_forward_sends_the_original_inputs(item_model, inputs):
    # A dump of the validated item is not always valid input to the same model:
    # the worker builds the item itself, once, from what the request sent.
    worker = RecordingWorker()
    forward = forward_to_worker({"sdxl": worker}, "sdxl", MethodPredictor, item_model)

    assert asyncio.run(forward(**inputs)) == "done"
    assert worker.inputs == inputs


class AliasedItem(BaseModel):
    name: str
    value: int = Field(0, alias="v")
    seed: int = Field(0, validation_alias=AliasChoices("seed_value", "s"))
    # An AliasPath reads into a top-level input: that input is kept.
    steps: int = Field(0, validation_alias=AliasPath("opts", "steps"))
    scale: int = Field(
        0, validation_alias=AliasChoices("scale", AliasPath("config", "scale"))
    )


def test_batch_item_inputs_keeps_the_item_fields_and_their_aliases():
    inputs = {
        "name": "a",
        "v": 1,
        "s": 2,
        "seed_value": 3,
        "opts": {"steps": 4},
        "config": {"scale": 5},
        "extra": 6,
    }

    assert batch_item_inputs(AliasedItem, inputs) == {
        "name": "a",
        "v": 1,
        "s": 2,
        "seed_value": 3,
        "opts": {"steps": 4},
        "config": {"scale": 5},
    }


class AllowItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str


def test_batch_item_inputs_keeps_every_input_of_an_item_that_allows_extras():
    # predict_batch may read them from item.model_extra.
    assert batch_item_inputs(AllowItem, {"name": "a", "seed": 1}) == {
        "name": "a",
        "seed": 1,
    }
