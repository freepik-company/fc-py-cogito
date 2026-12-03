from typing import Literal, Optional

from pydantic import BaseModel, field_validator, model_validator


class ResourcesConfig(BaseModel):
    """
    GPU resources of a predictor.

    gpus is the number of GPUs the predictor needs, a fraction for a shared GPU
    (0 means no GPU constraint). gpu_memory is the fraction of the device memory
    (0.5 is half of it) and gpu_compute the share of the device compute, in percent
    (50 is half of it).

    gpu_memory and gpu_compute cap the predictor on every GPU it sees, so they
    also apply with gpus 0: the predictor is then not placed, but still capped
    on the GPUs it inherits.

    isolation "mig" places the predictor alone on a whole MIG instance whose share
    of its GPU's memory is at least gpus (see cogito.scheduler): gpus must then be
    in (0, 1), since a CUDA process runs on a single MIG instance, always smaller
    than its GPU, and
    gpu_compute is not allowed, since the instance has its own streaming
    multiprocessors and CUDA MPS does not serve it. gpu_memory still caps
    PyTorch's allocator, as a fraction of the instance's memory, within the
    instance's own hard memory limit.
    """

    gpus: float = 0
    gpu_memory: Optional[float] = None
    gpu_compute: Optional[int] = None
    isolation: Optional[Literal["mig"]] = None

    @field_validator("gpus", "gpu_memory", "gpu_compute", mode="before")
    @classmethod
    def _reject_booleans(cls, value, info):
        # pydantic reads true/false as 1/0, which is never what a YAML meant here.
        if isinstance(value, bool):
            raise ValueError(f"{info.field_name} must be a number, got {value}")
        return value

    @field_validator("gpus")
    @classmethod
    def _validate_gpus(cls, value: float) -> float:
        if value == 0 or 0 < value <= 1 or (value > 1 and value.is_integer()):
            return value
        raise ValueError(
            f"gpus must be a fraction in (0, 1] or a positive integer "
            f"(0 for no GPU), got {value}"
        )

    @field_validator("gpu_memory")
    @classmethod
    def _validate_gpu_memory(cls, value: Optional[float]) -> Optional[float]:
        if value is not None and not 0 < value <= 1:
            raise ValueError(f"gpu_memory must be a fraction in (0, 1], got {value}")
        return value

    @field_validator("gpu_compute")
    @classmethod
    def _validate_gpu_compute(cls, value: Optional[int]) -> Optional[int]:
        if value is not None and not 1 <= value <= 100:
            raise ValueError(f"gpu_compute must be a percentage in 1..100, got {value}")
        return value

    @model_validator(mode="after")
    def _validate_isolation(self) -> "ResourcesConfig":
        if self.isolation == "mig":
            if not 0 < self.gpus < 1:
                raise ValueError(
                    f"isolation mig places the predictor on one MIG instance, always "
                    f"smaller than its GPU: gpus must be its share of the GPU, in "
                    f"(0, 1), got {self.gpus}"
                )
            if self.gpu_compute is not None:
                raise ValueError(
                    "gpu_compute cannot be used with isolation mig: a MIG instance "
                    "has its own compute, which CUDA MPS does not share"
                )
        return self

    @classmethod
    def default(cls):
        return cls()
