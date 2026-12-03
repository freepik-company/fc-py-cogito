import re

import pytest
from pydantic import ValidationError

from cogito.core.config.v2 import CogitoConfig, ResourcesConfig, ServerConfig


def make_config(*predictors) -> CogitoConfig:
    return CogitoConfig(
        server=ServerConfig.default().model_dump(), predictors=list(predictors)
    )


def predictor(name, path=None):
    data = {"name": name, "class": f"predict_{name}:Predictor"}
    if path is not None:
        data["route"] = {"path": path}
    return data


@pytest.mark.parametrize("gpus", [0, 0.25, 0.5, 1, 1.0, 2, 2.0, 8])
def test_valid_gpus(gpus):
    assert ResourcesConfig(gpus=gpus).gpus == gpus


@pytest.mark.parametrize("gpus", [-1, -0.5, 1.5, 2.25, float("inf")])
def test_gpus_must_be_a_fraction_or_a_positive_integer(gpus):
    message = (
        "gpus must be a fraction in (0, 1] or a positive integer (0 for no GPU), "
        f"got {float(gpus)}"
    )

    with pytest.raises(ValidationError, match=re.escape(message)):
        ResourcesConfig(gpus=gpus)


@pytest.mark.parametrize("field", ["gpus", "gpu_memory", "gpu_compute"])
@pytest.mark.parametrize("value", [True, False])
def test_resources_reject_booleans(field, value):
    with pytest.raises(
        ValidationError, match=re.escape(f"{field} must be a number, got {value}")
    ):
        ResourcesConfig(**{field: value})


@pytest.mark.parametrize("gpu_memory", [None, 0.01, 0.5, 1])
def test_valid_gpu_memory(gpu_memory):
    assert ResourcesConfig(gpu_memory=gpu_memory).gpu_memory == gpu_memory


@pytest.mark.parametrize("gpu_memory", [0, -0.5, 1.5, 5, float("inf")])
def test_gpu_memory_must_be_a_fraction(gpu_memory):
    message = f"gpu_memory must be a fraction in (0, 1], got {float(gpu_memory)}"

    with pytest.raises(ValidationError, match=re.escape(message)):
        ResourcesConfig(gpu_memory=gpu_memory)


def test_gpu_caps_apply_without_a_gpu_request():
    resources = ResourcesConfig(gpus=0, gpu_memory=0.5, gpu_compute=50)

    assert (resources.gpu_memory, resources.gpu_compute) == (0.5, 50)


@pytest.mark.parametrize("gpu_compute", [None, 1, 50, 100])
def test_valid_gpu_compute(gpu_compute):
    assert ResourcesConfig(gpu_compute=gpu_compute).gpu_compute == gpu_compute


@pytest.mark.parametrize("gpu_compute", [0, -10, 101, 1000])
def test_gpu_compute_must_be_a_percentage(gpu_compute):
    message = f"gpu_compute must be a percentage in 1..100, got {gpu_compute}"

    with pytest.raises(ValidationError, match=re.escape(message)):
        ResourcesConfig(gpu_compute=gpu_compute)


def test_gpu_compute_must_be_an_integer():
    with pytest.raises(ValidationError, match="gpu_compute"):
        ResourcesConfig(gpu_compute=50.5)


def test_invalid_resources_fail_the_whole_config():
    sdxl = {**predictor("sdxl"), "resources": {"gpus": 1.5}}

    with pytest.raises(ValidationError, match=r"predictors\.0\.resources\.gpus"):
        make_config(sdxl)


def test_predictor_names_must_be_unique():
    message = "predictor names must be unique, 'sdxl' is declared more than once"

    with pytest.raises(ValidationError, match=re.escape(message)):
        make_config(predictor("sdxl"), predictor("clip"), predictor("sdxl"))


def test_route_paths_must_be_unique():
    message = (
        "route paths must be unique, '/v1/predict' is declared by predictors "
        "'sdxl' and 'clip'"
    )

    with pytest.raises(ValidationError, match=re.escape(message)):
        make_config(predictor("sdxl", "/v1/predict"), predictor("clip", "/v1/predict"))


@pytest.mark.parametrize("other", ["/v1/predict/", "/v1/predict//"])
def test_route_paths_ignore_a_trailing_slash(other):
    message = (
        "route paths must be unique, '/v1/predict' is declared by predictors "
        "'sdxl' and 'clip'"
    )

    with pytest.raises(ValidationError, match=re.escape(message)):
        make_config(predictor("sdxl", "/v1/predict"), predictor("clip", other))


def test_root_route_path_is_kept():
    with pytest.raises(ValidationError, match="'/' is declared by"):
        make_config(predictor("sdxl", "/"), predictor("clip", "/"))


def test_unique_names_and_paths_are_valid():
    config = make_config(
        predictor("sdxl", "/v1/sdxl"), predictor("clip", "/v1/clip"), predictor("vae")
    )

    assert config.get_predictor_names == ["sdxl", "clip", "vae"]


def test_predictors_without_a_route_do_not_collide():
    config = make_config(predictor("sdxl"), predictor("clip"))

    assert config.get_predictor_names == ["sdxl", "clip"]


def test_start_timeout_defaults_to_no_limit():
    [config] = make_config(predictor("sdxl")).predictors

    assert config.get_start_timeout is None


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_start_timeout_must_be_a_positive_number_of_seconds(value):
    with pytest.raises(ValidationError):
        make_config({**predictor("sdxl"), "start_timeout": value})


@pytest.mark.parametrize("gpus", [0.1, 0.5, 0.9999])
def test_isolation_mig(gpus):
    resources = ResourcesConfig(gpus=gpus, gpu_memory=0.5, isolation="mig")

    assert (resources.isolation, resources.gpus) == ("mig", gpus)


def test_isolation_defaults_to_none():
    assert ResourcesConfig().isolation is None


# 1 too: a MIG instance is always smaller than its GPU, so it would never fit.
@pytest.mark.parametrize("gpus", [0, 1, 2])
def test_isolation_mig_needs_a_share_of_one_gpu(gpus):
    with pytest.raises(ValidationError, match=r"gpus must be its share of the GPU"):
        ResourcesConfig(gpus=gpus, isolation="mig")


def test_isolation_mig_rejects_a_compute_share():
    with pytest.raises(ValidationError, match="gpu_compute cannot be used"):
        ResourcesConfig(gpus=0.5, gpu_compute=50, isolation="mig")


@pytest.mark.parametrize("isolation", ["MIG", "mps", ""])
def test_unknown_isolation(isolation):
    with pytest.raises(ValidationError, match="isolation"):
        ResourcesConfig(gpus=0.5, isolation=isolation)
