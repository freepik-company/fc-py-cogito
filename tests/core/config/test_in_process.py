import pytest
import yaml

from cogito.core.config.file import ConfigFile
from cogito.core.config.v0.base import CogitoConfig as CogitoConfigV0
from cogito.core.config.v1.base import CogitoConfig as CogitoConfigV1
from cogito.core.config.v2 import CogitoConfig

V2_SINGLE = """
server:
  name: Single
  description: One predictor
  fastapi: {host: 0.0.0.0, port: 8000}
  threads: 1
predictors:
  - name: sdxl
    class: predict_sdxl:Predictor
    route:
      name: Generate
      description: Generate an image
      path: /v1/sdxl
      tags: [generate]
    threads: 3
"""


def load_v2(**resources) -> CogitoConfig:
    data = yaml.safe_load(V2_SINGLE)
    if resources:
        data["predictors"][0]["resources"] = resources
    return CogitoConfig(**data)


def test_v0_and_v1_always_run_in_process():
    assert CogitoConfigV0.default().runs_in_process is True
    assert CogitoConfigV1.default().runs_in_process is True
    assert ConfigFile.default().cogito.runs_in_process is True


def test_v2_single_predictor_without_gpu_resources_runs_in_process():
    assert load_v2().runs_in_process is True
    assert load_v2(gpus=0).runs_in_process is True
    assert CogitoConfig.default().runs_in_process is True


@pytest.mark.parametrize(
    "resources",
    [{"gpus": 1}, {"gpus": 0.5}, {"gpu_memory": 0.5}, {"gpu_compute": 50}],
)
def test_v2_single_predictor_with_gpu_resources_needs_a_worker(resources):
    assert load_v2(**resources).runs_in_process is False


def test_v2_with_several_predictors_needs_workers():
    data = yaml.safe_load(V2_SINGLE)
    data["predictors"].append({"name": "clip", "class": "predict_clip:Predictor"})

    assert CogitoConfig(**data).runs_in_process is False


def test_v2_single_predictor_serves_its_route_and_threads():
    config = load_v2()

    assert config.get_predictor == "predict_sdxl:Predictor"
    assert config.get_route_path == "/v1/sdxl"
    assert config.get_route_name == "Generate"
    assert config.get_route_description == "Generate an image"
    assert config.get_route_tags == ["generate"]
    assert config.get_server_threads == 3


def test_v2_single_predictor_without_route_serves_the_default_one():
    data = yaml.safe_load(V2_SINGLE)
    del data["predictors"][0]["route"]

    config = CogitoConfig(**data)

    assert config.get_route_path == "/v1/predict"
    assert config.get_route_name == "Predict"


def test_v2_single_predictor_without_route_keeps_server_route():
    data = yaml.safe_load(V2_SINGLE)
    del data["predictors"][0]["route"]
    data["server"]["route"] = {"name": "Legacy", "path": "/v1/generate"}

    config = CogitoConfig(**data)

    assert config.get_route_path == "/v1/generate"
    assert config.get_route_name == "Legacy"


def test_v2_single_predictor_without_threads_keeps_server_threads():
    data = yaml.safe_load(V2_SINGLE)
    data["server"]["threads"] = 4
    del data["predictors"][0]["threads"]

    assert CogitoConfig(**data).get_server_threads == 4
