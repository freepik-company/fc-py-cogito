import pytest
from unittest.mock import patch, MagicMock

from cogito.lib.prediction import Predict
from cogito.core.config.v2 import CogitoConfig
from cogito.core.exceptions import (
    ConfigFileNotFoundError,
    PredictorSelectionError,
    WorkerModeRequiredError,
)


class MockPredictor:
    def __init__(self):
        # Create a synchronous function instead of AsyncMock to avoid creating coroutines that need to be awaited
        self.setup = MagicMock()

    def predict(self, input_data):
        return {"prediction": "test_prediction", "probability": 0.95}


@pytest.fixture
def mock_config_file():
    config_mock = MagicMock()
    config_mock.cogito.get_predictor = "test_predictor"
    return config_mock


@pytest.fixture
def test_payload():
    return {"text": "sample text for prediction"}


@patch("cogito.lib.prediction.build_config_file")
@patch("cogito.lib.prediction.instance_class")
@patch("cogito.lib.prediction.create_request_model")
@patch("cogito.lib.prediction.get_predictor_handler_return_type")
@patch("cogito.lib.prediction.wrap_handler")
def test_run_successful(
    mock_wrap_handler,
    mock_get_return_type,
    mock_create_request,
    mock_instance_class,
    mock_build_config_file,
    mock_config_file,
    test_payload,
):
    # Setup mocks
    mock_build_config_file.return_value = mock_config_file

    predictor_instance = MockPredictor()
    mock_instance_class.return_value = predictor_instance

    input_model_class = MagicMock()
    input_model = MagicMock()
    mock_create_request.return_value = (None, input_model_class)
    input_model_class.return_value = input_model

    response_model = MagicMock()
    mock_get_return_type.return_value = response_model

    handler_mock = MagicMock()
    expected_response = {"prediction": "test_prediction", "probability": 0.95}
    handler_mock.return_value = expected_response
    mock_wrap_handler.return_value = handler_mock

    # Call the function
    config_path = "/path/to/cogito.yaml"
    predictor = Predict(config_path)
    result = predictor.run(test_payload)

    # Assertions
    mock_build_config_file.assert_called_once_with(config_path)
    mock_instance_class.assert_called_once_with(mock_config_file.cogito.get_predictor)
    mock_create_request.assert_called_once()
    mock_get_return_type.assert_called_once_with(predictor_instance)
    mock_wrap_handler.assert_called_once()
    handler_mock.assert_called_once_with(input_model)

    # Verify the returned result matches the expected response
    assert result == expected_response


@patch("cogito.lib.prediction.build_config_file")
def test_run_config_not_found(mock_build_config_file, test_payload):
    # Setup mock to raise the exception
    mock_build_config_file.side_effect = ConfigFileNotFoundError(
        file_path="/path/to/nonexistent/cogito.yaml"
    )

    # Call the function and check for raised exception
    with pytest.raises(ConfigFileNotFoundError):
        predictor = Predict("/path/to/nonexistent/cogito.yaml")


@patch("cogito.lib.prediction.build_config_file")
@patch("cogito.lib.prediction.instance_class")
def test_run_general_exception(
    mock_instance_class,
    mock_build_config_file,
    mock_config_file,
    test_payload,
):
    # Setup mocks
    mock_build_config_file.return_value = mock_config_file

    # Create a regular exception instead of a mock that creates a coroutine
    class TestException(Exception):
        pass

    # Raise the exception immediately when instance_class is called
    mock_instance_class.side_effect = TestException("Test exception")

    # Call the function and check for raised exception
    with pytest.raises(TestException) as excinfo:
        predictor = Predict("/path/to/cogito.yaml")

    assert "Test exception" in str(excinfo.value)


def v2_config(*predictors):
    config = MagicMock()
    config.cogito = CogitoConfig(
        server=CogitoConfig.default().server,
        predictors=list(predictors),
    )
    return config


SDXL = {"name": "sdxl", "class": "predict_sdxl:Predictor"}
CLIP = {"name": "clip", "class": "predict_clip:Predictor"}


@pytest.mark.parametrize(
    "predictors, name, expected",
    [
        ([SDXL], None, "predict_sdxl:Predictor"),
        ([SDXL], "sdxl", "predict_sdxl:Predictor"),
        ([SDXL, CLIP], "clip", "predict_clip:Predictor"),
        ([SDXL, CLIP], "sdxl", "predict_sdxl:Predictor"),
    ],
)
@patch("cogito.lib.prediction.build_config_file")
@patch("cogito.lib.prediction.instance_class")
@patch("cogito.lib.prediction.create_request_model", return_value=(None, None))
@patch("cogito.lib.prediction.get_predictor_handler_return_type")
def test_predict_runs_the_selected_predictor(
    _return_type,
    _request_model,
    mock_instance_class,
    mock_build_config_file,
    predictors,
    name,
    expected,
):
    mock_build_config_file.return_value = v2_config(*predictors)

    predict = Predict("/path/to/cogito.yaml", predictor=name)

    assert predict.predictor_path == expected
    mock_instance_class.assert_called_once_with(expected)


@pytest.mark.parametrize(
    "predictors, name, message",
    [
        ([SDXL, CLIP], None, "declares 2 predictors, choose one with --predictor"),
        ([SDXL, CLIP], "flux", "Unknown predictor 'flux', available: ['sdxl', 'clip']"),
        ([SDXL], "clip", "Unknown predictor 'clip', available: ['sdxl']"),
    ],
)
@patch("cogito.lib.prediction.build_config_file")
@patch("cogito.lib.prediction.instance_class")
def test_predict_refuses_a_predictor_it_cannot_select(
    mock_instance_class, mock_build_config_file, predictors, name, message
):
    mock_build_config_file.return_value = v2_config(*predictors)

    with pytest.raises(PredictorSelectionError) as excinfo:
        Predict("/path/to/cogito.yaml", predictor=name)

    assert message in str(excinfo.value)
    assert not str(excinfo.value).startswith('"')
    mock_instance_class.assert_not_called()


def test_predict_lists_the_names_when_several_predictors_are_declared():
    with patch(
        "cogito.lib.prediction.build_config_file",
        return_value=v2_config(SDXL, CLIP),
    ):
        with pytest.raises(PredictorSelectionError, match="sdxl, clip"):
            Predict("/path/to/cogito.yaml")


@patch("cogito.lib.prediction.build_config_file")
@patch("cogito.lib.prediction.instance_class")
def test_predict_refuses_a_name_on_a_config_without_named_predictors(
    mock_instance_class, mock_build_config_file, mock_config_file
):
    mock_build_config_file.return_value = mock_config_file

    with pytest.raises(PredictorSelectionError, match="config_version 2"):
        Predict("/path/to/cogito.yaml", predictor="sdxl")

    mock_instance_class.assert_not_called()


@pytest.mark.parametrize(
    "resources",
    [{"gpus": 1}, {"gpus": 0.5}, {"gpu_memory": 0.5}, {"gpu_compute": 50}],
)
@pytest.mark.parametrize("name", [None, "sdxl"])
@patch("cogito.lib.prediction.build_config_file")
@patch("cogito.lib.prediction.instance_class")
def test_predict_refuses_a_selected_predictor_that_needs_worker_mode(
    mock_instance_class, mock_build_config_file, name, resources
):
    predictors = [{**SDXL, "resources": resources}]
    if name is not None:
        predictors.append(CLIP)
    mock_build_config_file.return_value = v2_config(*predictors)

    with pytest.raises(WorkerModeRequiredError, match="'sdxl'"):
        Predict("/path/to/cogito.yaml", predictor=name)

    mock_instance_class.assert_not_called()


@patch("cogito.lib.prediction.build_config_file")
@patch("cogito.lib.prediction.instance_class")
@patch("cogito.lib.prediction.create_request_model", return_value=(None, None))
@patch("cogito.lib.prediction.get_predictor_handler_return_type")
def test_predict_runs_a_predictor_without_gpu_next_to_gpu_ones(
    _return_type, _request_model, mock_instance_class, mock_build_config_file
):
    mock_build_config_file.return_value = v2_config(
        {**SDXL, "resources": {"gpus": 1}}, CLIP
    )

    Predict("/path/to/cogito.yaml", predictor="clip")

    mock_instance_class.assert_called_once_with("predict_clip:Predictor")


@pytest.mark.parametrize(
    "predictor, start",
    [(None, "This configuration needs worker mode"), ("sdxl", "Predictor 'sdxl'")],
)
def test_worker_mode_required_error_names_the_predictor_when_given(predictor, start):
    assert str(WorkerModeRequiredError(predictor)).startswith(start)
    assert str(WorkerModeRequiredError()).startswith(
        "This configuration needs worker mode"
    )
