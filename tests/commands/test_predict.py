import json
import sys
import textwrap
from unittest.mock import patch, MagicMock

import pytest
from click.testing import CliRunner

from cogito.cli import cli
from cogito.commands.predict import predict
from cogito.core.exceptions import ConfigFileNotFoundError


class TestPredictCommand:
    @pytest.fixture
    def cli_runner(self):
        return CliRunner()

    @pytest.fixture
    def mock_context(self):
        ctx = MagicMock()
        ctx.get.return_value = "/path/to/cogito.yaml"
        return ctx

    @patch("cogito.commands.predict.Predict")
    def test_predict_success(self, mock_predict_class, cli_runner, mock_context):
        # Arrange
        mock_predict_instance = MagicMock()
        mock_predict_class.return_value = mock_predict_instance

        mock_result = MagicMock()
        mock_result.model_dump_json = (
            lambda indent: '{"prediction": "test", "probability": 0.95}'
        )
        mock_predict_instance.run.return_value = mock_result

        payload = json.dumps({"text": "sample text for prediction"})

        # Act
        result = cli_runner.invoke(predict, ["--payload", payload], obj=mock_context)

        # Assert
        assert result.exit_code == 0
        mock_predict_class.assert_called_once_with(
            "/path/to/cogito.yaml", predictor=None
        )
        mock_predict_instance.setup.assert_called_once()
        mock_predict_instance.run.assert_called_once_with(
            {"text": "sample text for prediction"}
        )
        assert "prediction" in result.output
        assert "test" in result.output
        assert "0.95" in result.output

    @patch("cogito.commands.predict.Predict")
    def test_predict_passes_the_selected_predictor(
        self, mock_predict_class, cli_runner, mock_context
    ):
        mock_predict_class.return_value.run.return_value.model_dump_json = (
            lambda indent: "{}"
        )

        result = cli_runner.invoke(
            predict, ["--predictor", "clip", "--payload", "{}"], obj=mock_context
        )

        assert result.exit_code == 0
        mock_predict_class.assert_called_once_with(
            "/path/to/cogito.yaml", predictor="clip"
        )

    @patch("cogito.commands.predict.Predict")
    def test_predict_config_not_found(
        self, mock_predict_class, cli_runner, mock_context
    ):
        # Arrange
        mock_predict_class.side_effect = ConfigFileNotFoundError(
            file_path="/path/to/nonexistent/cogito.yaml"
        )
        payload = json.dumps({"text": "sample text for prediction"})

        # Act
        result = cli_runner.invoke(predict, ["--payload", payload], obj=mock_context)

        # Assert
        assert result.exit_code == 1
        assert "Config file not found" in result.output

    @patch("cogito.commands.predict.Predict")
    def test_predict_generic_error(self, mock_predict_class, cli_runner, mock_context):
        # Arrange
        mock_predict_class.side_effect = Exception("Test error")
        payload = json.dumps({"text": "sample text for prediction"})

        # Act
        result = cli_runner.invoke(predict, ["--payload", payload], obj=mock_context)

        # Assert
        assert result.exit_code == 1
        assert "Error initializing the predictor: Test error" in result.output


TWO_PREDICTORS_CONFIG = """
config_version: 2
cogito:
  server:
    name: Two predictors
    description: Two toy predictors
    version: 0.1.0
    fastapi: {host: 0.0.0.0, port: 8000}
  trainer: ""
  predictors:
    - name: upper
      class: cogito_predict_cli_upper:Predictor
    - name: lower
      class: cogito_predict_cli_lower:Predictor
"""

TOY_PREDICTOR = """
    from pydantic import BaseModel


    class Result(BaseModel):
        text: str


    class Predictor:
        def setup(self):
            pass

        def predict(self, text: str) -> Result:
            return Result(text=text.{method}())
"""


class TestPredictCommandWithSeveralPredictors:
    """End to end, without mocks: a v2 config with two toy predictors."""

    @pytest.fixture
    def config_path(self, tmp_path, monkeypatch):
        for method in ("upper", "lower"):
            (tmp_path / f"cogito_predict_cli_{method}.py").write_text(
                textwrap.dedent(TOY_PREDICTOR).replace("{method}", method)
            )
        config = tmp_path / "cogito.yaml"
        config.write_text(TWO_PREDICTORS_CONFIG)
        # build_config_file puts the config's directory on sys.path; undo it,
        # and import the toy modules afresh from this test's files
        monkeypatch.setattr(sys, "path", list(sys.path))
        for method in ("upper", "lower"):
            monkeypatch.delitem(
                sys.modules, f"cogito_predict_cli_{method}", raising=False
            )
        return str(config)

    @pytest.mark.parametrize("name, expected", [("upper", "HELLO"), ("lower", "hello")])
    def test_runs_the_selected_predictor(self, config_path, name, expected):
        result = CliRunner().invoke(
            cli,
            [
                "-c",
                config_path,
                "predict",
                "--predictor",
                name,
                "--payload",
                json.dumps({"text": "HeLLo"}),
            ],
            obj={},
        )

        assert result.exit_code == 0, result.output
        assert json.loads(result.output)["result"]["text"] == expected

    def test_without_predictor_lists_the_names(self, config_path):
        result = CliRunner().invoke(
            cli, ["-c", config_path, "predict", "--payload", "{}"], obj={}
        )

        assert result.exit_code == 1
        assert "choose one with --predictor" in result.output
        assert "upper, lower" in result.output

    def test_an_unknown_predictor_names_the_available_ones(self, config_path):
        result = CliRunner().invoke(
            cli,
            ["-c", config_path, "predict", "--predictor", "flux", "--payload", "{}"],
            obj={},
        )

        assert result.exit_code == 1
        assert "Unknown predictor 'flux', available: ['upper', 'lower']" in (
            result.output
        )
