import json
import sys
import textwrap

import pytest
from click.testing import CliRunner

from cogito.cli import cli

CONFIG = """
config_version: 2
cogito:
  server:
    name: Batch
    description: Toy predictors
    version: 0.1.0
    fastapi: {host: 0.0.0.0, port: 8000}
  trainer: ""
  predictors:
{predictors}
"""

# Records its setups, the size of each predict_batch call and the order in
# which its items finish, in module globals the tests read back.
BATCH_PREDICTOR = """
    import asyncio
    from typing import List

    from pydantic import BaseModel

    SETUPS = []
    BATCH_SIZES = []
    FINISHED = []


    class Item(BaseModel):
        text: str


    class Result(BaseModel):
        text: str


    class Predictor:
        def setup(self):
            SETUPS.append(1)

        def predict(self, text: str) -> Result:
            return Result(text=text.upper())

        async def predict_batch(self, inputs: List[Item]) -> List[Result]:
            BATCH_SIZES.append(len(inputs))
            if any(item.text == "slow" for item in inputs):
                await asyncio.sleep(0.3)
            FINISHED.extend(item.text for item in inputs)
            return [Result(text=item.text.upper()) for item in inputs]
"""

LOOP_PREDICTOR = """
    from pydantic import BaseModel


    class Result(BaseModel):
        text: str


    class Predictor:
        def setup(self):
            pass

        def predict(self, text: str) -> Result:
            if text == "boom":
                raise ValueError("boom")
            return Result(text=text.lower())
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Write toy predictor modules and a config naming them; return a factory."""
    # build_config_file puts the config's directory on sys.path; undo it.
    monkeypatch.setattr(sys, "path", list(sys.path))

    def make(**modules):
        predictors = []
        for name, source in modules.items():
            module = f"cogito_batch_cli_{name}"
            (tmp_path / f"{module}.py").write_text(textwrap.dedent(source))
            monkeypatch.delitem(sys.modules, module, raising=False)
            predictors.append(f"    - name: {name}\n      class: {module}:Predictor")
        config = tmp_path / "cogito.yaml"
        config.write_text(CONFIG.replace("{predictors}", "\n".join(predictors)))
        return str(config)

    return make


def run_batch(config, tmp_path, lines, *args):
    input_path = tmp_path / "in.jsonl"
    output_path = tmp_path / "out.jsonl"
    input_path.write_text("".join(line + "\n" for line in lines))
    result = CliRunner().invoke(
        cli,
        [
            "-c",
            config,
            "batch",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            *args,
        ],
        obj={},
    )
    output = (
        [json.loads(line) for line in output_path.read_text().splitlines()]
        if output_path.exists()
        else None
    )
    return result, output


def payloads(*texts):
    return [json.dumps({"text": text}) for text in texts]


class TestBatchCommand:
    def test_help_documents_every_option(self):
        result = CliRunner().invoke(cli, ["batch", "--help"], obj={})

        assert result.exit_code == 0
        for option in (
            "--input",
            "--output",
            "--predictor",
            "--batch-size",
            "--concurrency",
        ):
            assert option in result.output

    def test_runs_setup_once_and_predict_batch_per_batch(self, project, tmp_path):
        config = project(batch=BATCH_PREDICTOR)

        result, output = run_batch(
            config, tmp_path, payloads("a", "b", "c", "d", "e"), "--batch-size", "2"
        )

        assert result.exit_code == 0, result.output
        assert output == [
            {"status": "ok", "result": {"text": text}}
            for text in ("A", "B", "C", "D", "E")
        ]
        module = sys.modules["cogito_batch_cli_batch"]
        assert module.SETUPS == [1]
        assert module.BATCH_SIZES == [2, 2, 1]

    def test_without_predict_batch_loops_over_predict(self, project, tmp_path):
        config = project(loop=LOOP_PREDICTOR)

        result, output = run_batch(
            config, tmp_path, payloads("A", "boom", "C"), "--batch-size", "3"
        )

        assert result.exit_code == 0, result.output
        assert output[0] == {"status": "ok", "result": {"text": "a"}}
        assert output[1]["status"] == "error"
        assert output[1]["kind"] == "internal"
        assert output[1]["error"]["message"] == "boom"
        assert output[2] == {"status": "ok", "result": {"text": "c"}}

    def test_a_slow_batch_does_not_hold_back_the_others(self, project, tmp_path):
        config = project(batch=BATCH_PREDICTOR)

        result, output = run_batch(
            config,
            tmp_path,
            payloads("slow", "a", "b", "c"),
            "--batch-size",
            "1",
            "--concurrency",
            "2",
        )

        assert result.exit_code == 0, result.output
        # Fixed windows of two batches would finish a, slow, b, c: b would
        # wait for the slow batch.
        assert sys.modules["cogito_batch_cli_batch"].FINISHED == [
            "a",
            "b",
            "c",
            "slow",
        ]
        assert [item["result"]["text"] for item in output] == [
            "SLOW",
            "A",
            "B",
            "C",
        ]

    def test_an_invalid_line_gets_its_own_error(self, project, tmp_path):
        config = project(batch=BATCH_PREDICTOR)
        lines = [
            payloads("a")[0],
            "not json",
            json.dumps({"other": 1}),
            json.dumps(["a"]),
            payloads("e")[0],
        ]

        result, output = run_batch(config, tmp_path, lines, "--batch-size", "5")

        assert result.exit_code == 0, result.output
        assert [item["status"] for item in output] == [
            "ok",
            "error",
            "error",
            "error",
            "ok",
        ]
        assert all(item["kind"] == "bad_request" for item in output[1:4])
        assert sys.modules["cogito_batch_cli_batch"].BATCH_SIZES == [2]

    def test_empty_lines_produce_no_output(self, project, tmp_path):
        config = project(batch=BATCH_PREDICTOR)
        lines = [payloads("a")[0], "", payloads("b")[0], ""]

        result, output = run_batch(config, tmp_path, lines)

        assert result.exit_code == 0, result.output
        assert [item["result"]["text"] for item in output] == ["A", "B"]

    def test_runs_the_selected_predictor(self, project, tmp_path):
        config = project(batch=BATCH_PREDICTOR, loop=LOOP_PREDICTOR)

        result, output = run_batch(
            config, tmp_path, payloads("HeLLo"), "--predictor", "loop"
        )

        assert result.exit_code == 0, result.output
        assert output == [{"status": "ok", "result": {"text": "hello"}}]

    def test_without_predictor_lists_the_names(self, project, tmp_path):
        config = project(batch=BATCH_PREDICTOR, loop=LOOP_PREDICTOR)

        result, output = run_batch(config, tmp_path, payloads("a"))

        assert result.exit_code == 1
        assert "choose one with --predictor" in result.output
        assert "batch, loop" in result.output
        assert output is None
