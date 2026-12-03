import asyncio
import json
from typing import Any, Dict, Iterable, Iterator, List, Optional, TextIO

import click
from pydantic import ValidationError
from pydantic_core import to_jsonable_python

from cogito.core.exceptions import BadRequestError, NoSetupMethodError
from cogito.core.utils import (
    batch_item_inputs,
    batch_item_model,
    batch_item_responses,
    run_predict_batch,
)
from cogito.lib.prediction import Predict


@click.command()
@click.option(
    "--input",
    "input_path",
    type=click.Path(exists=True, dir_okay=False),
    required=True,
    help="JSONL file with one prediction payload (a JSON object) per line",
)
@click.option(
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, writable=True),
    required=True,
    help="JSONL file to write, with one result per input line, in the same order",
)
@click.option(
    "--predictor",
    type=str,
    default=None,
    help="The name of the predictor to run, when the config declares several",
)
@click.option(
    "--batch-size",
    type=click.IntRange(min=1),
    default=8,
    show_default=True,
    help="Number of input lines passed to each predict_batch call",
)
@click.option(
    "--concurrency",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="Maximum number of batches predicted at the same time",
)
@click.pass_obj
def batch(
    ctx: click.Context,
    input_path: str,
    output_path: str,
    predictor: Optional[str],
    batch_size: int,
    concurrency: int,
) -> None:
    """
    Run a predictor offline over a JSONL file, writing one JSONL result per input line.

    The predictor is set up once. Its predict_batch is called once per batch of
    --batch-size lines, or, without a predict_batch override, predict once per
    line. Each output line is {"status": "ok", "result": ...} or
    {"status": "error", "kind": ..., "error": {...}}, in the order of the input;
    a line that is not valid JSON or not a valid payload gets its own error
    line and the job goes on. Empty lines are skipped.

    Example: cogito-cli batch --input in.jsonl --output out.jsonl --batch-size 16
    """

    try:
        config_path = ctx.get("config_path")
        predict_sdk = Predict(config_path, predictor=predictor)
        item_model = batch_item_model(predict_sdk.predictor_instance)
    except Exception as e:
        click.echo(f"Error initializing the predictor: {e}", err=True, color=True)
        exit(1)

    try:
        predict_sdk.setup()
    except NoSetupMethodError as e:
        click.echo(f"Warning: {e}", err=True, color=True)
    except Exception as e:
        click.echo(f"Error setting up the predictor: {e}", err=True, color=True)
        exit(1)

    try:
        with (
            open(input_path, encoding="utf-8") as source,
            open(output_path, "w", encoding="utf-8") as sink,
        ):
            asyncio.run(
                _run(
                    predict_sdk,
                    item_model,
                    _batches(source, batch_size),
                    sink,
                    concurrency,
                )
            )
    except Exception as e:
        click.echo(f"Error: {e}", err=True, color=True)
        exit(1)


def _batches(lines: Iterable[str], batch_size: int) -> Iterator[List[str]]:
    """The non-empty lines of a stream, read lazily, in lists of batch_size."""
    batch: List[str] = []
    for line in lines:
        if not line.strip():
            continue
        batch.append(line)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


async def _run(
    predict_sdk: Predict,
    item_model: Optional[type],
    batches: Iterator[List[str]],
    sink: TextIO,
    concurrency: int,
) -> None:
    """Predict the batches, at most concurrency at a time, writing them in order.

    A slot is freed as soon as its batch is predicted, so a slow batch does not
    hold back the others; the batches predicted ahead of it wait in a buffer,
    by index, until the ones before them are written.
    """
    slots = asyncio.Semaphore(concurrency)
    predicted: Dict[int, List[str]] = {}
    next_to_write = 0

    def write_ready() -> None:
        nonlocal next_to_write
        while next_to_write in predicted:
            for line in predicted.pop(next_to_write):
                sink.write(line + "\n")
            next_to_write += 1

    async def predict_one(index: int, lines: List[str]) -> None:
        try:
            predicted[index] = await _predict_lines(predict_sdk, item_model, lines)
        finally:
            slots.release()
        write_ready()

    tasks = []
    for index, lines in enumerate(batches):
        await slots.acquire()
        tasks.append(asyncio.create_task(predict_one(index, lines)))
    await asyncio.gather(*tasks)


async def _predict_lines(
    predict_sdk: Predict, item_model: Optional[type], lines: List[str]
) -> List[str]:
    """One output line per input line: its result or its error, never raising."""
    results: List[Any] = []
    positions: List[int] = []
    items: List[Any] = []
    for line in lines:
        item = _parse_line(predict_sdk, item_model, line)
        results.append(item)
        if not isinstance(item, Exception):
            positions.append(len(results) - 1)
            items.append(item)

    if items:
        try:
            predictions = await run_predict_batch(predict_sdk.predictor_instance, items)
        except Exception as e:
            # The whole batch failed: every item of it gets that error.
            predictions = [e] * len(items)
        for position, prediction in zip(positions, predictions):
            results[position] = prediction

    name = type(predict_sdk.predictor_instance).__name__
    return [
        _dump(response) for response in batch_item_responses(results, predictor=name)
    ]


def _parse_line(predict_sdk: Predict, item_model: Optional[type], line: str) -> Any:
    """The item of one input line, as the in-process batched handler builds it.

    The payload is validated with predict's request model and, with a
    predict_batch override, built into its item from that model's dump. An
    invalid line is returned as a BadRequestError.
    """
    try:
        payload = json.loads(line)
    except json.JSONDecodeError as e:
        return BadRequestError(f"Invalid JSON: {e}")
    if not isinstance(payload, dict):
        return BadRequestError("Each input line must be a JSON object")
    try:
        validated = predict_sdk.input_model_class(**payload)
        if item_model is None:
            return validated
        return item_model(**batch_item_inputs(item_model, validated.model_dump()))
    except ValidationError as e:
        return BadRequestError(f"Invalid payload: {e}")


def _dump(response: Dict[str, Any]) -> str:
    try:
        return json.dumps(to_jsonable_python(response))
    except Exception as e:
        return _dump(
            batch_item_responses(
                [ValueError(f"Unable to serialise the prediction result: {e}")]
            )[0]
        )
