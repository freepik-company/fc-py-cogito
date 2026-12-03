"""
A worker with max_batch_size runs its requests through a Batcher: one IPC message
per request, one predict_batch call per batch, one response per request.
"""

import asyncio
import json
import textwrap

import pytest

from cogito.core.exceptions import (
    BadRequestError,
    PredictorOutOfMemoryError,
    WorkerPredictionError,
    WorkerTimeoutError,
    WorkerUnavailableError,
)
from cogito.core.exceptioin_handlers import (
    worker_timeout_exception_handler,
    worker_unavailable_exception_handler,
)
from cogito.core.worker import PREDICT_MESSAGE, WorkerSpec, spawn_worker

BATCH_PREDICTORS = {
    "cogito_batching_predictor": """
        import itertools
        import time
        from typing import List

        from pydantic import BaseModel

        from cogito import BasePredictor
        from cogito.core.exceptions import (
            BadRequestError,
            WorkerTimeoutError,
            WorkerUnavailableError,
        )

        calls = itertools.count(1)


        class Item(BaseModel):
            value: int
            delay: float = 0.0


        class Predictor(BasePredictor):
            def setup(self):
                pass

            def predict(self, value: int, delay: float = 0.0) -> dict:
                return {"value": value}

            def predict_batch(self, items: List[Item]) -> List[dict]:
                call = next(calls)
                time.sleep(max(item.delay for item in items))
                values = [item.value for item in items]
                if -3 in values:
                    raise ValueError(f"secret input {values}")
                if -4 in values:
                    raise RuntimeError("CUDA error: out of memory")
                if -5 in values:
                    raise WorkerTimeoutError("upstream", 2.5)
                if -6 in values:
                    raise WorkerUnavailableError("upstream", "upstream is down")
                results = []
                for value in values:
                    if value == -1:
                        results.append(BadRequestError("value must not be -1"))
                    elif value == -2:
                        results.append(RuntimeError("item exploded"))
                    else:
                        results.append(
                            {"value": value, "call": call, "batch": len(values)}
                        )
                return results
    """,
    "cogito_batching_loop_predictor": """
        import asyncio


        class Predictor:
            def setup(self):
                pass

            async def predict(self, value: int) -> int:
                await asyncio.sleep(0)
                return value * 2
    """,
}


@pytest.fixture
def batch_predictors_path(tmp_path, monkeypatch):
    # Spawned workers inherit the parent's sys.path, so they can import them.
    for module, source in BATCH_PREDICTORS.items():
        (tmp_path / f"{module}.py").write_text(textwrap.dedent(source))
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


@pytest.fixture
def workers():
    started = []
    yield started
    for worker in started:
        worker.stop(timeout=5.0)


def start(workers, module, **spec_args):
    worker = spawn_worker(
        WorkerSpec(name="batched", class_path=f"{module}:Predictor", **spec_args),
        start_timeout=60.0,
    )
    workers.append(worker)
    return worker


def count_predict_messages(worker):
    sent = []
    send = worker._send

    def counting_send(message):
        if isinstance(message, dict) and message.get("type") == PREDICT_MESSAGE:
            sent.append(message["id"])
        send(message)

    worker._send = counting_send
    return sent


def predict_all(worker, inputs, timeout=30.0):
    async def run():
        return await asyncio.gather(
            *(worker.predict(item, timeout=timeout) for item in inputs),
            return_exceptions=True,
        )

    return asyncio.run(run())


def test_concurrent_requests_share_one_predict_batch_call(
    batch_predictors_path, workers
):
    worker = start(
        workers, "cogito_batching_predictor", max_batch_size=5, max_wait_ms=60000
    )
    sent = count_predict_messages(worker)

    results = predict_all(worker, [{"value": value} for value in range(5)])

    assert len(sent) == 5
    assert [result["value"] for result in results] == list(range(5))
    assert {(result["call"], result["batch"]) for result in results} == {(1, 5)}


def test_a_batch_holds_at_most_max_batch_size_requests(batch_predictors_path, workers):
    worker = start(
        workers, "cogito_batching_predictor", max_batch_size=2, max_wait_ms=50
    )

    results = predict_all(worker, [{"value": value} for value in range(5)])

    assert [result["value"] for result in results] == list(range(5))
    assert max(result["batch"] for result in results) <= 2
    assert len({result["call"] for result in results}) >= 3


def test_an_item_error_fails_its_own_request_only(batch_predictors_path, workers):
    worker = start(
        workers, "cogito_batching_predictor", max_batch_size=3, max_wait_ms=60000
    )

    rejected, failed, served = predict_all(
        worker, [{"value": -1}, {"value": -2}, {"value": 7}]
    )

    assert isinstance(rejected, BadRequestError)
    assert rejected.message == "value must not be -1"
    assert type(failed) is WorkerPredictionError
    assert failed.message == "item exploded"
    assert "RuntimeError: item exploded" in failed.traceback
    assert (served["value"], served["batch"]) == (7, 3)


def test_a_failed_batch_does_not_leak_another_request_input(
    batch_predictors_path, workers
):
    worker = start(
        workers, "cogito_batching_predictor", max_batch_size=2, max_wait_ms=60000
    )

    errors = predict_all(worker, [{"value": -3}, {"value": 5}])

    for error in errors:
        assert type(error) is WorkerPredictionError
        assert error.message == (
            "The batch of this request failed: predict_batch raised ValueError "
            "for the whole batch"
        )
        assert not error.traceback
        assert "secret" not in str(error)
    # The next batch runs as usual.
    assert predict_all(worker, [{"value": 1}, {"value": 2}])[0]["value"] == 1


def test_out_of_memory_fails_the_batch_with_its_own_error(
    batch_predictors_path, workers
):
    worker = start(
        workers,
        "cogito_batching_predictor",
        max_batch_size=2,
        max_wait_ms=60000,
        gpu_memory_limit=1024**3,
    )

    errors = predict_all(worker, [{"value": -4}, {"value": 5}])

    for error in errors:
        assert isinstance(error, PredictorOutOfMemoryError)
        assert error.gpu_memory_limit == 1024**3
        assert "out of memory" in error.message
    assert worker.is_alive()


def test_without_predict_batch_the_batch_loops_over_predict(
    batch_predictors_path, workers
):
    worker = start(
        workers, "cogito_batching_loop_predictor", max_batch_size=3, max_wait_ms=60000
    )

    results = predict_all(worker, [{"value": value} for value in range(3)])

    assert results == [0, 2, 4]


def test_a_request_abandoned_while_queued_takes_no_slot_in_the_batch(
    batch_predictors_path, workers
):
    worker = start(
        workers, "cogito_batching_predictor", max_batch_size=5, max_wait_ms=1000
    )

    async def run():
        with pytest.raises(WorkerTimeoutError):
            await worker.predict({"value": 1}, timeout=0.1)
        return await worker.predict({"value": 2}, timeout=30.0)

    result = asyncio.run(run())

    # Same batch window as the abandoned request, which is skipped.
    assert (result["value"], result["batch"]) == (2, 1)


def test_stop_dispatches_the_queued_requests_first(batch_predictors_path, workers):
    worker = start(
        workers, "cogito_batching_predictor", max_batch_size=5, max_wait_ms=60000
    )
    sent = count_predict_messages(worker)

    async def run():
        requests = [
            asyncio.ensure_future(worker.predict({"value": value}, timeout=30.0))
            for value in range(3)
        ]
        while len(sent) < 3:
            await asyncio.sleep(0.01)
        # Without the stop they would wait the whole minute for two more.
        await asyncio.to_thread(worker.stop, 30.0)
        return await asyncio.gather(*requests)

    results = asyncio.run(run())

    assert [(result["value"], result["batch"]) for result in results] == [
        (0, 3),
        (1, 3),
        (2, 3),
    ]


@pytest.mark.parametrize(
    "fields, error",
    [
        ({"max_batch_size": 2}, "go together"),
        ({"max_wait_ms": 2}, "go together"),
        ({"max_batch_size": 0, "max_wait_ms": 2}, "max_batch_size must be at least 1"),
        ({"max_batch_size": 2, "max_wait_ms": -1}, "max_wait_ms must not be negative"),
    ],
)
def test_worker_spec_rejects_invalid_batching(fields, error):
    with pytest.raises(ValueError, match=error):
        WorkerSpec(name="batched", class_path="m:P", **fields)


def test_a_timeout_that_fails_the_batch_reaches_each_request_as_504(
    batch_predictors_path, workers
):
    worker = start(
        workers, "cogito_batching_predictor", max_batch_size=2, max_wait_ms=60000
    )

    errors = predict_all(worker, [{"value": -5}, {"value": 5}])

    for error in errors:
        assert type(error) is WorkerTimeoutError
        assert (error.predictor, error.timeout) == ("upstream", 2.5)
        response = asyncio.run(worker_timeout_exception_handler(None, error))
        assert response.status_code == 504
        assert json.loads(response.body) == {
            "detail": "Predictor upstream did not respond within 2.5s"
        }
    assert worker.is_alive()


def test_an_unavailable_worker_that_fails_the_batch_reaches_each_request_as_503(
    batch_predictors_path, workers
):
    worker = start(
        workers, "cogito_batching_predictor", max_batch_size=2, max_wait_ms=60000
    )

    errors = predict_all(worker, [{"value": -6}, {"value": 5}])

    for error in errors:
        assert type(error) is WorkerUnavailableError
        assert (error.predictor, error.detail) == ("upstream", "upstream is down")
        response = asyncio.run(worker_unavailable_exception_handler(None, error))
        assert response.status_code == 503
        assert json.loads(response.body) == {
            "detail": "Worker for predictor upstream is unavailable: upstream is down"
        }
    assert worker.is_alive()
