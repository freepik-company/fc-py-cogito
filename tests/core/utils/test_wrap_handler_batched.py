import asyncio
import functools
import inspect
import json
import threading
import time
from typing import List
from unittest.mock import MagicMock

import pytest
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field

from cogito import BasePredictor
from cogito.api.responses import ResultResponse
from cogito.core.batcher import Batcher
from cogito.core.exceptions import BadRequestError, NoThreadsAvailableError
from cogito.core.utils import run_predict_batch, wrap_handler

TIMEOUT = 5


class Item(BaseModel):
    text: str


class Result(BaseModel):
    length: int


class SyncPredict(BasePredictor):
    def __init__(self):
        self.predict_calls = []

    async def setup(self):
        pass

    def predict(self, text: str) -> Result:
        self.predict_calls.append(text)
        return Result(length=len(text))


class SyncBatch(SyncPredict):
    def __init__(self):
        super().__init__()
        self.batch_calls = []

    def predict_batch(self, inputs: List[Item]) -> List[Result]:
        self.batch_calls.append(inputs)
        return [Result(length=len(item.text) * 10) for item in inputs]


class AsyncBatch(SyncBatch):
    async def predict_batch(self, inputs: List[Item]) -> List[Result]:
        self.batch_calls.append(inputs)
        return [Result(length=len(item.text) * 10) for item in inputs]


class LengthCappedItem(BaseModel):
    text: str = Field(max_length=3)


class FailingPredict(SyncPredict):
    def predict(self, text: str) -> Result:
        raise ValueError(f"cannot predict {text}")


class BadRequestPredict(SyncPredict):
    def predict(self, text: str) -> Result:
        raise BadRequestError(f"bad {text}")


class SlowPredict(SyncPredict):
    def predict(self, text: str) -> Result:
        time.sleep(0.3)
        return Result(length=len(text))


def _config(return_traceback: bool = False):
    config = MagicMock()
    config.get_cogito_param.side_effect = lambda key: {
        "server.return_input_on_response": True,
        "server.return_traceback_on_response": return_traceback,
    }.get(key)
    return config


def _batched(predictor, max_batch_size=4, max_wait_ms=600_000, **kwargs):
    batcher = Batcher(
        functools.partial(run_predict_batch, predictor),
        max_batch_size=max_batch_size,
        max_wait_ms=max_wait_ms,
    )
    handler = wrap_handler(
        f"predict:{type(predictor).__name__}",
        predictor.predict,
        ResultResponse,
        batcher=batcher,
        **kwargs,
    )
    return handler, batcher


def _request(handler, text):
    return handler.__annotations__["input"](text=text)


async def _call_all(handler, texts):
    return await asyncio.wait_for(
        asyncio.gather(*(handler(_request(handler, text)) for text in texts)), TIMEOUT
    )


def test_batched_handler_is_async_and_keeps_the_models():
    handler, _ = _batched(SyncPredict())

    assert inspect.iscoroutinefunction(handler)
    assert set(handler.__annotations__) == {"input", "return"}
    assert handler.__annotations__["input"].__name__ == "SyncPredictRequest"
    assert handler.__annotations__["return"] is ResultResponse


@pytest.mark.parametrize("predictor_class", [SyncBatch, AsyncBatch])
def test_concurrent_requests_are_predicted_in_one_batch(predictor_class):
    predictor = predictor_class()
    handler, _ = _batched(predictor, max_batch_size=3)

    responses = asyncio.run(_call_all(handler, ["a", "bb", "ccc"]))

    assert [r.result.length for r in responses] == [10, 20, 30]
    assert [r.input for r in responses] == [
        {"text": "a"},
        {"text": "bb"},
        {"text": "ccc"},
    ]
    [batch] = predictor.batch_calls
    # The override typed List[Item] gets Items, not the request model of predict.
    assert batch == [Item(text="a"), Item(text="bb"), Item(text="ccc")]
    assert all(type(item) is Item for item in batch)
    assert predictor.predict_calls == []


def test_without_predict_batch_it_falls_back_to_predict():
    predictor = SyncPredict()
    handler, _ = _batched(predictor, max_batch_size=2)

    responses = asyncio.run(_call_all(handler, ["a", "bb"]))

    assert [r.result.length for r in responses] == [1, 2]
    assert predictor.predict_calls == ["a", "bb"]


def test_a_partial_batch_is_dispatched_after_max_wait_ms():
    handler, _ = _batched(SyncBatch(), max_batch_size=8, max_wait_ms=10)

    [response] = asyncio.run(_call_all(handler, ["abc"]))

    assert response.result.length == 30
    assert response.inference_time_seconds >= 0


def test_a_sync_predictor_does_not_block_the_event_loop():
    handler, _ = _batched(SlowPredict(), max_batch_size=1, max_wait_ms=0)

    async def main():
        ticks = 0

        async def tick():
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0.01)

        ticker = asyncio.ensure_future(tick())
        await _call_all(handler, ["a"])
        ticker.cancel()
        return ticks

    # predict sleeps 0.3s in a worker thread while the loop keeps ticking.
    assert asyncio.run(main()) > 5


def test_a_sync_predictor_runs_in_a_worker_thread():
    threads = []

    class ThreadRecording(SyncPredict):
        def predict(self, text: str) -> Result:
            threads.append(threading.get_ident())
            return Result(length=len(text))

    handler, _ = _batched(ThreadRecording(), max_batch_size=1, max_wait_ms=0)

    async def main():
        await _call_all(handler, ["a"])
        return threading.get_ident()

    loop_thread = asyncio.run(main())
    assert threads and threads[0] != loop_thread


def test_more_concurrent_requests_than_threads_are_not_rejected():
    # server.threads (1 by default) does not cap a batch.
    predictor = SyncBatch()
    handler, _ = _batched(predictor, max_batch_size=4, semaphore=threading.Semaphore(1))

    responses = asyncio.run(_call_all(handler, ["a", "b", "c", "d"]))

    assert len(responses) == 4
    assert len(predictor.batch_calls) == 1


@pytest.mark.parametrize("return_traceback", [False, True])
def test_a_prediction_error_is_answered_with_an_error_response(return_traceback):
    handler, _ = _batched(
        FailingPredict(),
        max_batch_size=1,
        max_wait_ms=0,
        config=_config(return_traceback),
    )

    [response] = asyncio.run(_call_all(handler, ["a"]))

    assert response.status_code == 500
    body = json.loads(response.body)
    assert body["message"] == "cannot predict a"
    if return_traceback:
        # The predictor's own traceback, not the batcher's.
        assert "in predict" in body["traceback"]
        assert "ValueError: cannot predict a" in body["traceback"]
    else:
        assert body.get("traceback") is None


def test_a_bad_request_is_raised_for_its_exception_handler():
    handler, _ = _batched(BadRequestPredict(), max_batch_size=1, max_wait_ms=0)

    with pytest.raises(BadRequestError, match="bad a"):
        asyncio.run(_call_all(handler, ["a"]))


def test_an_invalid_batch_item_fails_its_own_request_only():
    class Capped(SyncBatch):
        def predict_batch(self, inputs: List[LengthCappedItem]) -> List[Result]:
            self.batch_calls.append(inputs)
            return [Result(length=len(item.text)) for item in inputs]

    predictor = Capped()
    handler, _ = _batched(predictor, max_batch_size=2, max_wait_ms=10)

    async def main():
        return await asyncio.gather(
            handler(_request(handler, "ok")),
            handler(_request(handler, "too long")),
            return_exceptions=True,
        )

    ok, invalid = asyncio.run(main())

    assert ok.result.length == 2
    assert isinstance(invalid, RequestValidationError)
    assert predictor.batch_calls == [[LengthCappedItem(text="ok")]]


def test_a_closed_batcher_is_answered_with_an_error_response():
    handler, batcher = _batched(SyncBatch(), max_batch_size=1, max_wait_ms=0)

    async def main():
        await batcher.aclose()
        return await _call_all(handler, ["a"])

    [response] = asyncio.run(main())

    assert response.status_code == 500
    assert json.loads(response.body)["message"] == "The batcher is closed"


def test_without_a_batcher_the_handler_is_unchanged():
    # The acceptance criterion of #171: no batcher, the same def handler as before.
    predictor = SyncPredict()
    handler = wrap_handler("predict:SyncPredict", predictor.predict, ResultResponse)

    assert not inspect.iscoroutinefunction(handler)
    response = handler(_request(handler, "abc"))
    assert response.result.length == 3
    assert response.input == {"text": "abc"}


def test_an_item_error_fails_its_own_request_only():
    class OneFails(SyncBatch):
        def predict_batch(self, inputs: List[Item]) -> List[Result]:
            return [
                ValueError("no b") if item.text == "b" else Result(length=1)
                for item in inputs
            ]

    handler, _ = _batched(OneFails(), max_batch_size=2)

    ok, failed = asyncio.run(_call_all(handler, ["a", "b"]))

    assert ok.result.length == 1
    assert failed.status_code == 500
    assert json.loads(failed.body)["message"] == "no b"


def test_a_full_batch_queue_is_raised_for_the_429_handler():
    release = threading.Event()

    class Blocking(SyncBatch):
        def predict_batch(self, inputs: List[Item]) -> List[Result]:
            release.wait(TIMEOUT)
            return [Result(length=1) for _ in inputs]

    predictor = Blocking()
    batcher = Batcher(
        functools.partial(run_predict_batch, predictor),
        max_batch_size=1,
        max_wait_ms=0,
        max_queue_size=1,
    )
    handler = wrap_handler(
        "predict:Blocking", predictor.predict, ResultResponse, batcher=batcher
    )

    async def main():
        # One running batch plus one queued fill the batcher.
        held = [asyncio.ensure_future(handler(_request(handler, t))) for t in "ab"]
        await asyncio.sleep(0)
        try:
            with pytest.raises(NoThreadsAvailableError):
                await handler(_request(handler, "c"))
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(*held), TIMEOUT)

    asyncio.run(main())
