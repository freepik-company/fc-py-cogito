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
from pydantic import BaseModel, ConfigDict, Field

from cogito import BasePredictor
from cogito.api.responses import ResultResponse
from cogito.core.batcher import Batcher
from cogito.core.exceptions import (
    BadRequestError,
    NoThreadsAvailableError,
    WorkerPredictionError,
    WorkerTimeoutError,
    WorkerUnavailableError,
)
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


def test_a_closed_batcher_is_answered_as_an_unavailable_worker():
    handler, batcher = _batched(SyncBatch(), max_batch_size=1, max_wait_ms=0)

    async def main():
        await batcher.aclose()
        return await _call_all(handler, ["a"])

    with pytest.raises(WorkerUnavailableError, match="The batcher is closed"):
        asyncio.run(main())


def test_a_failed_batch_does_not_send_its_message_to_its_requests():
    class Raises(SyncBatch):
        def predict_batch(self, inputs: List[Item]) -> List[Result]:
            raise ValueError(f"could not read {inputs[0].text!r}")

    handler, _ = _batched(Raises(), max_batch_size=3, config=_config(True))

    responses = asyncio.run(_call_all(handler, ["secret-a", "b", "c"]))

    for response in responses:
        assert response.status_code == 500
        body = json.loads(response.body)
        assert "secret-a" not in json.dumps(body)
        assert body["message"] == (
            "The batch of this request failed: predict_batch raised ValueError "
            "for the whole batch"
        )
        assert body.get("traceback") is None


def test_a_handled_batch_failure_is_raised_as_a_copy_per_request():
    class TimesOut(SyncBatch):
        def predict_batch(self, inputs: List[Item]) -> List[Result]:
            raise WorkerTimeoutError("TimesOut", 2)

    handler, _ = _batched(TimesOut(), max_batch_size=2)

    async def main():
        return await asyncio.wait_for(
            asyncio.gather(
                *(handler(_request(handler, t)) for t in "ab"),
                return_exceptions=True,
            ),
            TIMEOUT,
        )

    first, second = asyncio.run(main())

    assert type(first) is type(second) is WorkerTimeoutError
    assert first is not second
    assert first.__cause__ is second.__cause__
    assert (first.predictor, first.timeout, str(first)) == (
        second.predictor,
        second.timeout,
        str(second),
    )


def test_an_item_model_predict_cannot_build_fails_at_startup():
    class Mismatched(SyncBatch):
        def predict_batch(self, inputs: List[Result]) -> List[Result]:
            return inputs

    with pytest.raises(TypeError, match=r"\(Result\) require length, which predict"):
        _batched(Mismatched())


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


class DuckPredict:
    """A predictor that does not inherit from BasePredictor."""

    def __init__(self):
        self.predict_calls = []

    def setup(self):
        pass

    def predict(self, text: str) -> Result:
        self.predict_calls.append(text)
        return Result(length=len(text))


class DuckBatch(DuckPredict):
    def __init__(self):
        super().__init__()
        self.batch_calls = []

    def predict_batch(self, inputs: List[Item]) -> List[Result]:
        self.batch_calls.append(inputs)
        return [Result(length=len(item.text) * 10) for item in inputs]


def test_a_duck_typed_predictor_without_predict_batch_loops_over_predict():
    predictor = DuckPredict()
    handler, _ = _batched(predictor, max_batch_size=2)

    responses = asyncio.run(_call_all(handler, ["a", "bb"]))

    assert [r.result.length for r in responses] == [1, 2]
    assert predictor.predict_calls == ["a", "bb"]


def test_a_duck_typed_predict_batch_gets_validated_items():
    predictor = DuckBatch()
    handler, _ = _batched(predictor, max_batch_size=2)

    responses = asyncio.run(_call_all(handler, ["a", "bb"]))

    assert [r.result.length for r in responses] == [10, 20]
    [batch] = predictor.batch_calls
    assert batch == [Item(text="a"), Item(text="bb")]
    assert all(type(item) is Item for item in batch)


@pytest.mark.parametrize("predictor_class", ["base", "duck"])
def test_a_predict_batch_not_taking_a_list_of_models_fails_at_startup(
    predictor_class,
):
    base = SyncPredict if predictor_class == "base" else DuckPredict

    class Strings(base):
        def predict_batch(self, inputs: List[str]) -> List[Result]:
            return [Result(length=len(item)) for item in inputs]

    with pytest.raises(TypeError, match=r"must take a list of a pydantic model"):
        _batched(Strings())


@pytest.mark.parametrize("return_traceback", [False, True])
def test_a_worker_prediction_error_keeps_its_message_and_traceback(return_traceback):
    class WorkerFails(SyncBatch):
        def predict_batch(self, inputs: List[Item]) -> List[Result]:
            return [
                WorkerPredictionError("remote", "boom", "Traceback: in the worker")
                for _ in inputs
            ]

    handler, _ = _batched(
        WorkerFails(), max_batch_size=1, max_wait_ms=0, config=_config(return_traceback)
    )

    [response] = asyncio.run(_call_all(handler, ["a"]))

    assert response.status_code == 500
    body = json.loads(response.body)
    assert body["message"] == "boom"
    assert body.get("traceback") == (
        "Traceback: in the worker" if return_traceback else None
    )


def test_a_batch_rejected_by_predict_batch_does_not_echo_its_message():
    class RejectsBatch(SyncBatch):
        def predict_batch(self, inputs: List[Item]) -> List[Result]:
            raise BadRequestError(f"invalid input: {inputs[0].text}")

    handler, _ = _batched(RejectsBatch(), max_batch_size=3, config=_config(True))

    responses = asyncio.run(_call_all(handler, ["secret-a", "b", "c"]))

    for response in responses:
        assert response.status_code == 500
        body = json.loads(response.body)
        assert "secret-a" not in json.dumps(body)
        assert "whole batch" in body["message"]
        assert body.get("traceback") is None


def test_predict_parameters_the_item_lacks_are_warned_at_startup(caplog):
    class DropsTimes(SyncBatch):
        def predict(self, text: str, times: int = 1) -> Result:
            return Result(length=len(text) * times)

    with caplog.at_level("WARNING"):
        _batched(DropsTimes())

    assert "predict takes times, which the items of predict_batch (Item)" in caplog.text


class ForbidItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str


def test_a_predict_parameter_the_item_lacks_is_dropped_before_building_it():
    # The item forbids extra fields: times must not reach it.
    class ForbidBatch(SyncPredict):
        def __init__(self):
            super().__init__()
            self.batch_calls = []

        def predict(self, text: str, times: int = 1) -> Result:
            return Result(length=len(text) * times)

        def predict_batch(self, inputs: List[ForbidItem]) -> List[Result]:
            self.batch_calls.append(inputs)
            return [Result(length=len(item.text)) for item in inputs]

    predictor = ForbidBatch()
    handler, _ = _batched(predictor, max_batch_size=1)
    request = handler.__annotations__["input"](text="ab", times=3)

    response = asyncio.run(asyncio.wait_for(handler(request), TIMEOUT))

    assert response.result.length == 2
    assert predictor.batch_calls == [[ForbidItem(text="ab")]]


class AliasedItem(BaseModel):
    length: int = Field(alias="text_length")


def test_a_required_item_field_filled_by_its_alias_passes_the_startup_check(
    caplog,
):
    class AliasBatch(SyncPredict):
        def predict(self, text_length: int) -> Result:
            return Result(length=text_length)

        def predict_batch(self, inputs: List[AliasedItem]) -> List[Result]:
            return [Result(length=item.length) for item in inputs]

    with caplog.at_level("WARNING"):
        handler, _ = _batched(AliasBatch(), max_batch_size=1)
    request = handler.__annotations__["input"](text_length=4)

    response = asyncio.run(asyncio.wait_for(handler(request), TIMEOUT))

    assert response.result.length == 4
    # Neither dropped nor defaulted: the alias matches.
    assert "predict_batch" not in caplog.text


class AllowItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    text: str


def test_an_item_that_allows_extras_gets_every_predict_parameter(caplog):
    class AllowBatch(SyncPredict):
        def predict(self, text: str, times: int = 1) -> Result:
            return Result(length=len(text) * times)

        def predict_batch(self, inputs: List[AllowItem]) -> List[Result]:
            return [
                Result(length=len(item.text) * item.model_extra["times"])
                for item in inputs
            ]

    with caplog.at_level("WARNING"):
        handler, _ = _batched(AllowBatch(), max_batch_size=1)
    request = handler.__annotations__["input"](text="ab", times=3)

    response = asyncio.run(asyncio.wait_for(handler(request), TIMEOUT))

    assert response.result.length == 6
    assert "batched requests drop them" not in caplog.text


def test_an_unexpected_batcher_error_is_not_answered_as_an_unavailable_worker(
    monkeypatch,
):
    handler, batcher = _batched(SyncBatch(), max_batch_size=1, max_wait_ms=0)

    async def submit(item):
        raise RuntimeError("a bug in the batcher")

    monkeypatch.setattr(batcher, "submit", submit)

    with pytest.raises(RuntimeError, match="a bug in the batcher") as raised:
        asyncio.run(_call_all(handler, ["a"]))
    assert not isinstance(raised.value, WorkerUnavailableError)


def test_a_failed_batch_logs_its_traceback_once(caplog):
    class Raises(SyncBatch):
        def predict_batch(self, inputs: List[Item]) -> List[Result]:
            raise ValueError("the whole batch failed")

    handler, _ = _batched(Raises(), max_batch_size=3)

    with caplog.at_level("ERROR"):
        asyncio.run(_call_all(handler, ["a", "b", "c"]))

    with_traceback = [record for record in caplog.records if record.exc_info]
    assert len(with_traceback) == 1
    assert with_traceback[0].exc_info[1].args == ("the whole batch failed",)
    per_request = [
        record
        for record in caplog.records
        if record.getMessage().startswith("batched request failed")
    ]
    assert len(per_request) == 3
    assert all("Traceback" not in record.getMessage() for record in per_request)


def test_item_fields_predict_does_not_take_are_warned_at_startup(caplog):
    class ItemWithMode(BaseModel):
        text: str
        mode: str = "fast"

    class TakesMode(SyncBatch):
        def predict_batch(self, inputs: List[ItemWithMode]) -> List[Result]:
            return [Result(length=len(item.text)) for item in inputs]

    with caplog.at_level("WARNING"):
        _batched(TakesMode())

    assert (
        "The items of predict_batch (ItemWithMode) take mode, which predict does "
        "not: batched requests always use their default"
    ) in caplog.text


def test_a_handled_error_shared_by_items_is_raised_as_a_copy_per_request():
    class TimesOutEach(SyncBatch):
        def predict_batch(self, inputs: List[Item]) -> List[Result]:
            return [WorkerTimeoutError("TimesOutEach", 2)] * len(inputs)

    handler, _ = _batched(TimesOutEach(), max_batch_size=2)

    async def main():
        return await asyncio.wait_for(
            asyncio.gather(
                *(handler(_request(handler, t)) for t in "ab"),
                return_exceptions=True,
            ),
            TIMEOUT,
        )

    first, second = asyncio.run(main())

    assert type(first) is type(second) is WorkerTimeoutError
    assert first is not second
    assert first.__cause__ is second.__cause__
    assert str(first) == str(second)
