"""
A worker with max_batch_size runs its requests through a Batcher: one IPC message
per request, one predict_batch call per batch, one response per request.
"""

import asyncio
import importlib
import json
import textwrap
import time
from typing import List

import pytest

from cogito.core.batcher import Batcher
from cogito.core.exceptions import (
    BadRequestError,
    GPUFaultError,
    PredictorOutOfMemoryError,
    WorkerPredictionError,
    WorkerTimeoutError,
    WorkerUnavailableError,
)
from cogito.core.exceptioin_handlers import (
    worker_timeout_exception_handler,
    worker_unavailable_exception_handler,
)
import cogito.core.worker as worker_module
from cogito.core.gateway import forward_to_worker
from cogito.core.models import BasePredictor
from cogito.core.utils import batch_item_model
from cogito.core.worker import (
    GPU_FAULT_EXIT_CODE,
    GPU_FAULT_MESSAGE,
    PREDICT_MESSAGE,
    WORKER_UNAVAILABLE_ERROR_TYPE,
    WorkerSpec,
    _predict_batched,
    spawn_worker,
)


def wait_until(condition, timeout=30.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(0.02)


BATCH_PREDICTORS = {
    "cogito_batching_predictor": """
        import itertools
        import time
        from typing import List

        from pydantic import BaseModel

        from cogito import BasePredictor
        from cogito.core.exceptions import (
            BadRequestError,
            WorkerPredictionError,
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
                    elif value == -8:
                        results.append(ValueError())
                    elif value == -7:
                        results.append(
                            WorkerPredictionError("remote", "boom", "remote traceback")
                        )
                    else:
                        results.append(
                            {"value": value, "call": call, "batch": len(values)}
                        )
                return results
    """,
    "cogito_batching_items_predictor": """
        from typing import List

        from pydantic import AliasPath, BaseModel, ConfigDict, Field, field_validator

        from cogito import BasePredictor


        class AliasItem(BaseModel):
            value: int = Field(0, alias="v")


        class AliasPredictor(BasePredictor):
            def setup(self):
                pass

            def predict(self, v: int) -> int:
                return v

            def predict_batch(self, items: List[AliasItem]) -> List[int]:
                return [item.value for item in items]


        class ExcludedItem(BaseModel):
            prompt: str
            secret: str = Field(exclude=True)


        class ExcludedPredictor(BasePredictor):
            def setup(self):
                pass

            def predict(self, prompt: str, secret: str) -> str:
                return prompt

            def predict_batch(self, items: List[ExcludedItem]) -> List[str]:
                return [f"{item.prompt}:{item.secret}" for item in items]


        class PrefixItem(BaseModel):
            prompt: str

            @field_validator("prompt", mode="before")
            @classmethod
            def add_prefix(cls, value):
                return f"x-{value}"


        class ForbidItem(BaseModel):
            model_config = ConfigDict(extra="forbid")

            prompt: str


        class ForbidPredictor(BasePredictor):
            def setup(self):
                pass

            def predict(self, prompt: str, seed: int) -> str:
                return prompt

            def predict_batch(self, items: List[ForbidItem]) -> List[str]:
                return [item.prompt for item in items]


        class PathItem(BaseModel):
            value: int = Field(0, validation_alias=AliasPath("payload", "value"))


        class PathPredictor(BasePredictor):
            def setup(self):
                pass

            def predict(self, payload: dict) -> int:
                return payload["value"]

            def predict_batch(self, items: List[PathItem]) -> List[int]:
                return [item.value for item in items]


        class PrefixPredictor(BasePredictor):
            def setup(self):
                pass

            def predict(self, prompt: str) -> str:
                return prompt

            def predict_batch(self, items: List[PrefixItem]) -> List[str]:
                return [item.prompt for item in items]
    """,
    "cogito_batching_nested_predictor": """
        from pydantic import BaseModel, Field


        class Nested(BaseModel):
            value: int = Field(alias="v")


        class Predictor:
            def setup(self):
                pass

            def predict(self, item: Nested) -> int:
                # predict gets the validated item dumped, as in process.
                return item["value"]
    """,
    "cogito_batching_async_predictor": """
        import asyncio
        from typing import List

        from pydantic import BaseModel

        from cogito import BasePredictor


        class Item(BaseModel):
            value: int


        class Predictor(BasePredictor):
            def setup(self):
                # Sync, but binds to the loop its batches will run on.
                self.loop = asyncio.get_running_loop()

            def predict(self, value: int) -> int:
                return value

            async def predict_batch(self, items: List[Item]) -> List[bool]:
                return [asyncio.get_running_loop() is self.loop for _ in items]
    """,
    "cogito_batching_gpu_predictor": """
        import time
        from typing import List

        from pydantic import BaseModel, field_serializer

        import torch
        from cogito import BasePredictor


        class Item(BaseModel):
            fault: bool = False
            delay: float = 0.0


        class Predictor(BasePredictor):
            def setup(self):
                pass

            def predict(self, fault: bool = False, delay: float = 0.0) -> bool:
                return fault

            def predict_batch(self, items: List[Item]) -> List[bool]:
                time.sleep(max(item.delay for item in items))
                if any(item.fault for item in items):
                    torch.state["faulted"] = True
                    raise RuntimeError(torch.FAULT)
                return [False for _ in items]


        class Result(BaseModel):
            fault: bool

            @field_serializer("fault")
            def read_from_the_gpu(self, fault):
                # As reading a result off a faulted GPU while encoding it.
                if fault:
                    torch.state["faulted"] = True
                    raise RuntimeError(torch.FAULT)
                return fault


        class EncodingFaultPredictor(Predictor):
            def predict_batch(self, items: List[Item]) -> List[Result]:
                time.sleep(max(item.delay for item in items))
                return [Result(fault=item.fault) for item in items]
    """,
    "torch": """
        # A stand-in for torch whose CUDA context a fault breaks: as with a real
        # sticky error, every later CUDA call fails.
        import types

        FAULT = "CUDA error: an illegal memory access was encountered"
        state = {"faulted": False}


        def _synchronize(device=None):
            if state["faulted"]:
                raise RuntimeError(FAULT)


        cuda = types.SimpleNamespace(
            is_initialized=lambda: True,
            device_count=lambda: 1,
            current_device=lambda: 0,
            synchronize=_synchronize,
        )
        _C = types.SimpleNamespace(_cuda_hasPrimaryContext=lambda device: True)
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


def start(workers, module, class_name="Predictor", **spec_args):
    worker = spawn_worker(
        WorkerSpec(name="batched", class_path=f"{module}:{class_name}", **spec_args),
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


@pytest.mark.parametrize(
    "class_name, inputs, expected",
    [
        ("AliasPredictor", {"v": 3}, 3),
        ("ExcludedPredictor", {"prompt": "cat", "secret": "s3cret"}, "cat:s3cret"),
        # Validated once: a second validation would give "x-x-cat".
        ("PrefixPredictor", {"prompt": "cat"}, "x-cat"),
        # The item forbids extra fields: seed is dropped before building it.
        ("ForbidPredictor", {"prompt": "cat", "seed": 7}, "cat"),
        # The value comes through an AliasPath into the payload input.
        ("PathPredictor", {"payload": {"value": 5}}, 5),
    ],
)
def test_the_item_is_validated_once_from_the_request_inputs(
    batch_predictors_path, workers, class_name, inputs, expected
):
    worker = start(
        workers,
        "cogito_batching_items_predictor",
        class_name,
        max_batch_size=2,
        max_wait_ms=0,
    )
    predictor_class = getattr(
        importlib.import_module("cogito_batching_items_predictor"), class_name
    )
    forward = forward_to_worker(
        {"batched": worker},
        "batched",
        predictor_class,
        batch_item_model(predictor_class),
    )

    assert asyncio.run(forward(**inputs)) == expected


def test_without_predict_batch_the_inputs_the_gateway_validated_are_not_validated_again(
    batch_predictors_path, workers
):
    worker = start(
        workers, "cogito_batching_nested_predictor", max_batch_size=2, max_wait_ms=60000
    )

    # The gateway validated {"item": {"v": 1}} and forwards its dump, by field
    # name: validating it again with the alias would fail the whole batch.
    results = predict_all(worker, [{"item": {"value": 1}}, {"item": {"value": 2}}])

    assert results == [1, 2]


def test_an_invalid_item_fails_its_own_request_only(batch_predictors_path, workers):
    # It never reaches the batcher, so the other request runs alone.
    worker = start(
        workers, "cogito_batching_predictor", max_batch_size=2, max_wait_ms=200
    )

    invalid, served = predict_all(worker, [{"value": "not a number"}, {"value": 4}])

    assert type(invalid) is WorkerPredictionError
    assert "value" in invalid.message
    assert served["value"] == 4


def test_a_returned_worker_prediction_error_keeps_its_message_and_traceback(
    batch_predictors_path, workers
):
    worker = start(
        workers, "cogito_batching_predictor", max_batch_size=2, max_wait_ms=60000
    )

    failed, served = predict_all(worker, [{"value": -7}, {"value": 1}])

    assert type(failed) is WorkerPredictionError
    assert (failed.message, failed.traceback) == ("boom", "remote traceback")
    assert served["value"] == 1


def test_a_sync_setup_runs_on_the_loop_of_an_async_predict_batch(
    batch_predictors_path, workers
):
    worker = start(
        workers, "cogito_batching_async_predictor", max_batch_size=2, max_wait_ms=60000
    )

    assert predict_all(worker, [{"value": 1}, {"value": 2}]) == [True, True]


def test_a_closed_batcher_answers_as_an_unavailable_worker():
    batcher = Batcher(lambda items: items, max_batch_size=1, max_wait_ms=0)
    replies = []

    async def run():
        await batcher.aclose()
        await _predict_batched(
            "batched", batcher, None, {"id": "r1", "inputs": {}}, replies.append
        )

    asyncio.run(run())

    response = json.loads(replies[0])
    assert response["error_type"] == WORKER_UNAVAILABLE_ERROR_TYPE
    assert (response["predictor"], response["detail"]) == (
        "batched",
        "The batcher is closed",
    )


def count_gpu_fault_messages(worker):
    received = []
    recv = worker.conn.recv

    def counting_recv():
        message = recv()
        if isinstance(message, str) and json.loads(message).get("type") == (
            GPU_FAULT_MESSAGE
        ):
            received.append(message)
        return message

    worker.conn.recv = counting_recv
    return received


def test_a_fatal_gpu_fault_answers_the_whole_batch_then_exits_once(
    batch_predictors_path, workers
):
    worker = start(
        workers, "cogito_batching_gpu_predictor", max_batch_size=3, max_wait_ms=60000
    )
    faults = count_gpu_fault_messages(worker)

    errors = predict_all(
        worker, [{"fault": True, "delay": 0.2}, {"delay": 0.2}, {"delay": 0.2}]
    )

    for error in errors:
        # The fault itself, not the "fatal GPU fault in the worker" of a request
        # left without its response.
        assert type(error) is GPUFaultError
        assert "illegal memory access" in str(error)
    wait_until(lambda: not worker.process.is_alive())
    assert worker.process.exitcode == GPU_FAULT_EXIT_CODE
    assert len(faults) == 1


def test_a_fatal_gpu_fault_exits_even_when_every_request_of_the_batch_gave_up(
    batch_predictors_path, workers
):
    worker = start(
        workers, "cogito_batching_gpu_predictor", max_batch_size=2, max_wait_ms=60000
    )

    errors = predict_all(
        worker, [{"fault": True, "delay": 1.0}, {"delay": 1.0}], timeout=0.3
    )

    assert [type(error) for error in errors] == [WorkerTimeoutError] * 2
    wait_until(lambda: not worker.process.is_alive())
    assert worker.process.exitcode == GPU_FAULT_EXIT_CODE


def test_a_fatal_gpu_fault_while_encoding_a_result_answers_the_batch_then_exits(
    batch_predictors_path, workers
):
    worker = start(
        workers,
        "cogito_batching_gpu_predictor",
        "EncodingFaultPredictor",
        max_batch_size=3,
        max_wait_ms=60000,
    )
    faults = count_gpu_fault_messages(worker)

    errors = predict_all(worker, [{"fault": True}, {}, {}])

    for error in errors:
        assert type(error) is GPUFaultError
        assert "illegal memory access" in str(error)
    wait_until(lambda: not worker.process.is_alive())
    assert worker.process.exitcode == GPU_FAULT_EXIT_CODE
    assert len(faults) == 1


def test_a_fatal_gpu_fault_while_encoding_exits_even_when_every_request_gave_up(
    batch_predictors_path, workers
):
    worker = start(
        workers,
        "cogito_batching_gpu_predictor",
        "EncodingFaultPredictor",
        max_batch_size=2,
        max_wait_ms=60000,
    )

    errors = predict_all(
        worker, [{"fault": True, "delay": 1.0}, {"delay": 1.0}], timeout=0.3
    )

    assert [type(error) for error in errors] == [WorkerTimeoutError] * 2
    wait_until(lambda: not worker.process.is_alive())
    assert worker.process.exitcode == GPU_FAULT_EXIT_CODE


def test_an_item_error_without_a_message_names_its_type(batch_predictors_path, workers):
    worker = start(
        workers, "cogito_batching_predictor", max_batch_size=2, max_wait_ms=60000
    )

    [error, result] = predict_all(worker, [{"value": -8}, {"value": 1}])

    assert type(error) is WorkerPredictionError
    assert error.message == "ValueError"
    assert result["value"] == 1


def test_a_predict_batch_with_the_wrong_hint_names_the_class():
    class Odd(BasePredictor):
        def predict(self, value: int) -> int: ...

        def predict_batch(self, items: List[int]) -> List[int]: ...

    with pytest.raises(TypeError, match="^Odd.predict_batch must take a list"):
        batch_item_model(Odd)


def test_a_fatal_gpu_fault_sends_every_response_before_a_single_exit(monkeypatch):
    calls = []

    class Faulty(BasePredictor):
        def setup(self): ...

        def predict(self, value: int) -> int: ...

        def predict_batch(self, items: List[dict]) -> List[int]:
            raise GPUFaultError("faulty", "fatal GPU fault: illegal memory access")

    def reply(payload):
        message = json.loads(payload)
        calls.append(("reply", message.get("id"), message["type"]))

    monkeypatch.setattr(
        worker_module, "_exit_after_gpu_fault", lambda reply: calls.append("exit")
    )

    with pytest.raises(GPUFaultError):
        asyncio.run(
            worker_module._run_batch(
                Faulty(), reply, [(f"r{n}", {"value": n}) for n in range(3)]
            )
        )

    assert calls == [
        ("reply", "r0", "result"),
        ("reply", "r1", "result"),
        ("reply", "r2", "result"),
        "exit",
    ]


@pytest.fixture
def recorded_batches(monkeypatch):
    """The batches the gateway records, as (predictor, queue_waits) pairs."""
    import cogito.core.metrics as metrics_module

    recorded = []
    monkeypatch.setattr(
        metrics_module,
        "record_batch",
        lambda predictor, waits: recorded.append((predictor, list(waits))),
    )
    return recorded


def test_the_worker_reports_each_batch_to_the_gateway(
    batch_predictors_path, workers, recorded_batches
):
    worker = start(
        workers, "cogito_batching_predictor", max_batch_size=3, max_wait_ms=60000
    )

    results = predict_all(worker, [{"value": v} for v in (1, 2, 3)])

    assert [result["batch"] for result in results] == [3, 3, 3]
    wait_until(lambda: recorded_batches)
    [(predictor, waits)] = recorded_batches
    assert predictor == "batched"
    assert len(waits) == 3 and all(0 <= wait < 30 for wait in waits)


@pytest.mark.parametrize(
    "malformed",
    [
        {"type": "batch_metrics"},
        {"type": "batch_metrics", "queue_waits": "soon"},
        {"type": "batch_metrics", "queue_waits": [0.1, "x"]},
        {"type": "batch_metrics", "queue_waits": [True]},
    ],
)
def test_a_malformed_batch_report_is_dropped_and_the_worker_keeps_serving(
    batch_predictors_path, workers, recorded_batches, malformed
):
    worker = start(
        workers, "cogito_batching_predictor", max_batch_size=1, max_wait_ms=0
    )
    injected = [json.dumps(malformed)]
    recv = worker.conn.recv

    def injecting_recv():
        return injected.pop() if injected else recv()

    # The reader is blocked in the real recv(): the report comes right after the
    # first response.
    worker.conn.recv = injecting_recv

    for value in (1, 2):
        [result] = predict_all(worker, [{"value": value}])
        assert result["value"] == value
    assert not injected
    wait_until(lambda: len(recorded_batches) == 2)
    assert [predictor for predictor, _ in recorded_batches] == ["batched", "batched"]


def test_batch_reports_are_dropped_while_the_pipe_is_backed_up():
    import threading

    from cogito.core.worker import _BatchMetricsSender

    release = threading.Event()
    sent = []

    def reply(payload):
        release.wait(30)
        sent.append(json.loads(payload))

    sender = _BatchMetricsSender(reply, "test-metrics")
    # One report blocks in reply(), MAX_PENDING wait, the rest are dropped at once.
    for _ in range(sender.MAX_PENDING + 10):
        sender.send([0.001])
    release.set()
    sender.close(timeout=30)

    assert len(sent) <= sender.MAX_PENDING + 1
    assert len(sent) >= sender.MAX_PENDING
    assert sent[0] == {"type": "batch_metrics", "queue_waits": [0.001]}


def test_a_failed_batch_report_send_does_not_stop_the_sender():
    from cogito.core.worker import _BatchMetricsSender

    sent = []

    def reply(payload):
        if not sent:
            sent.append(None)
            raise RuntimeError("pipe trouble")
        sent.append(json.loads(payload)["queue_waits"])

    sender = _BatchMetricsSender(reply, "test-metrics")
    sender.send([1.0])
    sender.send([2.0])
    sender.close(timeout=30)

    assert sent == [None, [2.0]]
