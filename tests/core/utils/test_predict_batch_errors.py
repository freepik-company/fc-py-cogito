import asyncio
import json
import unittest
from typing import Annotated, Dict, List, Optional, Sequence, Tuple, Union
from unittest import mock

from fastapi import FastAPI
from pydantic import BaseModel, Field, ValidationError

from cogito import BasePredictor
from cogito.api.responses import BatchItemError, ErrorResponse
from cogito.core.exceptioin_handlers import (
    predictor_out_of_memory_exception_handler,
    worker_unavailable_exception_handler,
)
from cogito.core.exceptions import (
    BadRequestError,
    GPUFaultError,
    PredictorOutOfMemoryError,
    WorkerPredictionError,
    WorkerTimeoutError,
    WorkerUnavailableError,
)
from cogito.core.utils import (
    batch_item_responses,
    fails_the_batch,
    get_predictor_batch_return_type,
    run_predict_batch,
)

CUDA_OOM = "CUDA out of memory. Tried to allocate 2.00 GiB"
CUDA_FAULT = "CUDA error: an illegal memory access was encountered"


class Item(BaseModel):
    text: str


class Result(BaseModel):
    length: int


class Defaulted(BaseModel):
    """A result whose fields all have defaults, one named like ErrorResponse's."""

    message: str = "ok"
    score: float = 0.0


class PredictOnly(BasePredictor):
    async def setup(self):
        pass

    def predict(self, text: str) -> Result:
        return Result(length=len(text))


class SyncErrorBatch(PredictOnly):
    def predict_batch(self, inputs: List[Item]) -> List[Result]:
        return [
            ValueError(f"bad {item.text}") if item.text == "bad" else Result(length=1)
            for item in inputs
        ]


class AsyncErrorBatch(SyncErrorBatch):
    async def predict_batch(self, inputs: List[Item]) -> List[Result]:
        return SyncErrorBatch.predict_batch(self, inputs)


class ReturnsError(PredictOnly):
    """An override that returns the error it was built with for its 2nd item."""

    def __init__(self, error: Exception):
        self.error = error

    def predict_batch(self, inputs: List[Item]) -> List[Result]:
        return [Result(length=1), self.error, Result(length=1)]


class RaisesError(PredictOnly):
    """A predict that raises the error it was built with for "boom"."""

    def __init__(self, error: Exception):
        self.error = error
        self.calls = []

    def predict(self, text: str) -> Result:
        self.calls.append(text)
        if text == "boom":
            raise self.error
        return Result(length=len(text))


class AsyncRaisesError(RaisesError):
    async def predict(self, text: str) -> Result:
        return RaisesError.predict(self, text)


class OutOfMemoryError(RuntimeError):
    """Stands for torch.OutOfMemoryError, matched by class and module."""


OutOfMemoryError.__module__ = "torch.cuda"


def batch_failures():
    return [
        PredictorOutOfMemoryError("P", None, "out of memory"),
        WorkerTimeoutError("P", 1.0),
        WorkerUnavailableError("P", "down"),
        GPUFaultError("P", "fatal GPU fault"),
        RuntimeError(CUDA_OOM),
        OutOfMemoryError("Tried to allocate 2.00 GiB"),
        RuntimeError(CUDA_FAULT),
    ]


def raised_as(error):
    """The exception a batch failure is raised as: raw CUDA errors are wrapped."""
    if isinstance(error, (PredictorOutOfMemoryError, WorkerUnavailableError)):
        return type(error)
    if isinstance(error, WorkerTimeoutError):
        return WorkerTimeoutError
    if CUDA_FAULT in str(error):
        return GPUFaultError
    return PredictorOutOfMemoryError


def batch_hint(hint):
    class Hinted(PredictOnly):
        def predict_batch(self, inputs: List[Item]) -> hint:
            return []

    return Hinted()


class WrongLengthWithError(PredictOnly):
    """An override that returns a single item, the error it was built with."""

    def __init__(self, error: Exception):
        self.error = error

    def predict_batch(self, inputs: List[Item]) -> List[Result]:
        return [self.error]


class RaisesFromBatch(PredictOnly):
    """An override that raises the error it was built with."""

    def __init__(self, error: Exception):
        self.error = error

    def predict_batch(self, inputs: List[Item]) -> List[Result]:
        raise self.error


class ReturnsFromPredict(PredictOnly):
    """A predict that returns the error it was built with for "boom"."""

    def __init__(self, error: Exception):
        self.error = error
        self.calls = []

    def predict(self, text: str) -> Result:
        self.calls.append(text)
        return self.error if text == "boom" else Result(length=len(text))


class AsyncReturnsFromPredict(ReturnsFromPredict):
    async def predict(self, text: str) -> Result:
        return ReturnsFromPredict.predict(self, text)


class EmptyMessage(Exception):
    pass


class BrokenStr(Exception):
    def __str__(self):
        raise RuntimeError("no str")


def run(predictor, inputs):
    return asyncio.run(run_predict_batch(predictor, inputs))


def raised(error: Exception) -> Exception:
    try:
        raise error
    except Exception as e:
        return e


def ok(*results):
    return [{"status": "ok", "result": result} for result in results]


def failed(message):
    return {"status": "error", "error": {"message": message}}


ITEMS = [Item(text="a"), Item(text="bad"), Item(text="c")]


class TestOverrideReturnsItemErrors(unittest.TestCase):
    def test_an_exception_returned_for_an_item_keeps_the_others(self):
        for predictor_class in (SyncErrorBatch, AsyncErrorBatch):
            with self.subTest(predictor=predictor_class.__name__):
                results = run(predictor_class(), ITEMS)

                self.assertEqual(results[0], Result(length=1))
                self.assertIsInstance(results[1], ValueError)
                self.assertEqual(results[2], Result(length=1))

    def test_failed_items_map_to_individual_error_responses(self):
        with self.assertLogs(level="ERROR"):
            items = batch_item_responses(run(SyncErrorBatch(), ITEMS))

        self.assertEqual(
            items,
            [
                {"status": "ok", "result": Result(length=1)},
                {
                    "status": "error",
                    "kind": "internal",
                    "error": ErrorResponse(message="bad bad"),
                },
                {"status": "ok", "result": Result(length=1)},
            ],
        )

    def test_the_items_validate_against_the_batch_response_model(self):
        model = get_predictor_batch_return_type(SyncErrorBatch())
        with self.assertLogs(level="ERROR"):
            items = batch_item_responses(run(SyncErrorBatch(), ITEMS))

        response = model(inference_time_seconds=0.1, result=items)

        self.assertEqual(response.result[0].result, Result(length=1))
        self.assertEqual(
            response.result[1], BatchItemError(error=ErrorResponse(message="bad bad"))
        )


class TestBatchFailures(unittest.TestCase):
    """Systemic errors fail the whole batch, returned or raised."""

    def test_classification(self):
        with mock.patch("cogito.core.utils.cuda_context_faulted", return_value=True):
            for error in batch_failures():
                with self.subTest(error=repr(error)):
                    self.assertTrue(fails_the_batch(error))
            self.assertFalse(fails_the_batch(ValueError("item")))
            self.assertFalse(fails_the_batch(BadRequestError("bad input")))

    def test_a_bad_request_is_never_a_batch_failure(self):
        error = BadRequestError(f"unsupported prompt: {CUDA_OOM}")

        with mock.patch("cogito.core.utils.cuda_context_faulted", return_value=True):
            self.assertFalse(fails_the_batch(error))
            self.assertFalse(fails_the_batch(BadRequestError(CUDA_FAULT)))
        results = run(RaisesError(error), [{"text": "boom"}, {"text": "a"}])
        self.assertIs(results[0], error)
        self.assertEqual(results[1], Result(length=1))

    def test_an_out_of_memory_message_matches_only_runtime_errors(self):
        self.assertFalse(fails_the_batch(ValueError(f"bad prompt: {CUDA_OOM}")))
        self.assertTrue(fails_the_batch(RuntimeError(CUDA_OOM)))
        self.assertTrue(fails_the_batch(OutOfMemoryError("no message match")))

    def test_an_out_of_memory_error_re_raised_as_another_fails_the_batch(self):
        wrapped = ValueError("predict failed")
        wrapped.__cause__ = RuntimeError(CUDA_OOM)
        echoed = RuntimeError("predict failed")
        echoed.__cause__ = ValueError(CUDA_OOM)

        self.assertTrue(fails_the_batch(wrapped))
        self.assertFalse(fails_the_batch(echoed))

    def test_an_error_raised_while_handling_an_out_of_memory_error_is_an_item_error(
        self,
    ):
        # E.g. one bad item failing in a per-item fallback after an OOM.
        in_fallback = ValueError("bad item")
        in_fallback.__context__ = OutOfMemoryError(CUDA_OOM)

        self.assertFalse(fails_the_batch(in_fallback))

    def test_an_out_of_memory_error_quoted_without_from_fails_the_batch(self):
        # raise RuntimeError(f"inference failed: {oom}") inside the except.
        oom = OutOfMemoryError(CUDA_OOM)
        re_raised = RuntimeError(f"inference failed: {oom}")
        re_raised.__context__ = oom

        self.assertTrue(fails_the_batch(re_raised))

    def test_a_fatal_cuda_message_without_a_faulted_context_is_an_item_error(self):
        with mock.patch("cogito.core.utils.cuda_context_faulted", return_value=False):
            self.assertFalse(fails_the_batch(RuntimeError(CUDA_FAULT)))

    def test_returned_by_an_override_it_is_raised(self):
        with mock.patch("cogito.core.utils.cuda_context_faulted", return_value=True):
            for error in batch_failures():
                with self.subTest(error=repr(error)):
                    with self.assertRaises(raised_as(error)) as raised_error:
                        run(ReturnsError(error), ITEMS)
                    self.assert_raised_for(raised_error.exception, error)

    def assert_raised_for(self, exception, error):
        """exception is error itself, or wraps a raw CUDA error as its cause."""
        if raised_as(error) is type(error):
            self.assertIs(exception, error)
        else:
            self.assertIs(exception.__cause__, error)
            self.assertEqual(exception.predictor, "ReturnsError")

    def test_raw_cuda_errors_are_wrapped_as_the_worker_client_does(self):
        with mock.patch("cogito.core.utils.cuda_context_faulted", return_value=True):
            with self.assertRaises(PredictorOutOfMemoryError) as oom:
                run(ReturnsError(raised(RuntimeError(CUDA_OOM))), ITEMS)
            with self.assertRaises(GPUFaultError) as fault:
                run(ReturnsError(RuntimeError(CUDA_FAULT)), ITEMS)

        self.assertEqual(oom.exception.message, CUDA_OOM)
        self.assertIsNone(oom.exception.gpu_memory_limit)
        self.assertIn("RuntimeError: CUDA out of memory", oom.exception.traceback)
        self.assertIn(f"fatal GPU fault: {CUDA_FAULT}", str(fault.exception))

    def test_raised_by_an_override_raw_cuda_errors_are_wrapped(self):
        oom, fault = RuntimeError(CUDA_OOM), RuntimeError(CUDA_FAULT)
        with mock.patch("cogito.core.utils.cuda_context_faulted", return_value=True):
            with self.assertRaises(PredictorOutOfMemoryError) as oom_error:
                run(RaisesFromBatch(oom), ITEMS)
            with self.assertRaises(GPUFaultError) as fault_error:
                run(RaisesFromBatch(fault), ITEMS)

        self.assertIs(oom_error.exception.__cause__, oom)
        self.assertEqual(oom_error.exception.predictor, "RaisesFromBatch")
        self.assertIs(fault_error.exception.__cause__, fault)

    def test_other_errors_raised_by_an_override_propagate_as_they_are(self):
        for error in (ValueError("bug"), BadRequestError("bad batch")):
            with self.subTest(error=repr(error)):
                with self.assertRaises(type(error)) as raised_error:
                    run(RaisesFromBatch(error), ITEMS)
                self.assertIs(raised_error.exception, error)

    def test_the_wrapped_errors_get_their_registered_responses(self):
        app = FastAPI()
        app.add_exception_handler(
            PredictorOutOfMemoryError, predictor_out_of_memory_exception_handler
        )
        app.add_exception_handler(
            WorkerUnavailableError, worker_unavailable_exception_handler
        )

        def respond(error):
            with mock.patch(
                "cogito.core.utils.cuda_context_faulted", return_value=True
            ):
                with self.assertRaises(Exception) as raised_error:
                    run(ReturnsError(error), ITEMS)
            exception = raised_error.exception
            # Looked up along the MRO, as Starlette does.
            handler = next(
                app.exception_handlers[cls]
                for cls in type(exception).__mro__
                if cls in app.exception_handlers
            )
            return asyncio.run(handler(None, exception))

        oom = respond(RuntimeError(CUDA_OOM))
        fault = respond(RuntimeError(CUDA_FAULT))

        self.assertEqual(oom.status_code, 500)
        self.assertIn("ran out of GPU memory", json.loads(oom.body)["detail"])
        self.assertEqual(fault.status_code, 503)
        self.assertIn("fatal GPU fault", json.loads(fault.body)["detail"])

    def test_raised_by_predict_it_stops_the_batch(self):
        self.assert_the_loop_stops((RaisesError, AsyncRaisesError))

    def test_returned_by_predict_it_stops_the_batch(self):
        self.assert_the_loop_stops((ReturnsFromPredict, AsyncReturnsFromPredict))

    def assert_the_loop_stops(self, predictor_classes):
        with mock.patch("cogito.core.utils.cuda_context_faulted", return_value=True):
            for predictor_class in predictor_classes:
                for error in batch_failures():
                    with self.subTest(predictor=predictor_class.__name__, error=error):
                        predictor = predictor_class(error)
                        inputs = [{"text": "a"}, {"text": "boom"}, {"text": "c"}]

                        with self.assertRaises(raised_as(error)):
                            run(predictor, inputs)
                        self.assertEqual(predictor.calls, ["a", "boom"])

    def test_returned_item_errors_do_not_stop_the_batch(self):
        for predictor_class in (ReturnsFromPredict, AsyncReturnsFromPredict):
            with self.subTest(predictor=predictor_class.__name__):
                error = ValueError("item")
                predictor = predictor_class(error)

                results = run(
                    predictor, [{"text": "a"}, {"text": "boom"}, {"text": "c"}]
                )

                self.assertIs(results[1], error)
                self.assertEqual(predictor.calls, ["a", "boom", "c"])

    def test_raised_item_errors_do_not_stop_the_batch(self):
        for predictor_class in (RaisesError, AsyncRaisesError):
            with self.subTest(predictor=predictor_class.__name__):
                predictor = predictor_class(ValueError("item"))

                results = run(
                    predictor, [{"text": "a"}, {"text": "boom"}, {"text": "c"}]
                )

                self.assertIsInstance(results[1], ValueError)
                self.assertEqual(predictor.calls, ["a", "boom", "c"])

    def test_a_batch_failure_wins_over_a_wrong_length(self):
        with mock.patch("cogito.core.utils.cuda_context_faulted", return_value=True):
            for error in batch_failures():
                with self.subTest(error=repr(error)):
                    predictor = WrongLengthWithError(error)

                    with self.assertRaises(raised_as(error)) as raised_error:
                        run(predictor, ITEMS)
                    if raised_as(error) is type(error):
                        self.assertIs(raised_error.exception, error)
                    else:
                        self.assertIs(raised_error.exception.__cause__, error)

    def test_a_wrong_length_with_only_item_errors_still_raises(self):
        predictor = WrongLengthWithError(BadRequestError("bad input"))

        with self.assertRaisesRegex(ValueError, "got 1 results for 3 inputs"):
            run(predictor, ITEMS)

    def test_base_exceptions_are_never_caught(self):
        predictor = RaisesError(KeyboardInterrupt())

        with self.assertRaises(KeyboardInterrupt):
            run(predictor, [{"text": "boom"}, {"text": "a"}])


class TestBadRequestIsAnItemError(unittest.TestCase):
    def assert_bad_request_item(self, item, message):
        self.assertEqual(
            item,
            {
                "status": "error",
                "kind": "bad_request",
                "error": ErrorResponse(message=message),
            },
        )
        self.assertIsNone(item["error"].traceback)

    def test_raised_by_predict_the_loop_goes_on(self):
        for predictor_class in (RaisesError, AsyncRaisesError):
            with self.subTest(predictor=predictor_class.__name__):
                predictor = predictor_class(BadRequestError("bad prompt"))
                inputs = [{"text": "a"}, {"text": "boom"}, {"text": "cd"}]

                results = run(predictor, inputs)
                with self.assertLogs(level="WARNING") as logs:
                    items = batch_item_responses(results, return_traceback=True)

                self.assertEqual(predictor.calls, ["a", "boom", "cd"])
                self.assertEqual(items[0]["result"], Result(length=1))
                self.assert_bad_request_item(items[1], "bad prompt")
                self.assertEqual(items[2]["result"], Result(length=2))
                self.assertEqual([r.levelname for r in logs.records], ["WARNING"])

    def test_returned_by_an_override_the_others_are_kept(self):
        error = raised(BadRequestError("bad image url"))

        results = run(ReturnsError(error), ITEMS)
        with self.assertLogs(level="WARNING") as logs:
            items = batch_item_responses(results, return_traceback=True)

        self.assertEqual([item["status"] for item in items], ["ok", "error", "ok"])
        self.assert_bad_request_item(items[1], "bad image url")
        self.assertEqual([r.levelname for r in logs.records], ["WARNING"])

    def test_it_is_told_apart_from_a_server_failure(self):
        model = get_predictor_batch_return_type(SyncErrorBatch())
        with self.assertLogs(level="WARNING"):
            items = batch_item_responses(
                [BadRequestError("rejected"), ValueError("crashed")]
            )

        response = model(inference_time_seconds=0.1, result=items)

        self.assertEqual(
            [item.kind for item in response.result], ["bad_request", "internal"]
        )
        with self.assertRaises(ValidationError):
            model(
                inference_time_seconds=0.1,
                result=[{**failed("x"), "kind": "unknown"}],
            )


class TestBatchItemResponses(unittest.TestCase):
    def test_results_are_wrapped_in_order(self):
        results = [Result(length=1), {"a": 1}, None]

        self.assertEqual(batch_item_responses(results), ok(*results))

    def test_traceback_only_when_requested(self):
        error = raised(ValueError("boom"))

        with self.assertLogs(level="ERROR"):
            hidden, shown = (
                batch_item_responses([error], return_traceback=flag)[0]["error"]
                for flag in (False, True)
            )

        self.assertEqual(hidden, ErrorResponse(message="boom"))
        self.assertEqual(shown.message, "boom")
        self.assertIn("ValueError: boom", shown.traceback)
        self.assertIn("in raised", shown.traceback)

    def test_returned_exception_without_traceback(self):
        with self.assertLogs(level="ERROR"):
            (item,) = batch_item_responses(
                [EmptyMessage("never raised")], return_traceback=True
            )

        self.assertEqual(item["error"].message, "never raised")
        self.assertIn("EmptyMessage: never raised", item["error"].traceback)

    def test_empty_message_falls_back_to_the_type_name(self):
        with self.assertLogs(level="ERROR"):
            (item,) = batch_item_responses([EmptyMessage()])

        self.assertEqual(item["error"].message, "EmptyMessage")

    def test_message_that_cannot_be_read_falls_back_to_the_type_name(self):
        with self.assertLogs(level="ERROR"):
            (item,) = batch_item_responses([BrokenStr()])

        self.assertEqual(item["error"].message, "BrokenStr (message unavailable)")

    def test_worker_prediction_error_keeps_its_message_and_traceback(self):
        error = WorkerPredictionError("Remote", "worker boom", "Traceback: remote")

        with self.assertLogs(level="ERROR") as logs:
            (item,) = batch_item_responses([error], return_traceback=True)

        self.assertEqual(
            item["error"],
            ErrorResponse(message="worker boom", traceback="Traceback: remote"),
        )
        self.assertEqual(logs.records[0].predictor, "Remote")

    def test_every_failure_is_logged_with_the_predictor(self):
        errors = [ValueError("one"), RuntimeError("two")]

        with self.assertLogs(level="ERROR") as logs:
            batch_item_responses(errors, predictor="SyncErrorBatch")

        self.assertEqual(len(logs.records), 2)
        self.assertIn("one", logs.output[0])
        self.assertIn("two", logs.output[1])
        self.assertEqual(
            {record.predictor for record in logs.records}, {"SyncErrorBatch"}
        )


class TestBatchResponseItems(unittest.TestCase):
    def test_an_error_is_never_taken_for_a_result(self):
        model = get_predictor_batch_return_type(batch_hint(List[Defaulted]))

        response = model(
            inference_time_seconds=0.1,
            result=[failed("bad"), *ok({"message": "fine"}), *ok({})],
        )

        self.assertEqual(
            response.result[0], BatchItemError(error=ErrorResponse(message="bad"))
        )
        self.assertEqual(response.result[1].result, Defaulted(message="fine"))
        self.assertEqual(response.result[2].result, Defaulted())

    def test_an_item_without_its_status_is_rejected(self):
        model = get_predictor_batch_return_type(batch_hint(List[Defaulted]))

        for item in ({"message": "bad"}, {"result": {}}, {"error": {"message": "x"}}):
            with self.subTest(item=item):
                with self.assertRaises(ValidationError):
                    model(inference_time_seconds=0.1, result=[item])

    def test_results_are_still_validated(self):
        model = get_predictor_batch_return_type(SyncErrorBatch())

        with self.assertRaises(ValidationError):
            model(inference_time_seconds=0.1, result=ok("not a result"))

    def test_supported_hints(self):
        hints = {
            "List": List[Result],
            "list": list[Result],
            "Sequence": Sequence[Result],
            "Tuple": Tuple[Result, ...],
            "Optional": Optional[List[Result]],
            "Optional |": List[Result] | None,
        }
        for label, hint in hints.items():
            with self.subTest(hint=label):
                model = get_predictor_batch_return_type(batch_hint(hint))

                response = model(
                    inference_time_seconds=0.1,
                    result=[*ok({"length": 1}), failed("bad")],
                )

                self.assertEqual(response.result[0].result, Result(length=1))
                self.assertEqual(response.result[1].error.message, "bad")
                with self.assertRaises(ValidationError):
                    model(inference_time_seconds=0.1, result=ok({"wrong": 1}))

    def test_optional_list_accepts_none(self):
        model = get_predictor_batch_return_type(batch_hint(Optional[List[Result]]))

        self.assertIsNone(model(inference_time_seconds=0.1, result=None).result)

    def test_annotated_constraints_are_kept(self):
        hint = Annotated[List[Annotated[int, Field(gt=0)]], Field(max_length=2)]
        model = get_predictor_batch_return_type(batch_hint(hint))

        response = model(inference_time_seconds=0.1, result=[*ok(1), failed("x")])
        self.assertEqual(response.result[0].result, 1)
        for result in ([*ok(1, 2), failed("x")], ok(-1)):
            with self.subTest(result=result):
                with self.assertRaises(ValidationError):
                    model(inference_time_seconds=0.1, result=result)

    def test_an_unannotated_override_accepts_any_result(self):
        class Unannotated(PredictOnly):
            def predict_batch(self, inputs: List[Item]):
                return []

        model = get_predictor_batch_return_type(Unannotated())

        response = model(inference_time_seconds=0.1, result=[*ok("x"), failed("y")])
        self.assertEqual(response.result[0].result, "x")

    def test_other_hints_raise_a_clear_error(self):
        hints = {
            "item": Result,
            "dict": Dict[str, Result],
            "fixed tuple": Tuple[Result, Result],
            "union": Union[List[Result], int],
            "optional item": Optional[Result],
        }
        for label, hint in hints.items():
            with self.subTest(hint=label):
                with self.assertRaisesRegex(TypeError, "must be annotated to return"):
                    get_predictor_batch_return_type(batch_hint(hint))


if __name__ == "__main__":
    unittest.main()
