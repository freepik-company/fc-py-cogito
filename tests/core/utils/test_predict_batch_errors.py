import asyncio
import unittest
from typing import Annotated, List

from pydantic import BaseModel, Field, ValidationError

from cogito import BasePredictor
from cogito.api.responses import ErrorResponse
from cogito.core.exceptions import WorkerPredictionError
from cogito.core.utils import (
    batch_item_responses,
    get_predictor_batch_return_type,
    run_predict_batch,
)


class Item(BaseModel):
    text: str


class Result(BaseModel):
    length: int


class SyncErrorBatch(BasePredictor):
    async def setup(self):
        pass

    def predict(self, text: str) -> Result:
        return Result(length=len(text))

    def predict_batch(self, inputs: List[Item]) -> List[Result]:
        return [
            ValueError(f"bad {item.text}") if item.text == "bad" else Result(length=1)
            for item in inputs
        ]


class AsyncErrorBatch(SyncErrorBatch):
    async def predict_batch(self, inputs: List[Item]) -> List[Result]:
        return SyncErrorBatch.predict_batch(self, inputs)


class CappedBatch(SyncErrorBatch):
    def predict_batch(
        self, inputs: List[Item]
    ) -> Annotated[List[Result], Field(max_length=2)]:
        return []


class AnyBatch(SyncErrorBatch):
    def predict_batch(self, inputs: List[Item]):
        return []


class CannotRaise(Exception):
    """An exception never raised, so it has no traceback."""


def run(predictor, inputs):
    return asyncio.run(run_predict_batch(predictor, inputs))


def raised(error: Exception) -> Exception:
    try:
        raise error
    except Exception as e:
        return e


class TestOverrideReturnsItemErrors(unittest.TestCase):
    def test_an_exception_returned_for_an_item_keeps_the_others(self):
        for predictor_class in (SyncErrorBatch, AsyncErrorBatch):
            with self.subTest(predictor=predictor_class.__name__):
                inputs = [Item(text="a"), Item(text="bad"), Item(text="c")]

                results = run(predictor_class(), inputs)

                self.assertEqual(results[0], Result(length=1))
                self.assertIsInstance(results[1], ValueError)
                self.assertEqual(results[2], Result(length=1))

    def test_failed_items_map_to_individual_error_responses(self):
        inputs = [Item(text="a"), Item(text="bad")]

        responses = batch_item_responses(run(SyncErrorBatch(), inputs))

        self.assertEqual(
            responses, [Result(length=1), ErrorResponse(message="bad bad")]
        )


class TestBatchItemResponses(unittest.TestCase):
    def test_results_pass_through_in_order(self):
        results = [Result(length=1), {"a": 1}, None]

        self.assertEqual(batch_item_responses(results), results)

    def test_traceback_only_when_requested(self):
        error = raised(ValueError("boom"))

        with self.assertLogs(level="ERROR"):
            hidden, shown = (
                batch_item_responses([error], return_traceback=flag)[0]
                for flag in (False, True)
            )

        self.assertEqual(hidden, ErrorResponse(message="boom"))
        self.assertEqual(shown.message, "boom")
        self.assertIn("ValueError: boom", shown.traceback)
        self.assertIn("in raised", shown.traceback)

    def test_returned_exception_without_traceback(self):
        with self.assertLogs(level="ERROR"):
            (response,) = batch_item_responses(
                [CannotRaise("never raised")], return_traceback=True
            )

        self.assertEqual(response.message, "never raised")
        self.assertIn("CannotRaise: never raised", response.traceback)

    def test_worker_prediction_error_keeps_its_message_and_traceback(self):
        error = WorkerPredictionError("Remote", "worker boom", "Traceback: remote")

        with self.assertLogs(level="ERROR") as logs:
            (response,) = batch_item_responses([error], return_traceback=True)

        self.assertEqual(
            response,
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


class TestBatchResponseAcceptsItemErrors(unittest.TestCase):
    def test_mixed_list_validates(self):
        model = get_predictor_batch_return_type(SyncErrorBatch())

        response = model(
            inference_time_seconds=0.1,
            result=[Result(length=1), ErrorResponse(message="bad")],
        )

        self.assertEqual(response.result[1], ErrorResponse(message="bad"))
        self.assertEqual(response.result[0], Result(length=1))

    def test_items_are_still_validated(self):
        model = get_predictor_batch_return_type(SyncErrorBatch())

        with self.assertRaises(ValidationError):
            model(inference_time_seconds=0.1, result=["not a result"])

    def test_annotated_constraints_are_kept(self):
        model = get_predictor_batch_return_type(CappedBatch())
        errors = [ErrorResponse(message="bad")]

        self.assertEqual(
            model(inference_time_seconds=0.1, result=errors * 2).result, errors * 2
        )
        with self.assertRaises(ValidationError):
            model(inference_time_seconds=0.1, result=errors * 3)

    def test_unannotated_override_accepts_errors(self):
        model = get_predictor_batch_return_type(AnyBatch())

        response = model(
            inference_time_seconds=0.1, result=[ErrorResponse(message="x")]
        )

        self.assertEqual(response.result, [ErrorResponse(message="x")])


if __name__ == "__main__":
    unittest.main()
