import asyncio
import threading
import unittest
from typing import List

from pydantic import BaseModel, Field, ValidationError

from cogito import BasePredictor
from cogito.core.utils import (
    _predict_request_model,
    create_request_model,
    overrides_predict_batch,
    run_predict_batch,
)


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


class AsyncPredict(SyncPredict):
    async def predict(self, text: str) -> Result:
        self.predict_calls.append(text)
        await asyncio.sleep(0)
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


class InheritedBatch(SyncBatch):
    pass


class FailingPredict(SyncPredict):
    def predict(self, text: str) -> Result:
        if text == "boom":
            raise ValueError("boom")
        return super().predict(text)


class ThreadRecordingPredict(SyncPredict):
    def predict(self, text: str) -> Result:
        self.predict_calls.append(threading.get_ident())
        return Result(length=len(text))


class ThreadRecordingBatch(SyncBatch):
    def predict_batch(self, inputs: List[Item]) -> List[Result]:
        self.batch_calls.append(threading.get_ident())
        return [Result(length=len(item.text)) for item in inputs]


class AwaitableReturningPredict(SyncPredict):
    """A def predict that returns an awaitable, as a sync decorator would."""

    def predict(self, text: str):
        async def predict():
            return Result(length=len(text))

        return predict()


class AwaitableReturningBatch(SyncBatch):
    def predict_batch(self, inputs: List[Item]):
        async def predict_batch():
            return [Result(length=len(item.text)) for item in inputs]

        return predict_batch()


class DefaultedPredict(SyncPredict):
    def predict(self, text: str = Field("default"), times: int = 1) -> Result:
        self.predict_calls.append((text, times))
        return Result(length=len(text) * times)


class FunctionArgPredict(SyncPredict):
    def predict(self, function: str) -> Result:
        return Result(length=len(function))


class ShortBatch(SyncBatch):
    def predict_batch(self, inputs: List[Item]) -> List[Result]:
        return [Result(length=0)]


class TupleBatch(SyncBatch):
    def predict_batch(self, inputs: List[Item]):
        return tuple(Result(length=0) for _ in inputs)


class DictBatch(SyncBatch):
    def predict_batch(self, inputs: List[Item]):
        return {index: Result(length=0) for index, _ in enumerate(inputs)}


class StrBatch(SyncBatch):
    def predict_batch(self, inputs: List[Item]):
        return "ab"


def run_on_loop(predictor, inputs):
    async def main():
        return threading.get_ident(), await run_predict_batch(predictor, inputs)

    return asyncio.run(main())


def run(predictor, inputs):
    return asyncio.run(run_predict_batch(predictor, inputs))


class TestOverridesPredictBatch(unittest.TestCase):
    def test_predict_only_does_not_override(self):
        self.assertFalse(overrides_predict_batch(SyncPredict()))
        self.assertFalse(overrides_predict_batch(AsyncPredict()))

    def test_sync_async_and_inherited_overrides_are_detected(self):
        for predictor_class in (SyncBatch, AsyncBatch, InheritedBatch):
            with self.subTest(predictor=predictor_class.__name__):
                self.assertTrue(overrides_predict_batch(predictor_class()))


class TestFallbackToPredict(unittest.TestCase):
    def test_sync_predict_is_called_once_per_input_in_order(self):
        predictor = SyncPredict()

        results = run(predictor, [{"text": "abc"}, {"text": "a"}, {"text": "ab"}])

        self.assertEqual(
            results, [Result(length=3), Result(length=1), Result(length=2)]
        )
        self.assertEqual(predictor.predict_calls, ["abc", "a", "ab"])

    def test_async_predict_is_awaited_once_per_input_in_order(self):
        predictor = AsyncPredict()

        results = run(predictor, [{"text": "abc"}, {"text": "a"}])

        self.assertEqual(results, [Result(length=3), Result(length=1)])
        self.assertEqual(predictor.predict_calls, ["abc", "a"])

    def test_inputs_may_be_request_models(self):
        predictor = SyncPredict()
        _, request_model = create_request_model(
            "predict:SyncPredict", predictor.predict
        )

        results = run(predictor, [request_model(text="abcd"), request_model(text="")])

        self.assertEqual(results, [Result(length=4), Result(length=0)])

    def test_predict_may_take_a_parameter_named_function(self):
        self.assertEqual(
            run(FunctionArgPredict(), [{"function": "abc"}]), [Result(length=3)]
        )

    def test_empty_batch_calls_nothing(self):
        predictor = SyncPredict()

        self.assertEqual(run(predictor, []), [])
        self.assertEqual(predictor.predict_calls, [])

    def test_predict_error_becomes_the_result_of_its_item(self):
        predictor = FailingPredict()

        results = run(predictor, [{"text": "a"}, {"text": "boom"}, {"text": "cd"}])

        self.assertEqual(results[0], Result(length=1))
        self.assertIsInstance(results[1], ValueError)
        self.assertEqual(str(results[1]), "boom")
        self.assertEqual(results[2], Result(length=2))
        self.assertEqual(predictor.predict_calls, ["a", "cd"])


class TestPredictBatchOverride(unittest.TestCase):
    def test_override_gets_the_whole_batch_and_predict_is_not_called(self):
        for predictor_class in (SyncBatch, AsyncBatch, InheritedBatch):
            with self.subTest(predictor=predictor_class.__name__):
                predictor = predictor_class()
                inputs = [Item(text="a"), Item(text="abc")]

                results = run(predictor, inputs)

                self.assertEqual(results, [Result(length=10), Result(length=30)])
                self.assertEqual(predictor.batch_calls, [inputs])
                self.assertEqual(predictor.predict_calls, [])


class TestMappingInputsAreValidated(unittest.TestCase):
    def test_field_defaults_and_coercion_apply_to_mappings(self):
        predictor = DefaultedPredict()

        results = run(predictor, [{}, {"text": "ab", "times": "3"}])

        self.assertEqual(results, [Result(length=7), Result(length=6)])
        self.assertEqual(predictor.predict_calls, [("default", 1), ("ab", 3)])

    def test_missing_required_field_raises_a_validation_error(self):
        predictor = SyncPredict()

        with self.assertRaises(ValidationError):
            run(predictor, [{"text": "a"}, {}])
        self.assertEqual(predictor.predict_calls, [])

    def test_request_model_is_built_only_for_mappings_and_once_per_class(self):
        predictor = SyncPredict()
        _, request_model = create_request_model(
            "predict:SyncPredict", predictor.predict
        )
        _predict_request_model.cache_clear()

        run(predictor, [request_model(text="a")])
        self.assertEqual(_predict_request_model.cache_info().currsize, 0)

        run(predictor, [{"text": "a"}, {"text": "b"}])
        run(SyncPredict(), [{"text": "c"}])
        info = _predict_request_model.cache_info()
        self.assertEqual((info.misses, info.currsize), (1, 1))


class TestOverrideResultLength(unittest.TestCase):
    def test_a_tuple_result_is_accepted_as_a_list(self):
        results = run(TupleBatch(), [Item(text="a"), Item(text="b")])

        self.assertEqual(results, [Result(length=0), Result(length=0)])

    def test_wrong_length_or_non_sequence_result_raises(self):
        cases = [
            (ShortBatch, "got 1 results for 2 inputs"),
            (DictBatch, "got dict"),
            (StrBatch, "got str"),
        ]
        for predictor_class, message in cases:
            with self.subTest(predictor=predictor_class.__name__):
                with self.assertRaisesRegex(ValueError, message):
                    run(predictor_class(), [Item(text="a"), Item(text="b")])


class TestSyncCodeAndAwaitables(unittest.TestCase):
    def test_sync_predict_runs_off_the_event_loop_thread(self):
        predictor = ThreadRecordingPredict()

        loop_thread, results = run_on_loop(predictor, [{"text": "a"}, {"text": "ab"}])

        self.assertEqual(results, [Result(length=1), Result(length=2)])
        self.assertEqual(len(predictor.predict_calls), 2)
        self.assertNotIn(loop_thread, predictor.predict_calls)

    def test_sync_override_runs_off_the_event_loop_thread(self):
        predictor = ThreadRecordingBatch()

        loop_thread, results = run_on_loop(predictor, [Item(text="abc")])

        self.assertEqual(results, [Result(length=3)])
        self.assertEqual(len(predictor.batch_calls), 1)
        self.assertNotIn(loop_thread, predictor.batch_calls)

    def test_awaitable_results_of_def_methods_are_awaited(self):
        self.assertEqual(
            run(AwaitableReturningPredict(), [{"text": "ab"}]), [Result(length=2)]
        )
        self.assertEqual(
            run(AwaitableReturningBatch(), [Item(text="abcd")]), [Result(length=4)]
        )


if __name__ == "__main__":
    unittest.main()
