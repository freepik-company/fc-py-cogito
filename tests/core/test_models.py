import asyncio
import inspect
import unittest
from typing import List

from pydantic import BaseModel

from cogito import BasePredictor


class Item(BaseModel):
    text: str


class Result(BaseModel):
    length: int


class PredictOnly(BasePredictor):
    async def setup(self):
        pass

    def predict(self, text: str) -> Result:
        return Result(length=len(text))


class SyncBatch(PredictOnly):
    def predict_batch(self, inputs: List[Item]) -> List[Result]:
        return [Result(length=len(item.text)) for item in inputs]


class AsyncBatch(PredictOnly):
    async def predict_batch(self, inputs: List[Item]) -> List[Result]:
        return [Result(length=len(item.text)) for item in inputs]


class TestPredictBatch(unittest.TestCase):
    def test_predictor_without_predict_batch_still_works(self):
        predictor = PredictOnly()

        self.assertEqual(predictor.predict(text="abc"), Result(length=3))
        with self.assertRaises(NotImplementedError):
            predictor.predict_batch([Item(text="abc")])

    def test_sync_override_returns_one_result_per_input(self):
        predictor = SyncBatch()

        self.assertFalse(inspect.iscoroutinefunction(predictor.predict_batch))
        results = predictor.predict_batch([Item(text="a"), Item(text="abc")])
        self.assertEqual(results, [Result(length=1), Result(length=3)])

    def test_async_override_returns_one_result_per_input(self):
        predictor = AsyncBatch()

        self.assertTrue(inspect.iscoroutinefunction(predictor.predict_batch))
        results = asyncio.run(
            predictor.predict_batch([Item(text="a"), Item(text="abc")])
        )
        self.assertEqual(results, [Result(length=1), Result(length=3)])


if __name__ == "__main__":
    unittest.main()
