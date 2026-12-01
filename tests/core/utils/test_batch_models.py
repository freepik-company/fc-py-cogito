import typing
import unittest
from typing import List

from pydantic import BaseModel, ValidationError

from cogito import BasePredictor
from cogito.api.responses import ResultResponse
from cogito.core.utils import (
    create_batch_request_model,
    get_predictor_batch_return_type,
)


class Item(BaseModel):
    text: str


class Result(BaseModel):
    length: int


class SyncBatch(BasePredictor):
    async def setup(self):
        pass

    def predict(self, text: str) -> Result:
        return Result(length=len(text))

    def predict_batch(self, inputs: List[Item]) -> List[Result]:
        return [Result(length=len(item.text)) for item in inputs]


class AsyncBatch(BasePredictor):
    async def setup(self):
        pass

    async def predict(self, text: str) -> Result:
        return Result(length=len(text))

    async def predict_batch(self, inputs: List[Item]) -> List[Result]:
        return [Result(length=len(item.text)) for item in inputs]


class TestBatchModels(unittest.TestCase):
    PREDICTORS = (SyncBatch, AsyncBatch)

    def test_request_model_validates_the_custom_input_type(self):
        for predictor_class in self.PREDICTORS:
            with self.subTest(predictor=predictor_class.__name__):
                name = predictor_class.__name__
                class_name, request_model = create_batch_request_model(
                    f"predict:{name}", predictor_class().predict_batch
                )

                self.assertEqual(class_name, name)
                self.assertEqual(request_model.__name__, f"{name}BatchRequest")
                self.assertEqual(
                    request_model.model_fields["inputs"].annotation, List[Item]
                )

                request = request_model(inputs=[{"text": "a"}, {"text": "abc"}])
                self.assertEqual(request.inputs, [Item(text="a"), Item(text="abc")])
                with self.assertRaises(ValidationError):
                    request_model(inputs=[{"wrong": "a"}])
                with self.assertRaises(ValidationError):
                    request_model()

    def test_response_model_validates_the_override_return_type(self):
        for predictor_class in self.PREDICTORS:
            with self.subTest(predictor=predictor_class.__name__):
                name = predictor_class.__name__
                response_model = get_predictor_batch_return_type(predictor_class())

                self.assertTrue(issubclass(response_model, ResultResponse))
                self.assertEqual(response_model.__name__, f"{name}BatchResponse")
                annotation = response_model.model_fields["result"].annotation
                self.assertEqual(annotation, List[Result])
                self.assertNotIn(
                    typing.get_origin(annotation),
                    (typing.Awaitable, typing.Union, typing.Coroutine),
                )

                response = response_model(
                    inference_time_seconds=0.1, result=[{"length": 1}]
                )
                self.assertEqual(response.result, [Result(length=1)])
                with self.assertRaises(ValidationError):
                    response_model(inference_time_seconds=0.1, result=[{"wrong": 1}])
                with self.assertRaises(ValidationError):
                    response_model(inference_time_seconds=0.1, result={"length": 1})

    def test_response_model_takes_the_given_name(self):
        response_model = get_predictor_batch_return_type(AsyncBatch(), name="Sdxl")

        self.assertEqual(response_model.__name__, "SdxlBatchResponse")


if __name__ == "__main__":
    unittest.main()
