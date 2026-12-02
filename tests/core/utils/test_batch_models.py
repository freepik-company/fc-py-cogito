import typing
import unittest
from typing import Annotated, List

from pydantic import BaseModel, Field, ValidationError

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


def ok(*results):
    """Batch response items for successful results."""
    return [{"status": "ok", "result": result} for result in results]


def results_of(response):
    return [item.result for item in response.result]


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
                self.assertIs(typing.get_origin(annotation), list)

                response = response_model(
                    inference_time_seconds=0.1, result=ok({"length": 1})
                )
                self.assertEqual(results_of(response), [Result(length=1)])
                with self.assertRaises(ValidationError):
                    response_model(inference_time_seconds=0.1, result=ok({"wrong": 1}))
                with self.assertRaises(ValidationError):
                    response_model(
                        inference_time_seconds=0.1, result=ok({"length": 1})[0]
                    )

    def test_response_model_takes_the_given_name(self):
        response_model = get_predictor_batch_return_type(AsyncBatch(), name="Sdxl")

        self.assertEqual(response_model.__name__, "SdxlBatchResponse")


class PredictOnly(BasePredictor):
    async def setup(self):
        pass

    def predict(self, text: str) -> Result:
        return Result(length=len(text))


class InheritedSyncBatch(SyncBatch):
    pass


class PositiveSyncBatch(PredictOnly):
    def predict_batch(self, inputs: List[Item]) -> List[Annotated[int, Field(gt=0)]]:
        return [len(item.text) for item in inputs]


class PositiveAsyncBatch(PredictOnly):
    async def predict_batch(
        self, inputs: List[Item]
    ) -> List[Annotated[int, Field(gt=0)]]:
        return [len(item.text) for item in inputs]


class AnnotatedMaxLengthBatch(PredictOnly):
    def predict_batch(
        self, inputs: Annotated[List[Item], Field(max_length=2)]
    ) -> List[Result]:
        return [Result(length=len(item.text)) for item in inputs]


class DefaultMaxLengthBatch(PredictOnly):
    async def predict_batch(
        self, inputs: List[Item] = Field(..., max_length=2)
    ) -> List[Result]:
        return [Result(length=len(item.text)) for item in inputs]


class NonEmptyItemsBatch(PredictOnly):
    def predict_batch(
        self, inputs: List[Annotated[str, Field(min_length=1)]]
    ) -> List[int]:
        return [len(text) for text in inputs]


class TestBatchModelConstraints(unittest.TestCase):
    def test_response_model_keeps_annotated_result_constraints(self):
        for predictor_class in (PositiveSyncBatch, PositiveAsyncBatch):
            with self.subTest(predictor=predictor_class.__name__):
                response_model = get_predictor_batch_return_type(predictor_class())

                response = response_model(inference_time_seconds=0.1, result=ok(1, 2))
                self.assertEqual(results_of(response), [1, 2])
                with self.assertRaises(ValidationError):
                    response_model(inference_time_seconds=0.1, result=ok(1, -1))

    def test_request_model_rejects_a_batch_over_max_length(self):
        for predictor_class in (AnnotatedMaxLengthBatch, DefaultMaxLengthBatch):
            with self.subTest(predictor=predictor_class.__name__):
                _, request_model = create_batch_request_model(
                    f"predict:{predictor_class.__name__}",
                    predictor_class().predict_batch,
                )

                request = request_model(inputs=[{"text": "a"}, {"text": "b"}])
                self.assertEqual(len(request.inputs), 2)
                with self.assertRaises(ValidationError):
                    request_model(inputs=[{"text": "a"}] * 3)
                with self.assertRaises(ValidationError):
                    request_model()

    def test_request_model_keeps_annotated_item_constraints(self):
        _, request_model = create_batch_request_model(
            "predict:NonEmptyItemsBatch", NonEmptyItemsBatch().predict_batch
        )

        self.assertEqual(request_model(inputs=["ok"]).inputs, ["ok"])
        with self.assertRaises(ValidationError):
            request_model(inputs=[""])


class TestBatchModelsNeedAnOverride(unittest.TestCase):
    def test_both_builders_reject_the_base_method(self):
        predictor = PredictOnly()

        with self.assertRaisesRegex(TypeError, "does not override predict_batch"):
            create_batch_request_model("predict:PredictOnly", predictor.predict_batch)
        with self.assertRaisesRegex(TypeError, "does not override predict_batch"):
            get_predictor_batch_return_type(predictor)

    def test_both_builders_accept_an_inherited_override(self):
        predictor = InheritedSyncBatch()

        _, request_model = create_batch_request_model(
            "predict:InheritedSyncBatch", predictor.predict_batch
        )
        response_model = get_predictor_batch_return_type(predictor)

        self.assertEqual(request_model.__name__, "InheritedSyncBatchBatchRequest")
        self.assertEqual(request_model.model_fields["inputs"].annotation, List[Item])
        self.assertEqual(response_model.__name__, "InheritedSyncBatchBatchResponse")
        response = response_model(inference_time_seconds=0.1, result=ok({"length": 2}))
        self.assertEqual(results_of(response), [Result(length=2)])


if __name__ == "__main__":
    unittest.main()
