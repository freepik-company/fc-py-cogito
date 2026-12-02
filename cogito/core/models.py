from abc import ABC, abstractmethod
from typing import Any, Awaitable, List, Union


class BasePredictor(ABC):
    @abstractmethod
    def predict(self, **kwargs) -> Any:
        pass

    def predict_batch(
        self, inputs: List[Any]
    ) -> Union[List[Any], Awaitable[List[Any]]]:
        """Optional: predict a batch of inputs in one call.

        Override it as ``def`` or ``async def``. It receives a list of
        validated inputs, one per item, and must return a list with one result
        per input, in the same order and of the same length. An item that
        fails may be returned as an Exception instance, its error, without
        failing the rest of the batch, unless that error fails the whole batch
        (see cogito.core.utils.fails_the_batch). Its type hints
        drive the batch request and response models, as predict()'s do, e.g.
        ``async def predict_batch(self, inputs: List[Item]) -> List[Result]``.
        """
        raise NotImplementedError

    @abstractmethod
    async def setup(self):
        pass


class BaseTrainer(ABC):
    @abstractmethod
    def train(self, **kwargs) -> Any:
        pass

    @abstractmethod
    async def setup(self):
        pass
