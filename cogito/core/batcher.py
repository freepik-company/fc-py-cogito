import asyncio
import inspect
from typing import Any, Awaitable, Callable, List, Optional, Tuple, Union

BatchCallable = Callable[[List[Any]], Union[List[Any], Awaitable[List[Any]]]]


class Batcher:
    """
    Group concurrent submissions into batches for one batch callable.

    A batch is dispatched when it holds max_batch_size items, or max_wait_ms after
    its first item was submitted, whichever comes first. Batches run one at a
    time, in submission order, and each caller gets the result at its position.

    predict_batch is any callable taking a list of items and returning a list of
    results of the same length and order: a ``def`` (run in a thread so the event
    loop is not blocked), an ``async def``, or a callable returning an awaitable.
    If it raises, every caller of that batch gets the exception.

    It does not depend on FastAPI: it runs on whatever event loop submit() is
    first awaited on, in-process or inside a worker.
    """

    def __init__(
        self,
        predict_batch: BatchCallable,
        *,
        max_batch_size: int,
        max_wait_ms: float,
    ):
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be at least 1")
        if max_wait_ms < 0:
            raise ValueError("max_wait_ms must not be negative")
        self._predict_batch = predict_batch
        self._max_batch_size = max_batch_size
        self._max_wait = max_wait_ms / 1000
        self._queue: Optional[asyncio.Queue] = None
        self._consumer: Optional[asyncio.Task] = None
        self._closed = False

    async def submit(self, item: Any) -> Any:
        """Add item to the next batch and return its result."""
        if self._closed:
            raise RuntimeError("The batcher is closed")
        loop = asyncio.get_running_loop()
        if self._consumer is None:
            self._queue = asyncio.Queue()
            self._consumer = loop.create_task(self._consume())
        future = loop.create_future()
        self._queue.put_nowait((item, future, loop.time()))
        return await future

    async def aclose(self) -> None:
        """Stop dispatching batches; pending submissions raise RuntimeError."""
        self._closed = True
        if self._consumer is None:
            return
        self._consumer.cancel()
        try:
            await self._consumer
        except asyncio.CancelledError:
            pass
        finally:
            # A consumer cancelled before its first step never ran its finally.
            self._fail_pending([])

    async def __aenter__(self) -> "Batcher":
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.aclose()

    async def _consume(self) -> None:
        batch: List[Tuple[Any, asyncio.Future, float]] = []
        try:
            while True:
                batch = [await self._queue.get()]
                await self._fill(batch)
                batch = [entry for entry in batch if not entry[1].done()]
                if batch:
                    await self._dispatch(batch)
                batch = []
        finally:
            # Cancelled by aclose(), or a BaseException escaped the batch
            # callable: nobody would resolve these futures any more.
            self._fail_pending(batch)

    def _fail_pending(self, batch: List[Tuple[Any, asyncio.Future, float]]) -> None:
        self._closed = True
        pending = [future for _, future, _ in batch]
        while not self._queue.empty():
            pending.append(self._queue.get_nowait()[1])
        for future in pending:
            if not future.done():
                future.set_exception(RuntimeError("The batcher stopped"))

    async def _fill(self, batch: List[Tuple[Any, asyncio.Future, float]]) -> None:
        loop = asyncio.get_running_loop()
        deadline = batch[0][2] + self._max_wait
        while len(batch) < self._max_batch_size:
            if not self._queue.empty():
                batch.append(self._queue.get_nowait())
                continue
            remaining = deadline - loop.time()
            if remaining <= 0:
                return
            try:
                batch.append(await asyncio.wait_for(self._queue.get(), remaining))
            except asyncio.TimeoutError:
                return

    async def _dispatch(self, batch: List[Tuple[Any, asyncio.Future, float]]) -> None:
        items = [item for item, _, _ in batch]
        try:
            results = await self._call(items)
            if len(results) != len(items):
                raise RuntimeError(
                    f"predict_batch returned {len(results)} results "
                    f"for {len(items)} inputs"
                )
        except Exception as e:
            for _, future, _ in batch:
                if not future.done():
                    future.set_exception(e)
            return
        for (_, future, _), result in zip(batch, results):
            if not future.done():
                future.set_result(result)

    async def _call(self, items: List[Any]) -> List[Any]:
        if inspect.iscoroutinefunction(self._predict_batch):
            return await self._predict_batch(items)
        results = await asyncio.to_thread(self._predict_batch, items)
        if inspect.isawaitable(results):
            results = await results
        return results
