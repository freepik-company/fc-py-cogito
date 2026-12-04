import asyncio
import functools
import inspect
import logging
from typing import Any, Awaitable, Callable, List, Optional, Tuple, Union

from cogito.core.exceptions import BatcherClosedError, BatcherQueueFullError

_logger = logging.getLogger(__name__)

BatchCallable = Callable[[List[Any]], Union[List[Any], Awaitable[List[Any]]]]

# Told of each batch about to run: how long each of its submissions waited in
# the queue, in seconds, in batch order.
BatchObserver = Callable[[List[float]], None]

_Entry = Tuple[Any, asyncio.Future, float]


class BatchError(RuntimeError):
    """
    A batch failed. Each caller of the batch gets its own BatchError, whose
    __cause__ is what predict_batch raised.
    """


# Queued by aclose(drain=True): the consumer dispatches what is ahead of it, then
# stops.
_STOP = object()


class Batcher:
    """
    Group concurrent submissions into batches for one batch callable.

    A batch is dispatched when it holds max_batch_size items, or max_wait_ms after
    its first item was submitted, whichever comes first. Batches run one at a
    time, in submission order, and each caller gets the result at its position.

    predict_batch is any callable taking a list of items and returning a list of
    results of the same length and order:

    - an ``async def`` (or a ``functools.partial`` of one, or an object with an
      ``async def __call__``) runs on the event loop;
    - anything else is a blocking function and runs in a worker thread, so it
      does not block the event loop. If it returns an awaitable, that is awaited
      on the event loop, but the call itself has no running loop: it must not
      call ``asyncio.get_running_loop()``, ``create_task()`` and the like.

    Only those two kinds are supported: a sync callable that needs the running
    loop to build its awaitable fails its batch.

    Whatever it raises, a cancellation, SystemExit or KeyboardInterrupt included,
    fails that batch only: each of its callers gets a BatchError chained to it,
    and the next batch runs as usual. A SystemExit or KeyboardInterrupt raised on
    the event loop's thread (not in the worker thread of a blocking callable) may
    be a real Ctrl+C or exit: it fails the batch and the queue, then stops the
    loop.

    With max_queue_size, at most max_batch_size + max_queue_size submissions are
    in flight: one batch plus that many waiting for the next ones. Beyond that,
    submit() raises BatcherQueueFullError at once (answered with 429 when the
    batcher runs in the server process) instead of letting the latency grow
    without bound. A submission stops counting as soon as its caller gets the
    result, fails or is cancelled. Without it, the queue has no bound.

    The entries of callers cancelled while queued are dropped from the queue
    when a submit finds the queue holding twice as many entries as submissions
    in flight, so callers that time out and retry while a batch hangs cannot
    grow it, or keep their items in memory, without bound, with or without
    max_queue_size. With it, the queue stays under
    2 * (max_batch_size + max_queue_size) entries. A caller
    cancelled once its batch is running frees its slot while predict_batch
    still works on its item: the work under way may exceed the capacity by up to
    max_batch_size items, the running batch.

    It does not depend on FastAPI. It runs on the event loop submit() is awaited
    on, in-process or inside a worker. Once that loop is closed, or its consumer
    has stopped, the next submit() starts over on the caller's loop; while it is
    still running, submit() from another loop raises RuntimeError.

    on_batch, if given, is called on the event loop right before each batch
    runs, with how long each of its submissions waited in the queue, in seconds:
    from submit() to the dispatch of its batch. A submission cancelled while
    queued is not in it. It must not block; whatever it raises is logged and
    ignored, so it never fails a batch.
    """

    def __init__(
        self,
        predict_batch: BatchCallable,
        *,
        max_batch_size: int,
        max_wait_ms: float,
        max_queue_size: Optional[int] = None,
        on_batch: Optional[BatchObserver] = None,
    ):
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be at least 1")
        if max_wait_ms < 0:
            raise ValueError("max_wait_ms must not be negative")
        if max_queue_size is not None and max_queue_size < 1:
            raise ValueError("max_queue_size must be at least 1")
        self._predict_batch = predict_batch
        self._is_async = inspect.iscoroutinefunction(
            predict_batch
        ) or inspect.iscoroutinefunction(getattr(type(predict_batch), "__call__", None))
        self._max_batch_size = max_batch_size
        self._max_wait = max_wait_ms / 1000
        self._capacity = (
            None if max_queue_size is None else max_batch_size + max_queue_size
        )
        self._in_flight = 0
        self._on_batch = on_batch
        self._name = _callable_name(predict_batch)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._queue: Optional[asyncio.Queue] = None
        self._consumer: Optional[asyncio.Task] = None
        self._closed = False

    async def submit(self, item: Any) -> Any:
        """Add item to the next batch and return its result."""
        if self._closed:
            raise BatcherClosedError("The batcher is closed")
        loop = asyncio.get_running_loop()
        if self._loop is not loop and self._is_running():
            raise RuntimeError("The batcher runs on another event loop")
        if self._loop is not loop or self._consumer.done():
            self._start(loop)
        if self._capacity is not None and self._in_flight >= self._capacity:
            raise BatcherQueueFullError(self._name)
        if self._queue.qsize() >= 2 * max(self._in_flight, 1):
            self._drop_cancelled()
        future = loop.create_future()
        self._queue.put_nowait((item, future, loop.time()))
        self._in_flight += 1
        try:
            return await future
        finally:
            self._in_flight -= 1

    async def aclose(self, drain: bool = True, timeout: Optional[float] = None) -> None:
        """
        Stop the batcher; later submissions raise BatcherClosedError.

        With drain, the running batch and the queued submissions are dispatched
        first, for up to timeout seconds if given. Without it, or once the
        timeout expires, they raise BatcherClosedError at once, although a blocking
        predict_batch already running in its thread still runs to the end.
        """
        if self._is_running() and self._loop is not asyncio.get_running_loop():
            raise RuntimeError("The batcher runs on another event loop")
        self._closed = True
        if not self._is_running():
            return
        if drain:
            self._queue.put_nowait(_STOP)
            # wait() does not raise what the consumer raised: _log_stop logs it.
            await asyncio.wait({self._consumer}, timeout=timeout)
        if not self._consumer.done():
            self._consumer.cancel()
            await asyncio.wait({self._consumer})
        # A consumer cancelled before its first step never ran its finally.
        self._fail_pending([], None)

    async def __aenter__(self) -> "Batcher":
        return self

    async def __aexit__(self, exc_type: Any, *exc_info: Any) -> None:
        # A body that failed or was cancelled, e.g. on shutdown, does not wait
        # for the queued work.
        await self.aclose(drain=exc_type is None)

    def _is_running(self) -> bool:
        return (
            self._consumer is not None
            and not self._consumer.done()
            and not self._loop.is_closed()
        )

    def _drop_cancelled(self) -> None:
        """
        Take the entries of callers cancelled while queued off the queue.

        A cancelled caller frees its slot at once, but its entry, and the item it
        holds, stays queued until the consumer reaches it: while a batch hangs
        and callers time out and retry, they would pile up without bound. It
        runs once the queue holds at least twice the submissions in flight, and
        the live entries are at most those, so it drops at least as many entries
        as it keeps: each entry is dropped once, so the cost per submission is
        constant (each sweep is charged to the entries it drops). The bound is
        checked at submission time only: right after a submit the queue holds
        fewer than twice the submissions in flight, plus one, but a later
        cancellation lowers the count without sweeping, so the queue can exceed
        it until the next submit (it never grows in between).
        """
        kept = []
        while not self._queue.empty():
            entry = self._queue.get_nowait()
            if entry is _STOP or not entry[1].done():
                kept.append(entry)
        # In order. A consumer woken for an entry dropped here finds the queue
        # empty and waits again.
        for entry in kept:
            self._queue.put_nowait(entry)

    def _start(self, loop: asyncio.AbstractEventLoop) -> None:
        # Whatever a previous loop left queued belongs to that loop: its consumer
        # failed it when it stopped, or the loop is gone.
        self._loop = loop
        self._queue = asyncio.Queue()
        self._consumer = loop.create_task(self._consume())
        self._consumer.add_done_callback(_log_stop)

    async def _consume(self) -> None:
        batch: List[_Entry] = []
        cause: Optional[BaseException] = None
        try:
            while True:
                entry = await self._queue.get()
                if entry is _STOP:
                    return
                if entry[1].done():
                    # Its caller was cancelled while it was queued.
                    continue
                batch = [entry]
                stop = await self._fill(batch)
                batch = [entry for entry in batch if not entry[1].done()]
                if batch:
                    await self._dispatch(batch)
                batch = []
                if stop:
                    return
        except BaseException as e:
            cause = e
            raise
        finally:
            # Stopped by aclose() or by the shutdown of its loop: nobody would
            # resolve these futures any more.
            self._fail_pending(batch, cause)

    def _fail_pending(
        self, batch: List[_Entry], cause: Optional[BaseException]
    ) -> None:
        pending = [future for _, future, _ in batch]
        while not self._queue.empty():
            entry = self._queue.get_nowait()
            if entry is not _STOP:
                pending.append(entry[1])
        for future in pending:
            if not future.done():
                error = BatcherClosedError("The batcher stopped")
                error.__cause__ = cause
                future.set_exception(error)

    async def _fill(self, batch: List[_Entry]) -> bool:
        """Add entries to batch until it is due; True if it reached _STOP."""
        loop = asyncio.get_running_loop()
        deadline = batch[0][2] + self._max_wait
        while len(batch) < self._max_batch_size:
            if not self._queue.empty():
                entry = self._queue.get_nowait()
            else:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    return False
                entry = await self._get(remaining)
                if entry is None:
                    return False
            if entry is _STOP:
                return True
            if not entry[1].done():
                # A caller cancelled while queued takes no slot in the batch.
                batch.append(entry)
        return False

    async def _get(self, timeout: float) -> Optional[Any]:
        """
        The next queued entry, or None after timeout.

        Not wait_for(): before Python 3.12 it returns the item instead of raising
        when it is cancelled just after the get finished, and the cancellation
        that aclose() sent would be lost.
        """
        getter = asyncio.ensure_future(self._queue.get())
        try:
            await asyncio.wait({getter}, timeout=timeout)
        except asyncio.CancelledError:
            getter.cancel()
            if getter.done() and not getter.cancelled():
                # Already taken off the queue: give it back for the cleanup.
                self._queue.put_nowait(getter.result())
            raise
        if getter.done():
            return getter.result()
        # A cancelled get leaves its item on the queue.
        getter.cancel()
        return None

    async def _dispatch(self, batch: List[_Entry]) -> None:
        items = [item for item, _, _ in batch]
        self._observe(batch)
        # The callable runs in its own task, so a CancelledError it raises fails
        # this batch only, while a cancellation of the consumer itself (aclose or
        # the shutdown of its loop) still stops it: wait() raises it here.
        call = asyncio.ensure_future(self._call(items))
        try:
            await asyncio.wait({call})
        except asyncio.CancelledError:
            call.cancel()
            raise
        failed, value, in_thread = call.result()
        if not failed:
            for (_, future, _), result in zip(batch, value):
                if not future.done():
                    future.set_result(result)
            return
        # Logged once here, with its traceback: its callers log it briefly.
        _logger.error(
            "predict_batch raised %s for a batch of %d",
            type(value).__name__,
            len(batch),
            exc_info=(type(value), value, value.__traceback__),
        )
        for _, future, _ in batch:
            if not future.done():
                # One exception per caller, so their tracebacks do not pile up on
                # a shared one. Never the original: a CancelledError, SystemExit
                # or KeyboardInterrupt raised in a caller's task would stop the
                # event loop and every other request with it.
                error = BatchError(f"predict_batch raised {type(value).__name__}")
                error.__cause__ = value
                future.set_exception(error)
        if isinstance(value, (SystemExit, KeyboardInterrupt)) and not in_thread:
            # Raised on the loop's thread, it may be a real Ctrl+C or exit rather
            # than the callable's: once its callers know, let it stop the loop.
            raise value

    def _observe(self, batch: List[_Entry]) -> None:
        if self._on_batch is None:
            return
        now = asyncio.get_running_loop().time()
        try:
            self._on_batch([now - submitted for _, _, submitted in batch])
        except (Exception, asyncio.CancelledError):
            # A CancelledError of its own must not cancel the consumer.
            _logger.warning(
                "on_batch raised for a batch of %d", len(batch), exc_info=True
            )

    async def _call(self, items: List[Any]) -> Tuple[bool, Any, bool]:
        """
        Run the callable: (failed, its results or what it raised, whether it
        raised in the worker thread of a blocking callable).

        It returns what the callable raised instead of raising it: a SystemExit
        or KeyboardInterrupt escaping a task stops the event loop.
        """
        try:
            if self._is_async:
                results = await self._predict_batch(items)
            else:
                try:
                    results = await asyncio.to_thread(self._predict_batch, items)
                except (SystemExit, KeyboardInterrupt) as e:
                    return True, e, True
            if inspect.isawaitable(results):
                results = await results
            if len(results) != len(items):
                raise RuntimeError(
                    f"predict_batch returned {len(results)} results "
                    f"for {len(items)} inputs"
                )
            return False, results, False
        except BaseException as e:
            return True, e, False


def _callable_name(predict_batch: BatchCallable) -> str:
    func = predict_batch
    while isinstance(func, functools.partial):
        func = func.func
    return getattr(func, "__qualname__", type(func).__qualname__)


def _log_stop(consumer: asyncio.Task) -> None:
    # Retrieving the exception also spares "Task exception was never retrieved".
    if not consumer.cancelled() and consumer.exception() is not None:
        _logger.error("The batcher stopped unexpectedly", exc_info=consumer.exception())
