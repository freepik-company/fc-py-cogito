import asyncio
import functools
import pickle
import threading
from typing import List

import pytest

from cogito import BasePredictor
from cogito.core.batcher import _STOP, BatchError, Batcher
from cogito.core.exceptions import (
    BatcherClosedError,
    BatcherQueueFullError,
    NoThreadsAvailableError,
)

# Generous bound for waits that should finish at once: it only fails a hang.
TIMEOUT = 5


class FakeAsyncPredictor(BasePredictor):
    def __init__(self):
        self.batches: List[List[int]] = []

    async def setup(self):
        pass

    async def predict(self, x: int) -> int:
        return x * 2

    async def predict_batch(self, inputs: List[int]) -> List[int]:
        self.batches.append(list(inputs))
        return [x * 2 for x in inputs]


class FakeSyncPredictor(BasePredictor):
    def __init__(self):
        self.batches: List[List[int]] = []

    async def setup(self):
        pass

    def predict(self, x: int) -> int:
        return x * 2

    def predict_batch(self, inputs: List[int]) -> List[int]:
        self.batches.append(list(inputs))
        return [x * 2 for x in inputs]


async def _submit_all(batcher, items):
    return await asyncio.wait_for(
        asyncio.gather(*(batcher.submit(item) for item in items)), TIMEOUT
    )


def test_flushes_when_the_batch_is_full():
    predictor = FakeAsyncPredictor()

    async def main():
        # max_wait_ms would never elapse: only the size can flush the batches.
        async with Batcher(
            predictor.predict_batch, max_batch_size=3, max_wait_ms=600_000
        ) as batcher:
            return await _submit_all(batcher, range(6))

    assert asyncio.run(main()) == [0, 2, 4, 6, 8, 10]
    assert predictor.batches == [[0, 1, 2], [3, 4, 5]]


def test_flushes_a_partial_batch_after_max_wait_ms():
    predictor = FakeAsyncPredictor()

    async def main():
        async with Batcher(
            predictor.predict_batch, max_batch_size=100, max_wait_ms=10
        ) as batcher:
            return await _submit_all(batcher, range(3))

    assert asyncio.run(main()) == [0, 2, 4]
    assert predictor.batches == [[0, 1, 2]]


def test_zero_wait_dispatches_what_is_queued():
    predictor = FakeAsyncPredictor()

    async def main():
        async with Batcher(
            predictor.predict_batch, max_batch_size=10, max_wait_ms=0
        ) as batcher:
            return await _submit_all(batcher, range(4))

    assert asyncio.run(main()) == [0, 2, 4, 6]
    assert sum(predictor.batches, []) == [0, 1, 2, 3]


def test_runs_a_sync_batch_callable_off_the_event_loop():
    predictor = FakeSyncPredictor()

    async def main():
        async with Batcher(
            predictor.predict_batch, max_batch_size=2, max_wait_ms=600_000
        ) as batcher:
            return await _submit_all(batcher, range(4))

    assert asyncio.run(main()) == [0, 2, 4, 6]
    assert predictor.batches == [[0, 1], [2, 3]]


def test_accepts_a_partial_of_an_async_function():
    predictor = FakeAsyncPredictor()

    async def run_predict_batch(predictor, inputs):
        return await predictor.predict_batch(inputs)

    async def main():
        async with Batcher(
            functools.partial(run_predict_batch, predictor),
            max_batch_size=2,
            max_wait_ms=600_000,
        ) as batcher:
            return await _submit_all(batcher, range(2))

    assert asyncio.run(main()) == [0, 2]


def test_accepts_a_sync_callable_returning_an_awaitable():
    predictor = FakeAsyncPredictor()

    async def main():
        async with Batcher(
            lambda inputs: predictor.predict_batch(inputs),
            max_batch_size=2,
            max_wait_ms=600_000,
        ) as batcher:
            return await _submit_all(batcher, range(2))

    assert asyncio.run(main()) == [0, 2]


def test_an_error_reaches_every_caller_of_the_batch_and_the_next_batch_runs():
    calls = []

    async def predict_batch(inputs):
        calls.append(list(inputs))
        if len(calls) == 1:
            raise ValueError("boom")
        return inputs

    async def main():
        async with Batcher(
            predict_batch, max_batch_size=2, max_wait_ms=600_000
        ) as batcher:
            first = await asyncio.wait_for(
                asyncio.gather(
                    batcher.submit(1), batcher.submit(2), return_exceptions=True
                ),
                TIMEOUT,
            )
            second = await _submit_all(batcher, [3, 4])
            return first, second

    first, second = asyncio.run(main())
    assert all(isinstance(e, BatchError) for e in first)
    assert all(isinstance(e.__cause__, ValueError) for e in first)
    # Each caller gets its own exception, chained to the one that was raised.
    assert first[0] is not first[1]
    assert first[0].__cause__ is first[1].__cause__
    assert second == [3, 4]


def test_a_result_of_the_wrong_length_fails_the_batch():
    async def predict_batch(inputs):
        return inputs[:-1]

    async def main():
        async with Batcher(
            predict_batch, max_batch_size=2, max_wait_ms=600_000
        ) as batcher:
            return await asyncio.wait_for(
                asyncio.gather(
                    batcher.submit(1), batcher.submit(2), return_exceptions=True
                ),
                TIMEOUT,
            )

    errors = asyncio.run(main())
    assert all(isinstance(e, BatchError) for e in errors)
    assert "1 results for 2 inputs" in str(errors[0].__cause__)


def test_a_caller_cancelled_during_the_batch_does_not_affect_the_others():
    async def main():
        started = asyncio.Event()
        release = asyncio.Event()

        async def predict_batch(inputs):
            started.set()
            await release.wait()
            return inputs

        async with Batcher(
            predict_batch, max_batch_size=2, max_wait_ms=600_000
        ) as batcher:
            cancelled = asyncio.ensure_future(batcher.submit(1))
            kept = asyncio.ensure_future(batcher.submit(2))
            await asyncio.wait_for(started.wait(), TIMEOUT)
            cancelled.cancel()
            release.set()
            result = await asyncio.wait_for(kept, TIMEOUT)
            # The batcher still serves after delivering to a cancelled caller.
            after = await _submit_all(batcher, [3, 4])
            return cancelled.cancelled(), result, after

    assert asyncio.run(main()) == (True, 2, [3, 4])


def test_a_cancelled_error_from_the_callable_fails_its_batch_only():
    error = asyncio.CancelledError
    calls = []

    async def predict_batch(inputs):
        calls.append(list(inputs))
        if len(calls) == 1:
            raise error()
        return inputs

    async def main():
        async with Batcher(
            predict_batch, max_batch_size=2, max_wait_ms=600_000
        ) as batcher:
            failed = await asyncio.wait_for(
                asyncio.gather(
                    batcher.submit(1), batcher.submit(2), return_exceptions=True
                ),
                TIMEOUT,
            )
            after = await _submit_all(batcher, [3, 4])
            return failed, after

    failed, after = asyncio.run(main())
    assert all(isinstance(e, BatchError) for e in failed)
    assert all(isinstance(e.__cause__, error) for e in failed)
    assert after == [3, 4]


@pytest.mark.parametrize("error", [SystemExit, KeyboardInterrupt])
def test_an_exit_in_the_thread_of_a_sync_callable_fails_its_batch_only(error):
    calls = []

    def predict_batch(inputs):
        calls.append(list(inputs))
        if len(calls) == 1:
            raise error()
        return inputs

    async def main():
        async with Batcher(
            predict_batch, max_batch_size=1, max_wait_ms=600_000
        ) as batcher:
            with pytest.raises(BatchError) as raised:
                await asyncio.wait_for(batcher.submit(1), TIMEOUT)
            assert isinstance(raised.value.__cause__, error)
            return await _submit_all(batcher, [2])

    assert asyncio.run(main()) == [2]


@pytest.mark.parametrize("error", [SystemExit, KeyboardInterrupt])
def test_an_exit_on_the_event_loop_fails_the_callers_and_stops_the_loop(error):
    callers = []

    async def predict_batch(inputs):
        raise error()

    async def main():
        batcher = Batcher(predict_batch, max_batch_size=1, max_wait_ms=600_000)
        callers.extend(asyncio.ensure_future(batcher.submit(i)) for i in (1, 2))
        await asyncio.sleep(600)

    loop = asyncio.new_event_loop()
    try:
        with pytest.raises(error):
            loop.run_until_complete(main())
        # The callers know before the loop stops: running it again finishes them.
        loop.run_until_complete(asyncio.wait(callers, timeout=TIMEOUT))
        errors = [caller.exception() for caller in callers]
        assert isinstance(errors[0], BatchError)
        assert isinstance(errors[1], RuntimeError)
    finally:
        loop.close()


def test_a_cancellation_right_after_a_get_finished_is_not_lost():
    # Before Python 3.12, wait_for() returned the item and dropped this
    # cancellation, so aclose() hung. Every interleaving is tried: asyncio runs
    # them deterministically.
    async def predict_batch(inputs):
        return inputs

    async def main(steps):
        batcher = Batcher(predict_batch, max_batch_size=3, max_wait_ms=600_000)
        first = asyncio.ensure_future(batcher.submit(1))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        second = asyncio.ensure_future(batcher.submit(2))
        for _ in range(steps):
            await asyncio.sleep(0)
        await asyncio.wait_for(batcher.aclose(drain=False), TIMEOUT)
        for caller in (first, second):
            with pytest.raises(RuntimeError):
                await asyncio.wait_for(caller, TIMEOUT)

    for steps in range(8):
        asyncio.run(main(steps))


def test_callers_cancelled_while_queued_take_no_slot():
    predictor = FakeAsyncPredictor()

    async def main():
        release = asyncio.Event()

        async def predict_batch(inputs):
            await release.wait()
            return await predictor.predict_batch(inputs)

        async with Batcher(
            predict_batch, max_batch_size=3, max_wait_ms=600_000
        ) as batcher:
            running = [asyncio.ensure_future(batcher.submit(i)) for i in (1, 2, 3)]
            await asyncio.sleep(0.01)
            queued = [asyncio.ensure_future(batcher.submit(i)) for i in (4, 5, 6, 7, 8)]
            await asyncio.sleep(0)
            for caller in queued[:2]:
                caller.cancel()
            release.set()
            return await asyncio.wait_for(
                asyncio.gather(*running, *queued[2:]), TIMEOUT
            )

    assert asyncio.run(main()) == [2, 4, 6, 12, 14, 16]
    # A full batch of live callers, not [6] then [7, 8].
    assert predictor.batches == [[1, 2, 3], [6, 7, 8]]


def test_aclose_timeout_stops_a_drain_that_takes_too_long():
    async def main():
        async def predict_batch(inputs):
            await asyncio.Event().wait()

        batcher = Batcher(predict_batch, max_batch_size=1, max_wait_ms=600_000)
        running = asyncio.ensure_future(batcher.submit(1))
        await asyncio.sleep(0.01)
        await asyncio.wait_for(batcher.aclose(timeout=0.01), TIMEOUT)
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(running, TIMEOUT)

    asyncio.run(main())


def test_async_with_does_not_drain_when_its_body_fails():
    async def main():
        async def predict_batch(inputs):
            await asyncio.Event().wait()

        with pytest.raises(KeyError):
            async with Batcher(
                predict_batch, max_batch_size=1, max_wait_ms=600_000
            ) as batcher:
                pending = asyncio.ensure_future(batcher.submit(1))
                await asyncio.sleep(0.01)
                raise KeyError("body")
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(pending, TIMEOUT)

    asyncio.run(main())


def test_aclose_from_another_loop_leaves_the_batcher_open():
    batcher = Batcher(lambda inputs: inputs, max_batch_size=1, max_wait_ms=0)
    owner = asyncio.new_event_loop()
    try:
        assert owner.run_until_complete(batcher.submit(1)) == 1
        with pytest.raises(RuntimeError, match="another event loop"):
            asyncio.run(batcher.aclose())
        assert owner.run_until_complete(batcher.submit(2)) == 2
        owner.run_until_complete(batcher.aclose())
    finally:
        owner.close()


def test_an_object_with_async_call_runs_on_the_event_loop():
    class Model:
        async def __call__(self, inputs):
            asyncio.get_running_loop()
            return inputs

    async def main():
        async with Batcher(Model(), max_batch_size=2, max_wait_ms=600_000) as batcher:
            return await _submit_all(batcher, [1, 2])

    assert asyncio.run(main()) == [1, 2]


def test_a_sync_callable_that_needs_the_running_loop_fails_its_batch():
    # Documented limitation: a non-async callable runs in a worker thread.
    def predict_batch(inputs):
        asyncio.get_running_loop()
        return inputs

    async def main():
        async with Batcher(
            predict_batch, max_batch_size=1, max_wait_ms=600_000
        ) as batcher:
            with pytest.raises(BatchError):
                await asyncio.wait_for(batcher.submit(1), TIMEOUT)

    asyncio.run(main())


def test_aclose_drains_the_running_batch_and_the_queued_submissions():
    async def main():
        started = asyncio.Event()
        release = asyncio.Event()

        async def predict_batch(inputs):
            started.set()
            await release.wait()
            return inputs

        batcher = Batcher(predict_batch, max_batch_size=1, max_wait_ms=600_000)
        running = asyncio.ensure_future(batcher.submit(1))
        queued = asyncio.ensure_future(batcher.submit(2))
        await asyncio.wait_for(started.wait(), TIMEOUT)
        closing = asyncio.ensure_future(batcher.aclose())
        await asyncio.sleep(0)
        with pytest.raises(RuntimeError):
            await batcher.submit(3)
        release.set()
        await asyncio.wait_for(closing, TIMEOUT)
        return await asyncio.wait_for(asyncio.gather(running, queued), TIMEOUT)

    assert asyncio.run(main()) == [1, 2]


def test_aclose_without_drain_fails_pending_submissions_and_rejects_new_ones():
    async def main():
        async def predict_batch(inputs):
            await asyncio.Event().wait()

        batcher = Batcher(predict_batch, max_batch_size=1, max_wait_ms=600_000)
        running = asyncio.ensure_future(batcher.submit(1))
        queued = asyncio.ensure_future(batcher.submit(2))
        await asyncio.sleep(0.01)
        await asyncio.wait_for(batcher.aclose(drain=False), TIMEOUT)
        for pending in (running, queued):
            with pytest.raises(RuntimeError):
                await asyncio.wait_for(pending, TIMEOUT)
        with pytest.raises(RuntimeError):
            await batcher.submit(3)

    asyncio.run(main())


def test_aclose_before_the_consumer_ran_fails_the_queued_submission():
    async def main():
        async def predict_batch(inputs):
            return inputs

        batcher = Batcher(predict_batch, max_batch_size=10, max_wait_ms=600_000)
        pending = asyncio.ensure_future(batcher.submit(1))
        await asyncio.sleep(0)
        await batcher.aclose(drain=False)
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(pending, TIMEOUT)

    asyncio.run(main())


def test_async_with_keeps_the_exception_of_its_body():
    async def main():
        async def predict_batch(inputs):
            return inputs

        async with Batcher(
            predict_batch, max_batch_size=1, max_wait_ms=600_000
        ) as batcher:
            await batcher.submit(1)
            raise KeyError("body")

    with pytest.raises(KeyError):
        asyncio.run(main())


def test_starts_over_on_a_new_event_loop():
    predictor = FakeAsyncPredictor()
    batcher = Batcher(predictor.predict_batch, max_batch_size=2, max_wait_ms=600_000)

    # Without aclose(): asyncio.run cancels the consumer and closes its loop.
    assert asyncio.run(_submit_all(batcher, [1, 2])) == [2, 4]
    assert asyncio.run(_submit_all(batcher, [3, 4])) == [6, 8]
    assert predictor.batches == [[1, 2], [3, 4]]


def test_rejects_a_submit_from_another_loop_while_its_loop_runs():
    batcher = Batcher(lambda inputs: inputs, max_batch_size=1, max_wait_ms=0)
    owner = asyncio.new_event_loop()
    try:
        assert owner.run_until_complete(batcher.submit(1)) == 1

        async def from_another_loop():
            with pytest.raises(RuntimeError, match="another event loop"):
                await batcher.submit(2)

        asyncio.run(from_another_loop())
        owner.run_until_complete(batcher.aclose())
    finally:
        owner.close()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_batch_size": 0, "max_wait_ms": 10},
        {"max_batch_size": 1, "max_wait_ms": -1},
        {"max_batch_size": 1, "max_wait_ms": 10, "max_queue_size": 0},
    ],
)
def test_rejects_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        Batcher(lambda inputs: inputs, **kwargs)


class BlockedPredictor:
    """predict_batch waits for release; started is set once a batch runs."""

    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def predict_batch(self, inputs: List[int]) -> List[int]:
        self.started.set()
        await self.release.wait()
        return [x * 2 for x in inputs]


async def _until(condition):
    async def poll():
        while not condition():
            await asyncio.sleep(0)

    await asyncio.wait_for(poll(), TIMEOUT)


def test_a_full_queue_rejects_submissions_at_once_instead_of_queueing_them():
    # Load test: one running batch of 2, a queue of 3, and 4 more submissions
    # while the batch is still blocked.
    async def main():
        predictor = BlockedPredictor()
        async with Batcher(
            predictor.predict_batch,
            max_batch_size=2,
            max_wait_ms=0,
            max_queue_size=3,
        ) as batcher:
            running = [asyncio.create_task(batcher.submit(n)) for n in range(2)]
            await asyncio.wait_for(predictor.started.wait(), TIMEOUT)
            queued = [asyncio.create_task(batcher.submit(n)) for n in range(2, 5)]
            await _until(lambda: batcher._in_flight == 5)
            overflow = [asyncio.create_task(batcher.submit(n)) for n in range(5, 9)]
            await asyncio.wait(overflow, timeout=TIMEOUT)

            # Rejected without waiting for the blocked batch.
            for task in overflow:
                with pytest.raises(BatcherQueueFullError) as raised:
                    task.result()
                # Still a NoThreadsAvailableError, so the server answers 429.
                assert isinstance(raised.value, NoThreadsAvailableError)
                assert "BlockedPredictor.predict_batch" in str(raised.value)
            assert not any(task.done() for task in running + queued)

            predictor.release.set()
            served = await asyncio.wait_for(asyncio.gather(*running, *queued), TIMEOUT)
            # Once the queue drains, submissions are accepted again.
            again = await asyncio.wait_for(batcher.submit(9), TIMEOUT)
            return served, again

    served, again = asyncio.run(main())

    assert served == [0, 2, 4, 6, 8]
    assert again == 18


def test_a_burst_on_an_idle_batcher_fills_the_batch_before_the_queue():
    # A queue smaller than the batch: the burst lands in one tick, before the
    # consumer takes anything off the queue, and still only the submissions
    # beyond max_batch_size + max_queue_size are rejected.
    async def main():
        predictor = FakeAsyncPredictor()
        async with Batcher(
            predictor.predict_batch, max_batch_size=8, max_wait_ms=0, max_queue_size=2
        ) as batcher:
            results = await asyncio.wait_for(
                asyncio.gather(
                    *(batcher.submit(n) for n in range(11)), return_exceptions=True
                ),
                TIMEOUT,
            )
        return results

    results = asyncio.run(main())

    assert results[:10] == [n * 2 for n in range(10)]
    assert isinstance(results[10], BatcherQueueFullError)


def test_a_caller_cancelled_while_queued_frees_its_slot():
    async def main():
        predictor = BlockedPredictor()
        async with Batcher(
            predictor.predict_batch,
            max_batch_size=1,
            max_wait_ms=0,
            max_queue_size=1,
        ) as batcher:
            running = asyncio.create_task(batcher.submit(0))
            await asyncio.wait_for(predictor.started.wait(), TIMEOUT)
            abandoned = asyncio.create_task(batcher.submit(1))
            await _until(lambda: batcher._in_flight == 2)
            abandoned.cancel()
            await asyncio.wait({abandoned}, timeout=TIMEOUT)
            # Its entry is still on the queue, but no longer takes the slot.
            accepted = asyncio.create_task(batcher.submit(2))
            await _until(lambda: batcher._in_flight == 2)
            predictor.release.set()
            return await asyncio.wait_for(asyncio.gather(running, accepted), TIMEOUT)

    assert asyncio.run(main()) == [0, 4]


def test_without_max_queue_size_every_submission_waits():
    async def main():
        predictor = BlockedPredictor()
        async with Batcher(
            predictor.predict_batch, max_batch_size=2, max_wait_ms=0
        ) as batcher:
            running = [asyncio.create_task(batcher.submit(n)) for n in range(2)]
            await asyncio.wait_for(predictor.started.wait(), TIMEOUT)
            queued = [asyncio.create_task(batcher.submit(n)) for n in range(2, 50)]
            await _until(lambda: batcher._in_flight == 50)
            assert not any(task.done() for task in running + queued)
            predictor.release.set()
            return await asyncio.wait_for(asyncio.gather(*running, *queued), TIMEOUT)

    assert asyncio.run(main()) == [n * 2 for n in range(50)]


def test_names_the_predictor_behind_a_partial():
    predictor = FakeAsyncPredictor()
    batcher = Batcher(
        functools.partial(predictor.predict_batch), max_batch_size=1, max_wait_ms=0
    )
    assert batcher._name == "FakeAsyncPredictor.predict_batch"


# Concurrency, partial batches, timeouts, cancellation and error propagation.
# No test asserts on elapsed time: they wait on events or on the batcher's own
# state, and TIMEOUT only turns a hang into a failure.


def test_aclose_dispatches_a_partial_batch_at_once():
    predictor = FakeAsyncPredictor()

    async def main():
        batcher = Batcher(
            predictor.predict_batch, max_batch_size=10, max_wait_ms=600_000
        )
        callers = [asyncio.create_task(batcher.submit(n)) for n in range(3)]
        # The consumer took all three and waits for more or for the deadline.
        await _until(lambda: batcher._in_flight == 3 and batcher._queue.empty())
        assert predictor.batches == []
        await asyncio.wait_for(batcher.aclose(), TIMEOUT)
        return await asyncio.wait_for(asyncio.gather(*callers), TIMEOUT)

    assert asyncio.run(main()) == [0, 2, 4]
    assert predictor.batches == [[0, 1, 2]]


def test_a_batch_whose_callers_were_all_cancelled_is_not_dispatched():
    predictor = FakeAsyncPredictor()

    async def main():
        batcher = Batcher(
            predictor.predict_batch, max_batch_size=10, max_wait_ms=600_000
        )
        callers = [asyncio.create_task(batcher.submit(n)) for n in range(2)]
        await _until(lambda: batcher._in_flight == 2 and batcher._queue.empty())
        for caller in callers:
            caller.cancel()
        await asyncio.wait(callers, timeout=TIMEOUT)
        await asyncio.wait_for(batcher.aclose(), TIMEOUT)
        return [caller.cancelled() for caller in callers]

    assert asyncio.run(main()) == [True, True]
    assert predictor.batches == []


def test_a_caller_cancelled_while_its_batch_fills_is_not_dispatched():
    predictor = FakeAsyncPredictor()

    async def main():
        batcher = Batcher(
            predictor.predict_batch, max_batch_size=3, max_wait_ms=600_000
        )
        cancelled = asyncio.create_task(batcher.submit(1))
        # The consumer took it and waits for the batch to fill.
        await _until(lambda: batcher._in_flight == 1 and batcher._queue.empty())
        cancelled.cancel()
        await asyncio.wait({cancelled}, timeout=TIMEOUT)
        live = [asyncio.create_task(batcher.submit(n)) for n in (2, 3)]
        await _until(
            lambda: batcher._in_flight == 2 or all(task.done() for task in live)
        )
        # Whether or not the cancelled entry still holds a slot, aclose()
        # dispatches whatever is left.
        await asyncio.wait_for(batcher.aclose(), TIMEOUT)
        served = await asyncio.wait_for(asyncio.gather(*live), TIMEOUT)
        return served, cancelled.cancelled()

    assert asyncio.run(main()) == ([4, 6], True)
    assert sum(predictor.batches, []) == [2, 3]


def test_submissions_queued_while_a_batch_runs_go_out_together():
    async def main():
        predictor = BlockedPredictor()
        batches = []

        async def predict_batch(inputs):
            batches.append(list(inputs))
            return await predictor.predict_batch(inputs)

        async with Batcher(predict_batch, max_batch_size=3, max_wait_ms=0) as batcher:
            running = asyncio.create_task(batcher.submit(0))
            await asyncio.wait_for(predictor.started.wait(), TIMEOUT)
            queued = [asyncio.create_task(batcher.submit(n)) for n in range(1, 6)]
            await _until(lambda: batcher._in_flight == 6)
            # Cancelled while queued, between two live callers.
            queued[1].cancel()
            await asyncio.wait({queued[1]}, timeout=TIMEOUT)
            predictor.release.set()
            served = await asyncio.wait_for(
                asyncio.gather(running, *queued[:1], *queued[2:]), TIMEOUT
            )
        return served, batches

    served, batches = asyncio.run(main())

    assert served == [0, 2, 6, 8, 10]
    # Already due, they go out together up to max_batch_size, and the caller
    # cancelled while queued takes no slot: not [[0], [1, 3], [4, 5]].
    assert batches == [[0], [1, 3, 4], [5]]


@pytest.mark.parametrize("blocking", [False, True])
def test_concurrent_callers_each_get_their_own_result(blocking):
    lock = threading.Lock()
    running = 0
    overlaps = []
    batches = []

    def enter(inputs):
        nonlocal running
        with lock:
            running += 1
            overlaps.append(running)
            batches.append(list(inputs))

    def leave():
        nonlocal running
        with lock:
            running -= 1

    def sync_predict_batch(inputs):
        enter(inputs)
        try:
            return [x * 2 for x in inputs]
        finally:
            leave()

    async def async_predict_batch(inputs):
        enter(inputs)
        try:
            # Gives every other task a chance to run in the middle of the batch.
            for _ in range(3):
                await asyncio.sleep(0)
            return [x * 2 for x in inputs]
        finally:
            leave()

    async def caller(batcher, n):
        # Staggered arrivals: submissions land while batches fill and run.
        for _ in range(n % 5):
            await asyncio.sleep(0)
        return await batcher.submit(n)

    async def main():
        async with Batcher(
            sync_predict_batch if blocking else async_predict_batch,
            max_batch_size=7,
            max_wait_ms=0,
        ) as batcher:
            return await asyncio.wait_for(
                asyncio.gather(*(caller(batcher, n) for n in range(100))), TIMEOUT
            )

    assert asyncio.run(main()) == [n * 2 for n in range(100)]
    assert sorted(sum(batches, [])) == list(range(100))
    assert all(1 <= len(batch) <= 7 for batch in batches)
    # One batch at a time.
    assert max(overlaps) == 1


def test_a_caller_timeout_affects_that_caller_only():
    async def main():
        predictor = BlockedPredictor()
        batches = []

        async def predict_batch(inputs):
            batches.append(list(inputs))
            return await predictor.predict_batch(inputs)

        batcher = Batcher(predict_batch, max_batch_size=2, max_wait_ms=600_000)
        running = asyncio.create_task(batcher.submit(0))
        in_batch = asyncio.create_task(batcher.submit(1))
        await asyncio.wait_for(predictor.started.wait(), TIMEOUT)
        queued = asyncio.create_task(batcher.submit(2))
        in_queue = asyncio.create_task(batcher.submit(3))
        await _until(lambda: batcher._in_flight == 4)
        # One caller is in the running batch and one is queued before their
        # timeouts start; the batch is blocked until release, so both expire.
        assert batches == [[0, 1]]
        for caller in (in_batch, in_queue):
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(caller, 0.01)
        # Their slots are free again.
        await _until(lambda: batcher._in_flight == 2)
        predictor.release.set()
        # aclose() dispatches the partial batch left behind the timed-out caller.
        await asyncio.wait_for(batcher.aclose(), TIMEOUT)
        served = await asyncio.wait_for(asyncio.gather(running, queued), TIMEOUT)
        return served, batches

    served, batches = asyncio.run(main())

    assert served == [0, 4]
    # The caller that timed out while queued is never dispatched.
    assert batches == [[0, 1], [2]]


def test_a_failing_batch_does_not_affect_the_batch_queued_behind_it():
    async def main():
        started = asyncio.Event()
        release = asyncio.Event()
        calls = []

        async def predict_batch(inputs):
            calls.append(list(inputs))
            if len(calls) == 1:
                started.set()
                await release.wait()
                raise ValueError("boom")
            return inputs

        async with Batcher(predict_batch, max_batch_size=3, max_wait_ms=0) as batcher:
            failing = [asyncio.create_task(batcher.submit(n)) for n in range(3)]
            await asyncio.wait_for(started.wait(), TIMEOUT)
            queued = [asyncio.create_task(batcher.submit(n)) for n in range(3, 6)]
            await _until(lambda: batcher._in_flight == 6)
            # A caller of the failing batch that gave up gets nothing.
            failing[2].cancel()
            await asyncio.wait({failing[2]}, timeout=TIMEOUT)
            release.set()
            failed = await asyncio.wait_for(
                asyncio.gather(*failing[:2], return_exceptions=True), TIMEOUT
            )
            served = await asyncio.wait_for(asyncio.gather(*queued), TIMEOUT)
        return failed, failing[2].cancelled(), served, calls

    failed, cancelled, served, calls = asyncio.run(main())

    assert all(isinstance(e, BatchError) for e in failed)
    assert all(isinstance(e.__cause__, ValueError) for e in failed)
    assert cancelled
    assert served == [3, 4, 5]
    assert calls == [[0, 1, 2], [3, 4, 5]]


def test_an_error_in_the_thread_of_a_sync_callable_reaches_its_callers():
    def predict_batch(inputs):
        raise ValueError("boom")

    async def main():
        async with Batcher(
            predict_batch, max_batch_size=2, max_wait_ms=600_000
        ) as batcher:
            return await asyncio.wait_for(
                asyncio.gather(
                    batcher.submit(1), batcher.submit(2), return_exceptions=True
                ),
                TIMEOUT,
            )

    errors = asyncio.run(main())
    assert all(isinstance(e, BatchError) for e in errors)
    assert all(isinstance(e.__cause__, ValueError) for e in errors)


def test_aclose_without_drain_does_not_wait_for_a_blocking_callable():
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def predict_batch(inputs):
        started.set()
        # Only a real release counts as finishing, not the TIMEOUT guard.
        if release.wait(TIMEOUT):
            finished.set()
        return inputs

    async def main():
        batcher = Batcher(predict_batch, max_batch_size=1, max_wait_ms=600_000)
        running = asyncio.create_task(batcher.submit(1))
        try:
            await _until(started.is_set)
            await asyncio.wait_for(batcher.aclose(drain=False), TIMEOUT)
            with pytest.raises(RuntimeError):
                await asyncio.wait_for(running, TIMEOUT)
            # Its caller already failed while the thread still runs to the end.
            assert not finished.is_set()
        finally:
            # A failed assertion must not leave the thread blocking shutdown.
            release.set()
        return await asyncio.to_thread(finished.wait, TIMEOUT)

    assert asyncio.run(main())


def test_on_batch_gets_each_batch_and_how_long_its_submissions_queued():
    predictor = FakeAsyncPredictor()
    observed = []

    async def main():
        async with Batcher(
            predictor.predict_batch,
            max_batch_size=3,
            max_wait_ms=50,
            on_batch=observed.append,
        ) as batcher:
            # A full batch, then a partial one flushed by max_wait_ms.
            return await _submit_all(batcher, range(5))

    assert asyncio.run(main()) == [0, 2, 4, 6, 8]
    assert [len(waits) for waits in observed] == [3, 2]
    assert all(0 <= wait < TIMEOUT for waits in observed for wait in waits)
    # The partial batch waited out max_wait_ms for its first submission.
    assert observed[1][0] >= 0.05


def test_on_batch_leaves_out_callers_cancelled_while_queued():
    predictor = FakeAsyncPredictor()
    observed = []

    async def main():
        release = asyncio.Event()

        async def predict_batch(inputs):
            await release.wait()
            return await predictor.predict_batch(inputs)

        async with Batcher(
            predict_batch,
            max_batch_size=3,
            max_wait_ms=600_000,
            on_batch=observed.append,
        ) as batcher:
            running = [asyncio.ensure_future(batcher.submit(i)) for i in (1, 2, 3)]
            await asyncio.sleep(0.01)
            queued = [asyncio.ensure_future(batcher.submit(i)) for i in (4, 5, 6, 7, 8)]
            await asyncio.sleep(0)
            for caller in queued[:2]:
                caller.cancel()
            release.set()
            await asyncio.wait_for(asyncio.gather(*running, *queued[2:]), TIMEOUT)

    asyncio.run(main())
    assert [len(waits) for waits in observed] == [3, 3]


def test_an_on_batch_that_raises_fails_no_batch():
    predictor = FakeAsyncPredictor()

    def on_batch(waits):
        raise RuntimeError("metrics are down")

    async def main():
        async with Batcher(
            predictor.predict_batch,
            max_batch_size=2,
            max_wait_ms=600_000,
            on_batch=on_batch,
        ) as batcher:
            return await _submit_all(batcher, range(4))

    assert asyncio.run(main()) == [0, 2, 4, 6]
    assert predictor.batches == [[0, 1], [2, 3]]


def test_an_on_batch_that_raises_cancelled_error_cancels_nothing():
    predictor = FakeAsyncPredictor()

    def on_batch(waits):
        raise asyncio.CancelledError()

    async def main():
        async with Batcher(
            predictor.predict_batch,
            max_batch_size=2,
            max_wait_ms=600_000,
            on_batch=on_batch,
        ) as batcher:
            return await _submit_all(batcher, range(4))

    assert asyncio.run(main()) == [0, 2, 4, 6]
    assert predictor.batches == [[0, 1], [2, 3]]


def test_callers_that_time_out_and_retry_cannot_grow_the_queue_without_bound():
    # A batch hangs while callers keep timing out and retrying: each retry passes
    # the capacity check, but the entries of the cancelled ones are dropped.
    async def main():
        predictor = BlockedPredictor()
        async with Batcher(
            predictor.predict_batch,
            max_batch_size=1,
            max_wait_ms=0,
            max_queue_size=2,
        ) as batcher:
            running = asyncio.create_task(batcher.submit(0))
            await asyncio.wait_for(predictor.started.wait(), TIMEOUT)
            waiting = asyncio.create_task(batcher.submit(1))
            await _until(lambda: batcher._in_flight == 2)
            longest = 0
            for n in range(100):
                retry = asyncio.create_task(batcher.submit(100 + n))
                await _until(lambda: batcher._in_flight == 3)
                longest = max(longest, batcher._queue.qsize())
                retry.cancel()
                await asyncio.wait({retry}, timeout=TIMEOUT)
            predictor.release.set()
            served = await asyncio.wait_for(asyncio.gather(running, waiting), TIMEOUT)
            return served, longest

    served, longest = asyncio.run(main())

    assert served == [0, 2]
    # Twice the capacity of 3.
    assert longest <= 6


def test_without_max_queue_size_callers_that_retry_cannot_grow_the_queue_without_bound():
    # As in a batching worker, whose batcher has no max_queue_size: a batch hangs
    # while the gateway cancels requests that timed out and sends their retries.
    async def main():
        predictor = BlockedPredictor()
        async with Batcher(
            predictor.predict_batch, max_batch_size=1, max_wait_ms=0
        ) as batcher:
            running = asyncio.create_task(batcher.submit(0))
            await asyncio.wait_for(predictor.started.wait(), TIMEOUT)
            waiting = asyncio.create_task(batcher.submit(1))
            await _until(lambda: batcher._in_flight == 2)
            longest = 0
            for n in range(100):
                retry = asyncio.create_task(batcher.submit(100 + n))
                await _until(lambda: batcher._in_flight == 3)
                longest = max(longest, batcher._queue.qsize())
                retry.cancel()
                await asyncio.wait({retry}, timeout=TIMEOUT)
            predictor.release.set()
            served = await asyncio.wait_for(asyncio.gather(running, waiting), TIMEOUT)
            return served, longest

    served, longest = asyncio.run(main())

    assert served == [0, 2]
    # Twice the 2 in flight when each retry is submitted.
    assert longest <= 4


def test_without_max_queue_size_dropping_cancelled_entries_keeps_the_live_ones():
    # No capacity: the queue reaches 4 entries (1 live, 3 dead) with 2 in flight,
    # so the next submission purges it, and the live ones run in order.
    async def main():
        predictor = BlockedPredictor()
        batches = []

        async def predict_batch(inputs):
            batches.append(list(inputs))
            return await predictor.predict_batch(inputs)

        async with Batcher(predict_batch, max_batch_size=1, max_wait_ms=0) as batcher:
            purges = []
            drop_cancelled = batcher._drop_cancelled

            def spy():
                purges.append(batcher._queue.qsize())
                drop_cancelled()

            batcher._drop_cancelled = spy

            running = asyncio.create_task(batcher.submit(0))
            await asyncio.wait_for(predictor.started.wait(), TIMEOUT)
            live = []
            for item in [1, -1, -2, -3]:
                task = asyncio.create_task(batcher.submit(item))
                await _until(lambda: batcher._in_flight == len(live) + 2)
                if item > 0:
                    live.append(task)
                else:
                    task.cancel()
                    await asyncio.wait({task}, timeout=TIMEOUT)
            assert batcher._queue.qsize() == 4
            assert purges == []

            live.append(asyncio.create_task(batcher.submit(2)))
            await _until(lambda: batcher._in_flight == 3)
            assert purges == [4]
            assert batcher._queue.qsize() == 2
            predictor.release.set()
            served = await asyncio.wait_for(asyncio.gather(running, *live), TIMEOUT)
        return served, batches

    served, batches = asyncio.run(main())

    assert served == [0, 2, 4]
    assert batches == [[0], [1], [2]]


def test_dropping_cancelled_entries_keeps_the_live_ones_in_order():
    # Capacity 4: the running batch of 1 plus 3 queued. Each dead entry is
    # cancelled before the next submission, so none is rejected, and the queue
    # reaches 6 entries (2 live interleaved with 4 dead) with only 3 in flight:
    # the next submission has to purge it.
    async def main():
        predictor = BlockedPredictor()
        batches = []

        async def predict_batch(inputs):
            batches.append(list(inputs))
            return await predictor.predict_batch(inputs)

        async with Batcher(
            predict_batch, max_batch_size=1, max_wait_ms=0, max_queue_size=3
        ) as batcher:
            purges = []
            drop_cancelled = batcher._drop_cancelled

            def spy():
                purges.append(batcher._queue.qsize())
                drop_cancelled()

            batcher._drop_cancelled = spy

            running = asyncio.create_task(batcher.submit(0))
            await asyncio.wait_for(predictor.started.wait(), TIMEOUT)
            live = []
            for item in [1, -1, -2, 2, -3, -4]:
                task = asyncio.create_task(batcher.submit(item))
                await _until(lambda: batcher._in_flight == len(live) + 2)
                if item > 0:
                    live.append(task)
                else:
                    task.cancel()
                    await asyncio.wait({task}, timeout=TIMEOUT)
                    assert task.cancelled()
            assert batcher._queue.qsize() == 6
            assert purges == []

            live.append(asyncio.create_task(batcher.submit(3)))
            await _until(lambda: batcher._in_flight == 4)
            assert purges == [6]
            assert batcher._queue.qsize() == 3
            predictor.release.set()
            served = await asyncio.wait_for(asyncio.gather(running, *live), TIMEOUT)
        return served, batches

    served, batches = asyncio.run(main())

    assert served == [0, 2, 4, 6]
    assert batches == [[0], [1], [2], [3]]


def test_dropping_cancelled_entries_keeps_a_queued_stop_in_place():
    # A queued _STOP (from aclose(drain=True)) survives the purge where it was:
    # what is ahead of it is served, what is behind it fails as closed.
    async def main():
        predictor = BlockedPredictor()
        batcher = Batcher(
            predictor.predict_batch, max_batch_size=1, max_wait_ms=0, max_queue_size=3
        )
        running = asyncio.create_task(batcher.submit(0))
        await asyncio.wait_for(predictor.started.wait(), TIMEOUT)
        ahead = asyncio.create_task(batcher.submit(1))
        await _until(lambda: batcher._in_flight == 2)
        for item in (-1, -2):
            dead = asyncio.create_task(batcher.submit(item))
            await _until(lambda: batcher._in_flight == 3)
            dead.cancel()
            await asyncio.wait({dead}, timeout=TIMEOUT)
        batcher._queue.put_nowait(_STOP)
        # Twice the 2 in flight: the next submission purges it.
        assert batcher._queue.qsize() == 4

        behind = asyncio.create_task(batcher.submit(2))
        await _until(lambda: batcher._in_flight == 3)
        assert batcher._queue.qsize() == 3
        predictor.release.set()
        served = await asyncio.wait_for(asyncio.gather(running, ahead), TIMEOUT)
        await asyncio.wait({behind, batcher._consumer}, timeout=TIMEOUT)
        return served, behind, batcher._consumer

    served, behind, consumer = asyncio.run(main())

    assert served == [0, 2]
    assert consumer.done()
    assert isinstance(behind.exception(), BatcherClosedError)


@pytest.mark.parametrize(
    "error",
    [BatcherQueueFullError("Model.predict_batch"), NoThreadsAvailableError("Model")],
)
def test_the_queue_full_errors_survive_a_pickle_round_trip(error):
    copy = pickle.loads(pickle.dumps(error))

    assert type(copy) is type(error)
    assert str(copy) == str(error)
    assert copy.name == error.name
