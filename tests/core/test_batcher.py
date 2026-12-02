import asyncio
import functools
from typing import List

import pytest

from cogito import BasePredictor
from cogito.core.batcher import BatchError, Batcher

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


@pytest.mark.parametrize(
    "error", [asyncio.CancelledError, SystemExit, KeyboardInterrupt]
)
def test_a_base_exception_fails_its_batch_only(error):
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


def test_a_sync_callable_raising_system_exit_fails_its_batch_only():
    calls = []

    def predict_batch(inputs):
        calls.append(list(inputs))
        if len(calls) == 1:
            raise SystemExit(1)
        return inputs

    async def main():
        async with Batcher(
            predict_batch, max_batch_size=1, max_wait_ms=600_000
        ) as batcher:
            with pytest.raises(BatchError) as raised:
                await asyncio.wait_for(batcher.submit(1), TIMEOUT)
            assert isinstance(raised.value.__cause__, SystemExit)
            return await _submit_all(batcher, [2])

    assert asyncio.run(main()) == [2]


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
    ],
)
def test_rejects_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        Batcher(lambda inputs: inputs, **kwargs)
