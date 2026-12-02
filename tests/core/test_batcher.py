import asyncio
import functools
from typing import List

import pytest

from cogito import BasePredictor
from cogito.core.batcher import Batcher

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
    assert all(isinstance(e, ValueError) for e in first)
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
    assert all(isinstance(e, RuntimeError) for e in errors)
    assert "1 results for 2 inputs" in str(errors[0])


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


def test_a_base_exception_in_the_batch_callable_leaves_no_caller_waiting():
    class Fatal(BaseException):
        pass

    async def main():
        async def predict_batch(inputs):
            raise Fatal()

        batcher = Batcher(predict_batch, max_batch_size=2, max_wait_ms=600_000)
        first = asyncio.ensure_future(batcher.submit(1))
        second = asyncio.ensure_future(batcher.submit(2))
        queued = asyncio.ensure_future(batcher.submit(3))
        results = await asyncio.wait_for(
            asyncio.gather(first, second, queued, return_exceptions=True), TIMEOUT
        )
        with pytest.raises(RuntimeError):
            await batcher.submit(4)
        try:
            await batcher.aclose()
        except Fatal:
            pass
        return results

    results = asyncio.run(main())
    assert all(isinstance(e, RuntimeError) for e in results)


def test_aclose_fails_pending_submissions_and_rejects_new_ones():
    async def main():
        async def predict_batch(inputs):
            return inputs

        batcher = Batcher(predict_batch, max_batch_size=10, max_wait_ms=600_000)
        pending = asyncio.ensure_future(batcher.submit(1))
        await asyncio.sleep(0)
        await batcher.aclose()
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(pending, TIMEOUT)
        with pytest.raises(RuntimeError):
            await batcher.submit(2)

    asyncio.run(main())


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
