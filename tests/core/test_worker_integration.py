"""
Integration tests of the worker model: two toy predictors served by one
WorkerSupervisor, each in its own process, with traffic to both at once.

They need no GPU: the predictors never touch CUDA, so the device lists they are
pinned to are only checked as the environment each worker sees.
"""

import asyncio
import multiprocessing
import os
import signal
import textwrap
import time

import pytest
from pydantic import BaseModel

from cogito.core.exceptions import BadRequestError, WorkerUnavailableError
from cogito.core.worker import RestartPolicy, WorkerSpec, WorkerSupervisor

TOY_PREDICTORS = {
    "cogito_toy_text": """
        import os
        import time

        from cogito.core.exceptions import BadRequestError


        class Predictor:
            def setup(self):
                pass

            def predict(self, text: str, delay: float = 0.0) -> dict:
                time.sleep(delay)
                if not text:
                    raise BadRequestError("text must not be empty")
                return {
                    "text": text.upper(),
                    "pid": os.getpid(),
                    "devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                }
    """,
    "cogito_toy_counter": """
        import asyncio
        import os


        class Predictor:
            async def setup(self):
                self.setup_pid = os.getpid()
                self.calls = 0

            async def predict(
                self, crash: bool = False, delay: float = 0.0, started: str = ""
            ) -> dict:
                if started:
                    open(started, "w").close()
                await asyncio.sleep(delay)
                if crash:
                    os._exit(3)
                self.calls += 1
                return {
                    "calls": self.calls,
                    "pid": os.getpid(),
                    "setup_pid": self.setup_pid,
                    "devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                }
    """,
}

FAST_RESTARTS = RestartPolicy(initial_delay=0.01, max_delay=0.05, reset_after=60.0)
TIMEOUT = 30.0


class TextInput(BaseModel):
    text: str
    delay: float = 0.0


def wait_until(condition, timeout=60.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(0.02)


def pid_exists(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.fixture
def supervisor(tmp_path, monkeypatch):
    """
    Both toy predictors under one supervisor. The parent never imports their
    modules: spawned workers inherit sys.path and import them themselves.
    """
    for module, source in TOY_PREDICTORS.items():
        (tmp_path / f"{module}.py").write_text(textwrap.dedent(source))
    monkeypatch.syspath_prepend(str(tmp_path))

    supervisor = WorkerSupervisor(
        [
            WorkerSpec(
                name="text",
                class_path="cogito_toy_text:Predictor",
                cuda_visible_devices="0",
                mps=False,
                concurrency=4,
            ),
            WorkerSpec(
                name="counter",
                class_path="cogito_toy_counter:Predictor",
                cuda_visible_devices="1",
                mps=False,
                concurrency=4,
            ),
        ],
        policy=FAST_RESTARTS,
        start_timeout=60.0,
    )
    supervisor.start()
    pids = [worker.pid for worker in supervisor]
    try:
        yield supervisor
    finally:
        # Before stop(), which clears them: restarted workers have new pids.
        pids += [worker.pid for worker in supervisor if worker.pid]
        supervisor.stop(timeout=5.0)
    assert not any(pid_exists(pid) for pid in pids if pid)
    assert not multiprocessing.active_children()


def test_two_predictors_serve_interleaved_requests_each_in_its_own_process(
    supervisor,
):
    text, counter = supervisor["text"], supervisor["counter"]
    text_pid, counter_pid = text.pid, counter.pid
    words = [f"word-{index}" for index in range(8)]

    async def run():
        requests = []
        for index, word in enumerate(words):
            # Earlier requests take longer, so responses come back out of order.
            delay = (len(words) - index) * 0.02
            requests.append(text.predict(TextInput(text=word, delay=delay), TIMEOUT))
            requests.append(counter.predict({"delay": delay}, TIMEOUT))
        requests.append(text.predict(TextInput(text=""), TIMEOUT))
        return await asyncio.gather(*requests, return_exceptions=True)

    *results, bad_request = asyncio.run(run())

    text_results, counter_results = results[0::2], results[1::2]
    assert [result["text"] for result in text_results] == [w.upper() for w in words]
    assert {result["pid"] for result in text_results} == {text_pid}
    assert {result["devices"] for result in text_results} == {"0"}
    assert sorted(result["calls"] for result in counter_results) == list(
        range(1, len(words) + 1)
    )
    assert {result["pid"] for result in counter_results} == {counter_pid}
    assert {result["devices"] for result in counter_results} == {"1"}
    assert len({text_pid, counter_pid, os.getpid()}) == 3
    # The rejected request fails on its own and restarts nothing.
    assert isinstance(bad_request, BadRequestError)
    assert bad_request.message == "text must not be empty"
    assert (text.pid, counter.pid) == (text_pid, counter_pid)
    assert (text.restarts, counter.restarts) == (0, 0)


@pytest.mark.parametrize("crash", ["exit", "sigkill"])
def test_a_crashing_predictor_is_restarted_without_touching_the_other(
    supervisor, crash, tmp_path
):
    text, counter = supervisor["text"], supervisor["counter"]
    text_pid, counter_pid = text.pid, counter.pid
    assert asyncio.run(counter.predict({}, TIMEOUT))["calls"] == 1

    async def run():
        # Slow text requests are still running when the counter worker dies.
        slow_texts = [
            asyncio.ensure_future(
                text.predict(TextInput(text=f"slow-{index}", delay=1.0), TIMEOUT)
            )
            for index in range(3)
        ]
        if crash == "exit":
            dying = counter.predict({"crash": True, "delay": 0.1}, TIMEOUT)
        else:
            started = tmp_path / "counter-started"
            dying = asyncio.ensure_future(
                counter.predict({"delay": 10.0, "started": str(started)}, TIMEOUT)
            )
            # Kill the worker only once the request is running in it.
            deadline = time.monotonic() + 30.0
            while not started.exists():
                if time.monotonic() > deadline:
                    raise AssertionError("the counter request never reached its worker")
                await asyncio.sleep(0.02)
            os.kill(counter_pid, signal.SIGKILL)
        return await asyncio.gather(dying, *slow_texts, return_exceptions=True)

    lost, *texts = asyncio.run(run())

    assert isinstance(lost, WorkerUnavailableError)
    assert [result["text"] for result in texts] == ["SLOW-0", "SLOW-1", "SLOW-2"]
    assert {result["pid"] for result in texts} == {text_pid}

    wait_until(lambda: counter.restarts == 1 and counter.is_available())
    assert counter.pid != counter_pid
    assert not pid_exists(counter_pid)
    # The restarted worker ran setup() again, so its state starts over.
    restarted = asyncio.run(counter.predict({}, TIMEOUT))
    assert restarted == {
        "calls": 1,
        "pid": counter.pid,
        "setup_pid": counter.pid,
        "devices": "1",
    }
    # The other predictor was never restarted and keeps serving.
    assert text.pid == text_pid
    assert text.restarts == 0
    assert asyncio.run(text.predict(TextInput(text="after"), TIMEOUT)) == {
        "text": "AFTER",
        "pid": text_pid,
        "devices": "0",
    }
