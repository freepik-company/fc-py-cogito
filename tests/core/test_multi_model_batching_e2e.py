"""
End-to-end: two predictors served by worker processes, one of them batched,
under concurrent load, through the whole ASGI app. Both predictors are CPU
only, so this runs without a GPU.
"""

import asyncio
import json
import multiprocessing
import os
import sys
import textwrap

import pytest

from cogito.core.app import Application
from cogito.core.gateway import predictor_batching, predictor_threads

PLAIN_MODULE = "cogito_e2e_plain_predictor"
BATCHED_MODULE = "cogito_e2e_batched_predictor"

PLAIN_PREDICTOR = textwrap.dedent(
    """
    import os


    class Predictor:
        def setup(self):
            pass

        def predict(self, value: int) -> dict:
            return {"value": value * 2, "pid": os.getpid()}
    """
)

BATCHED_PREDICTOR = textwrap.dedent(
    """
    import itertools
    import os
    from typing import List

    from pydantic import BaseModel

    from cogito import BasePredictor

    # Lives in the worker process: numbers each predict_batch call.
    calls = itertools.count(1)


    class Item(BaseModel):
        value: int


    class Predictor(BasePredictor):
        def setup(self):
            pass

        def predict(self, value: int) -> dict:
            return {"value": value * 2, "call": 0, "batch": 1, "pid": os.getpid()}

        def predict_batch(self, inputs: List[Item]) -> List[dict]:
            call = next(calls)
            return [
                {
                    "value": item.value * 3,
                    "call": call,
                    "batch": len(inputs),
                    "pid": os.getpid(),
                }
                for item in inputs
            ]
    """
)

CONFIG = textwrap.dedent(
    """
    config_version: 2
    cogito:
      trainer: train:Trainer
      server:
        name: Multi
        description: Two predictors, one batched
        version: 0.1.0
        fastapi: {{host: 127.0.0.1, port: 8000}}
        cache_dir: {cache_dir}
        readiness_file: {cache_dir}/readiness.lock
      predictors:
        - name: plain
          class: {plain}:Predictor
          route: {{name: Plain, description: Plain, path: /v1/plain}}
          threads: 8
        - name: batched
          class: {batched}:Predictor
          route: {{name: Batched, description: Batched, path: /v1/batched}}
          threads: 1
          batching:
            enabled: true
            max_batch_size: 4
            max_wait_ms: 200
            max_queue_size: 8
    """
)

WAVES = 3


async def request(app, method, path, payload=None):
    """
    Send one request through the whole ASGI app, without an HTTP client:
    httpx is not a dependency.
    """
    body = b"" if payload is None else json.dumps(payload).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": ("test", 1),
        "server": ("test", 80),
    }
    messages = [{"type": "http.request", "body": body, "more_body": False}]
    sent = []

    async def receive():
        return messages.pop(0) if messages else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)
    [start] = [m for m in sent if m["type"] == "http.response.start"]
    return start["status"], json.loads(
        b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    )


def loads(application):
    """
    Requests sent at once to each route per wave, from the config, well under
    what each route admits so no request is answered 429 (the 429 boundary
    has its own test in test_app.py).

    The plain route gets half its threads. The batched one gets two full
    batches, a running one and one waiting within its max_queue_size.
    """
    predictors = {p.name: p for p in application.config.cogito.get_predictors}
    plain = predictor_threads(application.config, predictors["plain"]) // 2
    batching = predictor_batching(predictors["batched"])
    batched = 2 * batching.max_batch_size
    assert plain >= 1 and batched <= batching.max_queue_size
    return plain, batched, batching.max_batch_size


@pytest.fixture
def application(tmp_path, monkeypatch):
    (tmp_path / f"{PLAIN_MODULE}.py").write_text(PLAIN_PREDICTOR)
    (tmp_path / f"{BATCHED_MODULE}.py").write_text(BATCHED_PREDICTOR)
    # Workers are always started with multiprocessing's spawn
    # (worker._MP_CONTEXT), which hands the parent's sys.path to the child:
    # that is how they import these modules.
    monkeypatch.syspath_prepend(str(tmp_path))
    config_path = tmp_path / "cogito.yaml"
    config_path.write_text(
        CONFIG.format(cache_dir=tmp_path, plain=PLAIN_MODULE, batched=BATCHED_MODULE)
    )
    yield Application(str(config_path))
    for module in (PLAIN_MODULE, BATCHED_MODULE):
        sys.modules.pop(module, None)


def test_two_worker_predictors_one_batched_under_concurrent_load(application):
    app = application.app
    plain_load, batched_load, max_batch_size = loads(application)

    async def wave(start):
        # Load both routes at once, interleaved, so the batched worker forms
        # its batches while the plain worker serves the same burst.
        batched_values = range(start, start + batched_load)
        plain_values = range(start, start + plain_load)
        batched, plain = [], []
        for n in range(max(batched_load, plain_load)):
            for values, path, tasks in (
                (batched_values, "/v1/batched", batched),
                (plain_values, "/v1/plain", plain),
            ):
                if n < len(values):
                    payload = {"value": values[n]}
                    tasks.append(
                        asyncio.create_task(request(app, "POST", path, payload))
                    )
        return (
            batched_values,
            await asyncio.gather(*batched),
            plain_values,
            await asyncio.gather(*plain),
        )

    async def scenario():
        async with app.router.lifespan_context(app):
            health = await request(app, "GET", "/health-check")
            waves = [await wave(n * 1000) for n in range(WAVES)]
            return health, waves

    health, waves = asyncio.run(asyncio.wait_for(scenario(), timeout=120))

    assert health == (
        200,
        {"status": "OK", "predictors": {"plain": "ready", "batched": "ready"}},
    )
    batched_pids, plain_pids, calls = set(), set(), {}
    for batched_values, batched, plain_values, plain in waves:
        assert [status for status, _ in batched] == [200] * len(batched_values)
        assert [status for status, _ in plain] == [200] * len(plain_values)
        batched_results = [body["result"] for _, body in batched]
        plain_results = [body["result"] for _, body in plain]
        # predict_batch triples, predict doubles: every batched request went
        # through predict_batch, every plain one through predict.
        assert [r["value"] for r in batched_results] == [v * 3 for v in batched_values]
        assert [r["value"] for r in plain_results] == [v * 2 for v in plain_values]
        for result in batched_results:
            calls.setdefault(result["call"], set()).add(result["batch"])
        batched_pids |= {r["pid"] for r in batched_results}
        plain_pids |= {r["pid"] for r in plain_results}

    # Each predict_batch call reports one batch size, within max_batch_size,
    # and the sizes add up to every request: no request ran twice or alone
    # outside a batch.
    assert all(len(sizes) == 1 for sizes in calls.values())
    sizes = [size for [size] in calls.values()]
    assert max(sizes) <= max_batch_size
    assert sum(sizes) == WAVES * batched_load
    # Concurrent requests were batched together, not one call per request.
    assert len(calls) < WAVES * batched_load
    # One worker process per predictor, neither of them the gateway.
    assert len(batched_pids) == 1 and len(plain_pids) == 1
    assert batched_pids.isdisjoint(plain_pids)
    assert os.getpid() not in batched_pids | plain_pids
    # Both workers are gone after shutdown; children of other tests may live.
    alive = {child.pid for child in multiprocessing.active_children()}
    assert alive.isdisjoint(batched_pids | plain_pids)
