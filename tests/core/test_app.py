import asyncio
import json
import logging
import multiprocessing
import os
import sys
import textwrap
import time

import pytest

from cogito.api import handlers
from cogito.core import gateway, worker
from cogito.core.app import Application, _paths_may_overlap
from cogito.core.batcher import Batcher
from cogito.core.config.file import ConfigFile
from cogito.core.exceptions import (
    WorkerPredictionError,
    WorkerTimeoutError,
    WorkerUnavailableError,
)
from cogito.gpu import GPUDevice, GPUInventory, GPUUsage
from prometheus_client.parser import text_string_to_metric_families

GB = 1024**3

OOM_PREDICTOR = textwrap.dedent(
    """
    from cogito.core.exceptions import PredictorOutOfMemoryError


    class Predictor:
        def setup(self):
            pass

        def predict(self, value: int) -> int:
            raise PredictorOutOfMemoryError(
                "sdxl", 4096 * 1024**2, "CUDA out of memory. Tried to allocate 2.00 GiB"
            )
    """
)


async def post(app, path, payload):
    """
    POST payload to path through the whole ASGI app (middleware and exception
    handlers included), without an HTTP client: httpx is not a dependency.
    """
    status, _, body = await post_with_headers(app, path, payload)
    return status, body


async def post_with_headers(app, path, payload):
    """Like post(), but also returns the response headers, names lowercased."""
    body = json.dumps(payload).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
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
    headers = {
        name.decode().lower(): value.decode() for name, value in start["headers"]
    }
    body = b"".join(
        m.get("body", b"") for m in sent if m["type"] == "http.response.body"
    )
    return start["status"], headers, body


def test_out_of_memory_in_a_route_is_answered_with_the_predictor_and_its_cap(
    tmp_path, monkeypatch
):
    (tmp_path / "cogito_app_oom_predictor.py").write_text(OOM_PREDICTOR)
    monkeypatch.syspath_prepend(str(tmp_path))
    config = ConfigFile.default()
    config.cogito.predictor = "cogito_app_oom_predictor:Predictor"
    config.cogito.server.cache_dir = str(tmp_path)
    config.cogito.server.readiness_file = str(tmp_path / "readiness.lock")
    config_path = tmp_path / "cogito.yaml"
    config.save_to_file(str(config_path))

    status, body = asyncio.run(
        post(Application(str(config_path)).app, "/v1/predict", {"value": 1})
    )

    assert status == 500
    assert json.loads(body) == {
        "detail": "Predictor sdxl ran out of GPU memory (cap: 4096MB per device): "
        "CUDA out of memory. Tried to allocate 2.00 GiB"
    }


def test_a_full_batcher_queue_is_answered_with_429_instead_of_waiting(
    tmp_path, echo_predictor, no_workers
):
    # Load test through the Application's own exception handlers: a burst
    # against a batch of 2 that stays blocked and a queue of 3 gets 429 at once
    # for everything beyond those 5.
    app = Application(write_v2_config(tmp_path)).app

    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()

        async def predict_batch(inputs):
            started.set()
            await release.wait()
            return inputs

        batcher = Batcher(
            predict_batch, max_batch_size=2, max_wait_ms=0, max_queue_size=3
        )

        @app.post("/v1/batched")
        async def batched(payload: dict):
            return {"result": await batcher.submit(payload["value"])}

        accepted = [
            asyncio.create_task(post(app, "/v1/batched", {"value": n}))
            for n in range(5)
        ]
        await asyncio.wait_for(started.wait(), 5)
        await until(lambda: batcher._in_flight == 5)
        # Answered while the batch is still blocked: they did not wait for it.
        rejected = await asyncio.wait_for(
            asyncio.gather(
                *(post(app, "/v1/batched", {"value": n}) for n in range(5, 15))
            ),
            5,
        )
        release.set()
        served = await asyncio.wait_for(asyncio.gather(*accepted), 5)
        await batcher.aclose()
        return rejected, served

    rejected, served = asyncio.run(scenario())

    assert [status for status, _ in rejected] == [429] * 10
    assert json.loads(rejected[0][1]) == {
        "detail": "The batch queue is full: try again later."
    }
    assert [(status, json.loads(body)) for status, body in served] == [
        (200, {"result": n}) for n in range(5)
    ]


async def until(condition, timeout=5):
    """Yield to the event loop until condition() holds; fail after timeout."""

    async def poll():
        while not condition():
            await asyncio.sleep(0)

    await asyncio.wait_for(poll(), timeout)


ECHO_PREDICTOR = textwrap.dedent(
    """
    class Predictor:
        def setup(self):
            pass

        def predict(self, value: int) -> int:
            return value * 2
    """
)

V2_CONFIG = textwrap.dedent(
    """
    config_version: 2
    cogito:
      trainer: train:Trainer
      server:
        name: Single
        description: One predictor
        version: 0.1.0
        fastapi: {{host: 127.0.0.1, port: 8000}}
        cache_dir: {cache_dir}
        readiness_file: {cache_dir}/readiness.lock
      predictors:
        - name: echo
          class: {module}:Predictor
          route: {{name: Echo, description: Echo twice, path: /v1/echo}}
          threads: 3
    {resources}
    """
)


@pytest.fixture
def no_workers(monkeypatch):
    """Fail the test if anything starts a worker process."""

    def fail(*args, **kwargs):
        raise AssertionError("a worker was started for an in-process config")

    monkeypatch.setattr(worker, "spawn_worker", fail)
    monkeypatch.setattr(worker.WorkerSupervisor, "start", fail)


@pytest.fixture
def echo_predictor(tmp_path, monkeypatch):
    (tmp_path / "cogito_app_echo_predictor.py").write_text(ECHO_PREDICTOR)
    monkeypatch.syspath_prepend(str(tmp_path))


def write_v2_config(
    tmp_path, resources: str = "", module: str = "cogito_app_echo_predictor"
) -> str:
    config_path = tmp_path / "cogito.yaml"
    config_path.write_text(
        V2_CONFIG.format(
            cache_dir=tmp_path,
            resources=textwrap.indent(resources, " " * 6),
            module=module,
        )
    )
    return str(config_path)


def test_v1_config_runs_in_process(tmp_path, echo_predictor, no_workers):
    config = ConfigFile.default()
    config.cogito.predictor = "cogito_app_echo_predictor:Predictor"
    config.cogito.server.cache_dir = str(tmp_path)
    config.cogito.server.readiness_file = str(tmp_path / "readiness.lock")
    config_path = tmp_path / "cogito.yaml"
    config.save_to_file(str(config_path))

    application = Application(str(config_path))
    status, body = asyncio.run(post(application.app, "/v1/predict", {"value": 2}))

    assert status == 200
    assert json.loads(body)["result"] == 4
    assert list(application.map_model_to_instance) == [
        "cogito_app_echo_predictor:Predictor"
    ]


def test_v2_single_predictor_runs_in_process_on_its_route(
    tmp_path, echo_predictor, no_workers
):
    application = Application(write_v2_config(tmp_path))
    status, body = asyncio.run(post(application.app, "/v1/echo", {"value": 3}))

    assert status == 200
    assert json.loads(body)["result"] == 6


BLOCKING_PREDICTOR = textwrap.dedent(
    """
    import asyncio

    release = None


    class Predictor:
        def setup(self):
            pass

        async def predict(self, value: int) -> int:
            global release
            if release is None:
                release = asyncio.Event()
            await release.wait()
            return value
    """
)


def test_v2_single_predictor_route_runs_its_threads_at_once(
    tmp_path, monkeypatch, no_workers
):
    (tmp_path / "cogito_app_blocking_predictor.py").write_text(BLOCKING_PREDICTOR)
    monkeypatch.syspath_prepend(str(tmp_path))
    app = Application(
        write_v2_config(tmp_path, module="cogito_app_blocking_predictor")
    ).app

    async def scenario():
        busy = [
            asyncio.create_task(post(app, "/v1/echo", {"value": n})) for n in range(3)
        ]
        for _ in range(20):
            await asyncio.sleep(0)
        # The predictor declares threads: 3, so a fourth call is turned away.
        rejected = await post_with_headers(app, "/v1/echo", {"value": 3})
        sys.modules["cogito_app_blocking_predictor"].release.set()
        return rejected, await asyncio.gather(*busy)

    (rejected_status, rejected_headers, _), served = asyncio.run(scenario())

    assert rejected_status == 429
    assert rejected_headers["retry-after"] == "1"
    assert [status for status, _ in served] == [200, 200, 200]


@pytest.mark.parametrize(
    "resources, devices",
    [
        ("resources: {gpus: 1}", "0"),
        ("resources: {gpu_memory: 0.5}", "0"),
        ("resources: {gpu_compute: 50}", "0"),
    ],
)
def test_v2_predictor_with_gpu_resources_runs_in_a_worker_on_its_route(
    tmp_path, echo_predictor, monkeypatch, resources, devices
):
    monkeypatch.setattr(
        gateway,
        "gpu_inventory",
        lambda: GPUInventory(
            devices=(GPUDevice(index=0, uuid="GPU-0", name="A100", total_memory=GB),)
        ),
    )

    application = Application(write_v2_config(tmp_path, resources))

    assert application.supervisor is not None
    assert application.map_model_to_instance == {}
    assert application.supervisor["echo"].spec.cuda_visible_devices == devices
    assert "/v1/echo" in application.app.openapi()["paths"]


UPPER_PREDICTOR = textwrap.dedent(
    """
    class Predictor:
        def setup(self):
            pass

        def predict(self, text: str) -> str:
            return text.upper()
    """
)

TIMES_PREDICTOR = textwrap.dedent(
    """
    import asyncio
    import os


    class Predictor:
        async def setup(self):
            # Blocks until the test lets it finish, when it sets a release file.
            release = os.environ.get("COGITO_TEST_RELEASE_SETUP")
            while release and not os.path.exists(release):
                await asyncio.sleep(0.02)

        async def predict(self, value: int, times: int = 2) -> int:
            return value * times
    """
)

BROKEN_PREDICTOR = textwrap.dedent(
    """
    class Predictor:
        def setup(self):
            raise RuntimeError("no weights")

        def predict(self, value: int) -> int:
            return value
    """
)

V2_MULTI_CONFIG = textwrap.dedent(
    """
    config_version: 2
    cogito:
      trainer: train:Trainer
      server:
        name: Multi
        description: Two predictors
        version: 0.1.0
        fastapi: {{host: 127.0.0.1, port: 8000}}
        cache_dir: {cache_dir}
        readiness_file: {cache_dir}/readiness.lock
        return_traceback_on_response: {return_traceback}
      predictors:
        - name: upper
          class: {upper}:Predictor
          route: {{name: Upper, description: Upper case, path: "{upper_path}"}}
          threads: 2
        - name: times
          class: {times}:Predictor{times_fields}
    """
)


@pytest.fixture
def two_predictors(tmp_path, monkeypatch):
    """A v2 config with two predictors, both classes named Predictor."""
    for module, source in {
        "cogito_app_upper_predictor": UPPER_PREDICTOR,
        "cogito_app_times_predictor": TIMES_PREDICTOR,
        "cogito_app_broken_predictor": BROKEN_PREDICTOR,
    }.items():
        (tmp_path / f"{module}.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))

    def write(
        times="cogito_app_times_predictor",
        return_traceback=False,
        upper_path="/v1/upper",
        times_fields="",
    ):
        config_path = tmp_path / "cogito.yaml"
        config_path.write_text(
            V2_MULTI_CONFIG.format(
                cache_dir=tmp_path,
                upper="cogito_app_upper_predictor",
                times=times,
                return_traceback=str(return_traceback).lower(),
                upper_path=upper_path,
                times_fields=textwrap.indent(times_fields, " " * 6),
            )
        )
        return str(config_path)

    return write


async def get(app, path):
    """GET path through the whole ASGI app, see post()."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [],
        "client": ("test", 1),
        "server": ("test", 80),
    }
    sent = []

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)
    [start] = [m for m in sent if m["type"] == "http.response.start"]
    return start["status"], json.loads(
        b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    )


def assert_no_worker_left():
    assert not multiprocessing.active_children()


def test_worker_mode_shows_one_route_per_predictor_in_openapi(two_predictors):
    application = Application(two_predictors())
    schema = application.app.openapi()

    # The predictor without a route gets the path cogito init proposes.
    assert {path for path in schema["paths"] if path.startswith("/v1/")} == {
        "/v1/upper",
        "/v1/times",
    }
    upper = schema["paths"]["/v1/upper"]["post"]
    times = schema["paths"]["/v1/times"]["post"]
    request_refs = {
        operation["requestBody"]["content"]["application/json"]["schema"]["$ref"]
        for operation in (upper, times)
    }
    assert request_refs == {
        "#/components/schemas/upperRequest",
        "#/components/schemas/timesRequest",
    }
    schemas = schema["components"]["schemas"]
    assert set(schemas["upperRequest"]["properties"]) == {"text"}
    assert set(schemas["timesRequest"]["properties"]) == {"value", "times"}
    assert schemas["upperResponse"]["properties"]["result"]["type"] == "string"
    assert schemas["timesResponse"]["properties"]["result"]["type"] == "integer"


@pytest.mark.parametrize(
    "upper_path",
    [
        "/v1/{kind}",
        "/v1/{kind}/",
        "/{path:path}",
        "/v1/{kind:path}",
        "/{version}/times",
        "/{version}/{kind}",
    ],
)
def test_routes_that_overlap_are_rejected(two_predictors, upper_path):
    # times gets /v1/times, which upper's path would also match.
    with pytest.raises(ValueError, match="'upper'.*'times'.*overlap"):
        Application(two_predictors(upper_path=upper_path))


@pytest.mark.parametrize(
    "first, second, overlap",
    [
        # alepalma91: both take '/v1/sdxl/predict'.
        ("/v1/{model}/predict", "/v1/sdxl/{action}", True),
        # ivanmunozruiz: both take '/v1/times'.
        ("/{a}/times", "/v1/{b}", True),
        # vbuenog and ivanmunozruiz: typed convertors, both take '/v1/1'.
        ("/v1/{id:int}", "/v1/{n:int}", True),
        ("/v1/{id:float}", "/v1/{n:float}", True),
        ("/v1/{id:uuid}", "/v1/{n:uuid}", True),
        # Convertor types are not compared.
        ("/v1/{id:int}", "/v1/sdxl", True),
        ("/v1/{rest:path}", "/v1/sdxl/predict", True),
        ("/v1/{rest:path}", "/v1", True),
        ("/v1/{model}", "/v2/{model}", False),
        ("/v1/{model}", "/v1/{model}/predict", False),
        ("/v1/sdxl", "/v1/flux", False),
        ("/", "/v1/sdxl", False),
    ],
)
def test_paths_overlap_when_a_request_could_match_both(first, second, overlap):
    assert _paths_may_overlap(first, second) is overlap
    assert _paths_may_overlap(second, first) is overlap


def test_routes_that_only_share_a_prefix_are_accepted(two_predictors):
    application = Application(two_predictors(upper_path="/v1/{kind}/upper"))

    assert "/v1/{kind}/upper" in application.app.openapi()["paths"]


def test_predictors_start_without_a_limit_unless_they_set_start_timeout(
    two_predictors,
):
    application = Application(two_predictors(times_fields="\nstart_timeout: 900"))

    assert application.supervisor["upper"].start_timeout is None
    assert application.supervisor["times"].start_timeout == 900


def test_each_route_runs_in_the_worker_of_its_predictor(two_predictors):
    application = Application(two_predictors())
    app = application.app

    async def scenario():
        async with app.router.lifespan_context(app):
            return (
                await post(app, "/v1/upper", {"text": "abc"}),
                await post(app, "/v1/times", {"value": 3, "times": 4}),
                await get(app, "/health-check"),
            )

    (upper_status, upper), (times_status, times), health = asyncio.run(scenario())

    assert (upper_status, json.loads(upper)["result"]) == (200, "ABC")
    assert (times_status, json.loads(times)["result"]) == (200, 12)
    assert health == (
        200,
        {"status": "OK", "predictors": {"upper": "ready", "times": "ready"}},
    )
    assert application.map_model_to_instance == {}
    assert_no_worker_left()


def test_health_check_is_503_until_every_predictor_is_set_up(
    two_predictors, tmp_path, monkeypatch
):
    release = tmp_path / "release-setup"
    monkeypatch.setenv("COGITO_TEST_RELEASE_SETUP", str(release))
    application = Application(two_predictors())
    app = application.app
    readiness_file = tmp_path / "readiness.lock"

    async def scenario():
        before = await get(app, "/health-check")
        context = app.router.lifespan_context(app)
        startup = asyncio.create_task(context.__aenter__())
        # Until upper is up: times blocks in setup() for as long as the test wants.
        deadline = time.monotonic() + 60
        while not application.supervisor["upper"].is_available():
            assert time.monotonic() < deadline, "upper did not start"
            await asyncio.sleep(0.02)
        during = await get(app, "/health-check")
        file_during = readiness_file.exists()
        release.touch()
        await startup
        try:
            after = await get(app, "/health-check")
        finally:
            await context.__aexit__(None, None, None)
        return before, during, file_during, after

    before, during, file_during, after = asyncio.run(scenario())

    assert before == (
        503,
        {
            "status": "ERROR",
            "message": "Service is not ready",
            "predictors": {"upper": "unavailable", "times": "unavailable"},
        },
    )
    assert during[0] == 503
    assert during[1]["predictors"]["times"] == "unavailable"
    assert not file_during
    assert after == (
        200,
        {"status": "OK", "predictors": {"upper": "ready", "times": "ready"}},
    )
    assert not readiness_file.exists()
    assert_no_worker_left()


def test_health_check_is_503_while_a_predictor_is_down(two_predictors):
    application = Application(two_predictors())
    app = application.app

    async def scenario():
        async with app.router.lifespan_context(app):
            ready = await get(app, "/health-check")
            worker = application.supervisor["times"]
            # As if it were restarting: no worker to send requests to.
            worker.is_available = lambda: False
            down = await get(app, "/health-check")
            del worker.is_available
            return ready, down, await get(app, "/health-check")

    ready, down, back = asyncio.run(scenario())

    assert ready[0] == 200
    assert down == (
        503,
        {
            "status": "ERROR",
            "message": "Service is not ready",
            "predictors": {"upper": "ready", "times": "unavailable"},
        },
    )
    assert back[0] == 200
    assert_no_worker_left()


def test_a_predictor_failing_setup_stops_the_application(two_predictors, tmp_path):
    app = Application(two_predictors(times="cogito_app_broken_predictor")).app

    async def scenario():
        async with app.router.lifespan_context(app):
            pass

    with pytest.raises(SystemExit):
        asyncio.run(scenario())
    assert not (tmp_path / "readiness.lock").exists()
    assert_no_worker_left()


def test_a_shutdown_while_a_predictor_is_setting_up_leaves_no_worker(
    two_predictors, tmp_path, monkeypatch
):
    # Never released: times stays in setup() until the shutdown.
    monkeypatch.setenv("COGITO_TEST_RELEASE_SETUP", str(tmp_path / "never"))
    application = Application(two_predictors())
    app = application.app

    async def scenario():
        context = app.router.lifespan_context(app)
        startup = asyncio.create_task(context.__aenter__())
        deadline = time.monotonic() + 60
        while not application.supervisor["upper"].is_available():
            assert time.monotonic() < deadline, "upper did not start"
            await asyncio.sleep(0.02)
        # What uvicorn does on SIGTERM during startup.
        startup.cancel()
        with pytest.raises(asyncio.CancelledError):
            await startup
        return time.monotonic()

    cancelled = asyncio.run(scenario())

    # At once, not when the start of times gives up (start_timeout).
    assert time.monotonic() - cancelled < 30
    assert not (tmp_path / "readiness.lock").exists()
    assert_no_worker_left()


@pytest.mark.parametrize(
    "error, status",
    [
        (WorkerUnavailableError("upper", "worker is restarting"), 503),
        (WorkerTimeoutError("upper", 5), 504),
    ],
)
def test_worker_errors_reach_their_handlers(two_predictors, error, status):
    application = Application(two_predictors())

    async def predict(inputs, timeout=None):
        raise error

    application.supervisor["upper"].predict = predict

    response_status, body = asyncio.run(
        post(application.app, "/v1/upper", {"text": "a"})
    )

    assert response_status == status
    assert json.loads(body) == {"detail": str(error)}


def test_worker_route_runs_its_threads_at_once(two_predictors):
    application = Application(two_predictors())
    app = application.app

    async def scenario():
        release = asyncio.Event()

        async def predict(inputs, timeout=None):
            await release.wait()
            return inputs["text"]

        application.supervisor["upper"].predict = predict
        busy = [
            asyncio.create_task(post(app, "/v1/upper", {"text": str(n)}))
            for n in range(2)
        ]
        for _ in range(20):
            await asyncio.sleep(0)
        # upper declares threads: 2, so a third call is turned away.
        rejected = await post(app, "/v1/upper", {"text": "2"})
        release.set()
        return rejected, await asyncio.gather(*busy)

    (rejected_status, _), served = asyncio.run(scenario())

    assert rejected_status == 429
    assert [status for status, _ in served] == [200, 200]


@pytest.mark.parametrize("return_traceback", [False, True])
def test_a_predictor_error_in_a_worker_is_answered_as_in_process(
    two_predictors, return_traceback, caplog
):
    application = Application(two_predictors(return_traceback=return_traceback))

    async def predict(inputs, timeout=None):
        raise WorkerPredictionError(
            "upper", "division by zero", "Traceback (in the worker)"
        )

    application.supervisor["upper"].predict = predict

    with caplog.at_level(logging.ERROR):
        status, body = asyncio.run(post(application.app, "/v1/upper", {"text": "a"}))

    # Whatever the response says, the log has the worker's traceback.
    [record] = [r for r in caplog.records if "invocation failed" in r.message]
    assert "division by zero" in record.getMessage()
    assert "Traceback (in the worker)" in record.getMessage()
    assert record.exc_info is None
    assert status == 500
    expected = {"message": "division by zero"}
    if return_traceback:
        expected["traceback"] = "Traceback (in the worker)"
    assert json.loads(body) == expected


@pytest.fixture
def cpu_only(monkeypatch):
    """A host without GPUs, whatever this machine has."""
    monkeypatch.setattr(gateway, "gpu_inventory", lambda: GPUInventory())
    monkeypatch.setattr(handlers, "gpu_inventory", lambda: GPUInventory())


def test_resources_in_process_on_a_cpu_only_host(
    tmp_path, echo_predictor, no_workers, cpu_only
):
    application = Application(write_v2_config(tmp_path))

    status, body = asyncio.run(get(application.app, "/resources"))

    assert status == 200
    assert body == {
        "devices": [],
        "predictors": {
            "echo": {
                "allocation": None,
                "usage": {"pid": os.getpid(), "gpu_memory_used": None},
            }
        },
    }
    assert "/resources" in application.app.openapi()["paths"]


def test_resources_in_worker_mode_lists_every_predictor_and_its_worker(
    two_predictors, cpu_only
):
    application = Application(two_predictors())
    app = application.app

    async def scenario():
        async with app.router.lifespan_context(app):
            pids = {
                name: application.supervisor[name].pid for name in ("upper", "times")
            }
            return pids, await get(app, "/resources")

    pids, (status, body) = asyncio.run(scenario())

    assert status == 200
    assert body["devices"] == []
    assert set(body["predictors"]) == {"upper", "times"}
    for name, predictor in body["predictors"].items():
        assert predictor["allocation"] == {
            "gpus": 0,
            "isolation": None,
            "mig_instance": None,
            "devices": None,
            "cuda_visible_devices": None,
            "gpu_memory_limit": None,
            "gpu_compute": None,
        }
        assert predictor["usage"] == {"pid": pids[name], "gpu_memory_used": None}
        assert pids[name] not in (None, os.getpid())
    assert_no_worker_left()


def _scrape_gpu_gauges(application):
    """The GPU gauges of a real /metrics scrape, by (name, predictor, device)."""
    [route] = [r for r in application.app.routes if r.path == "/metrics"]
    response = asyncio.run(route.endpoint(None))
    assert response.status_code == 200
    return {
        (sample.name, sample.labels.get("predictor"), sample.labels["device"]): (
            sample.value
        )
        for family in text_string_to_metric_families(response.body.decode())
        for sample in family.samples
        if sample.name.startswith("gpu_") and sample.name != "gpu_faults_total"
    }


def _one_gpu(index):
    return GPUInventory(devices=(GPUDevice(index, f"GPU-{index}", "NVIDIA L4", GB),))


@pytest.fixture
def gpu_usage_of_this_process(monkeypatch):
    """Every GPU shows this process using 1024 bytes and 7% of it."""
    pid = os.getpid()

    def usage(indices, utilization_read_at=None):
        return {
            index: GPUUsage(
                memory_used=0,
                memory_free=0,
                utilization_gpu=12,
                utilization_memory=1,
                processes={pid: 1024},
                process_utilization={pid: 7},
            )
            for index in indices
        }

    monkeypatch.setattr(handlers, "gpu_usage", usage)
    monkeypatch.setattr(handlers, "host_pid_namespace", lambda: True)


def test_metrics_export_the_gpu_gauges_of_the_resources_read(
    tmp_path,
    echo_predictor,
    no_workers,
    cpu_only,
    gpu_usage_of_this_process,
    monkeypatch,
):
    monkeypatch.setattr(handlers, "gpu_inventory", lambda: _one_gpu(0))
    application = Application(write_v2_config(tmp_path))

    # The documented names, labels and values, whatever the OTel exporter adds
    # to its own series.
    assert _scrape_gpu_gauges(application) == {
        ("gpu_memory_used_bytes", "echo", "0"): 1024,
        ("gpu_utilization_percent", "echo", "0"): 7,
        ("gpu_device_utilization_percent", None, "0"): 12,
    }


def test_each_application_exports_only_its_own_gpu_gauges(
    tmp_path,
    echo_predictor,
    no_workers,
    cpu_only,
    gpu_usage_of_this_process,
    monkeypatch,
):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    monkeypatch.setattr(handlers, "gpu_inventory", lambda: _one_gpu(0))
    first = Application(write_v2_config(tmp_path / "a"))
    # Built later, on another GPU: it must not take over the first one's gauges.
    monkeypatch.setattr(handlers, "gpu_inventory", lambda: _one_gpu(1))
    second = Application(write_v2_config(tmp_path / "b"))

    assert {key[2] for key in _scrape_gpu_gauges(first)} == {"0"}
    assert {key[2] for key in _scrape_gpu_gauges(second)} == {"1"}


BATCH_PREDICTOR = textwrap.dedent(
    """
    import threading
    from typing import List

    from pydantic import BaseModel

    from cogito import BasePredictor


    class Item(BaseModel):
        value: int


    class Predictor(BasePredictor):
        batches = []

        def setup(self):
            pass

        def predict(self, value: int) -> int:
            return value * 2

        def predict_batch(self, inputs: List[Item]) -> List[int]:
            Predictor.batches.append([item.value for item in inputs])
            return [item.value * 3 for item in inputs]


    class BlockingPredictor(Predictor):
        release = threading.Event()

        def predict_batch(self, inputs: List[Item]) -> List[int]:
            Predictor.batches.append([item.value for item in inputs])
            BlockingPredictor.release.wait(5)
            return [item.value for item in inputs]
    """
)


@pytest.fixture
def batch_predictor(tmp_path, monkeypatch):
    (tmp_path / "cogito_app_batch_predictor.py").write_text(BATCH_PREDICTOR)
    monkeypatch.syspath_prepend(str(tmp_path))
    yield
    sys.modules.pop("cogito_app_batch_predictor", None)


def test_in_process_route_predicts_through_the_batcher_when_enabled(
    tmp_path, batch_predictor, no_workers
):
    config_path = write_v2_config(
        tmp_path,
        "batching: {enabled: true, max_batch_size: 3, max_wait_ms: 60000}",
        module="cogito_app_batch_predictor",
    )
    application = Application(config_path)

    async def main():
        async with application.app.router.lifespan_context(application.app):
            responses = await asyncio.gather(
                *(
                    post(application.app, "/v1/echo", {"value": value})
                    for value in (1, 2, 3)
                )
            )
            assert not application._batcher._closed
        return responses

    responses = asyncio.run(main())

    assert [status for status, _ in responses] == [200, 200, 200]
    bodies = [json.loads(body) for _, body in responses]
    assert [body["result"] for body in bodies] == [3, 6, 9]
    assert [body["input"] for body in bodies] == [
        {"value": 1},
        {"value": 2},
        {"value": 3},
    ]
    assert set(bodies[0]) == {"inference_time_seconds", "input", "result"}
    batches = sys.modules["cogito_app_batch_predictor"].Predictor.batches
    assert sorted(batches[0]) == [1, 2, 3] and len(batches) == 1
    # The shutdown of the app closes the batcher.
    assert application._batcher._closed


def _scrape_batch_counts(application, predictor):
    """
    The observation counts of the batching histograms of a real /metrics scrape
    for predictor: (batches, requests). The registry is process-wide, so tests
    compare them before and after.
    """
    [route] = [r for r in application.app.routes if r.path == "/metrics"]
    response = asyncio.run(route.endpoint(None))
    assert response.status_code == 200
    counts = {
        sample.name: sample.value
        for family in text_string_to_metric_families(response.body.decode())
        for sample in family.samples
        if sample.labels.get("predictor") == predictor
        and sample.name in ("batch_size_count", "batch_queue_wait_milliseconds_count")
    }
    return (
        counts.get("batch_size_count", 0),
        counts.get("batch_queue_wait_milliseconds_count", 0),
    )


def test_in_process_batches_show_on_metrics(tmp_path, batch_predictor, no_workers):
    config_path = write_v2_config(
        tmp_path,
        "batching: {enabled: true, max_batch_size: 3, max_wait_ms: 60000}",
        module="cogito_app_batch_predictor",
    )
    application = Application(config_path)
    # Labelled as the route's inference duration histogram, with the class name.
    before = _scrape_batch_counts(application, "Predictor")

    async def main():
        async with application.app.router.lifespan_context(application.app):
            return await asyncio.gather(
                *(post(application.app, "/v1/echo", {"value": v}) for v in (1, 2, 3))
            )

    responses = asyncio.run(main())

    assert [status for status, _ in responses] == [200, 200, 200]
    after = _scrape_batch_counts(application, "Predictor")
    # One batch of three requests.
    assert (after[0] - before[0], after[1] - before[1]) == (1, 3)


@pytest.mark.parametrize(
    "batching", ["", "batching: {enabled: false, max_batch_size: 3, max_wait_ms: 10}"]
)
def test_in_process_route_does_not_batch_unless_enabled(
    tmp_path, batch_predictor, no_workers, batching
):
    config_path = write_v2_config(
        tmp_path, batching, module="cogito_app_batch_predictor"
    )
    application = Application(config_path)

    status, body = asyncio.run(post(application.app, "/v1/echo", {"value": 2}))

    assert application._batcher is None
    assert status == 200
    # predict, not predict_batch.
    assert json.loads(body)["result"] == 4


@pytest.mark.parametrize(
    "batching, missing",
    [
        (
            "batching: {enabled: true, max_wait_ms: 10}",
            "batching.max_batch_size",
        ),
        (
            "batching: {enabled: true, max_batch_size: 3}",
            "batching.max_wait_ms",
        ),
        (
            "batching: {enabled: true}",
            "batching.max_batch_size and batching.max_wait_ms",
        ),
    ],
)
def test_batching_enabled_without_its_limits_fails_at_startup(
    tmp_path, batch_predictor, no_workers, batching, missing
):
    config_path = write_v2_config(
        tmp_path, batching, module="cogito_app_batch_predictor"
    )

    with pytest.raises(ValueError, match=f"batching is enabled without {missing}"):
        Application(config_path)


def test_batching_in_worker_mode_batches_in_the_worker(
    tmp_path, batch_predictor, monkeypatch
):
    monkeypatch.setattr(gateway, "gpu_inventory", lambda: _one_gpu(0))
    config_path = write_v2_config(
        tmp_path,
        "resources: {gpus: 1}\n"
        "batching: {enabled: true, max_batch_size: 3, max_wait_ms: 60000}",
        module="cogito_app_batch_predictor",
    )
    application = Application(config_path)
    app = application.app

    async def scenario():
        async with app.router.lifespan_context(app):
            return await asyncio.gather(
                *(post(app, "/v1/echo", {"value": value}) for value in (1, 2, 3))
            )

    responses = asyncio.run(scenario())

    spec = application.supervisor["echo"].spec
    assert (spec.max_batch_size, spec.max_wait_ms) == (3, 60000)
    # predict_batch triples, predict doubles: the full batch ran in the worker.
    assert [(status, json.loads(body)["result"]) for status, body in responses] == [
        (200, 3),
        (200, 6),
        (200, 9),
    ]
    assert application.map_model_to_instance == {}
    assert_no_worker_left()


def test_worker_batches_show_on_the_gateway_metrics(
    tmp_path, batch_predictor, monkeypatch
):
    monkeypatch.setattr(gateway, "gpu_inventory", lambda: _one_gpu(0))
    config_path = write_v2_config(
        tmp_path,
        "resources: {gpus: 1}\n"
        "batching: {enabled: true, max_batch_size: 3, max_wait_ms: 60000}",
        module="cogito_app_batch_predictor",
    )
    application = Application(config_path)
    app = application.app
    before = _scrape_batch_counts(application, "echo")

    async def scenario():
        async with app.router.lifespan_context(app):
            responses = await asyncio.gather(
                *(post(app, "/v1/echo", {"value": value}) for value in (1, 2, 3))
            )
            # The worker reports the batch on its own message, which may come
            # after the responses.
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                after = await asyncio.to_thread(
                    _scrape_batch_counts, application, "echo"
                )
                if after != before:
                    break
                await asyncio.sleep(0.01)
            return responses, after

    responses, after = asyncio.run(scenario())

    assert [status for status, _ in responses] == [200, 200, 200]
    # Labelled with the predictor's name, as its inference duration histogram.
    assert (after[0] - before[0], after[1] - before[1]) == (1, 3)
    assert_no_worker_left()


@pytest.mark.parametrize(
    "queue, capacity",
    [
        # threads: 3 in the config: a batch of 2 plus max(3, 2) queued.
        ("", 5),
        # max_queue_size replaces that default: a batch of 2 plus 1 queued.
        (", max_queue_size: 1", 3),
    ],
)
def test_batching_in_worker_mode_answers_429_past_its_capacity(
    tmp_path, batch_predictor, no_workers, monkeypatch, queue, capacity
):
    monkeypatch.setattr(gateway, "gpu_inventory", lambda: _one_gpu(0))
    config_path = write_v2_config(
        tmp_path,
        "resources: {gpus: 1}\n"
        f"batching: {{enabled: true, max_batch_size: 2, max_wait_ms: 10{queue}}}",
        module="cogito_app_batch_predictor",
    )
    application = Application(config_path)
    app = application.app

    async def scenario():
        release = asyncio.Event()
        sent = []

        async def predict(inputs, timeout=None):
            sent.append(inputs)
            await release.wait()
            return inputs["value"]

        application.supervisor["echo"].predict = predict
        held = [
            asyncio.create_task(post(app, "/v1/echo", {"value": n}))
            for n in range(capacity)
        ]
        await until(lambda: len(sent) == capacity)
        rejected = await post(app, "/v1/echo", {"value": 9})
        release.set()
        return rejected, await asyncio.gather(*held), sent

    (rejected_status, _), served, sent = asyncio.run(scenario())

    assert rejected_status == 429
    assert [status for status, _ in served] == [200] * capacity
    # Each request crosses as the item of predict_batch, validated here.
    assert sent == [{"value": n} for n in range(capacity)]


def test_batching_in_worker_mode_without_its_limits_fails_at_startup(
    tmp_path, batch_predictor, no_workers, monkeypatch
):
    monkeypatch.setattr(gateway, "gpu_inventory", lambda: _one_gpu(0))
    config_path = write_v2_config(
        tmp_path,
        "resources: {gpus: 1}\nbatching: {enabled: true, max_batch_size: 3}",
        module="cogito_app_batch_predictor",
    )

    with pytest.raises(
        ValueError,
        match="batching is enabled without batching.max_wait_ms",
    ):
        Application(config_path)


def test_under_sustained_load_the_batch_after_a_full_one_is_full(
    tmp_path, batch_predictor, no_workers
):
    # server.threads is 1 by default: a full batch of 4 still queues up behind
    # the running one, and only the request after it gets a 429.
    config_path = write_v2_config(
        tmp_path,
        "batching: {enabled: true, max_batch_size: 4, max_wait_ms: 200}",
        module="cogito_app_batch_predictor",
    )
    config_path_text = (
        open(config_path).read().replace(":Predictor", ":BlockingPredictor")
    )
    open(config_path, "w").write(config_path_text)
    application = Application(config_path)
    module = sys.modules["cogito_app_batch_predictor"]

    async def main():
        async with application.app.router.lifespan_context(application.app):

            def send(values):
                return [
                    asyncio.ensure_future(
                        post(application.app, "/v1/echo", {"value": value})
                    )
                    for value in values
                ]

            running = send(range(4))
            while not module.Predictor.batches:
                await asyncio.sleep(0.01)
            queued = send(range(4, 8))
            while application._batcher._in_flight < 8:
                await asyncio.sleep(0.01)
            rejected = await post(application.app, "/v1/echo", {"value": 9})
            module.BlockingPredictor.release.set()
            served = await asyncio.wait_for(asyncio.gather(*running, *queued), 5)
        return rejected, served

    (rejected_status, _), served = asyncio.run(main())

    assert rejected_status == 429
    assert [status for status, _ in served] == [200] * 8
    assert module.Predictor.batches == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_a_full_batch_queue_is_answered_with_429(tmp_path, batch_predictor, no_workers):
    # threads: 3 in the config: one batch of 1 plus 3 queued are in flight.
    config_path = write_v2_config(
        tmp_path,
        "batching: {enabled: true, max_batch_size: 1, max_wait_ms: 0}",
        module="cogito_app_batch_predictor",
    )
    config_path_text = (
        open(config_path).read().replace(":Predictor", ":BlockingPredictor")
    )
    open(config_path, "w").write(config_path_text)
    application = Application(config_path)
    module = sys.modules["cogito_app_batch_predictor"]

    async def main():
        async with application.app.router.lifespan_context(application.app):
            held = [
                asyncio.ensure_future(
                    post(application.app, "/v1/echo", {"value": value})
                )
                for value in range(4)
            ]
            while application._batcher._in_flight < 4:
                await asyncio.sleep(0.01)
            rejected = await post_with_headers(
                application.app, "/v1/echo", {"value": 9}
            )
            module.BlockingPredictor.release.set()
            served = await asyncio.wait_for(asyncio.gather(*held), 5)
        return rejected, served

    (rejected_status, rejected_headers, _), served = asyncio.run(main())

    assert rejected_status == 429
    assert rejected_headers["retry-after"] == "1"
    assert [status for status, _ in served] == [200, 200, 200, 200]


@pytest.mark.parametrize(
    "batching, capacity",
    [
        # threads: 3 in the config: the queue defaults to max(3, max_batch_size).
        ("batching: {enabled: true, max_batch_size: 2, max_wait_ms: 10}", 2 + 3),
        ("batching: {enabled: true, max_batch_size: 4, max_wait_ms: 10}", 4 + 4),
        (
            "batching: {enabled: true, max_batch_size: 2, max_wait_ms: 10, "
            "max_queue_size: 7}",
            2 + 7,
        ),
    ],
)
def test_batching_max_queue_size_bounds_the_batcher(
    tmp_path, batch_predictor, no_workers, batching, capacity
):
    application = Application(
        write_v2_config(tmp_path, batching, module="cogito_app_batch_predictor")
    )

    assert application._batcher._capacity == capacity


def test_a_duck_typed_predictor_is_batched_over_predict(
    tmp_path, echo_predictor, no_workers
):
    # ECHO_PREDICTOR does not inherit from BasePredictor nor define predict_batch.
    application = Application(
        write_v2_config(
            tmp_path, "batching: {enabled: true, max_batch_size: 2, max_wait_ms: 10}"
        )
    )

    async def main():
        async with application.app.router.lifespan_context(application.app):
            return await asyncio.gather(
                *(post(application.app, "/v1/echo", {"value": v}) for v in (1, 2))
            )

    responses = asyncio.run(main())

    assert [status for status, _ in responses] == [200, 200]
    assert [json.loads(body)["result"] for _, body in responses] == [2, 4]
