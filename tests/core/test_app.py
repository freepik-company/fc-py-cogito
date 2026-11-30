import asyncio
import json
import sys
import textwrap

import pytest

from cogito.core import worker
from cogito.core.app import Application
from cogito.core.config.file import ConfigFile
from cogito.core.exceptions import WorkerModeRequiredError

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
    return start["status"], b"".join(
        m.get("body", b"") for m in sent if m["type"] == "http.response.body"
    )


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
        rejected = await post(app, "/v1/echo", {"value": 3})
        sys.modules["cogito_app_blocking_predictor"].release.set()
        return rejected, await asyncio.gather(*busy)

    (rejected_status, _), served = asyncio.run(scenario())

    assert rejected_status == 429
    assert [status for status, _ in served] == [200, 200, 200]


@pytest.mark.parametrize(
    "resources",
    [
        "resources: {gpus: 1}",
        "resources: {gpu_memory: 0.5}",
        "resources: {gpu_compute: 50}",
    ],
)
def test_v2_predictor_with_gpu_resources_is_not_run_in_process(
    tmp_path, echo_predictor, no_workers, resources
):
    with pytest.raises(WorkerModeRequiredError):
        Application(write_v2_config(tmp_path, resources))
