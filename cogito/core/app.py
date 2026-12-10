import asyncio
import functools
import inspect
import itertools
import logging
import os
import re
import sys
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Union

import uvicorn
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError

from cogito.api.handlers import (
    GPUResourcesReader,
    create_health_check_handler,
    create_metrics_handler,
    create_resources_handler,
    version_handler,
)
from cogito.api.responses import (
    ErrorResponse,
    BadRequestResponse,
)
from cogito.core.batcher import Batcher
from cogito.core.metrics import record_batch
from cogito.core.config import ConfigFile
from cogito.core.config.v2.base import CogitoConfig as CogitoConfigV2
from cogito.core.config.v2.route import RouteConfig
from cogito.core.exceptioin_handlers import (
    bad_request_exception_handler,
    predictor_out_of_memory_exception_handler,
    too_many_requests_exception_handler,
    validation_exception_handler,
    worker_timeout_exception_handler,
    worker_unavailable_exception_handler,
)
from cogito.core.exceptions import (
    BadRequestError,
    ConfigFileNotFoundError,
    NoThreadsAvailableError,
    PredictorOutOfMemoryError,
    SetupError,
    WorkerStartError,
    WorkerTimeoutError,
    WorkerUnavailableError,
)
from cogito.core.gateway import (
    build_worker_specs,
    forward_to_worker,
    load_predictor_class,
    predictor_batching,
    predictor_threads,
)
from cogito.core.logging import get_logger
from cogito.core.models import BasePredictor
from cogito.core.utils import (
    batch_item_model,
    check_batch_item_model,
    create_request_model,
    create_routes_semaphores,
    get_predictor_handler_return_type,
    instance_class,
    run_predict_batch,
    wrap_handler,
    readiness_context,
)
from cogito.core.worker import WorkerSupervisor


class Application:
    _logger: logging.Logger
    ready: bool

    def __init__(
        self,
        config_file_path: str = "./cogito.yaml",
        logger: Union[Any, logging.Logger] = None,
    ):

        self._logger = logger or Application._get_default_logger()

        try:
            self.config = ConfigFile.load_from_file(os.path.join(f"{config_file_path}"))
        except ConfigFileNotFoundError as e:
            self._logger.warning(
                "config file does not exist. Using default configuration.",
                extra={"error": str(e), "config_file_path": config_file_path},
            )
            self.config = ConfigFile.default()

        # Worker mode: each predictor runs in its own worker process, and this
        # one is the gateway that routes requests to them.
        self.supervisor: Optional[WorkerSupervisor] = None
        if not self.config.cogito.runs_in_process:
            self.supervisor = WorkerSupervisor(
                build_worker_specs(self.config),
                # No limit unless the predictor sets one: in process, setup()
                # runs for as long as it takes.
                start_timeout=None,
                start_timeouts={
                    predictor.name: predictor.get_start_timeout
                    for predictor in self.config.cogito.get_predictors
                },
            )

        if self.config.cogito.get_server_cache_dir:
            os.environ["HF_HOME"] = self.config.cogito.get_server_cache_dir
            os.environ["COGITO_HOME"] = self.config.cogito.get_server_cache_dir
        else:
            os.environ["HF_HOME"] = os.path.expanduser("/.cogito/models")
            os.environ["COGITO_HOME"] = os.path.expanduser("/.cogito/models")

        @asynccontextmanager
        async def lifespan(app: FastAPI):

            try:
                await self.setup(app)
            except SetupError as e:
                self._logger.critical(
                    "Unable to start application",
                    extra={"error": e},
                    exc_info=True,
                )
                sys.exit(1)

            # One try for the start too: a shutdown while a predictor is still
            # loading cancels the await, and stop() then aborts the start in its
            # thread, so no worker outlives the gateway.
            try:
                if self.supervisor is not None:
                    try:
                        # Returns once every predictor is loaded and set up.
                        await asyncio.to_thread(self.supervisor.start)
                    except WorkerStartError as e:
                        self._logger.critical(
                            "Unable to start application",
                            extra={"predictor": e.predictor, "error": e.detail},
                        )
                        sys.exit(1)

                with readiness_context(self.config.cogito.get_server_readiness_file):
                    yield
            finally:
                if self._batcher is not None:
                    await self._batcher.aclose()
                if self.supervisor is not None:
                    await asyncio.to_thread(self.supervisor.stop)

        self.app = FastAPI(
            title=self.config.cogito.get_server_name,
            version=self.config.cogito.get_server_version,
            description=self.config.cogito.get_server_description,
            debug=self.config.cogito.get_fastapi_debug,
            lifespan=lifespan,
        )

        # FastAPIInstrumentor.instrument_app(self.app, excluded_urls=",".join(
        #        ["/health-check", "/metrics", "/docs", "/openapi.json"]))

        self.app.logger = self._logger

        self._set_default_routes()

        self.map_model_to_instance: Dict[str, BasePredictor] = {}
        # The batcher of the in-process predictor, when it enables batching.
        self._batcher: Optional[Batcher] = None
        if self.supervisor is None:
            self._add_in_process_route()
        else:
            self._add_worker_routes()

        self.app.add_exception_handler(BadRequestError, bad_request_exception_handler)
        self.app.add_exception_handler(
            RequestValidationError, validation_exception_handler
        )
        self.app.add_exception_handler(
            NoThreadsAvailableError, too_many_requests_exception_handler
        )
        self.app.add_exception_handler(
            WorkerTimeoutError, worker_timeout_exception_handler
        )
        self.app.add_exception_handler(
            WorkerUnavailableError, worker_unavailable_exception_handler
        )
        self.app.add_exception_handler(
            PredictorOutOfMemoryError, predictor_out_of_memory_exception_handler
        )

    def _add_in_process_route(self) -> None:
        """The route of the single predictor, run in this process"""
        map_route_to_model: Dict[str, str] = {}

        route = self.config.cogito.get_route
        route_path = self.config.cogito.get_route_path
        predictor_string = self.config.cogito.get_predictor

        self._logger.info("Adding route", extra={"route": route})
        map_route_to_model[route_path] = predictor_string
        if predictor_string not in self.map_model_to_instance:
            predictor = instance_class(predictor_string)
            self.map_model_to_instance[predictor_string] = predictor
        else:
            self._logger.info(
                "Predictor class already loaded",
                extra={"predictor": predictor_string},
            )

        model = self.map_model_to_instance.get(predictor_string)
        response_model = get_predictor_handler_return_type(model)
        semaphores = create_routes_semaphores(
            self.config, is_async=inspect.iscoroutinefunction(model.predict)
        )

        # Only config v2 declares predictors, and batching with them.
        predictors = (
            self.config.cogito.get_predictors
            if isinstance(self.config.cogito, CogitoConfigV2)
            else []
        )
        batching = None
        for predictor in predictors:
            if predictor_batching(predictor) is None:
                continue
            if len(predictors) != 1:
                raise ValueError(
                    f"predictor '{predictor.name}' enables batching, which is "
                    "only supported for a single predictor run in process"
                )
            batching = predictor_batching(predictor)
        if batching is not None:
            # BatchingConfig already requires max_batch_size and max_wait_ms
            # when batching is enabled.
            self._batcher = Batcher(
                functools.partial(run_predict_batch, model),
                max_batch_size=batching.max_batch_size,
                max_wait_ms=batching.max_wait_ms,
                # The batched handler does not take the server.threads
                # semaphore. The batcher accepts max_batch_size plus
                # batching.max_queue_size requests in flight, the running batch
                # included. Unset, the queue takes the larger of the
                # predictor's threads (server.threads when it sets none) and
                # max_batch_size, so a full batch can always queue up behind the
                # running one. A request past that is answered with 429.
                max_queue_size=(
                    batching.max_queue_size
                    if batching.max_queue_size is not None
                    else max(
                        self.config.cogito.get_server_threads,
                        batching.max_batch_size,
                    )
                ),
                # Labelled as the route's inference duration histogram is.
                on_batch=functools.partial(
                    record_batch, predictor_string.split(":")[1]
                ),
            )

        handler = wrap_handler(
            descriptor=predictor_string,
            original_handler=getattr(
                self.map_model_to_instance.get(predictor_string), "predict"
            ),
            semaphore=semaphores[predictor_string],
            response_model=response_model,
            config=self.config,
            batcher=self._batcher,
        )

        self.app.add_api_route(
            route_path,
            handler,
            methods=["POST"],
            name=self.config.cogito.get_route_name,
            description=self.config.cogito.get_route_description,
            tags=self.config.cogito.get_route_tags,
            response_model=response_model,
            responses={
                500: {"model": ErrorResponse},
                400: {"model": BadRequestResponse},
            },
        )

    def _add_worker_routes(self) -> None:
        """One route per predictor, run in the worker of its predictor"""
        predictors = self.config.cogito.get_predictors
        paths = {
            predictor.get_route_path.rstrip("/") or "/"
            for predictor in predictors
            if predictor.get_route_path is not None
        }
        routes = []
        for predictor in predictors:
            # A single predictor keeps the route it gets in process.
            route = (
                self.config.cogito.get_route
                if len(predictors) == 1
                else predictor.get_route
            )
            if route is None:
                # The path cogito init proposes for a predictor after the first.
                path = f"/v1/{predictor.name}"
                if path in paths:
                    raise ValueError(
                        f"predictor '{predictor.name}' declares no route and its "
                        f"default path '{path}' is already taken"
                    )
                paths.add(path)
                route = RouteConfig(
                    name=predictor.name,
                    description=f"Make a prediction with {predictor.name}",
                    path=path,
                    tags=[],
                )
            routes.append((predictor, route))
        _reject_overlapping_routes(routes)

        for predictor, route in routes:
            self._logger.info(
                "Adding route",
                extra={"route": route, "predictor": predictor.name},
            )
            predictor_class = load_predictor_class(predictor.get_class)
            response_model = get_predictor_handler_return_type(
                predictor_class, name=predictor.name
            )
            # Models and metrics are named after the predictor, not its class:
            # two predictors may share a class name.
            descriptor = f"{predictor.get_class.split(':')[0]}:{predictor.name}"
            threads = predictor_threads(self.config, predictor)
            batching = predictor_batching(predictor)
            item_model = None
            if batching is not None:
                # The worker batches the requests, one message each: as in
                # process, the route accepts max_batch_size plus
                # batching.max_queue_size requests at once, the running batch
                # included, and answers 429 past that. Unset, the queue takes
                # the larger of the predictor's threads and max_batch_size.
                threads = batching.max_batch_size + (
                    batching.max_queue_size
                    if batching.max_queue_size is not None
                    else max(threads, batching.max_batch_size)
                )
                item_model = batch_item_model(predictor_class)
            original_handler = forward_to_worker(
                self.supervisor, predictor.name, predictor_class, item_model
            )
            if item_model is not None:
                check_batch_item_model(
                    item_model, create_request_model(descriptor, original_handler)[1]
                )
            handler = wrap_handler(
                descriptor=descriptor,
                original_handler=original_handler,
                semaphore=asyncio.Semaphore(threads),
                response_model=response_model,
                config=self.config,
            )

            self.app.add_api_route(
                route.path,
                handler,
                methods=["POST"],
                name=route.name,
                description=route.description,
                tags=route.tags,
                response_model=response_model,
                responses={
                    500: {"model": ErrorResponse},
                    400: {"model": BadRequestResponse},
                },
            )

    def _set_default_routes(self) -> None:
        """Include default routes"""
        self.app.add_api_route(
            "/health-check",
            create_health_check_handler(
                self.config.cogito.get_server_readiness_file, self.supervisor
            ),
            methods=["GET"],
            name="health_check",
            description=(
                "Health check endpoint. Returns 200 while the readiness file "
                "exists and contains the readiness sentinel and, in worker mode, "
                "the worker of every predictor is running; 503 otherwise. In "
                "worker mode the response lists the state of each predictor."
            ),
            tags=["health"],
            responses={
                503: {"description": "Service Unavailable: service is not ready"}
            },
        )

        # One NVML reader for /resources and the GPU gauges of /metrics.
        gpu_reader = GPUResourcesReader(self.config, self.supervisor)

        self.app.add_api_route(
            "/metrics",
            create_metrics_handler(gpu_reader),
            methods=["GET"],
            name="metrics",
            description="Metrics endpoint",
            tags=["metrics"],
        )

        self.app.add_api_route(
            "/resources",
            create_resources_handler(self.config, self.supervisor, reader=gpu_reader),
            methods=["GET"],
            name="resources",
            description=(
                "GPU resources endpoint. Lists the GPUs this process may use with "
                "their current memory and utilisation, and each predictor's GPU "
                "allocation (in worker mode) and the device memory NVML reports "
                "for its process (null when it cannot be told whole, e.g. a GPU "
                "NVML cannot read, CUDA MPS, or outside the host's PID "
                "namespace). devices is empty on a CPU-only host."
            ),
            tags=["resources"],
        )

        self.app.add_api_route(
            "/version",
            version_handler,
            methods=["GET"],
            name="version",
            description="Version endpoint",
            tags=["version"],
        )

    async def setup(self, app: FastAPI):
        self._logger.info("Setting up application", extra={})
        for predictor in self.map_model_to_instance.values():
            try:
                self._logger.debug(
                    "Setting up predictor",
                    extra={"predictor": predictor.__class__.__name__},
                )
                # if is courutine
                if asyncio.iscoroutinefunction(predictor.setup):
                    await predictor.setup()
                else:
                    predictor.setup()
            except Exception as e:
                self._logger.critical(
                    "Unable to setting up predictor",
                    extra={"predictor": predictor.__class__.__name__, "error": e},
                    exc_info=True,
                )
                raise SetupError(predictor.__class__.__name__, e) from e

    def run(self):
        uvicorn.run(
            self.app,
            host=self.config.cogito.get_fastapi_host,
            port=self.config.cogito.get_fastapi_port,
        )
    
    def dev(self, host: str, port: int):
        uvicorn.run(
            "cogito.core.app.Application",
            host=host,
            port=port,
            reload=True,
            reload_dirs=["cogito-sandbox"],
        )

    @classmethod
    def _get_default_logger(cls):
        return get_logger("cogito.app")


def _reject_overlapping_routes(routes) -> None:
    """
    Raise ValueError if a request could match the route of two predictors: only
    the first would ever get it. '/v1/{model}' takes '/v1/sdxl', and
    '/v1/{model}/predict' and '/v1/sdxl/{action}' both take '/v1/sdxl/predict'.
    Equal paths are already rejected by the config.

    A parameter takes any segment and a path convertor everything after it,
    whatever their convertors: '/v1/{id:int}' and '/v1/sdxl' are rejected too.
    """
    for (first, first_route), (second, second_route) in itertools.combinations(
        routes, 2
    ):
        if _paths_may_overlap(first_route.path, second_route.path):
            raise ValueError(
                f"routes of predictors '{first.name}' ({first_route.path}) "
                f"and '{second.name}' ({second_route.path}) overlap"
            )


def _segments(path: str) -> List[str]:
    # '/v1/sdxl' and '/v1/sdxl/' reach the same handler.
    stripped = path.strip("/")
    return stripped.split("/") if stripped else []


def _paths_may_overlap(a: str, b: str) -> bool:
    """Whether some request path matches both route paths, segment by segment"""
    a_segments, b_segments = _segments(a), _segments(b)
    for index in range(max(len(a_segments), len(b_segments))):
        a_segment = a_segments[index] if index < len(a_segments) else None
        b_segment = b_segments[index] if index < len(b_segments) else None
        # A path convertor takes the rest of the request path, '/' included.
        if any(
            segment is not None and re.search(r"{[^}]*:path}", segment)
            for segment in (a_segment, b_segment)
        ):
            return True
        if a_segment is None or b_segment is None:
            return False
        if not _segments_may_overlap(a_segment, b_segment):
            return False
    return True


def _segments_may_overlap(a: str, b: str) -> bool:
    # A segment with a parameter may take any segment, whatever its convertor.
    if "{" in a or "{" in b:
        return True
    return a == b
