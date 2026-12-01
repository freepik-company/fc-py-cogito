import asyncio
from typing import Callable, Dict, Optional, Tuple

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import generate_latest

from cogito._version import __version__
from cogito.core.utils import is_ready


def create_health_check_handler(readiness_file: str, supervisor=None) -> Callable:
    """
    Build the /health-check handler bound to the configured readiness file.

    With a WorkerSupervisor (worker mode) the service is also ready only while
    every predictor's worker is, and the response lists each predictor's state.
    """

    def check() -> Tuple[bool, Optional[Dict[str, str]]]:
        ready = is_ready(readiness_file)
        if supervisor is None:
            return ready, None
        predictors = {
            worker.spec.name: "ready" if worker.is_available() else "unavailable"
            for worker in supervisor
        }
        return ready and supervisor.is_ready(), predictors

    async def health_check_handler(request: Request) -> JSONResponse:
        # is_ready() does blocking file I/O; run it off the event loop thread.
        ready, predictors = await asyncio.to_thread(check)
        if ready:
            content = {"status": "OK"}
            status_code = 200
        else:
            content = {"status": "ERROR", "message": "Service is not ready"}
            status_code = 503
        if predictors is not None:
            content["predictors"] = predictors

        return JSONResponse(content, status_code=status_code)

    return health_check_handler


async def metrics_handler(request: Request) -> Response:
    return Response(content=generate_latest(), media_type="text/plain")


async def version_handler(request: Request) -> JSONResponse:
    return JSONResponse({"version": __version__})
