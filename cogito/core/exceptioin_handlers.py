from fastapi import Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder

from cogito.core.exceptions import (
    BadRequestError,
    BatcherQueueFullError,
    NoThreadsAvailableError,
    PredictorOutOfMemoryError,
    WorkerTimeoutError,
    WorkerUnavailableError,
)


async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=jsonable_encoder(
            {
                "detail": "There is an error with the request parameters.",
                "errors": exc.errors(),
                "body": exc.body,
            }
        ),
    )


async def too_many_requests_exception_handler(
    request: Request, exc: NoThreadsAvailableError
):
    if isinstance(exc, BatcherQueueFullError):
        detail = "The batch queue is full: try again later."
    else:
        detail = "There are no threads available to process the request."
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content=jsonable_encoder({"detail": detail}),
    )


async def bad_request_exception_handler(
    request: Request, exc: BadRequestError
) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content=jsonable_encoder(
            {
                "detail": exc.message,
            }
        ),
    )


async def worker_timeout_exception_handler(
    request: Request, exc: WorkerTimeoutError
) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
        content=jsonable_encoder({"detail": str(exc)}),
    )


async def worker_unavailable_exception_handler(
    request: Request, exc: WorkerUnavailableError
) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=jsonable_encoder({"detail": str(exc)}),
    )


async def predictor_out_of_memory_exception_handler(
    request: Request, exc: PredictorOutOfMemoryError
) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=jsonable_encoder({"detail": str(exc)}),
    )
