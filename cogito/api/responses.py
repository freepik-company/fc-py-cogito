from typing import Any, Literal, Optional

from fastapi.responses import JSONResponse
from pydantic import BaseModel


class ResultResponse(BaseModel):    
    inference_time_seconds: float
    input: Optional[dict[str, Any]] = None
    result: Any


class ErrorResponse(BaseModel):
    message: str
    traceback: Optional[str] = None

    def to_json_response(self) -> JSONResponse:
        return JSONResponse(
            status_code=500, content=self.model_dump(exclude_none=True)
        )


class BadRequestResponse(BaseModel):
    message: str

    def to_json_response(self) -> JSONResponse:
        return JSONResponse(status_code=400, content=self.model_dump())


class BatchItemResult(BaseModel):
    """One item of a batch response that succeeded: its result under "result"."""

    status: Literal["ok"] = "ok"
    result: Any


class BatchItemError(BaseModel):
    """One item of a batch response that failed: its error under "error"."""

    status: Literal["error"] = "error"
    error: ErrorResponse
