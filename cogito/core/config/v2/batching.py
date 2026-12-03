import logging
from typing import Optional

from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)

_LIMITS = ("max_batch_size", "max_wait_ms", "max_queue_size")


class BatchingConfig(BaseModel):
    """
    Dynamic batching of a predictor.

    - enabled: groups concurrent requests into batches. Defaults to false.
    - max_batch_size: most requests in one batch, at least 1. Required when
      enabled.
    - max_wait_ms: most milliseconds a request waits for its batch to fill up,
      0 or more. Required when enabled.
    - max_queue_size: most requests waiting behind the running batch, at least
      1. Defaults to the larger of the predictor's threads (server.threads when
      it sets none) and max_batch_size. A request past max_batch_size +
      max_queue_size in flight is answered with 429. It has no upper bound:
      every request it lets wait is held in memory.

    The limits are strict integers: a YAML boolean is rejected, not read as 1
    or 0.
    """

    enabled: bool = False
    max_batch_size: Optional[int] = Field(None, ge=1, strict=True)
    max_wait_ms: Optional[int] = Field(None, ge=0, strict=True)
    max_queue_size: Optional[int] = Field(None, ge=1, strict=True)

    @model_validator(mode="after")
    def _validate_limits(self):
        if not self.enabled:
            ignored = [field for field in _LIMITS if getattr(self, field) is not None]
            if ignored:
                logger.warning(
                    "batching is not enabled, so it ignores %s",
                    " and ".join(f"batching.{field}" for field in ignored),
                )
            return self
        missing = [
            field
            for field in ("max_batch_size", "max_wait_ms")
            if getattr(self, field) is None
        ]
        if missing:
            raise ValueError(
                "batching is enabled without "
                f"{' and '.join(f'batching.{field}' for field in missing)}"
            )
        if (
            self.max_queue_size is not None
            and self.max_queue_size < self.max_batch_size
        ):
            logger.warning(
                "batching.max_queue_size (%d) is smaller than "
                "batching.max_batch_size (%d): a full batch cannot always wait "
                "behind the running one, so requests may get 429 sooner",
                self.max_queue_size,
                self.max_batch_size,
            )
        return self

    @classmethod
    def default(cls):
        return cls()
