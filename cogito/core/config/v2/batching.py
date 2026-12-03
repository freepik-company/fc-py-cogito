from typing import Optional

from pydantic import BaseModel, Field


class BatchingConfig(BaseModel):
    """
    Dynamic batching of a predictor.

    - enabled: groups concurrent requests into batches. Defaults to false.
    - max_batch_size: most requests in one batch, at least 1. Required when
      enabled.
    - max_wait_ms: most milliseconds a request waits for its batch to fill up,
      0 or more. Required when enabled.
    - max_queue_size: most requests waiting behind the running batch, at least
      1. Defaults to the larger of server.threads and max_batch_size. A request
      past max_batch_size + max_queue_size in flight is answered with 429.
    """

    enabled: bool = False
    max_batch_size: Optional[int] = Field(None, ge=1)
    max_wait_ms: Optional[int] = Field(None, ge=0)
    max_queue_size: Optional[int] = Field(None, ge=1)

    @classmethod
    def default(cls):
        return cls()
