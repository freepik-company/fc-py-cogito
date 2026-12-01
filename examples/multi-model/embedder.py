import hashlib
import os
from typing import List

from pydantic import BaseModel, Field

from cogito import BasePredictor


class EmbedResponse(BaseModel):
    embedding: List[float]
    # Set by cogito in this predictor's worker: the GPU it was placed on and
    # its compute share under CUDA MPS (unset without MPS).
    cuda_visible_devices: str
    mps_active_thread_percentage: str


class Predictor(BasePredictor):
    def setup(self):
        # Load the model here, not at import time: setup() only runs in the
        # worker, after cogito has pinned it to its GPU and set its limits.
        # e.g. self.model = SentenceTransformer("all-MiniLM-L6-v2", device="cuda")
        pass

    def predict(
        self, text: str, dimensions: int = Field(8, ge=1, le=32)
    ) -> EmbedResponse:
        digest = hashlib.sha256(text.encode()).digest()
        return EmbedResponse(
            embedding=[byte / 255 for byte in digest[:dimensions]],
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            mps_active_thread_percentage=os.environ.get(
                "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", ""
            ),
        )
