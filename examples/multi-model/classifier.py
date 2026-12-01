import os

from pydantic import BaseModel

from cogito import BasePredictor


class ClassifyResponse(BaseModel):
    label: str
    score: float
    # Set by cogito in this predictor's worker: the GPU it was placed on and
    # its compute share under CUDA MPS (unset without MPS).
    cuda_visible_devices: str
    mps_active_thread_percentage: str


class Predictor(BasePredictor):
    def setup(self):
        # Load the model here, not at import time: setup() only runs in the
        # worker, after cogito has pinned it to its GPU and set its limits.
        # e.g. self.model = pipeline("sentiment-analysis", device="cuda:0")
        self.positive_words = {"good", "great", "love", "excellent", "nice"}

    def predict(self, text: str) -> ClassifyResponse:
        words = text.lower().split()
        hits = sum(word in self.positive_words for word in words)
        score = hits / len(words) if words else 0.0
        return ClassifyResponse(
            label="positive" if score > 0 else "negative",
            score=score,
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            mps_active_thread_percentage=os.environ.get(
                "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", ""
            ),
        )
