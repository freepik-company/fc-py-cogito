from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from cogito.core.config.v2.batching import BatchingConfig
from cogito.core.config.v2.resources import ResourcesConfig
from cogito.core.config.v2.route import RouteConfig


class PredictorConfig(BaseModel):
    """
    Predictor configuration.

    The predictor class is declared as `class` in the configuration file.
    """

    model_config = ConfigDict(populate_by_name=True)

    name: str
    class_path: str = Field(alias="class")
    route: Optional[RouteConfig] = None
    threads: int = Field(1, ge=1)
    resources: ResourcesConfig = Field(default_factory=ResourcesConfig)
    batching: Optional[BatchingConfig] = None
    # Seconds a worker may take to load and set up the predictor; None waits as
    # long as it takes, as in process.
    start_timeout: Optional[float] = Field(None, gt=0, allow_inf_nan=False)

    @property
    def get_class(self) -> str:
        return self.class_path

    @property
    def get_route(self) -> Optional[RouteConfig]:
        return self.route

    @property
    def get_route_path(self) -> Optional[str]:
        return self.route.path if self.route else None

    @property
    def get_threads(self) -> int:
        return self.threads

    @property
    def get_resources(self) -> ResourcesConfig:
        return self.resources

    @property
    def get_batching(self) -> Optional[BatchingConfig]:
        return self.batching

    @property
    def get_start_timeout(self) -> Optional[float]:
        return self.start_timeout

    @property
    def runs_in_process(self) -> bool:
        """
        Whether the predictor can run in the calling process, without a worker.

        gpu_memory and gpu_compute count even with gpus 0, since they cap the
        GPUs the predictor inherits and only a worker process applies them.
        """
        resources = self.get_resources
        return (
            resources.gpus == 0
            and resources.gpu_memory is None
            and resources.gpu_compute is None
        )
