from copy import deepcopy
from typing import List, Optional

from pydantic import Field, model_validator

from cogito.core.config.v1.base import CogitoConfig as v1

from cogito.core.config.v2.fastapi import FastAPIConfig
from cogito.core.config.v2.predictor import PredictorConfig
from cogito.core.config.v2.resources import ResourcesConfig
from cogito.core.config.v2.route import RouteConfig
from cogito.core.config.v2.server import ServerConfig


class CogitoConfig(v1):
    """
    Cogito configuration.
    """

    server: ServerConfig
    predictors: List[PredictorConfig] = Field(min_length=1)
    # v1's single predictor, replaced by predictors: kept off the v2 file.
    predictor: str = Field("", exclude=True)

    @model_validator(mode="after")
    def _validate_unique_predictors(self):
        # Predictors without a route are not compared: they have no path yet.
        names = set()
        paths = {}
        for predictor in self.predictors:
            if predictor.name in names:
                raise ValueError(
                    f"predictor names must be unique, '{predictor.name}' is "
                    f"declared more than once"
                )
            names.add(predictor.name)

            if predictor.get_route_path is None:
                continue
            # '/v1/sdxl' and '/v1/sdxl/' reach the same handler.
            path = predictor.get_route_path.rstrip("/") or "/"
            if path in paths:
                raise ValueError(
                    f"route paths must be unique, '{path}' is declared by "
                    f"predictors '{paths[path]}' and '{predictor.name}'"
                )
            paths[path] = predictor.name
        return self

    @classmethod
    def default(cls):
        return cls(
            server=ServerConfig.default(),
            trainer="train:Trainer",
            predictors=[
                PredictorConfig(
                    name="predictor",
                    class_path="predict:Predictor",
                    route=RouteConfig(
                        name="Predict",
                        description="Make a single prediction",
                        path="/v1/predict",
                        tags=["predict"],
                    ),
                )
            ],
        )

    @classmethod
    def get_server_config_class(cls):
        return ServerConfig

    @classmethod
    def get_fastapi_config_class(cls):
        return FastAPIConfig

    @classmethod
    def get_route_config_class(cls):
        return RouteConfig

    @property
    def get_predictors(self) -> List[PredictorConfig]:
        return self.predictors

    @property
    def get_predictor_names(self) -> List[str]:
        return [predictor.name for predictor in self.predictors]

    def get_predictor_config(self, name: str) -> PredictorConfig:
        for predictor in self.predictors:
            if predictor.name == name:
                return predictor
        raise KeyError(
            f"Unknown predictor '{name}', available: {self.get_predictor_names}"
        )

    @property
    def get_predictor(self) -> str:
        if len(self.predictors) != 1:
            raise ValueError(
                f"get_predictor needs exactly one predictor, got "
                f"{len(self.predictors)}: use get_predictors instead"
            )
        return self.predictors[0].class_path

    @property
    def runs_in_process(self) -> bool:
        """
        Whether the predictor runs in the server process, without workers.

        Only a single predictor without GPU resources does: gpu_memory and
        gpu_compute count even with gpus 0, since they cap the GPUs the predictor
        inherits and only a worker process applies them.
        """
        if len(self.predictors) != 1:
            return False
        resources = self.predictors[0].get_resources
        return (
            resources.gpus == 0
            and resources.gpu_memory is None
            and resources.gpu_compute is None
        )

    @property
    def _single_predictor(self) -> Optional[PredictorConfig]:
        return self.predictors[0] if len(self.predictors) == 1 else None

    @property
    def get_route(self) -> Optional[RouteConfig]:
        # A single predictor serves its own route, else server.route, else
        # v1's default one.
        predictor = self._single_predictor
        if predictor is None:
            return super().get_route
        return predictor.get_route or self.server.route or RouteConfig.default()

    @property
    def get_route_path(self) -> str:
        if self._single_predictor is None:
            return super().get_route_path
        return self.get_route.path

    @property
    def get_route_name(self) -> str:
        if self._single_predictor is None:
            return super().get_route_name
        return self.get_route.name

    @property
    def get_route_description(self) -> str:
        if self._single_predictor is None:
            return super().get_route_description
        return self.get_route.description

    @property
    def get_route_tags(self) -> List[str]:
        if self._single_predictor is None:
            return super().get_route_tags
        return self.get_route.tags

    @property
    def get_server_threads(self) -> int:
        # In v2 the concurrency is declared by each predictor; server.threads
        # still applies to a predictor that does not set its own.
        predictor = self._single_predictor
        if predictor is None or "threads" not in predictor.model_fields_set:
            return super().get_server_threads
        return predictor.get_threads

    def upgrade(self, version: int, config):
        """Upgrade the configuration to a newer version."""

        if config is None or version >= 2:
            return config

        # Work on a copy: the v1 upgrade mutates the configuration it receives
        previous_config = deepcopy(config)
        if version < 1:
            previous_config = v1.default().upgrade(version, previous_config)

        # The v1 single predictor becomes the only item of predictors
        route = previous_config.server.route
        if route is not None:
            route = RouteConfig(
                name=route.name,
                description=route.description,
                path=route.path,
                tags=route.tags if isinstance(route.tags, list) else [],
            )

        return __class__(
            # Unset fields keep their defaults: v0 declares cache_dir: str = None
            server=ServerConfig(
                **previous_config.server.model_dump(
                    exclude={"route"}, exclude_unset=True
                )
            ),
            trainer=previous_config.trainer,
            predictors=[
                PredictorConfig(
                    name="predictor",
                    class_path=previous_config.predictor,
                    route=route,
                    threads=previous_config.server.threads or 1,
                    resources=ResourcesConfig.default(),
                )
            ],
        )
