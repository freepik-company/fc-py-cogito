from typing import Optional

from cogito.core.config.file import build_config_file
from cogito.core.config.v2 import CogitoConfig as CogitoConfigV2
from cogito.core.utils import (
    create_request_model,
    get_predictor_handler_return_type,
    instance_class,
    wrap_handler,
)
from cogito.core.exceptions import (
    NoSetupMethodError,
    PredictorSelectionError,
    PredictorSetupError,
    WorkerModeRequiredError,
)


def _select_predictor(cogito, name: Optional[str]) -> str:
    """Return the class path of the predictor to run in this process."""

    # v0 and v1 declare a single, unnamed predictor without GPU resources.
    if not isinstance(cogito, CogitoConfigV2):
        if name is not None:
            raise PredictorSelectionError(
                f"Cannot select predictor '{name}': only a config_version 2 "
                f"file declares named predictors"
            )
        return cogito.get_predictor

    predictors = cogito.get_predictors
    if name is None:
        if len(predictors) != 1:
            raise PredictorSelectionError(
                f"The configuration declares {len(predictors)} predictors, "
                f"choose one with --predictor (predictor= in the SDK): "
                f"{', '.join(cogito.get_predictor_names)}"
            )
        selected = predictors[0]
    else:
        try:
            selected = cogito.get_predictor_config(name)
        except KeyError as e:
            raise PredictorSelectionError(e.args[0]) from e

    if not selected.runs_in_process:
        raise WorkerModeRequiredError(selected.name)
    return selected.get_class


# SDK Predictor class
class Predict:

    # Initialize predictor
    def __init__(self, config_path, predictor: Optional[str] = None):
        # Build config
        config = build_config_file(config_path)

        # Get predictor path and instance: the named one, else the only one
        self.predictor_path = _select_predictor(config.cogito, predictor)
        self.predictor_instance = instance_class(self.predictor_path)

        # Create input model from payload
        _, self.input_model_class = create_request_model(
            self.predictor_path, self.predictor_instance.predict
        )

        # Get response model type
        self.response_model = get_predictor_handler_return_type(self.predictor_instance)

    # Setup predictor calling setup method in the user's code
    def setup(self):
        try:
            if hasattr(self.predictor_instance, "setup") and callable(
                getattr(self.predictor_instance, "setup")
            ):
                self.predictor_instance.setup()
            else:
                raise NoSetupMethodError(self.predictor_instance.__class__.__name__)
        except Exception as e:
            raise PredictorSetupError(e) from e

    # Run predictor using the input model in the user's code
    def run(self, payload_data: dict) -> dict:
        input_model = self.input_model_class(**payload_data)

        # Wrap handler with response model
        handler = wrap_handler(
            descriptor=self.predictor_path,
            original_handler=self.predictor_instance.predict,
            response_model=self.response_model,
        )

        # Call handler with input model
        response = handler(input_model)

        # Print response in JSON format
        return response
