import json
from typing import Optional

import click

from cogito.commands._help import RootOptionsCommand
from cogito.core.exceptions import ConfigFileNotFoundError, NoSetupMethodError
from cogito.lib.prediction import Predict


@click.command(cls=RootOptionsCommand)
@click.option(
    "--payload", type=str, required=True, help="The payload for the prediction"
)
@click.option(
    "--predictor",
    type=str,
    default=None,
    help="The name of the predictor to run, when the config declares several",
)
@click.pass_obj
def predict(ctx: click.Context, payload: str, predictor: Optional[str]) -> None:
    """
    Run a cogito prediction with the specified payload, printing the result to stdout.

    Example: python -m cogito.cli predict --predictor sdxl --payload '{"key": "value"}'
    """

    # Load config and initialize predictor
    try:
        config_path = ctx.get("config_path")
        payload_data = json.loads(payload)
        predict_sdk = Predict(config_path, predictor=predictor)
    except Exception as e:
        click.echo(f"Error initializing the predictor: {e}", err=True, color=True)
        exit(1)

    # Setup predictor
    try:
        predict_sdk.setup()
    except NoSetupMethodError as e:
        click.echo(f"Warning: {e}", err=True, color=True)
    except Exception as e:
        click.echo(f"Error setting up the predictor: {e}", err=True, color=True)
        exit(1)

    # Run predictor
    try:
        result = predict_sdk.run(payload_data)

        click.echo(result.model_dump_json(indent=4))
    except ConfigFileNotFoundError as e:
        click.echo(f"Config file not found: {e}", err=True, color=True)
        exit(1)
    except Exception as e:
        # print stack trace
        # traceback.print_exc()
        click.echo(f"Error: {e}", err=True, color=True)
        exit(1)
