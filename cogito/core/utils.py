import asyncio
from contextlib import contextmanager
import functools
import importlib
import inspect
import logging
import os
import threading
import time
import traceback
import types
from inspect import Parameter, signature
from typing import (
    Annotated,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

try:
    # Pydantic v2
    from pydantic.fields import FieldInfo as Field
except ImportError:
    # Pydantic v1
    from pydantic.fields import Field

from pydantic import create_model

from cogito.api.responses import ErrorResponse, ResultResponse
from cogito.core.config.file import ConfigFile
from cogito.core.exceptions import (
    ModelDownloadError,
    NoThreadsAvailableError,
    BadRequestError,
    PredictorOutOfMemoryError,
    WorkerPredictionError,
    WorkerTimeoutError,
    WorkerUnavailableError,
)
from cogito.core.metrics import inference_duration_histogram
from cogito.core.model_store import download_gcp_model, download_huggingface_model
from cogito.core.models import BasePredictor


def instance_class(class_path) -> Any:
    """
    Instance a class from a string path
    """
    path, class_name = class_path.split(":")
    module = importlib.import_module(f"{path}")


def instance_class(class_path) -> Any:
    """
    Instance a class from a string path
    """
    if not class_path:
        raise ValueError(f"No class path {class_path} specified.")

    path, class_name = class_path.split(":")
    module = importlib.import_module(f"{path}")

    if not hasattr(module, class_name):
        raise AttributeError(f"Class {class_name} not found in module {path}")
    if not hasattr(module, class_name):
        raise AttributeError(f"Class {class_name} not found in module {path}")

    object_class = getattr(module, class_name)
    object_class = getattr(module, class_name)

    # Build an instance of the class
    instance = object_class()
    instance = object_class()

    # Instantiate and return the class
    return instance
    return instance


def get_predictor_handler_return_type(
    predictor: BasePredictor, name: Optional[str] = None
):
    """This method returns the type of the output of the predictor.predict method

    The response model is named after name, the predictor's class name by default.
    """
    # Get the return type of the predictor.predict method
    return_type = predictor.predict.__annotations__.get("return", Any)

    return _result_response_model(
        f"{name or predictor.__class__.__name__}Response", return_type
    )


def get_predictor_batch_return_type(
    predictor: BasePredictor, name: Optional[str] = None
):
    """Response model of the predictor's predict_batch override.

    The result is typed with the return hint of the concrete override, so an
    ``async def predict_batch(...) -> List[R]`` validates ``List[R]``. Each item
    may also be an ErrorResponse, the error of an item that failed: a
    ``List[R]`` hint becomes ``List[Union[R, ErrorResponse]]``, Annotated
    metadata kept. The model is named after name, the predictor's class name by
    default.
    """
    predict_batch = type(predictor).predict_batch
    _check_predict_batch_override(predict_batch)
    return_type = get_type_hints(predict_batch, include_extras=True).get(
        "return", List[Any]
    )
    return_type = _with_item_errors(return_type)

    return _result_response_model(
        f"{name or predictor.__class__.__name__}BatchResponse", return_type
    )


def _with_item_errors(return_type: Any) -> Any:
    """Widen the item type of a list hint to Union[item, ErrorResponse]."""
    if get_origin(return_type) is Annotated:
        inner, *metadata = get_args(return_type)
        return Annotated[(_with_item_errors(inner), *metadata)]
    if get_origin(return_type) in (list, List):
        (item_type,) = get_args(return_type) or (Any,)
        return List[Union[item_type, ErrorResponse]]
    return return_type


def _result_response_model(model_name: str, return_type: Any):
    # Create a new dynamic type based on ResultResponse, with the correct module and annotated field
    return_class = type(
        model_name,
        (ResultResponse,),
        {
            "__annotations__": {
                "result": return_type
            },  # Annotate the result field with the return type
            "__module__": ResultResponse.__module__,  # Ensure the module is set correctly for Pydantic
        },
    )

    return return_class


def wrap_handler(
    descriptor: str,
    original_handler: Callable,
    response_model: ResultResponse,
    semaphore: Optional[Union[asyncio.Semaphore, threading.Semaphore]] = None,
    config: ConfigFile = None,
) -> Callable:
    class_name, input_model = create_request_model(descriptor, original_handler)

    return_input = config.get_cogito_param('server.return_input_on_response') if config else True
    return_traceback = (
        config.get_cogito_param('server.return_traceback_on_response') if config else False
    )

    # Check if the original handler is an async function
    # Fixme Unify handler after replacing status checking model with file based mode.
    if inspect.iscoroutinefunction(original_handler):

        async def handler(input: input_model):
            async def a_timed_handler(input):
                result = None
                try:
                    dict_input = input.model_dump()
                except:
                    dict_input = input.dict()

                try:
                    start_time = time.time()
                    result = await original_handler(**dict_input)
                    end_time = time.time() - start_time
                    inference_duration_histogram.record(
                        end_time * 1000, {"predictor": class_name, "async": True}
                    )
                    # todo Count successful requests
                except (
                    BadRequestError,
                    PredictorOutOfMemoryError,
                    WorkerTimeoutError,
                    WorkerUnavailableError,
                ):
                    # Answered by their exception handlers.
                    raise
                except WorkerPredictionError as e:
                    # Failed in a worker: answer as in process, with the
                    # predictor's own message and traceback. Logged with the
                    # worker's traceback: the one here only shows the forward.
                    logging.error(
                        "predictor handler invocation failed: %s\n%s",
                        e.message,
                        e.traceback or "(no traceback from the worker)",
                        extra={"predictor": e.predictor},
                    )
                    return ErrorResponse(
                        message=e.message,
                        traceback=e.traceback if return_traceback else None,
                    ).to_json_response()
                except Exception as e:
                    logging.exception("predictor handler invocation failed")
                    # todo Count failed requests
                    return ErrorResponse(
                        message=str(e),
                        traceback=traceback.format_exc() if return_traceback else None,
                    ).to_json_response()

                return response_model(
                    inference_time_seconds=end_time,
                    input=dict_input if return_input else None,
                    result=result,
                )

            if not semaphore:
                return await a_timed_handler(input)
            else:
                if semaphore.locked():
                    raise NoThreadsAvailableError(descriptor)
                await semaphore.acquire()
                try:
                    return await a_timed_handler(input)
                finally:
                    semaphore.release()

    else:

        def handler(input: input_model):
            def timed_handler(input):
                result = None
                try:
                    dict_input = input.model_dump()
                except:
                    dict_input = input.dict()
                try:
                    start_time = time.time()
                    result = original_handler(**dict_input)
                    end_time = time.time() - start_time
                    inference_duration_histogram.record(
                        end_time * 1000, {"predictor": class_name, "async": False}
                    )
                    # todo Count successful requests
                except (
                    BadRequestError,
                    PredictorOutOfMemoryError,
                    WorkerTimeoutError,
                    WorkerUnavailableError,
                ):
                    # Answered by their exception handlers.
                    raise
                except Exception as e:
                    logging.exception("predictor handler invocation failed")
                    # todo Count failed requests
                    return ErrorResponse(
                        message=str(e),
                        traceback=traceback.format_exc() if return_traceback else None,
                    ).to_json_response()

                return response_model(
                    inference_time_seconds=end_time,
                    input=dict_input if return_input else None,
                    result=result,
                )

            if not semaphore:
                return timed_handler(input)
            else:
                # Runs in a threadpool thread: the semaphore must be a
                # threading one, acquired without blocking.
                if not semaphore.acquire(blocking=False):
                    raise NoThreadsAvailableError(descriptor)
                try:
                    return timed_handler(input)
                finally:
                    semaphore.release()

    handler.__annotations__ = {"input": input_model, "return": response_model}
    logging.debug(
        f"Handler of {original_handler.__name__} annotated with {handler.__annotations__}"
    )
    return handler


# TODO: Maybe the return is not correct: class_name,input_model
# It is only used to create the input model
# class_name must be resolved outside of this function
def create_request_model(descriptor, original_handler):
    return _create_request_model(descriptor, original_handler, "Request")


def create_batch_request_model(descriptor, predict_batch):
    """Request model of a predict_batch override, named <class>BatchRequest.

    One field per parameter of predict_batch, typed with its hints, e.g.
    ``inputs: List[Item]``. Annotated metadata and Field(...) defaults are kept
    whole, so ``Annotated[List[Item], Field(max_length=32)]`` and
    ``List[Item] = Field(..., max_length=32)`` both cap the batch size.
    """
    _check_predict_batch_override(predict_batch)
    return _create_request_model(
        descriptor, predict_batch, "BatchRequest", keep_constraints=True
    )


def _check_predict_batch_override(predict_batch):
    if getattr(predict_batch, "__func__", predict_batch) is BasePredictor.predict_batch:
        raise TypeError(
            "The predictor does not override predict_batch: batch models are "
            "built from the type hints of its own predict_batch"
        )


def overrides_predict_batch(predictor: BasePredictor) -> bool:
    """Whether the predictor's class, or a parent of it, overrides predict_batch."""
    return type(predictor).predict_batch is not BasePredictor.predict_batch


async def run_predict_batch(predictor: BasePredictor, inputs: List[Any]) -> List[Any]:
    """Predict a batch with predict_batch, or by looping over predict.

    A predict_batch override, def or async def, gets the whole list in one call
    and must return a list with one result per input.
    Without one, predict is called once per input, in order, with the input's
    fields as keyword arguments, as the single-item handler does. Each input is
    a pydantic model of predict's parameters or a mapping of them; a mapping is
    validated with predict's request model first, so it gets the same
    validation, coercion and defaults as a single-item request. Every input is
    validated before predict runs on any of them. A def predict
    or override runs in a worker thread, so it does not block the event loop;
    whatever it returns that is awaitable is awaited.

    A failed item does not fail the batch: an override may return an Exception
    instance as the result of an item, and an Exception that predict raises for
    an input becomes the result of that input. batch_item_responses turns them
    into one ErrorResponse per failed item.
    """
    inputs = list(inputs)
    if overrides_predict_batch(predictor):
        results = await _call(predictor.predict_batch, inputs)
        if not isinstance(results, list) or len(results) != len(inputs):
            raise ValueError(
                f"{type(predictor).__name__}.predict_batch must return a list "
                f"with one result per input: got {_describe(results)} for "
                f"{len(inputs)} inputs"
            )
        return results

    all_kwargs = [_predict_kwargs(item, type(predictor)) for item in inputs]
    return [await _predict_item(predictor, kwargs) for kwargs in all_kwargs]


async def _predict_item(predictor: BasePredictor, kwargs: Dict[str, Any]) -> Any:
    try:
        return await _call(predictor.predict, **kwargs)
    except Exception as e:
        return e


def batch_item_responses(
    results: List[Any], return_traceback: bool = False, predictor: str = None
) -> List[Any]:
    """Map each failed item of a batch to its own ErrorResponse.

    An Exception among the results of run_predict_batch becomes an
    ErrorResponse with its message, and its traceback when return_traceback,
    as the single-item handler answers; a WorkerPredictionError keeps the
    predictor's own message and traceback. Every failure is logged. The other
    results are returned as they are, in the same order.
    """
    return [
        (
            _item_error_response(result, return_traceback, predictor)
            if isinstance(result, Exception)
            else result
        )
        for result in results
    ]


def _item_error_response(
    error: Exception, return_traceback: bool, predictor: Optional[str]
) -> ErrorResponse:
    if isinstance(error, WorkerPredictionError):
        message, error_traceback = error.message, error.traceback
        predictor = error.predictor
    else:
        message = str(error)
        error_traceback = "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        )
    logging.error(
        "batch item failed: %s\n%s",
        message,
        error_traceback or "(no traceback)",
        extra={"predictor": predictor},
    )
    return ErrorResponse(
        message=message,
        traceback=error_traceback if return_traceback else None,
    )


async def _call(function: Callable, /, *args: Any, **kwargs: Any) -> Any:
    if inspect.iscoroutinefunction(function):
        result = await function(*args, **kwargs)
    else:
        result = await asyncio.to_thread(function, *args, **kwargs)
    if inspect.isawaitable(result):
        result = await result
    return result


def _describe(results: Any) -> str:
    if isinstance(results, list):
        return f"{len(results)} results"
    return type(results).__name__


def _predict_kwargs(item: Any, predictor_class: type) -> Dict[str, Any]:
    if not hasattr(item, "model_dump") and not hasattr(item, "dict"):
        item = _predict_request_model(predictor_class)(**item)
    dump = getattr(item, "model_dump", None) or item.dict
    return dump()


@functools.lru_cache(maxsize=None)
def _predict_request_model(predictor_class: type) -> Any:
    # predict bound to the class: its signature and hints without self.
    predict = types.MethodType(predictor_class.predict, predictor_class)
    _, request_model = create_request_model(
        f"predict:{predictor_class.__name__}", predict
    )
    return request_model


def _create_request_model(descriptor, original_handler, suffix, keep_constraints=False):
    sig = signature(original_handler)
    type_hints = get_type_hints(original_handler, include_extras=keep_constraints)

    _, class_name = descriptor.split(":")

    input_fields = {}
    for name, param in sig.parameters.items():
        param_type = type_hints.get(name, Any)
        if keep_constraints and isinstance(param.default, Field):
            input_fields[name] = (param_type, param.default)
            continue
        default_value = param.default if param.default != Parameter.empty else ...
        if not isinstance(default_value, type(...)):  # Comprueba si no es Ellipsis
            if isinstance(default_value, Field):
                default_value = default_value.default
        input_fields[name] = (param_type, Field(default=default_value))
    input_model = create_model(f"{class_name}{suffix}", **input_fields)
    return class_name, input_model


def model_download(model_path: str) -> str:
    """
    Download a model from various sources based on the model path format.
    Supported formats:
    - Google Cloud Storage: gs://bucket/path/to/model
    - Hugging Face: repo_owner/repo_name
    """
    cache_dir = os.getenv("COGITO_HOME")
    os.environ["HF_HOME"] = cache_dir

    try:
        if model_path.startswith("gs://"):
            return download_gcp_model(model_path, cache_dir)
        return download_huggingface_model(model_path, cache_dir)
    except Exception as e:
        raise ModelDownloadError(model_path, e)


def create_routes_semaphores(
    config: ConfigFile, is_async: bool
) -> Dict[str, Union[asyncio.Semaphore, threading.BoundedSemaphore]]:
    """Create the semaphore that limits the predictor to `server.threads`.

    An async predictor runs on the event loop, so it gets an asyncio.Semaphore.
    A sync predictor runs in FastAPI's threadpool, so it needs a thread-safe
    threading.BoundedSemaphore instead.
    """
    threads = config.cogito.get_server_threads
    semaphores = {}
    semaphores[config.cogito.get_predictor] = (
        asyncio.Semaphore(threads) if is_async else threading.BoundedSemaphore(threads)
    )

    return semaphores


# Dependencia para limitar la concurrencia
async def limit_concurrent_requests(semaphore: asyncio.Semaphore):
    await semaphore.acquire()  # Bloquea si se alcanzó el límite

    try:
        yield  # Ejecuta la lógica de la ruta
    finally:
        semaphore.release()  # Libera el semáforo al finalizar


READINESS_FILE_CONTENT = "ready"


def get_readiness_file_path(readiness_file: str) -> str:
    """Expand the configured readiness file path (~ and env vars)."""
    return os.path.expandvars(os.path.expanduser(readiness_file))


def is_ready(readiness_file: str) -> bool:
    """Check the readiness file exists and holds the readiness sentinel."""
    try:
        with open(get_readiness_file_path(readiness_file)) as f:
            return f.read().strip() == READINESS_FILE_CONTENT
    except OSError:
        return False


@contextmanager
def readiness_context(readiness_file: str) -> Iterator[None]:
    full_readiness_file = get_readiness_file_path(readiness_file)
    folder = os.path.dirname(full_readiness_file)
    if folder:
        os.makedirs(folder, exist_ok=True)

    with open(full_readiness_file, "w") as f:
        f.write(READINESS_FILE_CONTENT)
    try:
        yield
    finally:
        try:
            os.remove(full_readiness_file)
        except FileNotFoundError:
            # Already removed, e.g. by an operator manually draining traffic
            # (see the "Using the Readiness File" section in the README).
            pass
