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
import collections.abc
from typing import (
    Annotated,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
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

from fastapi.exceptions import RequestValidationError
from pydantic import AliasChoices, AliasPath, BaseModel, ValidationError
from pydantic import Field as PydanticField
from pydantic import create_model

from cogito.api.responses import (
    BatchItemError,
    BatchItemResult,
    ErrorResponse,
    ResultResponse,
)
from cogito.core.batcher import BatchError, Batcher
from cogito.core.config.file import ConfigFile
from cogito.core.exceptions import (
    BatcherClosedError,
    ModelDownloadError,
    NoThreadsAvailableError,
    BadRequestError,
    GPUFaultError,
    PredictorOutOfMemoryError,
    WorkerPredictionError,
    WorkerTimeoutError,
    WorkerUnavailableError,
)
from cogito.core.metrics import inference_duration_histogram
from cogito.core.model_store import download_gcp_model, download_huggingface_model
from cogito.core.models import BasePredictor
from cogito.gpu import cuda_context_faulted, is_cuda_out_of_memory, is_fatal_gpu_error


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

    The result is typed with the return hint of the concrete override: each
    item of ``List[R]``, ``Sequence[R]``, ``Tuple[R, ...]`` or
    ``Optional[List[R]]`` (Annotated metadata kept) is either
    ``{"status": "ok", "result": R}`` or ``{"status": "error", "error":
    ErrorResponse}``, told apart by status, as batch_item_responses builds
    them. Any other return hint raises a TypeError. The model is named after
    name, the predictor's class name by default.
    """
    predict_batch = type(predictor).predict_batch
    _check_predict_batch_override(predict_batch)
    return_type = get_type_hints(predict_batch, include_extras=True).get(
        "return", List[Any]
    )
    model_name = f"{name or predictor.__class__.__name__}BatchResponse"
    return_type = _with_batch_items(return_type, f"{model_name}Item", return_type)

    return _result_response_model(model_name, return_type)


def _with_batch_items(return_type: Any, item_name: str, hint: Any) -> Any:
    """Replace the item type R of a batch return hint with its item union."""
    origin = get_origin(return_type)
    args = get_args(return_type)
    if origin is Annotated:
        return Annotated[(_with_batch_items(args[0], item_name, hint), *args[1:])]
    if origin in (Union, types.UnionType) and len(args) == 2 and type(None) in args:
        (inner,) = [arg for arg in args if arg is not type(None)]
        return Optional[_with_batch_items(inner, item_name, hint)]
    if return_type is list or origin is list:
        return List[_batch_item(item_name, args[0] if args else Any)]
    if origin is collections.abc.Sequence:
        return Sequence[_batch_item(item_name, args[0] if args else Any)]
    if origin is tuple and len(args) == 2 and args[1] is Ellipsis:
        return Tuple[_batch_item(item_name, args[0]), ...]
    raise TypeError(
        f"predict_batch must be annotated to return List[R], Sequence[R], "
        f"Tuple[R, ...] or Optional[List[R]] to build its batch response "
        f"model: got {hint!r}"
    )


def _batch_item(item_name: str, item_type: Any) -> Any:
    result_model = create_model(
        f"{item_name}Result", __base__=BatchItemResult, result=(item_type, ...)
    )
    return Annotated[
        Union[result_model, BatchItemError], PydanticField(discriminator="status")
    ]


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
    batcher: Optional[Batcher] = None,
) -> Callable:
    """Build the route handler of a predictor's predict.

    With a batcher, the handler is async and submits each request to it, so
    concurrent requests are predicted together; see _batched_handler. Without
    one, the handler calls original_handler directly, as an async handler if it
    is a coroutine function and as a def one, run in FastAPI's threadpool,
    otherwise.
    """
    class_name, input_model = create_request_model(descriptor, original_handler)

    return_input = config.get_cogito_param('server.return_input_on_response') if config else True
    return_traceback = (
        config.get_cogito_param('server.return_traceback_on_response') if config else False
    )

    if batcher is not None:
        handler = _batched_handler(
            class_name,
            input_model,
            original_handler,
            response_model,
            batcher,
            return_input,
            return_traceback,
        )
        handler.__annotations__ = {"input": input_model, "return": response_model}
        return handler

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
                    # A batched worker route validates the predict_batch item.
                    RequestValidationError,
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


# Answered by their own exception handlers, in and out of a batch.
_HANDLED_ERRORS = (
    BadRequestError,
    PredictorOutOfMemoryError,
    WorkerTimeoutError,
    WorkerUnavailableError,
)


def _batched_handler(
    class_name: str,
    input_model: Any,
    original_handler: Callable,
    response_model: ResultResponse,
    batcher: Batcher,
    return_input: bool,
    return_traceback: bool,
) -> Callable:
    """An async handler that predicts each request through batcher.

    original_handler is the predictor's bound predict. Each request is
    submitted as the item its predict_batch override takes, when that is a
    pydantic model (validated here, so an invalid one fails its own request
    only), and as the request model of predict otherwise, as run_predict_batch
    expects. The batcher runs a def predict or predict_batch in a worker thread,
    so the event loop is not blocked.

    The server.threads semaphore does not apply: with its default of 1 every
    batch would hold a single request and the others would get a 429. The
    batcher's capacity limits the requests in flight instead, the running
    batch included: a request past it is answered with 429. A closed or
    stopped batcher is answered with 503, as an unavailable worker.

    An item that failed on its own (an Exception among the results of
    run_predict_batch) is answered as the single-item handler answers that
    error: a BadRequestError with 400, anything else with an ErrorResponse.
    A whole batch that failed with a resource or worker error is answered by
    that error's handler; with any other error, by a generic ErrorResponse
    that names its type only, since its message may quote another request.

    inference_time_seconds and the inference duration histogram measure the
    whole request, its wait for the batch included.
    """
    is_async = inspect.iscoroutinefunction(original_handler)
    item_model = batch_item_model(getattr(original_handler, "__self__", None))
    if item_model is not None:
        check_batch_item_model(item_model, input_model)

    async def handler(input: input_model):
        try:
            dict_input = input.model_dump()
        except:
            dict_input = input.dict()

        item = input
        if item_model is not None:
            try:
                item = item_model(**batch_item_inputs(item_model, dict_input))
            except ValidationError as e:
                raise RequestValidationError(e.errors(), body=dict_input) from e

        start_time = time.time()
        try:
            result = await batcher.submit(item)
        except BatchError as e:
            # Every caller of the failed batch gets its own BatchError, but
            # they share its cause: it is never raised as is, so its traceback
            # does not pick up the frames of each request. The batcher logged
            # it once, with its traceback: each request logs a short line.
            error = e.__cause__ if isinstance(e.__cause__, Exception) else e
            logging.error(
                "batched request failed: %s",
                e,
                extra={"predictor": class_name},
            )
            if isinstance(error, _HANDLED_ERRORS) and not isinstance(
                error, BadRequestError
            ):
                raise _copy_error(error) from error
            # Any other error the whole batch raised may quote the input of
            # another request in it (a BadRequestError, a ValueError on its
            # text...), so this one gets a generic message and no traceback.
            return ErrorResponse(
                message=(
                    "The batch of this request failed: predict_batch raised "
                    f"{type(error).__name__} for the whole batch"
                ),
            ).to_json_response()
        except BatcherClosedError as e:
            # The batcher is closed or stopped, e.g. during a shutdown: the
            # request may be retried elsewhere.
            raise WorkerUnavailableError(class_name, str(e)) from e
        end_time = time.time() - start_time
        error = result if isinstance(result, Exception) else None

        if error is not None:
            if isinstance(error, _HANDLED_ERRORS):
                # Answered by its exception handler from its message, never
                # from its traceback. A copy: predict_batch may return the
                # same instance for several items.
                raise _copy_error(error) from error
            # Logged there; a WorkerPredictionError keeps the predictor's own
            # message and traceback.
            return _item_error_response(
                error, return_traceback, class_name
            ).to_json_response()

        inference_duration_histogram.record(
            end_time * 1000, {"predictor": class_name, "async": is_async}
        )
        return response_model(
            inference_time_seconds=end_time,
            input=dict_input if return_input else None,
            result=result,
        )

    return handler


def _copy_error(error: Exception) -> Exception:
    """A copy of error with its type, arguments and attributes, for one caller."""
    copy = type(error).__new__(type(error))
    copy.__dict__.update(error.__dict__)
    copy.args = error.args
    return copy


def _field_input_names(name: str, field: Any) -> Set[str]:
    """The inputs that can fill an item field: its name and validation aliases.

    That is a string alias, each string choice of an AliasChoices, and the
    top-level key (the first element, if a string) of an AliasPath, on its own
    or as a choice.
    """
    names = {name}
    for alias in (field.alias, field.validation_alias):
        choices = alias.choices if isinstance(alias, AliasChoices) else [alias]
        for choice in choices:
            if isinstance(choice, AliasPath):
                choice = choice.path[0] if choice.path else None
            if isinstance(choice, str):
                names.add(choice)
    return names


def _allows_extra(item_model: type) -> bool:
    return getattr(item_model, "model_config", {}).get("extra") == "allow"


def batch_item_inputs(item_model: type, inputs: Dict[str, Any]) -> Dict[str, Any]:
    """The inputs of predict that build the item of predict_batch.

    Only the inputs that can fill an item field (see _field_input_names) are
    kept: a predict parameter that the item lacks is dropped, so an item model
    that forbids extra fields still accepts every request. An item model that
    allows extra fields gets every input, as its extras.
    """
    if _allows_extra(item_model):
        return dict(inputs)
    names = set()
    for name, field in item_model.model_fields.items():
        names |= _field_input_names(name, field)
    return {name: value for name, value in inputs.items() if name in names}


def check_batch_item_model(item_model: type, input_model: type) -> None:
    """Fail at startup if a request can never build the predict_batch item.

    Each request is validated with predict's request model, then built into
    the item of predict_batch from those fields, so every required field of
    the item must be filled by a parameter of predict, by its name or one of
    its validation aliases. The other mismatches only warn.
    """
    inputs = set(input_model.model_fields)
    filled_by = {
        name: _field_input_names(name, field) & inputs
        for name, field in item_model.model_fields.items()
    }
    missing = [
        name
        for name, field in item_model.model_fields.items()
        if field.is_required() and not filled_by[name]
    ]
    if missing:
        raise TypeError(
            f"The items of predict_batch ({item_model.__name__}) require "
            f"{', '.join(missing)}, which predict does not take: every batched "
            "request would be rejected"
        )
    used = set().union(*filled_by.values())
    dropped = [name for name in input_model.model_fields if name not in used]
    if dropped and not _allows_extra(item_model):
        logging.warning(
            "predict takes %s, which the items of predict_batch (%s) do not: "
            "batched requests drop them",
            ", ".join(dropped),
            item_model.__name__,
        )
    defaulted = [name for name, inputs in filled_by.items() if not inputs]
    if defaulted:
        logging.warning(
            "The items of predict_batch (%s) take %s, which predict does not: "
            "batched requests always use their default",
            item_model.__name__,
            ", ".join(defaulted),
        )


def batch_item_model(predictor: Any) -> Optional[type]:
    """The pydantic model of the items of the predictor's predict_batch override.

    predictor is an instance or, for a predictor run in a worker, its class.
    None when the predictor does not override predict_batch, a duck-typed one
    without BasePredictor included: run_predict_batch then loops over predict.
    An override must take a list of a pydantic model, ``List[Item]`` or
    ``Sequence[Item]``, since each request is turned into one Item; any other
    signature raises a TypeError, so the route fails at startup rather than on
    every request.
    """
    if predictor is None or not overrides_predict_batch(predictor):
        return None
    predict_batch = predictor.predict_batch
    parameters = list(signature(predict_batch).parameters)
    # On the class, a plain method still takes self first.
    if isinstance(predictor, type) and not isinstance(
        inspect.getattr_static(predictor, "predict_batch"), (staticmethod, classmethod)
    ):
        parameters = parameters[1:]
    hint = get_type_hints(predict_batch).get(parameters[0]) if parameters else None
    args = get_args(hint)
    if (
        get_origin(hint) in (list, collections.abc.Sequence)
        and len(args) == 1
        and isinstance(args[0], type)
        and issubclass(args[0], BaseModel)
    ):
        return args[0]
    name = (
        predictor.__name__ if isinstance(predictor, type) else type(predictor).__name__
    )
    raise TypeError(
        f"{name}.predict_batch must take a list of a pydantic "
        f"model, e.g. List[Item], to batch requests: got {hint!r}"
    )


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
    """Whether the predictor's class, or a parent of it, overrides predict_batch.

    predictor is an instance or its class. A duck-typed predictor, not a
    BasePredictor, overrides it when it defines one.
    """
    predictor_class = predictor if isinstance(predictor, type) else type(predictor)
    predict_batch = getattr(
        predictor_class, "predict_batch", BasePredictor.predict_batch
    )
    return predict_batch is not BasePredictor.predict_batch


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
    into one error per failed item. The errors of fails_the_batch, returned or
    raised by predict_batch or by predict, are raised instead and fail the
    whole batch, a raw CUDA error wrapped as the worker client raises it. Any
    other error that predict_batch raises propagates as it is.
    """
    inputs = list(inputs)
    if overrides_predict_batch(predictor):
        try:
            results = await _call(predictor.predict_batch, inputs)
        except Exception as e:
            _raise_if_batch_failure(predictor, e)
            raise
        if isinstance(results, collections.abc.Sequence) and not isinstance(
            results, (str, bytes)
        ):
            results = list(results)
        # Before the length check, so a batch failure keeps its own handler.
        for result in results if isinstance(results, list) else ():
            _raise_if_batch_failure(predictor, result)
        if not isinstance(results, list) or len(results) != len(inputs):
            raise ValueError(
                f"{type(predictor).__name__}.predict_batch must return a list "
                f"or other sequence with one result per input: got "
                f"{_describe(results)} for {len(inputs)} inputs"
            )
        return results

    all_kwargs = [_predict_kwargs(item, type(predictor)) for item in inputs]
    return [await _predict_item(predictor, kwargs) for kwargs in all_kwargs]


async def _predict_item(predictor: BasePredictor, kwargs: Dict[str, Any]) -> Any:
    """predict's result for one input, or the Exception it returned or raised.

    An error that fails the batch, returned or raised, is raised instead, so
    the loop stops before the remaining inputs.
    """
    try:
        result = await _call(predictor.predict, **kwargs)
    except Exception as e:
        result = e
    _raise_if_batch_failure(predictor, result)
    return result


def _raise_if_batch_failure(predictor: BasePredictor, result: Any) -> None:
    if isinstance(result, Exception) and fails_the_batch(result):
        failure = _batch_failure(predictor, result)
        if failure is result:
            raise result
        raise failure from result


# Resource and worker errors, answered by their own exception handlers. A
# BadRequestError is not one: in a batch it is the error of its item.
BATCH_FAILURE_ERRORS = (
    PredictorOutOfMemoryError,
    WorkerTimeoutError,
    WorkerUnavailableError,
)


def fails_the_batch(error: Exception) -> bool:
    """Whether an item's error fails the whole batch instead of only its item.

    That is a resource or worker error: one of BATCH_FAILURE_ERRORS, a CUDA
    out-of-memory error, or a fatal CUDA error confirmed on the CUDA context,
    as the worker classifies them. A BadRequestError never is, whatever its
    message says, as in the worker.
    """
    if isinstance(error, BadRequestError):
        return False
    return (
        isinstance(error, BATCH_FAILURE_ERRORS)
        or _is_cuda_out_of_memory(error)
        or (is_fatal_gpu_error(error) and cuda_context_faulted())
    )


def _is_cuda_out_of_memory(error: Exception) -> bool:
    # Matched by message only on what torch and CUDA raise: a RuntimeError,
    # torch's OutOfMemoryError included, so an echoed input does not match. The
    # RuntimeError may be anywhere in the chain, e.g. re-raised as another error.
    return is_cuda_out_of_memory(error, message_types=(RuntimeError,))


def _batch_failure(predictor: BasePredictor, error: Exception) -> Exception:
    """The exception its own handler answers for an error that fails the batch.

    A raw CUDA out-of-memory error becomes a PredictorOutOfMemoryError and a
    fatal CUDA error a GPUFaultError, as the worker client raises them.
    """
    if isinstance(error, BATCH_FAILURE_ERRORS):
        return error
    name = type(predictor).__name__
    if _is_cuda_out_of_memory(error):
        return PredictorOutOfMemoryError(
            name, None, _error_message(error), _format_traceback(error)
        )
    return GPUFaultError(name, f"fatal GPU fault: {_error_message(error)}")


def batch_item_responses(
    results: List[Any], return_traceback: bool = False, predictor: str = None
) -> List[Dict[str, Any]]:
    """Map each item of a batch to its own response item, in the same order.

    A result becomes ``{"status": "ok", "result": result}``. An Exception
    among the results of run_predict_batch becomes ``{"status": "error",
    "kind": ..., "error": ErrorResponse}``:

    - a BadRequestError, a rejected input, has kind "bad_request", its message
      and never a traceback, and is logged as a warning;
    - any other error has kind "internal", its message, and its traceback when
      return_traceback, as the single-item handler answers; a
      WorkerPredictionError keeps the predictor's own message and traceback.
      It is logged as an error.

    <Class>BatchResponse validates the list.
    """
    return [
        (
            _item_error(result, return_traceback, predictor)
            if isinstance(result, Exception)
            else {"status": "ok", "result": result}
        )
        for result in results
    ]


def _item_error(
    error: Exception, return_traceback: bool, predictor: Optional[str]
) -> Dict[str, Any]:
    if isinstance(error, BadRequestError):
        message = error.message or _error_message(error)
        logging.warning(
            "batch item rejected: %s", message, extra={"predictor": predictor}
        )
        return {
            "status": "error",
            "kind": "bad_request",
            "error": ErrorResponse(message=message),
        }
    return {
        "status": "error",
        "kind": "internal",
        "error": _item_error_response(error, return_traceback, predictor),
    }


def _item_error_response(
    error: Exception, return_traceback: bool, predictor: Optional[str]
) -> ErrorResponse:
    if isinstance(error, WorkerPredictionError):
        message, error_traceback = error.message, error.traceback
        predictor = error.predictor
    else:
        message = _error_message(error)
        error_traceback = _format_traceback(error)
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


def _format_traceback(error: Exception) -> str:
    return "".join(traceback.format_exception(type(error), error, error.__traceback__))


def _error_message(error: Exception) -> str:
    """The error's message, or its type name when it is empty or unavailable."""
    try:
        message = str(error)
    except BaseException:
        return f"{type(error).__name__} (message unavailable)"
    return message or type(error).__name__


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
