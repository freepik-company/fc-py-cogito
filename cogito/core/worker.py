import asyncio
import atexit
import functools
import importlib
import inspect
import json
import logging
import multiprocessing
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from multiprocessing.connection import Connection, wait
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel

from cogito.core.batcher import Batcher, BatchError
from cogito.core.exceptions import (
    BadRequestError,
    BatcherClosedError,
    GPUFaultError,
    PredictorOutOfMemoryError,
    WorkerPredictionError,
    WorkerStartError,
    WorkerTimeoutError,
    WorkerUnavailableError,
)
from cogito.core.utils import (
    _error_message,
    batch_item_inputs,
    batch_item_model,
    run_predict_batch,
)
from cogito.gpu import (
    DEFAULT_MPS_PIPE_DIRECTORY,
    GPU_MEMORY_LIMIT_ENV,
    MB,
    MPS_ACTIVE_THREAD_PERCENTAGE_ENV,
    MPS_PINNED_DEVICE_MEM_LIMIT_ENV,
    MPS_PIPE_DIRECTORY_ENV,
    GPUFaultWatcher,
    apply_memory_limit,
    cuda_context_faulted,
    describe_memory_cap,
    format_active_thread_percentage,
    format_pinned_device_mem_limit,
    gpu_uuids,
    is_cuda_out_of_memory,
    is_fatal_gpu_error,
    mps_running,
)

# Workers always use the spawn start method: a forked child would inherit any CUDA
# context the parent created, and the env must be in place before the predictor
# module (and the libraries it imports) is loaded.
_MP_CONTEXT = multiprocessing.get_context("spawn")

STOP_MESSAGE = "stop"

# Messages exchanged after the start handshake. A request carries a correlation id
# that its response echoes back, so responses can arrive in any order:
#   {"type": "predict", "id": str, "inputs": dict}
#   {"type": "cancel", "id": str}   the caller gave up: skip it if not started
#   {"type": "result", "id": str, "status": "ok", "result": Any}
#   {"type": "result", "id": str, "status": "error", "error_type": str,
#    "message": str, "traceback": str}
#   {"type": "gpu_fault"}   sent last by a worker a fatal GPU fault takes down
#   {"type": "batch_metrics", "queue_waits": [float]}   a batching worker is
#    about to run a batch: how long each of its requests queued, in seconds
# Responses travel as JSON text, never pickled: a pickled value may reference a
# type from the predictor module (even a str/int/float subclass), and unpickling
# it would import that module in the gateway.
PREDICT_MESSAGE = "predict"
CANCEL_MESSAGE = "cancel"
RESULT_MESSAGE = "result"
GPU_FAULT_MESSAGE = "gpu_fault"
BATCH_METRICS_MESSAGE = "batch_metrics"


def _qualified_name(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


# error_type is the qualified name of the exception class, so an unrelated
# exception that happens to be called BadRequestError is not taken for cogito's.
BAD_REQUEST_ERROR_TYPE = _qualified_name(BadRequestError)
# A CUDA out-of-memory error, whatever its class: see cogito.gpu.is_cuda_out_of_memory.
OUT_OF_MEMORY_ERROR_TYPE = _qualified_name(PredictorOutOfMemoryError)
# A fatal CUDA error that broke the worker's CUDA context, see
# cogito.gpu.is_fatal_gpu_error and cogito.gpu.cuda_context_faulted.
GPU_FAULT_ERROR_TYPE = _qualified_name(GPUFaultError)
# A WorkerTimeoutError or WorkerUnavailableError that failed a whole batch: the
# response carries the fields to raise it again in the gateway, so its own
# handler answers it (504, 503), as in process.
WORKER_TIMEOUT_ERROR_TYPE = _qualified_name(WorkerTimeoutError)
WORKER_UNAVAILABLE_ERROR_TYPE = _qualified_name(WorkerUnavailableError)

# Exit code of a worker that hit a fatal GPU fault: its CUDA context is unusable,
# so it exits right after answering the request that hit it. Only taken for a GPU
# fault together with the GPU_FAULT_MESSAGE sent before it: a predictor or a
# library may exit with the same code for another reason.
GPU_FAULT_EXIT_CODE = 75

_logger = logging.getLogger(__name__)

# Serialises the temporary changes to os.environ made while a worker starts.
_SPAWN_ENV_LOCK = threading.Lock()


@dataclass(frozen=True)
class WorkerSpec:
    """
    What a worker process runs and the environment it runs with.

    cuda_visible_devices is the final value for CUDA_VISIBLE_DEVICES: None inherits
    the parent's value, an empty string hides every GPU (CPU-only placement).
    gpu_memory_limit caps the device memory the worker may allocate, in bytes per
    visible device (see cogito.gpu). gpu_compute is the worker's share of each
    visible GPU's streaming multiprocessors, in (0, 1].
    mps says whether a CUDA MPS daemon serves the worker; None detects it with
    cogito.gpu.mps_running(). Only with MPS is the memory cap enforced by the
    driver, for every library (otherwise only PyTorch's allocator is capped), and
    only with MPS is the compute share enforced at all.
    env holds extra resource variables, applied after the ones cogito sets.
    concurrency is how many requests the worker runs at the same time.
    With max_batch_size, the worker batches its requests instead: a Batcher
    groups them, max_wait_ms after the first one at most, and runs one
    predict_batch per batch; concurrency does not apply.
    """

    name: str
    class_path: str
    cuda_visible_devices: Optional[str] = None
    env: Mapping[str, str] = field(default_factory=dict)
    concurrency: int = 1
    gpu_memory_limit: Optional[int] = None
    mps: Optional[bool] = None
    gpu_compute: Optional[float] = None
    max_batch_size: Optional[int] = None
    max_wait_ms: Optional[int] = None

    def __post_init__(self):
        if self.concurrency < 1:
            raise ValueError(f"concurrency must be at least 1, got {self.concurrency}")
        if (self.max_batch_size is None) != (self.max_wait_ms is None):
            raise ValueError("max_batch_size and max_wait_ms go together")
        if self.max_batch_size is not None and self.max_batch_size < 1:
            raise ValueError(
                f"max_batch_size must be at least 1, got {self.max_batch_size}"
            )
        if self.max_wait_ms is not None and self.max_wait_ms < 0:
            raise ValueError(
                f"max_wait_ms must not be negative, got {self.max_wait_ms}"
            )
        if self.gpu_memory_limit is not None and self.gpu_memory_limit < MB:
            raise ValueError(
                f"gpu_memory_limit must be at least {MB} bytes (1MB), "
                f"got {self.gpu_memory_limit}"
            )
        if self.gpu_compute is not None and not 0 < self.gpu_compute <= 1:
            raise ValueError(f"gpu_compute must be in (0, 1], got {self.gpu_compute}")


def _inherited_env(name: str) -> Optional[str]:
    # Read under the lock: another worker being started may have changed it.
    with _SPAWN_ENV_LOCK:
        return os.environ.get(name)


def _serves_mps(spec: WorkerSpec, env: Mapping[str, str]) -> bool:
    if spec.mps is not None:
        return spec.mps
    pipe_directory = env.get(MPS_PIPE_DIRECTORY_ENV)
    if pipe_directory is None:
        pipe_directory = _inherited_env(MPS_PIPE_DIRECTORY_ENV)
    return mps_running(pipe_directory or DEFAULT_MPS_PIPE_DIRECTORY)


def _unenforced_limits(spec: WorkerSpec) -> Optional[str]:
    """
    What CUDA MPS does not enforce of the GPU limits of spec, or None.

    None when the worker has no limits, hides every GPU, runs on MIG instances or
    is served by MPS.
    Without MPS the compute share is not enforced at all, and the memory cap only
    binds PyTorch's caching allocator.
    """
    if spec.gpu_memory_limit is None and spec.gpu_compute is None:
        return None
    env: Dict[str, str] = {}
    if spec.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = spec.cuda_visible_devices
    env.update(spec.env)
    devices = env.get("CUDA_VISIBLE_DEVICES")
    if devices is None:
        devices = _inherited_env("CUDA_VISIBLE_DEVICES")
    if devices is not None and not devices.strip():
        return None
    if devices is not None and all(
        entry.strip().startswith("MIG-")
        for entry in devices.split(",")
        if entry.strip()
    ):
        # A MIG instance: its memory is a hard limit and its compute its own, with
        # or without MPS. gpu_memory only adds PyTorch's cap within it.
        return None
    if _serves_mps(spec, env):
        return None
    unenforced = []
    if spec.gpu_compute is not None:
        unenforced.append("compute share not enforced")
    if spec.gpu_memory_limit is not None:
        unenforced.append("memory cap applied to PyTorch's allocator only")
    return ", ".join(unenforced)


def build_worker_env(spec: WorkerSpec) -> Dict[str, str]:
    """
    Environment variables a worker applies before importing its predictor
    """
    env = {
        "COGITO_PREDICTOR_NAME": spec.name,
        # Match the device ordering NVML reports, so allocated indices point to
        # the same physical GPUs inside the worker.
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    }
    if spec.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = spec.cuda_visible_devices
    if spec.gpu_memory_limit is not None:
        env[GPU_MEMORY_LIMIT_ENV] = str(spec.gpu_memory_limit)
    env.update(spec.env)
    if spec.gpu_memory_limit is None and spec.gpu_compute is None:
        return env
    if not _serves_mps(spec, env):
        return env
    # The CUDA_VISIBLE_DEVICES the worker ends up with: set through spec.env, or
    # else inherited from this process.
    devices = env.get("CUDA_VISIBLE_DEVICES")
    if devices is None:
        devices = _inherited_env("CUDA_VISIBLE_DEVICES")
    if (
        spec.gpu_compute is not None
        and MPS_ACTIVE_THREAD_PERCENTAGE_ENV not in spec.env
        and (devices is None or devices.strip())
    ):
        env[MPS_ACTIVE_THREAD_PERCENTAGE_ENV] = format_active_thread_percentage(
            spec.gpu_compute
        )
    if (
        spec.gpu_memory_limit is not None
        and MPS_PINNED_DEVICE_MEM_LIMIT_ENV not in spec.env
    ):
        # One entry per device the worker sees.
        if devices is None:
            # Every GPU is visible, and how many there are is unknown here.
            _logger.warning(
                "No MPS memory cap for worker %s: CUDA_VISIBLE_DEVICES is not set, "
                "so only PyTorch's allocator is capped",
                spec.name,
            )
        elif devices.strip():
            env[MPS_PINNED_DEVICE_MEM_LIMIT_ENV] = format_pinned_device_mem_limit(
                devices, spec.gpu_memory_limit
            )
    return env


def _load_predictor(class_path: str) -> Any:
    path, class_name = class_path.split(":")
    module = importlib.import_module(path)
    if not hasattr(module, class_name):
        raise AttributeError(f"Class {class_name} not found in module {path}")
    return getattr(module, class_name)()


def _worker_main(spec: WorkerSpec, env: Dict[str, str], conn: Connection) -> None:
    """
    Entry point of the worker process
    """
    # A Ctrl+C in a terminal reaches the whole process group. The gateway drives
    # the shutdown and stops its workers itself; a worker killed by it would be
    # taken for a crash and restarted while the gateway shuts down.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Its own process group, so the processes its predictor starts can be stopped
    # with it (see _kill_process_group). Left behind they would be orphans, and
    # keep the worker's pipes open after it is gone.
    if hasattr(os, "setpgrp"):
        os.setpgrp()
    # Before anything that may run native code holding the GIL.
    _start_gateway_watchdog()
    # The pipe only tells a worker reading requests that its gateway is gone. One
    # loading its predictor, or draining requests after a stop, must notice too.
    # The pid multiprocessing recorded at spawn: os.getppid() would already be the
    # adopter if the gateway died while this worker bootstrapped.
    gateway = multiprocessing.parent_process()
    threading.Thread(
        target=_watch_gateway,
        args=(gateway.pid if gateway is not None else os.getppid(),),
        name="cogito-worker-gateway-watch",
        daemon=True,
    ).start()

    # The worker already starts with this env (see _spawn_environ); applying it
    # again keeps it in place before the predictor import however it was started.
    os.environ.update(env)

    stage = "load"
    event_loop = None
    try:
        # Before the predictor loads its models, so PyTorch fails at the cap.
        apply_memory_limit()
        predictor = _load_predictor(spec.class_path)
        stage = "setup"
        # setup() runs before the worker reports ready. An async predictor, or a
        # batching one (its predict_batch may be async), sets up on the event
        # loop its requests will run on, even with a sync setup(), as
        # in-process: whatever setup() binds to the loop (sessions, clients) still
        # works in predict().
        if (
            inspect.iscoroutinefunction(predictor.setup)
            or inspect.iscoroutinefunction(predictor.predict)
            # A batching worker serves every request on its event loop.
            or spec.max_batch_size is not None
        ):
            event_loop = _EventLoopThread(f"cogito-worker-{spec.name}-loop")
            event_loop.run(_setup_on_loop(predictor))
        else:
            predictor.setup()
    except BaseException as e:
        try:
            conn.send(
                {
                    "status": "error",
                    "stage": stage,
                    "pid": os.getpid(),
                    "error": traceback.format_exc(),
                    "out_of_memory": is_cuda_out_of_memory(e),
                }
            )
        except OSError:
            # The gateway is gone already: nobody would stop what the failed load
            # or setup may have started.
            _exit_with_process_group()
        conn.close()
        sys.exit(1)

    try:
        conn.send(
            {
                "status": "ready",
                "pid": os.getpid(),
                "env": {key: os.environ.get(key) for key in env},
                "predictor": f"{type(predictor).__module__}.{type(predictor).__qualname__}",
            }
        )
    except OSError:
        # The gateway is gone already.
        _exit_with_process_group()

    try:
        _serve(spec, predictor, conn, event_loop)
    except BaseException:
        _logger.critical("Worker loop failed", exc_info=True)
        _exit_with_process_group()
    conn.close()
    _stop_own_process_group()


async def _setup_on_loop(predictor: Any) -> None:
    if inspect.iscoroutinefunction(predictor.setup):
        await predictor.setup()
    else:
        predictor.setup()


def _stop_own_process_group() -> None:
    """
    Stop the processes the predictor started, before the worker exits.

    The gateway does it once it reaps the worker, but a gateway that was killed
    never will: only the worker, seeing its pipe close, knows it must clean up.
    """
    if not hasattr(os, "killpg") or os.getpgrp() != os.getpid():
        return
    # The worker leads the group: it ignores the signal it sends to the rest.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.killpg(os.getpgrp(), signal.SIGTERM)


# Run by the watchdog process with the fd of the worker's lifeline to its gateway.
_WATCHDOG_SOURCE = """
import os, signal, sys
signal.signal(signal.SIGINT, signal.SIG_IGN)
fd = int(sys.argv[1])
while os.read(fd, 1):
    pass
group = os.getpgrp()
if sys.platform == "darwin":
    # On macOS a member sending SIGKILL to its own group only kills itself.
    os.setpgid(0, 0)
try:
    os.killpg(group, signal.SIGKILL)
except ProcessLookupError:
    pass
"""

# The watchdog of this worker process, if it has one.
_watchdog: Optional[subprocess.Popen] = None


def _start_gateway_watchdog() -> None:
    """
    Start a process that kills this worker's process group when the gateway dies.

    The gateway-death checks inside the worker (_watch_gateway, EOF on the request
    pipe) are Python code in this interpreter: none of it runs while the predictor
    runs native code that holds the GIL, while loading or predicting. The watchdog is a separate,
    minimal interpreter that does not depend on this one.

    Lifecycle:
    - It starts before the predictor is loaded, in the worker's own process group.
    - It blocks reading the worker's parent sentinel: the read end of a pipe whose
      write end only the gateway holds, open for as long as the gateway lives and
      never written to. EOF means the gateway is gone (already, if it died while
      the worker bootstrapped), and the watchdog then SIGKILLs its process group:
      the worker, every process its predictor started and itself. On macOS,
      where a member's SIGKILL to its own group only kills itself, it leaves the
      group right before, and then exits.
    - It never targets a group it was told about, only the one it belongs to,
      whose id its membership keeps from being reused. On macOS, once it has left
      the group, the processes still in it keep the id (with none left, there is
      nothing to kill).
    - Otherwise it dies with the worker's group: from the SIGTERM a worker sends to
      its group after a graceful stop, or from the SIGKILL the gateway sends to
      the group once it has reaped a worker that crashed, failed to start or was
      stopped or terminated.

    It inherits no other fd, not even the worker's standard streams: it holds
    neither the request pipe nor the process sentinel the gateway uses to see the
    worker exit. If it cannot be started,
    the worker runs without it, relying on the checks inside the worker.
    """
    global _watchdog
    gateway = multiprocessing.parent_process()
    # Only in a group of its own: otherwise it would kill the gateway's group.
    if gateway is None or not hasattr(os, "killpg") or os.getpgrp() != os.getpid():
        return
    lifeline = gateway.sentinel
    try:
        _watchdog = subprocess.Popen(
            [sys.executable, "-I", "-c", _WATCHDOG_SOURCE, str(lifeline)],
            pass_fds=(lifeline,),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        _logger.warning(
            "Unable to start the gateway watchdog of the worker", exc_info=True
        )


def _watch_gateway(gateway_pid: int) -> None:
    """
    Exit with the process group as soon as the gateway is gone: the worker is then
    adopted by another process.
    """
    while os.getppid() == gateway_pid:
        time.sleep(_GATEWAY_CHECK_INTERVAL)
    _exit_with_process_group()


# How often a worker checks that its gateway is still alive.
_GATEWAY_CHECK_INTERVAL = 1.0


def _exit_with_process_group() -> None:
    """
    Exit at once, together with every process the predictor started.

    For a worker whose gateway is gone: nobody can receive the responses of the
    requests still running, and nobody is left to stop what keeps running, so
    neither the requests nor processes that ignore SIGTERM are waited for.
    """
    if hasattr(os, "killpg") and os.getpgrp() == os.getpid():
        # This worker included.
        os.killpg(os.getpgrp(), signal.SIGKILL)
    os._exit(1)


class _EventLoopThread:
    """
    An event loop running in its own thread, for async predictors
    """

    def __init__(self, name: str):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            self.loop.run_forever()
        except BaseException:
            # A SystemExit or KeyboardInterrupt raised in a task the predictor
            # spawned escapes run_forever and stops the loop, so nothing can
            # finish the requests waiting on it. Exit the worker: the gateway sees
            # EOF and fails them with WorkerUnavailableError.
            _logger.critical(
                "Event loop of the worker stopped unexpectedly", exc_info=True
            )
            os._exit(1)

    def run(self, coroutine) -> Any:
        failed, value = asyncio.run_coroutine_threadsafe(
            _capture(coroutine), self.loop
        ).result()
        if failed:
            raise value
        return value

    def close(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()
        self.loop.close()


async def _capture(coroutine) -> Tuple[bool, Any]:
    """
    Await coroutine, returning what it raised instead of raising it.

    A BaseException such as SystemExit escaping a task would stop the event loop
    and leave the request waiting forever.
    """
    try:
        return False, await coroutine
    except BaseException as e:
        return True, e


def _error_response(request_id: str, error: BaseException) -> Dict[str, Any]:
    is_bad_request = isinstance(error, BadRequestError)
    if is_bad_request:
        error_type = BAD_REQUEST_ERROR_TYPE
    elif is_cuda_out_of_memory(error):
        error_type = OUT_OF_MEMORY_ERROR_TYPE
    elif is_fatal_gpu_error(error) and cuda_context_faulted():
        # Confirmed on the context itself: a message alone, which may echo a
        # request input, must not restart every worker on the GPU.
        error_type = GPU_FAULT_ERROR_TYPE
    else:
        error_type = _qualified_name(type(error))
    try:
        message = (getattr(error, "message", None) if is_bad_request else None) or str(
            error
        )
    except BaseException:
        message = f"{_qualified_name(type(error))} (message unavailable)"
    return {
        "type": RESULT_MESSAGE,
        "id": request_id,
        "status": "error",
        "error_type": error_type,
        "message": message,
        # From the error itself, not the exception being handled: a batch item
        # may return its error instead of raising it.
        "traceback": "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        ),
    }


def _run_request(call: Callable[..., Any], message: Dict[str, Any]) -> Tuple[str, bool]:
    """
    Run one request and return its response as JSON text, and whether it hit a
    fatal GPU fault
    """
    try:
        result = jsonable_encoder(call(**message["inputs"]))
    except BaseException as e:
        # BaseException too: a SystemExit lost in the executor's future would leave
        # the request without a response.
        response = _error_response(message["id"], e)
        return json.dumps(response), response["error_type"] == GPU_FAULT_ERROR_TYPE
    else:
        response = {
            "type": RESULT_MESSAGE,
            "id": message["id"],
            "status": "ok",
            "result": result,
        }
    try:
        return json.dumps(response), False
    except (TypeError, ValueError) as e:
        error = _error_response(message["id"], e)
        error["message"] = f"Unable to serialise the prediction result: {e}"
        return json.dumps(error), False


def _handle_request(
    call: Callable[..., Any],
    message: Dict[str, Any],
    claim: Callable[[str], bool],
    reply: Callable[[str], None],
) -> None:
    """
    Run one request, unless it was cancelled while queued, and send its response
    """
    if not claim(message["id"]):
        return
    fatal = False
    try:
        payload, fatal = _run_request(call, message)
    except BaseException as e:
        # Nobody checks the executor's future: whatever goes wrong, answer.
        payload = json.dumps(_error_response(message["id"], e))
    reply(payload)
    if fatal:
        _exit_after_gpu_fault(reply)


def _exit_after_gpu_fault(reply: Callable[[str], None]) -> None:
    """
    Tell the gateway about a fatal GPU fault and exit at once with
    GPU_FAULT_EXIT_CODE.

    Any further CUDA call fails the same way, and under MPS the server only takes
    new clients once every client on the GPU is gone. The message tells the
    gateway why, even if the response was dropped (its request timed out), and
    fails the worker's other requests in flight with GPUFaultError. reply() has
    written the message to the pipe when it returns, and the gateway kills the
    worker's process group when it reaps it.

    Runs on a request thread: nothing here may need the main thread (as
    signal.signal() does), and the exit happens whatever fails before it.
    """
    try:
        _logger.critical("Fatal GPU fault: the worker exits")
        reply(json.dumps({"type": GPU_FAULT_MESSAGE}))
    finally:
        os._exit(GPU_FAULT_EXIT_CODE)


def _serve(
    spec: WorkerSpec,
    predictor: Any,
    conn: Connection,
    event_loop: Optional[_EventLoopThread] = None,
) -> None:
    """
    Run prediction requests until the parent asks the worker to stop or goes away.

    An async predict() runs on event_loop, the loop its setup() ran on.
    """
    send_lock = threading.Lock()

    def reply(response: str) -> None:
        # Connection is not thread-safe, and responses come from several threads.
        with send_lock:
            try:
                conn.send(response)
            except (BrokenPipeError, OSError):
                pass

    if spec.max_batch_size is not None:
        _serve_batched(spec, predictor, conn, reply, event_loop)
        return

    if inspect.iscoroutinefunction(predictor.predict):
        if event_loop is None:
            event_loop = _EventLoopThread(f"cogito-worker-{spec.name}-loop")

        def call(**inputs: Any) -> Any:
            return event_loop.run(predictor.predict(**inputs))

    else:
        call = predictor.predict

    # Requests submitted but not started yet, by id, and whether the caller
    # cancelled them. A request that already started runs to the end: a thread
    # cannot be interrupted.
    queued: Dict[str, bool] = {}
    queued_lock = threading.Lock()

    def claim(request_id: str) -> bool:
        with queued_lock:
            return not queued.pop(request_id, False)

    executor = ThreadPoolExecutor(
        max_workers=spec.concurrency,
        thread_name_prefix=f"cogito-worker-{spec.name}",
    )
    try:
        while True:
            try:
                message = conn.recv()
            except (EOFError, OSError):
                # The gateway is gone, maybe halfway through a message: only an
                # explicit stop drains the requests still running.
                _exit_with_process_group()
            if message == STOP_MESSAGE:
                break
            if not isinstance(message, dict):
                continue
            if message.get("type") == PREDICT_MESSAGE:
                with queued_lock:
                    queued[message["id"]] = False
                executor.submit(_handle_request, call, message, claim, reply)
            elif message.get("type") == CANCEL_MESSAGE:
                with queued_lock:
                    if message.get("id") in queued:
                        queued[message["id"]] = True
    finally:
        # Requests already running still get their response.
        executor.shutdown(wait=True)
        if event_loop is not None:
            event_loop.close()


def _serve_batched(
    spec: WorkerSpec,
    predictor: Any,
    conn: Connection,
    reply: Callable[[str], None],
    event_loop: Optional[_EventLoopThread],
) -> None:
    """
    Run prediction requests through a Batcher until the parent asks the worker
    to stop or goes away.

    Each predict message is one request, submitted to the batcher on the
    worker's event loop (the one its setup() ran on, if any), so concurrent
    requests share a batch and predict_batch, or a loop over predict, runs once
    per batch, as in process (see cogito.core.utils.run_predict_batch). Each
    request still gets its own response. A request cancelled before its batch
    runs takes no slot in it; one cancelled later gets no response. A stop
    dispatches the queued requests first. A fatal GPU fault is handled by the
    batch itself, see _run_batch.
    """
    if event_loop is None:
        event_loop = _EventLoopThread(f"cogito-worker-{spec.name}-loop")
    metrics_sender = _BatchMetricsSender(reply, f"cogito-worker-{spec.name}-metrics")
    batcher = Batcher(
        functools.partial(_run_batch, predictor, reply),
        max_batch_size=spec.max_batch_size,
        max_wait_ms=spec.max_wait_ms,
        on_batch=metrics_sender.send,
    )
    item_model = batch_item_model(predictor)

    # Requests not answered yet, by id.
    running: Dict[str, Future] = {}
    running_lock = threading.Lock()

    def forget(request_id: str, _: Future) -> None:
        with running_lock:
            running.pop(request_id, None)

    try:
        while True:
            try:
                message = conn.recv()
            except (EOFError, OSError):
                # The gateway is gone, maybe halfway through a message: only an
                # explicit stop drains the requests still running.
                _exit_with_process_group()
            if message == STOP_MESSAGE:
                break
            if not isinstance(message, dict):
                continue
            if message.get("type") == PREDICT_MESSAGE:
                job = asyncio.run_coroutine_threadsafe(
                    _predict_batched(spec.name, batcher, item_model, message, reply),
                    event_loop.loop,
                )
                with running_lock:
                    running[message["id"]] = job
                job.add_done_callback(functools.partial(forget, message["id"]))
            elif message.get("type") == CANCEL_MESSAGE:
                with running_lock:
                    job = running.get(message.get("id"))
                if job is not None:
                    job.cancel()
    finally:
        try:
            event_loop.run(batcher.aclose(drain=True))
        finally:
            with running_lock:
                jobs = list(running.values())
            # Their responses, sent once the batcher resolved them.
            wait_futures(jobs)
            event_loop.close()
            metrics_sender.close()


class _BatchMetricsSender:
    """
    The on_batch of a batching worker: sends each batch report to the gateway,
    which serves /metrics and records it (see cogito.core.metrics.record_batch).

    Reports are sent by a thread of their own, off the event loop and off the
    threads that run batches and send results, as a send may block on a full
    pipe. At most MAX_PENDING reports wait for it: past that, while the pipe is
    backed up, new ones are dropped, so metrics never hold up serving.
    """

    MAX_PENDING = 64
    _CLOSE = object()

    def __init__(self, reply: Callable[[str], None], name: str):
        self._reply = reply
        self._pending: queue.Queue = queue.Queue(self.MAX_PENDING)
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def send(self, queue_waits: List[float]) -> None:
        payload = json.dumps(
            {"type": BATCH_METRICS_MESSAGE, "queue_waits": queue_waits}
        )
        try:
            self._pending.put_nowait(payload)
        except queue.Full:
            _logger.debug("Dropping a batch report: the pipe is backed up")

    def close(self, timeout: float = 1.0) -> None:
        """Send what is pending, for up to timeout seconds, then stop."""
        try:
            self._pending.put(self._CLOSE, timeout=timeout)
        except queue.Full:
            return
        self._thread.join(timeout)

    def _run(self) -> None:
        while True:
            payload = self._pending.get()
            if payload is self._CLOSE:
                return
            try:
                # It swallows a closed pipe: the gateway is gone.
                self._reply(payload)
            except Exception:
                _logger.debug("Unable to send a batch report", exc_info=True)


async def _run_batch(
    predictor: Any,
    reply: Callable[[str], None],
    entries: List[Tuple[str, Any]],
) -> List[Any]:
    """
    The batch callable of a batching worker: entries are the (request id, item)
    of the requests of the batch, and it returns the response of each, its
    result encoded or its own error.

    A fatal GPU fault is handled here, whether or not any request of the batch
    still waits for its response: every request of the batch is answered with
    the fault, then the worker sends GPU_FAULT_MESSAGE and exits, once (see
    _exit_after_gpu_fault). That covers a fault raised while encoding a result,
    which is why the results are encoded here and not by each request. Batches
    run one at a time, so nothing else answers or exits meanwhile, and no other
    batch runs on the broken CUDA context. The gateway drops the responses of
    requests it gave up.
    """
    try:
        results = await run_predict_batch(predictor, [item for _, item in entries])
        return [
            _item_response(type(predictor).__name__, request_id, result)
            for (request_id, _), result in zip(entries, results)
        ]
    except GPUFaultError as fault:
        original = fault.__cause__
        message = str(original) if original is not None else fault.detail
        payloads = [
            json.dumps(
                {
                    "type": RESULT_MESSAGE,
                    "id": request_id,
                    "status": "error",
                    "error_type": GPU_FAULT_ERROR_TYPE,
                    "message": message,
                    "traceback": "",
                }
            )
            for request_id, _ in entries
        ]
        # Off the event loop. The batcher waits for this call, so no other batch
        # runs on the broken CUDA context before the worker exits.
        await asyncio.to_thread(_answer_and_exit_after_gpu_fault, reply, payloads)
        raise


def _answer_and_exit_after_gpu_fault(
    reply: Callable[[str], None], payloads: List[str]
) -> None:
    try:
        for payload in payloads:
            reply(payload)
    finally:
        _exit_after_gpu_fault(reply)


async def _predict_batched(
    name: str,
    batcher: Batcher,
    item_model: Optional[type],
    message: Dict[str, Any],
    reply: Callable[[str], None],
) -> None:
    """Predict one request through batcher and send its response."""
    request_id = message["id"]
    try:
        inputs = message["inputs"]
        # Here, so an invalid one fails its own request only. The item of a
        # predict_batch override is built once, from predict's inputs, as in
        # process: the gateway only checked it to answer 422 early. Without one,
        # predict gets the inputs the gateway validated, as they are.
        item = (
            _ForwardedInputs(inputs)
            if item_model is None
            else item_model(**batch_item_inputs(item_model, inputs))
        )
        result = await batcher.submit((request_id, item))
    except asyncio.CancelledError:
        # The gateway gave up on it: nobody waits for a response.
        raise
    except BatchError as e:
        response = _batch_failure_response(request_id, e)
    except BatcherClosedError as e:
        # The batcher is closed or stopped: the request may be retried, as in
        # process.
        response = _worker_unavailable_response(
            request_id, WorkerUnavailableError(name, str(e))
        )
    except BaseException as e:
        response = _error_response(request_id, e)
    else:
        # Built by _run_batch: the result encoded, or the item's own error.
        response = result
    try:
        payload = json.dumps(response)
    except (TypeError, ValueError) as e:
        error = _error_response(request_id, e)
        error["message"] = f"Unable to serialise the prediction result: {e}"
        payload = json.dumps(error)
    # Off the event loop: a send may block on a full pipe.
    await asyncio.to_thread(reply, payload)


class _ForwardedInputs:
    """
    predict's inputs as the gateway validated and dumped them. run_predict_batch
    takes their dump as predict's keyword arguments (see
    cogito.core.utils._predict_kwargs), as the unbatched worker calls
    predict(**inputs), instead of validating the dump again: a dump is not
    always valid input to the same model (an aliased field of a nested model).
    """

    def __init__(self, inputs: Mapping[str, Any]):
        self._inputs = inputs

    def model_dump(self) -> Dict[str, Any]:
        return dict(self._inputs)


def _item_response(name: str, request_id: str, result: Any) -> Dict[str, Any]:
    """
    The response of one request of a batch that ran: its result, encoded, or
    the error of its own item. A fatal CUDA error confirmed on the context while
    encoding the result is raised as a GPUFaultError, for _run_batch.
    """
    if isinstance(result, Exception):
        return _item_error_response(request_id, result)
    try:
        result = jsonable_encoder(result)
    except Exception as e:
        if is_fatal_gpu_error(e) and cuda_context_faulted():
            raise GPUFaultError(name, f"fatal GPU fault: {_error_message(e)}") from e
        error = _error_response(request_id, e)
        error["message"] = f"Unable to serialise the prediction result: {e}"
        return error
    return {"type": RESULT_MESSAGE, "id": request_id, "status": "ok", "result": result}


def _item_error_response(request_id: str, error: Exception) -> Dict[str, Any]:
    """
    The response of an item that failed on its own. A WorkerPredictionError
    keeps the predictor's own message and traceback, as the in-process batched
    handler answers it.
    """
    response = _error_response(request_id, error)
    # As the in-process batched handler: an empty message names the error type.
    response["message"] = response["message"] or _error_message(error)
    if type(error) is WorkerPredictionError:
        response["message"] = error.message
        response["traceback"] = error.traceback or ""
    return response


def _worker_unavailable_response(
    request_id: str, error: WorkerUnavailableError
) -> Dict[str, Any]:
    return {
        "type": RESULT_MESSAGE,
        "id": request_id,
        "status": "error",
        "error_type": WORKER_UNAVAILABLE_ERROR_TYPE,
        "message": str(error),
        "traceback": "",
        "predictor": error.predictor,
        "detail": error.detail,
    }


def _batch_failure_response(request_id: str, error: BatchError) -> Dict[str, Any]:
    """
    The response of one request of a batch that failed as a whole.

    An out-of-memory error is answered as for a single request, so the gateway
    raises PredictorOutOfMemoryError. So are a WorkerTimeoutError and a
    WorkerUnavailableError, with their predictor and timeout or detail, so the
    gateway raises them again for their own handlers (504, 503). A fatal GPU
    fault never gets here: _run_batch answers it and exits. Any other error
    gets a generic message that names its type only, without its message or
    traceback, as in process: they may quote the input of another request of
    the batch. The batcher logged it once, with its traceback.
    """
    cause = error.__cause__
    if isinstance(cause, PredictorOutOfMemoryError):
        return {
            "type": RESULT_MESSAGE,
            "id": request_id,
            "status": "error",
            "error_type": OUT_OF_MEMORY_ERROR_TYPE,
            "message": cause.message,
            "traceback": cause.traceback or "",
        }
    if isinstance(cause, WorkerTimeoutError):
        return {
            "type": RESULT_MESSAGE,
            "id": request_id,
            "status": "error",
            "error_type": WORKER_TIMEOUT_ERROR_TYPE,
            "message": str(cause),
            "traceback": "",
            "predictor": cause.predictor,
            "timeout": cause.timeout,
        }
    if isinstance(cause, WorkerUnavailableError):
        return _worker_unavailable_response(request_id, cause)
    return {
        "type": RESULT_MESSAGE,
        "id": request_id,
        "status": "error",
        # Never the cause's own type: a BadRequestError that fails the whole
        # batch is not the rejection of this request.
        "error_type": _qualified_name(BatchError),
        "message": (
            "The batch of this request failed: predict_batch raised "
            f"{type(cause or error).__name__} for the whole batch"
        ),
        "traceback": "",
    }


class PredictorWorker:
    """
    Handle to a running worker process
    """

    def __init__(
        self,
        spec: WorkerSpec,
        env: Dict[str, str],
        process: multiprocessing.process.BaseProcess,
        conn: Connection,
        handshake: Dict[str, Any],
    ):
        self.spec = spec
        self.env = env
        self.process = process
        self.conn = conn
        self.handshake = handshake
        self._send_lock = threading.Lock()
        # Requests are sent from this worker's own thread, never from a pool shared
        # with other workers: a send blocked on a frozen worker only holds this one.
        self._sender = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"cogito-ipc-{spec.name}-send"
        )
        # Requests waiting for a response, by correlation id. The reader thread and
        # the callers' event loops both use it.
        self._pending: Dict[str, Tuple[asyncio.AbstractEventLoop, asyncio.Future]] = {}
        self._pending_lock = threading.Lock()
        self._closed = False
        # Set by the reader when the worker reports a fatal GPU fault.
        self.gpu_fault_reported = False
        self._reader = threading.Thread(
            target=self._read_responses,
            name=f"cogito-ipc-{spec.name}",
            daemon=True,
        )
        self._reader.start()

    @property
    def pid(self) -> Optional[int]:
        return self.process.pid

    def is_alive(self) -> bool:
        return self.process.is_alive()

    async def predict(
        self,
        inputs: Union[BaseModel, Mapping[str, Any]],
        timeout: Optional[float] = None,
    ) -> Any:
        """
        Run a prediction in the worker and return its result as plain data.

        Raises WorkerTimeoutError if no response arrives within timeout seconds,
        BadRequestError if the predictor rejected the input,
        PredictorOutOfMemoryError (a WorkerPredictionError) if it ran out of GPU
        memory, WorkerPredictionError if it failed otherwise, and
        WorkerUnavailableError if the worker is gone.
        """
        name = self.spec.name
        if isinstance(inputs, BaseModel):
            # Request models are created at runtime and cannot be pickled.
            dump = getattr(inputs, "model_dump", None) or inputs.dict
            inputs = dump()
        else:
            inputs = dict(inputs)

        loop = asyncio.get_running_loop()
        future = loop.create_future()
        request_id = uuid.uuid4().hex
        with self._pending_lock:
            if self._closed:
                raise WorkerUnavailableError(name, "worker is not running")
            self._pending[request_id] = (loop, future)

        message = {"type": PREDICT_MESSAGE, "id": request_id, "inputs": inputs}
        # The send runs on its own and a failure is forwarded to the response
        # future, so the request only ever waits on that future: a worker exit
        # fails it even while the send is still queued behind another one.
        try:
            send_job = self._sender.submit(self._send, message)
        except RuntimeError:
            # The worker was stopped in the meantime.
            with self._pending_lock:
                self._pending.pop(request_id, None)
            raise WorkerUnavailableError(name, "worker is not running") from None
        send = asyncio.wrap_future(send_job, loop=loop)
        send.add_done_callback(functools.partial(_forward_send_failure, future, name))
        abandoned = False
        try:
            try:
                # One deadline for sending the request and waiting for its response.
                response = await asyncio.wait_for(future, timeout)
            except asyncio.TimeoutError:
                abandoned = True
                raise WorkerTimeoutError(name, timeout) from None
            except asyncio.CancelledError:
                abandoned = True
                raise
        finally:
            # Cancel the send job itself, not its asyncio wrapper: the wrapper can
            # be cancelled while the job is already running. A job still queued
            # never runs. One running or done reaches the worker, so an abandoned
            # request is cancelled there too: the single sender thread sends the
            # cancel after it, and the worker skips it unless it already started.
            # A late response is dropped by the reader.
            sent = not send_job.cancel()
            if abandoned and sent:
                self._send_in_background({"type": CANCEL_MESSAGE, "id": request_id})
            with self._pending_lock:
                self._pending.pop(request_id, None)

        if response["status"] == "ok":
            return response["result"]
        if response["error_type"] == BAD_REQUEST_ERROR_TYPE:
            raise BadRequestError(response["message"])
        if response["error_type"] == GPU_FAULT_ERROR_TYPE:
            raise GPUFaultError(name, f"fatal GPU fault: {response['message']}")
        # Only a batch failure carries these fields: see _batch_failure_response.
        if (
            response["error_type"] == WORKER_TIMEOUT_ERROR_TYPE
            and "timeout" in response
        ):
            raise WorkerTimeoutError(response["predictor"], response["timeout"])
        if (
            response["error_type"] == WORKER_UNAVAILABLE_ERROR_TYPE
            and "detail" in response
        ):
            raise WorkerUnavailableError(response["predictor"], response["detail"])
        if response["error_type"] == OUT_OF_MEMORY_ERROR_TYPE:
            raise PredictorOutOfMemoryError(
                name,
                self.spec.gpu_memory_limit,
                response["message"],
                response["traceback"],
            )
        raise WorkerPredictionError(name, response["message"], response["traceback"])

    def _send(self, message: Any) -> None:
        with self._send_lock:
            self.conn.send(message)

    def _send_quietly(self, message: Any) -> None:
        try:
            self._send(message)
        except (BrokenPipeError, OSError):
            pass

    def _send_in_background(self, message: Any) -> None:
        try:
            self._sender.submit(self._send_quietly, message)
        except RuntimeError:
            # The worker was stopped: there is nobody to tell.
            pass

    def _read_responses(self) -> None:
        """
        Hand each response to the request with the same correlation id
        """
        try:
            while True:
                try:
                    message = self.conn.recv()
                except (EOFError, OSError):
                    break
                try:
                    message = json.loads(message)
                except (TypeError, ValueError):
                    continue
                if not isinstance(message, dict):
                    continue
                if message.get("type") == GPU_FAULT_MESSAGE:
                    # The worker exits next: its other requests in flight fail
                    # with the same error, not as a plain crash.
                    self.gpu_fault_reported = True
                    self._fail_pending("fatal GPU fault in the worker", GPUFaultError)
                    continue
                if message.get("type") == BATCH_METRICS_MESSAGE:
                    _record_batch(self.spec.name, message.get("queue_waits"))
                    continue
                if message.get("type") != RESULT_MESSAGE:
                    continue
                with self._pending_lock:
                    entry = self._pending.pop(message.get("id"), None)
                if entry is None:
                    _logger.debug(
                        "Dropping response for an expired request",
                        extra={"predictor": self.spec.name, "id": message.get("id")},
                    )
                    continue
                loop, future = entry
                _call_soon(loop, _set_future_result, future, message)
        finally:
            # The worker is gone: fail what is still waiting instead of hanging.
            self._fail_pending()

    def _fail_pending(
        self,
        detail: str = "worker exited before responding",
        error_class: type = WorkerUnavailableError,
    ) -> None:
        """
        Fail every request still waiting with error_class, and refuse new ones.

        The reader does it on EOF. That EOF never comes while a process the
        predictor forked still holds the worker's end of the pipe, so stop() and
        terminate() do it too once the worker is gone. A GPU fault does it before
        the worker is killed.
        """
        with self._pending_lock:
            self._closed = True
            pending = list(self._pending.values())
            self._pending.clear()
        for loop, future in pending:
            error = error_class(self.spec.name, detail)
            _call_soon(loop, _set_future_exception, future, error)

    def stop(self, timeout: float = 10.0) -> None:
        """
        Ask the worker to stop, and terminate it if it does not exit in time
        """
        stopper = None
        if self.process.is_alive():
            # Sent from its own thread: a worker that stopped reading can block the
            # send (or another sender holding the lock), and _reap must still run.
            stopper = threading.Thread(
                target=self._send_quietly,
                args=(STOP_MESSAGE,),
                name=f"cogito-stop-{self.spec.name}",
            )
            stopper.daemon = True
            stopper.start()
        _reap(self.process, timeout)
        # Once the worker is gone, blocked sends fail and the reader sees EOF: the
        # worker held the only other end of the pipe.
        if stopper is not None:
            stopper.join(timeout)
        self._sender.shutdown(wait=False, cancel_futures=True)
        self._reader.join(timeout)
        self._fail_pending()
        self.conn.close()

    def terminate(self, timeout: float = 10.0) -> None:
        """
        Terminate the worker without asking it first, and without starting a thread.

        For interpreter exit, where Python 3.12 refuses to start threads and nobody
        waits for the requests in flight any more.
        """
        if self.process.is_alive():
            self.process.terminate()
        _join(self.process, timeout)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        _kill_process_group(self.process)
        self._sender.shutdown(wait=False, cancel_futures=True)
        self._reader.join(timeout)
        self._fail_pending()
        self.conn.close()


def _call_soon(loop: asyncio.AbstractEventLoop, callback, *args) -> None:
    try:
        loop.call_soon_threadsafe(callback, *args)
    except RuntimeError:
        # The caller's event loop is already closed: nobody is waiting.
        pass


def _forward_send_failure(
    future: asyncio.Future, predictor: str, send: asyncio.Future
) -> None:
    if send.cancelled():
        return
    error = send.exception()
    if error is None or future.done():
        return
    if isinstance(error, (BrokenPipeError, OSError)):
        error = WorkerUnavailableError(predictor, str(error))
    future.set_exception(error)


def _set_future_result(future: asyncio.Future, result: Any) -> None:
    # The request may have timed out or been cancelled in the meantime.
    if not future.done():
        future.set_result(result)


def _set_future_exception(future: asyncio.Future, error: BaseException) -> None:
    if not future.done():
        future.set_exception(error)


def _reap(process: multiprocessing.process.BaseProcess, timeout: float) -> None:
    _join(process, timeout)
    if process.is_alive():
        process.terminate()
        _join(process, timeout)
    if process.is_alive():
        process.kill()
        process.join()
    _kill_process_group(process)


def _join(process: multiprocessing.process.BaseProcess, timeout: float) -> None:
    """
    process.join(timeout), without relying on the process sentinel alone.

    The sentinel is a pipe, and a process the predictor forked inherits it: it
    stays open after the worker exited, and join() would wait the whole timeout.
    """
    deadline = time.monotonic() + timeout
    while process.is_alive():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        wait([process.sentinel], min(remaining, _JOIN_POLL_INTERVAL))
    process.join()


# How often a join checks whether the process exited, besides its sentinel.
_JOIN_POLL_INTERVAL = 0.05


def _kill_process_group(process: multiprocessing.process.BaseProcess) -> None:
    """
    Kill what is left of a stopped worker's process group: the processes its
    predictor started, which would otherwise outlive it holding its pipes open.

    The group id is the worker's pid. While a member is alive the group keeps that
    id from being reused, and with no member left there is nothing to kill.
    """
    if not hasattr(os, "killpg") or process.pid is None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        # No member left, or the worker died before creating its group.
        pass


@contextmanager
def _spawn_environ(env: Dict[str, str]) -> Iterator[None]:
    """
    Apply env to this process while a worker is started, then restore it.

    A spawned interpreter copies the parent's environment when it starts, before it
    re-imports the launcher's main module and unpickles the worker arguments. Any
    CUDA initialisation in that bootstrap then already sees the worker's devices.
    """
    with _SPAWN_ENV_LOCK:
        previous = {key: os.environ.get(key) for key in env}
        os.environ.update(env)
        try:
            yield
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def spawn_worker(
    spec: WorkerSpec, start_timeout: Optional[float] = 120.0
) -> PredictorWorker:
    """
    Start a worker process for a predictor and wait until the predictor is loaded
    and set up, for at most start_timeout seconds (None waits as long as it takes).

    The worker starts with its env already applied, and the predictor is imported
    and its setup() run only inside the worker.
    Raises WorkerStartError if the predictor cannot be loaded or set up in time.
    """
    return _spawn(spec, start_timeout)


# How long a worker may take to start when nothing says otherwise.
_DEFAULT_START_TIMEOUT = 120.0


class _SpawnAborted(Exception):
    """The start of a worker was abandoned: its supervisor is stopping, or a GPU
    fault restarts it"""


def _spawn(
    spec: WorkerSpec,
    start_timeout: Optional[float],
    abort: Sequence[Connection] = (),
) -> PredictorWorker:
    """
    spawn_worker, giving up as soon as any connection in abort becomes readable.

    Loading a predictor can take minutes; a supervisor that is stopping must not
    wait for it, nor leave the half-started process behind. Nor must a GPU fault:
    under MPS the half-started worker is one more client the GPU waits for.
    """
    env = build_worker_env(spec)
    # The spec is pickled to reach the worker: copy env into a plain dict, since
    # some Mapping types (e.g. MappingProxyType) cannot be pickled.
    spec = replace(spec, env=dict(spec.env))
    parent_conn, child_conn = _MP_CONTEXT.Pipe()
    process = _MP_CONTEXT.Process(
        target=_worker_main,
        args=(spec, env, child_conn),
        name=f"cogito-worker-{spec.name}",
    )
    with _spawn_environ(env):
        process.start()
    # Only the worker keeps its end open, so its exit shows up as EOF here.
    child_conn.close()

    try:
        deadline = None if start_timeout is None else time.monotonic() + start_timeout
        ready = wait([parent_conn] + list(abort), start_timeout)
        if parent_conn not in ready and ready:
            raise _SpawnAborted()
        if not ready:
            raise WorkerStartError(
                spec.name, f"predictor not ready after {start_timeout}s"
            )
        handshake = _recv_handshake(
            spec, parent_conn, process, abort, deadline, start_timeout
        )
    except EOFError:
        _reap(process, timeout=10.0)
        parent_conn.close()
        raise WorkerStartError(
            spec.name, f"worker exited with code {process.exitcode}"
        ) from None
    except _SpawnAborted:
        _reap(process, timeout=1.0)
        parent_conn.close()
        raise
    except BaseException:
        _reap(process, timeout=0)
        parent_conn.close()
        raise

    if handshake.get("status") != "ready":
        _reap(process, timeout=10.0)
        parent_conn.close()
        error = handshake.get("error", "unknown error")
        if handshake.get("out_of_memory"):
            error = (
                f"out of GPU memory ({describe_memory_cap(spec.gpu_memory_limit)}): "
                f"{error}"
            )
        if handshake.get("stage") == "setup":
            # Logged here, in the gateway: the worker's own logging is not set up.
            _logger.error(
                "Unable to set up predictor",
                extra={"predictor": spec.name, "error": error},
            )
            raise WorkerStartError(spec.name, f"setup() failed: {error}")
        raise WorkerStartError(spec.name, error)

    try:
        return PredictorWorker(spec, env, process, parent_conn, handshake)
    except BaseException:
        # Nothing tracks the process yet: a supervisor retrying the start would
        # pile up live workers that neither stop() nor the exit hook can see.
        _reap(process, timeout=0)
        parent_conn.close()
        raise


def _recv_handshake(
    spec: WorkerSpec,
    conn: Connection,
    process: multiprocessing.process.BaseProcess,
    abort: Sequence[Connection],
    deadline: Optional[float],
    start_timeout: Optional[float],
) -> Any:
    """
    conn.recv(), still giving up on abort or at the deadline.

    wait() only says that the handshake started to arrive: a worker that froze
    halfway through sending it would block recv() for good. A guard kills it in
    that case, so recv() sees EOF.
    """
    done_reader, done_writer = _MP_CONTEXT.Pipe(duplex=False)
    outcome: List[str] = []

    def guard() -> None:
        remaining = None if deadline is None else max(deadline - time.monotonic(), 0)
        ready = wait([done_reader] + list(abort), remaining)
        if done_reader not in ready:
            outcome.append("aborted" if ready else "timed out")
            # The whole group: a helper the predictor forked holds the pipe too,
            # and recv() would wait for it. The worker is not reaped yet, so its
            # pid still names its group.
            _kill_process_group(process)
            process.kill()

    thread = threading.Thread(
        target=guard, name=f"cogito-handshake-{spec.name}", daemon=True
    )
    thread.start()
    try:
        try:
            handshake = conn.recv()
        except (EOFError, OSError):
            # OSError when the worker died halfway through the message.
            handshake = None
    finally:
        done_writer.send(None)
        thread.join()
        done_writer.close()
        done_reader.close()
    # Decided after the guard is done: it may have killed the worker right after
    # a complete handshake arrived.
    if outcome == ["aborted"]:
        raise _SpawnAborted()
    if outcome:
        raise WorkerStartError(spec.name, f"predictor not ready after {start_timeout}s")
    if handshake is None:
        raise EOFError
    return handshake


@dataclass(frozen=True)
class RestartPolicy:
    """
    When a supervisor restarts a worker that exited on its own.

    The n-th consecutive restart waits initial_delay * multiplier**n seconds, capped
    at max_delay. A worker that stayed up for reset_after seconds before exiting
    starts the sequence again. After max_restarts consecutive restarts the worker
    is given up on; None never gives up.
    """

    initial_delay: float = 1.0
    max_delay: float = 60.0
    multiplier: float = 2.0
    reset_after: float = 60.0
    max_restarts: Optional[int] = None

    def __post_init__(self):
        if self.initial_delay < 0:
            raise ValueError(
                f"initial_delay must not be negative, got {self.initial_delay}"
            )
        if self.max_delay < self.initial_delay:
            raise ValueError(
                f"max_delay must be at least initial_delay, got {self.max_delay}"
            )
        if self.multiplier < 1:
            raise ValueError(f"multiplier must be at least 1, got {self.multiplier}")
        if self.reset_after < 0:
            raise ValueError(
                f"reset_after must not be negative, got {self.reset_after}"
            )
        if self.max_restarts is not None and self.max_restarts < 0:
            raise ValueError(
                f"max_restarts must not be negative, got {self.max_restarts}"
            )

    def delay(self, attempt: int) -> float:
        """
        Seconds to wait before the restart number attempt, counting from 0
        """
        if self.initial_delay == 0:
            # Before the power, which can overflow for a large attempt.
            return 0.0
        try:
            delay = self.initial_delay * self.multiplier**attempt
        except OverflowError:
            return self.max_delay
        return min(delay, self.max_delay)


# How often a supervisor checks that its worker is still alive, besides waking up
# on its exit.
_EXIT_CHECK_INTERVAL = 1.0

# What a monitor's restart returns when it must end: the supervisor stopped or gave
# up on the worker.
_STOPPED = object()


def _worker_devices(spec: WorkerSpec) -> Tuple[Optional[FrozenSet[str]], bool]:
    """
    The GPUs a worker sees and whether CUDA MPS serves it.

    The GPUs are the entries of its CUDA_VISIBLE_DEVICES (set through the spec,
    its env or inherited), as written there, read up to the first one CUDA stops
    at: None when every GPU is visible, empty when none is. They name the GPUs as
    written; _worker_gpus() resolves them.
    """
    env: Dict[str, str] = {}
    if spec.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = spec.cuda_visible_devices
    env.update(spec.env)
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        visible = _inherited_env("CUDA_VISIBLE_DEVICES")
    devices: Optional[FrozenSet[str]] = None
    if visible is not None:
        entries = []
        for entry in visible.split(","):
            entry = entry.strip()
            if not entry or entry.startswith("-"):
                break
            entries.append(entry)
        devices = frozenset(entries)
    mps = (devices is None or bool(devices)) and _serves_mps(spec, env)
    return devices, mps


def _is_index(entry: str) -> bool:
    return entry.isascii() and entry.isdigit()


def _worker_gpus(
    spec: WorkerSpec, devices: Optional[FrozenSet[str]]
) -> Optional[FrozenSet[str]]:
    """
    The NVML UUIDs of the GPUs a worker sees, to tell which workers share a GPU
    and which ones an NVML event is about, however each one names its GPUs.

    An index is a CUDA ordinal, which is the NVML index under the
    CUDA_DEVICE_ORDER=PCI_BUS_ID every worker is given (see build_worker_env). An
    entry that cannot be resolved (a MIG instance, an unknown or ambiguous UUID, an
    index under another device order) makes it None: the worker is taken to see
    every GPU, so a fault never misses it. Without NVML the entries are kept as
    written.
    """
    if not devices:
        return devices
    uuids = gpu_uuids()
    if not uuids:
        return devices
    pci_order = spec.env.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID") == "PCI_BUS_ID"
    resolved = set()
    for entry in devices:
        if _is_index(entry):
            uuid = uuids.get(int(entry)) if pci_order else None
        else:
            matches = [uuid for uuid in uuids.values() if uuid.startswith(entry)]
            uuid = matches[0] if len(matches) == 1 else None
        if uuid is None:
            _logger.warning(
                "Unable to tell which GPU %r is for worker %s: a GPU fault on any "
                "GPU restarts it",
                entry,
                spec.name,
            )
            return None
        resolved.add(uuid)
    return frozenset(resolved)


def _share_a_gpu(a: Optional[FrozenSet[str]], b: Optional[FrozenSet[str]]) -> bool:
    if (a is not None and not a) or (b is not None and not b):
        return False
    if a is None or b is None:
        return True
    if a & b:
        return True
    # Unresolved (no NVML): a UUID prefix names the GPU of every UUID it starts.
    a_uuid_entries = [entry for entry in a if not _is_index(entry)]
    b_uuid_entries = [entry for entry in b if not _is_index(entry)]
    if any(
        x.startswith(y) or y.startswith(x)
        for x in a_uuid_entries
        for y in b_uuid_entries
    ):
        return True
    # Unresolved (no NVML): an index and a UUID may name the same GPU.
    a_indices, a_uuids = any(map(_is_index, a)), not all(map(_is_index, a))
    b_indices, b_uuids = any(map(_is_index, b)), not all(map(_is_index, b))
    return (a_indices and b_uuids) or (a_uuids and b_indices)


def _sees_gpu(devices: Optional[FrozenSet[str]], index: int, uuid: str) -> bool:
    if devices is None:
        return True
    for entry in devices:
        if _is_index(entry):
            if int(entry) == index:
                return True
        elif uuid.startswith(entry):
            return True
    return False


class _FaultEpisode:
    """
    The workers restarted together after a GPU fault, or after several whose
    workers overlap
    """

    def __init__(self, members: "List[SupervisedWorker]", origin):
        self.members = set(members)
        # The workers that hit a fault: none when only NVML reported it.
        self.origins: "set[SupervisedWorker]" = set()
        if origin is not None:
            self.origins.add(origin)
        self.down: "set[SupervisedWorker]" = set()
        # The episode this one was merged into, and whether it is over.
        self.merged_into: Optional[_FaultEpisode] = None
        self.closed = False

    def current(self) -> "_FaultEpisode":
        episode = self
        while episode.merged_into is not None:
            episode = episode.merged_into
        return episode


class _GPUFaultCoordinator:
    """
    Restarts every worker on a GPU after a fatal fault on it.

    Under CUDA MPS a fatal fault reaches every client on the GPU, and the MPS
    server only takes new clients once all of them have exited. So the workers
    served by MPS on that GPU are killed together, their requests in flight fail,
    and none of them starts again until all of them are gone. A worker that MPS
    does not serve has the GPU to itself: only it is restarted.

    Episodes that share a worker are merged: a worker on two GPUs ties their
    restarts together, since it is a client of both.
    """

    def __init__(self, workers: "Iterable[SupervisedWorker]"):
        self._workers = list(workers)
        self._cond = threading.Condition()
        self._episodes: List[_FaultEpisode] = []

    def busy(self) -> bool:
        with self._cond:
            return bool(self._episodes)

    def report_worker(self, origin: "SupervisedWorker", source: str, detail: str):
        """
        origin hit a fatal GPU fault, seen through source (cuda_error, worker_exit)
        """
        if origin.mps:
            members = [
                worker
                for worker in self._workers
                if worker.mps and _share_a_gpu(worker.gpus, origin.gpus)
            ]
        else:
            members = [origin]
        devices = sorted(origin.devices) if origin.devices is not None else ["all"]
        self._open(members, origin, devices, source, detail)

    def report_device(self, index: int, uuid: str, xid: int) -> None:
        """
        NVML reported a critical Xid error on the GPU with this index and UUID
        """
        members = [
            worker
            for worker in self._workers
            if worker.mps and _sees_gpu(worker.gpus, index, uuid)
        ]
        self._open(members, None, [str(index)], "nvml_xid", f"Xid {xid}")

    def _open(self, members, origin, devices: List[str], source: str, detail: str):
        with self._cond:
            overlapping = [
                episode
                for episode in self._episodes
                if episode.members.intersection(members)
            ]
            restarting = set()
            for episode in overlapping:
                restarting |= episode.members
            fresh = [worker for worker in members if worker not in restarting]
            if members and not fresh:
                # The same fault, seen again (e.g. the exit of a worker it killed),
                # unless it ties together episodes that were apart.
                if len(overlapping) > 1:
                    self._merge(overlapping[0], overlapping[1:])
                return
            episode = None
            if fresh:
                episode = _FaultEpisode(fresh, origin)
                self._episodes.append(episode)
                self._merge(episode, overlapping)
        _logger.error(
            (
                (
                    "Fatal GPU fault: restarting every worker on the GPU"
                    if origin is None or origin.mps
                    else "Fatal GPU fault: restarting the worker"
                )
                if fresh
                else "Fatal GPU fault on a GPU no worker shares through MPS"
            ),
            extra={
                "devices": devices,
                "source": source,
                "predictor": origin.spec.name if origin is not None else None,
                "detail": detail,
                "workers": sorted(worker.spec.name for worker in fresh),
            },
        )
        _count_gpu_fault(devices, source)
        if episode is None:
            return
        message = f"GPU fault on device {','.join(devices)}: {detail}"
        for worker in fresh:
            if not worker.fault(episode, message):
                # Not running (stopping, starting or given up): nothing to wait for.
                self.leave(worker, episode)

    def _merge(self, episode: _FaultEpisode, others: List[_FaultEpisode]) -> None:
        """
        One barrier for every worker on the GPUs involved: fold others into
        episode. Called with _cond held.
        """
        for other in others:
            episode.members |= other.members
            episode.down |= other.down
            episode.origins |= other.origins
            other.merged_into = episode
            self._episodes.remove(other)
        self._cond.notify_all()

    def wait_all_down(
        self,
        episode: _FaultEpisode,
        member: "SupervisedWorker",
        timeout: Optional[float] = None,
    ) -> _FaultEpisode:
        """
        Mark member's worker as gone, wait until every member's is, and return the
        episode it ended in (episode, or the one it was merged into).

        After timeout seconds it stops waiting and logs the workers still up: a
        process stuck in the driver after a fault may never exit, and the others
        must not wait for it forever. The episode stays open (not ready) until it
        does exit; still_up() tells which workers it waits for meanwhile.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while True:
                episode = episode.current()
                episode.down.add(member)
                self._cond.notify_all()
                if episode.down >= episode.members or member.stopping:
                    break
                wait = _EXIT_CHECK_INTERVAL
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        _logger.error(
                            "GPU fault restart: workers on the GPU are still up, "
                            "restarting without waiting for them",
                            extra={
                                "predictor": member.spec.name,
                                "timeout": timeout,
                                "waiting_for": sorted(
                                    worker.spec.name
                                    for worker in episode.members - episode.down
                                ),
                            },
                        )
                        # Restarting on its own now: a new fault of its own must not
                        # be taken for this one.
                        episode.members.discard(member)
                        episode.down.discard(member)
                        break
                    wait = min(wait, remaining)
                self._cond.wait(wait)
            self._close_if_done(episode)
            return episode

    def still_up(self, episode: _FaultEpisode) -> Optional[List[str]]:
        """
        The names of the workers episode still waits for, or None once it is over
        """
        with self._cond:
            episode = episode.current()
            if episode.closed:
                return None
            waiting = sorted(
                worker.spec.name for worker in episode.members - episode.down
            )
            return waiting or None

    def leave(self, member: "SupervisedWorker", episode=None) -> None:
        """
        Take member out of episode, or of every episode, e.g. once it stopped
        """
        with self._cond:
            if episode is not None:
                episode = episode.current()
            for open_episode in list(self._episodes):
                if episode is None or open_episode is episode:
                    open_episode.members.discard(member)
                    open_episode.down.discard(member)
                    self._close_if_done(open_episode)
            self._cond.notify_all()

    def _close_if_done(self, episode: _FaultEpisode) -> None:
        if episode.down >= episode.members and episode in self._episodes:
            self._episodes.remove(episode)
            episode.closed = True


def _count_gpu_fault(devices: List[str], source: str) -> None:
    try:
        # Imported here: worker processes import this module and must not set up
        # the metrics exporter.
        from cogito.core.metrics import gpu_faults

        for device in devices:
            gpu_faults.add(1, {"device": device, "source": source})
    except Exception:
        _logger.warning("Unable to count the GPU fault", exc_info=True)


def _record_batch(predictor: str, queue_waits: Any) -> None:
    """Record a batch a worker reported; a malformed report is dropped."""
    if not isinstance(queue_waits, list) or not all(
        isinstance(wait, (int, float)) and not isinstance(wait, bool)
        for wait in queue_waits
    ):
        _logger.warning(
            "Dropping malformed batch metrics", extra={"predictor": predictor}
        )
        return
    try:
        # Imported here: worker processes import this module and must not set up
        # the metrics exporter.
        from cogito.core.metrics import record_batch

        record_batch(predictor, queue_waits)
    except Exception:
        _logger.warning("Unable to record the batch metrics", exc_info=True)


def _kill_worker(worker: PredictorWorker) -> None:
    """
    Kill a worker and its process group without asking it first: on a GPU that
    faulted, a worker asked to stop could hang draining its requests.
    """
    try:
        if worker.process.is_alive():
            worker.process.kill()
    except (ProcessLookupError, ValueError):
        pass
    _kill_process_group(worker.process)


class SupervisedWorker:
    """
    Keeps the worker of one predictor running.

    A monitor thread waits for the worker process to exit. When it exits on its own,
    the requests it had in flight fail with WorkerUnavailableError (see
    PredictorWorker), and the worker is started again following the restart
    policy. Requests made while it is down fail at once instead of waiting.

    After a fatal GPU fault (a fatal CUDA error, an exit with GPU_FAULT_EXIT_CODE
    or, with a WorkerSupervisor, a critical Xid error from NVML) the worker is
    restarted together with the workers that share its GPU through CUDA MPS, see
    _GPUFaultCoordinator. Only the worker that hit the fault backs off; the others
    start again as soon as every worker on the GPU is gone. After a fault only NVML
    reported, nobody hit it: every worker backs off and counts against the policy.

    A worker stuck in the driver may never exit. Past start_timeout the others start
    again without it, but under MPS their starts are likely to fail until it is
    gone: while it is still up, they back off without counting against
    max_restarts, and each attempt logs the workers still up. Once it exits, or once
    a start succeeds, they count again. WorkerSupervisor.is_ready() is False
    meanwhile, so the gateway's /health-check returns 503 for the platform to act
    on. There is no time limit: a worker stuck in the driver only goes away with
    the container, so giving up would not recover anything either.
    """

    def __init__(
        self,
        spec: WorkerSpec,
        policy: Optional[RestartPolicy] = None,
        start_timeout: Optional[float] = 120.0,
    ):
        self.spec = spec
        self.policy = policy or RestartPolicy()
        self.start_timeout = start_timeout
        self.restarts = 0
        self._worker: Optional[PredictorWorker] = None
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._shutdown_lock = threading.Lock()
        self._shutdown_complete = False
        self._stopping_worker: Optional[PredictorWorker] = None
        self._gave_up = False
        # Written once by stop() and never read: once readable, it wakes the
        # monitor from whatever it waits on (the worker's exit or a start).
        self._wake_reader, self._wake_writer = _MP_CONTEXT.Pipe(duplex=False)
        self._monitor: Optional[threading.Thread] = None
        self._monitor_done = threading.Event()
        self._started = False
        self._start_done = threading.Event()
        self.devices, self.mps = _worker_devices(spec)
        # Only the workers MPS serves are matched with each other's GPUs.
        self.gpus = _worker_gpus(spec, self.devices) if self.mps else self.devices
        self._coordinator = _GPUFaultCoordinator([self])
        # The GPU fault the worker is being restarted for, if any.
        self._fault: Optional[_FaultEpisode] = None
        # Written by fault() and drained once the fault is over: it aborts a start
        # in progress, like the wake pipe for a stop.
        self._fault_reader, self._fault_writer = _MP_CONTEXT.Pipe(duplex=False)
        # Set, under _lock, before the monitor leaves the GPU fault episodes.
        self._monitor_exited = False
        # Set while a GPU fault or a stop is pending: it cuts a restart backoff.
        self._interrupt = threading.Event()
        # The GPU faults the worker is restarting for and that may outlive the
        # restart (a worker stuck on the GPU), and the uncounted restarts while
        # any does. Kept until a start succeeds. Only the monitor uses them.
        self._open_faults: List[_FaultEpisode] = []
        self._uncounted_restarts = 0

    @property
    def stopping(self) -> bool:
        return self._stopping.is_set()

    @property
    def pid(self) -> Optional[int]:
        with self._lock:
            return self._worker.pid if self._worker is not None else None

    def is_available(self) -> bool:
        with self._lock:
            return self._worker is not None and self._worker.is_alive()

    def start(self) -> None:
        """
        Start the worker and its monitor.

        Raises WorkerStartError if the first start fails: that is a broken
        predictor, not a crash, and is not retried. A stop() meanwhile abandons it.
        """
        owns_start = False
        try:
            with self._lock:
                if self._started or self._stopping.is_set():
                    raise RuntimeError(
                        f"Worker for predictor {self.spec.name} already started"
                    )
                self._start_done.clear()
                owns_start = True
                self._started = True
            try:
                worker = _spawn(
                    self.spec, self.start_timeout, abort=[self._wake_reader]
                )
            except _SpawnAborted:
                raise WorkerStartError(
                    self.spec.name, "stopped while starting"
                ) from None
            supervised = False
            monitor_failed = False
            try:
                with self._lock:
                    if not self._stopping.is_set():
                        monitor = threading.Thread(
                            target=self._run_monitor,
                            args=(worker,),
                            name=f"cogito-supervisor-{self.spec.name}",
                            daemon=True,
                        )
                        # Published first, so that from here on stop() finds it.
                        try:
                            self._worker, self._monitor = worker, monitor
                            monitor.start()
                            # Include ownership transfer in this guard: SIGINT
                            # can arrive after Thread.start() returns.
                            supervised = True
                        except BaseException:
                            # start() may raise after the thread was launched.
                            # Cancel under the publication lock before it can
                            # mistake failed-start cleanup for a crash to restart.
                            self._stopping.set()
                            self._worker = None
                            supervised = False
                            monitor_failed = True
                            raise
            finally:
                if not supervised:
                    # Stopped meanwhile, or interrupted (no thread left, a signal
                    # handler raising): nothing else would ever stop this worker.
                    try:
                        worker.terminate(timeout=1.0)
                    finally:
                        if monitor_failed:
                            # Never join under _lock: a launched monitor may be
                            # waiting for it. A thread that never started cannot
                            # be joined; it has no ident.
                            if monitor.ident is not None:
                                self._wait_monitor()
                            self._monitor = None
                            self._close_wake_pipe()
            if not supervised or self._stopping.is_set():
                raise WorkerStartError(self.spec.name, "stopped while starting")
        finally:
            # stop() waits for this before it joins the monitor and closes the pipe
            # the start waits on.
            if owns_start:
                self._start_done.set()

    async def predict(
        self,
        inputs: Union[BaseModel, Mapping[str, Any]],
        timeout: Optional[float] = None,
    ) -> Any:
        """
        Run a prediction in the current worker, see PredictorWorker.predict.

        Raises WorkerUnavailableError at once while the worker is being restarted.
        """
        with self._lock:
            worker = self._worker
            if worker is None:
                if self._stopping.is_set() or self._monitor is None:
                    detail = "worker is not running"
                elif self._gave_up:
                    detail = "worker crashed and is no longer restarted"
                elif self._fault is not None:
                    detail = "worker is restarting after a GPU fault"
                else:
                    detail = "worker is restarting"
                raise WorkerUnavailableError(self.spec.name, detail)
        try:
            return await worker.predict(inputs, timeout)
        except GPUFaultError:
            with self._lock:
                # Not when a fault already killed it: that is the error being
                # raised here.
                current = self._worker is worker and self._fault is None
            if current:
                # Not the error message: it goes to the requests of other workers.
                self._coordinator.report_worker(self, "cuda_error", "fatal CUDA error")
            raise

    def fault(self, episode: _FaultEpisode, detail: str) -> bool:
        """
        Kill the worker for a GPU fault: its requests in flight fail with
        GPUFaultError, and the monitor starts it again once every worker of
        episode is gone. Returns False if the worker is not running under a
        monitor (stopping, starting for the first time, given up).
        """
        with self._lock:
            if (
                self._stopping.is_set()
                or self._monitor is None
                or self._monitor_exited
                # A fault whose episode is over no longer holds the worker back:
                # a new one must still find it.
                or (self._fault is not None and not self._fault.current().closed)
            ):
                return False
            self._fault = episode
            self._interrupt.set()
            try:
                self._fault_writer.send(None)
            except (BrokenPipeError, OSError):
                pass
            worker = self._worker
            self._worker = None
        if worker is not None:
            # Before the kill: a request must never wait on a dead GPU.
            worker._fail_pending(detail, GPUFaultError)
            _kill_worker(worker)
        return True

    def stop(self, timeout: float = 10.0) -> None:
        """
        Stop the worker for good: it is not restarted, and a start in progress is
        abandoned. Safe to call more than once.
        """
        with self._shutdown_lock:
            stopping, worker = self._begin_stop()
            if not stopping:
                return
            if worker is not None:
                try:
                    worker.stop(timeout)
                except BaseException:
                    # Retain ownership if even termination is interrupted, so a
                    # later stop or interpreter-exit cleanup can finish it.
                    worker.terminate(timeout)
                    self._finish_stop()
                    raise
            self._finish_stop()

    def terminate(self, timeout: float = 10.0) -> None:
        """
        stop(), terminating the worker without asking it first and without starting
        a thread: see PredictorWorker.terminate.
        """
        with self._shutdown_lock:
            stopping, worker = self._begin_stop()
            if not stopping:
                return
            if worker is not None:
                worker.terminate(timeout)
            self._finish_stop()

    def _finish_stop(self) -> None:
        self._close_wake_pipe()
        self._stopping_worker = None
        self._shutdown_complete = True

    def _begin_stop(self) -> Tuple[bool, Optional[PredictorWorker]]:
        """
        Stop restarting the worker and wait for the monitor and any start to end.

        Called with _shutdown_lock held, so cleanup attempts cannot race. A
        previous attempt may have been interrupted: keep its worker recoverable
        until _finish_stop confirms that cleanup completed.
        """
        with self._lock:
            if self._shutdown_complete:
                return False, None
            if not self._stopping.is_set():
                # Preserve the handle before marking shutdown as started.
                self._stopping_worker = self._worker
                self._stopping.set()
                self._interrupt.set()
                self._worker = None
            worker = self._stopping_worker
            started = self._started
        try:
            self._wake_writer.send(None)
        except (BrokenPipeError, OSError):
            pass
        if started:
            # A first start in progress sees the wake-up and gives up.
            self._start_done.wait()
        if self._monitor is not None:
            self._wait_monitor()
        return True, worker

    def _wait_monitor(self) -> None:
        self._monitor.join()
        # An interrupted Thread.join() can mark a running thread as stopped on
        # some CPython versions. Only the target's finally proves it is done
        # using the wake pipe and any unpublished replacement worker.
        self._monitor_done.wait()

    def _run_monitor(self, worker: PredictorWorker) -> None:
        try:
            if not self._stopping.is_set():
                self._watch(worker)
        finally:
            with self._lock:
                # From here fault() refuses the worker, so leave() below takes it
                # out of every episode it can be in.
                self._monitor_exited = True
            # A GPU fault restart must not wait for a worker that is gone for good.
            self._coordinator.leave(self)
            self._monitor_done.set()

    def _close_wake_pipe(self) -> None:
        self._wake_writer.close()
        self._wake_reader.close()
        self._fault_writer.close()
        self._fault_reader.close()

    def _watch(self, worker: Optional[PredictorWorker]) -> None:
        attempt = 0
        while True:
            # None: a GPU fault came while the worker was being restarted.
            if worker is not None:
                started_at = time.monotonic()
                # The sentinel alone is not enough: a process the predictor forked
                # inherits the pipe behind it and keeps it open after the worker
                # died.
                while not self._stopping.is_set() and worker.process.is_alive():
                    wait(
                        [worker.process.sentinel, self._wake_reader],
                        _EXIT_CHECK_INTERVAL,
                    )
                if self._stopping.is_set():
                    with self._lock:
                        # Only a worker fault() killed is nobody else's: one that
                        # start() abandons is terminated by start() itself.
                        orphaned = (
                            self._fault is not None
                            and worker is not self._stopping_worker
                        )
                    if orphaned:
                        # Killed for a GPU fault: stop() does not know it any more.
                        # Without a thread: this may run while the interpreter exits.
                        worker.terminate(timeout=1.0)
                    return
                uptime = time.monotonic() - started_at
                with self._lock:
                    if self._worker is worker:
                        self._worker = None
                    killed = self._fault is not None
                # The process is gone: this only reaps it and lets the reader
                # thread fail the requests it had in flight.
                worker.stop(timeout=1.0)
                if not killed:
                    _logger.error(
                        "Worker exited unexpectedly",
                        extra={
                            "predictor": self.spec.name,
                            "pid": worker.pid,
                            "exitcode": worker.process.exitcode,
                            "uptime": round(uptime, 3),
                        },
                    )
                    if (
                        worker.process.exitcode == GPU_FAULT_EXIT_CODE
                        and worker.gpu_fault_reported
                    ):
                        self._coordinator.report_worker(
                            self, "worker_exit", "worker exited after a GPU fault"
                        )
                if uptime >= self.policy.reset_after:
                    attempt = 0

            with self._lock:
                episode = self._fault
            if episode is not None:
                worker, attempt = self._recover(episode, attempt)
            else:
                worker, attempt = self._restart(attempt)
            if worker is _STOPPED:
                return

    def _recover(self, episode: _FaultEpisode, attempt: int) -> Tuple[Any, int]:
        """
        Start the worker again after a GPU fault, once every worker of episode is
        gone. The worker that hit the fault backs off as after any crash; the
        others start at once and their restart is not counted against the policy.
        Returns as _restart does.
        """
        # As long as a start may take: past it, a worker that never exits must not
        # hold the GPU's other workers down for good, even when starts have no
        # limit.
        episode = self._coordinator.wait_all_down(
            episode,
            self,
            (
                _DEFAULT_START_TIMEOUT
                if self.start_timeout is None
                else self.start_timeout
            ),
        )
        with self._lock:
            if self._stopping.is_set():
                return _STOPPED, attempt
            pending = self._fault.current() if self._fault is not None else None
            if pending is not None and pending is not episode and not pending.closed:
                # Another fault came once this one was over: wait for it too.
                return None, attempt
            self._fault = None
            while self._fault_reader.poll():
                self._fault_reader.recv()
            self._interrupt.clear()
        # Only the workers that hit the fault back off. After an NVML report
        # nobody did: they all follow the policy, so a GPU that keeps failing ends
        # up given up on.
        forced = bool(episode.origins) and self not in episode.origins
        # Every fault since the last successful start: one on another GPU of this
        # worker opens a separate episode, and must not hide a peer still stuck on
        # the first.
        self._open_faults.append(episode)
        return self._restart(attempt, forced=forced)

    def _stuck_on_gpu(self) -> Optional[List[str]]:
        """
        The workers that the GPU faults since the last successful start still wait
        for: those left up past start_timeout, e.g. stuck in the driver. None once
        they are all over.
        """
        waiting = set()
        still_open = []
        for episode in self._open_faults:
            names = self._coordinator.still_up(episode)
            if names is not None:
                still_open.append(episode)
                waiting.update(names)
        self._open_faults = still_open
        if not waiting:
            self._uncounted_restarts = 0
            return None
        return sorted(waiting)

    def _clear_open_faults(self) -> None:
        self._open_faults = []
        self._uncounted_restarts = 0

    def _restart(self, attempt: int, forced: bool = False) -> Tuple[Any, int]:
        """
        Start the worker again, backing off between failed starts.

        Returns the new worker, None if a GPU fault came meanwhile, or _STOPPED if
        the supervisor stopped or gave up; and the number of consecutive restarts
        so far. A forced restart (a neighbour's GPU fault) starts without waiting
        and without counting, until a start fails. While a worker of the last GPU
        fault is still up, restarts back off without counting: under MPS they are
        likely to fail until it exits, and must not use up max_restarts meanwhile.
        A successful start ends that: a later crash counts as usual.
        """
        while True:
            stuck = None if forced else self._stuck_on_gpu()
            if forced:
                delay = 0.0
            elif stuck is not None:
                delay = self.policy.delay(self._uncounted_restarts)
                self._uncounted_restarts += 1
                _logger.error(
                    "GPU fault restart: workers on the GPU are still up, restarting "
                    "without counting it against the restart policy",
                    extra={
                        "predictor": self.spec.name,
                        "waiting_for": stuck,
                        "uncounted_restarts": self._uncounted_restarts,
                    },
                )
            else:
                max_restarts = self.policy.max_restarts
                if max_restarts is not None and attempt >= max_restarts:
                    with self._lock:
                        self._gave_up = True
                    _logger.critical(
                        "Worker is no longer restarted",
                        extra={"predictor": self.spec.name, "restarts": attempt},
                    )
                    return _STOPPED, attempt
                delay = self.policy.delay(attempt)
                attempt += 1
            _logger.warning(
                "Restarting worker",
                extra={
                    "predictor": self.spec.name,
                    "attempt": attempt,
                    "delay": delay,
                },
            )
            self._interrupt.wait(delay)
            with self._lock:
                if self._stopping.is_set():
                    return _STOPPED, attempt
                if self._fault is not None:
                    return None, attempt
            try:
                worker = _spawn(
                    self.spec,
                    self.start_timeout,
                    abort=[self._wake_reader, self._fault_reader],
                )
            except _SpawnAborted:
                with self._lock:
                    stopped = self._stopping.is_set()
                return (_STOPPED if stopped else None), attempt
            except Exception as e:
                forced = False
                # Anything else (e.g. no file descriptors left) is retried too: a
                # monitor that died here would leave the worker down for good.
                is_start_error = isinstance(e, WorkerStartError)
                _logger.error(
                    "Unable to restart worker",
                    extra={
                        "predictor": self.spec.name,
                        "error": e.detail if is_start_error else str(e),
                    },
                    exc_info=not is_start_error,
                )
                continue
            with self._lock:
                stopped = self._stopping.is_set()
                faulted = not stopped and self._fault is not None
                if not stopped and not faulted:
                    self._worker = worker
                    self.restarts += 1
            if stopped or faulted:
                # Without a thread: this may run while the interpreter exits.
                worker.terminate(timeout=1.0)
                return (_STOPPED if stopped else None), attempt
            self._clear_open_faults()
            return worker, attempt


class WorkerSupervisor:
    """
    The supervised workers of every predictor, started and stopped together.

    Once started, the workers are also stopped when the interpreter exits, so a
    gateway that returns without calling stop() (e.g. uvicorn after SIGTERM) leaves
    no worker behind.
    """

    def __init__(
        self,
        specs: Iterable[WorkerSpec],
        policy: Optional[RestartPolicy] = None,
        start_timeout: Optional[float] = 120.0,
        stop_timeout: float = 10.0,
        start_timeouts: Optional[Mapping[str, Optional[float]]] = None,
    ):
        """
        start_timeout is how long a worker may take to load and set up its
        predictor, None for no limit; start_timeouts overrides it per predictor
        name.
        """
        self.stop_timeout = stop_timeout
        self._workers: Dict[str, SupervisedWorker] = {}
        start_timeouts = start_timeouts or {}
        for spec in specs:
            if spec.name in self._workers:
                raise ValueError(f"Duplicated predictor name: {spec.name}")
            self._workers[spec.name] = SupervisedWorker(
                spec, policy, start_timeouts.get(spec.name, start_timeout)
            )
        self._coordinator = _GPUFaultCoordinator(self._workers.values())
        for worker in self._workers.values():
            worker._coordinator = self._coordinator
        self._fault_watcher: Optional[GPUFaultWatcher] = None

    def __getitem__(self, name: str) -> SupervisedWorker:
        return self._workers[name]

    def __iter__(self) -> Iterator[SupervisedWorker]:
        return iter(list(self._workers.values()))

    def start(self) -> None:
        """
        Start every worker. If one cannot start, the ones already started are
        stopped and its WorkerStartError is raised.

        Returns only once every predictor has been loaded and set up: this is the
        moment the gateway is ready, and the one to write the readiness file at.
        """
        _register_exit_hook()
        with _RUNNING_LOCK:
            _RUNNING_SUPERVISORS.add(self)
        try:
            self._warn_unenforced_limits()
            for worker in self._workers.values():
                worker.start()
            if any(worker.mps for worker in self._workers.values()):
                self._fault_watcher = GPUFaultWatcher(self._coordinator.report_device)
                self._fault_watcher.start()
        except BaseException:
            # Stopping a worker that never started only releases its resources.
            self.stop()
            raise

    def _warn_unenforced_limits(self) -> None:
        """
        Log once, at startup, the predictors whose GPU limits CUDA MPS does not
        enforce (degraded mode). Not on restarts: they reuse the same specs.
        """
        degraded = {}
        for worker in self._workers.values():
            unenforced = _unenforced_limits(worker.spec)
            if unenforced is not None:
                degraded[worker.spec.name] = unenforced
        if degraded:
            _logger.warning(
                "GPU limits are not enforced: CUDA MPS is not running (degraded mode)",
                extra={"predictors": degraded},
            )

    def is_ready(self) -> bool:
        """
        Whether every worker is running, and no GPU fault restart is under way
        """
        if self._coordinator.busy():
            return False
        return all(worker.is_available() for worker in self._workers.values())

    def stop(self, timeout: Optional[float] = None) -> None:
        """
        Stop every worker, in parallel. Safe to call more than once.
        """
        if self._fault_watcher is not None:
            self._fault_watcher.stop()
        _stop_all(
            list(self._workers.values()),
            self.stop_timeout if timeout is None else timeout,
        )
        # Keep exit cleanup available if a signal interrupts starting the stop
        # threads or waiting for them.
        with _RUNNING_LOCK:
            _RUNNING_SUPERVISORS.discard(self)

    def _terminate(self) -> None:
        if self._fault_watcher is not None:
            # Without joining its thread: this runs while the interpreter exits.
            self._fault_watcher.stop(timeout=0)
        for worker in self._workers.values():
            worker.terminate(self.stop_timeout)


_RUNNING_SUPERVISORS: "set[WorkerSupervisor]" = set()
_RUNNING_LOCK = threading.Lock()
_EXIT_HOOK_REGISTERED = False


def _register_exit_hook() -> None:
    """
    Terminate the workers of every supervisor still running when the interpreter
    exits.

    Without it, exit would wait forever: ThreadPoolExecutor's exit hook joins a
    sender blocked on a frozen worker, and multiprocessing's joins the non-daemon
    workers, which only exit once asked to or once their pipe closes. threading's
    exit hooks run before both: before the interpreter joins its threads, and in
    reverse order, so after the ThreadPoolExecutor hook registered on import.
    """
    global _EXIT_HOOK_REGISTERED
    with _RUNNING_LOCK:
        if _EXIT_HOOK_REGISTERED:
            return
        # threading._register_atexit is private CPython API (3.9+). Its hooks run
        # inside threading._shutdown, before it joins the non-daemon threads,
        # ThreadPoolExecutor's senders among them. A plain atexit hook only runs
        # after that join: with a send blocked on a frozen worker, exit would hang
        # before ever reaching it. The fallback still covers idle workers, so it
        # is kept, but it is not silent.
        register = getattr(threading, "_register_atexit", None)
        if register is None:
            _logger.warning(
                "threading._register_atexit is not available: workers are stopped "
                "from atexit, and exit may hang while a send to a frozen worker "
                "is blocked"
            )
            register = atexit.register
        register(_terminate_running_supervisors)
        _EXIT_HOOK_REGISTERED = True


def _terminate_running_supervisors() -> None:
    # No thread is started from here: Python 3.12 refuses them at exit.
    with _RUNNING_LOCK:
        supervisors = list(_RUNNING_SUPERVISORS)
        _RUNNING_SUPERVISORS.clear()
    for supervisor in supervisors:
        supervisor._terminate()


def _stop_all(workers: List[SupervisedWorker], timeout: float) -> None:
    threads = [
        threading.Thread(
            target=worker.stop,
            args=(timeout,),
            name=f"cogito-stop-supervisor-{worker.spec.name}",
        )
        for worker in workers
    ]
    started = []
    for worker, thread in zip(workers, threads):
        try:
            thread.start()
        except RuntimeError:
            # E.g. no threads left: stop this one here, the hard way, rather than
            # leave it running.
            worker.terminate(timeout)
        else:
            started.append(thread)
    for thread in started:
        thread.join()
