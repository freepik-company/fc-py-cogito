"""
Benchmark 2-3 predictors sharing one GPU against each of them alone on it.

Run it on a host with an NVIDIA GPU, CUDA, torch and torchvision installed, from a
checkout with cogito installed (pip install -e ".[gpu]"):

    python scripts/benchmark_gpu_sharing.py > no-mps.json   # without CUDA MPS
    nvidia-cuda-mps-control -d                              # start the MPS daemon
    python scripts/benchmark_gpu_sharing.py > mps.json      # with CUDA MPS
    echo quit | nvidia-cuda-mps-control                     # stop it
    python scripts/benchmark_gpu_sharing.py --table no-mps.json mps.json

Every scenario starts `cogito-cli run` with a config v2 of its own and drives the
predictors' HTTP routes at the same time, from this host, at a fixed concurrency.
The predictors are torchvision models (resnet50, vit_b_16, convnext_tiny) in
fp16 with random weights: latency and memory do not depend on the weights'
values, and nothing is downloaded. Each request generates its input batch on the
GPU, so the JSON body stays small.

Scenarios, on a single GPU (--device):

- dedicated-<model>: one predictor alone, with the whole GPU (gpus: 1, no caps).
  The baseline: the same hardware, batch and concurrency, without neighbours.
- shared-2: resnet50 and vit_b_16, gpus 0.5, gpu_memory 0.4, gpu_compute 50.
- shared-3: the three models, gpus 0.33, gpu_memory 0.3, gpu_compute 33.
- overshoot: shared-3 while one request makes resnet50 allocate beyond its cap.
  It must get a 500 naming the predictor and its cap, the other predictors must
  keep answering, and resnet50 must serve again afterwards on the same worker.

The scenarios run --repeats times, interleaved, and the report takes the medians.
GPU memory is sampled with nvidia-smi during the load and reported as the maximum
observed. A worker's own row needs nvidia-smi to list its PID as cogito sees it:
under MPS some drivers list no PIDs, and in a container nvidia-smi lists host PIDs
or none, so the per-process memory is then N/A. The device-wide maximum and each
worker's own PyTorch peak (reserved memory) are reported in every case. Without MPS gpu_compute is not enforced.

A scenario that fails to run (the server or a worker dying) is recorded and the
others go on. It prints a JSON report and exits 1 if a scenario fails to run, a
request fails outside the induced OOM, a worker restarts, or an overshoot check
fails.
"""

import argparse
import csv
import io
import json
import os
import platform
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

from pydantic import BaseModel

MB = 1024 * 1024
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODULE = os.path.splitext(os.path.basename(__file__))[0]

# name: (predictor class in this module, torchvision constructor, batch size)
MODELS = {
    "resnet50": ("Resnet50", "resnet50", 64),
    "vit_b_16": ("VitB16", "vit_b_16", 32),
    "convnext_tiny": ("ConvnextTiny", "convnext_tiny", 64),
}
DEDICATED = {"gpus": 1}
HALF = {"gpus": 0.5, "gpu_memory": 0.4, "gpu_compute": 50}
THIRD = {"gpus": 0.33, "gpu_memory": 0.3, "gpu_compute": 33}
SCENARIOS = {
    **{f"dedicated-{name}": {name: DEDICATED} for name in MODELS},
    "shared-2": {"resnet50": HALF, "vit_b_16": HALF},
    "shared-3": {name: THIRD for name in MODELS},
}
OVERSHOOT_TARGET = "resnet50"
# How far beyond its cap the overshooting request allocates.
OVERSHOOT_EXTRA_MB = 512


class VisionResult(BaseModel):
    top1: int
    # This worker's PyTorch peak of reserved GPU memory since it started.
    peak_reserved_mb: int
    mps_active_thread_percentage: str


class _Vision:
    constructor = ""
    batch = 1

    def setup(self):
        import torch
        import torchvision

        model = getattr(torchvision.models, self.constructor)(weights=None)
        self.model = model.half().eval().cuda()
        with torch.inference_mode():
            self.model(self._batch(0))
        torch.cuda.synchronize()

    def _batch(self, seed):
        import torch

        generator = torch.Generator(device="cuda").manual_seed(seed)
        return torch.randn(
            self.batch,
            3,
            224,
            224,
            generator=generator,
            device="cuda",
            dtype=torch.float16,
        )

    def predict(self, seed: int = 0, extra_mb: int = 0) -> VisionResult:
        import torch

        # extra_mb > 0 holds that much more memory during the inference: the
        # overshoot scenario uses it to go beyond the predictor's cap.
        block = None
        if extra_mb:
            block = torch.empty(extra_mb * MB, dtype=torch.uint8, device="cuda")
        try:
            with torch.inference_mode():
                logits = self.model(self._batch(seed))
            top1 = int(logits[0].argmax())
        finally:
            del block
        return VisionResult(
            top1=top1,
            peak_reserved_mb=torch.cuda.max_memory_reserved() // MB,
            mps_active_thread_percentage=os.environ.get(
                "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", ""
            ),
        )


class Resnet50(_Vision):
    constructor, batch = "resnet50", MODELS["resnet50"][2]


class VitB16(_Vision):
    constructor, batch = "vit_b_16", MODELS["vit_b_16"][2]


class ConvnextTiny(_Vision):
    constructor, batch = "convnext_tiny", MODELS["convnext_tiny"][2]


def route_path(name):
    return f"/v1/{name}"


def build_config(predictors, threads, port, readiness_file):
    """The cogito.yaml (config v2) of a scenario: {name: resources}."""
    return {
        "config_version": 2,
        "cogito": {
            "predictors": [
                {
                    "name": name,
                    "class": f"{MODULE}:{MODELS[name][0]}",
                    "route": {
                        "name": name,
                        "description": f"{name} inference",
                        "path": route_path(name),
                        "tags": [name],
                    },
                    "threads": threads,
                    "resources": dict(resources),
                }
                for name, resources in predictors.items()
            ],
            "server": {
                "name": "GPU sharing benchmark",
                "description": "Predictors sharing one GPU",
                "version": "0.1.0",
                "threads": 1,
                "cache_dir": "/tmp",
                "readiness_file": readiness_file,
                "return_input_on_response": False,
                "return_traceback_on_response": False,
                "fastapi": {
                    "host": "127.0.0.1",
                    "port": port,
                    "access_log": False,
                    "debug": False,
                },
            },
        },
    }


def percentile(values, q):
    """The q-th percentile (0-100) of values, linearly interpolated; None if empty."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(latencies_ms, errors, oom, duration):
    """The metrics of one predictor in one run, from its successful latencies."""

    def rounded(value):
        return None if value is None else round(value, 1)

    return {
        "requests": len(latencies_ms) + errors,
        "errors": errors,
        "oom": oom,
        "p50_ms": rounded(percentile(latencies_ms, 50)),
        "p95_ms": rounded(percentile(latencies_ms, 95)),
        "p99_ms": rounded(percentile(latencies_ms, 99)),
        "rps": round(len(latencies_ms) / duration, 2) if duration else None,
    }


def _median(values):
    values = [value for value in values if value is not None]
    return round(statistics.median(values), 2) if values else None


def _max(values):
    values = [value for value in values if value is not None]
    return max(values) if values else None


def aggregate(runs):
    """
    The runs of one scenario, merged per predictor: medians of the latency and
    throughput, totals of the errors, maxima of the memory, any restart.
    """
    merged = {}
    for name in runs[0]["predictors"]:
        metrics = [run["predictors"][name] for run in runs]
        merged[name] = {
            "runs": len(metrics),
            "requests": sum(m["requests"] for m in metrics),
            "errors": sum(m["errors"] for m in metrics),
            "warmup_errors": sum(m.get("warmup_errors", 0) for m in metrics),
            "oom": sum(m["oom"] for m in metrics),
            "restarted": any(m["restarted"] for m in metrics),
            **{
                key: _median([m[key] for m in metrics])
                for key in ("p50_ms", "p95_ms", "p99_ms", "rps")
            },
            "vram_max_observed_mb": _max([m["vram_max_observed_mb"] for m in metrics]),
            "torch_peak_reserved_mb": _max(
                [m["torch_peak_reserved_mb"] for m in metrics]
            ),
            "cap_mb": metrics[0]["cap_mb"],
            "gpu_compute": metrics[0]["gpu_compute"],
        }
    return {
        "predictors": merged,
        "device_vram_max_observed_mb": _max(
            [run["device_vram_max_observed_mb"] for run in runs]
        ),
    }


def ratio(value, baseline):
    if value is None or not baseline:
        return None
    return round(value / baseline, 2)


def compare(scenarios):
    """Each shared predictor's p50 latency and throughput over its dedicated run."""
    comparison = {}
    for scenario, result in scenarios.items():
        if not scenario.startswith("shared"):
            continue
        for name, metrics in result["predictors"].items():
            dedicated = scenarios.get(f"dedicated-{name}")
            if dedicated is None:
                continue
            baseline = dedicated["predictors"][name]
            comparison.setdefault(scenario, {})[name] = {
                "p50_ratio": ratio(metrics["p50_ms"], baseline["p50_ms"]),
                "rps_ratio": ratio(metrics["rps"], baseline["rps"]),
            }
    return comparison


def overshoot_checks(target, cap_mb, response, siblings, after, restarted):
    """
    The checks of the overshoot scenario. response and after are (status, body) of
    the overshooting request and of a normal request sent to target afterwards;
    siblings the summarized metrics of the other predictors during it.
    """
    status, body = response
    detail = body.get("detail", "") if isinstance(body, dict) else ""
    return {
        "overshooting request is a 500": status == 500,
        "its detail names the predictor and its cap": (
            f"Predictor {target} ran out of GPU memory" in detail
            and f"cap: {cap_mb}MB per device" in detail
        ),
        "siblings answer every request": all(
            metrics["requests"] > 0 and metrics["errors"] == 0
            for metrics in siblings.values()
        ),
        "the predictor serves again afterwards": after[0] == 200,
        "no worker restarted": not restarted,
    }


def _fmt(value, suffix=""):
    return "N/A" if value is None else f"{value}{suffix}"


def _limits(metrics, mps):
    if metrics["cap_mb"] is None:
        return "whole GPU"
    compute = (
        f"{metrics['gpu_compute']}% compute" if mps else "compute not enforced (no MPS)"
    )
    kind = "hard" if mps else "PyTorch-only"
    return f"{metrics['cap_mb']} MB ({kind}), {compute}"


def render_table(reports):
    """A markdown table per report (one per MPS mode)."""
    lines = []
    for report in reports:
        mps = report["mps"]
        lines += [
            f"### {'With CUDA MPS' if mps else 'Without CUDA MPS (degraded mode)'}",
            "",
            f"{report['gpu']['name']}, {report['repeats']} interleaved runs of "
            f"{report['duration']} s per scenario (medians), {report['concurrency']} "
            f"concurrent requests and {report['threads']} threads per predictor.",
            "",
            "| Scenario | Predictor | Limits | Requests | Errors | p50 ms | p95 ms "
            "| p99 ms | req/s | p50 vs dedicated | req/s vs dedicated "
            "| Max observed VRAM (process) | PyTorch peak reserved | Restarted |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        comparison = compare(report["scenarios"])
        for scenario, result in report["scenarios"].items():
            for name, m in result["predictors"].items():
                versus = comparison.get(scenario, {}).get(name, {})
                lines.append(
                    f"| {scenario} | {name} | {_limits(m, mps)} | {m['requests']} "
                    f"| {m['errors']} | {_fmt(m['p50_ms'])} | {_fmt(m['p95_ms'])} "
                    f"| {_fmt(m['p99_ms'])} | {_fmt(m['rps'])} "
                    f"| {_fmt(versus.get('p50_ratio'), 'x') if versus else '-'} "
                    f"| {_fmt(versus.get('rps_ratio'), 'x') if versus else '-'} "
                    f"| {_fmt(m['vram_max_observed_mb'], ' MB')} "
                    f"| {_fmt(m['torch_peak_reserved_mb'], ' MB')} "
                    f"| {'yes' if m['restarted'] else 'no'} |"
                )
        lines += ["", "Max observed device VRAM per scenario:", ""]
        for scenario, result in report["scenarios"].items():
            lines.append(
                f"- {scenario}: {_fmt(result['device_vram_max_observed_mb'], ' MB')}"
            )
        overshoot = report.get("overshoot")
        if overshoot:
            lines += ["", f"Induced OOM ({overshoot['target']} beyond its cap):", ""]
            lines += [
                f"- {'✅' if passed else '❌'} {check}"
                for check, passed in overshoot["checks"].items()
            ]
            lines.append(f"- detail: `{overshoot['response']['detail']}`")
        if report.get("errors"):
            lines += ["", "Runs that failed:", ""]
            lines += [f"- ❌ {error}" for error in report["errors"]]
        lines.append("")
    return "\n".join(lines)


# --- Running on the GPU host ------------------------------------------------


def _request(port, method, path, body=None, timeout=300):
    """(status, parsed body) of an HTTP request to the local server."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as error:
        try:
            return error.code, json.loads(error.read() or b"{}")
        except Exception:
            return error.code, {}
    except Exception as error:
        # URLError, OSError, http.client.HTTPException (IncompleteRead...), a body
        # that is not JSON: the request failed, and the client must go on.
        return None, {"detail": f"{type(error).__name__}: {error}"}


class Server:
    """cogito-cli run of a scenario's config, in its own process group."""

    def __init__(self, predictors, threads, port, device):
        self.port = port
        self.directory = tempfile.mkdtemp(prefix="cogito-bench-")
        config = build_config(
            predictors,
            threads,
            port,
            os.path.join(self.directory, "readiness.lock"),
        )
        import yaml

        self.config_path = os.path.join(self.directory, "cogito.yaml")
        with open(self.config_path, "w") as file:
            yaml.safe_dump(config, file, sort_keys=False)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [SCRIPT_DIR] + [p for p in [env.get("PYTHONPATH")] if p]
        )
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = device
        self.log = open(os.path.join(self.directory, "server.log"), "w")
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "from cogito.cli import main; main()",
                "-c",
                self.config_path,
                "run",
            ],
            env=env,
            cwd=self.directory,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def wait_ready(self, timeout=900):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                break
            status, _ = _request(self.port, "GET", "/health-check", timeout=10)
            if status == 200:
                return
            time.sleep(2)
        self.stop()
        with open(os.path.join(self.directory, "server.log")) as file:
            tail = file.read()[-3000:]
        raise RuntimeError(f"cogito did not become ready:\n{tail}")

    def resources(self):
        return _request(self.port, "GET", "/resources", timeout=30)[1]

    def stop(self, timeout=120):
        """
        Stop the server and every worker in its process group, and wait until the
        whole group is gone: the next scenario must not share the GPU, or its
        port, with workers still releasing theirs.
        """
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        if not _wait_group_gone(self.process, timeout):
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            _wait_group_gone(self.process, timeout)
        self.log.close()


def _wait_group_gone(process, timeout):
    """Whether the process group led by process ended within timeout seconds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        process.poll()
        try:
            os.killpg(process.pid, 0)
        except (ProcessLookupError, PermissionError):
            # PermissionError: macOS answers EPERM for a group left with zombies
            # only, which no longer hold the GPU.
            return True
        time.sleep(0.2)
    return False


class VramSampler(threading.Thread):
    """Maximum GPU memory nvidia-smi reports per PID and for the device."""

    def __init__(self, device, interval=0.5):
        super().__init__(daemon=True)
        self.device, self.interval = device, interval
        self.per_pid, self.device_max = {}, None
        self._halt = threading.Event()

    def _query(self, *args):
        output = subprocess.run(
            [
                "nvidia-smi",
                f"--id={self.device}",
                *args,
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
        return list(csv.reader(io.StringIO(output), skipinitialspace=True))

    def run(self):
        while not self._halt.is_set():
            try:
                for pid, used in self._query("--query-compute-apps=pid,used_memory"):
                    if used.strip().isdigit():
                        pid = int(pid)
                        self.per_pid[pid] = max(self.per_pid.get(pid, 0), int(used))
                [[used]] = self._query("--query-gpu=memory.used")
                self.device_max = max(self.device_max or 0, int(used))
            except (subprocess.SubprocessError, ValueError):
                pass
            self._halt.wait(self.interval)

    def stop(self):
        self._halt.set()
        self.join()


def _load(port, names, concurrency, duration, on_response=None):
    """
    Drive every predictor at once for duration seconds; per predictor, its
    successful latencies, error count, OOM count and highest PyTorch peak, of
    the requests that finished within those seconds.
    """
    results = {
        name: {"latencies": [], "errors": 0, "oom": 0, "peak": None} for name in names
    }
    lock = threading.Lock()
    deadline = time.monotonic() + duration
    stop = threading.Event()

    def client(name, index):
        seed = index
        while time.monotonic() < deadline and not stop.is_set():
            start = time.perf_counter()
            status, body = _request(port, "POST", route_path(name), {"seed": seed})
            latency = (time.perf_counter() - start) * 1000
            seed += concurrency
            late = time.monotonic() > deadline
            with lock:
                entry = results[name]
                try:
                    peak = body["result"]["peak_reserved_mb"] if status == 200 else None
                except (KeyError, TypeError):
                    # A 200 whose body is not the predictor's result.
                    status = None
                if status == 200:
                    # A success that ends after the deadline is left out of the
                    # latency and throughput, measured over exactly duration
                    # seconds; its memory peak, and any late failure, still count.
                    if not late:
                        entry["latencies"].append(latency)
                    if peak is not None:
                        entry["peak"] = max(entry["peak"] or 0, peak)
                else:
                    entry["errors"] += 1
                    detail = body.get("detail", "") if isinstance(body, dict) else ""
                    if "ran out of GPU memory" in str(detail):
                        entry["oom"] += 1

    threads = [
        threading.Thread(target=client, args=(name, index))
        for name in names
        for index in range(concurrency)
    ]
    for thread in threads:
        thread.start()
    try:
        if on_response is not None:
            on_response()
    except BaseException:
        # Stop the clients now rather than at the deadline.
        stop.set()
        raise
    finally:
        for thread in threads:
            thread.join()
    return results


def _workers(resources, names):
    """
    Each predictor's worker PID, memory cap and compute share from a /resources
    payload; None for what the payload does not hold (a server or a worker that
    died, an error response).
    """
    listed = resources.get("predictors") if isinstance(resources, dict) else None
    workers = {}
    for name in names:
        predictor = (listed or {}).get(name) or {}
        usage = predictor.get("usage") or {}
        allocation = predictor.get("allocation") or {}
        limit = allocation.get("gpu_memory_limit")
        workers[name] = {
            "pid": usage.get("pid"),
            "cap_mb": None if limit is None else limit // MB,
            "gpu_compute": allocation.get("gpu_compute"),
        }
    return workers


def _restarted(before, after):
    """A worker whose PID changed, or can no longer be read, counts as restarted."""
    return after["pid"] is None or before["pid"] != after["pid"]


def run_scenario(predictors, args, overshoot=False):
    # The overshooting request needs a free thread of its predictor's worker
    # while the load keeps the others busy.
    threads = args.threads + 1 if overshoot else args.threads
    server = Server(predictors, threads, args.port, args.device)
    names = list(predictors)
    sampler = None
    try:
        server.wait_ready()
        before = _workers(server.resources(), names)
        unread = [
            name
            for name in names
            if before[name]["pid"] is None
            or (
                overshoot
                and name == OVERSHOOT_TARGET
                and before[name]["cap_mb"] is None
            )
        ]
        if unread:
            raise RuntimeError(
                f"/resources does not report the worker (or its cap) of {unread}"
            )
        # Its latencies are discarded, its errors are not.
        warmup = _load(args.port, names, args.concurrency, args.warmup)

        sampler = VramSampler(args.device)
        sampler.start()
        induced = {}

        def overshoot_request():
            # Halfway through the load, with every sibling busy.
            time.sleep(args.duration / 2)
            cap_mb = before[OVERSHOOT_TARGET]["cap_mb"]
            induced["response"] = _request(
                args.port,
                "POST",
                route_path(OVERSHOOT_TARGET),
                {"seed": 0, "extra_mb": cap_mb + OVERSHOOT_EXTRA_MB},
            )

        loaded = _load(
            args.port,
            names,
            args.concurrency,
            args.duration,
            on_response=overshoot_request if overshoot else None,
        )
        sampler.stop()
        after_request = None
        if overshoot:
            after_request = _request(
                args.port, "POST", route_path(OVERSHOOT_TARGET), {"seed": 1}
            )
        after = _workers(server.resources(), names)
    finally:
        if sampler is not None and sampler.is_alive():
            sampler.stop()
        server.stop()

    result = {"predictors": {}, "device_vram_max_observed_mb": sampler.device_max}
    for name in names:
        data = loaded[name]
        result["predictors"][name] = {
            **summarize(data["latencies"], data["errors"], data["oom"], args.duration),
            "warmup_errors": warmup[name]["errors"],
            "restarted": _restarted(before[name], after[name]),
            "vram_max_observed_mb": sampler.per_pid.get(before[name]["pid"]),
            "torch_peak_reserved_mb": data["peak"],
            "cap_mb": before[name]["cap_mb"],
            "gpu_compute": (
                None
                if before[name]["gpu_compute"] is None
                else round(before[name]["gpu_compute"] * 100)
            ),
        }
    if overshoot:
        status, body = induced["response"]
        siblings = {
            name: metrics
            for name, metrics in result["predictors"].items()
            if name != OVERSHOOT_TARGET
        }
        result = {
            "target": OVERSHOOT_TARGET,
            "cap_mb": before[OVERSHOOT_TARGET]["cap_mb"],
            "response": {"status": status, "detail": body.get("detail")},
            "after": {"status": after_request[0]},
            "run": result,
            "checks": overshoot_checks(
                OVERSHOOT_TARGET,
                before[OVERSHOOT_TARGET]["cap_mb"],
                (status, body),
                siblings,
                after_request,
                any(_restarted(before[n], after[n]) for n in names),
            ),
        }
    return result


def _gpu(device):
    from importlib.metadata import version

    output = subprocess.run(
        [
            "nvidia-smi",
            f"--id={device}",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    [[name, memory, driver]] = csv.reader(io.StringIO(output), skipinitialspace=True)
    return {
        "name": name,
        "memory": memory,
        "driver": driver,
        "torch": version("torch"),
        "torchvision": version("torchvision"),
    }


def attempt(report, label, run):
    """
    run() or, if it raises, None with the error recorded in report["errors"]: one
    scenario that fails (a worker or the server dying) must not discard the
    results of the others.
    """
    try:
        return run()
    except Exception as error:
        message = f"{label}: {type(error).__name__}: {error}"
        print(f"ERROR {message}", file=sys.stderr)
        report.setdefault("errors", []).append(message)
        return None


def failures(report):
    """Every check the report fails, as text."""
    failed = list(report.get("errors", []))
    runs = list(report["scenarios"].items())
    overshoot = report.get("overshoot") or {}
    if "run" in overshoot:
        # The overshooting request is not in these counters: every error in
        # them, the target's included, is a failure.
        runs.append(("overshoot", overshoot["run"]))
    for scenario, result in runs:
        for name, metrics in result["predictors"].items():
            if metrics["errors"]:
                failed.append(f"{scenario}/{name}: {metrics['errors']} failed requests")
            if metrics.get("warmup_errors"):
                failed.append(
                    f"{scenario}/{name}: {metrics['warmup_errors']} failed warm-up "
                    "requests"
                )
            if metrics["restarted"]:
                failed.append(f"{scenario}/{name}: worker restarted")
    for check, passed in (report.get("overshoot") or {}).get("checks", {}).items():
        if not passed:
            failed.append(f"overshoot: {check}")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--device", default="0", help="the GPU, as nvidia-smi names it")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--duration", type=int, default=30, help="seconds measured")
    parser.add_argument("--warmup", type=int, default=10, help="seconds discarded")
    parser.add_argument("--concurrency", type=int, default=2, help="per predictor")
    parser.add_argument("--threads", type=int, default=2, help="per predictor")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--table",
        nargs="+",
        metavar="REPORT",
        help="render the markdown table of these JSON reports and exit",
    )
    args = parser.parse_args()

    if args.table:
        reports = []
        for path in args.table:
            with open(path) as file:
                reports.append(json.load(file))
        print(render_table(reports))
        return 0

    from cogito.gpu import mps_running

    report = {
        "python": platform.python_version(),
        "gpu": _gpu(args.device),
        "mps": mps_running(),
        "repeats": args.repeats,
        "duration": args.duration,
        "warmup": args.warmup,
        "concurrency": args.concurrency,
        "threads": args.threads,
        "runs": {scenario: [] for scenario in SCENARIOS},
    }
    # Interleaved: a change in clocks or temperature hits every scenario.
    for repeat in range(args.repeats):
        for scenario, predictors in SCENARIOS.items():
            label = f"run {repeat + 1}/{args.repeats}: {scenario}"
            print(label, file=sys.stderr)
            result = attempt(report, label, lambda: run_scenario(predictors, args))
            if result is not None:
                report["runs"][scenario].append(result)
    print("overshoot", file=sys.stderr)
    report["overshoot"] = attempt(
        report,
        "overshoot",
        lambda: run_scenario(SCENARIOS["shared-3"], args, overshoot=True),
    )
    report["scenarios"] = {
        scenario: aggregate(runs) for scenario, runs in report["runs"].items() if runs
    }
    report["comparison"] = compare(report["scenarios"])
    print(json.dumps(report, indent=2))

    failed = failures(report)
    for line in failed:
        print(f"FAIL {line}", file=sys.stderr)
    print("PASS" if not failed else "FAIL", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
