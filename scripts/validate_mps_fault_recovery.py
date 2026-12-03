"""
Check on a real GPU that, under CUDA MPS, a fatal fault in one predictor is
recovered by restarting every worker on that GPU.

Run it on a host with an NVIDIA GPU (Volta or newer), CUDA and torch installed,
from a checkout with cogito installed (pip install -e ".[gpu]"), with the MPS
control daemon running:

    nvidia-cuda-mps-control -d
    python scripts/validate_mps_fault_recovery.py
    echo quit | nvidia-cuda-mps-control

It places two predictors sharing the first GPU it may use (gpus 0.5, gpu_memory
0.4, gpu_compute 50) through the gateway's own build_worker_specs, starts their
workers with WorkerSupervisor and checks the points below. CUDA_VISIBLE_DEVICES
is kept: set it to choose the GPU the fault is injected on, since every MPS
client on that GPU is affected.

- MPS: both workers are clients of the same live MPS server, on the same GPU,
  with their memory cap and compute share set.
- fault: once sibling's long request has started on the GPU, faulty launches a
  kernel that writes to address 0, a real illegal memory access
  (cudaErrorIllegalAddress, a fatal CUDA error). Its request fails with a GPUFaultError, and sibling's
  request in flight fails too instead of hanging.
- recovery: both workers are restarted (new processes), the supervisor reports
  not ready meanwhile and ready again afterwards, the fault is counted once on
  the GPU, and both predictors serve again. Whichever signal reports the fault
  first (the CUDA error, the worker's exit or the NVML Xid event) is fine: the
  report shows which one it was.

It prints a JSON report and exits 1 if any check fails.
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import validate_mig_isolation as mig

# This file is also the module of the probe predictor the workers load.
PROBE = f"{os.path.splitext(os.path.basename(__file__))[0]}:Probe"
SHARE = {"gpus": 0.5, "gpu_memory": 0.4, "gpu_compute": 50}
# How long sibling's request keeps the GPU busy, and when faulty faults in it.
BUSY_SECONDS = 30
FAULT_AFTER = 5
# How long both workers have to come back after the fault.
RESTART_TIMEOUT = 180
# A file sibling's worker writes once its busy request is running on the GPU.
BUSY_MARKER_ENV = "VALIDATE_MPS_BUSY_MARKER"
BUSY_START_TIMEOUT = 60


class Probe(mig.Probe):
    def predict(self, action: str):
        if action != "busy":
            return super().predict(action)
        import torch

        a = torch.ones(2048, 2048, device="cuda")
        iterations = 0
        deadline = time.monotonic() + BUSY_SECONDS
        while time.monotonic() < deadline:
            a @ a
            torch.cuda.synchronize()
            iterations += 1
            if iterations == 1:
                with open(os.environ[BUSY_MARKER_ENV], "w") as marker:
                    marker.write(str(os.getpid()))
        return {"pid": os.getpid(), "iterations": iterations}


def _config():
    from cogito.core.config.v2 import CogitoConfig

    return SimpleNamespace(
        cogito=CogitoConfig(
            server={
                "name": "MPS fault recovery",
                "description": "validate_mps_fault_recovery.py",
                "fastapi": {"host": "127.0.0.1", "port": 8000},
            },
            predictors=[
                {"name": name, "class": PROBE, "resources": dict(SHARE)}
                for name in ("faulty", "sibling")
            ],
        )
    )


class _Readiness(threading.Thread):
    """Samples WorkerSupervisor.is_ready() until stopped, keeping its changes."""

    def __init__(self, supervisor):
        super().__init__(daemon=True)
        self.supervisor = supervisor
        self.changes = []
        self.done = threading.Event()

    def run(self):
        last = None
        while not self.done.is_set():
            ready = self.supervisor.is_ready()
            if ready != last:
                self.changes.append(ready)
                last = ready
            time.sleep(0.05)


def _mps_control(command):
    return subprocess.run(
        ["nvidia-cuda-mps-control"],
        input=f"{command}\n",
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.split()


def _mps_clients():
    """The client PIDs of every live MPS server, by server PID."""
    try:
        return {
            int(server): [int(pid) for pid in _mps_control(f"get_client_list {server}")]
            for server in _mps_control("get_server_list")
        }
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return {"error": f"{type(error).__name__}: {error}"}


def _wait_for_file(path, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if os.path.exists(path):
            return True
        time.sleep(0.1)
    return False


def _wait_recovered(supervisor, old_pids):
    """Whether every worker runs on a new process and the supervisor is ready."""
    deadline = time.monotonic() + RESTART_TIMEOUT
    while time.monotonic() < deadline:
        pids = {name: supervisor[name].pid for name in old_pids}
        if supervisor.is_ready() and all(
            pids[name] is not None and pids[name] != old_pids[name] for name in old_pids
        ):
            return True
        time.sleep(1)
    return False


def check_recovery(inventory):
    import cogito.core.worker as worker_module
    from cogito.core.gateway import build_worker_specs
    from cogito.core.worker import WorkerSupervisor

    counted = []
    count_gpu_fault = worker_module._count_gpu_fault

    def record(devices, source):
        counted.append({"devices": list(devices), "source": source})
        count_gpu_fault(devices, source)

    # What the coordinator adds to the gpu_faults counter of /metrics.
    worker_module._count_gpu_fault = record

    config = _config()
    specs = {spec.name: spec for spec in build_worker_specs(config, inventory)}
    supervisor = WorkerSupervisor(list(specs.values()))
    readiness = _Readiness(supervisor)
    try:
        supervisor.start()
        faulty, sibling = supervisor["faulty"], supervisor["sibling"]
        served_by_mps = {name: supervisor[name].mps for name in specs}
        env = {name: mig._predict(supervisor[name], "env") for name in specs}
        old_pids = {name: supervisor[name].pid for name in specs}
        before = {name: mig._predict(supervisor[name], "check") for name in specs}
        # Both workers have a CUDA context by now: they must be clients of the
        # same live MPS server, not just see its control pipe.
        mps_clients = _mps_clients()

        readiness.start()
        busy = {}
        busy_thread = threading.Thread(
            target=lambda: busy.update(
                result=mig._predict(sibling, "busy"), ended=time.monotonic()
            ),
            daemon=True,
        )
        busy_thread.start()
        # Only fault once sibling's request is known to run on the GPU.
        busy_started = _wait_for_file(os.environ[BUSY_MARKER_ENV], BUSY_START_TIMEOUT)
        time.sleep(FAULT_AFTER)
        fault_at = time.monotonic()
        fault = mig._predict(faulty, "fault")
        # Read at once as well: a sample every 50 ms could miss a short window.
        ready_after_fault = supervisor.is_ready()
        busy_thread.join(BUSY_SECONDS + 60)
        busy_result = busy.get("result", {"error": "hung", "message": ""})
        # Before the end of the request it would have run without the fault.
        busy_seconds = busy["ended"] - fault_at if "ended" in busy else None

        recovered = _wait_recovered(supervisor, old_pids)
        after = {name: mig._predict(supervisor[name], "check") for name in specs}
        state = {
            name: {
                "old_pid": old_pids[name],
                "pid": supervisor[name].pid,
                "restarts": supervisor[name].restarts,
                "available": supervisor[name].is_available(),
            }
            for name in specs
        }
    finally:
        readiness.done.set()
        if readiness.ident is not None:
            # Its last sample must be in before the changes are read.
            readiness.join()
        supervisor.stop()
        worker_module._count_gpu_fault = count_gpu_fault

    device = specs["faulty"].cuda_visible_devices
    checks = {
        "both workers served by CUDA MPS": all(served_by_mps.values()),
        "both workers are clients of the same live MPS server": any(
            isinstance(clients, list)
            and all(old_pids[name] in clients for name in specs)
            for clients in mps_clients.values()
        ),
        "both workers on the same GPU": (
            device is not None and specs["sibling"].cuda_visible_devices == device
        ),
        "memory cap and compute share set": all(
            "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT" in env[name].get("mps_variables", [])
            and "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"
            in env[name].get("mps_variables", [])
            for name in specs
        ),
        "both serve before the fault": all(mig._ok(before[name]) for name in specs),
        "the fault fails faulty's request as a GPU fault": (
            fault.get("error") == "GPUFaultError"
        ),
        "sibling's request in flight fails instead of hanging": (
            busy_started
            # The fault's error, or the one of a worker already restarting for it.
            and busy_result.get("error") in ("GPUFaultError", "WorkerUnavailableError")
            and busy_seconds is not None
            # It ended after the fault, and well before it would have without it.
            and 0 < busy_seconds < BUSY_SECONDS - FAULT_AFTER
        ),
        "both workers restarted on new processes": recovered
        and all(
            state[name]["pid"] not in (None, state[name]["old_pid"])
            and state[name]["available"]
            for name in specs
        ),
        "not ready during the restart, ready afterwards": (
            readiness.changes[:1] == [True]
            and (False in readiness.changes or ready_after_fault is False)
            and readiness.changes[-1] is True
        ),
        "the fault is counted once, on the GPU": [c["devices"] for c in counted]
        == [[device]],
        "both serve again after the restart": all(
            mig._ok(after[name]) for name in specs
        ),
    }
    return {
        "requests": {name: dict(SHARE) for name in specs},
        "pinned": {name: spec.cuda_visible_devices for name, spec in specs.items()},
        "env": env,
        "mps_clients": mps_clients,
        "results": {
            "before": before,
            "fault": fault,
            "sibling_in_flight_started": busy_started,
            "sibling_in_flight": busy_result,
            "sibling_in_flight_seconds_after_fault": busy_seconds,
            "after": after,
        },
        "workers": state,
        "readiness_changes": readiness.changes,
        "ready_right_after_fault": ready_after_fault,
        "gpu_faults_counted": counted,
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.parse_args()

    from cogito.gpu import gpu_inventory, mps_running

    # GPUs numbered as nvidia-smi does. CUDA_VISIBLE_DEVICES is kept: the fault
    # is only injected on a GPU the operator left visible.
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    # Inherited by the workers, which are spawned from this process.
    os.environ[BUSY_MARKER_ENV] = os.path.join(tempfile.mkdtemp(), "busy")
    inventory = gpu_inventory()
    report = {
        "host": mig._host(),
        "inventory": {
            "devices": [
                {"index": d.index, "name": d.name, "mig_mode": d.mig_mode}
                for d in inventory.devices
            ],
        },
    }
    shareable = [d for d in inventory.devices if not d.mig_mode]
    if not shareable or not mps_running():
        report["checks"] = {
            "a GPU out of MIG mode": bool(shareable),
            "CUDA MPS daemon running": mps_running(),
        }
    else:
        report["recovery"] = check_recovery(inventory)
        report["checks"] = report["recovery"]["checks"]
    print(json.dumps(report, indent=2))

    failed = [name for name, passed in report["checks"].items() if not passed]
    for name in failed:
        print(f"FAIL {name}", file=sys.stderr)
    print("PASS" if not failed else "FAIL", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
