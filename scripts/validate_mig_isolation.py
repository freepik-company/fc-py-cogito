"""
Check on a real GPU that cogito places predictors on MIG instances and that a fault
in one does not affect the others.

Run it on a host with an NVIDIA GPU that supports MIG (A100, A30, H100), CUDA and
torch installed, from a checkout with cogito installed (pip install -e ".[gpu]"),
once the operator has created at least two MIG GPU instances on the same GPU,
e.g. on an A100-40GB:

    sudo nvidia-smi -i 0 -mig 1
    sudo nvidia-smi mig -i 0 -cgi 1g.5gb,3g.20gb -C
    python scripts/validate_mig_isolation.py

It places two predictors with resources.isolation: mig through the gateway's own
build_worker_specs (faulty on the smallest instance of a GPU, sibling on the next
one of the same GPU), starts their workers with WorkerSupervisor and checks:

- inventory: the MIG instances are listed, in the inventory and on /resources,
  with the instance each predictor is pinned to.
- pinning: each worker runs with CUDA_VISIBLE_DEVICES=MIG-<uuid> of its own
  instance, without CUDA MPS, and torch sees one device of that instance's size.
- isolation: faulty launches a kernel that writes to address 0, a real illegal
  memory access (cudaErrorIllegalAddress, a fatal CUDA error). Its request fails
  with a GPUFaultError, and its worker is restarted and serves again. sibling keeps
  serving throughout, on the same process, never restarted, and the tensor it
  allocated at setup still holds its values.

It prints a JSON report and exits 1 if any check fails.
"""

import argparse
import asyncio
import ctypes
import json
import math
import os
import platform
import subprocess
import sys
import time
from types import SimpleNamespace

# This file is also the module of the probe predictor the workers load.
PROBE = f"{os.path.splitext(os.path.basename(__file__))[0]}:Probe"
MB = 1024 * 1024
# How long the faulty worker has to come back after its fault.
RESTART_TIMEOUT = 180
# The tensor each probe keeps from setup, and its sum.
KEPT_ELEMENTS = 1 << 20
KEPT_SUM = KEPT_ELEMENTS * (KEPT_ELEMENTS - 1) // 2

# A kernel storing to the address it is given: 0 is an illegal memory access.
FAULT_PTX = b"""
.version 7.0
.target sm_80
.address_size 64
.visible .entry fault(.param .u64 address)
{
    .reg .u64 %rd<2>;
    ld.param.u64 %rd1, [address];
    st.global.u32 [%rd1], 1;
    ret;
}
"""


def _cuda_check(result, call):
    if result != 0:
        raise RuntimeError(f"{call} failed with CUresult {result}")


def launch_illegal_access():
    """
    Launch FAULT_PTX on address 0 in the primary context torch uses, and return
    the CUresult of synchronising with it (700 for an illegal address)
    """
    cuda = ctypes.CDLL("libcuda.so.1")
    _cuda_check(cuda.cuInit(0), "cuInit")
    device = ctypes.c_int()
    _cuda_check(cuda.cuDeviceGet(ctypes.byref(device), 0), "cuDeviceGet")
    context = ctypes.c_void_p()
    _cuda_check(
        cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), device),
        "cuDevicePrimaryCtxRetain",
    )
    _cuda_check(cuda.cuCtxSetCurrent(context), "cuCtxSetCurrent")
    module = ctypes.c_void_p()
    _cuda_check(
        cuda.cuModuleLoadData(ctypes.byref(module), FAULT_PTX), "cuModuleLoadData"
    )
    function = ctypes.c_void_p()
    _cuda_check(
        cuda.cuModuleGetFunction(ctypes.byref(function), module, b"fault"),
        "cuModuleGetFunction",
    )
    address = ctypes.c_uint64(0)
    arguments = (ctypes.c_void_p * 1)(
        ctypes.cast(ctypes.byref(address), ctypes.c_void_p)
    )
    _cuda_check(
        cuda.cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, None, arguments, None),
        "cuLaunchKernel",
    )
    return cuda.cuCtxSynchronize()


class Probe:
    def setup(self):
        import torch

        torch.cuda.init()
        self.kept = torch.arange(KEPT_ELEMENTS, dtype=torch.int64, device="cuda")

    def predict(self, action: str):
        import torch

        if action == "env":
            properties = torch.cuda.get_device_properties(0)
            return {
                "pid": os.getpid(),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "mps_variables": sorted(
                    key for key in os.environ if key.startswith("CUDA_MPS_")
                ),
                "device_count": torch.cuda.device_count(),
                "device_name": properties.name,
                "device_memory": properties.total_memory,
            }
        if action == "check":
            a = torch.ones(1024, 1024, device="cuda")
            product = float((a @ a).sum().item())
            return {
                "pid": os.getpid(),
                "kept_sum_ok": int(self.kept.sum().item()) == KEPT_SUM,
                "matmul_ok": product == 1024.0**3,
            }
        if action == "fault":
            result = launch_illegal_access()
            # PyTorch reports the sticky error the way a predictor would see it.
            torch.cuda.synchronize()
            raise RuntimeError(
                f"The illegal memory access was not reported (CUresult {result})"
            )
        raise ValueError(f"Unknown action {action}")


def _predict(worker, action):
    """The result of a prediction, or the name and message of its error."""
    try:
        return asyncio.run(worker.predict({"action": action}, timeout=300))
    except Exception as error:
        return {"error": type(error).__name__, "message": str(error)[:300]}


def floor_size(size: float) -> float:
    """The size of an instance rounded down to 4 decimals, as cogito shows it."""
    return math.floor(size * 10_000) / 10_000


def pick_requests(mig_devices):
    """
    The gpus of faulty and sibling, on the first GPU with two GPU instances: the
    size of its smallest instance for faulty, of the next one for sibling, so each
    lands on its own instance of the same GPU. None when no GPU has two.
    """
    by_gpu = {}
    for mig in mig_devices:
        # Compute instances of one GPU instance share its memory: count it once.
        by_gpu.setdefault(mig.parent_index, {})[mig.gpu_instance_id] = mig
    for index in sorted(by_gpu):
        sizes = sorted(floor_size(mig.size) for mig in by_gpu[index].values())
        if len(sizes) >= 2:
            return {"faulty": sizes[0], "sibling": sizes[1]}
    return None


def _config(requests):
    from cogito.core.config.v2 import CogitoConfig

    return SimpleNamespace(
        cogito=CogitoConfig(
            server={
                "name": "MIG isolation",
                "description": "validate_mig_isolation.py",
                "fastapi": {"host": "127.0.0.1", "port": 8000},
            },
            predictors=[
                {
                    "name": name,
                    "class": PROBE,
                    "resources": {"gpus": gpus, "isolation": "mig"},
                }
                for name, gpus in requests.items()
            ],
        )
    )


def _resources(config, supervisor):
    from cogito.api.handlers import create_resources_handler

    response = asyncio.run(create_resources_handler(config, supervisor)(None))
    return json.loads(response.body)


def _wait_restarted(worker, old_pid):
    deadline = time.monotonic() + RESTART_TIMEOUT
    while time.monotonic() < deadline:
        pid = worker.pid
        if worker.is_available() and pid is not None and pid != old_pid:
            return True
        time.sleep(1)
    return False


def check_isolation(inventory):
    from cogito.core.gateway import build_worker_specs
    from cogito.core.worker import WorkerSupervisor

    requests = pick_requests(inventory.mig_devices)
    config = _config(requests)
    specs = {spec.name: spec for spec in build_worker_specs(config, inventory)}
    instances = {mig.uuid: mig for mig in inventory.mig_devices}
    supervisor = WorkerSupervisor(list(specs.values()))
    supervisor.start()
    try:
        faulty, sibling = supervisor["faulty"], supervisor["sibling"]
        env = {name: _predict(supervisor[name], "env") for name in specs}
        resources = _resources(config, supervisor)
        sibling_pid = sibling.pid
        faulty_pid = faulty.pid
        sibling_before = _predict(sibling, "check")
        fault = _predict(faulty, "fault")
        sibling_after_fault = _predict(sibling, "check")
        faulty_restarted = _wait_restarted(faulty, faulty_pid)
        faulty_after = _predict(faulty, "check")
        sibling_after = _predict(sibling, "check")
        sibling_state = {
            "pid": sibling.pid,
            "restarts": sibling.restarts,
            "available": sibling.is_available(),
        }
        faulty_restarts = faulty.restarts
    finally:
        supervisor.stop()

    pinned = {name: spec.cuda_visible_devices for name, spec in specs.items()}
    on_resources = {
        name: predictor["allocation"]["mig_instance"]
        for name, predictor in resources["predictors"].items()
    }
    listed = [
        mig["uuid"]
        for device in resources["devices"]
        for mig in device.get("mig_instances", [])
    ]

    def sees_its_instance(name):
        mig = instances.get(pinned[name])
        result = env[name]
        return (
            mig is not None
            and result.get("cuda_visible_devices") == mig.uuid
            and result.get("device_count") == 1
            and not result.get("mps_variables")
            # torch reports the instance's memory, not the whole GPU's.
            and abs(result.get("device_memory", 0) - mig.total_memory)
            <= 0.05 * mig.total_memory
        )

    checks = {
        "MIG instances listed on /resources": sorted(listed) == sorted(instances),
        "each predictor on its own MIG instance": (
            len(set(pinned.values())) == 2
            and all(uuid in instances for uuid in pinned.values())
        ),
        # Isolation is only shown between instances of the same physical GPU.
        "both instances on the same GPU, in different GPU instances": (
            all(uuid in instances for uuid in pinned.values())
            and len({instances[uuid].parent_uuid for uuid in pinned.values()}) == 1
            and len({instances[uuid].gpu_instance_id for uuid in pinned.values()}) == 2
        ),
        "/resources shows each predictor's instance": on_resources == pinned,
        "workers run without CUDA MPS": all(
            spec.mps is False for spec in specs.values()
        ),
        "faulty sees only its instance": sees_its_instance("faulty"),
        "sibling sees only its instance": sees_its_instance("sibling"),
        "sibling serves before the fault": _ok(sibling_before),
        "the fault fails faulty's request as a GPU fault": (
            fault.get("error") == "GPUFaultError"
            and "illegal memory access" in fault["message"]
        ),
        "sibling serves right after the fault": _ok(sibling_after_fault),
        "faulty is restarted and serves again": (
            faulty_restarted and faulty_restarts >= 1 and _ok(faulty_after)
        ),
        "sibling is never restarted": (
            sibling_state["restarts"] == 0
            and sibling_state["pid"] == sibling_pid
            and sibling_state["available"]
        ),
        "sibling keeps its GPU memory and serves at the end": _ok(sibling_after),
    }
    return {
        "requests": requests,
        "pinned": pinned,
        "env": env,
        "resources": resources,
        "results": {
            "sibling_before": sibling_before,
            "fault": fault,
            "sibling_after_fault": sibling_after_fault,
            "faulty_after": faulty_after,
            "sibling_after": sibling_after,
        },
        "sibling": sibling_state,
        "faulty_restarts": faulty_restarts,
        "checks": checks,
    }


def _ok(result):
    return "error" not in result and result["kept_sum_ok"] and result["matmul_ok"]


def _host():
    from importlib.metadata import version

    listing = subprocess.run(
        ["nvidia-smi", "-L"], check=True, capture_output=True, text=True
    ).stdout
    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()[0]
    return {
        "python": platform.python_version(),
        "torch": version("torch"),
        "driver": driver,
        "nvidia_smi_l": listing.strip().splitlines(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.parse_args()

    from cogito.gpu import gpu_inventory

    # The gateway's view of the host: every GPU, numbered as nvidia-smi does.
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    inventory = gpu_inventory()
    report = {
        "host": _host(),
        "inventory": {
            "devices": [
                {"index": d.index, "name": d.name, "mig_mode": d.mig_mode}
                for d in inventory.devices
            ],
            "mig_devices": [
                {"uuid": m.uuid, "profile": m.profile, "size": m.size}
                for m in inventory.mig_devices
            ],
        },
    }
    if pick_requests(inventory.mig_devices) is None:
        report["checks"] = {"two GPU instances on the same GPU": False}
    else:
        report["isolation"] = check_isolation(inventory)
        report["checks"] = report["isolation"]["checks"]
    print(json.dumps(report, indent=2))

    failed = [name for name, passed in report["checks"].items() if not passed]
    for name in failed:
        print(f"FAIL {name}", file=sys.stderr)
    print("PASS" if not failed else "FAIL", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
