import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "validate_mig_isolation.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("validate_mig_isolation", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _mig(size, parent=0, gpu_instance=None):
    return SimpleNamespace(
        size=size,
        parent_index=parent,
        gpu_instance_id=gpu_instance if gpu_instance is not None else size,
    )


def test_floor_size_rounds_down_as_cogito_shows_it(script):
    assert script.floor_size(0.11875) == 0.1187
    assert script.floor_size(0.5) == 0.5


def test_pick_requests_puts_each_predictor_on_its_own_instance(script):
    requests = script.pick_requests([_mig(0.4875), _mig(0.11875), _mig(0.2406)])

    assert requests == {"faulty": 0.1187, "sibling": 0.2406}


def test_pick_requests_needs_two_instances(script):
    assert script.pick_requests([_mig(0.5)]) is None
    assert script.pick_requests([]) is None


def test_pick_requests_needs_two_instances_on_the_same_gpu(script):
    # One instance on each of two GPUs shows no isolation within a GPU.
    assert script.pick_requests([_mig(0.5, parent=0), _mig(0.25, parent=1)]) is None
    requests = script.pick_requests(
        [_mig(0.1, parent=0), _mig(0.5, parent=1), _mig(0.25, parent=1)]
    )
    assert requests == {"faulty": 0.25, "sibling": 0.5}


def test_pick_requests_counts_a_gpu_instance_once(script):
    # Two compute instances of one GPU instance share its memory.
    split = [_mig(0.5, gpu_instance=2), _mig(0.5, gpu_instance=2)]
    assert script.pick_requests(split) is None


def test_the_requests_place_faulty_and_sibling_on_different_instances(script):
    from cogito.gpu import GPUDevice, GPUInventory, MIGDevice
    from cogito.scheduler import allocate

    gpu = GPUDevice(0, "GPU-0", "NVIDIA A100-SXM4-40GB", 40 * 1024**3, mig_mode=True)

    def mig(uuid, memory_mib, slices, gi):
        return MIGDevice(
            0,
            gpu.uuid,
            uuid,
            "x",
            "p",
            memory_mib * 1024**2,
            gpu.total_memory,
            slices,
            slices,
            gi,
            0,
        )

    inventory = GPUInventory(
        devices=(gpu,),
        mig_devices=(mig("MIG-1", 4864, 1, 9), mig("MIG-3", 19968, 3, 2)),
    )
    requests = script.pick_requests(inventory.mig_devices)

    placements = allocate(requests, inventory, isolation=dict.fromkeys(requests, "mig"))

    assert placements["faulty"].mig.uuid == "MIG-1"
    assert placements["sibling"].mig.uuid == "MIG-3"
