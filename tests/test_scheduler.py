import dataclasses
from collections import defaultdict
from fractions import Fraction

import pytest

from cogito.core.exceptions import AllocationError
from cogito.gpu import GPUDevice, GPUInventory, MIGDevice
from cogito.scheduler import PACK, SPREAD, Placement, allocate

GB = 1024**3


def inventory(count):
    return GPUInventory(
        devices=tuple(
            GPUDevice(
                index=index,
                uuid=f"GPU-{index}",
                name="NVIDIA A100",
                total_memory=80 * GB,
            )
            for index in range(count)
        )
    )


def devices_of(placements):
    return {name: placement.devices for name, placement in placements.items()}


def assert_within_capacity(requests, placements):
    used = defaultdict(Fraction)
    for name, placement in placements.items():
        amount = Fraction(str(requests[name]))
        if amount < 1:
            assert len(placement.devices) == 1
            used[placement.devices[0]] += amount
        else:
            assert len(placement.devices) == amount
            for index in placement.devices:
                used[index] += 1
    assert all(total <= 1 for total in used.values())


def test_pack_fills_a_device_before_the_next():
    requests = {"a": 0.5, "b": 0.25, "c": 0.25, "d": 0.5}
    placements = allocate(requests, inventory(2))
    assert devices_of(placements) == {"a": (0,), "b": (1,), "c": (1,), "d": (0,)}
    assert_within_capacity(requests, placements)


def test_pack_is_best_fit():
    requests = {"a": 0.6, "b": 0.5, "c": 0.4}
    placements = allocate(requests, inventory(2), PACK)
    # c fits both devices (0.4 and 0.5 free) and goes to the fuller one.
    assert devices_of(placements) == {"a": (0,), "b": (1,), "c": (0,)}
    assert_within_capacity(requests, placements)


def test_spread_uses_the_freest_device():
    requests = {"a": 0.25, "b": 0.25, "c": 0.25}
    placements = allocate(requests, inventory(2), SPREAD)
    assert devices_of(placements) == {"a": (0,), "b": (1,), "c": (0,)}
    assert_within_capacity(requests, placements)


def test_integer_requests_take_whole_devices():
    requests = {"small": 0.5, "big": 2, "one": 1}
    placements = allocate(requests, inventory(4))
    assert devices_of(placements) == {"small": (3,), "big": (0, 1), "one": (2,)}
    assert placements["big"].cuda_visible_devices == "0,1"
    assert_within_capacity(requests, placements)


def test_fractions_sum_exactly_to_one():
    requests = {f"p{i}": 0.1 for i in range(10)}
    placements = allocate(requests, inventory(1))
    assert {placement.devices for placement in placements.values()} == {(0,)}


def test_zero_is_not_placed():
    placements = allocate({"cpu": 0, "gpu": 0.5}, inventory(1))
    assert placements == {"gpu": Placement(predictor="gpu", gpus=0.5, devices=(0,))}


def test_cpu_only_host_places_nothing_without_requests():
    assert allocate({"a": 0, "b": 0}, GPUInventory()) == {}


def test_cpu_only_host_rejects_a_gpu_request():
    with pytest.raises(AllocationError) as error:
        allocate({"a": 0.5}, GPUInventory())
    message = str(error.value)
    assert "Requested: 0.5 GPU in total (a=0.5)" in message
    assert "Available: no GPU visible" in message


def test_overflow_reports_requested_and_available():
    with pytest.raises(AllocationError) as error:
        allocate({"a": 0.5, "b": 0.6, "c": 0.5}, inventory(1))
    assert str(error.value) == (
        "Unable to place predictor 'a': it requests 0.5 GPU and no device has "
        "that much free.\n"
        "Requested: 1.6 GPU in total (a=0.5, b=0.6, c=0.5)\n"
        "Available: 1 GPU(s): GPU 0 (NVIDIA A100, 80GB): 0.4 free"
    )


def test_whole_request_needs_entirely_free_devices():
    with pytest.raises(AllocationError) as error:
        allocate({"a": 0.1, "b": 2}, inventory(2))
    # b is placed first, so the fraction is the one left without room.
    assert "predictor 'a'" in str(error.value)

    with pytest.raises(AllocationError) as error:
        allocate({"a": 2, "b": 2}, inventory(3))
    assert "it requests 2 whole GPU(s) and only 1 device(s)" in str(error.value)


def test_placement_is_deterministic():
    requests = {"a": 0.3, "b": 0.7, "c": 0.3, "d": 1, "e": 0.4}
    first = allocate(requests, inventory(3))
    assert all(allocate(requests, inventory(3)) == first for _ in range(5))
    assert_within_capacity(requests, first)


def test_unknown_strategy():
    with pytest.raises(ValueError, match="Unknown GPU allocation strategy"):
        allocate({"a": 0.5}, inventory(1), "random")


def test_report_keeps_exact_amounts():
    with pytest.raises(AllocationError) as error:
        allocate({"a": 0.5000001, "b": 0.5}, inventory(1))
    message = str(error.value)
    assert "Requested: 1.0000001 GPU in total (a=0.5000001, b=0.5)" in message
    assert "GPU 0 (NVIDIA A100, 80GB): 0.4999999 free" in message


@pytest.mark.parametrize(
    "gpus", [-1, 1.5, True, float("nan"), float("inf"), float("-inf")]
)
def test_invalid_request(gpus):
    with pytest.raises(ValueError, match="gpus of predictor 'a'"):
        allocate({"a": gpus}, inventory(2))


def test_huge_integer_request_fails_on_capacity():
    # math.isfinite() would raise OverflowError on an int beyond float range.
    with pytest.raises(AllocationError, match="predictor 'a'"):
        allocate({"a": 10**400}, inventory(1))


def inventory_at(*indices):
    # A fake inventory with the given NVML indices, in the given order, as on a
    # host whose CUDA_VISIBLE_DEVICES hides some GPUs.
    return GPUInventory(
        devices=tuple(
            GPUDevice(
                index=index,
                uuid=f"GPU-{index}",
                name="NVIDIA A100",
                total_memory=80 * GB,
            )
            for index in indices
        )
    )


@pytest.mark.parametrize(
    "strategy, gpus, requests, expected",
    [
        pytest.param(
            PACK,
            inventory(2),
            {"a": 0.5, "b": 0.5},
            {"a": (0,), "b": (0,)},
            id="pack-shares-a-device",
        ),
        pytest.param(
            SPREAD,
            inventory(2),
            {"a": 0.5, "b": 0.5},
            {"a": (0,), "b": (1,)},
            id="spread-splits-the-same-requests",
        ),
        pytest.param(
            SPREAD,
            inventory(3),
            {"a": 0.5, "b": 0.5, "c": 0.5},
            {"a": (0,), "b": (1,), "c": (2,)},
            id="spread-one-per-device",
        ),
        pytest.param(
            PACK,
            inventory(2),
            {"a": 0.5, "b": 0.5, "c": 0.5},
            {"a": (0,), "b": (0,), "c": (1,)},
            id="pack-ties-keep-declaration-order",
        ),
        pytest.param(
            SPREAD,
            inventory(4),
            {"a": 0.5, "big": 2, "b": 0.5},
            {"a": (2,), "big": (0, 1), "b": (3,)},
            id="spread-with-whole-request",
        ),
        pytest.param(
            PACK,
            inventory(4),
            {"a": 0.5, "big": 2, "b": 0.5},
            {"a": (2,), "big": (0, 1), "b": (2,)},
            id="pack-with-whole-request",
        ),
        pytest.param(
            PACK,
            inventory(3),
            {"a": 2.0, "b": 1.0},
            {"a": (0, 1), "b": (2,)},
            id="whole-number-floats",
        ),
        pytest.param(
            SPREAD,
            inventory(3),
            {"a": 2.0, "b": 1.0},
            {"a": (0, 1), "b": (2,)},
            id="whole-number-floats-spread",
        ),
        pytest.param(
            PACK,
            inventory(4),
            {"one": 1, "three": 3},
            {"one": (3,), "three": (0, 1, 2)},
            id="larger-whole-request-first",
        ),
        pytest.param(
            SPREAD,
            inventory(4),
            {"a": 4},
            {"a": (0, 1, 2, 3)},
            id="whole-request-takes-every-device",
        ),
        pytest.param(
            PACK,
            inventory_at(5, 2),
            {"a": 1, "b": 0.5},
            {"a": (2,), "b": (5,)},
            id="non-contiguous-unsorted-indices",
        ),
    ],
)
def test_placement(strategy, gpus, requests, expected):
    placements = allocate(requests, gpus, strategy)
    assert devices_of(placements) == expected
    assert_within_capacity(requests, placements)


@pytest.mark.parametrize("strategy", [PACK, SPREAD])
@pytest.mark.parametrize(
    "gpus, requests, report",
    [
        pytest.param(
            inventory(2),
            {"a": 3},
            "Unable to place predictor 'a': it requests 3 whole GPU(s) and only 2 "
            "device(s) are entirely free.\n"
            "Requested: 3 GPU in total (a=3)\n"
            "Available: 2 GPU(s): GPU 0 (NVIDIA A100, 80GB): 1 free; "
            "GPU 1 (NVIDIA A100, 80GB): 1 free",
            id="whole-request-beyond-device-count",
        ),
        pytest.param(
            inventory(2),
            {"a": 3.0},
            "Unable to place predictor 'a': it requests 3 whole GPU(s) and only 2 "
            "device(s) are entirely free.\n"
            "Requested: 3 GPU in total (a=3)\n"
            "Available: 2 GPU(s): GPU 0 (NVIDIA A100, 80GB): 1 free; "
            "GPU 1 (NVIDIA A100, 80GB): 1 free",
            id="whole-number-float-beyond-device-count",
        ),
        pytest.param(
            inventory(2),
            {"a": 0.6, "b": 0.6, "c": 0.6},
            "Unable to place predictor 'c': it requests 0.6 GPU and no device has "
            "that much free.\n"
            "Requested: 1.8 GPU in total (a=0.6, b=0.6, c=0.6)\n"
            "Available: 2 GPU(s): GPU 0 (NVIDIA A100, 80GB): 0.4 free; "
            "GPU 1 (NVIDIA A100, 80GB): 0.4 free",
            id="fraction-fits-no-device",
        ),
    ],
)
def test_overflow(strategy, gpus, requests, report):
    with pytest.raises(AllocationError) as error:
        allocate(requests, gpus, strategy)
    assert str(error.value) == report


@pytest.mark.parametrize("strategy", [PACK, SPREAD])
@pytest.mark.parametrize(
    "requests, requested",
    [
        pytest.param({}, None, id="no-predictor"),
        pytest.param({"a": 0}, None, id="no-gpu-request"),
        pytest.param({"a": 1}, "Requested: 1 GPU in total (a=1)", id="one-whole"),
        pytest.param({"a": 2.0}, "Requested: 2 GPU in total (a=2)", id="float-whole"),
        pytest.param(
            {"a": 0.25, "b": 0},
            "Requested: 0.25 GPU in total (a=0.25)",
            id="fraction-next-to-a-zero",
        ),
    ],
)
def test_cpu_only(strategy, requests, requested):
    if requested is None:
        assert allocate(requests, GPUInventory(), strategy) == {}
        return
    with pytest.raises(AllocationError) as error:
        allocate(requests, GPUInventory(), strategy)
    message = str(error.value)
    assert requested in message
    assert "Available: no GPU visible" in message


# A fake A100-40GB (GPU 0) split by the operator into MIG instances, with the
# memory NVML reports for each profile.
MIB = 1024**2
A100_40GB = 40 * GB
A100 = GPUDevice(0, "GPU-mig-0", "NVIDIA A100-SXM4-40GB", A100_40GB, mig_mode=True)


def mig(uuid, profile, memory_mib, gpu_slices, gpu_instance_id, parent=A100):
    return MIGDevice(
        parent_index=parent.index,
        parent_uuid=parent.uuid,
        uuid=uuid,
        name=f"{parent.name} MIG {profile}",
        profile=profile,
        total_memory=memory_mib * MIB,
        parent_total_memory=parent.total_memory,
        gpu_slices=gpu_slices,
        compute_slices=gpu_slices,
        gpu_instance_id=gpu_instance_id,
        compute_instance_id=0,
    )


MIG_4G = mig("MIG-4g", "4g.20gb", 19968, 4, 5)
MIG_3G = mig("MIG-3g", "3g.20gb", 19968, 3, 2)
MIG_2G = mig("MIG-2g", "2g.10gb", 9856, 2, 3)
MIG_1G_A = mig("MIG-1g-a", "1g.5gb", 4864, 1, 9)
MIG_1G_B = mig("MIG-1g-b", "1g.5gb", 4864, 1, 10)
L4 = GPUDevice(1, "GPU-l4-1", "NVIDIA L4", 24 * GB)
L4_B = GPUDevice(2, "GPU-l4-2", "NVIDIA L4", 24 * GB)


def mig_inventory(*instances, devices=(A100,)):
    return GPUInventory(devices=tuple(devices), mig_devices=tuple(instances))


def mig_uuids(placements):
    return {
        name: placement.mig.uuid if placement.mig else None
        for name, placement in placements.items()
    }


@pytest.mark.parametrize(
    "requests, expected",
    [
        # The smallest instance that fits: a 1g.5gb is about 0.119 of the GPU.
        ({"a": 0.1}, {"a": "MIG-1g-a"}),
        ({"a": 0.2}, {"a": "MIG-2g"}),
        # 3g.20gb and 4g.20gb have the same memory: fewer slices first.
        ({"a": 0.45}, {"a": "MIG-3g"}),
        # An instance is never shared: the next one that fits is taken.
        ({"a": 0.45, "b": 0.45}, {"a": "MIG-3g", "b": "MIG-4g"}),
        (
            {"a": 0.1, "b": 0.1, "c": 0.1},
            {"a": "MIG-1g-a", "b": "MIG-1g-b", "c": "MIG-2g"},
        ),
        # Larger requests first, so a small one does not take a large instance.
        (
            {"a": 0.1, "b": 0.2, "c": 0.45},
            {"a": "MIG-1g-a", "b": "MIG-2g", "c": "MIG-3g"},
        ),
    ],
)
def test_mig_placement(requests, expected):
    inventory = mig_inventory(MIG_4G, MIG_3G, MIG_2G, MIG_1G_A, MIG_1G_B)
    isolation = {name: "mig" for name in requests}

    placements = allocate(requests, inventory, isolation=isolation)

    assert mig_uuids(placements) == expected
    for placement in placements.values():
        assert placement.devices == (0,)
        assert placement.cuda_visible_devices == placement.mig.uuid


def test_mig_request_equal_to_an_instance_size_fits_it():
    size = MIG_1G_A.total_memory / A100_40GB

    placements = allocate({"a": size}, mig_inventory(MIG_1G_A), isolation={"a": "mig"})

    assert mig_uuids(placements) == {"a": "MIG-1g-a"}


def test_the_size_a_report_shows_always_fits():
    # 0.11875 is shown rounded down, so asking for what it shows fits.
    with pytest.raises(AllocationError, match=r"size 0\.1187\)"):
        allocate({"a": 0.2}, mig_inventory(MIG_1G_A), isolation={"a": "mig"})

    placements = allocate(
        {"a": 0.1187}, mig_inventory(MIG_1G_A), isolation={"a": "mig"}
    )

    assert mig_uuids(placements) == {"a": "MIG-1g-a"}


def test_mig_placement_is_deterministic_whatever_the_inventory_order():
    requests = {"a": 0.1, "b": 0.45, "c": 0.1}
    isolation = dict.fromkeys(requests, "mig")
    one = allocate(
        requests, mig_inventory(MIG_1G_B, MIG_4G, MIG_1G_A, MIG_3G), isolation=isolation
    )
    other = allocate(
        requests, mig_inventory(MIG_3G, MIG_1G_A, MIG_4G, MIG_1G_B), isolation=isolation
    )

    assert (
        mig_uuids(one)
        == mig_uuids(other)
        == {"a": "MIG-1g-a", "b": "MIG-3g", "c": "MIG-1g-b"}
    )


def test_every_request_goes_to_mig_on_a_host_whose_gpus_are_all_in_mig_mode():
    placements = allocate(
        {"a": 0.1, "b": 0.45, "cpu": 0}, mig_inventory(MIG_3G, MIG_1G_A)
    )

    assert mig_uuids(placements) == {"a": "MIG-1g-a", "b": "MIG-3g"}


def test_a_host_with_gpus_out_of_mig_mode_places_only_isolation_mig_on_mig():
    inventory = mig_inventory(MIG_3G, MIG_1G_A, devices=(A100, L4, L4_B))

    placements = allocate(
        {"shared": 0.5, "whole": 1, "isolated": 0.1},
        inventory,
        isolation={"isolated": "mig"},
    )

    assert mig_uuids(placements) == {
        "shared": None,
        "whole": None,
        "isolated": "MIG-1g-a",
    }
    # The GPU in MIG mode never takes a fraction or a whole-device request.
    assert devices_of(placements) == {"shared": (2,), "whole": (1,), "isolated": (0,)}


def test_a_gpu_in_mig_mode_takes_no_fraction():
    inventory = mig_inventory(MIG_3G, devices=(A100, L4))

    with pytest.raises(AllocationError) as error:
        allocate({"a": 0.6, "b": 0.6}, inventory)

    assert (
        "GPU 0 (NVIDIA A100-SXM4-40GB, 40GB): in MIG mode, for MIG instances only"
        in str(error.value)
    )


def test_mig_fails_clearly_when_no_instance_is_large_enough():
    with pytest.raises(AllocationError) as error:
        allocate(
            {"small": 0.1, "big": 0.6},
            mig_inventory(MIG_3G, MIG_1G_A),
            isolation={"small": "mig", "big": "mig"},
        )

    assert str(error.value) == (
        "Unable to place predictor 'big' on a MIG instance: it requests 0.6 of a "
        "GPU and no free MIG instance is that large. MIG instances are created by "
        "the operator (nvidia-smi mig), cogito does not create them.\n"
        "Requested: small=0.1, big=0.6\n"
        "Available: 2 MIG instance(s): MIG-3g (3g.20gb on GPU 0, 19.5GB, size "
        "0.4875): free; MIG-1g-a (1g.5gb on GPU 0, 4.8GB, size 0.1187): free"
    )


def test_mig_fails_clearly_when_every_instance_is_taken():
    with pytest.raises(AllocationError) as error:
        allocate({"a": 0.1, "b": 0.1}, mig_inventory(MIG_1G_A))

    message = str(error.value)
    assert "Unable to place predictor 'b' on a MIG instance" in message
    assert "MIG-1g-a (1g.5gb on GPU 0, 4.8GB, size 0.1187): taken by 'a'" in message


def compute_instance(uuid, compute_instance_id, base=MIG_3G):
    # Another compute instance of base's GPU instance: same memory, same GI.
    return dataclasses.replace(base, uuid=uuid, compute_instance_id=compute_instance_id)


def test_compute_instances_of_one_gpu_instance_are_taken_together():
    # 3g.20gb split into two compute instances: they share its memory.
    inventory = mig_inventory(
        compute_instance("MIG-3g-ci0", 0), compute_instance("MIG-3g-ci1", 1)
    )

    with pytest.raises(AllocationError) as error:
        allocate({"a": 0.4, "b": 0.4}, inventory)

    message = str(error.value)
    assert "Unable to place predictor 'b' on a MIG instance" in message
    assert "MIG-3g-ci0 (3g.20gb on GPU 0, 19.5GB, size 0.4875): taken by 'a'" in message
    assert "MIG-3g-ci1 (3g.20gb on GPU 0, 19.5GB, size 0.4875): taken by 'a'" in message


def test_a_second_predictor_skips_the_other_compute_instances_of_a_taken_gpu_instance():
    inventory = mig_inventory(
        compute_instance("MIG-3g-ci0", 0), compute_instance("MIG-3g-ci1", 1), MIG_4G
    )

    placements = allocate({"a": 0.4, "b": 0.4}, inventory)

    assert mig_uuids(placements) == {"a": "MIG-3g-ci0", "b": "MIG-4g"}


def test_isolation_mig_without_mig_instances_fails_clearly():
    with pytest.raises(AllocationError) as error:
        allocate({"a": 0.5}, inventory(2), isolation={"a": "mig"})

    assert "Available: no MIG instance visible" in str(error.value)


@pytest.mark.parametrize("gpus", [1, 2])
def test_a_mig_host_rejects_a_whole_gpu_request(gpus):
    with pytest.raises(AllocationError) as error:
        allocate({"a": gpus}, mig_inventory(MIG_3G))

    assert "every GPU is in MIG mode and a predictor runs on one MIG instance" in str(
        error.value
    )


@pytest.mark.parametrize("gpus", [0, 1, 2])
def test_isolation_mig_needs_a_share_of_one_gpu(gpus):
    with pytest.raises(ValueError, match=r"isolation mig.*in \(0, 1\)"):
        allocate({"a": gpus}, mig_inventory(MIG_3G), isolation={"a": "mig"})


def test_unknown_isolation():
    with pytest.raises(ValueError, match="Unknown isolation 'mps'"):
        allocate({"a": 0.5}, inventory(1), isolation={"a": "mps"})


def test_without_mig_isolation_none_changes_nothing():
    requests = {"a": 0.5, "b": 1, "c": 0.25}

    assert allocate(requests, inventory(2), isolation={"a": None}) == allocate(
        requests, inventory(2)
    )
