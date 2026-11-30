from collections import defaultdict
from fractions import Fraction

import pytest

from cogito.core.exceptions import AllocationError
from cogito.gpu import GPUDevice, GPUInventory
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
