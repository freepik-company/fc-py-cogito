"""
Placement of predictors on GPUs according to their fractional requests.

allocate() assigns each predictor's resources.gpus to devices of a GPUInventory:

- 0 means no GPU constraint: the predictor is not placed and inherits the GPUs of
  the process, so it is left out of the result.
- A fraction in (0, 1) goes to a single device: a fraction never spans devices.
- An integer n (1 included) takes n whole devices, nothing else placed on them.

The sum of the fractions placed on a device never exceeds 1. Sums are exact
(fractions.Fraction of the decimal value), so ten predictors of 0.1 fit one GPU.

Requests are placed in a fixed order, so the placement is the same for the same
inventory and requests: whole-device requests first, then fractions, each from
largest to smallest, ties in declaration order (first-fit decreasing). A whole
device request takes the free devices with the lowest indices. For a fraction:

- pack (default) picks the device with the least free capacity that fits it
  (best fit), keeping whole devices free for later requests.
- spread picks the device with the most free capacity (worst fit), spreading the
  predictors across devices.

Ties go to the device with the lowest index. This is a heuristic: bin-packing is
NP-hard, and a set of requests it rejects may still fit some other placement.

MIG instances (see cogito.gpu.MIGDevice) are placed apart. A predictor goes to a
MIG instance when its isolation is "mig", or when it requests a GPU and every GPU
of the inventory is in MIG mode (a host whose GPUs the operator split into MIG
instances). On a host with GPUs in and out of MIG mode, only isolation "mig"
places a predictor on a MIG instance: the other requests go to the GPUs out of
MIG mode, as on a host without MIG. A GPU in MIG mode never takes a fraction or a
whole-device request, since CUDA cannot run on it as a whole device.

Each MIG request takes a whole MIG instance, never shared: the smallest free one
whose size (its share of the GPU's memory, MIGDevice.size) is at least the
request, ties to the one with fewer GPU slices, then the lowest GPU index and
instance ids. Compute instances of the same GPU instance share its memory, so
taking one takes them all. A request needs 0 < gpus < 1: a CUDA process runs on
one MIG instance, always smaller than its GPU. MIG requests are placed before the others, from largest to smallest,
ties in declaration order.

When a request does not fit, allocate() raises AllocationError with a report of
the requested and the available capacity.
"""

import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Dict, List, Mapping, Optional, Tuple

from cogito.core.exceptions import AllocationError
from cogito.gpu import GPUDevice, GPUInventory, MIGDevice

PACK = "pack"
SPREAD = "spread"
STRATEGIES = (PACK, SPREAD)

MIG = "mig"
ISOLATIONS = (MIG,)

_GB = 1024**3


@dataclass(frozen=True)
class Placement:
    """
    The devices a predictor is placed on.

    gpus is what the predictor requested; devices are NVML indices, which a
    worker running with CUDA_DEVICE_ORDER=PCI_BUS_ID reads as CUDA ordinals. On a
    MIG instance, mig is the instance and devices holds the index of its GPU.
    """

    predictor: str
    gpus: float
    devices: Tuple[int, ...]
    mig: Optional[MIGDevice] = None

    @property
    def cuda_visible_devices(self) -> str:
        """
        The worker's CUDA_VISIBLE_DEVICES, e.g. "3", "0,1" or the UUID of its MIG
        instance
        """
        if self.mig is not None:
            return self.mig.uuid
        return ",".join(str(device) for device in self.devices)


def _amount(value: Fraction) -> str:
    # Exact: every amount is a sum of decimal requests, so a terminating decimal.
    # Rounding could show a rejected request as equal to the free capacity.
    with localcontext() as context:
        context.prec = 60
        exact = Decimal(value.numerator) / Decimal(value.denominator)
    return format(exact.normalize(), "f")


def _request(predictor: str, gpus: float) -> Fraction:
    if (
        isinstance(gpus, bool)
        or not isinstance(gpus, (int, float))
        or (isinstance(gpus, float) and not math.isfinite(gpus))
    ):
        raise ValueError(f"gpus of predictor {predictor!r} must be a finite number")
    amount = Fraction(str(gpus))
    if amount < 0 or (amount > 1 and amount.denominator != 1):
        raise ValueError(
            f"gpus of predictor {predictor!r} must be a fraction in (0, 1] or a "
            f"positive integer (0 for no GPU), got {gpus}"
        )
    return amount


def _report(
    reason: str,
    requests: Dict[str, Fraction],
    devices: List[GPUDevice],
    free: Dict[int, Fraction],
) -> str:
    total = sum(requests.values(), Fraction(0))
    requested = ", ".join(
        f"{name}={_amount(amount)}" for name, amount in requests.items()
    )
    if devices:
        available = f"{len(devices)} GPU(s): " + "; ".join(
            f"GPU {device.index} ({device.name}, "
            f"{device.total_memory / _GB:.0f}GB): "
            + (
                "in MIG mode, for MIG instances only"
                if device.mig_mode
                else f"{_amount(free[device.index])} free"
            )
            for device in devices
        )
    else:
        available = (
            "no GPU visible (a CPU-only host, or the cogito[gpu] extra or NVML "
            "is unavailable)"
        )
    return (
        f"{reason}\n"
        f"Requested: {_amount(total)} GPU in total ({requested})\n"
        f"Available: {available}"
    )


def _mig_size(mig: MIGDevice) -> Fraction:
    # Exact, so a request equal to an instance's size fits it.
    if mig.parent_total_memory <= 0:
        return Fraction(0)
    return Fraction(mig.total_memory, mig.parent_total_memory)


def _shown_size(mig: MIGDevice) -> str:
    # Rounded down to 4 decimals, so a request of the size shown always fits.
    return f"{mig.schedulable_size:.4f}"


def _gpu_instance(mig: MIGDevice) -> Tuple[str, int]:
    # Compute instances of one GPU instance share its memory: they are taken
    # together, so an isolated predictor never shares memory with another.
    return mig.parent_uuid, mig.gpu_instance_id


def _mig_report(
    reason: str,
    requests: Dict[str, Fraction],
    instances: List[MIGDevice],
    taken: Dict[Tuple[str, int], str],
) -> str:
    requested = ", ".join(
        f"{name}={_amount(amount)}" for name, amount in requests.items()
    )
    if instances:
        available = f"{len(instances)} MIG instance(s): " + "; ".join(
            f"{mig.uuid} ({mig.profile} on GPU {mig.parent_index}, "
            f"{mig.total_memory / _GB:.1f}GB, size {_shown_size(mig)}): "
            + (
                f"taken by {taken[_gpu_instance(mig)]!r}"
                if _gpu_instance(mig) in taken
                else "free"
            )
            for mig in instances
        )
    else:
        available = (
            "no MIG instance visible (no GPU in MIG mode, no instance created on "
            "it, or the cogito[gpu] extra or NVML is unavailable)"
        )
    return f"{reason}\nRequested: {requested}\nAvailable: {available}"


def _place_on_mig(
    wanted: Dict[str, Fraction], instances: List[MIGDevice]
) -> Dict[str, MIGDevice]:
    order = sorted(wanted, key=lambda name: -wanted[name])
    taken: Dict[Tuple[str, int], str] = {}
    placed: Dict[str, MIGDevice] = {}
    for name in order:
        amount = wanted[name]
        fitting = [
            mig
            for mig in instances
            if _gpu_instance(mig) not in taken and _mig_size(mig) >= amount
        ]
        if not fitting:
            raise AllocationError(
                _mig_report(
                    f"Unable to place predictor {name!r} on a MIG instance: it "
                    f"requests {_amount(amount)} of a GPU and no free MIG instance "
                    f"is that large. MIG instances are created by the operator "
                    f"(nvidia-smi mig), cogito does not create them.",
                    wanted,
                    instances,
                    taken,
                )
            )
        mig = min(
            fitting,
            key=lambda mig: (
                _mig_size(mig),
                mig.gpu_slices,
                mig.parent_index,
                mig.gpu_instance_id,
                mig.compute_instance_id,
            ),
        )
        taken[_gpu_instance(mig)] = name
        placed[name] = mig
    return placed


def allocate(
    requests: Mapping[str, float],
    inventory: GPUInventory,
    strategy: str = PACK,
    isolation: Optional[Mapping[str, Optional[str]]] = None,
) -> Dict[str, Placement]:
    """
    Place each predictor's GPU request on the devices of inventory.

    requests maps each predictor name to its resources.gpus, in declaration
    order, and isolation maps a predictor name to its resources.isolation (None
    or missing for none). Returns the placement of every predictor that requests
    a GPU, by name. Raises AllocationError when a request does not fit, and
    ValueError for an unknown strategy or isolation, or an invalid request.
    """
    if strategy not in STRATEGIES:
        raise ValueError(
            f"Unknown GPU allocation strategy {strategy!r}, expected one of: "
            f"{', '.join(STRATEGIES)}"
        )
    isolation = dict(isolation or {})
    for name, value in isolation.items():
        if value is not None and value not in ISOLATIONS:
            raise ValueError(
                f"Unknown isolation {value!r} of predictor {name!r}, expected one "
                f"of: {', '.join(ISOLATIONS)}"
            )
    amounts = {name: _request(name, gpus) for name, gpus in requests.items()}
    for name, amount in amounts.items():
        if isolation.get(name) == MIG and not 0 < amount < 1:
            raise ValueError(
                f"Predictor {name!r} has isolation mig: gpus must be its share of "
                f"one MIG instance's GPU, in (0, 1), got {requests[name]}"
            )
    wanted = {name: amount for name, amount in amounts.items() if amount > 0}

    every_device = sorted(inventory.devices, key=lambda device: device.index)
    devices = [device for device in every_device if not device.mig_mode]
    instances = list(inventory.mig_devices)
    # Every GPU is in MIG mode: a GPU request can only run on a MIG instance.
    mig_host = not devices and bool(instances)
    on_mig = {
        name: amount
        for name, amount in wanted.items()
        if isolation.get(name) == MIG or mig_host
    }
    for name, amount in on_mig.items():
        if amount >= 1:
            raise AllocationError(
                _mig_report(
                    f"Unable to place predictor {name!r}: it requests "
                    f"{_amount(amount)} GPUs, but every GPU is in MIG mode and a "
                    f"predictor runs on one MIG instance, always smaller than its "
                    f"GPU: request a share of a GPU, in (0, 1).",
                    on_mig,
                    instances,
                    {},
                )
            )
    mig_placed = _place_on_mig(on_mig, instances)
    wanted = {name: amount for name, amount in wanted.items() if name not in on_mig}

    free = {device.index: Fraction(1) for device in devices}
    # sorted() is stable: equal requests keep their declaration order.
    whole = sorted(
        (name for name, amount in wanted.items() if amount >= 1),
        key=lambda name: -wanted[name],
    )
    fractions = sorted(
        (name for name, amount in wanted.items() if amount < 1),
        key=lambda name: -wanted[name],
    )

    placed: Dict[str, Tuple[int, ...]] = {}
    for name in whole:
        count = int(wanted[name])
        idle = [device.index for device in devices if free[device.index] == 1]
        if len(idle) < count:
            raise AllocationError(
                _report(
                    f"Unable to place predictor {name!r}: it requests {count} whole "
                    f"GPU(s) and only {len(idle)} device(s) are entirely free.",
                    wanted,
                    every_device,
                    free,
                )
            )
        chosen = tuple(idle[:count])
        for index in chosen:
            free[index] = Fraction(0)
        placed[name] = chosen

    for name in fractions:
        amount = wanted[name]
        fitting = [device.index for device in devices if free[device.index] >= amount]
        if not fitting:
            raise AllocationError(
                _report(
                    f"Unable to place predictor {name!r}: it requests "
                    f"{_amount(amount)} GPU and no device has that much free.",
                    wanted,
                    every_device,
                    free,
                )
            )
        if strategy == PACK:
            index = min(fitting, key=lambda index: (free[index], index))
        else:
            index = min(fitting, key=lambda index: (-free[index], index))
        free[index] -= amount
        placed[name] = (index,)

    for name, mig in mig_placed.items():
        placed[name] = (mig.parent_index,)
    return {
        name: Placement(
            predictor=name,
            gpus=requests[name],
            devices=placed[name],
            mig=mig_placed.get(name),
        )
        for name in requests
        if name in placed
    }
