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

When a request does not fit, allocate() raises AllocationError with a report of
the requested and the available capacity.
"""

import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Dict, List, Mapping, Tuple

from cogito.core.exceptions import AllocationError
from cogito.gpu import GPUDevice, GPUInventory

PACK = "pack"
SPREAD = "spread"
STRATEGIES = (PACK, SPREAD)

_GB = 1024**3


@dataclass(frozen=True)
class Placement:
    """
    The devices a predictor is placed on.

    gpus is what the predictor requested; devices are NVML indices, which a
    worker running with CUDA_DEVICE_ORDER=PCI_BUS_ID reads as CUDA ordinals.
    """

    predictor: str
    gpus: float
    devices: Tuple[int, ...]

    @property
    def cuda_visible_devices(self) -> str:
        """The worker's CUDA_VISIBLE_DEVICES, e.g. "3" or "0,1"."""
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
            f"{device.total_memory / _GB:.0f}GB): {_amount(free[device.index])} free"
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


def allocate(
    requests: Mapping[str, float],
    inventory: GPUInventory,
    strategy: str = PACK,
) -> Dict[str, Placement]:
    """
    Place each predictor's GPU request on the devices of inventory.

    requests maps each predictor name to its resources.gpus, in declaration
    order. Returns the placement of every predictor that requests a GPU, by name.
    Raises AllocationError when a request does not fit, and ValueError for an
    unknown strategy or an invalid request.
    """
    if strategy not in STRATEGIES:
        raise ValueError(
            f"Unknown GPU allocation strategy {strategy!r}, expected one of: "
            f"{', '.join(STRATEGIES)}"
        )
    amounts = {name: _request(name, gpus) for name, gpus in requests.items()}
    wanted = {name: amount for name, amount in amounts.items() if amount > 0}

    devices = sorted(inventory.devices, key=lambda device: device.index)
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
                    devices,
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
                    devices,
                    free,
                )
            )
        if strategy == PACK:
            index = min(fitting, key=lambda index: (free[index], index))
        else:
            index = min(fitting, key=lambda index: (-free[index], index))
        free[index] -= amount
        placed[name] = (index,)

    return {
        name: Placement(predictor=name, gpus=requests[name], devices=placed[name])
        for name in wanted
    }
