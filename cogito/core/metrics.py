import logging
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from opentelemetry import metrics
from opentelemetry.metrics import CallbackOptions, Observation
from opentelemetry.exporter.prometheus import PrometheusMetricReader
from opentelemetry.sdk.metrics import MeterProvider

_exporter = PrometheusMetricReader()
_meter_provider = MeterProvider(metric_readers=[_exporter])
metrics.set_meter_provider(_meter_provider)

_meter = metrics.get_meter("cogito.metrics")

request_histogram = _meter.create_histogram(
    name="request_histogram", description="Number of requests", unit="1"
)
inference_duration_histogram = _meter.create_histogram(
    name="inference_duration_histogram", description="Inference duration", unit="ms"
)
gpu_faults = _meter.create_counter(
    name="gpu_faults",
    description="Fatal GPU faults detected, by device and by how they were detected",
    unit="1",
)


# GPU gauges, by name: what each exports, its unit and its labels. Their values
# come from the GPU source set with set_gpu_source() (the shared /resources read);
# a value that cannot be told has no series, never 0.
_GPU_GAUGES = {
    "gpu_allocated_fraction": (
        "Share of the GPU allocated to the predictor: its resources.gpus on its "
        "device, 1 on each device of a whole-GPU request",
        "1",
    ),
    "gpu_memory_used": (
        "Device memory NVML reports for the predictor's process on the GPU",
        "By",
    ),
    "gpu_utilization": (
        "Percent of time the predictor's process used the GPU's streaming "
        "multiprocessors, as NVML samples it",
        "%",
    ),
    "gpu_device_utilization": (
        "Percent of time the GPU computed, every process on it",
        "%",
    ),
}

GPUSource = Callable[[], Dict[str, List[Tuple[float, Dict[str, str]]]]]
_gpu_source: Optional[GPUSource] = None
_logger = logging.getLogger(__name__)


def set_gpu_source(source: Optional[GPUSource]) -> None:
    """
    Set where the GPU gauges read their values: a callable returning, by gauge
    name, (value, labels) pairs. It runs on every scrape, so it must not block.
    """
    global _gpu_source
    _gpu_source = source


def _gpu_gauge_callback(name: str):
    def callback(options: CallbackOptions) -> Iterable[Observation]:
        source = _gpu_source
        if source is None:
            return []
        try:
            return [
                Observation(value, labels) for value, labels in source().get(name, ())
            ]
        except Exception:
            _logger.warning("Unable to export the GPU gauge %s", name, exc_info=True)
            return []

    return callback


for _name, (_description, _unit) in _GPU_GAUGES.items():
    _meter.create_observable_gauge(
        name=_name,
        callbacks=[_gpu_gauge_callback(_name)],
        description=_description,
        unit=_unit,
    )
