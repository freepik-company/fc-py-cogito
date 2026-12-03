import logging
from typing import Callable, Dict, Iterable, List, Tuple

from opentelemetry import metrics
from opentelemetry.exporter.prometheus import PrometheusMetricReader
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

_logger = logging.getLogger(__name__)

# Bucket boundaries of the batching histograms: the default ones (0, 5, 10,
# 25...) would put nearly every batch size in the first two buckets.
BATCH_SIZE_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
BATCH_QUEUE_WAIT_MS_BUCKETS = (
    0,
    1,
    2,
    5,
    10,
    25,
    50,
    100,
    250,
    500,
    1000,
    2500,
    5000,
    10000,
)

_METER_NAME = "cogito.metrics"

_exporter = PrometheusMetricReader()
_meter_provider = MeterProvider(
    metric_readers=[_exporter],
    views=[
        View(
            instrument_name="batch_size",
            meter_name=_METER_NAME,
            aggregation=ExplicitBucketHistogramAggregation(BATCH_SIZE_BUCKETS),
        ),
        View(
            instrument_name="batch_queue_wait",
            meter_name=_METER_NAME,
            aggregation=ExplicitBucketHistogramAggregation(BATCH_QUEUE_WAIT_MS_BUCKETS),
        ),
    ],
)
metrics.set_meter_provider(_meter_provider)

_meter = metrics.get_meter(_METER_NAME)

request_histogram = _meter.create_histogram(
    name="request_histogram", description="Number of requests", unit="1"
)
inference_duration_histogram = _meter.create_histogram(
    name="inference_duration_histogram", description="Inference duration", unit="ms"
)
batch_size_histogram = _meter.create_histogram(
    name="batch_size",
    description="Requests in each batch a predictor ran",
    unit="1",
)
batch_queue_wait_histogram = _meter.create_histogram(
    name="batch_queue_wait",
    description=(
        "Time each batched request waited in the batcher's queue, from its "
        "submission to the dispatch of its batch"
    ),
    unit="ms",
)
gpu_faults = _meter.create_counter(
    name="gpu_faults",
    description="Fatal GPU faults detected, by device and by how they were detected",
    unit="1",
)


def record_batch(predictor: str, queue_waits: Iterable[float]) -> None:
    """
    Record one batch of predictor: its size and how long each of its requests
    waited in the queue, in seconds. It never raises: metrics never fail a batch.
    """
    try:
        queue_waits = list(queue_waits)
        attributes = {"predictor": predictor}
        batch_size_histogram.record(len(queue_waits), attributes)
        for wait in queue_waits:
            batch_queue_wait_histogram.record(float(wait) * 1000, attributes)
    except Exception:
        _logger.warning("Unable to record the batch metrics", exc_info=True)


# GPU gauges, by exported name: their help text and labels. Exported by a
# GPUCollector, one per application, so names never depend on the OTel exporter's
# unit suffixes and an application only ever exports its own predictors.
GPU_GAUGES = {
    "gpu_allocated_fraction": (
        "Share of the GPU allocated to the predictor: its resources.gpus on its "
        "device, 1 on each device of a whole-GPU request",
        ("predictor", "device"),
    ),
    "gpu_memory_used_bytes": (
        "Device memory NVML reports for the predictor's process on the GPU",
        ("predictor", "device"),
    ),
    "gpu_utilization_percent": (
        "Percent of time the predictor's process used the GPU's streaming "
        "multiprocessors, as NVML samples it",
        ("predictor", "device"),
    ),
    "gpu_device_utilization_percent": (
        "Percent of time the GPU computed, every process on it",
        ("device",),
    ),
}

GPUSource = Callable[[], Dict[str, List[Tuple[float, Dict[str, str]]]]]


class GPUCollector(Collector):
    """
    Prometheus collector of the GPU gauges. source returns, by gauge name,
    (value, labels) pairs; it runs on every scrape, so it must not block. A value
    that cannot be told has no series, never 0.
    """

    def __init__(self, source: GPUSource):
        self._source = source

    def collect(self) -> Iterable[GaugeMetricFamily]:
        try:
            values = self._source()
        except Exception:
            _logger.warning("Unable to export the GPU gauges", exc_info=True)
            values = {}
        for name, (documentation, labels) in GPU_GAUGES.items():
            family = GaugeMetricFamily(name, documentation, labels=labels)
            for value, series in values.get(name, ()):
                family.add_metric([series[label] for label in labels], value)
            yield family
