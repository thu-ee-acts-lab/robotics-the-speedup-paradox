"""Wall-clock samples shared by offline policy benchmarks."""

from statistics import median, quantiles
from time import perf_counter_ns


def timed_call(fn, *args):
    """The caller must return a ready result, including any device synchronization."""
    start = perf_counter_ns()
    result = fn(*args)
    return result, (perf_counter_ns() - start) / 1e6


def summarize_ms(samples):
    return {
        "samples_ms": samples,
        "median_ms": median(samples),
        "p95_ms": quantiles(samples, n=100, method="inclusive")[94],
    }
