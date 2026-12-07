"""Benchmark engine: steady-state latency of a kernel launch, measured without a profiler attached.

Two measurements are reported and must not be confused:

* ``kernel``     GPU execution time per launch. ``calls_per_sample`` launches are captured
                 into a CUDA graph and replayed back-to-back between two CUDA events, so
                 host-side Python/launch overhead is excluded. Each sample is the replay
                 time divided by ``calls_per_sample``. If graph capture is not possible the
                 engine falls back to CUDA events around single launches and records that.
* ``end_to_end`` Host wall-clock time of one call followed by ``torch.cuda.synchronize()``:
                 Python wrapper + Triton launcher + kernel execution + synchronisation.

Both run after ``warmup_iterations`` un-timed calls, so JIT compilation and autotuning are
never part of a sample. Caches are warm: inputs stay resident in L2 between iterations.
"""

from __future__ import annotations

import os
import statistics
import time
from typing import Any, Callable

import torch

PROFILE_CHILD_ENV = "TIL_PROFILE_CHILD"


class ProfilerActiveError(RuntimeError):
    """Raised when a benchmark is attempted while Nsight Systems is attached."""


def under_profiler() -> bool:
    """True when this process runs under Nsight Systems (or was launched as a profiling child)."""
    if os.environ.get(PROFILE_CHILD_ENV) == "1":
        return True
    if "NSYS_SESSION_TEMP_DIR" in os.environ:
        return True
    return "nsight" in os.environ.get("CUDA_INJECTION64_PATH", "").lower()


def summarize(samples_us: list[float]) -> dict[str, Any]:
    return {
        "unit": "us",
        "samples": len(samples_us),
        "median": statistics.median(samples_us),
        "mean": statistics.fmean(samples_us),
        "std": statistics.stdev(samples_us) if len(samples_us) > 1 else 0.0,
        "min": min(samples_us),
        "max": max(samples_us),
    }


def _kernel_time_graph(fn: Callable[[], Any], iterations: int, calls_per_sample: int) -> list[float]:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls_per_sample):
            fn()
    graph.replay()  # first replay uploads the graph; keep it out of the samples
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    for start, end in zip(starts, ends):
        start.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()
    return [s.elapsed_time(e) * 1e3 / calls_per_sample for s, e in zip(starts, ends)]


def _kernel_time_events(fn: Callable[[], Any], iterations: int) -> list[float]:
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    for start, end in zip(starts, ends):
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    return [s.elapsed_time(e) * 1e3 for s, e in zip(starts, ends)]


def _end_to_end_time(fn: Callable[[], Any], iterations: int) -> list[float]:
    samples = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1e6)
    return samples


def run_benchmark(
    fn: Callable[[], Any],
    *,
    warmup_iterations: int,
    measurement_iterations: int,
    calls_per_sample: int = 20,
    allow_under_profiler: bool = False,
) -> dict[str, Any]:
    """Warm up ``fn`` then measure kernel-only and end-to-end latency.

    ``fn`` must launch the kernel into pre-allocated buffers (no allocation per call),
    which is also what makes CUDA-graph capture possible.
    """
    if under_profiler() and not allow_under_profiler:
        raise ProfilerActiveError(
            "Nsight Systems is attached to this process; benchmark timings would include "
            "profiler overhead. Run the experiment without nsys (the framework launches "
            "profiling separately) or pass --benchmark-under-profiler to override."
        )

    for _ in range(warmup_iterations):
        fn()
    torch.cuda.synchronize()

    try:
        kernel_samples = _kernel_time_graph(fn, measurement_iterations, calls_per_sample)
        kernel_method = {
            "method": "cuda_graph_replay",
            "calls_per_sample": calls_per_sample,
            "description": "CUDA events around a CUDA-graph replay of back-to-back launches, "
            "divided by calls_per_sample; excludes host launch overhead",
        }
    except Exception as exc:  # graph capture unsupported for this workload
        torch.cuda.synchronize()
        kernel_samples = _kernel_time_events(fn, measurement_iterations)
        kernel_method = {
            "method": "cuda_events_per_launch",
            "calls_per_sample": 1,
            "description": "CUDA events around a single launch; may include launch gaps "
            "when the kernel is shorter than host launch overhead",
            "graph_capture_error": repr(exc),
        }

    end_to_end_samples = _end_to_end_time(fn, measurement_iterations)

    return {
        "kind": "benchmark",
        "under_profiler": under_profiler(),
        "warmup_iterations": warmup_iterations,
        "measurement_iterations": measurement_iterations,
        "cache_state": "warm",
        "kernel": {**kernel_method, **summarize(kernel_samples)},
        "end_to_end": {
            "method": "host_wall_clock",
            "description": "time.perf_counter around one call + torch.cuda.synchronize(); "
            "includes Python dispatch, Triton launcher, kernel and sync",
            **summarize(end_to_end_samples),
        },
    }
