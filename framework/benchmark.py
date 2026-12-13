"""Benchmark engine: per-invocation latency of one implementation, measured without a profiler attached.

Every sample is one independent, complete invocation of ``fn``: the device is idle before it
starts and ``fn`` has fully finished before the next one is enqueued. Three measurements are
reported per implementation and must not be confused:

* ``gpu``        GPU execution time of one invocation: a CUDA event recorded on the current
                 stream before ``fn()`` and one after, read with ``elapsed_time`` once the end
                 event has completed. Every kernel ``fn`` launches on that stream (one Triton
                 kernel, or however many kernels a PyTorch op dispatches internally) lies
                 between the two events, so all of them are included.

                 Host launch latency is kept out of the interval: before the start event a
                 ``torch.cuda._sleep`` spin kernel is enqueued, so the GPU is still busy while
                 the host records the start event, launches ``fn`` and records the end event.
                 When the spin ends the whole invocation is already queued and runs
                 back-to-back. A sample whose start event had already completed by the time
                 the end event was enqueued (the spin was too short) is counted in
                 ``host_bound_samples``; it may include launch gaps.
* ``gpu_with_launch_gaps``
                 The same CUDA-event pair, but **without** the spin kernel: the invocation runs
                 as it would in real use, starting from an idle GPU. The interval therefore also
                 contains the time the GPU waits for the host: launching the first kernel after
                 the start event and, for multi-kernel implementations (PyTorch), launching each
                 following kernel. It does not penalise single-kernel implementations relative
                 to the real cost of multi-kernel ones. Not inflated by a profiler.
* ``end_to_end`` Host wall-clock time of one call followed by ``torch.cuda.synchronize()``:
                 Python wrapper + launcher(s) + GPU execution + synchronisation.

Both run after ``warmup_iterations`` un-timed calls, so JIT compilation, autotuning and
allocator growth are never part of a sample. Caches are warm: inputs stay resident in L2.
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
        "mean": statistics.fmean(samples_us),
        "std": statistics.stdev(samples_us) if len(samples_us) > 1 else 0.0,
        "median": statistics.median(samples_us),
        "min": min(samples_us),
        "max": max(samples_us),
    }


def effective_bandwidth(
    bytes_transferred: int,
    median_us: float,
    assumption: str | None = None,
    time_basis: str = "median GPU time (cuda_events_per_invocation)",
) -> dict[str, Any]:
    """Estimated Effective Bandwidth (GB/s): logical bytes / median GPU execution time.

    ``bytes_transferred`` is the workload's *logical* memory traffic (each tensor counted once),
    not measured DRAM traffic. The time is the total GPU execution time of one invocation,
    computation included; no attempt is made to isolate memory-transfer time. The same bytes
    and formula are applied to every implementation, so the values are directly comparable
    (and are proportional to 1 / median latency).
    """
    median_ms = median_us / 1e3
    return {
        "label": "Estimated Effective Bandwidth (GB/s)",
        "unit": "GB/s",
        "value": bytes_transferred / (median_ms * 1e6),
        "bytes_transferred": bytes_transferred,
        "time_basis": time_basis,
        "median_ms": median_ms,
        "formula": "bytes_transferred / (median_ms * 1e6)",
        "assumption": assumption,
        "note": "Logical traffic over total GPU execution time (compute included); not measured DRAM bandwidth.",
    }


def _gpu_time(fn: Callable[[], Any], iterations: int, sleep_cycles: int) -> tuple[list[float], int]:
    """One CUDA-event pair per invocation; returns (samples in us, host-bound sample count).

    ``sleep_cycles > 0`` enqueues a spin kernel first, hiding host launch latency (``gpu``);
    ``sleep_cycles == 0`` starts from an idle GPU, so launch gaps are included
    (``gpu_with_launch_gaps``) and the host-bound count is not meaningful (always 0).
    """
    samples, host_bound = [], 0
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iterations):
        torch.cuda.synchronize()        # previous invocation fully retired; device idle
        if sleep_cycles:
            torch.cuda._sleep(sleep_cycles)  # keep the GPU busy while the invocation is enqueued
        start.record()
        fn()
        end.record()
        if sleep_cycles and start.query():  # GPU reached `start` before the host finished enqueueing
            host_bound += 1
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1e3)
    torch.cuda.synchronize()
    return samples, host_bound


def _end_to_end_time(fn: Callable[[], Any], iterations: int) -> list[float]:
    samples = []
    for _ in range(iterations):
        torch.cuda.synchronize()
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
    sleep_cycles: int = 2_000_000,
    allow_under_profiler: bool = False,
) -> dict[str, Any]:
    """Warm up ``fn``, then time ``measurement_iterations`` independent invocations of it.

    ``fn`` is one complete invocation of the implementation (e.g. a Triton launch into
    pre-allocated buffers, or a PyTorch op call). Every implementation compared in one
    experiment goes through this function with the same arguments.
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

    gpu_samples, host_bound = _gpu_time(fn, measurement_iterations, sleep_cycles)
    gaps_samples, _ = _gpu_time(fn, measurement_iterations, 0)
    end_to_end_samples = _end_to_end_time(fn, measurement_iterations)

    return {
        "warmup_iterations": warmup_iterations,
        "measurement_iterations": measurement_iterations,
        "cache_state": "warm",
        "gpu": {
            "method": "cuda_events_per_invocation",
            "description": "CUDA events around one complete invocation (all kernels it launches on "
            "the stream), enqueued behind a spin kernel so host launch latency is excluded; "
            "device synchronised between invocations",
            "sleep_cycles": sleep_cycles,
            "host_bound_samples": host_bound,
            **summarize(gpu_samples),
            "samples_us": gpu_samples,
        },
        "gpu_with_launch_gaps": {
            "method": "cuda_events_per_invocation_no_spin",
            "description": "CUDA events around one complete invocation started from an idle GPU (no "
            "spin kernel): includes the GPU waiting for the host to launch each kernel, as in "
            "real use; device synchronised between invocations",
            **summarize(gaps_samples),
            "samples_us": gaps_samples,
        },
        "end_to_end": {
            "method": "host_wall_clock",
            "description": "time.perf_counter around one call + torch.cuda.synchronize(); "
            "includes Python dispatch, launcher(s), GPU execution and sync",
            **summarize(end_to_end_samples),
            "samples_us": end_to_end_samples,
        },
    }
