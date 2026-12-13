"""Experiment configuration.

Two layers:

* ``SHARED``: settings common to every kernel experiment (device, seed, benchmark,
  profiling, correctness tolerances). Defined once, here.
* ``CONFIG``: a minimal, flat dict in ``kernels/<name>/config.py`` holding only what is
  specific to that kernel, e.g.::

      CONFIG = {"input_shape": (1, 2048), "dtype": "float32", "block_size": 2048, ...}

  ``input_shape`` and ``dtype`` are required; every other key is the kernel's own.

The config hash covers both layers, because both determine the result.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import torch

SHARED: dict[str, Any] = {
    "device": "cuda",
    "seed": 42,
    "benchmark": {
        "warmup_iterations": 20,
        "measurement_iterations": 100,  # independent invocations timed per implementation
        # Spin-kernel length enqueued before each timed invocation so host launch latency stays
        # outside the CUDA-event interval (~0.8 ms at 2.5 GHz; see framework/benchmark.py).
        "sleep_cycles": 2_000_000,
    },
    "profiling": {
        "enabled": True,
        "trace": ["cuda", "osrt", "nvtx"],
        "cuda_memory_usage": True,
        "gpu_metrics": False,  # needs hardware-counter permissions (unavailable on RunPod)
    },
    # Defaults per dtype, roughly a few units of output rounding for O(1) values against a
    # float32 reference. A kernel whose numerics need different bounds (long reductions,
    # matmul accumulation) overrides them with a "tolerances" key in its CONFIG.
    "tolerances": {
        "float32": {"atol": 1e-6, "rtol": 1e-5},
        "float16": {"atol": 1e-5, "rtol": 1e-3},
        "bfloat16": {"atol": 1e-5, "rtol": 1.6e-2},
    },
}

# Implementations compared in every experiment, in profiling order. Presentation only (NVTX
# ranges, plots), so it is kept out of SHARED: changing a label or colour must not change the
# config hash. Keys are the NVTX range prefixes: ``<name>:<key>_{warmup,measured_workload,invocation_<i>}``.
IMPLEMENTATIONS: dict[str, dict[str, str]] = {
    "torch_native": {"label": "Torch Native", "color": "#3B82F6", "role": "built-in optimized operator"},
    "torch_eager": {"label": "Torch Eager", "color": "#64748B", "role": "reference implementation"},
    "triton": {"label": "Triton Ours", "color": "#16A34A", "role": "our custom implementation"},
}


def nvtx_color(key: str) -> int:
    """IMPLEMENTATIONS colour as the 0xRRGGBB int nvtx accepts (hex strings need matplotlib)."""
    return int(IMPLEMENTATIONS[key]["color"].lstrip("#"), 16)


REQUIRED_KERNEL_KEYS = ("input_shape", "dtype")

_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
    "int8": torch.int8,
    "int32": torch.int32,
}


class ConfigError(ValueError):
    """Raised when an experiment configuration is malformed."""


def validate_config(config: dict[str, Any], shared: dict[str, Any] = SHARED) -> None:
    for key in REQUIRED_KERNEL_KEYS:
        if key not in config:
            raise ConfigError(f"kernel CONFIG is missing required key '{key}'")
    resolve_dtype(config["dtype"])

    bench = shared["benchmark"]
    for key in ("warmup_iterations", "measurement_iterations", "sleep_cycles"):
        if not isinstance(bench[key], int) or bench[key] < 1:
            raise ConfigError(f"SHARED['benchmark']['{key}'] must be a positive int")


def resolve_dtype(name: str) -> torch.dtype:
    try:
        return _DTYPES[name]
    except KeyError:
        raise ConfigError(f"unsupported dtype '{name}'; expected one of {sorted(_DTYPES)}") from None


def canonical_json(obj: Any) -> str:
    """Deterministic serialisation: sorted keys, tuples become lists, no whitespace."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(config: dict[str, Any], shared: dict[str, Any] = SHARED, length: int = 8) -> str:
    """Short SHA-256 over kernel CONFIG + SHARED. Any parameter change gives a new hash."""
    payload = canonical_json({"kernel": config, "shared": shared})
    return hashlib.sha256(payload.encode()).hexdigest()[:length]
