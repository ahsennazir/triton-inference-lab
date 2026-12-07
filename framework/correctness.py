"""Correctness checks of a kernel output against a kernel-provided reference.

Tolerances are per dtype (never one universal value): shared defaults live in
``framework.config.SHARED``, and a kernel overrides them when its numerics require it.
"""

from __future__ import annotations

from typing import Any

import torch

from framework.config import SHARED


class ToleranceError(KeyError):
    """Raised when no tolerance is declared for the dtype under test."""


def tolerance_for(config: dict[str, Any], dtype_name: str) -> dict[str, float]:
    """Kernel CONFIG["tolerances"][dtype] if present, else the shared per-dtype default."""
    tol = config.get("tolerances", {}).get(dtype_name) or SHARED["tolerances"].get(dtype_name)
    if tol is None:
        raise ToleranceError(
            f"no tolerance declared for dtype '{dtype_name}' "
            f"(shared: {sorted(SHARED['tolerances'])}; add it to SHARED or the kernel CONFIG)"
        )
    return {"atol": float(tol["atol"]), "rtol": float(tol["rtol"])}


def compare(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float,
    rtol: float,
    reference: str,
) -> dict[str, Any]:
    """Element-wise check |actual - expected| <= atol + rtol * |expected| (torch.isclose semantics).

    Errors are computed in float64 so low-precision outputs do not distort them.
    """
    if actual.shape != expected.shape:
        raise ValueError(f"shape mismatch: kernel {tuple(actual.shape)} vs reference {tuple(expected.shape)}")

    a = actual.detach().to(torch.float64)
    e = expected.detach().to(torch.float64)
    abs_err = (a - e).abs()
    rel_err = abs_err / e.abs().clamp_min(torch.finfo(torch.float64).tiny)
    finite = bool(torch.isfinite(a).all())
    passed = finite and bool(torch.isclose(a, e, atol=atol, rtol=rtol).all())

    return {
        "passed": passed,
        "all_finite": finite,
        "max_abs_error": abs_err.max().item(),
        "max_rel_error": rel_err.max().item(),
        "mismatched_elements": int((~torch.isclose(a, e, atol=atol, rtol=rtol)).sum()),
        "total_elements": a.numel(),
        "tolerance": {"atol": atol, "rtol": rtol, "rule": "|a - e| <= atol + rtol * |e|"},
        "reference": reference,
        "output_dtype": str(actual.dtype).removeprefix("torch."),
        "output_shape": list(actual.shape),
    }
