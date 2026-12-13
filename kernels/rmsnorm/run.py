"""RMSNorm experiment entry point.

    python -m kernels.rmsnorm.run               # correctness + benchmark + nsys profile
    python -m kernels.rmsnorm.run --no-profile  # skip profiling
"""

import sys

import torch

from framework.config import SHARED, resolve_dtype
from framework.runner import Workload, main
from kernels.rmsnorm.config import CONFIG
from kernels.rmsnorm.norm import (
    REFERENCE,
    check_supported,
    rmsnorm_reference,
    rmsnorm_torch_eager,
    rmsnorm_torch_native,
    run_rmsnorm,
)


def build(config: dict) -> Workload:
    k = config
    x = torch.randn(k["input_shape"], dtype=resolve_dtype(k["dtype"]), device=SHARED["device"])
    y = torch.empty_like(x)
    # gamma: one parameter per hidden dimension, in the input dtype, initialised to ones.
    weight = torch.ones(x.shape[-1], dtype=x.dtype, device=x.device)
    check_supported(x, weight, k["block_size"])

    def run() -> torch.Tensor:
        run_rmsnorm(x, y, weight, k["block_size"], k["eps"], k["num_warps"])
        return y

    def kernel_info() -> dict:
        compiled = run_rmsnorm(x, y, weight, k["block_size"], k["eps"], k["num_warps"])
        return {
            "registers_per_thread": compiled.n_regs,
            "spilled_registers": compiled.n_spills,
            "shared_memory_bytes": compiled.metadata.shared,
            "num_warps": compiled.metadata.num_warps,
            "grid": [x.numel() // x.shape[-1]],
        }

    return Workload(
        run=run,
        reference=lambda: rmsnorm_reference(x, weight, k["eps"]),
        reference_description=REFERENCE,
        kernel_info=kernel_info,
        torch_native=lambda: rmsnorm_torch_native(x, weight, k["eps"]),
        torch_eager=lambda: rmsnorm_torch_eager(x, weight, k["eps"]),
        # Logical traffic, identical for every implementation: read x once, read weight once,
        # write y (same shape/dtype as x) once. Intermediates of multi-kernel implementations
        # (e.g. Torch Eager's x**2, mean, rsqrt) are deliberately not counted.
        bytes_transferred=2 * x.numel() * x.element_size() + weight.numel() * weight.element_size(),
        bytes_assumption="read input x once + read weight once + write output (shape and dtype of x) once; "
        "intermediate tensors not counted",
    )


if __name__ == "__main__":
    sys.exit(main(CONFIG, build, module=__spec__.name))
