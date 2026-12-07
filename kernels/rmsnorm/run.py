"""RMSNorm experiment entry point.

    python -m kernels.rmsnorm.run               # correctness + benchmark + nsys profile
    python -m kernels.rmsnorm.run --no-profile  # skip profiling
"""

import sys

import torch
import triton

from framework.config import SHARED, resolve_dtype
from framework.runner import Workload, main
from kernels.rmsnorm.config import CONFIG
from kernels.rmsnorm.norm import REFERENCE, check_supported, rmsnorm_reference, run_rmsnorm


def build(config: dict) -> Workload:
    k = config
    x = torch.randn(k["input_shape"], dtype=resolve_dtype(k["dtype"]), device=SHARED["device"])
    y = torch.empty_like(x)
    check_supported(x, k["block_size"])

    def run() -> torch.Tensor:
        run_rmsnorm(x, y, k["block_size"], k["eps"], k["num_warps"])
        return y

    def kernel_info() -> dict:
        compiled = run_rmsnorm(x, y, k["block_size"], k["eps"], k["num_warps"])
        return {
            "registers_per_thread": compiled.n_regs,
            "spilled_registers": compiled.n_spills,
            "shared_memory_bytes": compiled.metadata.shared,
            "num_warps": compiled.metadata.num_warps,
            "grid": [triton.cdiv(x.numel(), k["block_size"])],
        }

    return Workload(
        run=run,
        reference=lambda: rmsnorm_reference(x, k["eps"]),
        reference_description=REFERENCE,
        kernel_info=kernel_info,
    )


if __name__ == "__main__":
    sys.exit(main(CONFIG, build, module=__spec__.name))
