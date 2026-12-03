import triton
import triton.language as tl
import torch
import matplotlib.pyplot as plt
from time import time

torch.manual_seed(42)

@triton.jit
def rmsnorm_kernel(N, Y, N_ELEMENTS, BLOCK_SIZE: tl.constexpr, eps: tl.constexpr):
    p_id = tl.program_id(0)
    offsets = p_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask = offsets < N_ELEMENTS
    
    N_values = tl.load(N + offsets, mask=mask, other=0.0)
    
    # Squares
    squares = N_values*N_values

    # Sum
    sum_ = tl.sum(squares)

    avg = sum_ / N_ELEMENTS

    # Under root
    sqrt = tl.sqrt(avg) + eps

    # Divide each
    tl.store(Y + offsets, N_values/(sqrt), mask=mask)


if __name__ == "__main__":
    input_size = (16,)
    batch_size = 1
    block_size = 16

    input_ = torch.randn(input_size, device='cuda', dtype=torch.float32)

    output = torch.empty_like(input_, dtype=torch.float32, device="cuda")

    grid = (triton.cdiv(input_.numel(), block_size),)

    compiled = rmsnorm_kernel[grid](
        input_, output, input_.numel(), block_size, 1e-6
    )

    print("Registers per thread:", compiled.n_regs)
    print("Shared memory:", compiled.metadata.shared)
    print("Spilled registers:", compiled.n_spills)
    print("Number of warps:", compiled.metadata.num_warps)


    print("INPUT:", input_)

    print("OUTPUT:", output)