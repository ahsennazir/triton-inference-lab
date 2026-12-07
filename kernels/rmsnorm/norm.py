import torch
import triton
import triton.language as tl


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
    sqrt = tl.sqrt(avg + eps)

    # Divide each
    tl.store(Y + offsets, N_values/(sqrt), mask=mask)


def run_rmsnorm(input_, output, block_size=16, eps=1e-6, num_warps=4):
    """Launch the kernel. Hot path: no validation here, call check_supported() once beforehand."""
    grid = (triton.cdiv(input_.numel(), block_size),)
    return rmsnorm_kernel[grid](input_, output, input_.numel(), block_size, eps, num_warps=num_warps)


def check_supported(input_: torch.Tensor, block_size: int) -> None:
    """Reject inputs this kernel does not normalise correctly.

    Each program reduces only its own BLOCK_SIZE slice but divides by the *total* element
    count, and rows are not distinguished. The result is RMSNorm over the last dim only
    when the whole tensor is a single row handled by a single program.
    """
    if not input_.is_cuda or not input_.is_contiguous():
        raise ValueError("rmsnorm: input must be a contiguous CUDA tensor")
    if block_size <= 0 or block_size & (block_size - 1):
        raise ValueError(f"rmsnorm: block_size must be a power of two, got {block_size}")
    rows = input_.numel() // input_.shape[-1]
    if rows != 1:
        raise ValueError(
            f"rmsnorm: shape {tuple(input_.shape)} has {rows} rows; this kernel normalises over all "
            "elements, not per row, so only a single row is supported"
        )
    if input_.shape[-1] > block_size:
        raise ValueError(
            f"rmsnorm: row length {input_.shape[-1]} exceeds block_size {block_size}; partial-block "
            "sums would be divided by the full length"
        )


REFERENCE = (
    "x32 = x.float(); x32 / torch.sqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)  "
    "[PyTorch, float32; not cast back to input dtype]"
)


def rmsnorm_reference(input_: torch.Tensor, eps: float) -> torch.Tensor:
    x = input_.float()
    return x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
