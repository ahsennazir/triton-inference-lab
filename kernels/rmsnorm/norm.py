import torch
import triton
import triton.language as tl


@triton.jit
def rmsnorm_kernel(N, Y, W, H, BLOCK_SIZE: tl.constexpr, eps: tl.constexpr):
    # One program per row: rows = B (decode) or B*S (prefill), each of length H.
    row = tl.program_id(0)

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < H
    offsets = row * H + cols

    # Compute in float32 throughout; the store casts back to Y's dtype.
    N_values = tl.load(N + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)  # shape (H,)

    # Squares
    squares = N_values*N_values

    # Sum
    sum_ = tl.sum(squares)

    avg = sum_ / H

    # Under root
    sqrt = tl.sqrt(avg + eps)

    # Divide each, scale by weight (cast to Y's dtype on store)
    tl.store(Y + offsets, weight*(N_values/(sqrt)), mask=mask)


def run_rmsnorm(input_, output, weight, block_size=16, eps=1e-6, num_warps=4):
    """Launch the kernel. Hot path: no validation here, call check_supported() once beforehand."""
    H = input_.shape[-1]
    grid = (input_.numel() // H,)
    return rmsnorm_kernel[grid](input_, output, weight, H, block_size, eps, num_warps=num_warps)


def check_supported(input_: torch.Tensor, weight: torch.Tensor, block_size: int) -> None:
    """Reject inputs this kernel does not handle.

    Each row is reduced by a single program, so the whole row must fit in one block.
    """
    if not input_.is_cuda or not input_.is_contiguous():
        raise ValueError("rmsnorm: input must be a contiguous CUDA tensor")
    if block_size <= 0 or block_size & (block_size - 1):
        raise ValueError(f"rmsnorm: block_size must be a power of two, got {block_size}")
    H = input_.shape[-1]
    if H > block_size:
        raise ValueError(f"rmsnorm: hidden dim {H} exceeds block_size {block_size}; one program must cover a row")
    if weight.shape != (H,) or weight.dtype != input_.dtype or weight.device != input_.device:
        raise ValueError(f"rmsnorm: weight must be {input_.dtype} of shape ({H},) on {input_.device}")


REFERENCE = (
    "torch.nn.functional.rms_norm(x.float(), (H,), weight.float(), eps)  "
    "[PyTorch, float32; weight of shape (H,); not cast back to input dtype]"
)


def rmsnorm_reference(input_: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    H = input_.shape[-1]
    return torch.nn.functional.rms_norm(input_.float(), (H,), weight.float(), eps)


def rmsnorm_torch_native(input_: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Torch Native: PyTorch's built-in rms_norm in the input dtype."""
    return torch.nn.functional.rms_norm(input_, (input_.shape[-1],), weight, eps)


def rmsnorm_torch_eager(input_: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Torch Eager: RMSNorm written out in eager PyTorch ops, as in Hugging Face's LlamaRMSNorm.

    Computes in float32 and casts back to the input dtype before scaling; one kernel per op.
    """
    x = input_.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return weight * x.to(input_.dtype)
