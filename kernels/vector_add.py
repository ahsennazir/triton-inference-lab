
import torch
import triton
import triton.language as tl


@triton.jit
def vector_add_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0)

    tl.store(out_ptr + offsets, x + y, mask=mask)


def vector_add(x: torch.Tensor, y: torch.Tensor):
    assert x.is_cuda and y.is_cuda
    assert x.shape == y.shape
    assert x.is_contiguous() and y.is_contiguous()

    output = torch.empty_like(x)
    n_elements = x.numel()

    grid = (triton.cdiv(n_elements, 1024),)

    vector_add_kernel[grid](
        x, y, output,
        n_elements,
        BLOCK_SIZE=1024,
    )
    return output


if __name__ == "__main__":
    n = 1_000_003

    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")

    result = vector_add(x, y)
    reference = x + y

    torch.cuda.synchronize()

    torch.testing.assert_close(result, reference)
    print("PASS: Triton vector addition matches PyTorch")
    print(f"Elements: {n:,}")
    print(f"Max absolute error: {(result - reference).abs().max().item():.2e}")
