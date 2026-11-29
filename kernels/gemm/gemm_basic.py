
import torch
import triton
import triton.language as tl


@triton.jit
def linear_kernel(
    X, W, B, Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(triton.cdiv(K, BLOCK_K)):
        k_offsets = k * BLOCK_K + ks

        x = tl.load(
            X + rows[:, None] * K + k_offsets[None, :],
            mask=(rows[:, None] < M) & (k_offsets[None, :] < K),
            other=0.0,
        )

        w = tl.load(
            W + cols[:, None] * K + k_offsets[None, :],
            mask=(cols[:, None] < N) & (k_offsets[None, :] < K),
            other=0.0,
        )

        acc += tl.dot(x, tl.trans(w), input_precision="ieee")

    if B is not None:
        bias = tl.load(B + cols, mask=cols < N, other=0.0)
        acc += bias[None, :]

    tl.store(
        Y + rows[:, None] * N + cols[None, :],
        acc,
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )


def triton_linear(x, weight, bias=None):
    # Flatten leading dimensions into M
    input_shape = x.shape
    K = input_shape[-1]
    M = x.numel() // K
    N = weight.shape[0]

    x = x.contiguous()
    weight = weight.contiguous()

    if bias is not None:
        bias = bias.contiguous()

    output = torch.empty(
        (M, N), device=x.device, dtype=x.dtype
    )

    BLOCK_M = 32
    BLOCK_N = 64
    BLOCK_K = 32

    linear_kernel[(triton.cdiv(M, BLOCK_M),
                    triton.cdiv(N, BLOCK_N))](
        x, weight, bias, output,
        M, N, K,
        BLOCK_M, BLOCK_N, BLOCK_K,
    )

    return output.view(*input_shape[:-1], N)


# ---------------------------------------------------------
# Correctness test
# ---------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(42)

    device = "cuda"

    batch_size = 2
    sequence_length = 16
    in_features = 512
    out_features = 1536

    x = torch.randn(
        batch_size, sequence_length, in_features,
        device=device, dtype=torch.float32
    )

    weight = torch.randn(
        out_features, in_features,
        device=device, dtype=torch.float32
    )

    bias = torch.randn(
        out_features, device=device, dtype=torch.float32
    )

    reference = torch.nn.functional.linear(x, weight, bias)
    output = triton_linear(x, weight, bias)

    print("Reference:", reference.shape)
    print("Triton:", output.shape)

    torch.testing.assert_close(
        output, reference, rtol=1e-3, atol=1e-3
    )

    print("Correctness: PASSED")
    print(
        "Max absolute error:",
        (output - reference).abs().max().item()
    )
