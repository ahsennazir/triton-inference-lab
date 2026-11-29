
import torch
import torch.nn.functional as F
import time

from kernels.gemm.gemm_basic import triton_linear
from experiments.configs.settings import set_seed

set_seed()

device = "cuda"

# M, K, N
# Y = X @ W.T + bias
experiments = {
    "Q projection":   (32, 512, 512),
    "K projection":   (32, 512, 128),
    "V projection":   (32, 512, 128),
    "O projection":   (32, 512, 512),
    "Gate projection": (32, 512, 1536),
    "Up projection":   (32, 512, 1536),
    "Down projection": (32, 1536, 512),
}


def benchmark(fn, warmup=10, iterations=100):
    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()

    start = time.perf_counter()

    for _ in range(iterations):
        fn()

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    return elapsed * 1000 / iterations


print(f"{'Operation':<18} {'PyTorch (us)':>14} {'Triton (us)':>14} {'Ratio':>10}")
print("-" * 62)

for name, (M, K, N) in experiments.items():

    x = torch.randn(M, K, device=device)
    weight = torch.randn(N, K, device=device)
    bias = torch.randn(N, device=device)

    def pytorch_fn():
        return F.linear(x, weight, bias)

    def triton_fn():
        return triton_linear(x, weight, bias)

    # Correctness check
    reference = pytorch_fn()
    output = triton_fn()
    torch.cuda.synchronize()

    torch.testing.assert_close(
        output, reference, rtol=1e-3, atol=1e-3
    )

    # Benchmark
    pytorch_ms = benchmark(pytorch_fn)
    triton_ms = benchmark(triton_fn)

    pytorch_us = pytorch_ms * 1000
    triton_us = triton_ms * 1000
    ratio = triton_ms / pytorch_ms

    print(
        f"{name:<18} "
        f"{pytorch_us:>14.2f} "
        f"{triton_us:>14.2f} "
        f"{ratio:>9.2f}x"
    )

print("\nAll correctness checks passed.")
