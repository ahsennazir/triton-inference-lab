
import gc
import time

import torch
import triton
import triton.language as tl


@triton.jit
def vector_add_kernel(
    A,
    B,
    C,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    a = tl.load(A + offsets, mask=mask, other=0)
    b = tl.load(B + offsets, mask=mask, other=0)

    c = a + b

    tl.store(C + offsets, c, mask=mask)


def triton_add(A, B, block_size=256):
    N = A.numel()
    C = torch.empty_like(A)

    grid = (triton.cdiv(N, block_size),)

    vector_add_kernel[grid](
        A,
        B,
        C,
        N,
        BLOCK_SIZE=block_size,
    )

    return C


def benchmark_cpu(fn, warmup=5, repetitions=20):
    for _ in range(warmup):
        result = fn()

    del result

    start = time.perf_counter()

    for _ in range(repetitions):
        result = fn()

    elapsed = time.perf_counter() - start

    del result

    return (elapsed / repetitions) * 1000


def benchmark_gpu(fn, warmup=20, repetitions=100):
    for _ in range(warmup):
        result = fn()

    torch.cuda.synchronize()
    del result

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()

    for _ in range(repetitions):
        result = fn()

    end.record()
    torch.cuda.synchronize()

    average_ms = start.elapsed_time(end) / repetitions

    del result

    return average_ms


def calculate_bandwidth(N, milliseconds):
    # FP32 vector addition:
    # 4 bytes read from A
    # 4 bytes read from B
    # 4 bytes written to C
    total_bytes = 12 * N

    return total_bytes / (milliseconds * 1e6)


def main():
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Triton:", triton.__version__)
    print()

    sizes = [
        1_000_000,
        10_000_000,
        50_000_000,
        100_000_000,
    ]

    print(
        f"{'Elements':>12} | "
        f"{'CPU ms':>10} | "
        f"{'Torch GPU ms':>13} | "
        f"{'Triton GPU ms':>14} | "
        f"{'CPU GB/s':>10} | "
        f"{'Torch GB/s':>11} | "
        f"{'Triton GB/s':>12}"
    )

    print("-" * 105)

    for N in sizes:
        gc.collect()
        torch.cuda.empty_cache()

        # Generate inputs once on CPU.
        A_cpu = torch.randn(N, dtype=torch.float32)
        B_cpu = torch.randn(N, dtype=torch.float32)

        # Copy identical inputs to GPU.
        A_gpu = A_cpu.to("cuda")
        B_gpu = B_cpu.to("cuda")

        # Correctness check.
        C_cpu = A_cpu + B_cpu
        C_torch = A_gpu + B_gpu
        C_triton = triton_add(A_gpu, B_gpu)

        torch.testing.assert_close(C_triton, C_torch)

        torch.testing.assert_close(
            C_cpu,
            C_torch.cpu(),
        )

        del C_cpu, C_torch, C_triton

        # Benchmark CPU.
        cpu_ms = benchmark_cpu(
            lambda: A_cpu + B_cpu
        )

        # Benchmark PyTorch GPU.
        torch_ms = benchmark_gpu(c
            lambda: A_gpu + B_gpu
        )

        # Benchmark Triton GPU.
        triton_ms = benchmark_gpu(
            lambda: triton_add(A_gpu, B_gpu)
        )

        # Calculate effective memory bandwidth.
        cpu_bw = calculate_bandwidth(N, cpu_ms)
        torch_bw = calculate_bandwidth(N, torch_ms)
        triton_bw = calculate_bandwidth(N, triton_ms)

        print(
            f"{N:12,d} | "
            f"{cpu_ms:10.4f} | "
            f"{torch_ms:13.4f} | "
            f"{triton_ms:14.4f} | "
            f"{cpu_bw:10.2f} | "
            f"{torch_bw:11.2f} | "
            f"{triton_bw:12.2f}"
        )

        del A_cpu, B_cpu, A_gpu, B_gpu

        gc.collect()
        torch.cuda.empty_cache()

    print("\nAll correctness checks passed.")


if __name__ == "__main__":
    main()
