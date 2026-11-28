<p align="center">
  <img src="docs/banner.jpeg" alt="Triton Inference Lab" width="100%">
</p>

# Triton Inference Lab

GPU kernel engineering and performance research for transformer inference, built with [Triton](https://github.com/triton-lang/triton).

> Can workload-aware and hardware-aware Triton kernel specialization improve transformer inference performance over established GPU implementations while maintaining numerical accuracy?

The lab implements, profiles and benchmarks inference kernels against strong baselines (PyTorch, cuBLAS/cuBLASLt, FlashAttention), with a first focus on **small-M GEMM for autoregressive decoding**. It does not assume Triton wins: the aim is to measure where it helps, explain why, and document where it doesn't.

## Kernels

| Module | Focus |
| --- | --- |
| GEMM / GEMV | Small-M (1–64) matmul for decode workloads |
| RMSNorm | Reduction strategies, block sizing |
| RoPE | Vectorized memory access, fused vs. standalone |
| SwiGLU | Elementwise fusion, intermediate elimination |
| Attention | Tiled attention, online softmax, prefill vs. decode |
| Fusion | Combined ops, launch and memory-traffic overhead |

## Quickstart

```bash
pip install -e ".[dev]"
pytest
python experiments/examples/benchmark_torch_vs_triton.py
```

Requires Python 3.10+ and a CUDA-capable GPU.

## Docs

- [Project specification](PROJECT_SPEC.md)
- [Methodology](docs/methodology.md) · [Architecture](docs/architecture.md) · [Hardware](docs/hardware.md) · [Research questions](docs/research_questions.md)

## License

[MIT](LICENSE)
