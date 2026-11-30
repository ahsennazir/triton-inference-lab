<p align="center">
  <img src="docs/banner.jpeg" alt="Triton Inference Lab" width="100%">
</p>

# Triton Inference Lab

GPU kernel engineering and performance research for transformer inference, built with [Triton](https://github.com/triton-lang/triton).

> Can runtime-context-aware selection among pre-optimised Triton kernels improve end-to-end LLM decode performance over strong static, shape-keyed and compiler-generated baselines?

The lab implements, profiles and benchmarks inference kernels against strong baselines (PyTorch, cuBLAS/cuBLASLt, FlashAttention), with a first investigation into **decode attention under ragged KV lengths**: whether the KV-length distribution within a batch changes the optimal execution strategy when shape-based selection cannot tell the batches apart. See the [research scope](docs/research_scope.md). It does not assume Triton wins: the aim is to measure where it helps, explain why, and document where it doesn't.

## Design

Each experiment flows through four stages:

| Stage | Location | Role |
| --- | --- | --- |
| 1. Model loading | `utils/model_loader.py` | Load model, tokenizer, weights and config |
| 2. Experiment selection | `experiments/` | Choose the operation to replace (e.g. `nn.Linear` / GEMM) |
| 3. Kernel integration | `kernels/` | Retrieve and connect the Triton implementation |
| 4. Experiment execution | `benchmarks/`, `profiling/`, `reports/` | Execute, validate, benchmark and profile |

The experiment decides **what** computation gets replaced; the kernel decides **how** it executes.

For example: load **Qwen3-4B** → replace **`nn.Linear`** → plug in **`gemm_kernel.py`** → compare original PyTorch against Triton.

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

- [Project specification](PROJECT_SPEC.md) · [Research scope](docs/research_scope.md)
- [Methodology](docs/methodology.md) · [Architecture](docs/architecture.md) · [Hardware](docs/hardware.md) · [Research questions](docs/research_questions.md)

## License

[MIT](LICENSE)
