<p align="center">
  <img src="docs/banner.jpeg" alt="Triton Inference Lab" width="100%">
</p>

# Triton Inference Lab

GPU kernel engineering and performance research for transformer inference, built with [Triton](https://github.com/triton-lang/triton).

> Can runtime-context-aware selection among pre-optimised Triton kernels improve end-to-end LLM decode performance over strong static, shape-keyed and compiler-generated baselines?

---

**🚧 In active development: kernels are being forged, one warp at a time.**

### Now developing: RMSNorm kernel (LLM-inference variant) for low-end GPUs

$$
y_i = \gamma_i \cdot \frac{x_i}{\sqrt{\dfrac{1}{H}\sum_{j=1}^{H} x_j^{2} + \varepsilon}}
$$

Where:
- $x$: input hidden-state vector.
- $H$: hidden dimension.
- $\varepsilon$: numerical stability constant.
- $\gamma$: learnable scaling vector, with one parameter per hidden dimension.

<p align="center">
  <img src="docs/rmsnorm_profile.png" alt="NVIDIA Nsight Systems profile of the RMSNorm workload" width="100%">
  <br>
  <em>NVIDIA Nsight Systems profile report for workload measurement with our custom Triton kernel</em>
</p>

#### Workload specification

| Parameter | Value |
| --- | --- |
| Reference architecture | Qwen3 |
| Hidden dimension ($H$) | 1024 |
| Precision | FP32 for inputs, weights, outputs and all kernel computation |
| Normalisation axis | Last dimension ($H$) |
| $\varepsilon$ | $10^{-6}$ |

#### Input shapes

| Phase | General shape | Benchmarked shape | Description |
| --- | --- | --- | --- |
| Prefill | $(B,\ S,\ H)$ | $(1,\ S,\ 1024)$ | Whole prompt processed at once: $S$ tokens per sequence |
| Decode | $(B,\ H)$ | $(1,\ 1024)$ | One new token per sequence per step |

$B$: batch size · $S$: sequence length · $H$: hidden dimension.

---

## Experimental setup

| Property | Value |
| --- | --- |
| GPU | NVIDIA RTX 2000 Ada Generation |
| Memory | 16 GB |
| Compute capability | 8.9 |
| Streaming multiprocessors (SMs) | 22 |
| Warp size | 32 threads |
| Max warps per SM | 48 |
| Max threads per SM | 1,536 |

---

## Quickstart

```bash
uv sync --extra dev                   # or: pip install -e ".[dev]"
pytest                                # framework unit tests
python -m kernels.rmsnorm.run         # correctness → benchmark → Nsight Systems profile
```

Requires Python 3.10+ and a CUDA-capable GPU. Add `--no-profile` to skip Nsight Systems.

Each run validates the kernel against a PyTorch reference (`torch.nn.functional.rms_norm` in FP32), benchmarks the Triton kernel, PyTorch's built-in `rms_norm` (Torch Native) and an eager-op RMSNorm (Torch Eager) under identical conditions (same inputs, warm-up and 100 independent invocations each, one CUDA-event GPU time per invocation, no profiler attached; mean, std and median reported, plus Estimated Effective Bandwidth (GB/s) from the median; see [Benchmarking](docs/benchmark.md)), profiles 100 separate, isolated invocations of each separately under Nsight Systems (whose per-invocation NVTX ranges give a CPU-side time, reported next to the CUDA-event GPU time), and writes a `metadata.json` (git commit, configuration hash, environment, results) to `artifacts/<kernel>/<commit>_<config_hash>/`. In the timeline each invocation has its own NVTX range, `<impl>_invocation_<i>`, inside `torch_native_measured_workload` (blue), `torch_eager_measured_workload` (grey) and `triton_measured_workload` (green). See [Experiment framework](docs/framework.md).

## Repository layout

```text
framework/     shared experiment infrastructure: config, correctness, benchmark, profiling, metadata
kernels/       Triton kernels, one directory per operation (config.py, implementation, run.py)
tests/         unit tests
experiments/   exploratory scripts and examples
docs/          methodology, hardware, research scope, framework reference
artifacts/     generated experiment results (git-ignored)
```

## Roadmap

| Module | Focus | Status |
| --- | --- | --- |
| RMSNorm | Reduction strategies, block sizing | In progress |
| GEMM / GEMV | Small-M (1–64) matmul for decode workloads | Planned |
| RoPE | Vectorised memory access, fused vs. standalone | Planned |
| SwiGLU | Elementwise fusion, intermediate elimination | Planned |
| Attention | Tiled attention, online softmax, prefill vs. decode | Planned |
| Fusion | Combined ops, launch and memory-traffic overhead | Planned |

## Documentation

- [Project specification](PROJECT_SPEC.md) · [Research scope](docs/research_scope.md) · [Research questions](docs/research_questions.md)
- [Experiment framework](docs/framework.md) · [Methodology](docs/methodology.md) · [Architecture](docs/architecture.md) · [Hardware](docs/hardware.md)

## License

[MIT](LICENSE)
