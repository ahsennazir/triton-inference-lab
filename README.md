<p align="center">
  <img src="docs/banner.jpeg" alt="Triton Inference Lab" width="100%">
</p>

# Triton Inference Lab

GPU kernel engineering and performance research for transformer inference, built with [Triton](https://github.com/triton-lang/triton).

> Can runtime-context-aware selection among pre-optimised Triton kernels improve end-to-end LLM decode performance over strong static, shape-keyed and compiler-generated baselines?

The lab implements, profiles and benchmarks inference kernels against strong baselines (PyTorch, cuBLAS/cuBLASLt, FlashAttention), with a first investigation into **decode attention under ragged KV lengths**: whether the KV-length distribution within a batch changes the optimal execution strategy when shape-based selection cannot tell the batches apart. See the [research scope](docs/research_scope.md). It does not assume Triton wins: the aim is to measure where it helps, explain why, and document where it doesn't.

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
| Precision | BF16 for inputs, weights and all kernel computation |
| Normalisation axis | Last dimension ($H$) |
| $\varepsilon$ | $10^{-6}$ |

#### Input shapes

| Phase | General shape | Benchmarked shape | Description |
| --- | --- | --- | --- |
| Prefill | $(B,\ S,\ H)$ | $(1,\ S,\ 1024)$ | Whole prompt processed at once: $S$ tokens per sequence |
| Decode | $(B,\ H)$ | $(1,\ 1024)$ | One new token per sequence per step |

Where:
- $B$: batch size.
- $S$: sequence length.
- $H$: hidden dimension.

---

## Experimental setup

### Hardware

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

## Experiment framework

Every kernel is benchmarked, validated, profiled and documented by one shared framework. Kernels contribute only their implementation and configuration.

```text
framework/                 shared, kernel-agnostic
├── config.py              SHARED settings, validation, dtype resolution, config hashing
├── correctness.py         kernel output vs. reference, per-dtype tolerances
├── benchmark.py           warm-up + CUDA-event timing (kernel-only and end-to-end)
├── profiling.py           Nsight Systems launch + `nsys stats` summaries
├── metadata.py            git / environment / GPU provenance, artifact directories
└── runner.py              the experiment workflow (`Workload`, `main`)
kernels/<name>/
├── config.py              CONFIG: minimal kernel-specific parameters
├── <impl>.py              Triton kernel, launcher, PyTorch reference
└── run.py                 build(config) -> Workload; calls framework.runner.main
artifacts/<name>/          generated, git-ignored
```

### Running an experiment

```bash
python -m kernels.rmsnorm.run               # correctness -> benchmark -> nsys profile -> metadata
python -m kernels.rmsnorm.run --no-profile  # same, without Nsight Systems
```

Run from the repository root (or after `pip install -e .` / `uv sync`). The workflow:

1. Validate `CONFIG`, seed RNGs from `SHARED`, build inputs.
2. **Correctness**: one launch compared to the kernel's reference. A failure is recorded and the run stops before benchmarking (exit code 1).
3. **Benchmark**: un-timed warm-up (JIT compilation happens here), then timed iterations with no profiler attached.
4. **Profiling** (if `SHARED["profiling"]["enabled"]`): the same module is re-launched under `nsys profile` in a child process that only runs the workload inside NVTX ranges.
5. `metadata.json` is written (also on errors, with `status: "error"` and the traceback) and a summary is printed.

### Configuring an experiment

Configuration has two layers:

**Kernel `CONFIG`** (`kernels/<name>/config.py`): a minimal, flat dict with only what is specific to that kernel. `input_shape` and `dtype` are required; every other key belongs to the kernel.

```python
CONFIG = {
    "input_shape": (1, 2048),
    "dtype": "float32",
    "block_size": 2048,
    "num_warps": 4,
    "eps": 1e-6,
}
```

**`SHARED`** (`framework/config.py`): settings common to every experiment, defined once.

| Key | Meaning |
| --- | --- |
| `device`, `seed` | Target device and RNG seed |
| `benchmark.warmup_iterations`, `measurement_iterations` | Un-timed and timed iterations |
| `benchmark.calls_per_sample` | Launches per CUDA-graph replay for kernel-only timing |
| `profiling.enabled`, `trace`, `cuda_memory_usage`, `gpu_metrics` | nsys options. `gpu_metrics` stays `False` on hosts without hardware-counter permissions (e.g. RunPod). |
| `tolerances.<dtype>` | Default `atol` / `rtol` per dtype. A kernel whose numerics need different bounds adds a `"tolerances"` key to its `CONFIG`. A dtype with no tolerance anywhere is an error, never a silent default. |

### Artifacts, commits and configuration hashes

Each run writes to `artifacts/<kernel>/<commit>_<config_hash>/`, where `<kernel>` is taken from the module path (`kernels.rmsnorm.run` → `rmsnorm`):

- `<commit>`: first 12 characters of `HEAD`, which identifies the **implementation**. If the working tree has uncommitted changes, `-dirty` is appended, and `metadata.json` records `diff_sha256` (hash of `git diff HEAD`) and the changed paths. For citable results, commit first.
- `<config_hash>`: first 8 hex characters of SHA-256 over the canonical JSON of the kernel `CONFIG` together with `SHARED` (sorted keys; tuples equal lists), since both determine the result, which identifies the **configuration**. Any parameter change gives a new hash.
- A repeated run with the same commit and configuration goes to `..._run2`, `..._run3`, and so on. Existing directories and files are never overwritten.

`metadata.json` contains UTC start/finish times, git commit/branch/dirty state, config hash, the full config, Python/PyTorch/Triton/CUDA versions, driver version, GPU name/compute capability/memory/SM count/L2 size, compiled-kernel facts (registers, spills, shared memory, warps), and the correctness, benchmark and profiling sections. Artifacts are git-ignored.

### Benchmark measurements vs. profiler observations

| | Benchmark (`benchmark`) | Profiler (`profiling`) |
| --- | --- | --- |
| Collected | In the main process, never under a profiler. The framework refuses to benchmark when it detects nsys, unless `--benchmark-under-profiler` is passed. | In a separate child process under `nsys profile` |
| `kernel` | GPU time per launch: CUDA events around a CUDA-graph replay of `calls_per_sample` back-to-back launches, divided by `calls_per_sample`. Excludes host launch overhead. | — |
| `end_to_end` | Host wall-clock of one call + `torch.cuda.synchronize()`: Python + Triton launcher + kernel + sync | — |
| Statistics | median, mean, std, min, max (µs) over `measurement_iterations` samples, warm caches | `nsys stats` tables: kernel summary, NVTX ranges, CUDA API, memory ops |
| Use for | Reported latency numbers | Explaining behaviour: timelines, launch overhead, memory usage. **Not** a source of latency results. |

### Adding a kernel

1. Create `kernels/<name>/` with the Triton kernel, a launcher that writes into pre-allocated outputs, and a PyTorch reference.
2. Add `config.py` with a minimal `CONFIG` (`input_shape`, `dtype`, plus the kernel's own parameters). Add `"tolerances"` only if the shared per-dtype defaults don't fit the operation, and justify the values.
3. Add `run.py`:

```python
from framework.config import SHARED
from framework.runner import Workload, main
from kernels.<name>.config import CONFIG

def build(config) -> Workload:
    # allocate inputs/outputs from config["input_shape"], config["dtype"] and SHARED["device"];
    # validate unsupported cases once here
    return Workload(
        run=lambda: ...,            # launch kernel, return output (no allocation/validation)
        reference=lambda: ...,      # trusted result
        reference_description="...",
        kernel_info=None,           # optional: compiled-kernel facts
    )

if __name__ == "__main__":
    import sys
    sys.exit(main(CONFIG, build, module=__spec__.name))
```

4. `python -m kernels.<name>.run`. No framework changes are needed.

### RMSNorm status

`kernels/rmsnorm/norm.py` computes `x / sqrt(mean(x²) + eps)` (no mean subtraction, no weight). It is correct only for a **single row handled by a single program** (`row length ≤ BLOCK_SIZE`, one row): each program reduces its own block but divides by the total element count, and rows are not distinguished. `check_supported()` rejects other inputs rather than returning wrong results. A row-wise kernel is the natural next experiment.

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
uv sync --extra dev        # or: pip install -e ".[dev]"
pytest
python -m kernels.rmsnorm.run
```

Requires Python 3.10+ and a CUDA-capable GPU.

## Docs

- [Project specification](PROJECT_SPEC.md) · [Research scope](docs/research_scope.md)
- [Methodology](docs/methodology.md) · [Architecture](docs/architecture.md) · [Hardware](docs/hardware.md) · [Research questions](docs/research_questions.md)

## License

[MIT](LICENSE)
