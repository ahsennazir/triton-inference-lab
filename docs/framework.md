# Experiment framework

Every kernel is validated, benchmarked, profiled and documented by one shared framework. A kernel contributes only its implementation and a minimal configuration.

## Layout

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

## Workflow

```bash
python -m kernels.rmsnorm.run               # correctness -> benchmark -> nsys profile -> metadata
python -m kernels.rmsnorm.run --no-profile  # without Nsight Systems
```

1. Validate `CONFIG`, seed RNGs from `SHARED`, build inputs.
2. **Correctness**: one launch compared with the kernel's reference. On failure the result is recorded and the run stops before benchmarking (exit code 1).
3. **Benchmark**: un-timed warm-up (JIT compilation happens here), then timed iterations with no profiler attached.
4. **Profiling** (if enabled): the module is re-launched under `nsys profile` in a child process that only runs the workload inside NVTX ranges, one pair per implementation the workload provides, in this order and with the same iteration counts: `<name>:torch_native_{warmup,measured_workload}` (Torch Native, blue `#3B82F6`), `<name>:torch_eager_{warmup,measured_workload}` (Torch Eager, slate grey `#64748B`), `<name>:triton_{warmup,measured_workload}` (Triton Ours, green `#16A34A`). Labels and colours are defined once in `IMPLEMENTATIONS` in `framework/config.py`.
5. `metadata.json` is written (also on errors, with the traceback) and a summary is printed.

## Configuration

**Kernel `CONFIG`** (`kernels/<name>/config.py`): a flat dict with only what is specific to the kernel. `input_shape` and `dtype` are required.

```python
CONFIG = {
    "input_shape": (1, 1024),
    "dtype": "bfloat16",
    "block_size": 1024,
    "num_warps": 4,
    "eps": 1e-6,
}
```

**`SHARED`** (`framework/config.py`): settings common to every experiment.

| Key | Meaning |
| --- | --- |
| `device`, `seed` | Target device and RNG seed |
| `benchmark.warmup_iterations`, `measurement_iterations` | Un-timed warm-up calls; timed independent invocations per implementation |
| `benchmark.sleep_cycles` | Length of the spin kernel enqueued before each timed invocation to keep host launch latency out of the GPU time |
| `profiling.enabled`, `trace`, `cuda_memory_usage`, `gpu_metrics` | nsys options; `gpu_metrics` stays off on hosts without hardware-counter permissions (e.g. RunPod) |
| `tolerances.<dtype>` | Default `atol` / `rtol` per dtype. A kernel may override them with a `"tolerances"` key; an undeclared dtype is an error. |

## Artifacts and provenance

Each run writes to `artifacts/<kernel>/<commit>_<config_hash>/`:

- **`<commit>`**: first 12 characters of `HEAD`, identifying the implementation. Uncommitted changes append `-dirty`, and the metadata records a hash of `git diff HEAD` plus the changed paths. Commit before producing citable results.
- **`<config_hash>`**: first 8 hex characters of SHA-256 over the canonical JSON of `CONFIG` and `SHARED`, identifying the configuration.
- Repeated runs go to `..._run2`, `..._run3`, …; existing results are never overwritten.

`metadata.json` records timestamps, git state, config and hash, software versions (Python, PyTorch, Triton, CUDA, driver), GPU properties, compiled-kernel facts (registers, spills, shared memory, warps), and the correctness, benchmark and profiling results.

## Benchmark measurements vs. profiler observations

| | Benchmark | Profiler |
| --- | --- | --- |
| Collected | Main process, never under a profiler (the framework refuses if nsys is detected, unless `--benchmark-under-profiler`) | Separate child process under `nsys profile` |
| GPU time | One CUDA-event pair per invocation: device synchronised, spin kernel (`torch.cuda._sleep`) enqueued, start event, the complete invocation, end event, wait for the end event. Every kernel the invocation launches on the stream lies between the events (all of PyTorch's internal kernels; Triton's whole kernel). Because the GPU is still spinning while the host enqueues, launch latency is excluded. Samples where the spin was too short are counted in `host_bound_samples`. | — |
| End-to-end time | Host wall-clock of one call + `torch.cuda.synchronize()` | — |
| Output | mean, std, median, min, max (µs) and the raw per-invocation samples, per implementation, warm caches | One isolated invocation per implementation; `nsys stats` tables: kernels, NVTX ranges, CUDA API, memory ops |
| Use for | Reported latency | Explaining behaviour; **not** a source of latency results |

## Adding a kernel

1. Create `kernels/<name>/` with the Triton kernel, a launcher that writes into pre-allocated outputs, and a PyTorch reference.
2. Add `config.py` with a minimal `CONFIG`. Add `"tolerances"` only if the shared defaults don't fit the operation, and justify the values.
3. Add `run.py`:

```python
import sys

from framework.config import SHARED
from framework.runner import Workload, main
from kernels.<name>.config import CONFIG

def build(config) -> Workload:
    # allocate inputs/outputs from config and SHARED["device"]; validate unsupported cases here
    return Workload(
        run=lambda: ...,            # launch kernel, return output (no allocation/validation)
        reference=lambda: ...,      # trusted result
        reference_description="...",
        kernel_info=None,           # optional: compiled-kernel facts
        torch_native=None,          # optional: PyTorch built-in op, profiled under torch_native_* NVTX ranges
        torch_eager=None,           # optional: op in plain eager PyTorch ops, profiled under torch_eager_* NVTX ranges
    )

if __name__ == "__main__":
    sys.exit(main(CONFIG, build, module=__spec__.name))
```

4. Run `python -m kernels.<name>.run`. No framework changes are needed.
