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
3. **Benchmark**: every implementation the workload provides (Torch Native, Torch Eager, Triton) goes through the identical procedure on the same inputs, with no profiler attached: un-timed warm-up (JIT compilation happens here), then `measurement_iterations` independent, complete invocations, each timed on its own (see below). Mean, standard deviation and median are reported per implementation.
4. **Profiling** (if enabled): the module is re-launched under `nsys profile` in a child process. For each implementation the workload provides, it warms up under `<name>:<impl>_warmup`, then runs `measurement_iterations` (100) **separate** invocations under `<name>:<impl>_measured_workload`, each isolated by device synchronisation on both sides and wrapped in its own range `<name>:<impl>_invocation_<i>`, so the kernel order of any one invocation can be inspected. Order and colours: `torch_native` (Torch Native, blue `#3B82F6`), `torch_eager` (Torch Eager, slate grey `#64748B`), `triton` (Triton Ours, dark green `#166534`). Labels and colours are defined once in `IMPLEMENTATIONS` in `framework/config.py`.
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

- **`<commit>`**: first 12 characters of `HEAD`, identifying the implementation. Uncommitted changes append `-dirty`, and the metadata records a hash of `git diff HEAD`. Commit before producing citable results.
- **`<config_hash>`**: first 8 hex characters of SHA-256 over the canonical JSON of `CONFIG` and `SHARED`, identifying the configuration.
- Repeated runs go to `..._run2`, `..._run3`, …; existing results are never overwritten.
- Every completed run also draws two figures into `reports/figures/` (overwritten each run, so the README always shows the latest) and copies them into the run folder: `<name>_benchmark.png` (median latency, GPU kernel time and Estimated Effective Bandwidth, one bar per implementation) and `<name>_invocations.png` (GPU time of every invocation, idle gaps excluded, one line per implementation). Colours come from `IMPLEMENTATIONS`, so each implementation has the same colour in every chart, experiment and Nsight timeline.
- With profiling enabled, the folder also holds `profile.nsys-rep` (open it in the Nsight Systems GUI), `profile.sqlite` (its export) and one **`kernels_<impl>.csv`** per implementation (`torch_native`, `torch_eager`, `triton`). Each CSV has one row per profiled invocation and columns for the duration of every kernel it launched, in launch order (`k1 vectorized_elementwise_kernel [pow] (us)`, …; the `[op]` tag is read from the demangled name), then `kernel_total`, `inter_kernel_idle` (GPU idle between the invocation's kernels while the host launches the next one, so `kernel_total + inter_kernel_idle = gpu_projection`; always 0 for a single-kernel implementation), `gpu_projection` and `nvtx_cpu`, all in µs from Nsight's own timestamps. The last three rows are `MEAN`, `MEDIAN` and `STDEV` (sample) of each column. The full kernel names are listed under `profiling.kernel_csvs` in `metadata.json`.

`metadata.json` records timestamps, git state, config and hash, software versions (Python, PyTorch, Triton, CUDA, driver), GPU properties, compiled-kernel facts (registers, spills, shared memory, warps), and the correctness, benchmark and profiling results.

## Benchmark measurements vs. profiler observations

| | Benchmark | Profiler |
| --- | --- | --- |
| Collected | Main process, never under a profiler (the framework refuses if nsys is detected, unless `--benchmark-under-profiler`) | Separate child process under `nsys profile` |
| GPU time | One CUDA-event pair per invocation: device synchronised, spin kernel (`torch.cuda._sleep`) enqueued, start event, the complete invocation, end event, wait for the end event. Every kernel the invocation launches on the stream lies between the events (all of PyTorch's internal kernels; Triton's whole kernel). Because the GPU is still spinning while the host enqueues, launch latency is excluded. Samples where the spin was too short are counted in `host_bound_samples`. | — |
| GPU time with launch gaps | The same CUDA-event pair **without** the spin kernel: each invocation starts from an idle GPU, as in real use, so the interval also contains the GPU waiting for the host to launch the first kernel and, for multi-kernel implementations, each following one. When the GPU work is shorter than the host's dispatch time, this is dominated by dispatch (Python wrapper, launcher). `gpu+gaps` in the summary; also gets its own Estimated Effective Bandwidth (`effective_bandwidth_with_launch_gaps`). | — |
| End-to-end time | Host wall-clock of one call + `torch.cuda.synchronize()` | — |
| Per-invocation NVTX timings | — | Read from the report for every `<impl>_invocation_<i>` range, stored in `profiling.nvtx_invocations.<impl>` in `metadata.json`:<br>• `cpu` (`nvtx_cpu` in the summary): range duration on the host thread: Python dispatch, kernel launches slowed by tracing, GPU execution and the closing sync.<br>• `gpu_projection` (`nvtx_gpu`): the range projected onto the CUDA HW row, i.e. first kernel start to last kernel end. GPU-side, but includes the idle gaps while the GPU waits for the host to launch the next kernel.<br>• `gpu_kernel_time` (`kernels`): sum of the kernel durations. Pure GPU execution, no gaps and no timing-event overhead. |
| Output | mean, std, median, min, max (µs) and the raw per-invocation samples, per implementation, warm caches; Estimated Effective Bandwidth (GB/s) from the GPU median if the workload sets `bytes_transferred` (see [Benchmarking](benchmark.md)) | 100 separate, isolated invocations per implementation, one NVTX range each; mean, std, median, min, max (µs) and raw samples of the three NVTX timings; `nsys stats` tables: kernels, NVTX ranges, CUDA API, memory ops |
| Use for | Reported GPU latency (CUDA events) and host-side cost (end-to-end) | Explaining behaviour; the NVTX timings are reported alongside the benchmark, labelled as profiler observations |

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
        bytes_transferred=None,     # optional: logical bytes per invocation -> Estimated Effective Bandwidth
        bytes_assumption=None,      # optional: how those bytes were counted
        torch_native=None,          # optional: PyTorch built-in op, profiled under torch_native_* NVTX ranges
        torch_eager=None,           # optional: op in plain eager PyTorch ops, profiled under torch_eager_* NVTX ranges
    )

if __name__ == "__main__":
    sys.exit(main(CONFIG, build, module=__spec__.name))
```

4. Run `python -m kernels.<name>.run`. No framework changes are needed.
