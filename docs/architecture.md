# Architecture

How kernels, references, baselines, tests and benchmarks are organized.

## Planned experiment pipeline

Each model-level experiment is intended to flow through four stages:

| Stage | Location | Role |
| --- | --- | --- |
| 1. Model loading | `utils/model_loader.py` (planned) | Load model, tokenizer, weights and config |
| 2. Experiment selection | `experiments/` | Choose the operation to replace (e.g. `nn.Linear` / GEMM) |
| 3. Kernel integration | `kernels/` | Retrieve and connect the Triton implementation |
| 4. Experiment execution | `framework/`, `artifacts/`, `reports/` | Validate, benchmark and profile |

The experiment decides **what** computation gets replaced; the kernel decides **how** it executes. For example: load **Qwen3-4B** → replace **`nn.Linear`** → plug in a GEMM kernel → compare PyTorch against Triton.

Kernel-level experiments use the shared [experiment framework](framework.md).
