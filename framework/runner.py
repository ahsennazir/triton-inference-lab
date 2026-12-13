"""Experiment orchestration shared by every kernel.

A kernel's ``run.py`` supplies its minimal ``CONFIG`` and a ``build(config) -> Workload`` function,
then calls ``main(CONFIG, build, module=__spec__.name)``. The workflow is:

    validate config -> build inputs -> correctness -> warm-up + benchmark of the Triton kernel and,
    if given, the PyTorch baseline (no profiler) -> optional nsys profiling of one isolated
    invocation of each in a child process -> metadata.json -> summary
"""

from __future__ import annotations

import argparse
import random
import sys
import traceback
from dataclasses import dataclass
from typing import Any, Callable

import torch

from framework import metadata as md
from framework.benchmark import run_benchmark, under_profiler
from framework.config import IMPLEMENTATIONS, SHARED, config_hash, nvtx_color, validate_config
from framework.correctness import compare, tolerance_for
from framework.profiling import run_nsys


@dataclass
class Workload:
    """What a kernel provides to the framework for one configuration.

    run:        launch the kernel into pre-allocated buffers and return the output tensor.
                Called many times; must not allocate or validate on the hot path.
    reference:  compute the expected output with a trusted implementation.
    reference_description: human-readable statement of the reference, stored in metadata.
    kernel_info: optional; returns compiled-kernel facts (registers, spills, ...).
    torch_native: optional; PyTorch's built-in optimized operator on the same inputs.
    torch_eager:  optional; the op written out in plain eager PyTorch ops on the same inputs.

    Each implementation present is profiled with the same warm-up and measurement iterations,
    under its own NVTX ranges and colour (see ``framework.config.IMPLEMENTATIONS``).
    """

    run: Callable[[], torch.Tensor]
    reference: Callable[[], torch.Tensor]
    reference_description: str
    kernel_info: Callable[[], dict[str, Any]] | None = None
    torch_native: Callable[[], torch.Tensor] | None = None
    torch_eager: Callable[[], torch.Tensor] | None = None


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _annotated_iterations(label: str, fn: Callable[[], torch.Tensor], color: int) -> None:
    """Warm up, then run the measured iterations, each phase under an NVTX range."""
    import nvtx

    with nvtx.annotate(f"{label}_warmup", color=color):
        for _ in range(SHARED["benchmark"]["warmup_iterations"]):
            fn()
        torch.cuda.synchronize()
    with nvtx.annotate(f"{label}_single_invocation", color=color):
        fn()
        torch.cuda.synchronize()


def _profile_child(name: str, workload: Workload) -> int:
    """Runs under nsys: compile + warm up, then the annotated workload. No timing here.

    NVTX ranges: ``<name>:<impl>_{warmup,measured_workload}`` for each implementation the workload
    provides, in ``IMPLEMENTATIONS`` order: torch_native, torch_eager, triton.
    """
    fns = {"torch_native": workload.torch_native, "torch_eager": workload.torch_eager, "triton": workload.run}
    for key in IMPLEMENTATIONS:
        if fns[key] is not None:
            _annotated_iterations(f"{name}:{key}", fns[key], color=nvtx_color(key))
    return 0


def _print_summary(meta: dict[str, Any], path: str) -> None:
    corr = meta.get("correctness") or {}
    bench = meta.get("benchmark") or {}
    prof = meta.get("profiling") or {}
    print(f"\n== {meta['experiment']['name']}  [{meta['status']}]")
    print(f"   source   {meta['source']['commit_id']}  config {meta['source']['config_hash']}")
    if corr:
        print(f"   correct  {'PASS' if corr['passed'] else 'FAIL'}  max_abs={corr['max_abs_error']:.3e}  "
              f"max_rel={corr['max_rel_error']:.3e}  (atol={corr['tolerance']['atol']}, rtol={corr['tolerance']['rtol']})")
    for impl, res in bench.get("implementations", {}).items():
        for key in ("gpu", "end_to_end"):
            b = res[key]
            print(f"   {impl:<8} {key:<10} mean {b['mean']:8.3f} us  std {b['std']:7.3f}  "
                  f"median {b['median']:8.3f}  (n={b['samples']}, {b['method']})")
        if res["gpu"]["host_bound_samples"]:
            print(f"   warning  {impl}: {res['gpu']['host_bound_samples']} GPU samples were host-bound; "
                  "increase SHARED['benchmark']['sleep_cycles']")
    if prof:
        print(f"   nsys     {prof.get('status')}  {prof.get('report_path') or prof.get('reason') or prof.get('log', '')}")
    if meta.get("error"):
        print(f"   error    {meta['error']['message']}")
    print(f"   metadata {path}\n")


def experiment_name(module: str) -> str:
    """'kernels.rmsnorm.run' -> 'rmsnorm'."""
    parts = module.split(".")
    return parts[-2] if len(parts) > 1 else parts[0]


def main(
    config: dict[str, Any],
    build: Callable[[dict[str, Any]], Workload],
    *,
    module: str,
    argv: list[str] | None = None,
) -> int:
    name = experiment_name(module)
    parser = argparse.ArgumentParser(description=f"{name} experiment")
    parser.add_argument("--no-profile", action="store_true", help="skip Nsight Systems even if enabled in config")
    parser.add_argument("--benchmark-under-profiler", action="store_true",
                        help="allow benchmarking while an external profiler is attached")
    parser.add_argument("--profile-child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    validate_config(config)
    seed_everything(SHARED["seed"])

    if args.profile_child:
        return _profile_child(name, build(config))

    if under_profiler() and not args.benchmark_under_profiler:
        print("error: this process is running under Nsight Systems. Run the experiment directly; "
              "profiling is launched separately by the framework (or pass --benchmark-under-profiler).",
              file=sys.stderr)
        return 2

    git = md.git_info()
    cfg_hash = config_hash(config)
    source_id = md.commit_id(git)
    artifact_dir = md.create_artifact_dir(name, source_id, cfg_hash)

    meta: dict[str, Any] = {
        "schema_version": md.SCHEMA_VERSION,
        "status": "running",
        "started_utc": md.utc_now(),
        "experiment": {"name": name, "module": module},
        "source": {**git, "commit_id": source_id, "config_hash": cfg_hash},
        "artifact_dir": md.relative(artifact_dir),
        "configuration": {"kernel": config, "shared": SHARED},
        "environment": md.environment_info(),
        "correctness": None,
        "kernel_info": None,
        "benchmark": None,
        "profiling": None,
    }

    exit_code = 0
    try:
        workload = build(config)

        output = workload.run()
        torch.cuda.synchronize()
        tol = tolerance_for(config, config["dtype"])
        meta["correctness"] = {
            "input_dtype": config["dtype"],
            "input_shape": list(config["input_shape"]),
            **compare(output, workload.reference(), reference=workload.reference_description, **tol),
        }
        if workload.kernel_info:
            meta["kernel_info"] = workload.kernel_info()

        if not meta["correctness"]["passed"]:
            meta["status"] = "correctness_failed"
            exit_code = 1
        else:
            bench = SHARED["benchmark"]
            meta["benchmark"] = {
                "kind": "benchmark",
                "under_profiler": under_profiler(),
                "implementations": {
                    impl: run_benchmark(
                        fn,
                        warmup_iterations=bench["warmup_iterations"],
                        measurement_iterations=bench["measurement_iterations"],
                        sleep_cycles=bench["sleep_cycles"],
                        allow_under_profiler=args.benchmark_under_profiler,
                    )
                    for impl, fn in _implementations(workload).items()
                },
            }
            prof_cfg = SHARED["profiling"]
            if prof_cfg["enabled"] and not args.no_profile:
                meta["profiling"] = run_nsys(module, artifact_dir, prof_cfg)
            else:
                meta["profiling"] = {"status": "disabled"}
            meta["status"] = "completed"
    except Exception as exc:
        meta["status"] = "error"
        meta["error"] = {"message": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        exit_code = 1
    finally:
        meta["finished_utc"] = md.utc_now()
        path = md.write_metadata(artifact_dir, meta)
        _print_summary(meta, md.relative(path))

    if meta["status"] == "error":
        print(meta["error"]["traceback"], file=sys.stderr)
    return exit_code
