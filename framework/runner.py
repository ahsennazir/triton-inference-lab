"""Experiment orchestration shared by every kernel.

A kernel's ``run.py`` supplies its minimal ``CONFIG`` and a ``build(config) -> Workload`` function,
then calls ``main(CONFIG, build, module=__spec__.name)``. The workflow is:

    validate config -> build inputs -> correctness -> warm-up + benchmark of every implementation
    the workload provides (no profiler) -> optional nsys profiling of the same number of
    separate, isolated invocations of each in a child process -> metadata.json -> summary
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
from framework.benchmark import effective_bandwidth, run_benchmark, under_profiler
from framework.config import IMPLEMENTATIONS, SHARED, config_hash, nvtx_color, validate_config
from framework.correctness import compare, tolerance_for
from framework.plotting import plot_all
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
    bytes_transferred: optional; logical bytes one invocation must move (see
                ``framework.benchmark.effective_bandwidth``). One value for the workload, so the
                same traffic assumption is applied to every implementation.
    bytes_assumption: human-readable statement of how ``bytes_transferred`` was counted.

    Each implementation present is benchmarked with the identical procedure on the same inputs,
    and profiled (separate, isolated invocations) under its own NVTX ranges and colour
    (see ``framework.config.IMPLEMENTATIONS``).
    """

    run: Callable[[], torch.Tensor]
    reference: Callable[[], torch.Tensor]
    reference_description: str
    kernel_info: Callable[[], dict[str, Any]] | None = None
    torch_native: Callable[[], torch.Tensor] | None = None
    torch_eager: Callable[[], torch.Tensor] | None = None
    bytes_transferred: int | None = None
    bytes_assumption: str | None = None


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _implementations(workload: Workload) -> dict[str, Callable[[], torch.Tensor]]:
    """The implementations the workload provides, in ``IMPLEMENTATIONS`` order."""
    fns = {"torch_native": workload.torch_native, "torch_eager": workload.torch_eager, "triton": workload.run}
    return {key: fns[key] for key in IMPLEMENTATIONS if fns[key] is not None}


def _profile_invocations(label: str, fn: Callable[[], torch.Tensor], color: int) -> None:
    """Warm up, then ``measurement_iterations`` separate invocations, each isolated by device
    synchronisation on both sides and wrapped in its own NVTX range."""
    import nvtx

    bench = SHARED["benchmark"]
    with nvtx.annotate(f"{label}_warmup", color=color):
        for _ in range(bench["warmup_iterations"]):
            fn()
        torch.cuda.synchronize()
    with nvtx.annotate(f"{label}_measured_workload", color=color):
        for i in range(bench["measurement_iterations"]):
            with nvtx.annotate(f"{label}_invocation_{i}", color=color):
                fn()
                torch.cuda.synchronize()


def _profile_child(name: str, workload: Workload) -> int:
    """Runs under nsys: for each implementation, warm up and then the separate, isolated invocations.

    No timing is taken here; the profile shows which kernels each invocation launches and in what
    order. NVTX ranges, for each implementation the workload provides in ``IMPLEMENTATIONS`` order
    (torch_native, torch_eager, triton): ``<name>:<impl>_warmup``, then
    ``<name>:<impl>_measured_workload`` containing ``<name>:<impl>_invocation_<i>`` for
    i = 0 .. measurement_iterations - 1.
    """
    for key, fn in _implementations(workload).items():
        _profile_invocations(f"{name}:{key}", fn, color=nvtx_color(key))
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
    nvtx = prof.get("nvtx_invocations") or {}
    for impl, res in bench.get("implementations", {}).items():
        rows = [("gpu", res["gpu"]), ("gpu+gaps", res["gpu_with_launch_gaps"]), ("end_to_end", res["end_to_end"])]
        for key, short in (("cpu", "nvtx_cpu"), ("gpu_projection", "nvtx_gpu"), ("gpu_kernel_time", "kernels")):
            if isinstance(nvtx.get(impl), dict) and key in nvtx[impl]:
                rows.append((short, nvtx[impl][key]))
        for key, b in rows:
            print(f"   {impl:<12} {key:<10} mean {b['mean']:8.3f} us  std {b['std']:7.3f}  "
                  f"median {b['median']:8.3f}  (n={b['samples']}, {b['method']})")
        for key, basis in (("effective_bandwidth", "gpu"), ("effective_bandwidth_with_launch_gaps", "gpu+gaps")):
            if key in res:
                bw = res[key]
                print(f"   {impl:<12} {'est. eff. bandwidth':<19} {bw['value']:8.2f} GB/s  "
                      f"({bw['bytes_transferred']} B / median {basis} time)")
        if res["gpu"]["host_bound_samples"]:
            print(f"   warning  {impl}: {res['gpu']['host_bound_samples']} GPU samples were host-bound; "
                  "increase SHARED['benchmark']['sleep_cycles']")
    if prof:
        print(f"   nsys     {prof.get('status')}  {prof.get('report_path') or prof.get('reason') or prof.get('log', '')}")
        for impl, info in (prof.get("kernel_csvs") or {}).items():
            if isinstance(info, dict):
                print(f"   csv      {impl:<12} {info.get('path') or info.get('error')}")
    for fig in (meta.get("figures") or {}).values():
        print(f"   figure   {fig.get('path') or fig.get('error')}")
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
            if workload.bytes_transferred is not None:
                for res in meta["benchmark"]["implementations"].values():
                    res["effective_bandwidth"] = effective_bandwidth(
                        workload.bytes_transferred, res["gpu"]["median"], workload.bytes_assumption
                    )
                    res["effective_bandwidth_with_launch_gaps"] = effective_bandwidth(
                        workload.bytes_transferred, res["gpu_with_launch_gaps"]["median"],
                        workload.bytes_assumption,
                        time_basis="median GPU time with launch gaps (cuda_events_per_invocation_no_spin)",
                    )
            prof_cfg = SHARED["profiling"]
            if prof_cfg["enabled"] and not args.no_profile:
                meta["profiling"] = run_nsys(module, artifact_dir, prof_cfg)
            else:
                meta["profiling"] = {"status": "disabled"}
            meta["figures"] = plot_all(meta, artifact_dir)  # never raises: failures are recorded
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
