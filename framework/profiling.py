"""Nsight Systems integration.

The experiment module is re-launched as a child process under ``nsys profile``; the child
only compiles, warms up and runs the workload inside NVTX ranges (no benchmark, no
correctness). Summaries extracted with ``nsys stats`` are stored as *profiler
observations*: they are collected under instrumentation and are not benchmark results.

``nvtx_invocations`` holds, per implementation, three timings of the per-invocation NVTX ranges
(``<name>:<impl>_invocation_<i>``), see ``nvtx_invocation_stats``: the CPU-side range duration,
its GPU projection, and the GPU kernel execution time. They are collected under the profiler and
complement, never replace, the CUDA-event GPU times of the benchmark.
"""

from __future__ import annotations

import csv
import io
import os
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

from framework.benchmark import PROFILE_CHILD_ENV, summarize
from framework.metadata import REPO_ROOT, relative

STATS_REPORTS = ("cuda_gpu_kern_sum", "nvtx_sum", "cuda_api_sum", "cuda_gpu_mem_size_sum")
MAX_ROWS = 10


def build_nsys_command(cfg: dict[str, Any], output_base: Path, target: list[str]) -> list[str]:
    cmd = [
        "nsys", "profile",
        f"--trace={','.join(cfg.get('trace', ['cuda', 'osrt', 'nvtx']))}",
        f"--cuda-memory-usage={'true' if cfg.get('cuda_memory_usage', True) else 'false'}",
        "--force-overwrite=false",
        f"--output={output_base}",
    ]
    if cfg.get("gpu_metrics", False):
        # Needs hardware-counter permissions (unavailable on the current RunPod host).
        cmd.append("--gpu-metrics-devices=all")
    return cmd + target


def _parse_stats_output(text: str) -> dict[str, list[dict[str, str]]]:
    """Split ``nsys stats`` CSV output (one section per report) into rows per report name."""
    sections: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in text.splitlines():
        if line.startswith("Processing ["):
            name = Path(line.rsplit("[", 1)[1].split("]")[0]).stem
            current = sections.setdefault(name, [])
        elif current is not None and line.strip() and not line.startswith("SKIPPED"):
            current.append(line)
    return {name: list(csv.DictReader(io.StringIO("\n".join(lines)))) for name, lines in sections.items()}


def summarize_report(report: Path) -> dict[str, Any]:
    cmd = ["nsys", "stats", "--format=csv", "--output=-", "--force-export=true"]
    cmd += [f"--report={name}" for name in STATS_REPORTS] + [str(report)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"error": proc.stderr.strip()[-1000:]}
    parsed = _parse_stats_output(proc.stdout)
    return {
        name: {"rows": parsed.get(name, [])[:MAX_ROWS], "total_rows": len(parsed.get(name, []))}
        for name in STATS_REPORTS
    }


_INVOCATION_RANGE = re.compile(r"^[^:]+:(?P<impl>.+)_invocation_(?P<index>\d+)$")
_NVTX_PUSH_POP_RANGE = 59  # ENUM_NSYS_EVENT_TYPE.NvtxPushPopRange


_INVOCATION_METRICS = {
    "cpu": (
        "CPU-side NVTX range duration (under nsys)",
        "nvtx_range_per_invocation",
        "host-thread NVTX push/pop around one complete call + torch.cuda.synchronize(): Python "
        "dispatch, kernel launches (slowed by tracing), GPU execution and sync. Not a GPU time.",
    ),
    "gpu_projection": (
        "NVTX GPU projection (under nsys)",
        "nvtx_gpu_projection_per_invocation",
        "start of the first to end of the last GPU kernel launched inside the NVTX range (the range "
        "as projected onto the CUDA HW row). GPU-side, but includes the idle gaps in which the GPU "
        "waits for the host to launch the next kernel; these are inflated by tracing.",
    ),
    "gpu_kernel_time": (
        "GPU kernel execution time (under nsys)",
        "sum_of_kernel_durations_per_invocation",
        "sum of the durations of the GPU kernels launched inside the NVTX range: GPU execution only, "
        "no gaps between kernels and no timing-event overhead.",
    ),
}


def read_invocations(report: Path) -> dict[str, Any]:
    """Every ``<impl>_invocation_<i>`` NVTX range in the report, with the GPU kernels it launched.

    Returns ``{impl: [{"index", "cpu_ns", "kernels": [{"short", "name", "start", "end"}, ...]}, ...]}``
    in invocation order, or ``{"error": ...}``. A kernel belongs to a range when its launch
    (CUDA runtime API call) starts inside the range on the same thread; the two are linked by
    ``correlationId``, as in the Nsight timeline. Times are Nsight's own timestamps (ns).
    """
    database = report.with_suffix(".sqlite")
    proc = subprocess.run(
        ["nsys", "export", "--type=sqlite", "--force-overwrite=true", f"--output={database}", str(report)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0 or not database.exists():
        return {"error": proc.stderr.strip()[-1000:] or "nsys export produced no SQLite file"}

    invocations: dict[str, list[dict[str, Any]]] = {}
    with sqlite3.connect(database) as con:
        ranges = con.execute(
            "SELECT COALESCE(n.text, s.value), n.start, n.end, n.globalTid FROM NVTX_EVENTS n "
            "LEFT JOIN StringIds s ON s.id = n.textId "
            "WHERE n.eventType = ? AND n.end IS NOT NULL ORDER BY n.start",
            (_NVTX_PUSH_POP_RANGE,),
        ).fetchall()
        for name, start, end, tid in ranges:
            match = _INVOCATION_RANGE.match(name or "")
            if not match:
                continue
            kernels = con.execute(
                "SELECT sn.value, dn.value, k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                "JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId = k.correlationId "
                "JOIN StringIds sn ON sn.id = k.shortName "
                "JOIN StringIds dn ON dn.id = k.demangledName "
                "WHERE r.globalTid = ? AND r.start BETWEEN ? AND ? ORDER BY k.start",
                (tid, start, end),
            ).fetchall()
            invocations.setdefault(match["impl"], []).append({
                "index": int(match["index"]),
                "cpu_ns": end - start,
                "kernels": [{"short": s, "name": f, "start": ks, "end": ke} for s, f, ks, ke in kernels],
            })
    return invocations


def nvtx_invocation_stats(invocations: dict[str, Any]) -> dict[str, Any]:
    """Per implementation, statistics (us) over its invocations of:

    * ``cpu``             the NVTX range duration on the host thread;
    * ``gpu_projection``  first kernel start -> last kernel end of the kernels launched in the range;
    * ``gpu_kernel_time`` sum of those kernels' durations.
    """
    if "error" in invocations:
        return invocations
    result: dict[str, Any] = {}
    for impl, items in invocations.items():
        metrics: dict[str, list[float]] = {key: [] for key in _INVOCATION_METRICS}
        for inv in items:
            metrics["cpu"].append(inv["cpu_ns"] / 1e3)
            if inv["kernels"]:
                metrics["gpu_projection"].append(_projection_ns(inv["kernels"]) / 1e3)
                metrics["gpu_kernel_time"].append(_kernel_time_ns(inv["kernels"]) / 1e3)
        result[impl] = {
            key: {"label": label, "method": method, "description": description,
                  **summarize(metrics[key]), "samples_us": metrics[key]}
            for key, (label, method, description) in _INVOCATION_METRICS.items()
            if metrics[key]
        }
        result[impl]["kernels_per_invocation"] = sorted({len(inv["kernels"]) for inv in items})
    return result


def _projection_ns(kernels: list[dict[str, Any]]) -> int:
    return max(k["end"] for k in kernels) - min(k["start"] for k in kernels)


def _kernel_time_ns(kernels: list[dict[str, Any]]) -> int:
    return sum(k["end"] - k["start"] for k in kernels)


# Readable operation tag from a demangled kernel name, for the CSV column headers only: PyTorch
# kernels share generic short names (elementwise_kernel, ...) and carry the operation as a
# template argument. Durations never depend on this.
_OP_PATTERNS = (
    re.compile(r"FunctorOnSelf_(\w+?)<"),
    re.compile(r"(\w+?)_tensor_scalar_kernel"),
    re.compile(r"(\w+?)_kernel_cuda"),
    re.compile(r"ReduceOp<[^,]+, at::native::(\w+?)Ops<"),
    re.compile(r"binary_internal::(\w+?)Functor<"),
    re.compile(r"(\w+?)Functor<"),
)


def _operation(name: str) -> str | None:
    for pattern in _OP_PATTERNS:
        match = pattern.search(name)
        if match:
            return match.group(1).lower()
    return None


def write_kernel_csvs(invocations: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Write ``kernels_<impl>.csv`` per implementation: one row per invocation, grouped by its NVTX range.

    Columns: invocation, the duration (us) of each kernel in launch order, the invocation's total
    kernel time, the GPU idle time between its kernels (host launch gaps), its GPU projection
    (first kernel start -> last kernel end = kernel_total + inter_kernel_idle) and its CPU-side
    NVTX range duration. Below the table: MEAN, MEDIAN and STDEV (sample) of every column.
    """
    if "error" in invocations:
        return {"error": invocations["error"]}
    written: dict[str, Any] = {}
    for impl, items in invocations.items():
        layout = items[0]["kernels"]
        if any([k["short"] for k in inv["kernels"]] != [k["short"] for k in layout] for inv in items):
            written[impl] = {"error": "kernel sequence differs between invocations; CSV not written"}
            continue

        kernel_cols = []
        for i, k in enumerate(layout, 1):
            op = _operation(k["name"])
            kernel_cols.append(f"k{i} {k['short']}" + (f" [{op}]" if op else "") + " (us)")
        header = ["invocation", *kernel_cols, "kernel_total (us)", "inter_kernel_idle (us)",
                  "gpu_projection (us)", "nvtx_cpu (us)"]

        rows = []
        for inv in items:
            ks = inv["kernels"]
            busy, span = _kernel_time_ns(ks), _projection_ns(ks)
            rows.append([(k["end"] - k["start"]) / 1e3 for k in ks]
                        + [busy / 1e3, (span - busy) / 1e3, span / 1e3, inv["cpu_ns"] / 1e3])
        columns = list(zip(*rows))

        path = out_dir / f"kernels_{impl}.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for inv, row in zip(items, rows):
                writer.writerow([inv["index"], *(f"{v:.3f}" for v in row)])
            for label, stat in (("MEAN", statistics.fmean), ("MEDIAN", statistics.median),
                                ("STDEV", lambda c: statistics.stdev(c) if len(c) > 1 else 0.0)):
                writer.writerow([label, *(f"{stat(c):.3f}" for c in columns)])
        written[impl] = {
            "path": relative(path),
            "invocations": len(items),
            "kernels": [{"column": col, "name": k["name"]} for col, k in zip(kernel_cols, layout)],
        }
    return written


def run_nsys(module: str, artifact_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Profile ``python -m <module>`` in profile-child mode and summarise the report."""
    result: dict[str, Any] = {
        "kind": "profiler_observation",
        "note": "Collected under Nsight Systems instrumentation; not benchmark results.",
        "tool": "nsys",
        "settings": {
            "trace": cfg.get("trace", ["cuda", "osrt", "nvtx"]),
            "cuda_memory_usage": cfg.get("cuda_memory_usage", True),
            "gpu_metrics": cfg.get("gpu_metrics", False),
        },
    }
    if shutil.which("nsys") is None:
        return {**result, "status": "skipped", "reason": "nsys not found on PATH"}

    output_base = artifact_dir / "profile"
    cmd = build_nsys_command(cfg, output_base, [sys.executable, "-m", module, "--profile-child"])
    result["command"] = " ".join(cmd)

    env = {**os.environ, PROFILE_CHILD_ENV: "1"}
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    (artifact_dir / "nsys.log").write_text(proc.stdout + proc.stderr)

    report = output_base.with_suffix(".nsys-rep")
    if proc.returncode != 0 or not report.exists():
        return {
            **result,
            "status": "failed",
            "returncode": proc.returncode,
            "log": relative(artifact_dir / "nsys.log"),
            "stderr_tail": proc.stderr.strip()[-1000:],
        }

    invocations = read_invocations(report)
    return {
        **result,
        "status": "completed",
        "report_path": relative(report),
        "log": relative(artifact_dir / "nsys.log"),
        "observations": summarize_report(report),
        "nvtx_invocations": nvtx_invocation_stats(invocations),
        "kernel_csvs": write_kernel_csvs(invocations, artifact_dir),
    }
