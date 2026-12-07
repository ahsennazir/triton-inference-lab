"""Nsight Systems integration.

The experiment module is re-launched as a child process under ``nsys profile``; the child
only compiles, warms up and runs the workload inside NVTX ranges (no benchmark, no
correctness). Summaries extracted with ``nsys stats`` are stored as *profiler
observations*: they are collected under instrumentation and are not benchmark results.
"""

from __future__ import annotations

import csv
import io
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from framework.benchmark import PROFILE_CHILD_ENV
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

    return {
        **result,
        "status": "completed",
        "report_path": relative(report),
        "log": relative(artifact_dir / "nsys.log"),
        "observations": summarize_report(report),
    }
