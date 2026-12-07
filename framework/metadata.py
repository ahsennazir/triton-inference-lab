"""Provenance (git, environment, GPU) and artifact directory management.

Artifacts live in ``artifacts/<kernel>/<commit>[-dirty]_<config_hash>/``. A repeated run
with the same commit and configuration gets ``..._run2``, ``..._run3`` and so on; existing
directories and files are never overwritten.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import triton

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_ROOT = REPO_ROOT / "artifacts"
SCHEMA_VERSION = 1


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run(cmd: list[str], cwd: Path = REPO_ROOT, strip: bool = True) -> str | None:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True).stdout
        return out.strip() if strip else out
    except (OSError, subprocess.CalledProcessError):
        return None


def git_info() -> dict[str, Any]:
    commit = _run(["git", "rev-parse", "HEAD"])
    status = _run(["git", "status", "--porcelain"], strip=False)
    dirty = bool(status) if status is not None else None
    info: dict[str, Any] = {
        "commit": commit,
        "branch": _run(["git", "branch", "--show-current"]),
        "dirty": dirty,
    }
    if dirty:
        # The commit alone does not identify the source of a dirty tree. Hash the
        # tracked diff and list changed paths so the run can be traced back.
        diff = _run(["git", "diff", "HEAD"]) or ""
        info["diff_sha256"] = hashlib.sha256(diff.encode()).hexdigest()
        info["changed_paths"] = [line[3:] for line in status.splitlines() if line]
    return info


def gpu_info() -> dict[str, Any] | None:
    if not torch.cuda.is_available():
        return None
    index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    driver = _run(["nvidia-smi", f"--id={index}", "--query-gpu=driver_version", "--format=csv,noheader"])
    return {
        "index": index,
        "name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "total_memory_bytes": props.total_memory,
        "multiprocessor_count": props.multi_processor_count,
        "l2_cache_bytes": getattr(props, "L2_cache_size", None),
        "driver_version": driver,
    }


def environment_info() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "pytorch": torch.__version__,
        "triton": triton.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": gpu_info(),
    }


def commit_id(git: dict[str, Any]) -> str:
    """Short commit hash, suffixed with -dirty when the working tree has uncommitted changes."""
    return (git.get("commit") or "nogit")[:12] + ("-dirty" if git.get("dirty") else "")


def create_artifact_dir(kernel: str, source_id: str, cfg_hash: str) -> Path:
    """Create a fresh, never-before-used directory for this run and return it."""
    base = f"{source_id}_{cfg_hash}"
    parent = ARTIFACTS_ROOT / kernel
    parent.mkdir(parents=True, exist_ok=True)
    run = 1
    while True:
        path = parent / (base if run == 1 else f"{base}_run{run}")
        try:
            path.mkdir()  # atomic: fails if the directory already exists
            return path
        except FileExistsError:
            run += 1


def write_metadata(directory: Path, metadata: dict[str, Any]) -> Path:
    path = directory / "metadata.json"
    with open(path, "x") as f:  # 'x' refuses to overwrite
        json.dump(metadata, f, indent=2, default=str)
        f.write("\n")
    return path


def relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)
