"""Benchmark figures, written to ``reports/figures/`` (and copied into the run folder) on every run.

1. ``<name>_benchmark.png``: three bar panels stitched horizontally, one bar per implementation,
   each the **median** over the measured invocations:
   latency (end to end) | GPU kernel time | Estimated Effective Bandwidth.
2. ``<name>_invocations.png``: line chart of the GPU execution time of every individual invocation,
   **excluding idle gaps** between kernels, one line per implementation.

GPU kernel time is the Nsight Systems kernel execution time (sum of the kernels of one invocation)
when the run was profiled, otherwise the CUDA-event GPU time; labels say which.

Colour always follows the implementation, from ``framework.config.IMPLEMENTATIONS``, so Torch
Native, Torch Eager and Triton look the same in every chart, every experiment and the Nsight
timeline. The three colours were checked for colour-vision deficiency (OKLab ΔE ≥ 11 for every pair
under protan, deutan and tritan simulation). Identity is also always written out (axis labels or a
legend), so nothing relies on colour alone.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: no display needed
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.patches import PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402

from framework.config import IMPLEMENTATIONS  # noqa: E402
from framework.metadata import REPO_ROOT, relative  # noqa: E402

FIGURES_DIR = REPO_ROOT / "reports" / "figures"

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#EBEBEB"
AXIS = "#BDBDBD"
SURFACE = "#FFFFFF"
DPI = 200

DISPLAY_NAMES = {"rmsnorm": "RMSNorm", "gemm": "GEMM", "rope": "RoPE", "swiglu": "SwiGLU", "attention": "Attention"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": TEXT_SECONDARY,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
})


# --------------------------------------------------------------------------- data

def _impl_meta(impl: str) -> tuple[str, str]:
    info = IMPLEMENTATIONS.get(impl, {})
    return info.get("label", impl), info.get("color", TEXT_SECONDARY)


def _gpu_source(meta: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Per-implementation GPU-time result (Nsight kernel time if every implementation has it)."""
    impls = meta["benchmark"]["implementations"]
    nvtx = (meta.get("profiling") or {}).get("nvtx_invocations") or {}
    if all(isinstance(nvtx.get(i), dict) and "gpu_kernel_time" in nvtx[i] for i in impls):
        return {i: nvtx[i]["gpu_kernel_time"] for i in impls}, True
    return {i: impls[i]["gpu"] for i in impls}, False


def _subtitle(meta: dict[str, Any]) -> str:
    corr = meta.get("correctness") or {}
    shape = " × ".join(str(d) for d in corr.get("input_shape", []))
    gpu = ((meta.get("environment") or {}).get("gpu") or {}).get("name", "")
    name = meta["experiment"]["name"]
    return f"{DISPLAY_NAMES.get(name, name)}  |  {corr.get('input_dtype', '')}  |  input {shape}  |  {gpu}"


def _footer(meta: dict[str, Any]) -> str:
    n = next(iter(meta["benchmark"]["implementations"].values()))["measurement_iterations"]
    return f"{n} invocations per implementation, commit {meta['source']['commit_id']}"


# --------------------------------------------------------------------------- styling

def _style_axes(ax: plt.Axes, title: str, unit: str) -> None:
    ax.text(0, 1.115, title, transform=ax.transAxes, fontsize=10.5, fontweight="bold",
            color=TEXT_PRIMARY, va="bottom", ha="left")
    ax.text(0, 1.045, unit, transform=ax.transAxes, fontsize=8, color=TEXT_SECONDARY, va="bottom", ha="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="y", length=0, labelsize=8)
    ax.tick_params(axis="x", length=0, labelsize=8.5, labelcolor=TEXT_PRIMARY, pad=6)


def _rounded_bar(ax: plt.Axes, x: float, height: float, width: float, color: str, radius_px: float = 4) -> None:
    """One filled path: rounded data-end (top corners), square base on the axis; radius in pixels."""
    if height <= 0:
        return
    bbox = ax.get_window_extent()
    (x_lo, x_hi), (y_lo, y_hi) = ax.get_xlim(), ax.get_ylim()
    rx = min(radius_px * (x_hi - x_lo) / bbox.width, width / 2)
    ry = min(radius_px * (y_hi - y_lo) / bbox.height, height)
    x0, x1, h = x - width / 2, x + width / 2, height
    verts = [(x0, 0), (x0, h - ry), (x0, h), (x0 + rx, h), (x1 - rx, h), (x1, h), (x1, h - ry), (x1, 0), (x0, 0)]
    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO,
             MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", linewidth=0, zorder=3))


def _bar_panel(ax: plt.Axes, labels: list[str], colors: list[str], values: list[float],
               title: str, unit: str, fmt: str) -> None:
    _style_axes(ax, title, unit)
    n = len(values)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(0, max(values) * 1.22)
    ax.figure.canvas.draw()  # final axes geometry, so the corner radius is exact in pixels
    width = 0.62
    for i, (v, c) in enumerate(zip(values, colors)):
        _rounded_bar(ax, i, v, width, c)
        ax.annotate(fmt.format(v), (i, v), xytext=(0, 4), textcoords="offset points", ha="center",
                    va="bottom", fontsize=8.5, fontweight="bold", color=TEXT_PRIMARY, zorder=4)
    ax.set_xticks(range(n), labels)


def _save(fig: plt.Figure, name: str, artifact_dir: Path) -> dict[str, str]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    run_copy = artifact_dir / name
    shutil.copyfile(path, run_copy)
    return {"path": relative(path), "run_copy": relative(run_copy)}


# --------------------------------------------------------------------------- figures

def plot_benchmark_bars(meta: dict[str, Any], artifact_dir: Path) -> dict[str, Any]:
    impls = meta["benchmark"]["implementations"]
    gpu, from_nsight = _gpu_source(meta)
    labels, colors, latency, kernel, bandwidth = [], [], [], [], []
    for impl, res in impls.items():
        label, color = _impl_meta(impl)
        labels.append(label)
        colors.append(color)
        latency.append(res["end_to_end"]["median"])
        t_us = gpu[impl]["median"]
        kernel.append(t_us)
        bw = res.get("effective_bandwidth")
        bandwidth.append(bw["bytes_transferred"] / (t_us * 1e3) if bw else 0.0)

    gpu_title = "GPU kernel time" if from_nsight else "GPU time"
    gpu_unit = "µs, median, kernels only (Nsight)" if from_nsight else "µs, median, CUDA events"

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    fig.subplots_adjust(left=0.045, right=0.99, top=0.66, bottom=0.12, wspace=0.28)
    _bar_panel(axes[0], labels, colors, latency, "Latency", "µs, median, end to end", "{:.1f}")
    _bar_panel(axes[1], labels, colors, kernel, gpu_title, gpu_unit, "{:.2f}")
    _bar_panel(axes[2], labels, colors, bandwidth, "Est. Effective Bandwidth",
               "GB/s, median, from " + ("GPU kernel time" if from_nsight else "GPU time"), "{:.1f}")

    fig.text(0.045, 0.95, "Benchmark results", fontsize=14, fontweight="bold", color=TEXT_PRIMARY, va="top")
    fig.text(0.045, 0.875, _subtitle(meta), fontsize=9, color=TEXT_SECONDARY, va="top")
    fig.text(0.045, 0.025, _footer(meta), fontsize=7.5, color=TEXT_SECONDARY)
    return {"status": "completed", **_save(fig, f"{meta['experiment']['name']}_benchmark.png", artifact_dir),
            "gpu_time_source": "nsight_kernel_time" if from_nsight else "cuda_events"}


def _hex_to_rgba(color: str, alpha: float) -> tuple[float, float, float, float]:
    h = color.lstrip("#")
    return (int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255, alpha)


def plot_invocations(meta: dict[str, Any], artifact_dir: Path) -> dict[str, Any]:
    """Small multiples: one panel per implementation, each on its own y-scale around its median."""
    gpu, from_nsight = _gpu_source(meta)
    n_impl = len(gpu)

    fig, axes = plt.subplots(1, n_impl, figsize=(12, 4.4), sharex=True)
    axes = [axes] if n_impl == 1 else list(axes)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.66, bottom=0.22, wspace=0.3)

    for ax, (impl, res) in zip(axes, gpu.items()):
        label, color = _impl_meta(impl)
        samples = res["samples_us"]
        med, sd = res["median"], res["std"]
        x = range(1, len(samples) + 1)

        # Same *relative* window for every panel (±5 % of its median, widened in 5 % steps only if
        # a sample falls outside), so variation is shown in proportion and panels line up.
        worst = max(abs(v - med) for v in samples) / med
        span = 0.05 * max(1, -(-worst // 0.05) if worst > 0.05 else 1)
        ax.set_ylim(med * (1 - span), med * (1 + span))
        ax.set_yticks([med * (1 + f * span) for f in (-1, -0.5, 0, 0.5, 1)])
        ax.set_xlim(1, len(samples))
        ax.axhspan(med - sd, med + sd, color=_hex_to_rgba(color, 0.10), linewidth=0, zorder=1)
        ax.axhline(med, color=color, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
        ax.plot(x, samples, color=color, linewidth=1.3, solid_joinstyle="round", zorder=3)

        _style_axes(ax, label, f"median {med:.2f} µs, std {sd:.3f} µs")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
        ax.tick_params(axis="x", labelsize=8, labelcolor=TEXT_SECONDARY)
        ax.set_xticks([1, 25, 50, 75, 100] if len(samples) == 100 else ax.get_xticks())
        ax.set_xlabel("Invocation", fontsize=8.5, color=TEXT_SECONDARY, labelpad=6)
        # colour key next to the panel title, so identity is not colour alone and matches other charts
        ax.add_patch(Rectangle((-0.035, 1.125), 0.022, 0.06, transform=ax.transAxes, facecolor=color,
                               edgecolor="none", clip_on=False))

    what = ("sum of kernel durations per invocation, idle gaps between kernels excluded (Nsight)"
            if from_nsight else "CUDA-event GPU time per invocation")
    fig.text(0.05, 0.95, "GPU execution time per invocation", fontsize=14, fontweight="bold",
             color=TEXT_PRIMARY, va="top")
    fig.text(0.05, 0.875, _subtitle(meta), fontsize=9, color=TEXT_SECONDARY, va="top")
    fig.text(0.05, 0.075, f"µs, {what}.", fontsize=7.5, color=TEXT_SECONDARY)
    fig.text(0.05, 0.045, f"Each y-axis spans ±{span:.0%} of that implementation's median; "
             "dashed line = median, band = ±1 std. GPU timestamps advance in 32 ns steps, so short "
             "kernels move between a few discrete values.", fontsize=7.5, color=TEXT_SECONDARY)
    fig.text(0.05, 0.015, _footer(meta), fontsize=7.5, color=TEXT_SECONDARY)
    return {"status": "completed", **_save(fig, f"{meta['experiment']['name']}_invocations.png", artifact_dir),
            "gpu_time_source": "nsight_kernel_time" if from_nsight else "cuda_events"}


def plot_all(meta: dict[str, Any], artifact_dir: Path) -> dict[str, Any]:
    """All figures for one run; a failure in one does not stop the others."""
    out: dict[str, Any] = {}
    for key, fn in (("benchmark", plot_benchmark_bars), ("invocations", plot_invocations)):
        try:
            out[key] = fn(meta, artifact_dir)
        except Exception as exc:
            out[key] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    return out
