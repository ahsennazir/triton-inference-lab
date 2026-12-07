"""Framework unit tests (no GPU required)."""

import copy

import pytest
import torch

import framework.metadata as md
from framework.benchmark import PROFILE_CHILD_ENV, ProfilerActiveError, run_benchmark, under_profiler
from framework.config import SHARED, ConfigError, config_hash, validate_config
from framework.correctness import ToleranceError, compare, tolerance_for
from framework.profiling import _parse_stats_output, build_nsys_command
from kernels.rmsnorm.config import CONFIG


def test_rmsnorm_config_is_valid():
    validate_config(CONFIG)


def test_config_hash_is_deterministic_and_sensitive():
    same = copy.deepcopy(CONFIG)
    assert config_hash(same) == config_hash(CONFIG)
    changed = copy.deepcopy(CONFIG)
    changed["num_warps"] = 8
    assert config_hash(changed) != config_hash(CONFIG)
    shared = copy.deepcopy(SHARED)
    shared["benchmark"]["measurement_iterations"] += 1
    assert config_hash(CONFIG, shared) != config_hash(CONFIG)


def test_config_hash_ignores_key_order_and_tuple_vs_list():
    a = {"input_shape": (1, 2048), "dtype": "float32"}
    b = {"dtype": "float32", "input_shape": [1, 2048]}
    assert config_hash(a) == config_hash(b)


def test_validate_config_rejects_missing_required_key():
    bad = copy.deepcopy(CONFIG)
    del bad["dtype"]
    with pytest.raises(ConfigError):
        validate_config(bad)


def test_tolerance_must_be_declared_per_dtype():
    assert tolerance_for(CONFIG, "float32") == {"atol": 1e-6, "rtol": 1e-5}
    with pytest.raises(ToleranceError):
        tolerance_for(CONFIG, "float64")
    override = {**CONFIG, "tolerances": {"float32": {"atol": 1e-4, "rtol": 1e-4}}}
    assert tolerance_for(override, "float32") == {"atol": 1e-4, "rtol": 1e-4}


def test_compare_pass_and_fail():
    e = torch.tensor([1.0, -2.0, 4.0])
    ok = compare(e + 1e-7, e, atol=1e-6, rtol=1e-5, reference="test")
    assert ok["passed"] and ok["max_abs_error"] < 1e-6
    bad = compare(e * 1.01, e, atol=1e-6, rtol=1e-5, reference="test")
    assert not bad["passed"] and bad["mismatched_elements"] == 3
    nan = compare(torch.tensor([float("nan"), 1.0]), torch.tensor([0.0, 1.0]), atol=1, rtol=1, reference="t")
    assert not nan["passed"] and not nan["all_finite"]


def test_artifact_dirs_never_collide(tmp_path, monkeypatch):
    monkeypatch.setattr(md, "ARTIFACTS_ROOT", tmp_path)
    first = md.create_artifact_dir("k", "abc", "cfg")
    md.write_metadata(first, {"run": 1})
    second = md.create_artifact_dir("k", "abc", "cfg")
    assert first.name == "abc_cfg" and second.name == "abc_cfg_run2"
    with pytest.raises(FileExistsError):
        md.write_metadata(first, {"run": "overwrite"})


def test_commit_id_marks_dirty_trees():
    assert md.commit_id({"commit": "0123456789abcdef", "dirty": True}) == "0123456789ab-dirty"
    assert md.commit_id({"commit": None, "dirty": None}) == "nogit"


def test_benchmark_refuses_under_profiler(monkeypatch):
    monkeypatch.setenv(PROFILE_CHILD_ENV, "1")
    assert under_profiler()
    with pytest.raises(ProfilerActiveError):
        run_benchmark(lambda: None, warmup_iterations=1, measurement_iterations=1)


def test_nsys_command_gpu_metrics_off_by_default(tmp_path):
    cmd = build_nsys_command(SHARED["profiling"], tmp_path / "profile", ["python", "x.py"])
    assert "--trace=cuda,osrt,nvtx" in cmd and "--cuda-memory-usage=true" in cmd
    assert not any(c.startswith("--gpu-metrics") for c in cmd)


def test_parse_stats_output_splits_sections():
    text = (
        "Generating SQLite file p.sqlite from p.nsys-rep\n"
        "Processing [p.sqlite] with [/opt/nsys/reports/cuda_gpu_kern_sum.py]... \n"
        "Time (%),Instances,Name\n100.0,120,rmsnorm_kernel\n\n"
        "Processing [p.sqlite] with [/opt/nsys/reports/cuda_gpu_mem_size_sum.py]... \n"
        "SKIPPED: p.sqlite does not contain CUDA memory data.\n"
    )
    parsed = _parse_stats_output(text)
    assert parsed["cuda_gpu_kern_sum"] == [{"Time (%)": "100.0", "Instances": "120", "Name": "rmsnorm_kernel"}]
    assert parsed["cuda_gpu_mem_size_sum"] == []
