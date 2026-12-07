"""Shared experiment infrastructure: config, correctness, benchmarking, profiling, metadata.

Nothing in this package imports a specific kernel. Kernels plug in through
``framework.runner.Workload`` and ``framework.runner.main``.
"""
