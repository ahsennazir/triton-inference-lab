# Validation

Does our implementation produce correct results?

Validation answers:

> Does our Triton implementation produce the same mathematically correct result as the reference implementation?

## GEMM

For GEMM, the reference is PyTorch:

$$
C_{\text{ref}} = AB
$$

$$
C_{\text{triton}} = \operatorname{TritonGEMM}(A, B)
$$

We compare the outputs.

## What we validate

- Numerical correctness.
- Maximum absolute error.
- Maximum relative error.
- Mean absolute error.
- Correct output dimensions and dtype.
- Boundary dimensions and non-divisible tile sizes.

For BF16, exact equality is generally inappropriate because floating-point accumulation and rounding can differ.

We should also test different matrix sizes, particularly the dimensions encountered in Qwen3-4B.

## Correctness gate

Validation is a correctness gate. A faster kernel that produces incorrect results is not an improvement.
