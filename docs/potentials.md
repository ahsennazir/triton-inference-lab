# Potentials

Optimization candidates found while reading the model code. Each entry gives the target, why it might help, and how to test it. None of these is assumed to win until it is measured.

## 1. Fuse SiLU and element-wise multiply (SwiGLU)

**Target:** `Qwen3MLP.forward` in [`experiments/examples/mini_llm.py`](../experiments/examples/mini_llm.py)

```python
gate = F.silu(self.gate_proj(x))
up = self.up_proj(x)
return self.down_proj(gate * up)
```

**Current behaviour.** In eager PyTorch, `F.silu` and `gate * up` are two kernel launches, and the SiLU output is a full intermediate tensor of shape `[B, S, intermediate_size]`:

| Step | Reads | Writes |
| --- | --- | --- |
| `silu(gate)` | `gate` | `act` |
| `act * up` | `act`, `up` | `out` |
| **Total** | 3 tensors | 2 tensors |

**Proposed.** One Triton kernel computes `out = gate * sigmoid(gate) * up` per element:

| Step | Reads | Writes |
| --- | --- | --- |
| `swiglu(gate, up)` | `gate`, `up` | `out` |

**Expected effect.**
- Memory traffic goes from 5 to 3 tensor passes, so about 40% less for this op. The op is memory-bound, so runtime should drop by roughly that much.
- One kernel launch instead of two.
- The `act` intermediate is never allocated.

**Sizes.** `intermediate_size` is 1536 in `tiny_qwen3_config` and 9728 in Qwen3-4B. At decode (M = batch, S = 1), each tensor is only `B × 9728` elements, so the saving will mostly come from the removed launch. At prefill (M = B × S in the thousands), memory traffic dominates.

**Caveat.** The `gate_proj`, `up_proj` and `down_proj` GEMMs take far more time than this element-wise step. The gain for the whole MLP will be small, so report it both per op and per MLP block.

**Implementation notes.**
- Location: `kernels/swiglu/` (currently empty).
- 1-D grid over `numel`, `BLOCK_SIZE` tuned with `triton.autotune`.
- Compute the sigmoid in fp32 and cast back to the input dtype, matching the precision PyTorch uses for bf16/fp16.
- Optional variant: accept a single `[M, 2 × I]` tensor from a merged gate/up projection, so both halves are read from one buffer.

**Validation.** Compare against `F.silu(gate) * up` for fp32, fp16 and bf16, over decode shapes (M = 1–64) and prefill shapes. Use `torch.testing.assert_close` with tolerances set per dtype.

**Benchmark.** Compare against three baselines: eager PyTorch (two kernels), `torch.compile` (which may already fuse these two ops), and the Triton kernel. Report latency and achieved bandwidth as a fraction of peak HBM bandwidth.

**Follow-up.** Move the SwiGLU into the epilogue of the gate/up GEMM, so `gate` and `up` are never written to global memory at all. This links to the small-M GEMM work in `kernels/gemm/`.
