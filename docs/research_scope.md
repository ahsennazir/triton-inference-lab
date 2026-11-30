# Research Scope

**Status:** adopted 2026-11-30.

This document defines the research boundary and the first investigation. It replaces the small-M GEMM first milestone in [PROJECT_SPEC.md §12](../PROJECT_SPEC.md) and the earlier research question. Where another doc conflicts with this one, this one takes precedence until that doc is updated.

## 1. Boundary

| | Commitment |
| --- | --- |
| **Theme** | Runtime-context-aware kernel selection |
| **Domain** | LLM decode inference, single GPU |
| **Initial operator** | Decode attention (one query token per sequence, GQA) |
| **Initial context variable** | Distribution of KV lengths within a batch |
| **Method** | Oracle-gap analysis first, then lightweight adaptive selection |
| **Evaluation** | Kernel latency, decode-step latency, throughput, dispatch overhead, behaviour across workload distributions |
| **Engineering output** | Reusable Triton kernel laboratory (this repository) |
| **Research output** | One focused systems paper |

**Core premise.** Static optimisation, or selection keyed only on shape, may not choose the best kernel when runtime conditions change. Milestone 1 tests that premise before we build anything that depends on it.

## 2. Research question

> Does the distribution of KV lengths within a decode batch change the optimal attention execution strategy, even when conventional shape-based selection would choose the same configuration? If so, can a lightweight context-aware selector recover that gap in end-to-end decode performance?

| Hypothesis | Claim | Level |
| --- | --- | --- |
| **H1** | For a fixed shape key, the fastest variant depends on the KV-length distribution. | Kernel |
| **H2** | The oracle's gain over shape-keyed selection is large enough to be visible in decode-step latency. | End-to-end |
| **H3** | A selector can capture part of that gain after paying its own dispatch cost. | End-to-end |

H1 is necessary but not sufficient. **The primary claim of the paper must rest on end-to-end measurements (H2, H3).** A 20% gain in the attention kernel may only produce a few percent overall. Both levels are reported, but they are never conflated.

A negative result for H1 or H2 is still a result. It gets reported, not hidden.

## 3. What "identical shape" means

Two batches can share tensor dimensions yet describe very different work. We distinguish four levels of description:

| Level | Description | Example contents |
| --- | --- | --- |
| **L0: Tensor shape** | Dimensions of the (possibly padded) tensors | `[B, H_kv, L_cap, D]`, dtype |
| **L1: Shape key** | What conventional selection keys on | `B`, `H_q`, `H_kv`, `D`, dtype, `L_max` (and sometimes total or mean length) |
| **L2: Length distribution** | Actual per-sequence KV lengths | `{L_1, …, L_B}` (`cache_seqlens`) |
| **L3: Physical layout** | Memory organisation of the cache | Page size, page table, page placement and fragmentation |

Definitions:

- A **shape-keyed selector** is any policy whose input is limited to L0 and L1.
- A **context-aware selector** may also read L2, and in later phases L3.
- Two batches have **identical shape** when their L1 keys are equal.

The per-sequence lengths are already on the device for any kernel that handles variable-length sequences. So L2 is *available* at runtime. The question is whether using it pays off.

**Padding rule.** Every variant and every baseline must skip work beyond each sequence's true length `L_i`. Kernels that compute over padded positions and then mask them out do not count as baselines. Without this rule, a "ragged-aware" gain would just mean "don't compute padding", which is trivial.

**Existing runtime heuristics sit at different levels.** As we understand them (to be confirmed from source before Experiment 3):

- FlashAttention-2's split heuristic works from L1 quantities.
- FlashInfer's decode planner reads per-request lengths, so it is already partly L2-aware.

FlashInfer is therefore the critical comparison. The claim cannot be "nobody uses lengths". It must be measured against the strongest planner that does.

### Controlled distributions

Two control modes separate the effects:

| Mode | Held fixed | Varied | Isolates |
| --- | --- | --- | --- |
| **A: fixed shape key** | `B`, `H_q`, `H_kv`, `D`, dtype, `L_max` | Length distribution (so total tokens `T = ΣL_i` changes) | What a shape-keyed selector cannot see |
| **B: fixed total work** | `B`, `H_q`, `H_kv`, `D`, dtype, `T` | Imbalance of the distribution | Load-balancing effects at equal total work |

Distribution families:
- **uniform:** all equal
- **single straggler:** one long sequence, the rest short
- **bimodal**
- **long-tailed:** e.g. lognormal
- **trace-derived:** added in the validation phase

Each family is described by an imbalance measure: `max/mean` and the coefficient of variation. That measure is the x-axis of the main figures. Every generated batch is deterministic, set by a seed.

## 4. KV-cache layouts

| Phase | Layout | Context variables |
| --- | --- | --- |
| **A (milestone 1)** | Contiguous preallocated cache `[B, H_kv, L_cap, D]` + `cache_seqlens` | L2 |
| **B (later)** | Paged cache: page size, page table | L2 + L3 |

Phase A comes first because it separates the effect of the length distribution from the effects of paging.

## 5. Variant pool

All variants are implemented in Triton. They share the same numerics:
- fp32 accumulation
- for split variants, the partial results are merged using their log-sum-exp values

Each variant passes the [validation](validation.md) gate before any of its timings are used.

| ID | Strategy | Notes |
| --- | --- | --- |
| **V0** | No split: one program per `(b, kv_head)` | Each program handles every query head in its GQA group and iterates over the full `L_i` |
| **V1** | Split-KV, fixed split count `S ∈ {2, 4, 8, 16, 32}` | Grid `(b, kv_head, split)` plus a combine step |
| **V2** | Length-proportional split | Per-sequence splits `⌈L_i / C⌉` for chunk size `C` |
| **V3** | Flattened work partitioning | Global list of fixed-size `(b, kv_head, chunk)` tiles spread over a persistent grid sized to the SM count |

Tunables per variant: `BLOCK_N`, `num_warps`, `num_stages`.

The combine step for split variants is part of the variant's cost and is always included in its timing.

## 6. Baselines

| Tier | Baseline | Role |
| --- | --- | --- |
| Reference | PyTorch SDPA per sequence on unpadded slices, fp32 | Correctness only. Never used as a speed baseline. |
| Fixed | Best single variant and configuration across the full evaluation set | Static optimisation |
| Shape-keyed | Best variant and configuration for each L1 key (the **shape-keyed oracle**) | Upper bound for *any* shape-keyed selector, including Triton autotune |
| Existing heuristics | FlashAttention-2 `flash_attn_with_kvcache` (its own split heuristic) and FlashInfer batch decode (its own planner) | Established runtime selection |
| Oracle | Best of the full variant pool for each batch | Upper bound for context-aware selection |

**The gap that matters** is oracle vs. the strongest of {shape-keyed oracle, FlashAttention-2, FlashInfer}. Comparing against the shape-keyed *oracle*, rather than one particular autotuner, means we never inflate the gap by using a weak shape-keyed policy.

Fairness:
- Same dtype, cache layout semantics, GQA handling and output semantics everywhere.
- All baselines respect `cache_seqlens`.

Excluded:
- FlashAttention-3, which needs Hopper.
- The SDPA-with-mask path in `mini_llm.py`, which computes over padding.

## 7. Milestone 1: oracle-gap study

The goal of milestone 1 is to establish whether the opportunity exists. It is **not** to produce a faster kernel, and no dispatcher is built during it.

### Experiment 1: Time breakdown

*How much of a decode step is spent in attention?*

**Setup**
- Run the mini Qwen3 harness with Qwen3-4B per-layer dimensions: hidden 2560, 32 Q / 8 KV heads, `D = 128`, intermediate 9728.
- Use random weights and fewer layers. Per-layer time shares carry over, and no checkpoint is needed.
- Before measuring, replace the `torch.cat` KV cache with a preallocated cache. Otherwise the cost of copying the cache contaminates the breakdown.

**Sweep:** `B` and context length.

**Measure**
- Attention's share of decode-step time, both as GPU kernel time and as wall time.
- Use Nsight Systems for this, separately from the benchmark timings.

**Output:** the attention fraction `f(B, L)`. This bounds the end-to-end gain: overall gain ≤ `f` × kernel gain.

### Experiment 2: Variant sweep

*Which variant is fastest under which KV distribution?*

**Grid**
- `B ∈ {1, 2, 4, 8, 16, 32, 64}`
- `L_max ∈ {512, 2k, 8k, 32k}`
- every distribution family × several imbalance levels
- both control modes

**Metrics**
- median latency and interquartile range
- achieved bandwidth against peak

Decode attention is memory-bound. Bytes moved ≈ `ΣL_i · H_kv · D · 2 (K and V) · bytes_per_element`.

**Output:** a map of which variant wins in each region.

### Experiment 3: Oracle gap

*How much better is the oracle than shape-keyed selection?*

For each workload, compute `gap = t_baseline / t_oracle − 1` against each baseline tier.

**Report the distribution of gaps, not only the mean,** at two levels:
- **Kernel level:** from Experiment 2.
- **Decode-step level:**
  - Estimate it with `f` from Experiment 1.
  - Then measure it directly in the harness by forcing the oracle's choice at every step.

### Experiment 4: Reproducibility

*Does the difference persist across repeated runs?*

**Procedure**
- At least 5 independent process launches, each with repeated timed iterations after warm-up (see [benchmark.md](benchmark.md)).
- Record SM clocks, power and temperature. Lock clocks where permitted.

**Report**
- Whether the winner ranking is stable across launches.
- Whether each gap exceeds run-to-run variability.

The RTX 2000 Ada is a low-power card, so power throttling is a specific risk to check.

### Exit gate

Proceed to milestone 2 only if all three hold:

1. The kernel-level gap against the strongest baseline exceeds `θ_kernel` on a non-trivial share of the distributions.
2. The decode-step gap exceeds `θ_e2e`.
3. Both survive Experiment 4.

**Fix the thresholds and record them here before Experiment 3 is run,** so they cannot be chosen after seeing the results.

| Threshold | Value | Fixed on |
| --- | --- | --- |
| `θ_kernel` | TBD | |
| `θ_e2e` | TBD | |

If the gate fails, we report the negative result and choose the next context variable from §10.

## 8. Hardware and software

| Item | Value |
| --- | --- |
| GPU | NVIDIA RTX 2000 Ada Generation (sm_89), 22 SMs, 16 GB |
| Driver / CUDA | 595.91.07 / 12.8 |
| PyTorch / Triton | 2.8.0 / 3.4.0 |
| FlashAttention-2, FlashInfer | Not yet installed. Pin versions on install. |

Record the full environment for every published result (see [hardware.md](hardware.md)).

**SM count.** At Qwen3-4B dimensions, V0 launches `B × 8` programs. That is 8 programs on 22 SMs at `B = 1`, and about 1.5 waves at `B = 4`. On a GPU this small, the split choice is sensitive at small batch sizes. That helps the study, but it threatens generalisation: results may not carry over to GPUs with 100+ SMs. Validating on a larger GPU is an explicit later step.

**Memory.**
- Kernel-level experiments need only one layer's cache: 4 KiB per token in bf16 at Qwen3-4B dimensions. Memory is not a constraint for them.
- The full Qwen3-4B needs about 8 GB of bf16 weights and 144 KiB per cached token across 36 layers. That leaves room for roughly 40k cached tokens.
- Real-model validation is therefore feasible but bounded. Larger models are out of scope on this hardware.

## 9. Not in milestone 1

- **Dispatcher implementation.** Dispatch overhead is *measured* in milestone 2. We set no budget for it in advance: host-side and device-side dispatch differ in cost by orders of magnitude, and we need to measure whether CUDA graph capture makes host-side selection impractical.
- **CUDA graph integration**
- **Paged KV layout:** phase B
- **Prefill, mixed prefill/decode batches**
- **Operators other than decode attention**
- **Quantized KV cache, multi-GPU**
- **Real checkpoint and serving traces:** the validation stage

## 10. Roadmap

| Milestone | Content |
| --- | --- |
| **M1** | Oracle-gap study (Experiments 1–4) → exit gate |
| **M2** | Selector design. Measure dispatch overhead for host-side and device-side dispatch, and test compatibility with CUDA graph capture. |
| **M3** | End-to-end validation on Qwen3-4B with realistic length distributions from serving traces |
| **M4** | Further context variables: paged layout (L3), mixed prefill/decode batches, concurrent kernels. Then the paper. |
