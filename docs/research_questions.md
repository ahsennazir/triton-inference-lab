# Research Questions

See [research_scope.md](research_scope.md) for the full boundary, hypotheses and milestone plan.

## Primary question

Does the distribution of KV lengths within a decode batch change the optimal attention execution strategy, even when conventional shape-based selection would choose the same configuration? If so, can a lightweight context-aware selector recover that gap in end-to-end decode performance?

## Programme-level question

Can runtime-context-aware selection among pre-optimised Triton kernels improve end-to-end LLM decode performance over strong static, shape-keyed and compiler-generated baselines?
