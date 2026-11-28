# Attention Support

## 1. Supported Architectures

The testbed supports three attention architectures:

| Architecture | Query Heads | KV Heads | Description |
|---|---:|---:|---|
| Multi-Head Attention (MHA) | H | H | Each Query head has independent Key and Value heads |
| Grouped Query Attention (GQA) | H | G | Multiple Query heads share Key and Value heads |
| Multi-Query Attention (MQA) | H | 1 | All Query heads share a single Key and Value head |

The number of Query heads must be divisible by the number of KV heads.

## 2. Supported Operations

- Query, Key and Value projections
- Query and Key normalization (QK-Norm)
- Rotary Positional Embeddings (RoPE)
- Scaled dot-product attention
- Causal attention masking
- Softmax
- GQA/MQA Key and Value head mapping
- Attention output aggregation
- Output projection
- KV cache storage and retrieval

## 3. Workload Modes

| Mode | Description |
|---|---|
| Prefill | Process multiple input tokens in parallel |
| Decode | Generate tokens using previously cached Keys and Values |

## 4. Configurable Parameters

- `batch_size`
- `sequence_length`
- `kv_sequence_length`
- `hidden_size`
- `num_attention_heads`
- `num_key_value_heads`
- `head_dim`
- `dtype` (FP32, FP16, BF16)
- `causal`
- `dropout`

## 5. Benchmarking Metrics

- Kernel latency
- Throughput
- GPU memory consumption
- Numerical correctness
- Performance scaling with batch size and sequence length

Each operation should be benchmarked independently where applicable, as well as within the complete attention pipeline.
