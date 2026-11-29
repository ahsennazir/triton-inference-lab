import torch

from experiments.examples.mini_llm import Qwen3ForCausalLM, tiny_qwen3_config

from experiments.configs.settings import set_seed

import torch.nn as nn

from kernels.gemm.gemm_basic import triton_linear
import time

import numpy as np

class TritonLinear(nn.Module):
    def __init__(self, weight, bias=None):
        super().__init__()

        self.weight = weight
        self.bias = bias

    def forward(self, x):
        return triton_linear(x, self.weight, self.bias)

set_seed()

device = "cuda" if torch.cuda.is_available() else "cpu"

config = tiny_qwen3_config()
model = Qwen3ForCausalLM(config).to(device).eval()


def replace_linear_layers(module):
    for name, child in list(module.named_children()):

        if isinstance(child, nn.Linear):
            replacement = TritonLinear(
                child.weight,
                child.bias
            )

            setattr(module, name, replacement)

        else:
            replace_linear_layers(child)

replace_linear_layers(model)

print(f"Device: {device}")
print(f"Params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

batch, prompt_len, new_tokens = 2, 16, 8
input_ids = torch.randint(0, config.vocab_size, (batch, prompt_len), device=device)


def fn():
    with torch.no_grad():
        # Prefill (with labels to get a loss)
        out = model(input_ids, use_cache=True, labels=input_ids)
        print("Prefill logits:", tuple(out["logits"].shape))
        print("Loss:", out["loss"].item())

        # Greedy decode with KV cache
        past = out["past_key_values"]
        next_token = out["logits"][:, -1].argmax(-1, keepdim=True)
        generated = [next_token]
        for _ in range(new_tokens - 1):
            out = model(next_token, past_key_values=past, use_cache=True)
            past = out["past_key_values"]
            next_token = out["logits"][:, -1].argmax(-1, keepdim=True)
            generated.append(next_token)

        generated = torch.cat(generated, dim=1)
        print("Generated token ids:", generated.tolist())
        print("Final KV length:", past[0][0].shape[2])

        # Sanity check: cached decode matches a full forward pass
        full_ids = torch.cat([input_ids, generated[:, :-1]], dim=1)
        full_logits = model(full_ids)["logits"][:, -1]
        max_diff = (full_logits - out["logits"][:, -1]).abs().max().item()
        print(f"KV-cache vs full-forward max diff: {max_diff:.2e}")


def benchmark(fn, warmup=10, iterations=50):
    # Warm-up
    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()

    times = []

    for _ in range(iterations):
        torch.cuda.synchronize()
        start = time.perf_counter()

        fn()

        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)

    return {
        "mean_ms": np.mean(times) * 1000,
        "median_ms": np.median(times) * 1000,
        "std_ms": np.std(times) * 1000,
    }

print(benchmark(fn, warmup=10, iterations=50))