from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

@dataclass
class Qwen3Config:
    vocab_size: int = 151936
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_hidden_layers: int = 36

    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128

    max_position_embeddings: int = 40960
    rope_theta: float = 1_000_000.0

    rms_norm_eps: float = 1e-6
    attention_dropout: float = 0.0
    attention_bias: bool = False
    initializer_range: float = 0.02

    tie_word_embeddings: bool = True

    def __post_init__(self):
        assert self.num_attention_heads % self.num_key_value_heads == 0
        assert self.head_dim % 2 == 0


# ---------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        input_dtype = x.dtype

        x = x.float()
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)

        return self.weight * x.to(input_dtype)


# ---------------------------------------------------------
# Rotary Positional Embedding
# ---------------------------------------------------------

class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, theta=1_000_000.0):
        super().__init__()

        inv_freq = 1.0 / (
            theta ** (
                torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
            )
        )

        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids, dtype):
        freqs = (
            position_ids.float().unsqueeze(-1)
            * self.inv_freq.to(position_ids.device)
        )

        emb = torch.cat((freqs, freqs), dim=-1)

        cos = emb.cos().to(dtype)
        sin = emb.sin().to(dtype)

        return cos, sin


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]

    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q, k, cos, sin):
    # q, k: [batch, heads, sequence, head_dim]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin

    return q, k


# ---------------------------------------------------------
# Grouped Query Attention
# ---------------------------------------------------------

def repeat_kv(x, num_repeats):
    # [B, KV_heads, S, D] -> [B, Q_heads, S, D]

    if num_repeats == 1:
        return x

    batch, kv_heads, seq_len, head_dim = x.shape

    x = x[:, :, None, :, :].expand(
        batch, kv_heads, num_repeats, seq_len, head_dim
    )

    return x.reshape(
        batch, kv_heads * num_repeats, seq_len, head_dim
    )


class Qwen3Attention(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim

        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim ** -0.5
        self.dropout = config.attention_dropout

        hidden = config.hidden_size
        bias = config.attention_bias

        self.q_proj = nn.Linear(
            hidden, self.num_heads * self.head_dim, bias=bias
        )
        self.k_proj = nn.Linear(
            hidden, self.num_kv_heads * self.head_dim, bias=bias
        )
        self.v_proj = nn.Linear(
            hidden, self.num_kv_heads * self.head_dim, bias=bias
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, hidden, bias=bias
        )

        # Qwen3-specific per-head normalization
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(
        self,
        hidden_states,
        cos,
        sin,
        position_ids,
        past_key_value=None,
        attention_mask=None,
        use_cache=False,
    ):
        batch, seq_len, _ = hidden_states.shape

        # Q projection: [B, S, H * D]
        # K/V projections: [B, S, KV * D]

        q = self.q_proj(hidden_states).view(
            batch, seq_len, self.num_heads, self.head_dim
        )

        k = self.k_proj(hidden_states).view(
            batch, seq_len, self.num_kv_heads, self.head_dim
        )

        v = self.v_proj(hidden_states).view(
            batch, seq_len, self.num_kv_heads, self.head_dim
        )

        # Normalize Q and K independently along head_dim
        q = self.q_norm(q)
        k = self.k_norm(k)

        # [B, S, heads, D] -> [B, heads, S, D]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Apply RoPE to Q and K; V remains unchanged
        q, k = apply_rope(q, k, cos, sin)

        # Append previously cached K/V
        if past_key_value is not None:
            past_k, past_v = past_key_value

            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        present_key_value = (k, v) if use_cache else None

        # GQA: expand KV heads to match Query heads
        k = repeat_kv(k, self.num_kv_groups)
        v = repeat_kv(v, self.num_kv_groups)

        # Causal mask using absolute token positions.
        # This also handles single-token decoding with a KV cache.
        kv_len = k.shape[2]

        query_positions = position_ids.unsqueeze(-1)
        key_positions = torch.arange(
            kv_len, device=hidden_states.device
        ).view(1, 1, kv_len)

        causal_mask = key_positions <= query_positions

        # Optional padding mask: [B, KV_length]
        if attention_mask is not None:
            padding_mask = attention_mask[:, None, :kv_len].bool()
            causal_mask = causal_mask & padding_mask

        causal_mask = causal_mask.unsqueeze(1)

        # Scaled dot-product attention
        attn_output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=causal_mask,
            dropout_p=self.dropout if self.training else 0.0,
            scale=self.scaling,
        )

        # [B, heads, S, D] -> [B, S, heads * D]
        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(batch, seq_len, -1)
        )

        attn_output = self.o_proj(attn_output)

        return attn_output, present_key_value


# ---------------------------------------------------------
# SwiGLU MLP
# ---------------------------------------------------------

class Qwen3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )

        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )

        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)

        return self.down_proj(gate * up)


# ---------------------------------------------------------
# Decoder Layer
# ---------------------------------------------------------

class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.input_layernorm = RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )

        self.self_attn = Qwen3Attention(config)

        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )

        self.mlp = Qwen3MLP(config)

    def forward(
        self,
        hidden_states,
        cos,
        sin,
        position_ids,
        past_key_value=None,
        attention_mask=None,
        use_cache=False,
    ):
        # Pre-norm attention + residual
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        hidden_states, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            cos=cos,
            sin=sin,
            position_ids=position_ids,
            past_key_value=past_key_value,
            attention_mask=attention_mask,
            use_cache=use_cache,
        )

        hidden_states = residual + hidden_states

        # Pre-norm MLP + residual
        residual = hidden_states

        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)

        hidden_states = residual + hidden_states

        return hidden_states, present_key_value


# ---------------------------------------------------------
# Qwen3 Model
# ---------------------------------------------------------

class Qwen3Model(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size
        )

        self.layers = nn.ModuleList([
            Qwen3DecoderLayer(config)
            for _ in range(config.num_hidden_layers)
        ])

        self.norm = RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )

        self.rotary_emb = RotaryEmbedding(
            config.head_dim, config.rope_theta
        )

    def forward(
        self,
        input_ids,
        attention_mask=None,
        past_key_values=None,
        use_cache=False,
    ):
        batch, seq_len = input_ids.shape

        past_length = (
            past_key_values[0][0].shape[2]
            if past_key_values is not None
            else 0
        )

        position_ids = torch.arange(
            past_length,
            past_length + seq_len,
            device=input_ids.device,
        ).unsqueeze(0).expand(batch, -1)

        hidden_states = self.embed_tokens(input_ids)

        cos, sin = self.rotary_emb(
            position_ids, hidden_states.dtype
        )

        presents = [] if use_cache else None

        for i, layer in enumerate(self.layers):
            past = (
                past_key_values[i]
                if past_key_values is not None
                else None
            )

            hidden_states, present = layer(
                hidden_states=hidden_states,
                cos=cos,
                sin=sin,
                position_ids=position_ids,
                past_key_value=past,
                attention_mask=attention_mask,
                use_cache=use_cache,
            )

            if use_cache:
                presents.append(present)

        hidden_states = self.norm(hidden_states)

        return hidden_states, presents


# ---------------------------------------------------------
# Causal Language Model
# ---------------------------------------------------------

class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.model = Qwen3Model(config)

        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )

        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def forward(
        self,
        input_ids,
        attention_mask=None,
        past_key_values=None,
        use_cache=False,
        labels=None,
    ):
        hidden_states, presents = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

        logits = self.lm_head(hidden_states)

        loss = None

        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

        return {
            "logits": logits,
            "loss": loss,
            "past_key_values": presents,
        }


# ---------------------------------------------------------
# Example configurations
# ---------------------------------------------------------

def tiny_qwen3_config():
    # Reduced dimensions for experiments.
    # Architectural components remain Qwen3-style.

    return Qwen3Config(
        vocab_size=32000,
        hidden_size=512,
        intermediate_size=1536,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=4096,
    )


def qwen3_4b_config():
    # Official Qwen3-4B architecture dimensions.

    return Qwen3Config()


# ---------------------------------------------------------
# Quick test
# ---------------------------------------------------------

if __name__ == "__main__":
    config = tiny_qwen3_config()

    model = Qwen3ForCausalLM(config)

    input_ids = torch.randint(
        0, config.vocab_size, (2, 16)
    )

    # Prefill
    output = model(input_ids, use_cache=True)

    print("Logits:", output["logits"].shape)
    print("Loss:", output["loss"])
    print("KV layers:", len(output["past_key_values"]))

    # Decode one additional token using the KV cache
    next_token = torch.randint(
        0, config.vocab_size, (2, 1)
    )

    decoded = model(
        next_token,
        past_key_values=output["past_key_values"],
        use_cache=True,
    )

    print("Decode logits:", decoded["logits"].shape)
    print(
        "Updated KV length:",
        decoded["past_key_values"][0][0].shape[2],
    )
