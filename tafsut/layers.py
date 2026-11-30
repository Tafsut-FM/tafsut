"""Tensor operators for the Tafsut patch transformer.

Parameter paths mirror the on-disk checkpoint schema. Both checkpoint
generations share the execution path, with optional gates in format 2.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _activation(name):
    functions = {
        "relu": F.relu,
        "gelu": F.gelu,
        "silu": F.silu,
        "swish": F.silu,
        "tanh": torch.tanh,
    }
    return functions[name.split("-")[-1]]


class InstanceNorm(nn.Module):
    """History population statistics; the same pair is reused by the adapter."""

    def __init__(self, eps=1e-6, use_arcsinh=False):
        super().__init__()
        self.eps = eps
        self.use_arcsinh = use_arcsinh

    def forward(self, x, loc_scale=None):
        values = x.float()
        if loc_scale is None:
            center = values.nanmean(-1, keepdim=True).nan_to_num(nan=0.0)
            variance = (values - center).square().nanmean(-1, keepdim=True)
            spread = variance.sqrt().nan_to_num(nan=1.0)
        else:
            center, spread = (v.float() for v in loc_scale)
        spread = spread.masked_fill(spread == 0, self.eps)
        standardized = (values - center) / spread
        if self.use_arcsinh:
            standardized = standardized.asinh()
        return standardized.to(x.dtype), (center, spread)

    def inverse(self, x, loc_scale):
        center, spread = loc_scale
        z = x.float()
        if self.use_arcsinh:
            z = z.sinh()
        return (z * spread + center).to(x.dtype)


class PatchProjection(nn.Module):
    """Shared residual MLP design for patch inputs and forecast outputs."""

    def __init__(self, cfg, inputs, outputs):
        super().__init__()
        self.hidden_layer = nn.Linear(inputs, cfg.d_ff)
        self.output_layer = nn.Linear(cfg.d_ff, outputs)
        self.residual_layer = nn.Linear(inputs, outputs)
        self.activation = _activation(cfg.feed_forward_proj)
        self.dropout = nn.Dropout(cfg.dropout_rate)

    def forward(self, patches):
        hidden = self.activation(self.hidden_layer(patches))
        return self.residual_layer(patches) + self.dropout(self.output_layer(hidden))


class ChannelGain(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(cfg.d_model))
        self.epsilon = cfg.layer_norm_epsilon

    def forward(self, x):
        reciprocal_rms = (
            x.float().square().mean(-1, keepdim=True) + self.epsilon
        ).rsqrt()
        return self.weight * (x * reciprocal_rms).to(self.weight.dtype)


class RotaryGrid(nn.Module):
    def __init__(self, width, theta):
        super().__init__()
        exponents = torch.arange(0, width, 2, dtype=torch.float32) / width
        self.register_buffer(
            "frequencies", (theta**exponents).reciprocal(), persistent=False
        )

    def forward(self, length, dtype, device):
        positions = torch.arange(length, dtype=torch.float32, device=device)
        angles = torch.outer(positions, self.frequencies.float())
        phase = torch.cat((angles, angles), dim=-1)
        return phase.cos().to(dtype), phase.sin().to(dtype)


def _rotate(vectors, phase):
    cosine, sine = (part.to(vectors.dtype) for part in phase)
    left, right = vectors.chunk(2, dim=-1)
    orthogonal = torch.cat((-right, left), dim=-1)
    return vectors * cosine + orthogonal * sine


class TemporalAttention(nn.Module):
    def __init__(self, cfg, *, gated, depth):
        super().__init__()
        self.heads = cfg.num_heads
        self.width = cfg.d_kv
        self.kv_heads = (cfg.num_key_value_heads or self.heads) if gated else self.heads
        if self.heads % self.kv_heads:
            raise ValueError(
                "The key/value head count must divide the query head count"
            )
        self.q = nn.Linear(cfg.d_model, self.heads * self.width, bias=False)
        self.k = nn.Linear(cfg.d_model, self.kv_heads * self.width, bias=False)
        self.v = nn.Linear(cfg.d_model, self.kv_heads * self.width, bias=False)
        self.o = nn.Linear(self.heads * self.width, cfg.d_model, bias=False)
        self.attention_gate = None
        self.value_residual_lambdas = None
        if gated:
            self.attention_gate = nn.Linear(cfg.d_model, self.heads)
            nn.init.zeros_(self.attention_gate.weight)
            nn.init.constant_(self.attention_gate.bias, cfg.attention_gate_init_bias)
            if depth:
                self.value_residual_lambdas = nn.Parameter(torch.tensor([0.0, 1.0]))
        self.dropout = cfg.dropout_rate
        self.backend = cfg.attn_implementation

    def forward(self, tokens, mask, phase, first_values):
        def split(projection, count):
            return projection(tokens).unflatten(-1, (count, self.width)).transpose(1, 2)

        q = _rotate(split(self.q, self.heads), phase)
        k = _rotate(split(self.k, self.kv_heads), phase)
        values = split(self.v, self.kv_heads)
        if first_values is None:
            first_values = values
        if self.value_residual_lambdas is not None:
            mix = self.value_residual_lambdas.to(values.dtype)
            values = mix[0] * first_values + mix[1] * values
        grouped = self.kv_heads != self.heads
        dropout = self.dropout if self.training else 0.0
        if self.backend == "eager":
            logits = q @ k.transpose(-2, -1) + mask
            weights = F.dropout(logits.float().softmax(-1).to(values.dtype), p=dropout)
            result = weights @ values
        else:
            options = {"attn_mask": mask, "dropout_p": dropout, "scale": 1.0}
            if grouped:
                try:
                    result = F.scaled_dot_product_attention(
                        q, k, values, enable_gqa=True, **options
                    )
                except TypeError:
                    # PyTorch 2.1–2.4 use explicit head expansion for grouped attention.
                    copies = self.heads // self.kv_heads
                    result = F.scaled_dot_product_attention(
                        q,
                        k.repeat_interleave(copies, dim=1),
                        values.repeat_interleave(copies, dim=1),
                        **options,
                    )
            else:
                result = F.scaled_dot_product_attention(q, k, values, **options)
        result = result.transpose(1, 2)
        if self.attention_gate is not None:
            result = result * self.attention_gate(tokens).sigmoid().unsqueeze(-1)
        return self.o(result.flatten(-2)), first_values


class TokenMLP(nn.Module):
    def __init__(self, cfg, gated):
        super().__init__()
        self.wi = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.wi_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False) if gated else None
        self.wo = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.activation = _activation(cfg.feed_forward_proj)
        self.dropout = nn.Dropout(cfg.dropout_rate)

    def forward(self, tokens):
        features = self.wi(tokens)
        if self.wi_gate is None:
            features = self.activation(features)
        else:
            features = F.silu(self.wi_gate(tokens)) * features
        return self.wo(self.dropout(features))


class TransformerStage(nn.Module):
    def __init__(self, cfg, gated, depth):
        super().__init__()
        self.layer = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "layer_norm": ChannelGain(cfg),
                        "self_attention": TemporalAttention(
                            cfg, gated=gated, depth=depth
                        ),
                    }
                ),
                nn.ModuleDict(
                    {
                        "layer_norm": ChannelGain(cfg),
                        "mlp": TokenMLP(cfg, gated),
                    }
                ),
            ]
        )
        self.dropout = nn.Dropout(cfg.dropout_rate)

    def forward(self, tokens, mask, phase, first_values):
        attention, feed_forward = self.layer
        delta, first_values = attention["self_attention"](
            attention["layer_norm"](tokens), mask, phase, first_values
        )
        tokens = tokens + self.dropout(delta)
        delta = feed_forward["mlp"](feed_forward["layer_norm"](tokens))
        return tokens + self.dropout(delta), first_values


class PatchTransformer(nn.Module):
    def __init__(self, cfg, gated):
        super().__init__()
        self.block = nn.ModuleList(
            TransformerStage(cfg, gated, depth) for depth in range(cfg.num_layers)
        )
        self.final_layer_norm = ChannelGain(cfg)
        self.rotary = RotaryGrid(cfg.d_kv, cfg.rope_theta)
        self.dropout = nn.Dropout(cfg.dropout_rate)

    def forward(self, tokens, valid):
        phase = self.rotary(tokens.size(1), tokens.dtype, tokens.device)
        mask = (~valid[:, None, None, :]).to(tokens.dtype) * torch.finfo(
            tokens.dtype
        ).min
        first_values = None
        states = self.dropout(tokens)
        for stage in self.block:
            states, first_values = stage(states, mask, phase, first_values)
        return self.dropout(self.final_layer_norm(states))
