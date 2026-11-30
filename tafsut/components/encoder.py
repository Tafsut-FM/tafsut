"""History-conditioned patch forecasting for Tafsut checkpoints."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import nn
from torch.nn import functional as F

from ..layers import InstanceNorm, PatchProjection, PatchTransformer


@dataclass
class ForecastConfig:
    context_length: int = 1024
    prediction_length: int = 32
    input_patch_size: int = 32
    output_patch_size: int = 32
    input_patch_stride: int = 32
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    use_arcsinh: bool = True
    time_encoding_scale: int | None = None
    use_constant_series_fallback: bool = True
    constant_fallback_eval_only: bool = True
    constant_atol: float = 1e-6
    constant_rtol: float = 1e-4
    constant_tail_fraction: float = 0.5
    d_model: int = 512
    d_kv: int = 64
    d_ff: int = 1024
    num_layers: int = 6
    num_heads: int = 8
    dropout_rate: float = 0.1
    layer_norm_epsilon: float = 1e-6
    feed_forward_proj: str = "relu"
    rope_theta: float = 10000.0
    attention_gate_init_bias: float = 2.0
    residual_gate_init_bias: float = 2.0
    num_key_value_heads: int | None = None

    use_reg_token: ClassVar[bool] = True
    attn_implementation: ClassVar[str] = "sdpa"


@dataclass
class ForecastOutput:
    quantile_preds: torch.Tensor
    quantile_preds_scaled: torch.Tensor
    loc_scale: tuple[torch.Tensor, torch.Tensor]
    constant_fallback_mask: torch.Tensor | None = None
    constant_fallback_value: torch.Tensor | None = None


def _history_grid(values, width, stride):
    """Cover the latest observation and pad only the oldest patch."""
    count = 1 + max(0, math.ceil((values.size(-1) - width) / stride))
    padding = width + (count - 1) * stride - values.size(-1)
    return F.pad(values, (padding, 0), value=float("nan")).unfold(-1, width, stride)


def _stable_levels(history, cfg):
    """Median level for a constant series or a sufficiently long stable suffix.

    Missing steps do not interrupt a run. All counts use observed samples.
    """
    known = history.isfinite()
    positions = torch.arange(history.size(-1), device=history.device)
    last_index = torch.where(known, positions, -1).amax(-1, keepdim=True)
    last = history.gather(-1, last_index.clamp_min(0))
    tolerance = {"rtol": cfg.constant_rtol, "atol": cfg.constant_atol}
    mismatches = known & ~torch.isclose(history, last, **tolerance)
    boundary = torch.where(mismatches, positions, -1).amax(-1, keepdim=True)
    tail = known & (positions > boundary)
    all_median = history.nanmedian(-1, keepdim=True).values
    all_stable = (torch.isclose(history, all_median, **tolerance) | ~known).all(
        -1, keepdim=True
    )
    long_tail = tail.sum(-1, keepdim=True) > cfg.constant_tail_fraction * known.sum(
        -1, keepdim=True
    )
    take = (last_index >= 0) & (all_stable | long_tail)
    tail_median = (
        history.masked_fill(~tail, float("nan")).nanmedian(-1, keepdim=True).values
    )
    level = torch.where(all_stable, all_median, tail_median)
    return take.squeeze(-1), level.masked_fill(~take, float("nan"))


class PatchForecaster(nn.Module):
    def __init__(self, cfg, *, gated):
        super().__init__()
        if cfg.d_kv % 2 or cfg.d_model != cfg.num_heads * cfg.d_kv:
            raise ValueError(
                "Rotary attention requires even head widths and matching model dimensions"
            )
        if cfg.input_patch_size != cfg.output_patch_size or cfg.input_patch_stride < 1:
            raise ValueError(
                "Input and output patch widths must match and the stride must be positive"
            )
        if (
            cfg.constant_atol < 0
            or cfg.constant_rtol < 0
            or not 0 < cfg.constant_tail_fraction < 1
        ):
            raise ValueError("Invalid constant-series tolerance or tail fraction")
        if cfg.attn_implementation not in ("eager", "sdpa"):
            raise ValueError("Unknown attention implementation")
        self.cfg = cfg
        self.time_encoding_scale = cfg.time_encoding_scale or cfg.context_length
        self.num_quantiles = len(cfg.quantiles)
        self.instance_norm = InstanceNorm(use_arcsinh=cfg.use_arcsinh)
        self.input_patch_embedding = PatchProjection(
            cfg, 3 * cfg.input_patch_size, cfg.d_model
        )
        self.shared = nn.Embedding(1 + int(cfg.use_reg_token), cfg.d_model)
        self.encoder = PatchTransformer(cfg, gated)
        self.output_patch_embedding = PatchProjection(
            cfg, cfg.d_model, self.num_quantiles * cfg.output_patch_size
        )

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def _features(self, grid, start):
        batch, count, width = grid.shape
        coordinates = torch.arange(
            start, start + count * width, device=grid.device, dtype=torch.float32
        )
        time = (
            (coordinates / self.time_encoding_scale)
            .view(1, count, width)
            .expand(batch, -1, -1)
        )
        observed = grid.isfinite()
        values = grid.masked_fill(~observed, 0)
        return torch.cat((time, values, observed), dim=-1).to(self.dtype), observed.any(
            -1
        )

    def _forecast(
        self, context, context_mask, num_output_patches, use_constant_series_fallback
    ):
        if context.ndim != 2 or context.size(-1) == 0:
            raise ValueError("context must have shape (batch, nonempty history)")
        observed = context.isfinite()
        if context_mask is not None:
            if context_mask.shape != context.shape:
                raise ValueError("context_mask must have the same shape as context")
            observed = observed & context_mask.bool()
        history = context[:, -self.cfg.context_length :].float()
        history = history.masked_fill(
            ~observed[:, -self.cfg.context_length :], float("nan")
        )
        batch = history.size(0)
        width = self.cfg.output_patch_size
        count = num_output_patches
        if count is None:
            count = math.ceil(self.cfg.prediction_length / width)
        if count < 1:
            raise ValueError("num_output_patches must be positive")

        standardized, stats = self.instance_norm(history)
        grid = _history_grid(standardized, width, self.cfg.input_patch_stride)
        past, visible = self._features(grid, -width * grid.size(1))
        future, _ = self._features(
            history.new_full((batch, count, width), float("nan")), 0
        )
        segments = [self.input_patch_embedding(past)]
        if self.cfg.use_reg_token:
            segments.append(self.shared.weight[1].expand(batch, 1, -1))
        segments.append(self.input_patch_embedding(future))
        visible = F.pad(visible, (0, count + int(self.cfg.use_reg_token)), value=True)
        encoded = self.encoder(torch.cat(segments, dim=1), visible)
        projected = self.output_patch_embedding(encoded[:, -count:])
        # The head is quantile-major within each patch, the public tensor across all patches.
        scaled = (
            projected.reshape(batch, count, self.num_quantiles, width)
            .transpose(1, 2)
            .flatten(2)
        )
        raw = self.instance_norm.inverse(scaled.flatten(1), stats).reshape_as(scaled)

        apply_fallback = use_constant_series_fallback
        if apply_fallback is None:
            apply_fallback = self.cfg.use_constant_series_fallback and not (
                self.training
                and getattr(self.cfg, "constant_fallback_eval_only", False)
            )
        if apply_fallback:
            take, level = _stable_levels(history, self.cfg)
            replacement, _ = self.instance_norm(
                torch.where(take[:, None], level, stats[0]), stats
            )
            raw = torch.where(take[:, None, None], level[:, :, None].to(raw.dtype), raw)
            scaled = torch.where(
                take[:, None, None], replacement[:, :, None].to(scaled.dtype), scaled
            )
        else:
            take = torch.zeros(batch, dtype=torch.bool, device=history.device)
            level = history.new_full((batch, 1), float("nan"))
        return ForecastOutput(raw, scaled, stats, take, level)


class PatchEncoder(PatchForecaster):
    def __init__(self, cfg: ForecastConfig):
        super().__init__(cfg, gated=True)

    def forward(
        self,
        context,
        context_mask=None,
        num_output_patches=None,
        use_constant_series_fallback=None,
    ):
        return self._forecast(
            context, context_mask, num_output_patches, use_constant_series_fallback
        )
