"""Masked axial attention over target and covariate patches."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import math
import torch
from torch import nn
from torch.nn import functional as F
from ..layers import InstanceNorm


def _default_mask_like(x: torch.Tensor) -> torch.Tensor:
    return torch.isfinite(x).to(x.dtype)


def masked_standardize(
    x: torch.Tensor,
    mask: torch.Tensor,
    *,
    eps: float = 1e-06,
    use_arcsinh: bool = True,
    context_length: Optional[int] = None,
    relative_scale_floor: float = 0.0,
) -> torch.Tensor:
    """Scale observed values; optionally fit statistics on history only."""
    mask = mask.to(x.dtype)
    clean = torch.where(mask > 0, torch.nan_to_num(x, nan=0.0), torch.zeros_like(x))
    if context_length is not None and (not 0 < context_length <= x.shape[-1]):
        raise ValueError("context_length must select a nonempty history within x")
    fit_values = clean if context_length is None else clean[..., :context_length]
    fit_mask = mask if context_length is None else mask[..., :context_length]
    count = fit_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    loc = (fit_values * fit_mask).sum(dim=-1, keepdim=True) / count
    var = (
        ((fit_values - loc) * fit_mask).square().sum(dim=-1, keepdim=True) / count
    ).clamp_min(0.0)
    scale = var.sqrt().clamp_min(eps)
    if relative_scale_floor > 0:
        rms = (
            (fit_values.square() * fit_mask).sum(dim=-1, keepdim=True) / count
        ).sqrt()
        scale = torch.maximum(scale, float(relative_scale_floor) * rms)
    if context_length is not None:
        scale = torch.where(
            fit_mask.sum(dim=-1, keepdim=True) > 0, scale, torch.ones_like(scale)
        )
    out = (clean - loc) / scale
    if use_arcsinh:
        out = torch.arcsinh(out)
    return torch.where(mask > 0, out, torch.zeros_like(out))


def adapter_target_normalize(x, loc_scale, instance_norm, *, z_normalized_space=False):
    """Use core context statistics, without changing the core's pretrained transform."""
    if not z_normalized_space:
        return instance_norm(x, loc_scale)[0]
    loc, scale = loc_scale
    loc, scale = (loc.float(), scale.float())
    scale = torch.where(scale == 0, float(getattr(instance_norm, "eps", 1e-06)), scale)
    return ((x.float() - loc) / scale).to(x.dtype)


def _left_patchify(x: torch.Tensor, patch_size: int, stride: int) -> torch.Tensor:
    """Patch the final axis, left-padding so the most recent value is preserved."""
    length = x.shape[-1]
    if length < patch_size:
        pad = patch_size - length
    else:
        remainder = (length - patch_size) % stride
        pad = (stride - remainder) % stride
    if pad:
        x = F.pad(x, (pad, 0))
    return x.unfold(-1, patch_size, stride)


def _future_patchify(x: torch.Tensor, patch_size: int, n_patches: int) -> torch.Tensor:
    total = patch_size * n_patches
    if x.shape[-1] < total:
        x = F.pad(x, (0, total - x.shape[-1]))
    else:
        x = x[..., :total]
    return x.reshape(*x.shape[:-1], n_patches, patch_size)


@dataclass
class AdapterConfig:
    context_length: int = 1024
    prediction_length: int = 128
    input_patch_size: int = 32
    input_patch_stride: int = 32
    output_patch_size: int = 32
    quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9)
    use_arcsinh: bool = True
    time_encoding_scale: Optional[int] = None
    d_model: int = 256
    d_ff: int = 512
    num_heads: int = 8
    adapter_layers: int = 3
    dropout_rate: float = 0.1
    layer_norm_epsilon: float = 1e-06
    max_groups: int = 32
    max_covariates_per_group: int = 16
    head_init_std: float = 0.01
    covariate_scale_floor: float = 1e-06
    covariate_relative_scale_floor: float = 0.0
    attention_scale: Optional[float] = None


class AdapterRMSNorm(nn.Module):
    def __init__(self, width, eps=1e-06):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        scale = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return x * scale.to(x.dtype) * self.weight.to(x.dtype)


class AdapterSwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.value = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.out = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout_rate)

    def forward(self, x):
        return self.out(self.dropout(F.silu(self.gate(x)) * self.value(x)))


def adapter_norm(cfg):
    norm = AdapterRMSNorm
    return norm(cfg.d_model, eps=cfg.layer_norm_epsilon)


class MaskedMultiheadAttention(nn.Module):
    """Small explicit attention implementation with per-example pair masks."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float,
        *,
        gated_axial_attention=False,
        rope=False,
        layer_index=0,
        value_residual=False,
        attention_scale=None,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=not gated_axial_attention)
        self.k_proj = nn.Linear(d_model, d_model, bias=not gated_axial_attention)
        self.v_proj = nn.Linear(d_model, d_model, bias=not gated_axial_attention)
        self.out_proj = nn.Linear(d_model, d_model, bias=not gated_axial_attention)
        self.gated_axial_attention = gated_axial_attention
        self.softmax_scale = (
            attention_scale
            if attention_scale is not None
            else 1.0
            if gated_axial_attention
            else None
        )
        self.rope = rope
        self.value_residual = value_residual
        self.value_residual_lambdas = (
            nn.Parameter(torch.tensor([0.0, 1.0]))
            if value_residual and layer_index > 0
            else None
        )
        if gated_axial_attention:
            self.attention_gate = nn.Linear(d_model, num_heads)
            nn.init.zeros_(self.attention_gate.weight)
            nn.init.constant_(self.attention_gate.bias, 2.0)
        self.dropout = float(dropout)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, l, _ = x.shape
        return x.reshape(b, l, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        allowed: torch.Tensor,
        *,
        query_valid: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        first_value: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        query:       (B, Lq, D)
        key_value:   (B, Lk, D)
        allowed:     (B, Lq, Lk), True means attention is permitted
        query_valid: optional (B, Lq); invalid queries are zeroed
        """
        if allowed.dtype != torch.bool:
            allowed = allowed.bool()
        b, lq, _ = query.shape
        lk = key_value.shape[1]
        if allowed.shape != (b, lq, lk):
            raise ValueError(
                f"allowed must be {(b, lq, lk)}, got {tuple(allowed.shape)}"
            )
        empty = ~allowed.any(dim=-1)
        allowed = allowed | empty.unsqueeze(-1) & (
            torch.arange(lk, device=allowed.device) == 0
        )
        q = self._split(self.q_proj(query))
        k = self._split(self.k_proj(key_value))
        v = self._split(self.v_proj(key_value))
        initial_value = v if first_value is None else first_value
        if self.value_residual_lambdas is not None:
            lambdas = self.value_residual_lambdas.to(v.dtype)
            v = lambdas[0] * initial_value + lambdas[1] * v
        if self.rope:
            if self.head_dim % 2:
                raise ValueError("RoPE needs an even head dimension")
            inv = 1.0 / 10000.0 ** (
                torch.arange(0, self.head_dim, 2, device=q.device).float()
                / self.head_dim
            )
            angles = torch.arange(lq, device=q.device).float().unsqueeze(-1) * inv
            angles = torch.cat([angles, angles], dim=-1)[None, None]
            cos, sin = (angles.cos().to(q.dtype), angles.sin().to(q.dtype))

            def rotate(x):
                a, b = x.chunk(2, dim=-1)
                return torch.cat([-b, a], dim=-1)

            q, k = (q * cos + rotate(q) * sin, k * cos + rotate(k) * sin)
        if bias is None:
            attn_mask: torch.Tensor = allowed.unsqueeze(1)
        else:
            attn_mask = (
                bias.to(q.dtype)
                .expand(b, lq, lk)
                .unsqueeze(1)
                .masked_fill(~allowed.unsqueeze(1), torch.finfo(q.dtype).min)
            )
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            scale=self.softmax_scale,
        )
        gate = torch.sigmoid(self.attention_gate(query)).transpose(1, 2).unsqueeze(-1)
        out = out * gate
        out = out.transpose(1, 2).reshape(b, lq, self.d_model)
        out = self.out_proj(out)
        if query_valid is not None:
            out = out * query_valid.unsqueeze(-1).to(out.dtype)
        return (out, initial_value) if self.value_residual else out


class GroupAxialBlock(nn.Module):
    """Time-axis attention followed by group-masked variable-axis attention."""

    def __init__(self, cfg: AdapterConfig, layer_index=0):
        super().__init__()
        self.gated_axial_attention = True
        self.lag_mixer = None
        self.time_norm = adapter_norm(cfg)
        self.time_attn = MaskedMultiheadAttention(
            cfg.d_model,
            cfg.num_heads,
            cfg.dropout_rate,
            gated_axial_attention=True,
            rope=True,
            layer_index=layer_index,
            value_residual=True,
            attention_scale=cfg.attention_scale,
        )
        self.group_norm = adapter_norm(cfg)
        self.group_attn = MaskedMultiheadAttention(
            cfg.d_model,
            cfg.num_heads,
            cfg.dropout_rate,
            gated_axial_attention=True,
            layer_index=layer_index,
            value_residual=True,
            attention_scale=cfg.attention_scale,
        )
        self.ff_norm = adapter_norm(cfg)
        self.dropout = nn.Dropout(cfg.dropout_rate)
        self.ff = AdapterSwiGLU(cfg)

    def forward(
        self,
        z: torch.Tensor,
        token_valid: torch.Tensor,
        stream_group_ids: torch.Tensor,
        first_time_value=None,
        first_group_value=None,
    ) -> torch.Tensor:
        b, s, n, d = z.shape
        if self.lag_mixer is not None:
            z = self.lag_mixer(z, token_valid)
        x = z.reshape(b * s, n, d)
        valid_time = token_valid.reshape(b * s, n).bool()
        allowed_time = valid_time.unsqueeze(1) & valid_time.unsqueeze(2)
        time_out = self.time_attn(
            self.time_norm(x),
            self.time_norm(x),
            allowed_time,
            query_valid=valid_time,
            first_value=first_time_value,
        )
        time_out, first_time_value = time_out
        x = x + self.dropout(time_out)
        z = x.reshape(b, s, n, d)
        x = z.permute(0, 2, 1, 3).reshape(b * n, s, d)
        valid_stream = token_valid.permute(0, 2, 1).reshape(b * n, s).bool()
        same_group = stream_group_ids.unsqueeze(1) == stream_group_ids.unsqueeze(2)
        same_group = (
            same_group
            & (stream_group_ids.unsqueeze(1) >= 0)
            & (stream_group_ids.unsqueeze(2) >= 0)
        )
        allowed_group = same_group[:, None].expand(b, n, s, s).reshape(b * n, s, s)
        allowed_group = (
            allowed_group & valid_stream.unsqueeze(1) & valid_stream.unsqueeze(2)
        )
        group_out = self.group_attn(
            self.group_norm(x),
            self.group_norm(x),
            allowed_group,
            query_valid=valid_stream,
            first_value=first_group_value,
        )
        group_out, first_group_value = group_out
        x = x + self.dropout(group_out)
        z = x.reshape(b, n, s, d).permute(0, 2, 1, 3).contiguous()
        z = z + self.ff(self.ff_norm(z))
        z = z * token_valid.unsqueeze(-1).to(z.dtype)
        return (z, first_time_value, first_group_value)


class IndependentAdditiveQuantileHead(nn.Module):
    """One unconstrained additive residual per quantile in the selected space."""

    def __init__(self, cfg: AdapterConfig):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_epsilon),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, len(cfg.quantiles)),
        )
        init_std = float(cfg.head_init_std)
        if not math.isfinite(init_std) or init_std < 0:
            raise ValueError("head_init_std must be finite and non-negative")
        nn.init.zeros_(self.proj[-1].bias)
        if init_std == 0:
            nn.init.zeros_(self.proj[-1].weight)
        else:
            nn.init.normal_(self.proj[-1].weight, mean=0.0, std=init_std)

    def forward(self, forecast, q0_scaled):
        delta = self.proj(forecast).permute(0, 1, 3, 2)
        return q0_scaled.to(delta.dtype) + delta


class IndependentAdditivePatchHead(IndependentAdditiveQuantileHead):
    """Decode each future patch into Q x P corrections around the frozen prior."""

    def __init__(self, cfg: AdapterConfig):
        super().__init__(cfg)
        self.patch_size = cfg.output_patch_size
        self.num_quantiles = len(cfg.quantiles)
        self.proj[-1] = nn.Linear(cfg.d_model, self.num_quantiles * self.patch_size)
        nn.init.zeros_(self.proj[-1].bias)
        nn.init.normal_(self.proj[-1].weight, mean=0.0, std=float(cfg.head_init_std))

    def forward(self, future_patches, q0_scaled):
        b, g, n, _ = future_patches.shape
        delta = self.proj(future_patches).reshape(
            b, g, n, self.num_quantiles, self.patch_size
        )
        delta = delta.permute(0, 1, 3, 2, 4).reshape(
            b, g, self.num_quantiles, n * self.patch_size
        )
        if delta.shape != q0_scaled.shape:
            raise ValueError("Frozen forecast must match the decoded future patch grid")
        return q0_scaled.to(delta.dtype) + delta


class AnchorEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.normalizer = InstanceNorm(use_arcsinh=True)
        self.context_embed = nn.Linear(3 * cfg.input_patch_size, cfg.d_model)
        self.future_embed = nn.Linear(3 * cfg.output_patch_size, cfg.d_model)
        self.target_role = nn.Parameter(torch.empty(cfg.d_model))
        self.covariate_role = nn.Parameter(torch.empty(cfg.d_model))
        self.blocks = nn.ModuleList(
            (GroupAxialBlock(cfg, i) for i in range(cfg.adapter_layers))
        )
        self.final_norm = adapter_norm(cfg)
        self.quantile_head = PriorPatchHead(cfg)
        self.target_patch_embed = nn.Linear(9 * cfg.input_patch_size, cfg.d_model)

    @property
    def device(self) -> torch.device:
        return next((p for p in self.parameters() if p is not None)).device

    @property
    def dtype(self) -> torch.dtype:
        return next((p for p in self.parameters() if p is not None)).dtype

    def _canonicalize_inputs(
        self,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor],
        covariates: Optional[torch.Tensor],
        covariate_mask: Optional[torch.Tensor],
        covariate_group_ids: Optional[torch.Tensor],
        group_mask: Optional[torch.Tensor],
    ):
        independent = context.ndim == 2
        if context.ndim == 2:
            context = context.unsqueeze(1)
            if context_mask is not None:
                context_mask = context_mask.unsqueeze(1)
        elif context.ndim != 3:
            raise ValueError(
                f"context must be (B,C) or (B,G,C), got {tuple(context.shape)}"
            )
        b, g, c = context.shape
        if g > self.cfg.max_groups:
            raise ValueError(f"received G={g}, max_groups={self.cfg.max_groups}")
        if context_mask is None:
            context_mask = _default_mask_like(context)
        if context_mask.shape != context.shape:
            raise ValueError("context_mask must match context")
        if group_mask is None:
            group_mask = (context_mask.sum(dim=-1) > 0).to(context.dtype)
        if group_mask.shape != (b, g):
            raise ValueError(f"group_mask must be {(b, g)}")
        if covariates is None:
            covariates = context.new_zeros((b, 0, c + self.cfg.prediction_length))
            covariate_mask = context.new_zeros(covariates.shape)
            covariate_group_ids = torch.empty(
                (b, 0), device=context.device, dtype=torch.long
            )
        elif covariates.ndim == 4:
            if covariates.shape[:2] != (b, g):
                raise ValueError("grouped covariates must start with (B,G)")
            _, _, v, t = covariates.shape
            if v > self.cfg.max_covariates_per_group:
                raise ValueError(
                    f"V={v} exceeds max_covariates_per_group={self.cfg.max_covariates_per_group}"
                )
            if covariate_mask is None:
                covariate_mask = _default_mask_like(covariates)
            if covariate_mask.shape != covariates.shape:
                raise ValueError("covariate_mask must match covariates")
            covariates = covariates.reshape(b, g * v, t)
            covariate_mask = covariate_mask.reshape(b, g * v, t)
            ids = torch.arange(g, device=context.device).view(1, g, 1).expand(b, g, v)
            covariate_group_ids = ids.reshape(b, g * v)
        elif covariates.ndim == 3:
            if covariates.shape[0] != b:
                raise ValueError("covariates batch dimension must match context")
            if covariate_mask is None:
                covariate_mask = _default_mask_like(covariates)
            if covariate_mask.shape != covariates.shape:
                raise ValueError("covariate_mask must match covariates")
            s = covariates.shape[1]
            if g == 1 and covariate_group_ids is None:
                covariate_group_ids = torch.zeros(
                    (b, s), device=context.device, dtype=torch.long
                )
            elif covariate_group_ids is None:
                raise ValueError(
                    "covariate_group_ids is required for packed (B,S,T) covariates when G>1"
                )
            if covariate_group_ids.shape != (b, s):
                raise ValueError(f"covariate_group_ids must be {(b, s)}")
            counts = []
            for group_index in range(g):
                counts.append((covariate_group_ids == group_index).sum(dim=1))
            if (
                counts
                and int(torch.stack(counts).max()) > self.cfg.max_covariates_per_group
            ):
                raise ValueError("a group exceeds max_covariates_per_group")
        else:
            raise ValueError("covariates must be (B,V,T), (B,G,V,T), or None")
        covariate_group_ids = covariate_group_ids.to(context.device, dtype=torch.long)
        valid_ids = (covariate_group_ids >= -1) & (covariate_group_ids < g)
        if not bool(valid_ids.all()):
            raise ValueError("covariate_group_ids must be -1 or in [0,G-1]")
        return (
            independent,
            context,
            context_mask,
            covariates,
            covariate_mask,
            covariate_group_ids,
            group_mask,
        )

    def _time_patches(
        self, n_ctx: int, n_fut: int, device: torch.device, dtype: torch.dtype
    ):
        scale = float(self.cfg.time_encoding_scale or self.cfg.context_length)
        ctx_values = torch.arange(
            -n_ctx * self.cfg.input_patch_size, 0, device=device, dtype=torch.float32
        )
        fut_values = torch.arange(
            0, n_fut * self.cfg.output_patch_size, device=device, dtype=torch.float32
        )
        ctx = ctx_values.reshape(n_ctx, self.cfg.input_patch_size) / scale
        fut = fut_values.reshape(n_fut, self.cfg.output_patch_size) / scale
        return (ctx.to(dtype), fut.to(dtype))

    def _embed_streams(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        covariates: torch.Tensor,
        covariate_mask: torch.Tensor,
        covariate_group_ids: torch.Tensor,
        group_mask: torch.Tensor,
        loc_scale: Tuple[torch.Tensor, torch.Tensor],
        n_fut: int,
        frozen_prior: Optional[torch.Tensor] = None,
    ):
        b, g, original_c = context.shape
        c = min(original_c, self.cfg.context_length)
        context = context[..., -c:]
        context_mask = context_mask[..., -c:]
        flat_context = context.reshape(b * g, c)
        target_scaled = adapter_target_normalize(
            flat_context, loc_scale, self.normalizer, z_normalized_space=False
        )
        target_scaled = target_scaled.reshape(b, g, c)
        target_observed = context_mask.bool() & torch.isfinite(target_scaled)
        target_scaled = torch.where(
            target_observed,
            torch.nan_to_num(target_scaled, nan=0.0, posinf=0.0, neginf=0.0),
            torch.zeros_like(target_scaled),
        )
        target_ctx_values = _left_patchify(
            target_scaled, self.cfg.input_patch_size, self.cfg.input_patch_stride
        )
        target_ctx_mask = _left_patchify(
            target_observed.to(target_scaled.dtype),
            self.cfg.input_patch_size,
            self.cfg.input_patch_stride,
        )
        n_ctx = target_ctx_values.shape[-2]
        target_fut_values = torch.zeros(
            b,
            g,
            n_fut,
            self.cfg.output_patch_size,
            device=context.device,
            dtype=context.dtype,
        )
        target_fut_mask = torch.zeros_like(target_fut_values)
        ctx_time, fut_time = self._time_patches(
            n_ctx, n_fut, context.device, context.dtype
        )
        ctx_time_t = ctx_time.view(1, 1, n_ctx, self.cfg.input_patch_size).expand(
            b, g, -1, -1
        )
        fut_time_t = fut_time.view(1, 1, n_fut, self.cfg.output_patch_size).expand(
            b, g, -1, -1
        )
        ctx_features = torch.cat(
            [ctx_time_t, target_ctx_values, target_ctx_mask], dim=-1
        )
        fut_features = torch.cat(
            [fut_time_t, target_fut_values, target_fut_mask], dim=-1
        )
        p = self.cfg.output_patch_size
        q = len(self.cfg.quantiles)
        if frozen_prior is None or frozen_prior.shape != (b, g, q, n_fut * p):
            raise ValueError("Frozen quantiles must match the target future patch grid")
        values = (
            frozen_prior.detach()
            .float()
            .reshape(b, g, q, n_fut, p)
            .permute(0, 1, 3, 2, 4)
        )
        available = torch.isfinite(values) & group_mask.bool()[:, :, None, None, None]
        values = torch.where(available, values, 0).flatten(-2)
        masks = available.float().flatten(-2)
        absent = ctx_features.new_zeros(b, g, n_ctx, q * p)
        target_ctx = self.target_patch_embed(
            torch.cat([ctx_features, absent, absent], -1)
        )
        target_fut = self.target_patch_embed(
            torch.cat([fut_features.float(), values, masks], -1)
        )
        target_z = torch.cat([target_ctx, target_fut], dim=2)
        target_z = target_z + self.target_role.to(target_z.dtype).view(1, 1, 1, -1)
        target_ctx_valid = target_ctx_mask.sum(dim=-1) > 0
        target_fut_valid = group_mask.bool().unsqueeze(-1).expand(b, g, n_fut)
        target_valid = torch.cat(
            [target_ctx_valid & group_mask.bool().unsqueeze(-1), target_fut_valid],
            dim=-1,
        )
        s = covariates.shape[1]
        if s:
            if covariates.shape[-1] < original_c:
                raise ValueError(
                    "covariates do not contain the full historical context"
                )
            h_total = n_fut * self.cfg.output_patch_size
            past = covariates[..., :original_c][..., -c:]
            past_mask = covariate_mask[..., :original_c][..., -c:]
            future = covariates[..., original_c : original_c + h_total]
            future_mask = covariate_mask[..., original_c : original_c + h_total]
            if future.shape[-1] < h_total:
                future = F.pad(future, (0, h_total - future.shape[-1]))
                future_mask = F.pad(future_mask, (0, h_total - future_mask.shape[-1]))
            full = torch.cat([past, future], dim=-1)
            full_mask = torch.cat([past_mask, future_mask], dim=-1)
            scaled = masked_standardize(
                full,
                full_mask,
                use_arcsinh=self.cfg.use_arcsinh,
                context_length=c,
                eps=self.cfg.covariate_scale_floor,
                relative_scale_floor=self.cfg.covariate_relative_scale_floor,
            )
            past_scaled, future_scaled = (scaled[..., :c], scaled[..., c:])
            cov_ctx_values = _left_patchify(
                past_scaled, self.cfg.input_patch_size, self.cfg.input_patch_stride
            )
            cov_ctx_mask = _left_patchify(
                past_mask, self.cfg.input_patch_size, self.cfg.input_patch_stride
            )
            cov_fut_values = _future_patchify(
                future_scaled, self.cfg.output_patch_size, n_fut
            )
            cov_fut_mask = _future_patchify(
                future_mask, self.cfg.output_patch_size, n_fut
            )
            ctx_time_c = ctx_time.view(1, 1, n_ctx, self.cfg.input_patch_size).expand(
                b, s, -1, -1
            )
            fut_time_c = fut_time.view(1, 1, n_fut, self.cfg.output_patch_size).expand(
                b, s, -1, -1
            )
            cov_ctx = self.context_embed(
                torch.cat([ctx_time_c, cov_ctx_values, cov_ctx_mask], dim=-1)
            )
            cov_fut = self.future_embed(
                torch.cat([fut_time_c, cov_fut_values, cov_fut_mask], dim=-1)
            )
            cov_z = torch.cat([cov_ctx, cov_fut], dim=2)
            cov_z = cov_z + self.covariate_role.to(cov_z.dtype).view(1, 1, 1, -1)
            stream_exists = (full_mask.sum(dim=-1) > 0) & (covariate_group_ids >= 0)
            cov_ctx_valid = (cov_ctx_mask.sum(dim=-1) > 0).to(torch.int32).cumsum(
                dim=-1
            ) > 0
            cov_fut_valid = torch.ones(
                b, s, n_fut, device=context.device, dtype=torch.bool
            )
            cov_valid = torch.cat([cov_ctx_valid, cov_fut_valid], dim=-1)
            cov_valid = cov_valid & stream_exists.unsqueeze(-1)
        else:
            cov_z = target_z.new_zeros((b, 0, n_ctx + n_fut, self.cfg.d_model))
            cov_valid = torch.zeros(
                (b, 0, n_ctx + n_fut), device=context.device, dtype=torch.bool
            )
        stream_group_ids = torch.cat(
            [
                torch.arange(g, device=context.device, dtype=torch.long)
                .view(1, g)
                .expand(b, g),
                covariate_group_ids,
            ],
            dim=1,
        )
        z = torch.cat([target_z, cov_z], dim=1)
        token_valid = torch.cat([target_valid, cov_valid], dim=1)
        return (z, token_valid, stream_group_ids)

    def forward(
        self,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        *,
        prior,
        covariates: Optional[torch.Tensor] = None,
        covariate_mask: Optional[torch.Tensor] = None,
        covariate_group_ids: Optional[torch.Tensor] = None,
        group_mask: Optional[torch.Tensor] = None,
        freq_id: Optional[torch.Tensor] = None,
        num_output_patches: Optional[int] = None,
    ):
        del freq_id
        (
            independent,
            context,
            context_mask,
            covariates,
            covariate_mask,
            covariate_group_ids,
            group_mask,
        ) = self._canonicalize_inputs(
            context,
            context_mask,
            covariates,
            covariate_mask,
            covariate_group_ids,
            group_mask,
        )
        context = context.to(self.device)
        context_mask = context_mask.to(self.device)
        covariates = covariates.to(self.device)
        covariate_mask = covariate_mask.to(self.device)
        covariate_group_ids = covariate_group_ids.to(self.device)
        group_mask = group_mask.to(self.device)
        n_fut = int(
            num_output_patches
            or math.ceil(self.cfg.prediction_length / self.cfg.output_patch_size)
        )
        b, g, _ = context.shape
        base = prior
        horizon = n_fut * self.cfg.output_patch_size
        values = base.quantile_preds[..., :horizon]
        if values.shape[1] == 9:
            values = values[:, (0, 4, 8)]
        q0 = values.reshape(b, g, 3, horizon)
        prior_source = q0.float()
        q0_scaled = adapter_target_normalize(
            prior_source.reshape(b * g, -1),
            base.loc_scale,
            self.normalizer,
            z_normalized_space=False,
        ).reshape_as(q0)
        z, token_valid, stream_group_ids = self._embed_streams(
            context,
            context_mask,
            covariates,
            covariate_mask,
            covariate_group_ids,
            group_mask,
            base.loc_scale,
            n_fut,
            frozen_prior=q0_scaled,
        )
        from .packed_axial_attention import flash_supported, run_packed_blocks

        if flash_supported(z):
            z = run_packed_blocks(self.blocks, z, token_valid, stream_group_ids)
        else:
            first_time_value = first_group_value = None
            for block in self.blocks:
                z, first_time_value, first_group_value = block(
                    z,
                    token_valid,
                    stream_group_ids,
                    first_time_value,
                    first_group_value,
                )
        z = self.final_norm(z)
        forecast = z[:, :g, -n_fut:]
        q_scaled, features = self.quantile_head(forecast, q0_scaled.float())
        q_scaled = q_scaled.sort(dim=-2).values
        raw = self.normalizer.inverse(
            q_scaled.reshape(b * g, -1), base.loc_scale
        ).reshape_as(q_scaled)
        raw = raw * group_mask.to(q_scaled.dtype).view(b, g, 1, 1)
        return (raw[:, 0], features[:, 0])


class PriorPatchHead(IndependentAdditivePatchHead):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.prior_proj = nn.Linear(3 * 16, cfg.d_model, bias=False)
        nn.init.zeros_(self.prior_proj.weight)

    def forward(self, states, prior):
        b, g, q, h = prior.shape
        patches = (
            prior.reshape(b, g, q, h // 16, 16)
            .permute(0, 1, 3, 2, 4)
            .reshape(b, g, h // 16, 48)
        )
        conditioned = states + self.prior_proj(patches.to(states.dtype))
        delta = self.proj(conditioned).float().reshape(b, g, h // 16, q, 16)
        delta = delta.permute(0, 1, 3, 2, 4).reshape(b, g, q, h)
        return (prior.float() + delta, conditioned)
