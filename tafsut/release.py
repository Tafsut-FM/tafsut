"""Inference models for the nine-quantile Tafsut checkpoints."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn

from ._inputs import forecast_horizon, pack_covariates, prepare_history
from .components.covariates import AdapterConfig, AnchorEncoder
from .components.encoder import ForecastConfig, ForecastOutput, PatchEncoder
from .components.quantiles import (
    BENCHMARK_QUANTILES,
    DECILES,
    ExtendedPatchHead,
    MonotoneQuantileExtension,
)
from .model import TafsutModel


@dataclass(frozen=True)
class ReleaseConfig:
    format_version: int
    model_type: str
    name: str
    quantiles: tuple[float, ...]
    context_length: int
    prediction_length: int
    patch_size: int
    hidden_size: int
    num_layers: int
    num_heads: int
    intermediate_size: int
    head_activation: str
    head_hidden_size: int
    max_covariates: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "quantiles", tuple(self.quantiles))
        if self.format_version != 2 or self.model_type not in (
            "tafsut_backbone",
            "tafsut_adapter",
        ):
            raise ValueError("Unsupported Tafsut checkpoint format")
        if (
            self.quantiles != DECILES
            or self.patch_size != 16
            or self.prediction_length != 1024
        ):
            raise ValueError(
                "Invalid quantile or patch grid for a Tafsut format-2 checkpoint"
            )
        if self.head_activation not in ("relu", "layernorm_gelu"):
            raise ValueError("Unknown quantile head activation")
        sizes = (
            self.hidden_size,
            self.num_heads,
            self.num_layers,
            self.intermediate_size,
            self.head_hidden_size,
        )
        if (
            any(type(n) is not int or n <= 0 for n in sizes)
            or self.hidden_size % self.num_heads
        ):
            raise ValueError("Invalid encoder dimensions")
        adapter = self.model_type == "tafsut_adapter"
        if self.context_length != (8192 if adapter else 32768):
            raise ValueError("Invalid context length for this checkpoint type")
        if adapter and (
            self.max_covariates != 16 or self.head_activation != "layernorm_gelu"
        ):
            raise ValueError("Invalid covariate adapter configuration")


class QuantileBackbone(TafsutModel):
    def __init__(self, cfg: ReleaseConfig):
        nn.Module.__init__(self)
        self.cfg = cfg
        enc = ForecastConfig(
            context_length=cfg.context_length,
            prediction_length=cfg.prediction_length,
            input_patch_size=cfg.patch_size,
            input_patch_stride=cfg.patch_size,
            output_patch_size=cfg.patch_size,
            d_model=cfg.hidden_size,
            d_kv=cfg.hidden_size // cfg.num_heads,
            d_ff=cfg.intermediate_size,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            num_key_value_heads=cfg.num_heads,
            time_encoding_scale=1024,
            dropout_rate=0.0,
        )
        self.backbone = PatchEncoder(enc)
        head = MonotoneQuantileExtension(
            enc,
            BENCHMARK_QUANTILES,
            cfg.head_hidden_size,
            architecture=cfg.head_activation,
            dropout=0.1 if cfg.head_activation == "layernorm_gelu" else 0.0,
        )
        self.backbone.output_patch_embedding = ExtendedPatchHead(
            self.backbone.output_patch_embedding, head
        )
        self.backbone.cfg = replace(enc, quantiles=BENCHMARK_QUANTILES)
        self.backbone.num_quantiles = len(BENCHMARK_QUANTILES)
        self.num_quantiles = len(DECILES)

    def predict_prior(
        self,
        context,
        context_mask=None,
        num_output_patches=None,
        use_constant_series_fallback=None,
    ):
        """Return forecast values and history normalization for covariate refinement."""
        if num_output_patches is not None and not 1 <= num_output_patches <= 64:
            raise ValueError("num_output_patches must be between 1 and 64")
        out = self.backbone(
            context, context_mask, num_output_patches, use_constant_series_fallback
        )
        return replace(
            out,
            quantile_preds=out.quantile_preds[:, 1:-1],
            quantile_preds_scaled=out.quantile_preds_scaled[:, 1:-1],
        )

    def forward(
        self,
        context,
        context_mask=None,
        num_output_patches=None,
        use_constant_series_fallback=None,
    ):
        return self.predict_prior(
            context, context_mask, num_output_patches, use_constant_series_fallback
        ).quantile_preds


def _select_prior(values, quantile_levels, mode):
    """Select anchor or decile columns by probability, preserving their values."""
    if mode not in ("auto", "anchors", "deciles"):
        raise ValueError("mode must be 'auto', 'anchors', or 'deciles'")
    levels = torch.as_tensor(quantile_levels, dtype=torch.float64, device="cpu")
    if levels.ndim != 1 or levels.numel() != values.shape[-1]:
        raise ValueError("quantile_levels must label each column of the prior")
    if not ((levels > 0) & (levels < 1)).all():
        raise ValueError("quantile_levels must be finite probabilities between 0 and 1")
    if (levels.sort().values.diff() == 0).any():
        raise ValueError("quantile_levels must contain distinct probabilities")

    deciles = levels.new_tensor(DECILES)
    matches = (deciles[:, None] - levels).abs() <= 1e-6
    if mode == "anchors" or (mode == "auto" and not matches.any(dim=1).all()):
        matches = matches[[0, 4, 8]]
    if not matches.any(dim=1).all():
        raise ValueError(
            "Supply q0.1, q0.5, and q0.9 for anchors, or all nine deciles for decile mode"
        )
    if (matches.sum(dim=1) != 1).any():
        raise ValueError("Only one input column may match each required quantile level")
    columns = matches.to(torch.long).argmax(dim=1).to(values.device)
    selected = values.index_select(-1, columns)
    if not selected.isfinite().all():
        raise ValueError("Selected prior quantiles must be finite")
    return selected.transpose(1, 2)


class TafsutAdapter(nn.Module):
    """Refine a backbone forecast using target history and available covariates."""

    def __init__(self, cfg: ReleaseConfig):
        super().__init__()
        self.cfg = cfg
        settings = AdapterConfig(
            context_length=cfg.context_length,
            prediction_length=cfg.prediction_length,
            input_patch_size=cfg.patch_size,
            input_patch_stride=cfg.patch_size,
            output_patch_size=cfg.patch_size,
            d_model=cfg.hidden_size,
            d_ff=cfg.intermediate_size,
            adapter_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            time_encoding_scale=1024,
            attention_scale=0.125,
            covariate_scale_floor=0.1,
            covariate_relative_scale_floor=0.1,
            max_groups=1,
            max_covariates_per_group=cfg.max_covariates,
        )
        self.anchor_model = AnchorEncoder(settings)
        width = cfg.hidden_size + len(DECILES) * cfg.patch_size
        self.gap_mlp = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, cfg.head_hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(cfg.head_hidden_size, 8 * cfg.patch_size),
        )

    @classmethod
    def from_pretrained(
        cls,
        source: str | Path,
        device=None,
        *,
        revision=None,
        token=None,
        cache_dir=None,
        local_files_only=False,
    ):
        from .checkpoint import _load_checkpoint

        return _load_checkpoint(
            source,
            device,
            adapter=True,
            revision=revision,
            token=token,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

    def save_pretrained(self, directory, *, safe_serialization=True):
        from .checkpoint import save_tafsut

        return str(save_tafsut(self, directory, safe_serialization=safe_serialization))

    @torch.inference_mode()
    def refine(
        self,
        context,
        prior,
        *,
        quantile_levels: Sequence[float],
        past_covariates=None,
        future_covariates=None,
        context_mask=None,
        mode: str = "auto",
        horizon: int | None = None,
    ) -> torch.Tensor:
        """Refine precomputed quantiles from any forecaster, in original units.

        Supply prior as (batch, horizon, quantiles), or (horizon, quantiles)
        for one series. quantile_levels labels its columns in any order.
        An optional horizon must equal the prior length. Covariates follow the
        same (batch, channels, time) convention as forecast().

        Auto mode uses learned gap spacing when all nine deciles are present.
        Otherwise it uses q0.1, q0.5, q0.9 and interpolates between the refined
        anchors. Select "anchors" or "deciles" to require a particular method.
        Returns CPU predictions shaped (batch, horizon, 9), ordered by decile.
        """
        device = next(self.parameters()).device
        x, mask = prepare_history(context, context_mask, device)
        values = torch.as_tensor(prior, dtype=torch.float32, device=device)
        if values.ndim == 2 and len(x) == 1:
            values = values.unsqueeze(0)
        if values.ndim != 3 or values.shape[0] != len(x):
            raise ValueError("prior must have shape (batch, horizon, quantiles)")
        steps = values.shape[1]
        if horizon is not None and steps != forecast_horizon(horizon):
            raise ValueError("The prior length must equal the requested horizon")
        if not 1 <= steps <= self.cfg.prediction_length:
            raise ValueError(
                "The covariate adapter supports horizons from 1 through 1024"
            )
        prior_values = _select_prior(values, quantile_levels, mode)
        patch = self.cfg.patch_size
        patches = (steps + patch - 1) // patch
        padded = patches * patch
        cov = pack_covariates(
            self, x, steps, padded, past_covariates, future_covariates
        )
        history = x[:, -self.cfg.context_length :]
        observed = mask[:, -history.shape[1] :]
        if not observed.any(dim=-1).all():
            raise ValueError(
                "Each series needs an observed value in the retained adapter history"
            )
        history = history.masked_fill(~observed, torch.nan)
        norm = self.anchor_model.normalizer
        _, stats = norm(history)
        if padded > steps:
            tail = prior_values[..., -1:].expand(-1, -1, padded - steps)
            prior_values = torch.cat((prior_values, tail), dim=-1)
        scaled, _ = norm(prior_values.flatten(1), stats)
        base = ForecastOutput(prior_values, scaled.reshape_as(prior_values), stats)
        out = self(
            base,
            history,
            cov,
            cov.isfinite(),
            context_mask=observed,
            num_output_patches=patches,
        )
        return out.quantile_preds[..., :steps].transpose(1, 2).cpu()

    @torch.inference_mode()
    def forward(
        self,
        prior: ForecastOutput,
        context,
        covariates,
        covariate_mask,
        *,
        context_mask=None,
        num_output_patches=64,
    ):
        """Return refined forecasts and normalized values, both shaped (batch, 9, horizon)."""
        if context.ndim != 2 or not 1 <= num_output_patches <= 64:
            raise ValueError("Expected batched history and 1 to 64 output patches")
        history = context[:, -self.cfg.context_length :]
        mask = history.isfinite()
        if context_mask is not None:
            if context_mask.shape != context.shape:
                raise ValueError("context_mask must match the target history")
            mask = mask & context_mask[:, -history.shape[-1] :].bool()
        horizon = num_output_patches * self.cfg.patch_size
        if (
            prior.quantile_preds.ndim != 3
            or prior.quantile_preds.shape[0] != len(context)
            or prior.quantile_preds.shape[1] not in (3, 9)
            or prior.quantile_preds.shape[-1] < horizon
            or prior.quantile_preds_scaled.shape != prior.quantile_preds.shape
        ):
            raise ValueError(
                "Expected a three-anchor or nine-decile prior covering the forecast horizon"
            )
        if (
            covariates.ndim != 3
            or covariates.shape != covariate_mask.shape
            or covariates.shape[0] != len(context)
            or covariates.shape[1] > self.cfg.max_covariates
            or covariates.shape[-1] != history.shape[-1] + horizon
        ):
            raise ValueError(
                "Expected covariates and mask shaped (batch, channels, adapter history + horizon)"
            )
        device = next(self.parameters()).device
        if any(
            t.device != device
            for t in (
                history,
                covariates,
                covariate_mask,
                prior.quantile_preds,
                prior.quantile_preds_scaled,
                *prior.loc_scale,
            )
        ):
            raise ValueError(
                "Backbone prior, covariates, history, and adapter must share a device"
            )
        covariate_mask = covariate_mask.bool() & covariates.isfinite()
        with torch.autocast(
            device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda" and torch.cuda.is_bf16_supported(),
        ):
            anchors, features = self.anchor_model(
                history.nan_to_num(),
                mask,
                prior=prior,
                covariates=covariates.nan_to_num(),
                covariate_mask=covariate_mask,
                num_output_patches=num_output_patches,
            )
            if prior.quantile_preds.shape[1] == 3:
                # Interpolate in original target units after refining the anchors.
                fractions = anchors.new_tensor((0.25, 0.5, 0.75), dtype=torch.float64)
                fractions = fractions.view(1, 1, 3, 1).expand(1, 2, 3, 1)
            else:
                patch = self.cfg.patch_size
                grid = prior.quantile_preds_scaled[..., :horizon].unflatten(
                    -1, (-1, patch)
                )
                grid = grid.transpose(1, 2).flatten(-2)
                logits = self.gap_mlp(
                    torch.cat((features, grid.to(features.dtype)), dim=-1)
                )
                logits = logits.reshape(len(context), num_output_patches, 2, 4, patch)
                fractions = (
                    logits.float().softmax(dim=-2).double().cumsum(dim=-2).clamp_max(1)
                )
                fractions = fractions[:, :, :, :3].permute(0, 2, 3, 1, 4).flatten(-2)
            low, median, high = anchors.double().unbind(dim=1)
            lower = low[:, None] + fractions[:, 0] * (median - low)[:, None]
            upper = median[:, None] + fractions[:, 1] * (high - median)[:, None]
            pred = torch.cat(
                (low[:, None], lower, median[:, None], upper, high[:, None]), dim=1
            )
            scaled, _ = self.anchor_model.normalizer(
                pred.float().flatten(1), prior.loc_scale
            )
        return ForecastOutput(pred, scaled.reshape_as(pred), prior.loc_scale)
