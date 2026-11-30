"""Learn adjacent gaps around the median of a patch forecast."""

import torch
from torch import nn
from torch.nn import functional as F

DECILES = tuple(i / 10 for i in range(1, 10))
BENCHMARK_QUANTILES = (0.025, *DECILES, 0.975)


class MonotoneQuantileExtension(nn.Module):
    """Learn adjacent forecast gaps with the checkpoint's median as the origin."""

    checkpoint_format = "tafsut-monotone-quantile-extension-v1"
    fixed_quantiles = (0.5,)

    def __init__(
        self,
        config,
        quantiles=BENCHMARK_QUANTILES,
        hidden_size=256,
        *,
        architecture="relu",
        dropout=0.0,
    ):
        super().__init__()
        self.native_quantiles = tuple(config.quantiles)
        self.quantiles = tuple(quantiles)
        if self.native_quantiles != (0.1, 0.5, 0.9):
            raise ValueError(
                "The gap initialization expects native levels 0.1, 0.5, and 0.9"
            )
        if (
            self.quantiles != tuple(sorted(set(self.quantiles)))
            or not set(self.native_quantiles) < set(self.quantiles)
            or (not 0 < self.quantiles[0] < self.quantiles[-1] < 1)
        ):
            raise ValueError(
                "Forecast quantiles must extend the ordered native grid within (0, 1)"
            )
        self.median_index = self.quantiles.index(0.5)
        self.trainable_quantiles = tuple((q for q in self.quantiles if q != 0.5))
        self.patch_size = config.output_patch_size
        if architecture == "relu":
            normalization, activation = ((), nn.ReLU())
        elif architecture == "layernorm_gelu":
            normalization, activation = ((nn.LayerNorm(config.d_model),), nn.GELU())
        else:
            raise ValueError(f"Unknown quantile extension architecture: {architecture}")
        hidden_dropout = (nn.Dropout(dropout),) if dropout else ()
        self.residual = nn.Sequential(
            *normalization,
            nn.Linear(config.d_model, hidden_size),
            activation,
            *hidden_dropout,
            nn.Linear(hidden_size, len(self.trainable_quantiles) * self.patch_size),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        steps = torch.tensor(self.quantiles, dtype=torch.float64).diff().float()
        self.register_buffer("gap_fraction", steps[:, None] / 0.4, persistent=False)

    def forward(self, features, native_patches):
        native = native_patches.unflatten(
            -1, (len(self.native_quantiles), self.patch_size)
        )
        work_dtype = torch.promote_types(native.dtype, torch.float32)
        low, median, high = native.to(work_dtype).unbind(dim=-2)
        widths = torch.stack((median - low, high - median), dim=-2).clamp_min(0.0)
        lower_steps, upper_steps = self.gap_fraction.split(
            (self.median_index, len(self.quantiles) - self.median_index - 1)
        )
        prior = torch.cat(
            (widths[..., :1, :] * lower_steps, widths[..., 1:, :] * upper_steps), dim=-2
        )
        prior = prior.clamp_min(0.0001)
        inverse_softplus = prior + torch.log(-torch.expm1(-prior))
        offsets = (
            self.residual(features).unflatten(-1, (-1, self.patch_size)).to(work_dtype)
        )
        gaps = F.softplus(inverse_softplus + offsets).unbind(dim=-2)
        lower, upper = ([], [])
        running = median
        for gap in reversed(gaps[: self.median_index]):
            running = running - gap
            lower.append(running)
        running = median
        for gap in gaps[self.median_index :]:
            running = running + gap
            upper.append(running)
        return torch.stack([*reversed(lower), median, *upper], dim=-2).to(native.dtype)


class ExtendedPatchHead(nn.Module):
    def __init__(self, native_head, extension):
        super().__init__()
        self.native_head = native_head
        self.extension = extension

    def forward(self, features):
        return self.extension(features, self.native_head(features)).flatten(-2)
