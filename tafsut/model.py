"""Tafsut model loading API and legacy checkpoint inference."""

from __future__ import annotations

import torch

from .components.encoder import PatchForecaster
from .config import TafsutConfig


class TafsutModel(PatchForecaster):
    def __init__(self, cfg: TafsutConfig):
        super().__init__(cfg, gated=False)

    @classmethod
    def from_pretrained(
        cls,
        source: str,
        device: str | torch.device | None = None,
        *,
        revision: str | None = None,
        token: str | bool | None = None,
        cache_dir: str | None = None,
        local_files_only: bool = False,
    ) -> TafsutModel:
        """Load Tafsut from a local directory or Hugging Face model repository."""
        from .checkpoint import load_tafsut

        return load_tafsut(
            source,
            device=device,
            revision=revision,
            token=token,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

    def save_pretrained(
        self,
        directory: str,
        *,
        safe_serialization: bool = True,
    ) -> str:
        """Save config and inference weights in a Hugging Face-style directory."""
        from .checkpoint import save_tafsut

        return str(
            save_tafsut(
                self,
                directory,
                safe_serialization=safe_serialization,
            )
        )

    def forward(
        self,
        context,
        context_mask=None,
        num_output_patches=None,
        use_constant_series_fallback=None,
    ):
        output = self._forecast(
            context, context_mask, num_output_patches, use_constant_series_fallback
        )
        return output.quantile_preds
