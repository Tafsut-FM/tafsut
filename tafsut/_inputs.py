"""Shared input validation and time alignment for forecasting."""

import operator

import torch


def prepare_history(context, context_mask, device):
    x = torch.as_tensor(context, dtype=torch.float32, device=device)
    if x.ndim == 1:
        x = x.unsqueeze(0)
    if x.ndim != 2:
        raise ValueError(
            f"context must have shape (T,) or (B, T), got {tuple(x.shape)}"
        )
    if min(x.shape) < 1:
        raise ValueError("Provide at least one series and one history position")

    if context_mask is None:
        mask = torch.isfinite(x)
    else:
        mask = torch.as_tensor(context_mask, dtype=torch.bool, device=device)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.shape != x.shape:
            raise ValueError(
                f"context_mask shape {tuple(mask.shape)} does not match context {tuple(x.shape)}"
            )
        mask = mask & torch.isfinite(x)
    return x, mask


def forecast_horizon(horizon):
    if isinstance(horizon, bool):
        raise ValueError("horizon must be an integer number of steps")
    horizon = operator.index(horizon)
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    return horizon


def _channels(values, batch, length, device, label):
    if values is None:
        return None
    data = torch.as_tensor(values, dtype=torch.float32, device=device)
    if data.ndim == 1 and batch == 1:
        data = data[None, None, :]
    elif data.ndim == 2 and batch == 1:
        data = data[None, :, :]
    if data.ndim != 3 or data.shape[0] != batch or data.shape[-1] != length:
        raise ValueError(f"{label} must have shape (batch, channels, {length})")
    return data


def pack_covariates(adapter, x, horizon, padded_horizon, past, future):
    history = _channels(past, len(x), x.shape[-1], x.device, "past_covariates")
    known = _channels(future, len(x), horizon, x.device, "future_covariates")
    if history is None and known is None:
        raise ValueError("Supply past_covariates or future_covariates with the adapter")
    count = (history if history is not None else known).shape[1]
    if not 1 <= count <= adapter.cfg.max_covariates or (
        known is not None and known.shape[1] != count
    ):
        raise ValueError("Use 1 to 16 covariate channels in a consistent order")
    length = min(x.shape[-1], adapter.cfg.context_length)
    cov = x.new_full((len(x), count, length + padded_horizon), float("nan"))
    if history is not None:
        cov[:, :, :length] = history[:, :, -length:]
    if known is not None:
        cov[:, :, length : length + horizon] = known
    return cov
