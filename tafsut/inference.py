from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from ._inputs import forecast_horizon, pack_covariates, prepare_history
from .checkpoint import load_tafsut
from .model import TafsutModel
from .release import QuantileBackbone, TafsutAdapter


def _forecast_with_covariates(model, adapter, x, mask, horizon, past, future):
    if not isinstance(model, QuantileBackbone):
        raise ValueError(
            "For other backbones, supply a forecast callable with quantile_levels or use adapter.refine"
        )
    if not 1 <= horizon <= model.cfg.prediction_length:
        raise ValueError("The covariate adapter supports horizons from 1 through 1024")
    if next(adapter.parameters()).device != x.device:
        raise ValueError("Load the adapter and backbone on the same device")
    cov = pack_covariates(
        adapter, x, horizon, model.cfg.prediction_length, past, future
    )
    prior = model.predict_prior(x, mask)
    out = adapter(prior, x, cov, cov.isfinite(), context_mask=mask)
    return out.quantile_preds[:, :, :horizon].transpose(1, 2).cpu()


def forecast(
    model: TafsutModel
    | Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor | np.ndarray],
    context: torch.Tensor | np.ndarray,
    horizon: int | None = None,
    context_mask: torch.Tensor | np.ndarray | None = None,
    *,
    adapter: TafsutAdapter | None = None,
    past_covariates=None,
    future_covariates=None,
    quantile_levels: Sequence[float] | None = None,
    mode: str = "auto",
) -> torch.Tensor:
    """Generate probabilistic forecasts.

    Parameters
    ----------
    model:
        Loaded Tafsut model or a target-only callable accepting
        (context, context_mask, horizon) and returning original-unit quantiles
        shaped (batch, horizon, quantiles). For a callable, supply an adapter,
        explicit horizon, and quantile_levels. Inputs are tensors on the adapter
        device with missing history marked by NaN and false mask entries.
    context:
        Historical values with shape ``(T,)`` or ``(B, T)``.
    horizon:
        Number of future time steps to forecast. Defaults to the model's
        configured prediction length.
    context_mask:
        Optional boolean mask matching ``context``. Missing values may also be
        represented directly by NaN values in ``context``.
    adapter:
        Optional Tafsut covariate adapter. Its single-pass horizon is 1 to 1,024.
    past_covariates, future_covariates:
        Arrays shaped (batch, channels, history) and (batch, channels, horizon).
        Include only future values known at the forecast origin. Use NaN for
        unavailable observations. Both arrays use the same channel order.

    quantile_levels, mode:
        External forecast levels in column order and refinement method.
        See TafsutAdapter.refine for the supported grids and modes.

    Returns
    -------
    torch.Tensor
        Forecasts on CPU with shape ``(B, horizon, Q)``, where ``Q`` is the
        number of configured quantiles.
    """
    if quantile_levels is not None:
        if isinstance(model, TafsutModel):
            raise ValueError(
                "Native Tafsut models supply their own levels. Use quantile_levels with an external forecast callable."
            )
        if adapter is None or horizon is None or not callable(model):
            raise ValueError(
                "External forecasts require a callable, adapter, and explicit horizon"
            )
        horizon = forecast_horizon(horizon)
        if horizon > adapter.cfg.prediction_length:
            raise ValueError(
                "The covariate adapter supports horizons from 1 through 1024"
            )
        device = next(adapter.parameters()).device
        x, mask = prepare_history(context, context_mask, device)
        with torch.inference_mode():
            prior = model(x.masked_fill(~mask, torch.nan), mask, horizon)
            return adapter.refine(
                x,
                prior,
                quantile_levels=quantile_levels,
                context_mask=mask,
                past_covariates=past_covariates,
                future_covariates=future_covariates,
                mode=mode,
                horizon=horizon,
            )
    if mode != "auto" or not hasattr(model, "cfg"):
        raise ValueError("Supply quantile_levels for an external forecast callable")
    device = next(model.parameters()).device
    x, mask = prepare_history(context, context_mask, device)
    if horizon is None:
        horizon = int(model.cfg.prediction_length)
    horizon = forecast_horizon(horizon)
    if (
        isinstance(model, QuantileBackbone)
        and not mask[:, -model.cfg.context_length :].any(dim=-1).all()
    ):
        raise ValueError(
            "Each series needs at least one observed value in the retained history"
        )
    if adapter is not None:
        with torch.inference_mode():
            return _forecast_with_covariates(
                model, adapter, x, mask, horizon, past_covariates, future_covariates
            )
    if past_covariates is not None or future_covariates is not None:
        raise ValueError("Supply a TafsutAdapter when providing covariates")

    quantiles = torch.tensor(model.cfg.quantiles, dtype=torch.float32)
    median_index = int(torch.argmin(torch.abs(quantiles - 0.5)).item())
    chunks: list[torch.Tensor] = []
    remaining = horizon

    model.eval()
    with torch.inference_mode():
        while remaining > 0:
            block = model(x, context_mask=mask).transpose(1, 2)
            take = min(remaining, block.shape[1])
            current = block[:, :take, :]
            chunks.append(current)

            if take < remaining:
                feedback = current[:, :, median_index]
                x = torch.cat([x, feedback], dim=-1)
                mask = torch.cat(
                    [mask, torch.ones_like(feedback, dtype=torch.bool)], dim=-1
                )
                max_context = int(model.cfg.context_length)
                if x.shape[-1] > max_context:
                    x = x[..., -max_context:]
                    mask = mask[..., -max_context:]

            remaining -= take

    return torch.cat(chunks, dim=1).cpu()


def _parse_context(text: str) -> np.ndarray:
    values = []
    for token in text.split(","):
        token = token.strip()
        values.append(
            float("nan") if token.lower() in {"nan", "na", "null"} else float(token)
        )
    return np.asarray(values, dtype=np.float32)


def _load_array_file(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path)
    if path.suffix.lower() == ".json":
        return np.asarray(json.loads(path.read_text()), dtype=np.float32)
    raise ValueError("array file must be .npy or .json")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Tafsut forecasting from a local folder or Hugging Face repository"
    )
    parser.add_argument(
        "--model",
        help="Local directory or Hub ID. Defaults to the current checkpoint directory, otherwise Tafsut-FM/tafsut-gift.",
    )
    parser.add_argument(
        "--context", help="Comma-separated values; use nan for missing observations"
    )
    parser.add_argument("--context-file", type=Path, help=".npy or .json context array")
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--adapter", help="Covariate adapter directory or Hub ID")
    parser.add_argument(
        "--past-covariates", type=Path, help="Past covariates as a .npy or .json array"
    )
    parser.add_argument(
        "--future-covariates",
        type=Path,
        help="Known future covariates as a .npy or .json array",
    )
    parser.add_argument(
        "--plot-output",
        type=Path,
        help="Save forecast visualization (.png, .pdf, .svg, ...)",
    )
    parser.add_argument(
        "--show-plot",
        action="store_true",
        help="Display the forecast visualization interactively",
    )
    parser.add_argument(
        "--target-file",
        type=Path,
        help="Optional .npy or .json future observations to overlay",
    )
    parser.add_argument(
        "--series-index", type=int, default=0, help="Batch series to visualize"
    )
    parser.add_argument(
        "--history-length",
        type=int,
        default=None,
        help="Historical points shown in the plot",
    )
    parser.add_argument("--plot-title", default="Tafsut forecast")
    args = parser.parse_args()

    if (args.context is None) == (args.context_file is None):
        parser.error("Provide exactly one of --context or --context-file")

    context = (
        _parse_context(args.context)
        if args.context is not None
        else _load_array_file(args.context_file)
    )
    source = args.model
    if source is None:
        local_checkpoint = Path("config.json").is_file() and any(
            Path(name).is_file() for name in ("model.safetensors", "pytorch_model.bin")
        )
        source = "." if local_checkpoint else "Tafsut-FM/tafsut-gift"
    model = load_tafsut(source, device=args.device)
    adapter = (
        TafsutAdapter.from_pretrained(args.adapter, device=args.device)
        if args.adapter
        else None
    )
    pred = forecast(
        model,
        context,
        horizon=args.horizon,
        adapter=adapter,
        past_covariates=_load_array_file(args.past_covariates)
        if args.past_covariates
        else None,
        future_covariates=_load_array_file(args.future_covariates)
        if args.future_covariates
        else None,
    )

    print(
        json.dumps({"quantiles": list(model.cfg.quantiles), "forecast": pred.tolist()})
    )

    if args.plot_output is not None or args.show_plot:
        from .visualization import plot_forecast

        target = (
            _load_array_file(args.target_file) if args.target_file is not None else None
        )
        fig, _ = plot_forecast(
            context,
            pred,
            model.cfg.quantiles,
            target=target,
            series_index=args.series_index,
            history_length=args.history_length,
            title=args.plot_title,
        )
        if args.plot_output is not None:
            args.plot_output.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.plot_output, dpi=160, bbox_inches="tight")
        if args.show_plot:
            import matplotlib.pyplot as plt

            plt.show()
        else:
            import matplotlib.pyplot as plt

            plt.close(fig)


if __name__ == "__main__":
    main()
