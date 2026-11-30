"""Regression values from the reference inference models for the four weight files."""

import json
import os
import unittest
from pathlib import Path

import torch

from tafsut import TafsutAdapter, TafsutModel, forecast


@unittest.skipUnless(
    os.environ.get("TAFSUT_MODEL_DIR"),
    "set TAFSUT_MODEL_DIR to the four model directories",
)
class ReleaseWeightsTests(unittest.TestCase):
    def test_forecasts(self):
        root = Path(os.environ["TAFSUT_MODEL_DIR"])
        expected = json.loads(
            Path(__file__).with_name("reference_forecasts.json").read_text()
        )
        t = torch.arange(94, dtype=torch.float32)
        x = ((t % 13) * 3 - (t % 7) * 2) / 8
        x[::17] = torch.nan
        for name in ("tafsut-gift", "tafsut-fev", "tafsut-synth"):
            with self.subTest(name=name):
                model = TafsutModel.from_pretrained(root / name, device="cpu")
                pred = forecast(model, x, 24)[0, [0, 23]]
                torch.testing.assert_close(
                    pred,
                    torch.tensor(expected[name], dtype=pred.dtype),
                    rtol=2e-5,
                    atol=1e-5,
                )
                if name == "tafsut-fev":
                    adapter = TafsutAdapter.from_pretrained(
                        root / "tafsut-adapter", device="cpu"
                    )
                    past = torch.stack((t % 7, t % 5))
                    future = torch.stack(
                        (torch.arange(94, 118) % 7, torch.full((24,), torch.nan))
                    )
                    refined = forecast(
                        model,
                        x,
                        24,
                        adapter=adapter,
                        past_covariates=past,
                        future_covariates=future,
                    )
                    pred = refined[0, [0, 23]]
                    torch.testing.assert_close(
                        pred,
                        torch.tensor(expected["tafsut-adapter"], dtype=pred.dtype),
                        rtol=2e-5,
                        atol=1e-5,
                    )

    def test_external_prior_forecasts(self):
        """Archived adapter outputs for a seasonal naive prior with empirical residuals."""
        root = Path(os.environ["TAFSUT_MODEL_DIR"])
        expected = json.loads(
            Path(__file__).with_name("reference_forecasts.json").read_text()
        )["external_prior"]
        adapter = TafsutAdapter.from_pretrained(root / "tafsut-adapter", device="cpu")
        levels = [i / 10 for i in range(1, 10)]
        x = torch.arange(271.0).remainder(71)[None]
        x[:, ::13] = torch.nan
        mask = x.isfinite()
        mask[:, ::19] = False
        history = x.masked_fill(~mask, torch.nan)
        residuals = history[:, 7:] - history[:, :-7]
        offsets = torch.nanquantile(residuals, torch.tensor(levels), dim=-1).T
        seasonal = history[:, -7:].nan_to_num(torch.nanmedian(history).item())
        prior = seasonal[:, torch.arange(37) % 7, None] + offsets[:, None, :]
        past = torch.stack((x.remainder(7), x.sin()), dim=1)
        future = torch.stack(
            (torch.arange(37.0).remainder(7), torch.full((37,), torch.nan))
        )[None]
        for mode in ("anchors", "deciles"):
            with self.subTest(mode=mode):
                pred = adapter.refine(
                    x,
                    prior,
                    quantile_levels=levels,
                    mode=mode,
                    context_mask=mask,
                    past_covariates=past,
                    future_covariates=future,
                )
                torch.testing.assert_close(
                    pred[0, [0, -1]],
                    torch.tensor(expected[mode], dtype=pred.dtype),
                    rtol=2e-5,
                    atol=1e-5,
                )
