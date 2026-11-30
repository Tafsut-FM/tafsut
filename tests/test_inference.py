import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from tafsut import TafsutAdapter, TafsutConfig, TafsutModel, forecast
from tafsut.release import DECILES, QuantileBackbone, ReleaseConfig


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        cfg = ReleaseConfig(
            2,
            "tafsut_backbone",
            "test",
            DECILES,
            32768,
            1024,
            16,
            32,
            2,
            4,
            64,
            "relu",
            16,
        )
        cls.backbone = QuantileBackbone(cfg).requires_grad_(False).eval()
        cls.adapter = (
            TafsutAdapter(
                replace(
                    cfg,
                    model_type="tafsut_adapter",
                    context_length=8192,
                    head_activation="layernorm_gelu",
                    max_covariates=16,
                )
            )
            .requires_grad_(False)
            .eval()
        )
        torch.nn.init.zeros_(cls.adapter.anchor_model.target_role)
        torch.nn.init.zeros_(cls.adapter.anchor_model.covariate_role)

    def test_backbone_horizon_and_missingness(self):
        x = torch.tensor([1.0, 2.0, 999.0, 4.0, 5.0])
        mask = torch.tensor([True, True, False, True, True])
        masked = forecast(self.backbone, x, 19, context_mask=mask)
        x[2] = torch.nan
        expected = forecast(self.backbone, x, 19)
        torch.testing.assert_close(masked, expected, rtol=0, atol=0)
        self.assertEqual(expected.shape, (1, 19, 9))
        self.assertTrue(torch.isfinite(expected).all())
        self.assertTrue((expected.diff(dim=-1) >= 0).all())
        self.assertEqual(forecast(self.backbone, x, 1025).shape, (1, 1025, 9))

    def test_stable_tail_uses_observed_samples_and_returns_its_median(self):
        histories = torch.tensor(
            [
                [5.0, 9.0, 2.00007, 2.000011, float("nan"), 2.0, 2.0001],
                [1.0, 1.0, 1.0, float("nan"), 2.0, 2.0, 2.0],
                [float("nan")] * 7,
            ]
        )
        prior = self.backbone.predict_prior(histories, num_output_patches=2)
        self.assertEqual(prior.constant_fallback_mask.tolist(), [True, False, False])
        expected = histories[0, 3].expand_as(prior.quantile_preds[0])
        torch.testing.assert_close(prior.quantile_preds[0], expected, rtol=0, atol=0)
        self.assertTrue(prior.constant_fallback_value[1:].isnan().all())
        self.assertTrue(prior.quantile_preds[2].isfinite().all())
        direct = self.backbone.predict_prior(
            histories, num_output_patches=2, use_constant_series_fallback=False
        )
        self.assertFalse(direct.constant_fallback_mask.any())
        torch.testing.assert_close(direct.quantile_preds[1:], prior.quantile_preds[1:])

    def test_covariates_padding_and_mask(self):
        x = torch.arange(40).float()
        history = x.repeat(2, 1)
        history[0, 2] = torch.nan
        known = torch.arange(17.0).repeat(2, 1)
        known[1] = torch.nan
        pred = forecast(
            self.backbone,
            x,
            17,
            adapter=self.adapter,
            past_covariates=history,
            future_covariates=known,
        )
        prior = self.backbone.predict_prior(x[None])
        cov = torch.full((1, 2, 40 + 1024), float("nan"))
        cov[0, :, :40] = history
        cov[0, :, 40:57] = known
        direct = self.adapter(prior, x[None], cov, cov.isfinite()).quantile_preds
        torch.testing.assert_close(
            pred, direct[:, :, :17].transpose(1, 2), rtol=0, atol=0
        )
        self.assertTrue((pred.diff(dim=-1) >= 0).all())
        future_only = forecast(
            self.backbone, x, 17, adapter=self.adapter, future_covariates=known
        )
        self.assertTrue(torch.isfinite(future_only).all())

    def test_external_callable_and_precomputed(self):
        x = torch.tensor([[1.0, 2.0, 500.0, 4.0], [3.0, 1.0, 200.0, 7.0]])
        mask = torch.ones_like(x, dtype=torch.bool)
        mask[:, 2] = False
        levels = [0.95, *reversed(DECILES), 0.025]
        known = torch.ones(2, 1, 19)

        def predict(context, observed, horizon):
            self.assertTrue(torch.isnan(context[:, 2]).all())
            self.assertTrue(torch.equal(observed, mask))
            values = torch.nanquantile(context, torch.tensor(levels), dim=1).T
            return values[:, None, :].expand(-1, horizon, -1).numpy()

        from_provider = forecast(
            predict,
            x,
            19,
            mask,
            adapter=self.adapter,
            future_covariates=known,
            quantile_levels=levels,
        )
        supplied = torch.as_tensor(predict(x.masked_fill(~mask, torch.nan), mask, 19))
        supplied = supplied[:, :, 1:-1].flip(-1)
        expected = self.adapter.refine(
            x.masked_fill(~mask, torch.nan),
            supplied,
            quantile_levels=DECILES,
            future_covariates=known,
            mode="deciles",
        )
        torch.testing.assert_close(from_provider, expected, rtol=0, atol=0)
        self.assertEqual(expected.shape, (2, 19, 9))
        self.assertTrue((expected.diff(dim=-1) >= 0).all())

    def test_three_anchor_transfer(self):
        x = torch.arange(37.0)
        for horizon in (1, 19, 1024):
            with self.subTest(horizon=horizon):
                levels = (0.1, 0.5, 0.9)
                prior = torch.linspace(0, 14, 9)[None].expand(horizon, -1)
                kwargs = dict(past_covariates=x)
                all_deciles = self.adapter.refine(
                    x, prior, quantile_levels=DECILES, **kwargs
                )
                three = self.adapter.refine(
                    x, prior[:, [0, 4, 8]], quantile_levels=levels, **kwargs
                )
                forced = self.adapter.refine(
                    x, prior, quantile_levels=DECILES, mode="anchors", **kwargs
                )
                torch.testing.assert_close(three, forced, rtol=0, atol=0)
                torch.testing.assert_close(
                    three[..., ::4], all_deciles[..., ::4], rtol=0, atol=0
                )
                for j in (0, 4):
                    for k in (1, 2, 3):
                        expected = torch.lerp(three[..., j], three[..., j + 4], k / 4)
                        torch.testing.assert_close(
                            three[..., j + k], expected, rtol=0, atol=1e-12
                        )

    def test_external_input_contract(self):
        x = torch.arange(30.0)
        prior = torch.ones(7, 3)
        kwargs = dict(quantile_levels=(0.1, 0.5, 0.9), past_covariates=x)
        for extra in [
            dict(quantile_levels=(0.1, 0.5)),
            dict(quantile_levels=(0.1, 0.5, 0.5)),
            dict(quantile_levels=(0.1, 0.5, 0.75)),
            dict(quantile_levels=(0.1, 0.5, float("nan"))),
            dict(mode="deciles"),
            dict(mode="unknown"),
            dict(horizon=9),
            dict(context_mask=torch.zeros_like(x)),
            dict(future_covariates=torch.ones(3)),
        ]:
            with self.subTest(extra=list(extra)), self.assertRaises(ValueError):
                self.adapter.refine(x, prior, **(kwargs | extra))
        for invalid in [
            torch.ones(7),
            torch.ones(7, 1),
            torch.ones(2, 7, 3),
            prior * torch.inf,
            torch.ones(1025, 3),
        ]:
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                self.adapter.refine(x, invalid, **kwargs)
        with self.assertRaisesRegex(ValueError, "own levels"):
            forecast(self.backbone, x, 7, adapter=self.adapter, **kwargs)
        with self.assertRaisesRegex(ValueError, "prior length"):
            forecast(lambda x, mask, h: prior, x, 9, adapter=self.adapter, **kwargs)

    def test_strict_round_trip_and_hub_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            for model, cls in [
                (self.backbone, TafsutModel),
                (self.adapter, TafsutAdapter),
            ]:
                path = Path(tmp) / cls.__name__
                model.save_pretrained(path)
                with patch(
                    "huggingface_hub.snapshot_download", return_value=str(path)
                ) as hub:
                    restored = cls.from_pretrained(
                        "Tafsut-FM/test",
                        device="cpu",
                        revision="abc",
                        local_files_only=True,
                    )
                self.assertEqual(hub.call_args.kwargs["revision"], "abc")
                self.assertTrue(hub.call_args.kwargs["local_files_only"])
                self.assertEqual(
                    restored.state_dict().keys(), model.state_dict().keys()
                )
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(
                        restored.state_dict()[key], value, rtol=0, atol=0
                    )
            with self.assertRaisesRegex(ValueError, "backbone"):
                TafsutModel.from_pretrained(Path(tmp) / "TafsutAdapter")
            with self.assertRaisesRegex(ValueError, "adapter"):
                TafsutAdapter.from_pretrained(Path(tmp) / "TafsutModel")
            with self.assertRaises(FileNotFoundError):
                TafsutModel.from_pretrained(Path(tmp) / "missing")

    def test_invalid_inputs(self):
        x = torch.arange(20.0)
        for args in [
            dict(horizon=0),
            dict(horizon=3.5),
            dict(horizon=6, future_covariates=torch.ones(6)),
            dict(horizon=1025, adapter=self.adapter, past_covariates=x),
            dict(horizon=6, adapter=self.adapter, past_covariates=torch.ones(17, 20)),
            dict(horizon=6, adapter=self.adapter, future_covariates=torch.ones(4)),
        ]:
            with (
                self.subTest(args=list(args)),
                self.assertRaises((ValueError, TypeError)),
            ):
                forecast(self.backbone, x, **args)
        with self.assertRaisesRegex(ValueError, "observed"):
            forecast(self.backbone, torch.full((16,), torch.nan), 8)

    def test_legacy_local_checkpoint(self):
        cfg = TafsutConfig(
            context_length=64,
            prediction_length=16,
            input_patch_size=8,
            output_patch_size=8,
            input_patch_stride=8,
            d_model=16,
            num_heads=2,
            d_kv=8,
            d_ff=32,
            num_layers=1,
        )
        original = TafsutModel(cfg).eval()
        x = torch.arange(31.0)
        with tempfile.TemporaryDirectory() as tmp:
            original.save_pretrained(tmp)
            restored = TafsutModel.from_pretrained(tmp, device="cpu")
            torch.testing.assert_close(
                forecast(restored, x, 35), forecast(original, x, 35), rtol=0, atol=0
            )
