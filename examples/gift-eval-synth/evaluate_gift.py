"""Evaluate the released target-only Tafsut-Synth checkpoint using the official GIFT API."""

import argparse
import csv
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from gift_eval.data import Dataset
from gluonts.ev.metrics import MAE, MAPE, MASE, MSE, MSIS, ND, NRMSE, RMSE, SMAPE, MeanWeightedSumQuantileLoss
from gluonts.model import evaluate_model
from gluonts.model.forecast import QuantileForecast
from gluonts.time_feature import get_seasonality
from tafsut import TafsutModel, forecast

DECILES = tuple(i / 10 for i in range(1, 10))
REVISION = "8da85043446bfcf49fcc3b7a1c855ce6e6222362"
MODEL = "Tafsut-Synth"
METRICS = (
    "MSE[mean]", "MSE[0.5]", "MAE[0.5]", "MASE[0.5]", "MAPE[0.5]", "sMAPE[0.5]",
    "MSIS", "RMSE[mean]", "NRMSE[mean]", "ND[0.5]", "mean_weighted_sum_quantile_loss",
)


class TafsutSynthPredictor:
    def __init__(self, backbone, horizon, batch_size):
        self.backbone = backbone
        self.horizon = horizon
        self.batch_size = batch_size

    def predict(self, dataset):
        entries = iter(dataset)
        while batch := list(islice(entries, self.batch_size)):
            histories = np.full((len(batch), 32768), np.nan, dtype=np.float32)
            for i, entry in enumerate(batch):
                values = np.asarray(entry["target"][-32768:], dtype=np.float32)
                if np.isfinite(values).any():
                    histories[i, -len(values):] = values
                else:
                    histories[i, -1] = 0.0
            predictions = forecast(self.backbone, histories, horizon=self.horizon).numpy()
            for item, values in zip(batch, predictions):
                yield QuantileForecast(
                    forecast_arrays=np.concatenate((values.T, values[:, 4][None, :])),
                    forecast_keys=[*map(str, DECILES), "mean"],
                    start_date=item["start"] + len(item["target"]),
                    item_id=item.get("item_id"),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="Tafsut-FM/tafsut-synth")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--task", action="append", help="Run selected leaderboard task keys")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    tasks = json.loads(Path(__file__).with_name("tasks.json").read_text(encoding="utf-8"))
    selected = set(args.task or tasks.keys())
    if unknown := selected - tasks.keys():
        parser.error(f"unknown tasks: {sorted(unknown)}")
    if torch.device(args.device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    backbone = TafsutModel.from_pretrained(args.model_path, device=args.device, revision=REVISION)
    columns = ["dataset", "model", *(f"eval_metrics/{metric}" for metric in METRICS), "domain", "num_variates"]
    with args.output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for key, spec in tasks.items():
            if key not in selected:
                continue
            dataset = Dataset(name=spec["name"], term=spec["term"], to_univariate=spec["num_variates"] > 1)
            native_horizon = dataset.prediction_length
            if (native_horizon, len(dataset.test_data)) != (spec["horizon"], spec["windows"]):
                raise ValueError(f"Dataset {key} has a different horizon or test-window count")
            predictor = TafsutSynthPredictor(backbone, native_horizon, args.batch_size)
            metrics = [
                MSE(forecast_type="mean"), MSE(forecast_type=0.5), MAE(), MASE(), MAPE(),
                SMAPE(), MSIS(), RMSE(), NRMSE(), ND(), MeanWeightedSumQuantileLoss(quantile_levels=list(DECILES)),
            ]
            scored = evaluate_model(
                predictor, test_data=dataset.test_data, metrics=metrics, batch_size=args.batch_size,
                axis=None, mask_invalid_label=True, allow_nan_forecast=False, seasonality=get_seasonality(dataset.freq),
            ).iloc[0]
            writer.writerow([key, MODEL, *(scored[metric] for metric in METRICS), spec["domain"], spec["num_variates"]])
            handle.flush()


if __name__ == "__main__":
    main()
