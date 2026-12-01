<div align="center">

<img src="assets/tafsut-icon.png" width="84" height="84" alt="Tafsut logo">

# Tafsut

**Probabilistic Timeseries Forecasting**

[![PyPI version](https://img.shields.io/pypi/v/tafsut?color=1f6feb)](https://pypi.org/project/tafsut/)
[![Supported Python versions](https://img.shields.io/pypi/pyversions/tafsut)](https://pypi.org/project/tafsut/)
[![MIT license](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)
[![Hugging Face collection: 4 checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-4%20checkpoints-ffcc4d)](https://huggingface.co/collections/Tafsut-FM/tafsut)

[Quick start](#quick-start) · [Technical report](https://arxiv.org/pdf/2611.38847) · [Checkpoints](#choose-a-checkpoint) · [Covariates](#forecast-with-covariates) · [Benchmarks](#benchmark-performance) · [API](#api-and-command-line) · [Architecture](#model-architecture) · [Training data](#training-data-and-leakage-rules) · [Models on 🤗](https://huggingface.co/collections/Tafsut-FM/tafsut)

</div>

Tafsut forecasts a time series from its history and returns nine quantiles per future step. Choose one of three backbones for target-only forecasts. When you also have information such as promotions, opening schedules, or past customer counts, the covariate adapter can refine the forecast from Tafsut or another model.

<picture>
  <source media="(prefers-reduced-motion: reduce) and (max-width: 600px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-gift/resolve/2a5fb546a8145b260145c7359e38ae1e84ca45d0/assets/gift-zero-shot-examples-still-mobile.svg" width="425" height="5019">
  <source media="(prefers-reduced-motion: reduce)" srcset="https://huggingface.co/Tafsut-FM/tafsut-gift/resolve/2a5fb546a8145b260145c7359e38ae1e84ca45d0/assets/gift-zero-shot-examples-still.svg" width="860" height="2696">
  <source media="(max-width: 600px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-gift/resolve/2a5fb546a8145b260145c7359e38ae1e84ca45d0/assets/gift-zero-shot-forecast-mobile.svg" width="425" height="460">
  <img src="https://huggingface.co/Tafsut-FM/tafsut-gift/resolve/2a5fb546a8145b260145c7359e38ae1e84ca45d0/assets/gift-zero-shot-forecast.svg" alt="Sixteen zero-shot Tafsut-GIFT forecasts on held-out GIFT-Eval windows, including electricity load, Seattle traffic, hospital activity, solar generation, and US births. Each chart draws the history, forecast and uncertainty bands, then the held-out observations." width="735" height="474">
</picture>

**Zero-shot forecasts on GIFT-Eval.** Each of the 16 windows shows three steps of history for every step forecast. The median and central 60% and 80% intervals appear before the dashed line reveals the held-out observations.

## Quick start

Install the four-checkpoint inference package with Python 3.10 or later. [PyPI release](https://pypi.org/project/tafsut/0.2.0/)

```bash
python -m pip install "tafsut==0.2.0"
```

To install from source, run `python -m pip install -e .` from the repository root. The same package also loads the original patch-32 checkpoint. [Legacy inference guide](https://github.com/Tafsut-FM/tafsut/blob/25a4ed55b2c8c67bbd62dcaf92a46680c0c9ac7e/README.md)

Forecast seven days of demand from two weeks of observations. The missing day stays in the history as `NaN`.

```python
import torch
from tafsut import TafsutModel, forecast

model = TafsutModel.from_pretrained("Tafsut-FM/tafsut-gift", device="cpu")
history = torch.tensor([
    42.0, 45.0, 43.0, 46.0, 51.0, 63.0, 58.0,
    44.0, 47.0, float("nan"), 48.0, 53.0, 65.0, 60.0,
])
prediction = forecast(model, history, horizon=7)

print(prediction.shape)  # torch.Size([1, 7, 9])
median = prediction[0, :, 4]
lower, upper = prediction[0, :, 0], prediction[0, :, 8]  # 10th and 90th percentiles
```

Column 4 is the median. Columns 0 and 8 give the endpoints of the central 80% prediction interval. For several series, pass a tensor or NumPy array shaped `(batch, time)`. The result is a CPU tensor shaped `(batch, horizon, 9)`, in each target’s original units. A Boolean `context_mask` can also mark missing values. Each retained history needs at least one observation.

## Choose a checkpoint

| Checkpoint | Released parameters | When to use it |
| --- | ---: | --- |
| [Tafsut-GIFT](https://huggingface.co/Tafsut-FM/tafsut-gift) | 102,904,770 | Target-only forecasts with the backbone adapted for zero-shot evaluation on GIFT-Eval. |
| [Tafsut-FEV](https://huggingface.co/Tafsut-FM/tafsut-fev) | 102,904,770 | Target-only forecasts with the backbone adapted for FEV-Bench. Pair it with the adapter for tasks with covariates. |
| [Tafsut-Synth](https://huggingface.co/Tafsut-FM/tafsut-synth) | 102,903,234 | A target-only forecast from a backbone and quantile head trained entirely on generated series. |
| [Tafsut-Adapter](https://huggingface.co/Tafsut-FM/tafsut-adapter) | 50,299,660 | Refine an existing backbone’s quantiles using up to 16 time-aligned covariates. |

The three backbones use the same `TafsutModel.from_pretrained` and `forecast` calls. Substitute the Hub ID from the table or the path to a downloaded checkpoint directory. Each release includes its configuration, safetensors weights, and SHA-256 checksum. [Hugging Face collection](https://huggingface.co/collections/Tafsut-FM/tafsut)

<details>
<summary>16 target-only forecasts from Tafsut-FEV on FEV-Bench</summary>

<picture>
  <source media="(prefers-reduced-motion: reduce) and (max-width: 600px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-fev/resolve/6d81bc2bab26d8d16fc144228848e5546b3a3119/assets/fev-zero-shot-examples-still-mobile.svg" width="425" height="5019">
  <source media="(prefers-reduced-motion: reduce)" srcset="https://huggingface.co/Tafsut-FM/tafsut-fev/resolve/6d81bc2bab26d8d16fc144228848e5546b3a3119/assets/fev-zero-shot-examples-still.svg" width="860" height="2696">
  <source media="(max-width: 600px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-fev/resolve/6d81bc2bab26d8d16fc144228848e5546b3a3119/assets/fev-zero-shot-forecast-mobile.svg" width="425" height="460">
  <img src="https://huggingface.co/Tafsut-FM/tafsut-fev/resolve/6d81bc2bab26d8d16fc144228848e5546b3a3119/assets/fev-zero-shot-forecast.svg" alt="Sixteen zero-shot Tafsut-FEV forecasts. Each window shows the observed history, median, central 60% and 80% intervals, and held-out observations." width="735" height="474">
</picture>

</details>

<details>
<summary>16 target-only forecasts from Tafsut-Synth on GIFT-Eval and FEV-Bench</summary>

<picture>
  <source media="(prefers-reduced-motion: reduce) and (max-width: 600px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-synth/resolve/ffe903e4e59d430e47665f0f529482e56a95bb67/assets/synth-zero-shot-examples-still-mobile.svg" width="425" height="5019">
  <source media="(prefers-reduced-motion: reduce)" srcset="https://huggingface.co/Tafsut-FM/tafsut-synth/resolve/ffe903e4e59d430e47665f0f529482e56a95bb67/assets/synth-zero-shot-examples-still.svg" width="860" height="2696">
  <source media="(max-width: 600px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-synth/resolve/ffe903e4e59d430e47665f0f529482e56a95bb67/assets/synth-zero-shot-forecast-mobile.svg" width="425" height="460">
  <img src="https://huggingface.co/Tafsut-FM/tafsut-synth/resolve/ffe903e4e59d430e47665f0f529482e56a95bb67/assets/synth-zero-shot-forecast.svg" alt="Sixteen zero-shot Tafsut-Synth forecasts. Each window shows the observed history, median, central 60% and 80% intervals, and held-out observations." width="735" height="474">
</picture>

</details>

## Forecast with covariates

The store in this example normally opens Monday through Saturday. Its opening schedule includes an extra closure on the fourth forecast day. Compare the two medians for that day with and without the schedule.

```python
import torch
from tafsut import TafsutAdapter, TafsutModel, forecast

backbone = TafsutModel.from_pretrained("Tafsut-FM/tafsut-fev", device="cpu")
adapter = TafsutAdapter.from_pretrained("Tafsut-FM/tafsut-adapter", device="cpu")

days = torch.arange(84)
past_open = (days % 7 < 6).float()
history = past_open * (100 + 8 * torch.sin(days.float() / 5))
future_open = (torch.arange(84, 98) % 7 < 6).float()
future_open[3] = 0

baseline = forecast(backbone, history, horizon=14)
adjusted = forecast(
    backbone, history, horizon=14, adapter=adapter,
    past_covariates=past_open, future_covariates=future_open,
)
print(adjusted.shape)  # torch.Size([1, 14, 9])
print(baseline[0, 3, 4].item(), adjusted[0, 3, 4].item())  # closure-day medians
```

With the released CPU checkpoints, the forecast median for the extra closure falls from about 94.9 sales units to 7.0 when the adapter receives the schedule.

Supply only the covariates known when issuing the forecast. For a batch, use `(batch, channels, time)` with channels in the same order for history and future. Use `NaN` for individual unknowns. Omit `future_covariates` if every covariate is past-only. The adapter accepts up to 8,192 recent history steps and forecasts 1–1,024 steps per call.

<details>
<summary>16 paired zero-shot forecasts with and without covariates on FEV-Bench</summary>

The amber dashed median uses the FEV backbone alone. The teal median uses the adapter with the same history. Each window identifies which covariates were available at the forecast origin.

<picture>
  <source media="(prefers-reduced-motion: reduce) and (max-width: 600px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-adapter/resolve/cd735971bfeb866f760bd61531306e7f4cd6b956/assets/adapter-zero-shot-examples-still-mobile.svg" width="425" height="5019">
  <source media="(prefers-reduced-motion: reduce)" srcset="https://huggingface.co/Tafsut-FM/tafsut-adapter/resolve/cd735971bfeb866f760bd61531306e7f4cd6b956/assets/adapter-zero-shot-examples-still.svg" width="860" height="2696">
  <source media="(max-width: 600px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-adapter/resolve/cd735971bfeb866f760bd61531306e7f4cd6b956/assets/adapter-zero-shot-forecast-mobile.svg" width="425" height="460">
  <img src="https://huggingface.co/Tafsut-FM/tafsut-adapter/resolve/cd735971bfeb866f760bd61531306e7f4cd6b956/assets/adapter-zero-shot-forecast.svg" alt="Sixteen zero-shot FEV-Bench windows show history, a backbone median, the adapter median with uncertainty bands, and held-out observations." width="735" height="474">
</picture>

</details>

### Use the adapter with another model

Pass `adapter.refine` a target-only forecast in the original units, shaped `(horizon, quantiles)` or `(batch, horizon, quantiles)`. Supply the probability of each column in `quantile_levels`. For a model that returns samples, first compute the quantiles across samples. This runnable example uses empirical quantiles of the store history above as the external forecast.

```python
levels = [0.1, 0.5, 0.9]
prior = torch.quantile(history, torch.tensor(levels)).repeat(14, 1)
refined = adapter.refine(
    history, prior, quantile_levels=levels,
    past_covariates=past_open, future_covariates=future_open,
)
print(refined.shape)  # torch.Size([1, 14, 9])
```

With all nine deciles, the default `mode="auto"` uses learned spacing for the six intermediate deciles. With the three anchors (0.1, 0.5, 0.9), it interpolates between their refined values. Set `mode="anchors"` to use that interpolation with a nine-decile prior as well.

## Model architecture

**Backbones.** Up to 32,768 observed steps are normalized per series and split into non-overlapping 16-step patches. Each history patch carries values, an observation mask, and relative time. A register token and future patch queries join them in a 14-block Transformer encoder, with width 768, 12 attention heads, rotary positions, and a SwiGLU feed-forward width of 2,048. The head decodes forecast patches, joins them in time order, and maps the nine deciles back to the target’s units.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="https://huggingface.co/Tafsut-FM/tafsut-gift/resolve/2a5fb546a8145b260145c7359e38ae1e84ca45d0/assets/backbone-architecture-still.svg" width="1588" height="822">
  <img src="https://huggingface.co/Tafsut-FM/tafsut-gift/resolve/2a5fb546a8145b260145c7359e38ae1e84ca45d0/assets/backbone-architecture.svg" alt="An hourly solar series splits into four history patches. A 14-block encoder processes them alongside three future queries. Three output patches join to form a 48-hour forecast. Below, the four panels from the technical report appear side by side." width="1588" height="822">
</picture>

The solar example tracks four history patches through the encoder and joins three forecast patches into 48 hourly predictions. A native backbone call can produce up to 1,024 steps in one pass. For longer horizons, `forecast` feeds the median back into the history.

**Covariate adapter.** The target history and backbone forecast share one stream. Each covariate has its own stream on the same 16-step patch grid. Eight blocks attend first across time and then across streams at each patch, using width 640, 10 attention heads, and a SwiGLU width of 1,504. The head corrects the 10th, 50th, and 90th percentiles and fills in the six intermediate deciles.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="https://huggingface.co/Tafsut-FM/tafsut-adapter/resolve/cd735971bfeb866f760bd61531306e7f4cd6b956/assets/adapter-architecture-still.svg" width="1510" height="946">
  <img src="https://huggingface.co/Tafsut-FM/tafsut-adapter/resolve/cd735971bfeb866f760bd61531306e7f4cd6b956/assets/adapter-architecture.svg" loading="lazy" decoding="async" alt="Weekly sales at Rossmann store 67 pass through the adapter with Customers, Open, Promo, SchoolHoliday and StateHoliday. The animation compares the frozen backbone forecast, refined forecast and held-out sales, then traces the operations in four paper panels." width="1510" height="946">
</picture>

For Rossmann store 67, the adapter sees 26 weeks of sales and forecasts the next 13. Opening schedules, promotions, school holidays, and state holidays are known ahead. Customer counts end at the forecast origin. The last panel compares the prior and refined medians with the held-out weekly sales.

## Training data and leakage rules

**GIFT** excludes the official GIFT-Eval training split and screens external sources for overlap with forecast targets. Shared history can remain where it falls outside the evaluated target intervals. Starting from the synthetic checkpoint, this run trained for 200 more epochs using real and synthetic windows from a corpus with 178 selected real-source configurations. Its benchmark-specific zero-shot claim applies to GIFT-Eval.

<details>
<summary>View the GIFT-Eval source table and notes</summary>

P denotes GIFT-Eval-Pretrain and C denotes the Chronos pretraining collections. The source table lists each original copy and the decision taken. D, W, H, M, Q and Y denote daily, weekly, hourly, monthly, quarterly and yearly frequencies.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="https://huggingface.co/Tafsut-FM/tafsut-gift/resolve/2a5fb546a8145b260145c7359e38ae1e84ca45d0/assets/gift-source-selection-still.svg" width="960" height="1670">
  <img src="https://huggingface.co/Tafsut-FM/tafsut-gift/resolve/2a5fb546a8145b260145c7359e38ae1e84ca45d0/assets/gift-source-selection.svg" alt="All 105 source entries grouped by training decision. 77 were retained as listed, 17 used selected copies, two were filtered and nine were excluded." width="960" height="1670">
</picture>

| Original collection | Decision | Datasets |
| --- | --- | --- |
| P | Retained | Beijing Subway, HZMetro, SHMetro, LOS_LOOP, PEMS03, PEMS04, PEMS07, PEMS08 |
| P | Retained | PEMS-BAY, Q-Traffic, LargeST 2017–21<sup>c</sup>, Alibaba 2018, Azure VM 2017, Borg 2011 |
| P | Retained | BDG-2 bear, BDG-2 fox, BDG-2 panther, BDG-2 rat, Buildings900K, Borealis, Bull, Cockatoo, Hog, Sceaux |
| P | Retained | Beijing air quality, China air quality, Oikolab, Subseasonal temperature, Subseasonal precipitation, CMIP6 (1850–2010)<sup>c</sup>, ERA5 (1989–2018)<sup>c</sup> |
| P | Retained | CDC ILINet, CDC NREVSS, Project Tycho, COVID mobility, COVID energy, Favorita sales, Favorita transactions, GoDaddy, Bitcoin |
| P | Retained | GEFCom 2012, GEFCom 2014, GEFCom 2017, ELF, IDEAL, LCL, PDB, SMART |
| P | Retained | Spain, Residential load, Residential PV, Solar power, wind power, Wind Farms, KDD2022, Extended web traffic |
| P | Retained | Wiki-Rolling, vehicle trips, sunspots, M3 quarterly, M3 yearly, M3 other, mixed weekly traffic |
| P | Selected C copy | Australian electricity<sup>g</sup>, ElecDemand<sup>g</sup>, CIF 2016 (6/12), M1 (M/Q/Y), M3 monthly, FRED-MD, London meters, Pedestrian |
| P | Selected C copy | M5<sup>b</sup>, NN5 (D/W), Rideshare, Taxi 30-min, Uber (D/H), Tourism (M/Q/Y)<sup>e</sup>, Traffic hourly |
| P | Selected P copy | Web weekly<sup>a</sup> |
| P | Selected C and P copies by frequency | Weather<sup>h</sup> |
| C | Retained | Taxi hourly, USHCN daily, WeatherBench daily, WeatherBench weekly, WeatherBench hourly<sup>c</sup>, Dominick, ERCOT, Exchange rate |
| C | Retained | Mexico City bikes, Wiki daily 100K, Wind Farms daily, Wind Farms hourly |
| C | Retained after filtering | Solar native<sup>d</sup>, Solar hourly<sup>d</sup> |
| C | Retained | Spanish energy and weather<sup>f</sup>, Brazilian cities temperature<sup>f</sup> |
| Both collections | Excluded entirely | Car parts, COVID deaths, M4 (all frequencies), Saugeen, US births, UCI electricity, Hospital, KDD Cup 2018, Temperature/rain |

**Table notes**

- <sup>a</sup> Web weekly maps to P/`traffic_weekly`, which retains the web series and 862 road series.
- <sup>b</sup> The Chronos M5 copy adds 56 days.
- <sup>c</sup> WeatherBench hourly groups 14 stored variables. CMIP6 spans 1850–2010 in five-year steps, ERA5 spans 1989–2018 annually, and LargeST spans 2017–2021.
- <sup>d</sup> We removed the same 137 Alabama solar series at both resolutions and retained 5,029 series per resolution.
- <sup>e</sup> The training corpus includes Chronos monthly tourism, which shares some history with GIFT-Eval M4 monthly. The shared intervals verified in the report fall outside the forecast targets.
- <sup>f</sup> Spanish energy and weather and Brazilian cities temperature come from the Chronos companion collection.
- <sup>g</sup> Australian electricity and ElecDemand both map to C/`monash_australian_electricity`.
- <sup>h</sup> Weather maps to C/`monash_weather` at daily frequency and P/`oikolab_weather` at hourly frequency.

</details>

**FEV** treats exposure to any part of a benchmark dataset at the same sampling frequency as overlap, including histories truncated before the forecast target. Versions resampled to other frequencies remain eligible. This backbone trained for 100 additional epochs on synthetic windows and eligible real sources. The audit lists 2,980 retained source or member links. Its zero-shot claim applies to FEV-Bench.

<details>
<summary>View the FEV-Bench source table and notes</summary>

GIFT-Eval-Pretrain (P) contributes 138 retained links, Chronos pretrain (C) contributes 48, the Chronos companion collection (X) contributes two, and BOOM contributes 2,792. Several links can refer to one dataset at different frequencies, years, or variables. The backbone sampled eligible subsets of this inventory.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="https://huggingface.co/Tafsut-FM/tafsut-fev/resolve/6d81bc2bab26d8d16fc144228848e5546b3a3119/assets/fev-training-data-still.svg" width="760" height="2650">
  <img src="https://huggingface.co/Tafsut-FM/tafsut-fev/resolve/6d81bc2bab26d8d16fc144228848e5546b3a3119/assets/fev-training-data.svg" loading="lazy" decoding="async" alt="Full FEV training inventory grouped by source, with retained datasets, replacement copies, repairs and exclusions." width="760" height="2650">
</picture>

| Source | Decision | Datasets or members |
| --- | --- | --- |
| GIFT-Eval-Pretrain (P) | Retained | Beijing Subway, HZMETRO, LOS_LOOP, PEMS03, PEMS04, PEMS07, PEMS08, PEMS-BAY, Q-Traffic, SHMETRO, Alibaba 2018, Australian elec., Azure VM 2017, BDG-2 bear, BDG-2 fox, BDG-2 panther, BDG-2 rat, Beijing air quality, Bitcoin, Borealis, Borg 2011, Buildings900K, Bull, CDC ILINet, CDC NREVSS, China air quality, CIF 2016 (12), CIF 2016 (6), CMIP6 (1850–2010), Cockatoo, COVID energy, COVID mobility, ElecDemand, ELF, ERA5 (1989–2018), Extended web traffic, Favorita sales, GoDaddy, Hog, IDEAL, Web traffic weekly, LargeST (2017–21), LCL, M1 monthly, M1 quarterly, M1 yearly, M3 monthly, M3 other, M3 quarterly, M3 yearly, NN5 daily, NN5 weekly, Oikolab<sup>a</sup>, PDB, Project Tycho, Residential load, Residential PV, Rideshare, Sceaux, SMART, Solar power, Spain, Subseasonal temp., Subseasonal precip., Sunspots, Tourism monthly, Tourism quarterly, Tourism yearly, Mixed weekly traffic, Vehicle trips, Wiki-Rolling, Wind Farms (1-min), Wind power |
| GIFT-Eval-Pretrain (P) | Use C | London meters, Pedestrian, Taxi 30-min, Traffic hourly, Uber daily, Uber hourly |
| GIFT-Eval-Pretrain (P) | Use C/P<sup>a</sup> | Weather |
| Chronos pretrain (C) | Retained | Dominick, Electricity 15-min, Exchange rate, M4 (D/H/M/Q/W/Y), Mexico city bikes, Car parts, COVID deaths<sup>b</sup>, Electricity hourly, Electricity weekly, KDD Cup 2018, London meters, Pedestrian, Rideshare, Temperature/rain, Traffic hourly, Weather daily, Solar original<sup>d</sup>, Solar hourly<sup>d</sup>, Taxi hourly, Taxi 30-min, Uber daily, Uber hourly, USHCN daily, WeatherBench daily, WeatherBench hourly<sup>e</sup>, WeatherBench weekly, Wiki daily 100K, Wind Farms daily, Wind Farms hourly |
| Chronos pretrain (C) | Use P | Australian elec., M1 monthly, M1 quarterly, M1 yearly, M3 monthly, M3 quarterly, M3 yearly, NN5 weekly, Tourism monthly, Tourism quarterly, Tourism yearly, NN5 daily |
| Chronos pretrain (C) | Use P(6/12) | CIF 2016 |
| Chronos pretrain (C) | Timestamps repaired | Saugeen<sup>c</sup> |
| Chronos pretrain (C) | Use C: original | Solar hourly safe, Solar safe |
| Chronos companion (X) | Retained | Brazilian city temp., Spanish energy/weather |
| BOOM | Retained | All remaining BOOM members |
| BOOM | Excluded | 1062 / 5T, 1209 / 5T, 1225 / T, 1230 / 5T, 1282 / T, 1487 / 5T, 1631 / 30T, 1676 / 30T, 1855 / H, 1975 / H, 2187 / H, 285 / T, 619 / T, 772 / T, 963 / T |
| Other exclusions | Excluded | ERCOT (C), M5 (C/P), Hospital (C), FRED-MD (C/P), Favorita transactions (P), GEFCom 2012 (P), GEFCom 2014 (P), GEFCom 2017 (P), KDD2022 (P), ETTh (X), ETTm (X) |

**Inventory notes**

- <sup>a</sup> P/weather uses C/monash_weather for daily data and one P/oikolab_weather copy for hourly data.
- <sup>b</sup> All 266 original COVID-death series were retained, including T000256.
- <sup>c</sup> Saugeen retains its 23,741 target values. Daily timestamps were restored for 1915–1979 and the T1 column was renamed target.
- <sup>d</sup> The original subdaily solar copies were retained. The alternate filtered copies were omitted.
- <sup>e</sup> Hourly WeatherBench groups 14 variables. CMIP6 years advance in five-year steps, ERA5 and LargeST annually. D, H, M, Q, W and Y denote daily, hourly, monthly, quarterly, weekly and yearly frequencies. BOOM T, 5T and 30T denote one, five and thirty minutes.

</details>

**Synth** uses generated targets throughout backbone and quantile-head training. The final generator mixture has 24 components. Nineteen composed processes have a combined weight of 95%, and five canonical processes share the remaining 5%. The mixture changed over the training curriculum. [Time-series generator](https://github.com/Tafsut-FM/tafsut-timeseries-generator)

<details>
<summary>View all 24 synthetic processes and their sampling weights</summary>

The weights below describe the final default generator mixture.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="https://huggingface.co/Tafsut-FM/tafsut-synth/resolve/ffe903e4e59d430e47665f0f529482e56a95bb67/assets/synth-training-data-still.svg" width="760" height="576">
  <img src="https://huggingface.co/Tafsut-FM/tafsut-synth/resolve/ffe903e4e59d430e47665f0f529482e56a95bb67/assets/synth-training-data.svg" loading="lazy" decoding="async" alt="All 24 components of the default synthetic generator mixture, with their weights. Nineteen composed processes account for 95% and five canonical processes account for 5%." width="760" height="576">
</picture>

| Process in the default mixture | Sampling weight |
| --- | ---: |
| Regular recurrence | 38.25% |
| Intermittent count | 15% |
| Regular recurrence hard zero exact | 4.725% |
| Lagged driver response | 3% |
| Long memory | 3% |
| Stable latent grammar | 3% |
| Stationary ARMA/SAR | 3% |
| Stochastic volatility | 3% |
| Trend state space | 3% |
| Trend structure | 2.2% |
| Regular recurrence hard zero measured | 2.025% |
| Hard zero periodic shape | 2% |
| Low duty active window | 2% |
| Near context cycle | 2% |
| Observation robust structure | 2% |
| Regime impulse structure | 2% |
| Periodic pulse | 2% |
| AM envelope core | 1.8% |
| Phase elastic FM core | 1.6% |
| Near context hard zero | 1.4% |
| Cumulative counter | 1% |
| Bounded stock | 0.8% |
| Threshold hysteresis | 0.7% |
| Refractory renewal | 0.5% |

</details>

**Adapter** identifies the refinement model. It was pretrained for 250,000 updates on generated target–covariate trajectories with the synthetic backbone frozen. The FEV three-anchor adapter then trained on the FEV source corpus with synthetic relationship drivers. A further 3,000 updates trained the extended head to fill the six intermediate deciles.

## Benchmark performance

**GIFT-Eval** covers 97 tasks and 371,330 forecast windows. Normalized MASE scores the median, and normalized CRPS scores the deciles. The scores are geometric means of task error ratios relative to Seasonal Naive. Lower is better, and 1.0 matches the baseline.

| Target-only checkpoint | Normalized MASE ↓ | Normalized CRPS ↓ |
| --- | ---: | ---: |
| Tafsut-GIFT | 0.6690 | 0.4607 |
| Tafsut-Synth | 0.7104 | 0.4913 |

<details>
<summary>GIFT-Eval model rankings and synthetic-only comparison</summary>

<picture>
  <source media="(prefers-reduced-motion: reduce) and (max-width: 1279px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-gift/resolve/2a5fb546a8145b260145c7359e38ae1e84ca45d0/assets/gift-eval-results-compact-still.svg" width="800" height="2966">
  <source media="(prefers-reduced-motion: reduce)" srcset="https://huggingface.co/Tafsut-FM/tafsut-gift/resolve/2a5fb546a8145b260145c7359e38ae1e84ca45d0/assets/gift-eval-results-still.svg" width="1400" height="1764">
  <source media="(max-width: 1279px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-gift/resolve/2a5fb546a8145b260145c7359e38ae1e84ca45d0/assets/gift-eval-results-compact.svg" width="800" height="2966">
  <img src="https://huggingface.co/Tafsut-FM/tafsut-gift/resolve/2a5fb546a8145b260145c7359e38ae1e84ca45d0/assets/gift-eval-results.svg" loading="lazy" decoding="async" alt="GIFT-Eval scores for 28 open-weight zero-shot releases, with Tafsut-Synth shown for reference. Tafsut-GIFT ranks fourth by normalized MASE and fifth by normalized CRPS." width="1400" height="1764">
</picture>

Tafsut-GIFT ranks fourth by MASE and fifth by CRPS among the 28 open-weight zero-shot releases in the report comparison. The synthetic-only figure below uses interpolated deciles for its 32K result (0.4982 CRPS). The table above uses the released nine-decile head (0.4913 CRPS).

<picture>
  <source media="(prefers-reduced-motion: reduce) and (max-width: 1279px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-synth/resolve/ffe903e4e59d430e47665f0f529482e56a95bb67/assets/synth-gift-results-compact-still.svg" width="800" height="662">
  <source media="(prefers-reduced-motion: reduce)" srcset="https://huggingface.co/Tafsut-FM/tafsut-synth/resolve/ffe903e4e59d430e47665f0f529482e56a95bb67/assets/synth-gift-results-still.svg" width="1252" height="420">
  <source media="(max-width: 1279px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-synth/resolve/ffe903e4e59d430e47665f0f529482e56a95bb67/assets/synth-gift-results-compact.svg" width="800" height="662">
  <img src="https://huggingface.co/Tafsut-FM/tafsut-synth/resolve/ffe903e4e59d430e47665f0f529482e56a95bb67/assets/synth-gift-results.svg" loading="lazy" decoding="async" alt="Synthetic-only models on GIFT-Eval. At 32K, Tafsut-Synth scores 0.7104 MASE and 0.4982 interpolated CRPS." width="1252" height="420">
</picture>

</details>

**FEV-Bench** covers 100 tasks and 235,039 forecast windows. The published Tafsut-FEV system used the backbone alone on 58 tasks and added the adapter on the 42 tasks with dynamic covariates. It achieved **36.43% MASE skill** and **47.77% scaled quantile loss (SQL) skill** relative to Seasonal Naive. Higher skill is better. The target-only Tafsut-Synth checkpoint had error ratios of **0.6922 MASE** and **0.5717 SQL**, where lower is better.

<details>
<summary>FEV-Bench system rankings and synthetic-only comparison</summary>

<picture>
  <source media="(prefers-reduced-motion: reduce) and (max-width: 1279px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-fev/resolve/6d81bc2bab26d8d16fc144228848e5546b3a3119/assets/fev-bench-results-compact-still.svg" width="800" height="2582">
  <source media="(prefers-reduced-motion: reduce)" srcset="https://huggingface.co/Tafsut-FM/tafsut-fev/resolve/6d81bc2bab26d8d16fc144228848e5546b3a3119/assets/fev-bench-results-still.svg" width="1516" height="1540">
  <source media="(max-width: 1279px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-fev/resolve/6d81bc2bab26d8d16fc144228848e5546b3a3119/assets/fev-bench-results-compact.svg" width="800" height="2582">
  <img src="https://huggingface.co/Tafsut-FM/tafsut-fev/resolve/6d81bc2bab26d8d16fc144228848e5546b3a3119/assets/fev-bench-results.svg" loading="lazy" decoding="async" alt="FEV-Bench comparison of 24 open-weight releases and a synthetic reference. Tafsut-FEV ranks eighth for both MASE and SQL skill." width="1516" height="1540">
</picture>

<picture>
  <source media="(prefers-reduced-motion: reduce) and (max-width: 1279px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-synth/resolve/ffe903e4e59d430e47665f0f529482e56a95bb67/assets/synth-fev-results-compact-still.svg" width="800" height="662">
  <source media="(prefers-reduced-motion: reduce)" srcset="https://huggingface.co/Tafsut-FM/tafsut-synth/resolve/ffe903e4e59d430e47665f0f529482e56a95bb67/assets/synth-fev-results-still.svg" width="1252" height="420">
  <source media="(max-width: 1279px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-synth/resolve/ffe903e4e59d430e47665f0f529482e56a95bb67/assets/synth-fev-results-compact.svg" width="800" height="662">
  <img src="https://huggingface.co/Tafsut-FM/tafsut-synth/resolve/ffe903e4e59d430e47665f0f529482e56a95bb67/assets/synth-fev-results.svg" loading="lazy" decoding="async" alt="Synthetic-only comparison on FEV-Bench. At 32K, Tafsut-Synth scores 0.6922 MASE and 0.5717 SQL." width="1252" height="420">
</picture>

</details>

**What the covariates contributed.** Adding the adapter to the same Tafsut-FEV backbone reduced geometric mean MASE by **11.2%** on 30 tasks with known future inputs and **1.1%** on 12 past-only tasks. Individual tasks can improve or worsen.

<details>
<summary>MASE on all 42 covariate tasks</summary>

Each row compares the FEV backbone alone and paired with the adapter on the same forecast windows.

<picture>
  <source media="(prefers-reduced-motion: reduce) and (max-width: 1279px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-adapter/resolve/cd735971bfeb866f760bd61531306e7f4cd6b956/assets/adapter-effect-compact-still.svg" width="800" height="374">
  <source media="(prefers-reduced-motion: reduce)" srcset="https://huggingface.co/Tafsut-FM/tafsut-adapter/resolve/cd735971bfeb866f760bd61531306e7f4cd6b956/assets/adapter-effect-still.svg" width="1252" height="252">
  <source media="(max-width: 1279px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-adapter/resolve/cd735971bfeb866f760bd61531306e7f4cd6b956/assets/adapter-effect-compact.svg" width="800" height="374">
  <img src="https://huggingface.co/Tafsut-FM/tafsut-adapter/resolve/cd735971bfeb866f760bd61531306e7f4cd6b956/assets/adapter-effect.svg" loading="lazy" decoding="async" alt="Mean MASE without and with the adapter for the 30 known-future and 12 past-only FEV-Bench tasks." width="1252" height="252">
</picture>

| Covariate availability | FEV-Bench task | Backbone MASE | Adapter MASE |
| --- | --- | ---: | ---: |
| Known future | `rossmann_1W` | 0.6825 | 0.3302 |
| Known future | `epf_de` | 1.1135 | 0.6356 |
| Known future | `proenfo_gfc17` | 0.9972 | 0.6196 |
| Known future | `epf_np` | 1.2765 | 0.8575 |
| Known future | `proenfo_gfc14` | 0.6762 | 0.4612 |
| Known future | `rossmann_1D` | 0.5497 | 0.4045 |
| Known future | `rohlik_sales_1W` | 1.6892 | 1.4183 |
| Known future | `rohlik_sales_1D` | 1.3094 | 1.1179 |
| Known future | `epf_fr` | 0.5059 | 0.4388 |
| Known future | `proenfo_gfc12` | 0.9888 | 0.8595 |
| Known future | `solar_with_weather_1H` | 1.1007 | 1.0139 |
| Known future | `favorita_stores_1M` | 2.2017 | 2.0323 |
| Known future | `epf_be` | 0.6704 | 0.6365 |
| Known future | `entsoe_1H` | 0.4649 | 0.4489 |
| Known future | `uci_air_quality_1H` | 1.1017 | 1.0769 |
| Known future | `favorita_stores_1D` | 1.1585 | 1.1390 |
| Known future | `solar_with_weather_15T` | 0.9830 | 0.9722 |
| Known future | `m5_1M` | 1.1533 | 1.1483 |
| Known future | `uci_air_quality_1D` | 1.3724 | 1.3698 |
| Known future | `m5_1D` | 0.8714 | 0.8714 |
| Known future | `m5_1W` | 1.1319 | 1.1338 |
| Known future | `epf_pjm` | 0.4495 | 0.4515 |
| Known future | `favorita_stores_1W` | 2.2399 | 2.2496 |
| Known future | `walmart` | 0.8321 | 0.8398 |
| Known future | `entsoe_15T` | 0.6812 | 0.6876 |
| Known future | `favorita_transactions_1D` | 1.1015 | 1.1153 |
| Known future | `hermes` | 0.7868 | 0.8017 |
| Known future | `rohlik_orders_1D` | 1.1944 | 1.2230 |
| Known future | `entsoe_30T` | 0.6109 | 0.6279 |
| Known future | `rohlik_orders_1W` | 1.5295 | 1.7115 |
| Past only | `kdd_cup_2022_10T` | 0.5498 | 0.5085 |
| Past only | `kdd_cup_2022_30T` | 0.5921 | 0.5562 |
| Past only | `favorita_transactions_1M` | 1.2954 | 1.2582 |
| Past only | `fred_md_2025/cee` | 4.2503 | 4.1474 |
| Past only | `uk_covid_nation_1W/new` | 5.0558 | 4.9825 |
| Past only | `uk_covid_nation_1D/new` | 2.3949 | 2.3774 |
| Past only | `fred_qd_2025/cee` | 2.2220 | 2.2244 |
| Past only | `uk_covid_nation_1D/cumulative` | 7.6343 | 7.6596 |
| Past only | `kdd_cup_2022_1D` | 0.9034 | 0.9070 |
| Past only | `uk_covid_nation_1W/cumulative` | 2.6935 | 2.7506 |
| Past only | `gvar` | 0.6859 | 0.7008 |
| Past only | `favorita_transactions_1W` | 1.5224 | 1.5688 |

</details>

Across seven external forecasters on the 42 covariate tasks, the same frozen adapter reduced MASE by **6.1–10.3%** and three-quantile SQL by **6.6–9.9%** when supplied with covariates, relative to the same adapter with those covariates masked. This transfer comparison scores q0.1, q0.5, and q0.9. The full FEV system score above uses nine deciles.

<details>
<summary>Exact transfer scores for all four forecast settings</summary>

**MASE across external backbones**

<picture>
  <source media="(prefers-reduced-motion: reduce) and (max-width: 1279px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-adapter/resolve/cd735971bfeb866f760bd61531306e7f4cd6b956/assets/adapter-transfer-mase-compact-still.svg" width="800" height="854">
  <source media="(prefers-reduced-motion: reduce)" srcset="https://huggingface.co/Tafsut-FM/tafsut-adapter/resolve/cd735971bfeb866f760bd61531306e7f4cd6b956/assets/adapter-transfer-mase-still.svg" width="1252" height="532">
  <source media="(max-width: 1279px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-adapter/resolve/cd735971bfeb866f760bd61531306e7f4cd6b956/assets/adapter-transfer-mase-compact.svg" width="800" height="854">
  <img src="https://huggingface.co/Tafsut-FM/tafsut-adapter/resolve/cd735971bfeb866f760bd61531306e7f4cd6b956/assets/adapter-transfer-mase.svg" loading="lazy" decoding="async" alt="Masked and available-covariate MASE scores using the same frozen adapter on seven external backbones." width="1252" height="532">
</picture>

**Three-quantile SQL across external backbones**

<picture>
  <source media="(prefers-reduced-motion: reduce) and (max-width: 1279px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-adapter/resolve/cd735971bfeb866f760bd61531306e7f4cd6b956/assets/adapter-transfer-sql-compact-still.svg" width="800" height="854">
  <source media="(prefers-reduced-motion: reduce)" srcset="https://huggingface.co/Tafsut-FM/tafsut-adapter/resolve/cd735971bfeb866f760bd61531306e7f4cd6b956/assets/adapter-transfer-sql-still.svg" width="1252" height="532">
  <source media="(max-width: 1279px)" srcset="https://huggingface.co/Tafsut-FM/tafsut-adapter/resolve/cd735971bfeb866f760bd61531306e7f4cd6b956/assets/adapter-transfer-sql-compact.svg" width="800" height="854">
  <img src="https://huggingface.co/Tafsut-FM/tafsut-adapter/resolve/cd735971bfeb866f760bd61531306e7f4cd6b956/assets/adapter-transfer-sql.svg" loading="lazy" decoding="async" alt="Masked and available-covariate three-quantile SQL scores for the same seven backbones." width="1252" height="532">
</picture>

**MASE**

| Backbone | Univariate | Masked covariates | Native covariates | Tafsut-Adapter |
| --- | ---: | ---: | ---: | ---: |
| TiRex-2 | 1.1826 | 1.1889 | 1.0876 | 1.0766 |
| Chronos-2 | 1.2066 | 1.1978 | 1.0698 | 1.0911 |
| t0-beta | 1.1867 | 1.1914 | 1.0628 | 1.0784 |
| Toto 2.0 313M | 1.2523 | 1.2494 | 1.2139 | 1.1208 |
| TiRex | 1.2157 | 1.2159 | — | 1.1013 |
| TimesFM 2.5 | 1.0255 | 1.0299 | — | 0.9666 |
| Granite PatchTST-FM-r2 | 1.1988 | 1.2024 | — | 1.0891 |

**Three-quantile SQL**

| Backbone | Univariate | Masked covariates | Native covariates | Tafsut-Adapter |
| --- | ---: | ---: | ---: | ---: |
| TiRex-2 | 0.8046 | 0.8071 | 0.7416 | 0.7317 |
| Chronos-2 | 0.8109 | 0.8049 | 0.7221 | 0.7322 |
| t0-beta | 0.8004 | 0.7996 | 0.7176 | 0.7279 |
| Toto 2.0 313M | 0.8722 | 0.8384 | 0.8234 | 0.7553 |
| TiRex | 0.8314 | 0.8269 | — | 0.7488 |
| TimesFM 2.5 | 0.7093 | 0.7089 | — | 0.6622 |
| Granite PatchTST-FM-r2 | 0.8111 | 0.8102 | — | 0.7367 |

</details>

## API and command line

`TafsutModel.from_pretrained` and `TafsutAdapter.from_pretrained` accept a Hub model ID or a local directory, a device such as `"cpu"` or `"cuda"`, and options including `revision`, `cache_dir`, and `local_files_only`. Supply raw target values. The returned deciles describe uncertainty at individual forecast steps, and their coverage can vary with dataset and horizon.

Run a target-only forecast from the terminal with the synthetic checkpoint. The command prints JSON.

```bash
tafsut-forecast --model Tafsut-FM/tafsut-synth --context 19,21,20,nan,24,23 --horizon 8 --device cpu
```

Use `--context-file` for a JSON or NumPy array. For covariate inference, pass `--adapter`, `--past-covariates`, and any known `--future-covariates`. For plotting, install `tafsut[visualization]==0.2.0` and add `--plot-output forecast.png`. The optional `--target-file` overlays observed future values.

## License

The inference package and all four checkpoints are released under the [MIT license](LICENSE).
