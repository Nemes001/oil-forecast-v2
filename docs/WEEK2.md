# Week 2: volatility forecasting and prediction intervals

Week 1 found that no model beats "tomorrow = today" for the *direction* of daily WTI returns.
Week 2 moves to what *is* forecastable: **how big the moves will be.**

| Question | Approach | Why it can work |
|---|---|---|
| Will oil go up or down tomorrow? | Week 1 models, now plus gradient boosting | Essentially unpredictable; boosters must beat naive or be reported as not doing so. |
| How volatile will the next 5 days be? | Volatility models (HAR, EWMA, boosting) | Volatility clusters: calm follows calm, turbulence follows turbulence. |
| What range will tomorrow's price fall in? | Volatility-scaled conformal intervals | Honest, distribution-free coverage that adapts to market conditions. |

## Run it

```bash
pip install -e ".[dev]"            # re-run once so new files are picked up
pip install lightgbm               # optional; needs a Python version with LightGBM wheels
python -m pytest -q                # 28 tests

python scripts/run_volatility.py --assets wti          # real data, full history
python scripts/run_volatility.py                       # real data, all assets (starts ~2007)
python scripts/run_volatility.py --synthetic           # offline demo
python scripts/run_volatility.py --vol-models vol_mean vol_hist21 ewma94 har hgb_vol lgbm_vol

python scripts/run_backtest.py --assets wti --models naive ridge hgb lgbm   # boosting on returns
```

Outputs in `reports/volatility/`: `metrics_volatility.md`, `metrics_intervals.md`,
`intervals_scaled.csv`, `volatility_forecast.png`, `intervals.png`, `latest_forecast.json`.

## What is new

| File | Purpose |
|---|---|
| `models/boosting.py` | `hgb` (scikit-learn, always available) and `lgbm` (LightGBM, optional), both heavily regularised |
| `models/volatility.py` | `vol_mean`, `vol_hist21`, `ewma94`, `har`, `hgb_vol`, `lgbm_vol` |
| `volforecast.py` | Volatility dataset (target = log forward realised vol), QLIKE, volatility scoring, `latest_features` |
| `intervals.py` | Rolling conformal intervals, interval score, coverage by volatility regime, `next_interval` |
| `scripts/run_volatility.py` | Walk-forward volatility models, intervals, and the latest next-day forecast |

## How to read the results

**Volatility table** (benchmark = trailing 21-day vol, `vol_hist21`):

* `rel_rmse_vs_bench` below 1 and `r2_oos_vs_bench` above 0 mean the model beats the benchmark.
* `dm_stat` negative with a small `dm_pvalue` means the improvement is statistically real.
* `mz_r2` is how much of the outcome's variation the forecast explains.
* `qlike` is a standard volatility loss; lower is better.

**Interval table** (target coverage = 1 - alpha):

* `coverage` should sit near the target. Check `cov_calm` and `cov_turbulent` too: a fixed-width
  band typically over-covers calm days and under-covers turbulent ones, while the
  volatility-scaled band stays near the target in both.
* `interval_score` penalises width and misses together; lower is better.

## How the intervals avoid look-ahead

The interval for day t uses only normalised errors from days whose outcome is already known at
the close of day t. A test changes day t's own outcome to an absurd value and verifies that day
t's interval does not move while later intervals do.

## Caveats

* **Synthetic demos check the harness, not the market.** In the synthetic data OVX is built from
  the true volatility regime, so boosting looks unrealistically good there. On real data OVX is
  genuine public implied volatility, which is legitimate information but will help far less.
* **The interval centre is 0%** (random-walk point forecast, per week 1), and it is scaled by the
  5-day volatility forecast. Conformal intervals cannot foresee a sudden volatility spike; misses
  cluster right after regime changes, as the plot shows.
* **`CL=F` is a stitched futures series** with jumps at contract rolls. Consider cross-checking
  against FRED spot WTI (`DCOILWTICO`) before drawing strong conclusions.
* **LightGBM** may not install on very new Python versions. `hgb` gives the same kind of model
  with scikit-learn only.
