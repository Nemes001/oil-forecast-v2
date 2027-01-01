# oilfc — honest walk-forward crude oil forecasting

A forecasting harness for WTI crude oil built around one question: **does a model beat
"tomorrow = today" out-of-sample, and by how much?** Fancy models plug into the same harness
and are judged by the same leak-free rules.

> Status: week 1 of 4 — data pipeline, leak-free features, walk-forward backtest, baselines,
> tests, CI. Gradient boosting, deep models, foundation models, API, and dashboard come next.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                                              # 15 tests, ~5s

python scripts/run_backtest.py                         # real data: WTI + Brent, DXY, OVX, S&P, nat gas
python scripts/run_backtest.py --assets wti            # WTI only -> full history back to 2000
python scripts/run_backtest.py --synthetic             # offline demo, pure random walk
python scripts/run_backtest.py --synthetic --synthetic-ar 0.2   # offline demo, planted signal
```

Outputs go to `reports/`: `metrics.csv`, `metrics.md`, per-model `predictions_*.csv`, `report.png`.

## Design decisions (and why)

| Decision | Reason |
|---|---|
| Predict next-day **log return**, not price | A persistence forecast already scores R² ≈ 0.99 on price *levels*, so level R² is meaningless as evidence. |
| **Walk-forward** with periodic refit | One random train/test split leaks regime information and flatters models. |
| Scaler lives **inside** the model | It is fit on each fold's training rows only. Fitting a scaler on the full dataset is a classic leak. |
| `gap = horizon - 1` purge | Overlapping multi-day labels would otherwise leak across the train/test boundary. |
| Non-positive prices → NaN | WTI settled at -$37.63 on 2020-04-20; log returns are undefined there. Rolling windows use `min_periods` so one bad day doesn't erase months. |
| Features use data ≤ day t only | Enforced by a test that recomputes features on truncated history and compares. |
| Cached downloads + fallback | If yfinance rate-limits a refresh, the last good cache is used instead of crashing. |

## Metrics

| Metric | Meaning |
|---|---|
| `rel_mae_vs_naive` | MAE(model) / MAE(naive). Below 1 beats naive. |
| `r2_oos_vs_naive` | Out-of-sample R² vs the zero-return benchmark. Positive beats naive. |
| `dm_stat`, `dm_pvalue` | Diebold-Mariano test (HLN-corrected). **Negative stat** = model has lower squared error; p is two-sided. |
| `dir_acc` | Share of days the sign was right (days with a zero prediction ignored). |
| `price_mae_usd` | Next-day error in dollars, comparable to quoted "MAE $X" claims. |
| `sharpe`, `total_return`, `max_drawdown`, `trades` | Long/short signal net of transaction costs, vs `buy_and_hold`. |

Read accuracy and trading columns together: a model can lose on squared error yet make money
because its direction is right but its size is wrong (visible in the synthetic demo).

## Sanity checks built into the test suite

* On a pure random walk the harness must find **no** edge (a fancy model should not look good by luck).
* With a planted AR(1) signal the harness must **detect** it (positive R² vs naive, DM p < 0.01).
* No train/test overlap, no target in the features, purge gap honoured, rolling window capped.
* Features are causal (identical with and without future rows).

The synthetic demos are for verifying the harness, **not** results. The planted-signal equity curve
is absurdly large on purpose; real daily oil returns are nowhere near that predictable.

## Adding a model

```python
# src/oilfc/models/my_model.py
class MyModel(BaseModel):
    name = "my_model"
    def fit(self, X, y): ...           # X: feature DataFrame, y: future log return
    def predict(self, X): ...          # return np.ndarray of predicted returns
```

Register it in `src/oilfc/models/__init__.py`, then
`python scripts/run_backtest.py --models naive ridge my_model`.
Any scaler/imputer must be created inside the model so it only sees training rows.

## Roadmap

1. **Week 1 (this)** — data, features, backtest harness, baselines, tests, CI
2. Week 2 — LightGBM, one deep model (N-HiTS/PatchTST), one foundation model (Chronos/TimesFM), quantile outputs
3. Week 3 — FastAPI v2 with Pydantic schemas, MLflow tracking, model artifacts on the Hugging Face Hub
4. Week 4 — Streamlit dashboard with backtest page and prediction intervals, results write-up

## Results

All numbers are out-of-sample, from walk-forward backtests on daily WTI front-month futures
(`CL=F`) with an expanding window (5-year initial training, refit every 21 trading days). Scalers
are fit inside each training fold only. Every configuration I ran is reported, not just the best. Sections were run on different dates, so each states its own data cutoff.

### 1. Direction of daily returns: not predictable

WTI-only features, 2000-2026 (data through 2026-12-30), 5,285 out-of-sample days, 2 bps trading
cost. Run with `python scripts/run_backtest.py --assets wti --models naive hist_mean last_return ridge hgb`.

| model | rel. MAE vs naive | R² vs naive | DM p-value | directional acc. | Sharpe | total return |
|---|---|---|---|---|---|---|
| naive ("tomorrow = today") | 1.0000 | 0.0000 | | | | |
| hist_mean | 0.9996 | -0.0003 | 0.245 | 52.2% | -0.13 | -66.5% |
| last_return | 1.4391 | -1.0540 | 0.000 | 48.8% | -0.36 | -95.6% |
| ridge | 1.0036 | -0.0130 | 0.053 | 50.3% | -0.20 | -82.4% |
| gradient boosting (hgb) | 1.0086 | -0.0316 | 0.003 | 50.8% | -0.02 | -14.4% |
| buy and hold | | | | | 0.07 | +83.6% |

The naive forecast's next-day error is about $1.23 per barrel. No model beats it. Gradient
boosting is significantly *worse* than naive (p = 0.003): with this much noise, a more flexible
model mostly fits the noise. Its smaller loss as a trading strategy is not evidence of skill:
50.8% directional accuracy over about 5,300 days is close to a coin flip.

![Week 1 report](docs/week1_report.png)

### 2. Volatility: predictable, and mostly through OVX

Target: log of realised volatility over the next 5 trading days. Benchmark: trailing 21-day
volatility (`vol_hist21`). Cells show relative RMSE vs the benchmark (below 1 is better) with
out-of-sample R² in brackets.

| model | WTI features only (2000-2026) | + all assets (2007-2026) | + OVX only (2007-2026) |
|---|---|---|---|
| vol_mean (no conditioning) | 1.199 (-0.44) | 1.201 (-0.44) | 1.193 (-0.42) |
| ewma94 | 0.991 (0.02) | 0.997 (0.01) | 0.998 (0.00) |
| HAR | 0.947 (0.10) | 0.943 (0.11) | 0.943 (0.11) |
| HistGradientBoosting | 0.920 (0.15) | **0.878 (0.23)** | **0.878 (0.23)** |

*Volatility results use price data through 2026-12-18.*

Diebold-Mariano tests (squared error on log volatility) put HAR and the boosting model
significantly ahead of the benchmark (p ≤ 0.0001) in every configuration. EWMA is statistically
indistinguishable from it (p between 0.34 and 0.88).

* Volatility is forecastable: ignoring recent volatility entirely (`vol_mean`) is about 20% worse.
* Most of the signal is just recent volatility; HAR and boosting add a modest, significant edge.
* OVX (crude oil's implied-volatility index) appears to account for the extra gain: OVX alone
  matches all five extra assets, so Brent, the dollar, the S&P 500 and natural gas add essentially nothing.
  HAR, which cannot use OVX, barely moves between the two test windows (0.947 vs 0.943), which
  suggests the shorter window is not what drives the boosting improvement.
* QLIKE is approximate for models that predict log volatility, because exponentiating a log-scale
  forecast biases the variance forecast low, so QLIKE should not be used to rank HAR or boosting.

### 3. Prediction intervals (90% target)

Next-day return intervals centred on zero (the random-walk forecast from section 1) and scaled by
a volatility forecast; the multiplier comes from rolling conformal calibration on past realised
errors only. "Calm" and "turbulent" are the lowest and highest thirds of forecast volatility.

| configuration | coverage | calm | turbulent | mean width | interval score |
|---|---|---|---|---|---|
| WTI only: fixed width | 89.3% | 92.7% | 84.7% | 0.0752 | 0.1152 |
| WTI only: scaled by HAR | 89.9% | 88.1% | 91.7% | 0.0759 | 0.1038 |
| WTI only: scaled by boosting | 89.8% | 88.7% | 89.3% | 0.0741 | 0.1022 |
| 2007+, all assets: scaled by HAR | 90.1% | 87.5% | 92.6% | 0.0764 | 0.1048 |
| 2007+, OVX: fixed width | 89.6% | 93.4% | 82.4% | 0.0739 | 0.1155 |
| 2007+, OVX: scaled by boosting | 90.0% | 89.3% | 89.9% | 0.0737 | **0.1006** |

*Interval results use price data through 2026-12-18.*

A fixed-width band is too wide on calm days and too narrow on turbulent ones (roughly 82-85%
coverage when it matters most). The volatility-scaled band keeps coverage close to 90% in both
regimes at the same average width, for an interval score about 13% better.

Example output (`reports/<run>/latest_forecast.json`, OVX + boosting, as of 2026-12-18): last
close $80.32, 90% next-day price range $77.12 to $83.65. Different volatility models give daily
volatility estimates between about 2.1% and 2.5% for the same day, so treat the range as
approximate.

### 4. Limitations

* `CL=F` is a stitched futures series with jumps at contract rolls. The negative settlement on
  2020-04-20 has no log return, so that day is dropped, and the equity curves skip that stretch.
* The 5-day realised-volatility target uses only 5 close-to-close returns, so it is noisy and
  caps achievable R².
* The test windows differ between the "WTI only" (2000+) and "+ OVX" (2007+) runs because OVX
  starts in 2007. Compare each run against its own benchmark, not across runs.
* Boosting hyperparameters are fixed and conservative, not tuned; the three volatility
  configurations and two interval scalers above are every variant I tried.
* Conformal intervals cannot anticipate a sudden volatility spike; misses cluster right after
  regime changes.
* None of this is trading advice. The intervals describe uncertainty; they do not make direction
  predictable.

### Reproduce

```bash
python scripts/run_backtest.py --assets wti
python scripts/run_volatility.py --assets wti --out reports/vol_wti
python scripts/run_volatility.py --assets wti --sigma-model hgb_vol --out reports/vol_wti_hgb
python scripts/run_volatility.py --out reports/vol_all
python scripts/run_volatility.py --assets ovx --sigma-model hgb_vol --out reports/vol_ovx
```