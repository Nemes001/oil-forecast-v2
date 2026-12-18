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

## Results

Walk-forward backtest on WTI (`CL=F`), 2000-2026, 5,277 out-of-sample days, 2 bps trading cost.
Run with `python scripts/run_backtest.py --assets wti`.

| model | rel_mae_vs_naive | r2_oos_vs_naive | dm_pvalue | dir_acc | sharpe | total_return |
|---|---|---|---|---|---|---|
| naive | 1.0000 | 0.0000 | | | | 0.00 |
| hist_mean | 0.9996 | -0.0003 | 0.2441 | 0.5222 | -0.1267 | -0.67 |
| last_return | 1.4393 | -1.0541 | 0.0000 | 0.4875 | -0.3617 | -0.96 |
| ridge | 1.0036 | -0.0131 | 0.0521 | 0.5034 | -0.2084 | -0.84 |
| buy_and_hold | | | | | 0.0697 | 0.83 |

**Finding:** no model beats the naive "tomorrow = today" forecast on price-only WTI
features, and none of the long/short strategies are profitable after costs. This is a
common result for daily oil returns. Next steps target volatility and prediction
intervals, where predictability is real.
