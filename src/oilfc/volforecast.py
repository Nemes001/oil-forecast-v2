"""Volatility forecasting: dataset construction and evaluation.

Target: y_t = log of realised volatility over the NEXT ``horizon`` days,
    y_t = 0.5 * log( mean(r_{t+1}^2 ... r_{t+h}^2) ).
Unlike return direction, volatility clusters and is genuinely forecastable. Labels overlap
for horizon > 1, so run the walk-forward with ``gap = horizon - 1``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from oilfc import metrics as M
from oilfc.features import TARGET, make_features

_EWMA_LAMBDAS = {"ewma_vol94": 0.94, "ewma_vol97": 0.97}


def _select_assets(prices: pd.DataFrame, assets: list[str] | None) -> pd.DataFrame:
    if assets is None:
        return prices
    keep = ["wti"] + [a for a in assets if a != "wti"]
    missing = set(keep) - set(prices.columns)
    if missing:
        raise ValueError(f"assets not in prices: {sorted(missing)}")
    return prices[keep]


def _vol_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Backward-looking volatility features (base features + EWMA vols) for every row."""
    ds = make_features(prices)
    wti = prices["wti"].where(prices["wti"] > 0)
    r1 = np.log(wti).diff()
    for name, lam in _EWMA_LAMBDAS.items():
        ds[name] = np.sqrt((r1**2).ewm(alpha=1 - lam, adjust=False, min_periods=20).mean())
    return ds


def build_vol_dataset(
    prices: pd.DataFrame, horizon: int = 5, assets: list[str] | None = None
) -> pd.DataFrame:
    """Features + 'price' + 'y' (log forward realised vol). Rows with NaN are dropped."""
    prices = _select_assets(prices, assets)
    ds = _vol_features(prices)
    wti = prices["wti"].where(prices["wti"] > 0)
    r1 = np.log(wti).diff()
    forward_var = (r1**2).rolling(horizon).mean().shift(-horizon)  # mean r^2 over t+1..t+h
    ds["price"] = wti
    ds[TARGET] = 0.5 * np.log(np.maximum(forward_var, 1e-12))
    return ds.replace([np.inf, -np.inf], np.nan).dropna()


def latest_features(prices: pd.DataFrame, assets: list[str] | None = None) -> pd.DataFrame:
    """Feature row for the most recent day (no target needed) -- for live inference."""
    feats = _vol_features(_select_assets(prices, assets)).replace([np.inf, -np.inf], np.nan)
    last = feats.dropna().tail(1)
    if last.empty or last.index[-1] != feats.index[-1]:
        raise ValueError("latest row has missing features; refresh or extend the price data")
    return last


def qlike(actual_var: np.ndarray, pred_var: np.ndarray) -> float:
    """QLIKE loss (robust volatility loss; lower is better)."""
    ratio = actual_var / pred_var
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def evaluate_vol(
    results: dict[str, pd.DataFrame], benchmark: str = "vol_hist21", horizon: int = 5
) -> pd.DataFrame:
    """Score volatility forecasts (log scale) against a benchmark.

    ``mz_r2`` is the squared correlation between forecast and outcome (information content,
    ignoring bias); ``r2_oos_vs_bench`` and the DM test measure improvement over the benchmark.
    """
    if benchmark not in results:
        raise KeyError(f"benchmark '{benchmark}' missing from results")
    b = results[benchmark]["y_pred"].to_numpy()

    rows = []
    for name, res in results.items():
        y, p = res["y_true"].to_numpy(), res["y_pred"].to_numpy()
        dm_stat, dm_p = (
            (float("nan"), float("nan"))
            if name == benchmark
            else M.diebold_mariano(y, p, b, h=horizon)
        )
        rows.append(
            {
                "model": name,
                "n_test": len(res),
                "rmse_logvol": M.rmse(y, p),
                "rel_rmse_vs_bench": M.rmse(y, p) / M.rmse(y, b),
                "r2_oos_vs_bench": M.r2_oos(y, p, b),
                "mz_r2": float(np.corrcoef(y, p)[0, 1] ** 2),
                "qlike": qlike(np.exp(2 * y), np.exp(2 * p)),
                "dm_stat": dm_stat,
                "dm_pvalue": dm_p,
            }
        )
    table = pd.DataFrame(rows).set_index("model")
    table["n_test"] = table["n_test"].astype("Int64")
    return table
