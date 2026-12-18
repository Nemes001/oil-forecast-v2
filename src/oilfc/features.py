"""Feature engineering. Every feature at row t uses data up to and including day t only.

Target: y_t = log(P_{t+horizon} / P_t), the *future* log return. Predicting returns (not
price levels) avoids the trap where a "tomorrow = today" forecast already scores R^2 ~ 0.99.

Non-positive prices (WTI settled at -$37.63 on 2020-04-20) have no log, so they are set to
NaN. Rolling windows use min_periods so one NaN does not wipe out months of data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "y"
NON_FEATURE_COLUMNS = ("price", TARGET)


def _roll(series: pd.Series, window: int, fn: str) -> pd.Series:
    min_periods = max(2, (window * 2) // 3)
    return getattr(series.rolling(window, min_periods=min_periods), fn)()


def make_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Backward-looking features for every row (including the latest, for live inference)."""
    p = prices.where(prices > 0)
    logp = np.log(p)
    r1 = logp["wti"].diff()

    f = pd.DataFrame(index=prices.index)
    for k in range(1, 6):
        f[f"lag_{k}"] = r1.shift(k - 1)  # lag_1 = today's return, known at today's close
    for w in (5, 21, 63):
        f[f"mom_{w}"] = logp["wti"].diff(w)
        f[f"vol_{w}"] = _roll(r1, w, "std")
    f["vol_ratio"] = f["vol_5"] / f["vol_21"]
    f["gap_ma10"] = p["wti"] / _roll(p["wti"], 10, "mean") - 1
    f["gap_ma50"] = p["wti"] / _roll(p["wti"], 50, "mean") - 1

    for col in prices.columns:
        if col == "wti":
            continue
        f[f"{col}_ret_1"] = logp[col].diff()
        f[f"{col}_mom_5"] = logp[col].diff(5)
    if "brent" in prices.columns:
        f["brent_wti_spread"] = logp["brent"] - logp["wti"]
        f["spread_chg_5"] = f["brent_wti_spread"].diff(5)
    if "ovx" in prices.columns:
        f["ovx_level"] = logp["ovx"]

    dow = prices.index.day_of_week
    f["dow_sin"] = np.sin(2 * np.pi * dow / 5)
    f["dow_cos"] = np.cos(2 * np.pi * dow / 5)
    return f.replace([np.inf, -np.inf], np.nan)


def build_dataset(
    prices: pd.DataFrame,
    horizon: int = 1,
    assets: list[str] | None = None,
) -> pd.DataFrame:
    """Features + 'price' (WTI close at t) + 'y' (future log return). Rows with NaN are dropped.

    Note: an asset with a short history (e.g. OVX starts in 2007) shortens the whole dataset.
    Pass ``assets=["wti"]`` to keep the full history.
    """
    if assets is not None:
        keep = ["wti"] + [a for a in assets if a != "wti"]
        missing = set(keep) - set(prices.columns)
        if missing:
            raise ValueError(f"assets not in prices: {sorted(missing)}")
        prices = prices[keep]
    if "wti" not in prices.columns:
        raise ValueError("prices must contain a 'wti' column")

    ds = make_features(prices)
    wti = prices["wti"].where(prices["wti"] > 0)
    ds["price"] = wti
    ds[TARGET] = np.log(wti.shift(-horizon) / wti)
    return ds.replace([np.inf, -np.inf], np.nan).dropna()


def feature_columns(dataset: pd.DataFrame) -> list[str]:
    return [c for c in dataset.columns if c not in NON_FEATURE_COLUMNS]
