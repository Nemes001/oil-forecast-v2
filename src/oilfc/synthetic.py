"""Synthetic prices for tests and offline demos (no network needed).

``ar_coef=0`` is a pure random walk: an honest harness must find NO edge.
``ar_coef>0`` plants real predictability: an honest harness must detect it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_prices(
    n_days: int = 6500,
    seed: int = 0,
    ar_coef: float = 0.0,
    start: str = "2000-01-03",
    vol_levels: tuple[float, float] = (0.015, 0.035),
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n_days)

    state, vol = 0, np.empty(n_days)
    for t in range(n_days):
        if rng.random() < (0.01 if state == 0 else 0.04):
            state = 1 - state
        vol[t] = vol_levels[state]
    eps = rng.standard_normal(n_days) * vol

    r = np.zeros(n_days)
    for t in range(1, n_days):
        r[t] = ar_coef * r[t - 1] + eps[t]
    wti = 30.0 * np.exp(np.cumsum(r))

    spread = np.zeros(n_days)
    for t in range(1, n_days):
        spread[t] = 0.98 * spread[t - 1] + 0.003 * rng.standard_normal()
    brent = wti * np.exp(0.05 + spread)

    dxy = 90.0 * np.exp(np.cumsum(-0.2 * r + 0.004 * rng.standard_normal(n_days)))
    spx = 1200.0 * np.exp(np.cumsum(0.3 * r + 0.01 * rng.standard_normal(n_days)))
    ovx = np.clip(20 + 800 * vol + 2 * rng.standard_normal(n_days), 5, None)
    natgas = 3.0 * np.exp(np.cumsum(0.02 * rng.standard_normal(n_days)))

    return pd.DataFrame(
        {"wti": wti, "brent": brent, "dxy": dxy, "ovx": ovx, "spx": spx, "natgas": natgas},
        index=idx,
    )
