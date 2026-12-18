"""Walk-forward (expanding or rolling window) backtest.

Leakage rules enforced here
---------------------------
1. A model is re-created and fit on rows strictly before the test block (minus ``gap``).
2. ``predict`` receives features only, never the target.
3. Any scaler lives *inside* the model, so it is fit on the training rows of each fold only.
4. For a horizon-h target, set ``gap = h - 1`` so overlapping labels cannot leak.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from oilfc.features import TARGET, feature_columns
from oilfc.models.base import BaseModel


@dataclass(frozen=True)
class WalkForwardConfig:
    initial_train_size: int = 1260  # ~5 trading years
    refit_every: int = 21  # ~1 trading month
    train_window: int | None = None  # None = expanding window
    gap: int = 0  # purge gap (horizon - 1)


def walk_forward(
    dataset: pd.DataFrame,
    model_factory: Callable[[], BaseModel],
    cfg: WalkForwardConfig = WalkForwardConfig(),
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Return out-of-sample predictions with columns y_true, y_pred, price, fold."""
    cols = feature_cols or feature_columns(dataset)
    X, y = dataset[cols], dataset[TARGET]
    n = len(dataset)
    first_test = cfg.initial_train_size + cfg.gap
    if first_test >= n:
        raise ValueError(f"dataset ({n} rows) too short for initial_train_size + gap")

    preds = np.full(n, np.nan)
    folds = np.full(n, -1, dtype=int)
    i, fold = first_test, 0
    while i < n:
        train_end = i - cfg.gap
        train_start = 0 if cfg.train_window is None else max(0, train_end - cfg.train_window)
        j = min(i + cfg.refit_every, n)
        if X.index[train_end - 1] >= X.index[i]:
            raise AssertionError("train/test overlap detected")  # defensive; should never fire
        model = model_factory()
        model.fit(X.iloc[train_start:train_end], y.iloc[train_start:train_end])
        preds[i:j] = np.asarray(model.predict(X.iloc[i:j]), dtype=float)
        folds[i:j] = fold
        i, fold = j, fold + 1

    out = pd.DataFrame(
        {"y_true": y, "y_pred": preds, "price": dataset["price"], "fold": folds},
        index=dataset.index,
    )
    return out.iloc[first_test:]
