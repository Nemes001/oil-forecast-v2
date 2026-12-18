"""Baselines every fancier model must beat."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oilfc.models.base import BaseModel


class ZeroReturn(BaseModel):
    """Naive / persistence: tomorrow's price = today's price (predicted return = 0)."""

    name = "naive"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> ZeroReturn:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(X))


class HistoricalMean(BaseModel):
    """Predict the average return seen in the training window (drift)."""

    name = "hist_mean"

    def __init__(self) -> None:
        self.mean_ = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> HistoricalMean:
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.mean_)


class LastReturn(BaseModel):
    """Momentum/mean-reversion-free heuristic: repeat today's return."""

    name = "last_return"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> LastReturn:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["lag_1"].to_numpy()


class RidgeReturn(BaseModel):
    """Standardised ridge regression on all features (scaler fit on train rows only)."""

    name = "ridge"

    def __init__(self, alpha: float = 100.0) -> None:
        self.pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, X: pd.DataFrame, y: pd.Series) -> RidgeReturn:
        self.pipe.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict(X)
