"""Volatility models. The target is log of forward realised volatility (see oilfc.volatility).

Predictions are on the log scale, so ``exp(prediction)`` is a daily volatility.
Benchmarks: ``vol_mean`` (unconditional average) and ``vol_hist21`` (trailing 21-day vol).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from oilfc.models.base import BaseModel
from oilfc.models.boosting import HgbModel, LgbmModel

_EPS = 1e-6


class VolMean(BaseModel):
    """Predict the average log-vol seen in the training window (no conditioning)."""

    name = "vol_mean"

    def __init__(self) -> None:
        self.mean_ = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> VolMean:
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.mean_)


class VolHist(BaseModel):
    """Trailing realised vol persistence: forecast = log(vol over the last `column`)."""

    name = "vol_hist21"

    def __init__(self, column: str = "vol_21") -> None:
        self.column = column

    def fit(self, X: pd.DataFrame, y: pd.Series) -> VolHist:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.log(np.maximum(X[self.column].to_numpy(), _EPS))


class EwmaVol(BaseModel):
    """RiskMetrics-style exponentially weighted vol (lambda = 0.94)."""

    name = "ewma94"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> EwmaVol:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.log(np.maximum(X["ewma_vol94"].to_numpy(), _EPS))


class HAR(BaseModel):
    """Heterogeneous AutoRegressive model (Corsi, 2009): OLS on daily/weekly/monthly vol."""

    name = "har"

    def __init__(self) -> None:
        self.reg = LinearRegression()

    @staticmethod
    def _design(X: pd.DataFrame) -> np.ndarray:
        return np.column_stack(
            [
                np.log(np.abs(X["lag_1"].to_numpy()) + 1e-4),
                np.log(np.maximum(X["vol_5"].to_numpy(), _EPS)),
                np.log(np.maximum(X["vol_21"].to_numpy(), _EPS)),
                np.log(np.maximum(X["vol_63"].to_numpy(), _EPS)),
            ]
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> HAR:
        self.reg.fit(self._design(X), y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.reg.predict(self._design(X))


class HgbVol(HgbModel):
    name = "hgb_vol"


class LgbmVol(LgbmModel):
    name = "lgbm_vol"
