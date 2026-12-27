"""Gradient-boosted models, deliberately heavily regularised.

Daily financial data is mostly noise; a flexible model with default settings will happily
memorise it. Shallow trees, small learning rate, strong leaf-size and L2 penalties keep these
honest. ``HgbModel`` uses scikit-learn only (always available); ``LgbmModel`` needs the
optional ``lightgbm`` extra (``pip install -e ".[boost]"``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from oilfc.models.base import BaseModel


class HgbModel(BaseModel):
    name = "hgb"

    def __init__(self, n_estimators: int = 200, learning_rate: float = 0.03) -> None:
        self.model = HistGradientBoostingRegressor(
            max_iter=n_estimators,
            learning_rate=learning_rate,
            max_depth=3,
            min_samples_leaf=50,
            l2_regularization=5.0,
            random_state=0,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> HgbModel:
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)


class LgbmModel(BaseModel):
    name = "lgbm"

    def __init__(self, n_estimators: int = 300, learning_rate: float = 0.03) -> None:
        try:
            import lightgbm as lgb
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "lightgbm is not installed. Run: pip install -e \".[boost]\" "
                "(on very new Python versions use Python 3.11/3.12), or use the 'hgb' model."
            ) from exc
        self.model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=8,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=0,
            verbose=-1,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> LgbmModel:
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)
