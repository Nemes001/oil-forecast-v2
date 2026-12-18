from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class BaseModel(ABC):
    """Every model predicts the next-period log return from a feature DataFrame.

    Put scalers/imputers inside the model so they are fit on training rows only.
    """

    name: str = "base"

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> BaseModel: ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...
