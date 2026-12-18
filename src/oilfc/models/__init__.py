from __future__ import annotations

from oilfc.models.base import BaseModel
from oilfc.models.baselines import HistoricalMean, LastReturn, RidgeReturn, ZeroReturn

REGISTRY: dict[str, type[BaseModel]] = {
    "naive": ZeroReturn,
    "hist_mean": HistoricalMean,
    "last_return": LastReturn,
    "ridge": RidgeReturn,
}


def make_model(name: str, **kwargs) -> BaseModel:
    if name not in REGISTRY:
        raise KeyError(f"unknown model '{name}'. available: {sorted(REGISTRY)}")
    return REGISTRY[name](**kwargs)
