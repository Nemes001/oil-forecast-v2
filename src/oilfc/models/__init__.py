from __future__ import annotations

from oilfc.models.base import BaseModel
from oilfc.models.baselines import HistoricalMean, LastReturn, RidgeReturn, ZeroReturn
from oilfc.models.boosting import HgbModel, LgbmModel
from oilfc.models.volatility import HAR, EwmaVol, HgbVol, LgbmVol, VolHist, VolMean

REGISTRY: dict[str, type[BaseModel]] = {
    "naive": ZeroReturn,
    "hist_mean": HistoricalMean,
    "last_return": LastReturn,
    "ridge": RidgeReturn,
    "hgb": HgbModel,
    "lgbm": LgbmModel,
}

VOL_REGISTRY: dict[str, type[BaseModel]] = {
    "vol_mean": VolMean,
    "vol_hist21": VolHist,
    "ewma94": EwmaVol,
    "har": HAR,
    "hgb_vol": HgbVol,
    "lgbm_vol": LgbmVol,
}


def make_model(name: str, **kwargs) -> BaseModel:
    registry = {**REGISTRY, **VOL_REGISTRY}
    if name not in registry:
        raise KeyError(f"unknown model '{name}'. available: {sorted(registry)}")
    return registry[name](**kwargs)
