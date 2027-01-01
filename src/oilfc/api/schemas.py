"""The API's contract: exactly what each endpoint returns.

Pydantic validates every response against these classes, and FastAPI turns them into the
interactive docs at /docs. If code ever returns something that does not match, you get a loud
server error in testing instead of a silently wrong payload in production.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    model_loaded: bool
    data_as_of: date | None = Field(None, description="Date of the newest price row held")


class Interval(BaseModel):
    confidence: float = Field(description="Target coverage, e.g. 0.90")
    lower_price: float
    upper_price: float
    lower_return_pct: float
    upper_return_pct: float
    conformal_q: float = Field(description="Calibrated multiplier applied to the vol forecast")


class ForecastResponse(BaseModel):
    as_of: date
    last_close: float
    data_age_days: int
    stale: bool = Field(description="True when the newest price is more than a few days old")
    daily_vol_pct: float
    annualised_vol_pct: float
    next_day_interval: Interval
    sigma_model: str
    disclaimer: str = "Statistical uncertainty range, not trading advice or a price prediction."


class ModelInfo(BaseModel):
    sigma_model: str
    horizon_days: int
    assets: list[str]
    trained_at: str
    data_start: str
    data_end: str
    n_train_rows: int
    n_calibration_scores: int
    calibration_start: str
    calibration_end: str
    oilfc_version: str
    python: str
    sklearn: str
    model_sha256: str | None = Field(None, description="Fingerprint of the served model file")


class RefreshResponse(BaseModel):
    status: Literal["refreshed"] = "refreshed"
    data_as_of: date
