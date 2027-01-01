"""FastAPI application factory.

``create_app`` takes its collaborators as arguments (where the artifacts are, how to load
prices, what time it is). The real service passes real ones (see ``main.py``); tests pass fakes,
so the whole API can be tested offline in milliseconds with no network and no files to fetch.
"""

from __future__ import annotations

import logging
import secrets
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import sklearn
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import RedirectResponse

from oilfc import __version__
from oilfc.api.schemas import ForecastResponse, Health, Interval, ModelInfo, RefreshResponse
from oilfc.forecaster import VolForecaster

log = logging.getLogger("oilfc.api")

STALE_AFTER_DAYS = 4  # a long weekend should not look stale; a week-old price should

PriceLoader = Callable[[bool], pd.DataFrame]  # loader(refresh) -> price DataFrame


def get_state(request: Request) -> Any:
    """Dependency: hand endpoints a ready state, or answer 503 instead of crashing."""
    state = request.app.state
    if state.forecaster is None or state.prices is None:
        raise HTTPException(503, "model or price data not loaded")
    return state


State = Annotated[Any, Depends(get_state)]
Alpha = Annotated[
    float, Query(ge=0.02, le=0.50, description="Miscoverage; 0.10 gives a 90% interval")
]
AdminToken = Annotated[str | None, Header()]


def create_app(
    artifact_dir: str | Path | Callable[[], Path],
    price_loader: PriceLoader,
    clock: Callable[[], datetime] = datetime.now,
    admin_token: str | None = None,
    expected_sha256: str | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Runs once at startup (before the first request) and once at shutdown.
        app.state.forecaster = None
        app.state.prices = None
        try:
            # a callable lets the real service fetch artifacts (e.g. from the Hub) at startup
            path = artifact_dir() if callable(artifact_dir) else artifact_dir
            app.state.forecaster = VolForecaster.load(path, expected_sha256=expected_sha256)
            trained_with = app.state.forecaster.metadata.get("sklearn")
            if trained_with != sklearn.__version__:
                # pickled models can silently misbehave across scikit-learn versions
                log.warning(
                    "model trained with scikit-learn %s but serving with %s; retrain or pin",
                    trained_with, sklearn.__version__,
                )
        except Exception:
            log.exception("could not load model artifacts from %s", artifact_dir)
        try:
            app.state.prices = price_loader(True)  # try for fresh data...
        except Exception:  # noqa: BLE001 - any failure must degrade to cached data, not crash startup
            log.warning("price refresh failed at startup; falling back to cached prices")
            try:
                app.state.prices = price_loader(False)  # ...else use what is on disk
            except Exception:
                log.exception("no price data available")
        yield

    app = FastAPI(
        title="oilfc: WTI volatility forecast API",
        description="Volatility forecast and conformal next-day price range for WTI crude.",
        version=__version__,
        lifespan=lifespan,
    )

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/docs")

    @app.get("/health", response_model=Health)
    def health(request: Request):
        state = request.app.state
        as_of = None if state.prices is None else state.prices.index[-1].date()
        return Health(model_loaded=state.forecaster is not None, data_as_of=as_of)

    @app.get("/model", response_model=ModelInfo)
    def model_info(state: State):
        m = state.forecaster.metadata
        cfg = m["config"]
        return ModelInfo(
            sigma_model=cfg["sigma_model"],
            horizon_days=cfg["horizon"],
            assets=cfg["assets"],
            **{k: m[k] for k in (
                "trained_at", "data_start", "data_end", "n_train_rows", "n_calibration_scores",
                "calibration_start", "calibration_end", "oilfc_version", "python", "sklearn",
            )},
            model_sha256=m.get("model_sha256"),
        )

    @app.get("/forecast/latest", response_model=ForecastResponse)
    def latest_forecast(state: State, alpha: Alpha = 0.10):
        try:
            r = state.forecaster.forecast(state.prices, alpha=alpha)
        except ValueError as exc:  # e.g. newest price row has missing features
            raise HTTPException(503, f"cannot forecast from current data: {exc}") from exc
        age = (clock().date() - r.as_of).days
        return ForecastResponse(
            as_of=r.as_of,
            last_close=round(r.last_close, 2),
            data_age_days=age,
            stale=age > STALE_AFTER_DAYS,
            daily_vol_pct=round(r.daily_vol * 100, 3),
            annualised_vol_pct=round(r.annualised_vol * 100, 1),
            next_day_interval=Interval(
                confidence=round(1 - r.alpha, 4),
                lower_price=round(r.lower_price, 2),
                upper_price=round(r.upper_price, 2),
                lower_return_pct=round(r.lower_return * 100, 3),
                upper_return_pct=round(r.upper_return * 100, 3),
                conformal_q=round(r.conformal_q, 3),
            ),
            sigma_model=state.forecaster.config.sigma_model,
        )

    @app.post("/refresh", response_model=RefreshResponse)
    def refresh(request: Request, x_admin_token: AdminToken = None):
        """Pull fresh prices. Disabled unless an admin token is configured, to stop strangers
        from hammering the upstream data provider through us."""
        if admin_token is None:
            raise HTTPException(404, "refresh is disabled")
        if x_admin_token is None or not secrets.compare_digest(x_admin_token, admin_token):
            raise HTTPException(403, "invalid admin token")
        try:
            prices = price_loader(True)
        except Exception as exc:
            raise HTTPException(502, f"price refresh failed: {exc}") from exc
        request.app.state.prices = prices  # old data stays in place if the refresh failed
        return RefreshResponse(data_as_of=prices.index[-1].date())

    return app
