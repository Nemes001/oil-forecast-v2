"""Production entry point:  uvicorn oilfc.api.main:app --port 8000

Configuration comes from environment variables, so the same code runs on a laptop, in Docker
and on a hosted Space without edits:

    OILFC_ARTIFACT_DIR   default artifacts/vol_forecaster
    OILFC_PRICES_PATH    default data/prices.parquet
    OILFC_ADMIN_TOKEN    optional; enables POST /refresh when set
"""

from __future__ import annotations

import os

import pandas as pd

from oilfc.api.app import create_app
from oilfc.data import load_prices


def build_default_app():
    artifact_dir = os.environ.get("OILFC_ARTIFACT_DIR", "artifacts/vol_forecaster")
    prices_path = os.environ.get("OILFC_PRICES_PATH", "data/prices.parquet")

    def loader(refresh: bool) -> pd.DataFrame:
        # fail fast: a data-provider outage must not stall startup (cache is the fallback)
        return load_prices(prices_path, refresh=refresh, retries=2, backoff=1.0)

    return create_app(artifact_dir, loader, admin_token=os.environ.get("OILFC_ADMIN_TOKEN"))


app = build_default_app()  # nothing heavy happens here; loading occurs at startup
