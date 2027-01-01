"""Production entry point:  uvicorn oilfc.api.main:app --port 8000

Configuration comes from environment variables, so the same code runs on a laptop, in Docker
and on a hosted Space without edits:

    OILFC_ARTIFACT_DIR   local artifacts (default artifacts/vol_forecaster)
    OILFC_PRICES_PATH    price cache (default data/prices.parquet)
    OILFC_ADMIN_TOKEN    optional; enables POST /refresh when set

    OILFC_HF_REPO        if set, download the model from this Hugging Face repo at startup
    OILFC_HF_REVISION    commit id to pin (strongly recommended; unset = latest, with a warning)
    OILFC_MODEL_SHA256   if set, refuse to load a model file with a different fingerprint
    HF_TOKEN             needed only for private repos
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

from oilfc.api.app import create_app
from oilfc.data import load_prices

log = logging.getLogger("oilfc.api")


def build_default_app():
    prices_path = os.environ.get("OILFC_PRICES_PATH", "data/prices.parquet")
    repo = os.environ.get("OILFC_HF_REPO")

    if repo:
        from oilfc import hub

        revision = os.environ.get("OILFC_HF_REVISION")
        if not revision:
            log.warning("OILFC_HF_REVISION is not set: serving the LATEST upload, not a pinned one")

        def artifacts() -> Path:
            return hub.download(repo, revision=revision)

        artifact_source = artifacts
    else:
        artifact_source = Path(os.environ.get("OILFC_ARTIFACT_DIR", "artifacts/vol_forecaster"))

    def loader(refresh: bool) -> pd.DataFrame:
        # fail fast: a data-provider outage must not stall startup (cache is the fallback)
        return load_prices(prices_path, refresh=refresh, retries=2, backoff=1.0)

    return create_app(
        artifact_source,
        loader,
        admin_token=os.environ.get("OILFC_ADMIN_TOKEN"),
        expected_sha256=os.environ.get("OILFC_MODEL_SHA256"),
    )


app = build_default_app()  # nothing heavy happens here; loading occurs at startup
