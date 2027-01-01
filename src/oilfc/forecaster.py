"""Train once, save artifacts, serve forecasts.

The web API never trains anything. It only loads the three files written by ``save`` and calls
``forecast``. That split ("train offline, serve online") keeps requests fast and makes the
served model a fixed, inspectable thing:

    model.joblib      the fitted volatility model
    calibration.npy   recent realised conformity scores |return| / forecast-vol (out-of-sample)
    metadata.json     config, feature names, training dates, library versions

SECURITY: ``model.joblib`` is a pickle. Never load one from a source you do not trust.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from oilfc import __version__
from oilfc.backtest import WalkForwardConfig, walk_forward
from oilfc.features import build_dataset
from oilfc.models import make_model
from oilfc.models.base import BaseModel
from oilfc.volforecast import build_vol_dataset, latest_features

TRADING_DAYS = 252
_MODEL_FILE, _SCORES_FILE, _META_FILE = "model.joblib", "calibration.npy", "metadata.json"


def file_sha256(path: str | Path) -> str:
    """SHA-256 fingerprint of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class ForecasterConfig:
    assets: tuple[str, ...] | None = ("ovx",)  # extra assets besides WTI; None = all columns
    horizon: int = 5  # volatility forecast horizon in trading days
    sigma_model: str = "hgb_vol"
    alpha: float = 0.10  # default miscoverage -> 90% interval
    window: int = 250  # number of calibration scores kept
    initial_train: int = 1260
    refit_every: int = 21


@dataclass(frozen=True)
class ForecastResult:
    as_of: date
    last_close: float
    daily_vol: float  # forecast daily volatility (log-return scale)
    annualised_vol: float
    alpha: float
    conformal_q: float
    lower_return: float  # log-return bounds for the next day
    upper_return: float
    lower_price: float
    upper_price: float


class VolForecaster:
    def __init__(
        self,
        model: BaseModel,
        scores: np.ndarray,
        feature_names: list[str],
        config: ForecasterConfig,
        metadata: dict,
    ) -> None:
        self.model = model
        self.scores = np.asarray(scores, dtype=float)
        self.feature_names = feature_names
        self.config = config
        self.metadata = metadata

    # ---- training ---------------------------------------------------------------------------
    @classmethod
    def train(cls, prices: pd.DataFrame, config: ForecasterConfig = ForecasterConfig()):
        assets = list(config.assets) if config.assets is not None else None
        vol_ds = build_vol_dataset(prices, horizon=config.horizon, assets=assets)
        feature_names = [c for c in vol_ds.columns if c not in ("price", "y")]

        # Calibration scores must be OUT-OF-SAMPLE: run a walk-forward over just the recent
        # stretch so every score comes from a model that had not seen that day.
        tail = config.window + config.horizon + 60
        initial = max(len(vol_ds) - tail, min(config.initial_train, len(vol_ds) // 2))
        cfg = WalkForwardConfig(
            initial_train_size=initial, refit_every=config.refit_every, gap=config.horizon - 1
        )
        oos = walk_forward(vol_ds, lambda: make_model(config.sigma_model), cfg)

        ret_ds = build_dataset(prices, horizon=1, assets=assets)
        idx = ret_ds.index.intersection(oos.index)
        sigma = np.exp(oos.loc[idx, "y_pred"])
        scores = (ret_ds.loc[idx, "y"].abs() / sigma).to_numpy()[-config.window :]
        if len(scores) < 60:
            raise ValueError(f"only {len(scores)} calibration scores; need at least 60")

        model = make_model(config.sigma_model).fit(vol_ds[feature_names], vol_ds["y"])
        metadata = {
            "oilfc_version": __version__,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "data_start": str(vol_ds.index[0].date()),
            "data_end": str(prices.index[-1].date()),
            "n_train_rows": len(vol_ds),
            "n_calibration_scores": len(scores),
            "calibration_start": str(idx[-len(scores)].date()),
            "calibration_end": str(idx[-1].date()),
            "feature_names": feature_names,
            "config": {**asdict(config), "assets": list(config.assets or [])},
            "python": sys.version.split()[0],
            "sklearn": sklearn.__version__,
        }
        return cls(model, scores, feature_names, config, metadata)

    # ---- inference --------------------------------------------------------------------------
    def forecast(self, prices: pd.DataFrame, alpha: float | None = None) -> ForecastResult:
        a = self.config.alpha if alpha is None else alpha
        if not 0 < a < 1:
            raise ValueError("alpha must be in (0, 1)")
        assets = list(self.config.assets) if self.config.assets is not None else None
        feats = latest_features(prices, assets=assets)
        missing = set(self.feature_names) - set(feats.columns)
        if missing:
            raise ValueError(f"price data is missing features: {sorted(missing)}")

        sigma = float(np.exp(self.model.predict(feats[self.feature_names])[0]))
        q = float(np.quantile(self.scores, 1 - a, method="higher"))
        last_close = float(prices["wti"].iloc[-1])
        lower, upper = -q * sigma, q * sigma
        return ForecastResult(
            as_of=feats.index[-1].date(),
            last_close=last_close,
            daily_vol=sigma,
            annualised_vol=sigma * np.sqrt(TRADING_DAYS),
            alpha=a,
            conformal_q=q,
            lower_return=lower,
            upper_return=upper,
            lower_price=last_close * float(np.exp(lower)),
            upper_price=last_close * float(np.exp(upper)),
        )

    # ---- persistence ------------------------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, out / _MODEL_FILE)
        self.metadata["model_sha256"] = file_sha256(out / _MODEL_FILE)
        np.save(out / _SCORES_FILE, self.scores)
        (out / _META_FILE).write_text(json.dumps(self.metadata, indent=2) + "\n")
        return out

    @classmethod
    def load(
        cls, directory: str | Path, expected_sha256: str | None = None
    ) -> VolForecaster:
        """Load artifacts. ``expected_sha256`` is the fingerprint you PINNED out-of-band.

        Two different checks happen before the pickle is touched:
        * integrity: the file matches the hash recorded in metadata.json (catches corruption),
        * authenticity: the file matches the hash you pinned (catches a swapped file; the
          metadata alone cannot, because an attacker who replaces the model replaces it too).
        """
        d = Path(directory)
        for name in (_MODEL_FILE, _SCORES_FILE, _META_FILE):
            if not (d / name).exists():
                raise FileNotFoundError(f"missing artifact: {d / name}")
        metadata = json.loads((d / _META_FILE).read_text())
        actual = file_sha256(d / _MODEL_FILE)
        recorded = metadata.get("model_sha256")  # absent in artifacts from older versions
        if recorded is not None and recorded != actual:
            raise ValueError("model.joblib does not match metadata.json (corrupt download?)")
        if expected_sha256 is not None and expected_sha256.strip().lower() != actual:
            raise ValueError(
                f"model.joblib sha256 {actual[:12]}... does not match the pinned value; "
                "refusing to load it"
            )
        cfg = metadata["config"]
        config = ForecasterConfig(**{**cfg, "assets": tuple(cfg["assets"]) or None})
        return cls(
            joblib.load(d / _MODEL_FILE),
            np.load(d / _SCORES_FILE),
            metadata["feature_names"],
            config,
            metadata,
        )
