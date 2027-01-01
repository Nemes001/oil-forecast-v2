"""Publish and fetch the trained forecaster on the Hugging Face Hub.

The Hub stores models as git repositories: every upload is a commit with an id, so you can pin
the exact version a deployment uses. (Optional dependency: ``pip install -e ".[hub]"``.)

Two defences against supply-chain mistakes, because model.joblib is a pickle (loading one can
execute arbitrary code):
  1. Pin the *revision* (commit id) you deploy, so a later upload cannot silently change it.
  2. Pin the model file's *sha256*; ``VolForecaster.load(..., expected_sha256=...)`` refuses a
     file that does not match.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from oilfc.forecaster import file_sha256

ARTIFACT_FILES = ("model.joblib", "calibration.npy", "metadata.json")
GITHUB_URL = "https://github.com/Nemes001/oil-forecast-v2"


def _hub():
    try:
        import huggingface_hub
    except ImportError as exc:
        raise ImportError(
            'huggingface_hub is not installed. Run: python -m pip install -e ".[hub]"'
        ) from exc
    return huggingface_hub


def load_metrics_markdown(reports_dir: str | Path | None) -> str | None:
    """Collect the volatility/interval tables written by scripts/run_volatility.py."""
    if reports_dir is None:
        return None
    d = Path(reports_dir)
    parts = []
    for title, name in (
        ("Volatility forecasts (benchmark: trailing 21-day volatility)", "metrics_volatility.md"),
        ("Prediction intervals", "metrics_intervals.md"),
    ):
        if (d / name).exists():
            parts.append(f"### {title}\n\n{(d / name).read_text().strip()}")
    return "\n\n".join(parts) or None


def build_model_card(
    metadata: dict, repo_id: str, metrics_md: str | None = None, license: str = "mit"
) -> str:
    cfg = metadata["config"]
    sha = metadata.get("model_sha256", "unknown")
    assets = ", ".join(["WTI", *[a.upper() for a in cfg["assets"]]])
    results = metrics_md or f"See the project README: {GITHUB_URL}"
    return f"""---
library_name: scikit-learn
license: {license}
tags:
- time-series-forecasting
- volatility
- conformal-prediction
- finance
- tabular-regression
---

# WTI crude oil volatility forecaster ({cfg["sigma_model"]})

Forecasts the next {cfg["horizon"]} trading days of WTI crude oil volatility and turns that into a
conformal next-day price range. Part of [oil-forecast-v2]({GITHUB_URL}).

## Intended use and limits

* Intended for research and education: estimating *how large* the next moves are likely to be.
* **Not trading advice.** It does not predict price direction: in my walk-forward tests on
  WTI price-based features (2000-2026), none of the models I tried (historical mean,
  repeat-last-return, ridge regression, gradient boosting) beat a "tomorrow = today" forecast.
* The interval is a statistical range calibrated on past errors; about 1 day in 10 should fall
  outside a 90% interval, and sudden volatility spikes are not anticipated.

## Training data

Daily WTI front-month futures (`CL=F`) and the OVX index, from Yahoo Finance via `yfinance`
(not redistributed here). Training rows: {metadata["n_train_rows"]}, data from
{metadata["data_start"]} to {metadata["data_end"]}. Assets used: {assets}.

## Method

Target: log of realised volatility over the next {cfg["horizon"]} days. Model: `{cfg["sigma_model"]}`
(heavily regularised gradient boosting on lagged volatility, momentum and OVX features).
Intervals: rolling split-conformal prediction on volatility-normalised errors, using
{metadata["n_calibration_scores"]} out-of-sample scores ({metadata["calibration_start"]} to
{metadata["calibration_end"]}).

## Evaluation

All numbers are walk-forward, out-of-sample.

{results}

## How to load

```python
from huggingface_hub import snapshot_download
from oilfc.forecaster import VolForecaster   # pip install git+{GITHUB_URL}.git

path = snapshot_download("{repo_id}", revision="<commit-sha>")   # pin a revision
forecaster = VolForecaster.load(path, expected_sha256="{sha}")
```

## Security

`model.joblib` is a Python pickle. Only load it from a source you trust, pin the revision, and
pass `expected_sha256` as shown. Current fingerprint: `{sha}`.

## Versions

trained {metadata["trained_at"]} · oilfc {metadata["oilfc_version"]} ·
scikit-learn {metadata["sklearn"]} · Python {metadata["python"]}
"""


def publish(
    artifact_dir: str | Path,
    repo_id: str,
    token: str | None = None,
    private: bool = True,
    metrics_dir: str | Path | None = None,
    license: str = "mit",
    commit_message: str | None = None,
    dry_run: bool = False,
) -> dict:
    """Upload the artifacts plus a generated model card. Private unless told otherwise."""
    import json

    src = Path(artifact_dir)
    missing = [n for n in ARTIFACT_FILES if not (src / n).exists()]
    if missing:
        raise FileNotFoundError(f"missing artifact files in {src}: {missing}")

    metadata = json.loads((src / "metadata.json").read_text())
    sha = file_sha256(src / "model.joblib")
    card = build_model_card(
        metadata, repo_id, load_metrics_markdown(metrics_dir), license=license
    )

    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp)
        for name in ARTIFACT_FILES:
            shutil.copy2(src / name, staged / name)
        (staged / "README.md").write_text(card, encoding="utf-8")
        files = sorted(p.name for p in staged.iterdir())
        result = {"repo_id": repo_id, "files": files, "sha256": sha, "private": private,
                  "card": card, "dry_run": dry_run}
        if dry_run:
            return result

        api = _hub().HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        commit = api.upload_folder(
            folder_path=str(staged),
            repo_id=repo_id,
            repo_type="model",
            commit_message=commit_message or f"Upload {metadata['config']['sigma_model']} forecaster",
        )
        result.update(revision=commit.oid, url=commit.commit_url)
        return result


def download(
    repo_id: str,
    revision: str | None = None,
    token: str | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Fetch the artifact files for ``repo_id`` (optionally a pinned revision) and return the dir."""
    folder = _hub().snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        token=token,
        cache_dir=None if cache_dir is None else str(cache_dir),
        allow_patterns=list(ARTIFACT_FILES),
    )
    return Path(folder)
