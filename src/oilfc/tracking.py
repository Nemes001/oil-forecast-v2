"""Experiment tracking with MLflow (optional dependency: ``pip install -e ".[track]"``).

Why track experiments? Because in a month you will not remember which settings produced the
numbers in your README. Each run records:

    params     the settings you chose (assets, horizon, window sizes...)
    metrics    the numbers you got (per model, per column)
    tags       facts about the run (git commit, whether the code had uncommitted changes)
    artifacts  files (the markdown/csv tables, the charts)

Everything goes into a local database (``mlflow.db``) and folder (``mlruns/``). View with:

    python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import pandas as pd

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"


def _mlflow():
    try:
        import mlflow
    except ImportError as exc:
        raise ImportError(
            'MLflow is not installed. Run: python -m pip install -e ".[track]" '
            "(or drop the --track flag)."
        ) from exc
    return mlflow


def git_info() -> dict[str, str]:
    """Commit hash and dirty flag, so a run can be tied back to the exact code that made it."""

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()

    try:
        return {
            "git_commit": run("rev-parse", "--short", "HEAD"),
            "git_dirty": str(bool(run("status", "--porcelain"))).lower(),
        }
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": "unknown", "git_dirty": "unknown"}


def data_fingerprint(prices: pd.DataFrame) -> dict[str, str | int]:
    """Describe the exact data a run used. Two runs on different data are not comparable."""
    digest = int(pd.util.hash_pandas_object(prices, index=True).sum()) & (2**64 - 1)
    return {
        "data_start": str(prices.index[0].date()),
        "data_end": str(prices.index[-1].date()),
        "data_rows": len(prices),
        "data_columns": ",".join(prices.columns),
        "data_hash": f"{digest:016x}",
    }


def flatten_metrics(tables: dict[str, pd.DataFrame]) -> dict[str, float]:
    """{'vol': table indexed by model} -> {'vol.hgb_vol.rel_rmse_vs_bench': 0.878, ...}.

    NaN/inf and non-numeric cells are skipped (MLflow cannot store them).
    """
    out: dict[str, float] = {}
    for table_name, table in tables.items():
        for row_name, row in table.iterrows():
            for col, value in row.items():
                try:
                    v = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(v):
                    out[f"{table_name}.{row_name}.{col}"] = v
    return out


def track_run(
    experiment: str,
    run_name: str,
    params: dict,
    tables: dict[str, pd.DataFrame],
    artifact_dir: str | Path | None = None,
    prices: pd.DataFrame | None = None,
    tracking_uri: str = DEFAULT_TRACKING_URI,
) -> str:
    """Log one run to MLflow and return its run id."""
    mlflow = _mlflow()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        all_params = {**params, **(data_fingerprint(prices) if prices is not None else {})}
        mlflow.log_params({k: str(v) for k, v in all_params.items()})
        mlflow.set_tags(git_info())
        mlflow.log_metrics(flatten_metrics(tables))
        if artifact_dir is not None and Path(artifact_dir).exists():
            mlflow.log_artifacts(str(artifact_dir))
        return run.info.run_id
