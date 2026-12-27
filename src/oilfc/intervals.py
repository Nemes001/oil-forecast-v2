"""Prediction intervals via rolling (online) split-conformal prediction.

Idea: forecast next-day return as ``y_pred`` (0 under the random-walk benchmark) with a
volatility forecast ``sigma``. Normalised conformity score  s = |y - y_pred| / sigma.
The interval half-width at day t is  q_t * sigma_t,  where q_t is the (1 - alpha) quantile of
scores from a trailing window of *already realised* days. The score for day t-1 is known at
the close of day t (its return t-1 -> t has just happened), so scores are shifted by one day
and a day's own outcome can never influence its own interval.

Compared with a fixed-width conformal band (``sigma = 1``), the volatility-scaled band widens
in turbulent markets and tightens in calm ones while keeping overall coverage near 1 - alpha.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def conformal_intervals(
    y_true: pd.Series,
    y_pred: pd.Series,
    sigma: pd.Series,
    alpha: float = 0.10,
    window: int = 250,
    min_scores: int = 60,
) -> pd.DataFrame:
    """Return DataFrame with lower, upper, q, sigma, y_true, covered (rows with enough history)."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    idx = y_true.index
    y_pred = y_pred.reindex(idx)
    sigma = sigma.reindex(idx)

    score = (y_true - y_pred).abs() / sigma
    q = (
        score.shift(1)  # only days whose outcome is already known
        .rolling(window, min_periods=min_scores)
        .quantile(1 - alpha, interpolation="higher")
    )
    out = pd.DataFrame(
        {
            "y_true": y_true,
            "lower": y_pred - q * sigma,
            "upper": y_pred + q * sigma,
            "q": q,
            "sigma": sigma,
        }
    ).dropna()
    out["covered"] = (out["y_true"] >= out["lower"]) & (out["y_true"] <= out["upper"])
    return out


def interval_score(df: pd.DataFrame, alpha: float) -> float:
    """Winkler interval score: width + penalty for misses (lower is better)."""
    width = df["upper"] - df["lower"]
    below = (df["lower"] - df["y_true"]).clip(lower=0)
    above = (df["y_true"] - df["upper"]).clip(lower=0)
    return float((width + 2.0 / alpha * (below + above)).mean())


def coverage_by_bucket(df: pd.DataFrame, n_buckets: int = 3) -> pd.Series:
    """Coverage within calm / medium / turbulent days, bucketed by forecast volatility.

    A good interval covers about 1 - alpha in EVERY bucket, not just on average.
    """
    labels = ["calm", "medium", "turbulent"] if n_buckets == 3 else list(range(n_buckets))
    # rank first so tied volatilities cannot produce duplicate bin edges
    bucket = pd.qcut(df["sigma"].rank(method="first"), n_buckets, labels=labels)
    return df["covered"].groupby(bucket, observed=True).mean()


def evaluate_intervals(intervals: dict[str, pd.DataFrame], alpha: float) -> pd.DataFrame:
    rows = []
    for name, df in intervals.items():
        by_bucket = coverage_by_bucket(df)
        rows.append(
            {
                "method": name,
                "n": len(df),
                "target": 1 - alpha,
                "coverage": float(df["covered"].mean()),
                "cov_calm": float(by_bucket.iloc[0]),
                "cov_turbulent": float(by_bucket.iloc[-1]),
                "mean_width": float((df["upper"] - df["lower"]).mean()),
                "interval_score": interval_score(df, alpha),
            }
        )
    table = pd.DataFrame(rows).set_index("method")
    table["n"] = table["n"].astype("Int64")
    return table


def next_interval(
    y_true: pd.Series,
    y_pred: pd.Series,
    sigma: pd.Series,
    sigma_next: float,
    center: float = 0.0,
    alpha: float = 0.10,
    window: int = 250,
) -> tuple[float, float, float]:
    """Interval for the NEXT (not yet realised) day: (lower, upper, q).

    Uses the trailing ``window`` normalised scores, all of which are already realised.
    """
    score = ((y_true - y_pred).abs() / sigma).dropna().iloc[-window:]
    if len(score) < 30:
        raise ValueError("not enough realised scores to calibrate an interval")
    q = float(np.quantile(score.to_numpy(), 1 - alpha, method="higher"))
    return center - q * sigma_next, center + q * sigma_next, q
