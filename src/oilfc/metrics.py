"""Forecast metrics. All take numpy arrays of next-period log returns."""

from __future__ import annotations

import numpy as np
from scipy import stats


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(y - p)))


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def relative_mae(y: np.ndarray, p: np.ndarray, benchmark: np.ndarray) -> float:
    """MAE(model) / MAE(benchmark). Below 1 means the model beats the benchmark."""
    return mae(y, p) / mae(y, benchmark)


def r2_oos(y: np.ndarray, p: np.ndarray, benchmark: np.ndarray | None = None) -> float:
    """Out-of-sample R^2 versus a benchmark (default: zero return = random walk).

    Positive means the model has lower squared error than the benchmark.
    """
    b = np.zeros_like(y) if benchmark is None else benchmark
    return float(1.0 - np.sum((y - p) ** 2) / np.sum((y - b) ** 2))


def directional_accuracy(y: np.ndarray, p: np.ndarray) -> float:
    """Share of days the sign was right, ignoring days where either sign is zero."""
    mask = (p != 0) & (y != 0)
    if not mask.any():
        return float("nan")
    return float(np.mean(np.sign(y[mask]) == np.sign(p[mask])))


def pinball_loss(y: np.ndarray, q_pred: np.ndarray, q: float) -> float:
    """Quantile (pinball) loss for quantile level q in (0, 1)."""
    diff = y - q_pred
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def diebold_mariano(
    y: np.ndarray,
    p_model: np.ndarray,
    p_benchmark: np.ndarray,
    h: int = 1,
    power: int = 2,
) -> tuple[float, float]:
    """Diebold-Mariano test with Harvey-Leybourne-Newbold small-sample correction.

    Returns (statistic, two-sided p-value). A NEGATIVE statistic means the model has the
    smaller loss. ``power=2`` is squared error, ``power=1`` is absolute error.
    """
    d = np.abs(y - p_model) ** power - np.abs(y - p_benchmark) ** power
    n = len(d)
    d_mean = d.mean()
    lrv = float(np.var(d))  # lag-0 autocovariance
    for k in range(1, h):
        lrv += 2.0 * float(np.sum((d[k:] - d_mean) * (d[:-k] - d_mean)) / n)
    if lrv <= 0 or not np.isfinite(lrv):
        return float("nan"), float("nan")
    stat = d_mean / np.sqrt(lrv / n)
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    pvalue = 2.0 * (1.0 - stats.t.cdf(abs(stat), df=n - 1))
    return float(stat), float(pvalue)
