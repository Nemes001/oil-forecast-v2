"""Turn predictions into a trading signal and score it with transaction costs.

Position at close of day t is decided from the prediction made at close of day t and earns
the realised return t -> t+1 (``y_true``), so there is no look-ahead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def _stats(net: pd.Series, positions: pd.Series | None) -> dict:
    equity = np.exp(net.cumsum())
    drawdown = equity / equity.cummax() - 1.0
    vol = float(net.std() * np.sqrt(TRADING_DAYS))
    ann_ret = float(net.mean() * TRADING_DAYS)
    out = {
        "total_return": float(equity.iloc[-1] - 1.0),
        "ann_return": ann_ret,
        "ann_vol": vol,
        "sharpe": ann_ret / vol if vol > 0 else float("nan"),
        "max_drawdown": float(drawdown.min()),
    }
    if positions is not None:
        out["trades"] = int((positions.diff().abs().fillna(positions.abs()) > 0).sum())
        out["exposure"] = float((positions != 0).mean())
    return out


def run_strategy(
    y_true: pd.Series,
    y_pred: pd.Series,
    cost_bps: float = 2.0,
    threshold: float = 0.0,
    allow_short: bool = True,
) -> tuple[dict, pd.Series]:
    """Long when prediction > threshold, short (or flat) when < -threshold, else flat."""
    pos = pd.Series(0.0, index=y_pred.index)
    pos[y_pred > threshold] = 1.0
    pos[y_pred < -threshold] = -1.0 if allow_short else 0.0
    turnover = pos.diff().abs().fillna(pos.abs())
    net = pos * y_true - turnover * cost_bps / 1e4
    return _stats(net, pos), net


def buy_and_hold(y_true: pd.Series) -> tuple[dict, pd.Series]:
    return _stats(y_true, None), y_true
