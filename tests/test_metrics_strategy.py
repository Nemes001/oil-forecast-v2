import numpy as np
import pandas as pd

from oilfc import metrics as M
from oilfc.data import validate_prices
from oilfc.strategy import run_strategy


def test_basic_metrics():
    y = np.array([1.0, -1.0, 2.0, -2.0])
    p = np.array([1.0, 1.0, 2.0, 0.0])
    assert M.mae(y, p) == 1.0
    assert np.isclose(M.rmse(y, p), np.sqrt(2.0))
    assert M.directional_accuracy(y, p) == 2 / 3  # p==0 day ignored
    assert M.r2_oos(y, y) == 1.0
    assert M.relative_mae(y, p, np.zeros(4)) == 1.0 / 1.5


def test_pinball_loss_median_equals_half_mae():
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([2.0, 2.0, 2.0])
    assert np.isclose(M.pinball_loss(y, p, 0.5), 0.5 * M.mae(y, p))


def test_diebold_mariano_detects_better_model():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(2000)
    good = y + 0.1 * rng.standard_normal(2000)
    bad = np.zeros(2000)
    stat, pvalue = M.diebold_mariano(y, good, bad)
    assert stat < 0 and pvalue < 1e-6
    stat_same, _ = M.diebold_mariano(y, bad, bad)
    assert np.isnan(stat_same)


def test_strategy_costs_reduce_returns_and_flat_has_no_exposure():
    idx = pd.date_range("2020-01-01", periods=200, freq="B")
    rng = np.random.default_rng(1)
    y = pd.Series(rng.standard_normal(200) * 0.01, index=idx)
    p = pd.Series(rng.standard_normal(200), index=idx)
    free, _ = run_strategy(y, p, cost_bps=0)
    costly, _ = run_strategy(y, p, cost_bps=50)
    assert costly["total_return"] < free["total_return"]
    flat, _ = run_strategy(y, pd.Series(0.0, index=idx))
    assert flat["exposure"] == 0.0 and flat["trades"] == 0


def test_validate_prices_rejects_bad_frames():
    idx = pd.date_range("2000-01-03", periods=2000, freq="B")
    ok = pd.DataFrame({"wti": np.linspace(20, 80, 2000)}, index=idx)
    assert validate_prices(ok)["rows"] == 2000
    for bad in (ok.iloc[::-1], ok.iloc[:100], ok.rename(columns={"wti": "x"})):
        try:
            validate_prices(bad)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
