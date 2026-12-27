import numpy as np
import pandas as pd
import pytest

from oilfc.intervals import (
    conformal_intervals,
    coverage_by_bucket,
    evaluate_intervals,
    interval_score,
)
from oilfc.models import make_model


def _hetero(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2005-01-03", periods=n, freq="B")
    sigma = pd.Series(np.where(rng.random(n) < 0.5, 0.01, 0.04), index=idx)  # calm / turbulent
    y = pd.Series(sigma.to_numpy() * rng.standard_normal(n), index=idx)
    return y, pd.Series(0.0, index=idx), sigma


def test_overall_coverage_close_to_target():
    y, pred, sigma = _hetero()
    out = conformal_intervals(y, pred, sigma, alpha=0.1)
    assert abs(out["covered"].mean() - 0.9) < 0.03


def test_scaled_intervals_cover_in_every_regime_but_fixed_width_does_not():
    y, pred, sigma = _hetero()
    scaled = conformal_intervals(y, pred, sigma, alpha=0.1)
    fixed = conformal_intervals(y, pred, pd.Series(1.0, index=y.index), alpha=0.1)
    fixed["sigma"] = sigma.reindex(fixed.index)  # bucket by the true regime for comparison

    s = coverage_by_bucket(scaled)
    f = coverage_by_bucket(fixed)
    assert (s - 0.9).abs().max() < 0.05
    assert f.iloc[0] > 0.95 and f.iloc[-1] < 0.85  # over-covers calm, under-covers turbulent

    table = evaluate_intervals({"scaled": scaled, "fixed": fixed}, alpha=0.1)
    assert table.loc["scaled", "interval_score"] < table.loc["fixed", "interval_score"]


def test_interval_uses_only_past_outcomes():
    y, pred, sigma = _hetero(n=1500, seed=1)
    base = conformal_intervals(y, pred, sigma, alpha=0.1)
    t = base.index[300]
    y2 = y.copy()
    y2.loc[t] = 1e6  # absurd outcome on day t
    changed = conformal_intervals(y2, pred, sigma, alpha=0.1)
    assert base.loc[t, "lower"] == changed.loc[t, "lower"]  # day t's own interval unaffected
    assert base.loc[t, "upper"] == changed.loc[t, "upper"]
    later = base.index[301]
    assert base.loc[later, "upper"] != changed.loc[later, "upper"]  # ...but later days adapt


def test_interval_score_known_values():
    df = pd.DataFrame(
        {"y_true": [0.0, 5.0], "lower": [-1.0, -1.0], "upper": [1.0, 1.0]}
    )
    # width 2 each; second day misses above by 4 -> penalty 2/0.1*4 = 80
    assert np.isclose(interval_score(df, alpha=0.1), (2 + (2 + 80)) / 2)


def test_alpha_validation():
    y, pred, sigma = _hetero(n=300)
    with pytest.raises(ValueError):
        conformal_intervals(y, pred, sigma, alpha=1.5)


def test_hgb_model_fits_and_predicts():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.standard_normal((300, 4)), columns=list("abcd"))
    y = pd.Series(X["a"] * 0.5 + 0.1 * rng.standard_normal(300))
    model = make_model("hgb", n_estimators=30).fit(X, y)
    assert model.predict(X).shape == (300,)


def test_lgbm_model_fits_and_predicts():
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.standard_normal((300, 4)), columns=list("abcd"))
    y = pd.Series(X["a"] * 0.5 + 0.1 * rng.standard_normal(300))
    model = make_model("lgbm", n_estimators=30).fit(X, y)
    assert model.predict(X).shape == (300,)
