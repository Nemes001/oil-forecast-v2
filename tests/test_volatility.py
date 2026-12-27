import numpy as np
import pandas as pd
import pytest

from oilfc.backtest import WalkForwardConfig, walk_forward
from oilfc.features import TARGET
from oilfc.models import make_model
from oilfc.synthetic import generate_prices
from oilfc.volforecast import build_vol_dataset, evaluate_vol, latest_features, qlike

H = 5


def test_vol_target_is_forward_realised_vol():
    prices = generate_prices(n_days=800, seed=21)
    ds = build_vol_dataset(prices, horizon=H)
    r = np.log(prices["wti"]).diff()
    t = ds.index[200]
    pos = prices.index.get_loc(t)
    expected = 0.5 * np.log(np.mean(r.iloc[pos + 1 : pos + 1 + H] ** 2))
    assert np.isclose(ds.loc[t, TARGET], expected)


def test_vol_features_are_causal():
    prices = generate_prices(n_days=900, seed=22)
    k = 700
    full = build_vol_dataset(prices, horizon=H)
    cut = build_vol_dataset(prices.iloc[:k], horizon=H)
    feats = [c for c in cut.columns if c != TARGET]
    common = cut.index
    pd.testing.assert_frame_equal(
        full.loc[common, feats], cut[feats], check_exact=False, atol=1e-10
    )


def _vol_results(vol_levels, seed):
    prices = generate_prices(n_days=5000, seed=seed, vol_levels=vol_levels)
    ds = build_vol_dataset(prices, horizon=H)
    cfg = WalkForwardConfig(initial_train_size=1000, refit_every=21, gap=H - 1)
    names = ["vol_mean", "vol_hist21", "har"]
    res = {n: walk_forward(ds, lambda n=n: make_model(n), cfg) for n in names}
    return evaluate_vol(res, benchmark="vol_mean", horizon=H)


def test_volatility_is_forecastable_when_it_clusters():
    table = _vol_results(vol_levels=(0.012, 0.04), seed=23)
    for name in ("vol_hist21", "har"):
        assert table.loc[name, "r2_oos_vs_bench"] > 0.2
        assert table.loc[name, "dm_stat"] < 0 and table.loc[name, "dm_pvalue"] < 0.01


def test_no_vol_forecast_gain_without_clustering():
    table = _vol_results(vol_levels=(0.02, 0.02), seed=24)  # constant volatility
    assert table.loc["har", "r2_oos_vs_bench"] < 0.05


def test_qlike_is_zero_for_perfect_forecast():
    v = np.array([1.0, 2.0, 3.0])
    assert np.isclose(qlike(v, v), 0.0)
    assert qlike(v, v * 2) > 0


def test_latest_features_returns_most_recent_day_and_rejects_gaps():
    prices = generate_prices(n_days=600, seed=25)
    last = latest_features(prices)
    assert last.index[0] == prices.index[-1] and len(last) == 1
    broken = prices.copy()
    broken.iloc[-1, broken.columns.get_loc("ovx")] = np.nan
    with pytest.raises(ValueError):
        latest_features(broken)
