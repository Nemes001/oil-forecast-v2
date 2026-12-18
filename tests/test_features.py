import numpy as np
import pandas as pd

from oilfc.features import TARGET, build_dataset, feature_columns, make_features
from oilfc.synthetic import generate_prices


def test_features_are_causal():
    """Features for rows < k must be identical whether or not future rows exist."""
    prices = generate_prices(n_days=800, seed=1)
    k = 600
    full = make_features(prices)
    truncated = make_features(prices.iloc[:k])
    pd.testing.assert_frame_equal(full.iloc[:k], truncated, check_exact=False, atol=1e-12)


def test_target_is_future_return():
    prices = generate_prices(n_days=800, seed=2)
    ds = build_dataset(prices)
    t = ds.index[100]
    expected = np.log(prices["wti"].shift(-1).loc[t] / prices["wti"].loc[t])
    assert np.isclose(ds.loc[t, TARGET], expected)
    assert TARGET not in feature_columns(ds) and "price" not in feature_columns(ds)


def test_negative_price_does_not_break_dataset():
    prices = generate_prices(n_days=800, seed=3)
    prices.iloc[400, prices.columns.get_loc("wti")] = -37.63
    ds = build_dataset(prices)
    assert np.isfinite(ds.to_numpy()).all()
    assert prices.index[400] not in ds.index
    assert len(ds) > 700  # one bad day must not wipe out months of data


def test_short_history_asset_is_reported_via_assets_arg():
    prices = generate_prices(n_days=800, seed=4)
    ds = build_dataset(prices, assets=["brent"])
    assert not any(c.startswith("dxy") for c in ds.columns)
