import numpy as np
import pandas as pd
import pytest

from oilfc import data
from oilfc.synthetic import generate_prices


@pytest.fixture
def cached(tmp_path):
    prices = generate_prices(n_days=200, seed=41)
    path = tmp_path / "prices.parquet"
    prices.to_parquet(path)
    return path, prices


def test_cache_is_used_without_network(cached, monkeypatch):
    path, prices = cached
    monkeypatch.setattr(data, "download_prices", lambda **kw: pytest.fail("should not download"))
    pd.testing.assert_frame_equal(data.load_prices(path), prices, check_freq=False)


def test_failed_refresh_falls_back_to_cache(cached, monkeypatch):
    path, prices = cached

    def boom(**kw):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(data, "download_prices", boom)
    out = data.load_prices(path, refresh=True)
    pd.testing.assert_frame_equal(out, prices, check_freq=False)


def test_degraded_refresh_does_not_overwrite_good_cache(cached, monkeypatch):
    path, prices = cached
    monkeypatch.setattr(data, "download_prices", lambda **kw: prices.drop(columns=["ovx"]))
    out = data.load_prices(path, refresh=True)
    assert "ovx" in out.columns
    assert "ovx" in pd.read_parquet(path).columns  # file on disk untouched


def test_older_refresh_does_not_overwrite_newer_cache(cached, monkeypatch):
    path, prices = cached
    monkeypatch.setattr(data, "download_prices", lambda **kw: prices.iloc[:-20])
    out = data.load_prices(path, refresh=True)
    assert out.index[-1] == prices.index[-1]


def test_good_refresh_replaces_cache(cached, monkeypatch):
    path, _ = cached
    newer = generate_prices(n_days=210, seed=41)
    monkeypatch.setattr(data, "download_prices", lambda **kw: newer)
    out = data.load_prices(path, refresh=True)
    assert out.index[-1] == newer.index[-1]
    assert pd.read_parquet(path).index[-1] == newer.index[-1]


def test_retry_settings_are_passed_through(cached, monkeypatch):
    path, prices = cached
    seen = {}

    def spy(**kw):
        seen.update(kw)
        return prices

    monkeypatch.setattr(data, "download_prices", spy)
    data.load_prices(path, refresh=True, retries=2, backoff=1.0)
    assert seen["retries"] == 2 and seen["backoff"] == 1.0


def test_first_download_with_no_cache_is_saved(tmp_path, monkeypatch):
    prices = generate_prices(n_days=200, seed=42)
    monkeypatch.setattr(data, "download_prices", lambda **kw: prices)
    path = tmp_path / "new" / "prices.parquet"
    data.load_prices(path)
    assert np.isfinite(pd.read_parquet(path)["wti"]).all()
