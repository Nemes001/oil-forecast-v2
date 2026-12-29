import json
import logging
import shutil
from datetime import datetime, time, timedelta

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from oilfc.api.app import create_app
from oilfc.forecaster import ForecasterConfig, VolForecaster
from oilfc.synthetic import generate_prices

CONFIG = ForecasterConfig(
    assets=("ovx",), sigma_model="har", window=150, initial_train=600, refit_every=63
)


@pytest.fixture(scope="module")
def prices():
    return generate_prices(n_days=3000, seed=31)


@pytest.fixture(scope="module")
def artifact_dir(prices, tmp_path_factory):
    d = tmp_path_factory.mktemp("artifacts")
    VolForecaster.train(prices, CONFIG).save(d)
    return d


def fixed_clock(day):
    return lambda: datetime.combine(day, time(12, 0))


def make_client(artifact_dir, prices, **kwargs):
    kwargs.setdefault("clock", fixed_clock(prices.index[-1].date() + timedelta(days=1)))
    app = create_app(artifact_dir, lambda refresh: prices, **kwargs)
    return TestClient(app)


# ---------------------------------------------------------------- forecaster (no web) ---------
def test_calibration_scores_are_out_of_sample_and_sane(artifact_dir):
    f = VolForecaster.load(artifact_dir)
    assert len(f.scores) == CONFIG.window
    assert np.isfinite(f.scores).all() and (f.scores >= 0).all()


def test_save_load_roundtrip_gives_identical_forecast(prices, artifact_dir):
    fresh = VolForecaster.train(prices, CONFIG)
    loaded = VolForecaster.load(artifact_dir)
    a, b = fresh.forecast(prices), loaded.forecast(prices)
    assert a.daily_vol == pytest.approx(b.daily_vol)
    assert a.lower_price == pytest.approx(b.lower_price)


def test_forecast_rejects_prices_missing_required_asset(artifact_dir, prices):
    f = VolForecaster.load(artifact_dir)
    with pytest.raises(ValueError):
        f.forecast(prices.drop(columns=["ovx"]))


def test_load_fails_clearly_when_artifacts_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        VolForecaster.load(tmp_path)


# ---------------------------------------------------------------- API happy paths -------------
def test_health_reports_model_and_data(artifact_dir, prices):
    with make_client(artifact_dir, prices) as c:
        body = c.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["data_as_of"] == str(prices.index[-1].date())


def test_latest_forecast_schema_and_internal_consistency(artifact_dir, prices):
    with make_client(artifact_dir, prices) as c:
        r = c.get("/forecast/latest")
    assert r.status_code == 200
    body = r.json()
    iv = body["next_day_interval"]
    assert iv["lower_price"] < body["last_close"] < iv["upper_price"]
    assert iv["confidence"] == pytest.approx(0.90)
    assert iv["lower_return_pct"] == pytest.approx(-iv["upper_return_pct"], abs=1e-3)
    expected_upper = body["last_close"] * np.exp(iv["upper_return_pct"] / 100)
    assert iv["upper_price"] == pytest.approx(expected_upper, abs=0.02)
    assert body["annualised_vol_pct"] == pytest.approx(body["daily_vol_pct"] * np.sqrt(252), rel=0.01)
    assert body["stale"] is False and body["data_age_days"] == 1


def test_lower_alpha_gives_wider_interval(artifact_dir, prices):
    widths = {}
    with make_client(artifact_dir, prices) as c:
        for alpha in (0.05, 0.10, 0.30):
            iv = c.get("/forecast/latest", params={"alpha": alpha}).json()["next_day_interval"]
            widths[alpha] = iv["upper_price"] - iv["lower_price"]
    assert widths[0.05] > widths[0.10] > widths[0.30]


def test_model_endpoint_exposes_training_metadata(artifact_dir, prices):
    with make_client(artifact_dir, prices) as c:
        body = c.get("/model").json()
    assert body["sigma_model"] == "har" and body["assets"] == ["ovx"]
    assert body["n_calibration_scores"] == CONFIG.window


# ---------------------------------------------------------------- input validation ------------
@pytest.mark.parametrize("alpha", ["0.9", "0.001", "abc", "-1"])
def test_bad_alpha_is_rejected_with_422(artifact_dir, prices, alpha):
    with make_client(artifact_dir, prices) as c:
        assert c.get("/forecast/latest", params={"alpha": alpha}).status_code == 422


# ---------------------------------------------------------------- staleness -------------------
def test_stale_flag_flips_when_data_is_old(artifact_dir, prices):
    last = prices.index[-1].date()
    with make_client(artifact_dir, prices, clock=fixed_clock(last + timedelta(days=30))) as c:
        body = c.get("/forecast/latest").json()
    assert body["stale"] is True and body["data_age_days"] == 30


# ---------------------------------------------------------------- failure modes ---------------
def test_missing_artifacts_degrade_to_503_not_a_crash(tmp_path, prices):
    with make_client(tmp_path / "nothing_here", prices) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.get("/forecast/latest").status_code == 503
        assert c.get("/model").status_code == 503


def test_startup_falls_back_to_cached_prices_when_refresh_fails(artifact_dir, prices):
    def loader(refresh):
        if refresh:
            raise RuntimeError("rate limited")
        return prices

    app = create_app(artifact_dir, loader, clock=fixed_clock(prices.index[-1].date()))
    with TestClient(app) as c:
        assert c.get("/forecast/latest").status_code == 200


def test_no_prices_at_all_gives_503(artifact_dir, prices):
    def loader(refresh):
        raise RuntimeError("nothing")

    with TestClient(create_app(artifact_dir, loader)) as c:
        assert c.get("/forecast/latest").status_code == 503
        assert c.get("/health").json()["data_as_of"] is None


# ---------------------------------------------------------------- /refresh security -----------
def test_refresh_is_disabled_without_a_configured_token(artifact_dir, prices):
    with make_client(artifact_dir, prices) as c:
        assert c.post("/refresh").status_code == 404


def test_refresh_rejects_missing_or_wrong_token(artifact_dir, prices):
    with make_client(artifact_dir, prices, admin_token="s3cret") as c:
        assert c.post("/refresh").status_code == 403
        assert c.post("/refresh", headers={"x-admin-token": "nope"}).status_code == 403


def test_refresh_with_token_replaces_prices(artifact_dir, prices):
    holder = {"prices": prices.iloc[:-10]}
    app = create_app(artifact_dir, lambda refresh: holder["prices"], admin_token="s3cret")
    with TestClient(app) as c:
        before = c.get("/health").json()["data_as_of"]
        holder["prices"] = prices
        r = c.post("/refresh", headers={"x-admin-token": "s3cret"})
        after = c.get("/health").json()["data_as_of"]
    assert r.status_code == 200
    assert before == str(prices.index[-11].date()) and after == str(prices.index[-1].date())


def test_failed_refresh_returns_502_and_keeps_old_data(artifact_dir, prices):
    state = {"fail": False}

    def loader(refresh):
        if refresh and state["fail"]:
            raise RuntimeError("upstream down")
        return prices

    with TestClient(create_app(artifact_dir, loader, admin_token="s3cret")) as c:
        state["fail"] = True
        assert c.post("/refresh", headers={"x-admin-token": "s3cret"}).status_code == 502
        assert c.get("/forecast/latest").status_code == 200  # still serving the old data


def test_warns_when_serving_with_a_different_sklearn_version(artifact_dir, prices, tmp_path, caplog):
    copy = tmp_path / "art"
    shutil.copytree(artifact_dir, copy)
    meta_path = copy / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["sklearn"] = "0.0.1"
    meta_path.write_text(json.dumps(meta))
    with caplog.at_level(logging.WARNING, logger="oilfc.api"), make_client(copy, prices):
        pass
    assert any("scikit-learn" in rec.message for rec in caplog.records)


def test_root_redirects_to_docs(artifact_dir, prices):
    with make_client(artifact_dir, prices) as c:
        r = c.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/docs"
