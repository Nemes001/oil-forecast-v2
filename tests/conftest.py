import pytest

from oilfc.forecaster import ForecasterConfig, VolForecaster
from oilfc.synthetic import generate_prices

SMALL_CONFIG = ForecasterConfig(
    assets=("ovx",), sigma_model="har", window=150, initial_train=600, refit_every=63
)


@pytest.fixture(scope="session")
def synthetic_prices():
    return generate_prices(n_days=3000, seed=51)


@pytest.fixture(scope="session")
def trained_dir(synthetic_prices, tmp_path_factory):
    """A small trained forecaster saved to disk, shared by tests that only need artifacts."""
    d = tmp_path_factory.mktemp("trained")
    VolForecaster.train(synthetic_prices, SMALL_CONFIG).save(d)
    return d
