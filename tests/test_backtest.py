from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from oilfc.backtest import WalkForwardConfig, walk_forward
from oilfc.evaluate import evaluate
from oilfc.features import build_dataset
from oilfc.models import make_model
from oilfc.models.base import BaseModel
from oilfc.synthetic import generate_prices


class SpyModel(BaseModel):
    """Records exactly what the harness hands to fit/predict."""

    name = "spy"
    log: ClassVar[list] = []

    def fit(self, X, y):
        self.train_last = X.index.max()
        self.train_len = len(X)
        self.has_target = "y" in X.columns
        return self

    def predict(self, X):
        SpyModel.log.append((self.train_last, X.index.min(), self.has_target, self.train_len))
        return np.zeros(len(X))


def test_no_train_test_overlap_and_no_target_in_features():
    ds = build_dataset(generate_prices(n_days=2000, seed=5))
    SpyModel.log = []
    cfg = WalkForwardConfig(initial_train_size=500, refit_every=21)
    out = walk_forward(ds, SpyModel, cfg)
    assert len(SpyModel.log) > 10
    for train_last, test_first, has_target, _ in SpyModel.log:
        assert train_last < test_first
        assert not has_target
    assert len(out) == len(ds) - 500
    assert out["y_pred"].notna().all()


def test_gap_purges_overlapping_labels():
    ds = build_dataset(generate_prices(n_days=1500, seed=6))
    SpyModel.log = []
    cfg = WalkForwardConfig(initial_train_size=400, refit_every=21, gap=4)
    walk_forward(ds, SpyModel, cfg)
    pos = {d: i for i, d in enumerate(ds.index)}
    for train_last, test_first, _, _ in SpyModel.log:
        assert pos[test_first] - pos[train_last] >= 5  # gap of 4 rows between them


def test_rolling_window_caps_training_size():
    ds = build_dataset(generate_prices(n_days=1500, seed=7))
    SpyModel.log = []
    cfg = WalkForwardConfig(initial_train_size=500, refit_every=21, train_window=300)
    walk_forward(ds, SpyModel, cfg)
    assert all(train_len <= 300 for *_, train_len in SpyModel.log)


def _run(ar_coef: float, seed: int) -> pd.DataFrame:
    ds = build_dataset(generate_prices(n_days=6500, seed=seed, ar_coef=ar_coef))
    cfg = WalkForwardConfig(initial_train_size=1260, refit_every=21)
    results = {n: walk_forward(ds, lambda n=n: make_model(n), cfg) for n in ["naive", "ridge"]}
    return evaluate(results)


def test_harness_finds_no_edge_in_random_walk():
    table = _run(ar_coef=0.0, seed=11)
    assert table.loc["ridge", "r2_oos_vs_naive"] < 0.01
    assert table.loc["ridge", "dm_pvalue"] > 0.01 or table.loc["ridge", "dm_stat"] > 0


def test_harness_detects_planted_signal():
    table = _run(ar_coef=0.25, seed=12)
    assert table.loc["ridge", "r2_oos_vs_naive"] > 0.02
    assert table.loc["ridge", "dm_stat"] < 0 and table.loc["ridge", "dm_pvalue"] < 0.01


def test_evaluate_requires_benchmark():
    ds = build_dataset(generate_prices(n_days=1500, seed=8))
    cfg = WalkForwardConfig(initial_train_size=500)
    res = {"ridge": walk_forward(ds, lambda: make_model("ridge"), cfg)}
    with pytest.raises(KeyError):
        evaluate(res)
