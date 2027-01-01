import sys

import numpy as np
import pandas as pd
import pytest

from oilfc import tracking
from oilfc.synthetic import generate_prices


def test_flatten_metrics_names_and_skips_unstorable_values():
    table = pd.DataFrame(
        {"rmse": [0.5, np.nan], "note": ["x", "y"], "n": [10, 20]}, index=["a", "b"]
    )
    flat = tracking.flatten_metrics({"vol": table})
    assert flat == {"vol.a.rmse": 0.5, "vol.a.n": 10.0, "vol.b.n": 20.0}


def test_data_fingerprint_is_stable_and_detects_changes():
    prices = generate_prices(n_days=300, seed=61)
    a = tracking.data_fingerprint(prices)
    assert a == tracking.data_fingerprint(prices.copy())
    changed = prices.copy()
    changed.iloc[100, 0] += 0.01
    assert tracking.data_fingerprint(changed)["data_hash"] != a["data_hash"]
    assert a["data_rows"] == 300 and a["data_columns"].startswith("wti")


def test_missing_mlflow_gives_an_actionable_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)  # makes `import mlflow` fail
    with pytest.raises(ImportError, match=r"\.\[track\]"):
        tracking.track_run("e", "r", {}, {})


def test_git_info_never_crashes(monkeypatch):
    def boom(*a, **k):
        raise OSError("no git")

    monkeypatch.setattr(tracking.subprocess, "run", boom)
    assert tracking.git_info() == {"git_commit": "unknown", "git_dirty": "unknown"}


def test_track_run_records_params_metrics_tags_and_artifacts(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)  # keep mlruns/ out of the project
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "metrics.md").write_text("| table |")

    table = pd.DataFrame({"rmse": [0.4, 0.5]}, index=["har", "naive"])
    run_id = tracking.track_run(
        "exp", "run1", {"horizon": 5}, {"vol": table},
        artifact_dir=reports, prices=generate_prices(n_days=300, seed=62), tracking_uri=uri,
    )
    mlflow.set_tracking_uri(uri)
    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_id)
    assert run.info.run_name == "run1" and run.info.status == "FINISHED"
    assert run.data.params["horizon"] == "5" and run.data.params["data_rows"] == "300"
    assert run.data.metrics["vol.har.rmse"] == pytest.approx(0.4)
    assert "git_commit" in run.data.tags
    assert [a.path for a in client.list_artifacts(run_id)] == ["metrics.md"]
