import json
import shutil
from datetime import datetime, time
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

from oilfc import hub
from oilfc.forecaster import VolForecaster, file_sha256


# ------------------------------------------------------------------ fingerprints --------------
def test_save_records_the_model_fingerprint(trained_dir):
    meta = json.loads((trained_dir / "metadata.json").read_text())
    assert meta["model_sha256"] == file_sha256(trained_dir / "model.joblib")


def test_load_accepts_correct_pin_and_rejects_wrong_pin(trained_dir):
    good = file_sha256(trained_dir / "model.joblib")
    assert VolForecaster.load(trained_dir, expected_sha256=good.upper() + " ") is not None
    with pytest.raises(ValueError, match="pinned"):
        VolForecaster.load(trained_dir, expected_sha256="0" * 64)


def test_load_rejects_a_corrupted_model_file(trained_dir, tmp_path):
    copy = tmp_path / "art"
    shutil.copytree(trained_dir, copy)
    with open(copy / "model.joblib", "ab") as fh:
        fh.write(b"tampered")
    with pytest.raises(ValueError, match="metadata"):
        VolForecaster.load(copy)


def test_legacy_artifacts_without_a_recorded_hash_still_load_and_still_obey_a_pin(
    trained_dir, tmp_path
):
    copy = tmp_path / "legacy"
    shutil.copytree(trained_dir, copy)
    meta = json.loads((copy / "metadata.json").read_text())
    del meta["model_sha256"]
    (copy / "metadata.json").write_text(json.dumps(meta))
    assert VolForecaster.load(copy) is not None
    with pytest.raises(ValueError):
        VolForecaster.load(copy, expected_sha256="f" * 64)


# ------------------------------------------------------------------ model card ----------------
def test_model_card_is_complete_and_honest(trained_dir):
    meta = json.loads((trained_dir / "metadata.json").read_text())
    card = hub.build_model_card(meta, "me/repo", metrics_md="| a | b |", license="apache-2.0")
    assert card.startswith("---\nlibrary_name: scikit-learn\nlicense: apache-2.0")
    for needle in ("me/repo", meta["model_sha256"], "Not trading advice", "| a | b |", "pickle"):
        assert needle in card
    assert "WTI, OVX" in card and "TODO" not in card


def test_model_card_without_metrics_points_to_the_readme(trained_dir):
    meta = json.loads((trained_dir / "metadata.json").read_text())
    assert "oil-forecast-v2" in hub.build_model_card(meta, "me/repo")


def test_metrics_markdown_is_collected_from_report_files(tmp_path):
    (tmp_path / "metrics_volatility.md").write_text("| vol |\n")
    (tmp_path / "metrics_intervals.md").write_text("| int |\n")
    text = hub.load_metrics_markdown(tmp_path)
    assert "| vol |" in text and "| int |" in text
    assert hub.load_metrics_markdown(None) is None
    assert hub.load_metrics_markdown(tmp_path / "missing") is None


# ------------------------------------------------------------------ publish / download --------
class FakeApi:
    calls: ClassVar[list] = []
    uploaded: ClassVar[list] = []
    card: str = ""

    def __init__(self, token=None):
        FakeApi.token = token

    def create_repo(self, **kw):
        FakeApi.calls.append(("create_repo", kw))

    def upload_folder(self, **kw):
        folder = Path(kw["folder_path"])  # temp dir disappears afterwards, so capture it now
        FakeApi.uploaded = sorted(p.name for p in folder.iterdir())
        FakeApi.card = (folder / "README.md").read_text()
        FakeApi.calls.append(("upload_folder", kw))
        return SimpleNamespace(oid="abc123", commit_url="https://huggingface.co/me/repo/commit/abc123")


@pytest.fixture
def fake_hub(monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    FakeApi.calls = []
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    return FakeApi


def test_dry_run_touches_no_network(trained_dir, monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(
        huggingface_hub, "HfApi", lambda **kw: pytest.fail("dry run must not create a client")
    )
    r = hub.publish(trained_dir, "me/repo", dry_run=True)
    assert r["files"] == ["README.md", "calibration.npy", "metadata.json", "model.joblib"]
    assert r["dry_run"] is True and "revision" not in r


def test_publish_is_private_by_default_and_returns_the_pinned_revision(trained_dir, fake_hub):
    r = hub.publish(trained_dir, "me/repo", token="tok")
    kinds = [c[0] for c in fake_hub.calls]
    assert kinds == ["create_repo", "upload_folder"]
    assert fake_hub.calls[0][1]["private"] is True and fake_hub.calls[0][1]["exist_ok"] is True
    assert fake_hub.token == "tok"
    assert fake_hub.uploaded == ["README.md", "calibration.npy", "metadata.json", "model.joblib"]
    assert "me/repo" in fake_hub.card
    assert r["revision"] == "abc123" and r["private"] is True
    assert r["sha256"] == file_sha256(trained_dir / "model.joblib")


def test_public_must_be_requested_explicitly(trained_dir, fake_hub):
    hub.publish(trained_dir, "me/repo", private=False)
    assert fake_hub.calls[0][1]["private"] is False


def test_publish_refuses_incomplete_artifacts(trained_dir, tmp_path, fake_hub):
    copy = tmp_path / "incomplete"
    shutil.copytree(trained_dir, copy)
    (copy / "calibration.npy").unlink()
    with pytest.raises(FileNotFoundError):
        hub.publish(copy, "me/repo")
    assert fake_hub.calls == []  # nothing was sent


def test_download_passes_the_pinned_revision(trained_dir, monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    seen = {}

    def fake_snapshot(**kw):
        seen.update(kw)
        return str(trained_dir)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    path = hub.download("me/repo", revision="abc123", token="tok")
    assert path == trained_dir
    assert seen["revision"] == "abc123" and seen["repo_id"] == "me/repo"
    assert set(seen["allow_patterns"]) == set(hub.ARTIFACT_FILES)


# ------------------------------------------------------------------ API wiring -----------------
fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from oilfc.api.app import create_app


def _clock(prices):
    return lambda: datetime.combine(prices.index[-1].date(), time(12, 0))


def test_app_accepts_a_callable_artifact_provider(trained_dir, synthetic_prices):
    calls = []

    def provider():
        calls.append(1)
        return trained_dir

    app = create_app(provider, lambda refresh: synthetic_prices, clock=_clock(synthetic_prices))
    with TestClient(app) as c:
        assert c.get("/forecast/latest").status_code == 200
    assert calls == [1]  # fetched once, at startup, not per request


def test_pinned_hash_is_enforced_by_the_service_and_exposed_on_model(trained_dir, synthetic_prices):
    good = file_sha256(trained_dir / "model.joblib")
    with TestClient(create_app(trained_dir, lambda r: synthetic_prices, expected_sha256=good)) as c:
        assert c.get("/model").json()["model_sha256"] == good
    with TestClient(
        create_app(trained_dir, lambda r: synthetic_prices, expected_sha256="0" * 64)
    ) as c:
        assert c.get("/health").json()["model_loaded"] is False  # refused to load
        assert c.get("/forecast/latest").status_code == 503


def test_failing_artifact_download_degrades_to_503(synthetic_prices):
    def provider():
        raise RuntimeError("hub unreachable")

    with TestClient(create_app(provider, lambda r: synthetic_prices)) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.get("/forecast/latest").status_code == 503


def test_environment_configuration_selects_hub_and_pins(
    trained_dir, synthetic_prices, tmp_path, monkeypatch
):
    from oilfc import data
    from oilfc.api import main

    prices_path = tmp_path / "prices.parquet"
    synthetic_prices.to_parquet(prices_path)
    seen = {}

    def fake_download(repo, revision=None, **kw):
        seen.update(repo=repo, revision=revision)
        return trained_dir

    monkeypatch.setattr(hub, "download", fake_download)
    monkeypatch.setattr(data, "download_prices", lambda **kw: (_ for _ in ()).throw(RuntimeError()))
    monkeypatch.setenv("OILFC_PRICES_PATH", str(prices_path))
    monkeypatch.setenv("OILFC_HF_REPO", "me/repo")
    monkeypatch.setenv("OILFC_HF_REVISION", "abc123")
    monkeypatch.setenv("OILFC_MODEL_SHA256", file_sha256(trained_dir / "model.joblib"))
    with TestClient(main.build_default_app()) as c:
        assert c.get("/health").json()["model_loaded"] is True
    assert seen == {"repo": "me/repo", "revision": "abc123"}
