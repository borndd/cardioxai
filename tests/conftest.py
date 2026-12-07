"""Shared fixtures: a small XGBoost model trained on the real dataset in a temp folder."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardioxai import config, data  # noqa: E402
from cardioxai.models import make_model  # noqa: E402
from cardioxai.service import AssessmentService, sample_patient  # noqa: E402
from cardioxai.storage import AssessmentRepository  # noqa: E402


@pytest.fixture(scope="session")
def dataset():
    return data.load_clean()


@pytest.fixture(scope="session")
def split(dataset):
    return data.split(dataset)


@pytest.fixture(scope="session")
def model(split):
    X_tr, _, y_tr, _ = split
    params = dict(config.XGB_DEFAULT, n_estimators=60)
    return make_model("xgb", xgb_params=params).fit(X_tr, y_tr)


@pytest.fixture()
def service(model, tmp_path):
    repo = AssessmentRepository(tmp_path / "test.db")
    card = {"version": "test", "threshold": 0.5, "test_metrics": {"auc": 0.0}}
    svc = AssessmentService(model=model, card=card, repository=repo)
    svc._model_version_id = repo.ensure_model_version("test", 0.5, {})
    return svc


@pytest.fixture()
def patient():
    return sample_patient()
