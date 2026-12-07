import numpy as np
import pandas as pd

from cardioxai import config, data
from cardioxai.explain import additivity_error, aggregate, explain_patient, permutation_shapley, tree_shap
from cardioxai.models import encoded_groups
from cardioxai.risk import stratify
from cardioxai.training import choose_threshold


def test_dataset_cleaning(dataset):
    assert len(dataset) == 918
    assert dataset["Cholesterol"].isna().sum() == 172          # zeros became missing
    assert (dataset["Cholesterol"] == 0).sum() == 0


def test_stratified_split(split):
    X_tr, X_te, y_tr, y_te = split
    assert (len(X_tr), len(X_te)) == (734, 184)
    assert abs(y_tr.mean() - y_te.mean()) < 0.01


def test_encoding_maps_back_to_11_variables(model):
    names, groups = encoded_groups(model)
    assert len(names) == 20
    assert sorted(set(groups)) == list(range(len(config.FEATURES)))


def test_shap_additivity_on_test_set(model, split):
    _, X_te, _, _ = split
    values, base, margin = tree_shap(model, X_te)
    assert additivity_error(values, base, margin).max() < 1e-3
    agg = aggregate(values, model)
    assert agg.shape == (len(X_te), 11)
    np.testing.assert_allclose(agg.sum(1), values.sum(1), atol=1e-6)


def test_explain_patient_sorted(model, split):
    _, X_te, _, _ = split
    exp = explain_patient(model, X_te.iloc[[0]])
    mags = [abs(f["contribution"]) for f in exp["factors"]]
    assert mags == sorted(mags, reverse=True) and len(mags) == 11


def test_permutation_shapley_runs(model, split):
    X_tr, X_te, _, _ = split
    phi = permutation_shapley(model, X_te.iloc[[0]], X_tr.sample(30, random_state=0), n_permutations=20)
    assert phi.shape == (11,) and np.isfinite(phi).all()


def test_risk_levels():
    assert stratify(0.10)["level"] == "low"
    assert stratify(0.30)["level"] == "moderate"
    assert stratify(0.70)["level"] == "moderate"
    assert stratify(0.71)["level"] == "high"


def test_threshold_reaches_target_recall():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.2, 500), 0, 1)
    t = choose_threshold(y, p, 0.9)
    assert (p[y == 1] >= t).mean() >= 0.9
