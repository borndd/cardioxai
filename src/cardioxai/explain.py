"""Explanation layer.

1. tree_shap(): exact SHAP values for the XGBoost model with the TreeSHAP algorithm
   (Lundberg et al., 2020) as built into XGBoost (`pred_contribs=True`).
   Values are in log-odds; for every patient  base + sum(values) = model output (margin).
2. aggregate(): sums the values of one-hot columns so the doctor sees ONE value per
   clinical variable (valid because SHAP values are additive).
3. permutation_shapley(): model-agnostic Monte Carlo Shapley estimate (Strumbelj and
   Kononenko, 2014). It is the BASELINE explanation method in the benchmarks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from . import config
from .models import encoded_groups

EPS = 1e-12


def _booster_and_matrix(pipeline: Pipeline, X: pd.DataFrame):
    import xgboost as xgb
    X_enc = pipeline.named_steps["prep"].transform(X[config.FEATURES])
    booster = pipeline.named_steps["clf"].get_booster()
    return booster, xgb.DMatrix(np.asarray(X_enc, dtype=float))


def tree_shap(pipeline: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact TreeSHAP values per ENCODED column.

    Returns (values[n, d], base[n], margin[n]) where margin is the model's log-odds output.
    """
    booster, dmat = _booster_and_matrix(pipeline, X)
    contrib = booster.predict(dmat, pred_contribs=True)       # shape (n, d + 1); last = bias
    margin = booster.predict(dmat, output_margin=True)
    return contrib[:, :-1], contrib[:, -1], margin


def aggregate(values: np.ndarray, pipeline: Pipeline) -> np.ndarray:
    """Sum encoded-column values into the 11 clinical variables (n, 11)."""
    _, groups = encoded_groups(pipeline)
    out = np.zeros((values.shape[0], len(config.FEATURES)))
    for j, g in enumerate(groups):
        out[:, g] += values[:, j]
    return out


def additivity_error(values: np.ndarray, base: np.ndarray, margin: np.ndarray) -> np.ndarray:
    """|base + sum(values) - model output| per patient (should be ~1e-6 or smaller)."""
    return np.abs(base + values.sum(axis=1) - margin)


def explain_patient(pipeline: Pipeline, X_one: pd.DataFrame) -> dict:
    """Explanation of ONE patient, aggregated to clinical variables, sorted by impact."""
    values, base, margin = tree_shap(pipeline, X_one)
    agg = aggregate(values, pipeline)[0]
    order = np.argsort(-np.abs(agg))
    factors = [{"feature": config.FEATURES[i],
                "value": _display_value(X_one.iloc[0][config.FEATURES[i]]),
                "contribution": float(agg[i])} for i in order]
    return {"base_logit": float(base[0]), "logit": float(margin[0]),
            "additivity_error": float(additivity_error(values, base, margin)[0]),
            "factors": factors}


def _display_value(v):
    if isinstance(v, (float, np.floating)) and np.isnan(v):
        return "unknown"
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def global_importance(pipeline: Pipeline, X: pd.DataFrame) -> pd.Series:
    """Mean |SHAP| per clinical variable over a set of patients, largest first."""
    values, _, _ = tree_shap(pipeline, X)
    agg = aggregate(values, pipeline)
    return pd.Series(np.abs(agg).mean(axis=0), index=config.FEATURES).sort_values(ascending=False)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def permutation_shapley(pipeline: Pipeline, x: pd.DataFrame, background: pd.DataFrame,
                        n_permutations: int = 100, seed: int = 0) -> np.ndarray:
    """Model-agnostic Monte Carlo Shapley values (log-odds) for ONE patient.

    For each of M random feature orders and a random background patient z, the features
    of z are replaced one by one with those of x; the change in the model output when a
    feature is switched is that feature's marginal contribution. The average over the M
    orders estimates its Shapley value. Cost: M * (F + 1) model evaluations.
    """
    rng = np.random.default_rng(seed)
    F = len(config.FEATURES)
    xv = x[config.FEATURES].iloc[0].to_numpy(dtype=object)
    bg = background[config.FEATURES].to_numpy(dtype=object)
    rows = np.empty((n_permutations * (F + 1), F), dtype=object)
    perms = np.empty((n_permutations, F), dtype=int)
    for m in range(n_permutations):
        perm = rng.permutation(F)
        perms[m] = perm
        z = bg[rng.integers(len(bg))].copy()
        rows[m * (F + 1)] = z
        for k, f in enumerate(perm, start=1):
            z[f] = xv[f]
            rows[m * (F + 1) + k] = z
    frame = pd.DataFrame(rows, columns=config.FEATURES)
    for col in config.NUMERIC:
        frame[col] = frame[col].astype(float)
    frame["FastingBS"] = frame["FastingBS"].astype(int)
    out = _logit(pipeline.predict_proba(frame)[:, 1]).reshape(n_permutations, F + 1)
    phi = np.zeros(F)
    for m in range(n_permutations):
        deltas = np.diff(out[m])
        phi[perms[m]] += deltas
    return phi / n_permutations
