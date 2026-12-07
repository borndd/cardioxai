"""Model layer: preprocessing pipelines and the three compared classifiers.

All models are scikit-learn Pipelines (preprocess -> classifier), so exactly the same
transformation is applied in training, in the API and in the benchmarks.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

MODEL_NAMES = ["logreg", "rf", "xgb"]
MODEL_LABELS = {"logreg": "Logistic Regression", "rf": "Random Forest", "xgb": "XGBoost"}


def _onehot() -> OneHotEncoder:
    cats = [config.CATEGORIES[c] for c in config.CATEGORICAL]
    return OneHotEncoder(categories=cats, handle_unknown="ignore", sparse_output=False)


def make_preprocessor(kind: str, impute_cholesterol: bool = False) -> ColumnTransformer:
    """kind = 'xgb' keeps NaN (XGBoost learns a default direction for missing values);
    'logreg' imputes and standardises; 'rf' imputes.
    impute_cholesterol=True is the ablation variant that removes missingness information."""
    if kind == "xgb":
        if impute_cholesterol:
            num = Pipeline([("impute", SimpleImputer(strategy="median"))])
        else:
            num = "passthrough"
    elif kind == "logreg":
        num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    elif kind == "rf":
        num = Pipeline([("impute", SimpleImputer(strategy="median"))])
    else:
        raise ValueError(f"Unknown model kind: {kind}")
    return ColumnTransformer(
        [("num", num, config.NUMERIC),
         ("bin", "passthrough", config.BINARY),
         ("cat", _onehot(), config.CATEGORICAL)],
        verbose_feature_names_out=True,
    )


def load_xgb_params(models_dir: Path = config.MODELS_DIR) -> dict:
    """Tuned parameters if tuning was run, otherwise the MVP default."""
    path = Path(models_dir) / "xgb_params.json"
    params = dict(config.XGB_DEFAULT)
    if path.exists():
        params.update(json.loads(path.read_text())["params"])
    return params


def make_model(name: str, seed: int = config.SEED, xgb_params: dict | None = None,
               impute_cholesterol: bool = False, n_jobs: int = 1) -> Pipeline:
    if name == "logreg":
        clf = LogisticRegression(max_iter=2000, C=1.0)
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=n_jobs)
    elif name == "xgb":
        from xgboost import XGBClassifier
        params = dict(xgb_params or load_xgb_params())
        clf = XGBClassifier(**params, objective="binary:logistic", eval_metric="logloss",
                            tree_method="hist", random_state=seed, n_jobs=n_jobs)
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("prep", make_preprocessor(name, impute_cholesterol)), ("clf", clf)])


def encoded_groups(pipeline: Pipeline) -> tuple[list[str], np.ndarray]:
    """Map every encoded column back to its clinical variable.

    Returns (feature_names, group_index) where group_index[j] is the position in
    config.FEATURES of the clinical variable that encoded column j belongs to.
    Example: 'cat__ChestPainType_ASY' -> 'ChestPainType'.
    """
    names = list(pipeline.named_steps["prep"].get_feature_names_out())
    index = []
    for n in names:
        raw = n.split("__", 1)[1]
        match = None
        for i, feat in enumerate(config.FEATURES):
            if raw == feat or raw.startswith(feat + "_"):
                match = i
                break
        if match is None:
            raise ValueError(f"Cannot map encoded column {n} to a clinical variable")
        index.append(match)
    return names, np.array(index)
