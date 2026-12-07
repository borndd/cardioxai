"""Offline training pipeline: (optional) tune XGBoost, choose the decision threshold,
train the final model, evaluate it once on the held-out test set, save the artifacts.

    python manage.py train            # use default or previously tuned parameters
    python manage.py train --tune 50  # Optuna search with 50 trials first
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import config, data
from .metrics import classification_metrics
from .models import load_xgb_params, make_model


def tune_xgb(X_train, y_train, n_trials: int = 50, seed: int = config.SEED) -> dict:
    """Bayesian search (Optuna TPE) of XGBoost hyper-parameters, objective = mean CV ROC-AUC."""
    import optuna
    from sklearn.model_selection import cross_val_score

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 800, step=50),
            max_depth=trial.suggest_int("max_depth", 2, 6),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        )
        model = make_model("xgb", seed=seed, xgb_params=params)
        return cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc").mean()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    out = {"params": study.best_params, "cv_auc": study.best_value, "n_trials": n_trials,
           "trials": [{"number": t.number, "value": t.value, **t.params} for t in study.trials]}
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (config.MODELS_DIR / "xgb_params.json").write_text(json.dumps(out, indent=2))
    return out


def choose_threshold(y_true: np.ndarray, proba: np.ndarray, target_recall: float = config.TARGET_RECALL) -> float:
    """Highest threshold whose recall on the out-of-fold predictions is >= target.
    (A higher threshold = fewer false alarms, so we take the highest one that still
    catches the required share of sick patients.)"""
    candidates = np.unique(np.round(proba, 4))[::-1]
    pos = y_true == 1
    for t in candidates:
        if (proba[pos] >= t).mean() >= target_recall:
            return float(t)
    return 0.5


def train(tune_trials: int = 0, seed: int = config.SEED) -> dict:
    df = data.load_clean()
    X_tr, X_te, y_tr, y_te = data.split(df, seed=seed)
    tuning = tune_xgb(X_tr, y_tr, tune_trials, seed) if tune_trials > 0 else None
    params = load_xgb_params()

    # threshold from 5-fold out-of-fold predictions on the TRAINING set only (no test leakage)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = cross_val_predict(make_model("xgb", seed, params), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    threshold = choose_threshold(y_tr.to_numpy(), oof)

    model = make_model("xgb", seed, params)
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    train_s = time.perf_counter() - t0

    proba = model.predict_proba(X_te)[:, 1]
    test = classification_metrics(y_te.to_numpy(), proba, threshold)
    card = {
        "version": "xgb-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algorithm": "XGBoost (binary:logistic, hist)",
        "params": params,
        "threshold": threshold,
        "cv_oof_auc": float(roc_auc_score(y_tr, oof)),
        "test_metrics": test,
        "train_seconds": train_s,
        "train_size": int(len(X_tr)), "test_size": int(len(X_te)),
        "dataset": data.describe(df),
        "seed": seed, "python": platform.python_version(),
        "tuning": None if tuning is None else {"cv_auc": tuning["cv_auc"], "n_trials": tuning["n_trials"]},
        "intended_use": "Research prototype for decision support only; not a medical device.",
    }
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODELS_DIR / "model.joblib")
    (config.MODELS_DIR / "model_card.json").write_text(json.dumps(card, indent=2))
    return card


def load_artifacts(models_dir: Path = config.MODELS_DIR):
    models_dir = Path(models_dir)
    path = models_dir / "model.joblib"
    if not path.exists():
        raise FileNotFoundError("No trained model found. Run:  python manage.py train")
    return joblib.load(path), json.loads((models_dir / "model_card.json").read_text())
