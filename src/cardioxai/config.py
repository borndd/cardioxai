"""Central configuration: feature schema, valid ranges, risk thresholds, paths, seeds.

Everything that more than one module needs lives here, so the training pipeline,
the API, the web page and the benchmarks always use the same definitions.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = Path(os.environ.get("CARDIOXAI_DATA", ROOT / "data" / "heart.csv"))
MODELS_DIR = Path(os.environ.get("CARDIOXAI_MODELS", ROOT / "models"))
RESULTS_DIR = Path(os.environ.get("CARDIOXAI_RESULTS", ROOT / "results"))
DB_PATH = Path(os.environ.get("CARDIOXAI_DB", ROOT / "data" / "cardioxai.db"))
LOG_DIR = Path(os.environ.get("CARDIOXAI_LOGS", ROOT / "logs"))

SEED = 42
TEST_SIZE = 0.20
TARGET = "HeartDisease"

NUMERIC = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
BINARY = ["FastingBS"]                     # already 0/1
CATEGORICAL = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
FEATURES = ["Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol", "FastingBS",
            "RestingECG", "MaxHR", "ExerciseAngina", "Oldpeak", "ST_Slope"]

CATEGORIES = {
    "Sex": ["M", "F"],
    "ChestPainType": ["TA", "ATA", "NAP", "ASY"],
    "RestingECG": ["Normal", "ST", "LVH"],
    "ExerciseAngina": ["N", "Y"],
    "ST_Slope": ["Up", "Flat", "Down"],
}


@dataclass(frozen=True)
class Range:
    low: float
    high: float
    unit: str


# Clinically plausible input ranges used by the validator (not the training data range).
RANGES = {
    "Age": Range(18, 100, "years"),
    "RestingBP": Range(80, 220, "mm Hg"),
    "Cholesterol": Range(85, 610, "mg/dl"),
    "MaxHR": Range(60, 220, "bpm"),
    "Oldpeak": Range(-3.0, 7.0, "mm"),
    "FastingBS": Range(0, 1, ""),
}

# Values that are physically impossible and mean "not measured" in the dataset.
MISSING_ZERO = ["RestingBP", "Cholesterol"]
OPTIONAL = ["Cholesterol"]                  # the form allows "unknown" only for these

# Risk levels (probability of heart disease).
LOW_MAX = 0.30
HIGH_MIN = 0.70
ACTIONS = {
    "low": "Routine follow-up; advise on lifestyle risk factors.",
    "moderate": "Order further non-invasive tests (e.g. exercise ECG, echocardiography).",
    "high": "Refer to a cardiologist for further assessment.",
}

# Performance targets from the approved proposal (used in reports, not in the model).
TARGET_AUC = 0.92
TARGET_RECALL = 0.90
TARGET_EXPLAIN_SECONDS = 1.0

# Default XGBoost setting of the MVP; tuning overwrites it via models/xgb_params.json.
XGB_DEFAULT = dict(n_estimators=300, max_depth=3, learning_rate=0.05,
                   subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, reg_alpha=0.0)
