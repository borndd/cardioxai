"""Input validation: turns a raw patient record (dict from the form or the API) into a
clean one-row DataFrame, or raises ValidationError with one message per wrong field."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import config


class ValidationError(ValueError):
    def __init__(self, errors: dict[str, str]):
        self.errors = errors
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))


_UNKNOWN = {None, "", "unknown", "null", "nan"}


def _is_unknown(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in _UNKNOWN
    if v is None:
        return True
    return isinstance(v, float) and math.isnan(v)


def validate(record: dict) -> pd.DataFrame:
    if not isinstance(record, dict):
        raise ValidationError({"_": "patient data must be a JSON object"})
    errors: dict[str, str] = {}
    row: dict = {}

    for f in config.FEATURES:
        if f not in record:
            if f in config.OPTIONAL:
                row[f] = np.nan
                continue
            errors[f] = "missing"
            continue
        v = record[f]

        if f in config.CATEGORICAL:
            allowed = config.CATEGORIES[f]
            match = next((a for a in allowed if isinstance(v, str) and v.strip().lower() == a.lower()), None)
            if match is None:
                errors[f] = f"must be one of {allowed}"
            else:
                row[f] = match
            continue

        if _is_unknown(v):
            if f in config.OPTIONAL:
                row[f] = np.nan
            else:
                errors[f] = "is required"
            continue
        try:
            num = float(v)
        except (TypeError, ValueError):
            errors[f] = "must be a number"
            continue
        if math.isnan(num) or math.isinf(num):
            errors[f] = "must be a finite number"
            continue
        if f == "Cholesterol" and num == 0:
            row[f] = np.nan          # 0 means "not measured", same as in training
            continue
        r = config.RANGES[f]
        if f == "FastingBS":
            if num not in (0.0, 1.0):
                errors[f] = "must be 0 or 1"
                continue
            row[f] = int(num)
            continue
        if not (r.low <= num <= r.high):
            errors[f] = f"must be between {r.low:g} and {r.high:g} {r.unit}".rstrip()
            continue
        row[f] = num

    extra = [k for k in record if k not in config.FEATURES]
    if extra:
        errors["_"] = f"unknown fields: {extra}"
    if errors:
        raise ValidationError(errors)
    df = pd.DataFrame([row], columns=config.FEATURES)
    for c in config.NUMERIC:
        df[c] = df[c].astype(float)
    df["FastingBS"] = df["FastingBS"].astype(int)
    return df
