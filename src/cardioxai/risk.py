"""Risk stratifier: probability -> risk level and suggested next step."""
from __future__ import annotations

from . import config


def stratify(probability: float, low_max: float = config.LOW_MAX, high_min: float = config.HIGH_MIN) -> dict:
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    if probability < low_max:
        level = "low"
    elif probability > high_min:
        level = "high"
    else:
        level = "moderate"
    return {"level": level, "action": config.ACTIONS[level]}
