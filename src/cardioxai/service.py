"""Application layer: one patient assessment = validate -> predict -> explain -> stratify -> log.

The web page and the REST API both call AssessmentService.assess(), so the business
logic exists only once. Every stage is timed (telemetry used in the paper).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from . import config
from .explain import explain_patient
from .risk import stratify
from .storage import AssessmentRepository, StorageError
from .training import load_artifacts
from .validator import validate

log = logging.getLogger("cardioxai.service")


@dataclass
class AssessmentService:
    model: object = None
    card: dict = field(default_factory=dict)
    repository: AssessmentRepository | None = None
    _model_version_id: int | None = None

    @classmethod
    def from_disk(cls, with_storage: bool = True) -> "AssessmentService":
        model, card = load_artifacts()
        repo = AssessmentRepository() if with_storage else None
        svc = cls(model=model, card=card, repository=repo)
        if repo is not None:
            svc._model_version_id = repo.ensure_model_version(card["version"], card["threshold"], card["test_metrics"])
        return svc

    def assess(self, record: dict, explain: bool = True, store: bool = True) -> dict:
        t = {}
        t0 = time.perf_counter()
        X = validate(record)                                    # raises ValidationError
        t["validate_ms"] = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        prob = float(self.model.predict_proba(X)[:, 1][0])
        t["predict_ms"] = (time.perf_counter() - t1) * 1000

        explanation = None
        if explain:
            t2 = time.perf_counter()
            explanation = explain_patient(self.model, X)
            t["explain_ms"] = (time.perf_counter() - t2) * 1000

        risk = stratify(prob)
        threshold = float(self.card.get("threshold", 0.5))
        total_ms = (time.perf_counter() - t0) * 1000
        t["total_ms"] = total_ms

        result = {
            "probability": prob,
            "risk_level": risk["level"],
            "suggested_action": risk["action"],
            "screen_positive": prob >= threshold,
            "decision_threshold": threshold,
            "explanation": explanation,
            "model_version": self.card.get("version"),
            "timings_ms": t,
            "stored": False,
            "disclaimer": "Decision support only. The final clinical decision stays with the doctor.",
        }

        if store and self.repository is not None and explanation is not None:
            inputs = {f: X.iloc[0][f] for f in config.FEATURES}
            try:
                self.repository.save(self._model_version_id, inputs, prob, risk["level"],
                                     explanation["factors"], total_ms)
                result["stored"] = True
            except StorageError as e:          # graceful degradation: answer without logging
                log.error("assessment not stored: %s", e)
                result["storage_error"] = "The result could not be saved to the log (database unavailable)."
        return result


def sample_patient() -> dict:
    """A typical high-risk example used in the README, tests and the demo."""
    return {"Age": 58, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 140, "Cholesterol": 270,
            "FastingBS": 0, "RestingECG": "Normal", "MaxHR": 115, "ExerciseAngina": "Y",
            "Oldpeak": 2.0, "ST_Slope": "Flat"}


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj
