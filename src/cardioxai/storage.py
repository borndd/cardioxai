"""Data layer: anonymised SQLite log of assessments (used for the evaluation and audit).

Schema (3rd normal form, no patient identifiers):

  model_version(id PK, version UNIQUE, created_at, threshold, metrics_json)
  assessment(id PK, model_version_id FK -> model_version.id, created_at,
             age, sex, chest_pain_type, resting_bp, cholesterol, fasting_bs,
             resting_ecg, max_hr, exercise_angina, oldpeak, st_slope,
             probability, risk_level, latency_ms)
  assessment_factor(assessment_id FK -> assessment.id, rank, feature, contribution,
                    PRIMARY KEY (assessment_id, rank))

One model version has many assessments; one assessment has 11 explanation factors.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from . import config

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS model_version (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    version      TEXT    NOT NULL UNIQUE,
    created_at   TEXT    NOT NULL,
    threshold    REAL    NOT NULL,
    metrics_json TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS assessment (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    model_version_id INTEGER NOT NULL REFERENCES model_version(id),
    created_at       TEXT    NOT NULL,
    age REAL NOT NULL, sex TEXT NOT NULL, chest_pain_type TEXT NOT NULL,
    resting_bp REAL NOT NULL, cholesterol REAL, fasting_bs INTEGER NOT NULL,
    resting_ecg TEXT NOT NULL, max_hr REAL NOT NULL, exercise_angina TEXT NOT NULL,
    oldpeak REAL NOT NULL, st_slope TEXT NOT NULL,
    probability REAL NOT NULL CHECK (probability BETWEEN 0 AND 1),
    risk_level  TEXT NOT NULL CHECK (risk_level IN ('low', 'moderate', 'high')),
    latency_ms  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_assessment_created ON assessment(created_at);
CREATE INDEX IF NOT EXISTS ix_assessment_model ON assessment(model_version_id);
CREATE TABLE IF NOT EXISTS assessment_factor (
    assessment_id INTEGER NOT NULL REFERENCES assessment(id) ON DELETE CASCADE,
    rank          INTEGER NOT NULL,
    feature       TEXT    NOT NULL,
    contribution  REAL    NOT NULL,
    PRIMARY KEY (assessment_id, rank)
);
"""

COLUMNS = {"Age": "age", "Sex": "sex", "ChestPainType": "chest_pain_type", "RestingBP": "resting_bp",
           "Cholesterol": "cholesterol", "FastingBS": "fasting_bs", "RestingECG": "resting_ecg",
           "MaxHR": "max_hr", "ExerciseAngina": "exercise_angina", "Oldpeak": "oldpeak",
           "ST_Slope": "st_slope"}


class StorageError(RuntimeError):
    pass


class AssessmentRepository:
    """Thread-safe repository: one SQLite connection per thread, WAL journal mode."""

    def __init__(self, path: Path | str = config.DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=5.0)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    def ensure_model_version(self, version: str, threshold: float, metrics: dict) -> int:
        try:
            with self._conn() as c:
                c.execute("INSERT OR IGNORE INTO model_version(version, created_at, threshold, metrics_json) "
                          "VALUES (?, ?, ?, ?)", (version, _now(), threshold, json.dumps(metrics)))
                return c.execute("SELECT id FROM model_version WHERE version = ?", (version,)).fetchone()[0]
        except sqlite3.Error as e:
            raise StorageError(f"database error: {e}") from e

    def save(self, model_version_id: int, inputs: dict, probability: float, risk_level: str,
             factors: list[dict], latency_ms: float) -> int:
        cols = ["model_version_id", "created_at"] + list(COLUMNS.values()) + ["probability", "risk_level", "latency_ms"]
        vals = [model_version_id, _now()] + [_sql(inputs[f]) for f in COLUMNS] + [probability, risk_level, latency_ms]
        try:
            with self._conn() as c:
                cur = c.execute(f"INSERT INTO assessment({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", vals)
                aid = cur.lastrowid
                c.executemany("INSERT INTO assessment_factor(assessment_id, rank, feature, contribution) VALUES (?, ?, ?, ?)",
                              [(aid, r + 1, f["feature"], f["contribution"]) for r, f in enumerate(factors)])
                return aid
        except sqlite3.Error as e:
            raise StorageError(f"database error: {e}") from e

    def count(self) -> int:
        return self._conn().execute("SELECT COUNT(*) FROM assessment").fetchone()[0]

    def recent(self, limit: int = 20) -> list[dict]:
        cur = self._conn().execute(
            "SELECT a.id, a.created_at, a.probability, a.risk_level, a.latency_ms, m.version "
            "FROM assessment a JOIN model_version m ON m.id = a.model_version_id ORDER BY a.id DESC LIMIT ?", (limit,))
        keys = [d[0] for d in cur.description]
        return [dict(zip(keys, r)) for r in cur.fetchall()]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _sql(v):
    try:
        import math
        if isinstance(v, float) and math.isnan(v):
            return None
    except TypeError:
        pass
    if hasattr(v, "item"):
        return v.item()
    return v
