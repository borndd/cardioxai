# Database schema (SQLite, `data/cardioxai.db`)

```
model_version (1) ──< (N) assessment (1) ──< (11) assessment_factor
```

| Table | Key | Columns | Notes |
|---|---|---|---|
| `model_version` | `id` PK, `version` UNIQUE | created_at, threshold, metrics_json | one row per trained model |
| `assessment` | `id` PK, `model_version_id` FK | created_at, 11 clinical values, probability, risk_level, latency_ms | one row per assessment; CHECK constraints on probability and risk_level; indexes on created_at and model_version_id |
| `assessment_factor` | (`assessment_id`, `rank`) PK, `assessment_id` FK (ON DELETE CASCADE) | feature, contribution | the 11 SHAP contributions of one assessment, ordered by impact |

**Why this design.** The schema is in third normal form: model information is stored once
(not repeated in every assessment), and the explanation is a child table instead of a
JSON blob, so we can query e.g. "how often is ST_Slope the top factor?" with SQL.
No patient identifiers are stored (data protection by design).

**Scaling (100x data).** SQLite in WAL mode allows many readers and one writer; writes are
short single transactions. At 100x volume the indexes keep reads fast; if concurrent
writes become the bottleneck (see stress test), the same schema moves to PostgreSQL
without change because the repository class is the only code that touches SQL.
