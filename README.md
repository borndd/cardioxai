# CardioXAI

Explainable machine-learning web platform for patient-level heart-disease risk assessment.
Final project for *Scientific Research and Communication* (4-SRC-10-804), Central Asian University.
Author: Diyorbek Ismoilov (ID 250487), team www.

> Research prototype for decision support only. It is **not** a medical device and must not be used to diagnose patients.

## What it does

A doctor enters 11 routine clinical values (age, sex, chest-pain type, resting blood pressure,
cholesterol, fasting blood sugar, resting ECG, max heart rate, exercise angina, Oldpeak, ST slope).
CardioXAI returns:

- the probability of heart disease (XGBoost),
- a risk level (low < 0.30, moderate, high > 0.70) and a suggested action,
- a patient-level explanation: the exact TreeSHAP contribution of each of the 11 clinical variables
  (one-hot columns are summed back to their variable),
- a PDF report. Each assessment is stored in an anonymised SQLite log.

## Architecture

```
Streamlit page (app/)      Benchmark harness (benchmarks/)
          \                       /
           HTTP JSON  /api/v1/...            <- Flask REST API (src/cardioxai/api.py)
                 |
        AssessmentService (service.py)
        |-- validator.py   input checks (ranges, categories, 0 = missing)
        |-- models.py      sklearn Pipeline: one-hot + XGBoost
        |-- explain.py     TreeSHAP (pred_contribs) + aggregation 20 -> 11, permutation-Shapley baseline
        |-- risk.py        risk level + action
        `-- storage.py     SQLite (3NF): model_version, assessment, assessment_factor
Offline: training.py (Optuna tuning, recall-oriented threshold, model card)
```

API endpoints: `GET /api/v1/health`, `GET /api/v1/model`, `GET /api/v1/metrics`,
`GET /api/v1/assessments`, `POST /api/v1/assess` (`?explain=false` to skip the explanation).
Errors return JSON with a status code: 400 invalid input (one message per field), 413 body too large,
415 not JSON, 404 unknown route, 500 unexpected error with an `error_id` (the server keeps running).
The database schema is in `docs/schema.md`.

## Requirements

- Python 3.10–3.13, about 1 GB free disk space
- Windows, macOS or Linux

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python manage.py test               # unit + integration tests
python manage.py train --tune 50    # tune XGBoost (50 Optuna trials), train, write models/
python manage.py serve              # terminal 1: REST API on http://127.0.0.1:8000
python manage.py ui                 # terminal 2: web page (opens in the browser)
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/assess -H "Content-Type: application/json" -d "{\"Age\":54,\"Sex\":\"M\",\"ChestPainType\":\"ASY\",\"RestingBP\":140,\"Cholesterol\":239,\"FastingBS\":0,\"RestingECG\":\"Normal\",\"MaxHR\":120,\"ExerciseAngina\":\"Y\",\"Oldpeak\":1.5,\"ST_Slope\":\"Flat\"}"
```

## Reproduce the paper's results

```bash
python manage.py bench          # all experiments E1–E5 (about 30–60 min)
python manage.py bench --quick  # smoke test (2–3 min), NOT for the paper
python manage.py bench --only e4  # one experiment
python manage.py stress-live    # live stress test with a console dashboard (demo)
```

| Experiment | Question | Output |
|---|---|---|
| E1 | LR vs RF vs XGBoost over 30 repeated splits, Wilcoxon test | `results/raw/e1_models.csv` |
| E2 | TreeSHAP vs permutation Shapley: latency, additivity, agreement | `e2_*.csv` |
| E3 | Deployed API at normal load, with/without explanation | `e3_performance.csv` |
| E4 | Load ramp 1→256 clients, breaking point, recovery | `e4_stress_*.csv` |
| E5 | Ablation (cholesterol missingness), fault injection, threshold and M sweeps | `e5*.csv` |

Every run writes raw telemetry to `results/raw/`, figures to `results/figures/`, the test environment to
`results/environment.json`, and LaTeX tables plus `numbers.tex` to `paper/generated/`.
The paper (`paper/main.tex`) reads its numbers from these files, so no number is typed by hand.
Seeds are fixed (`SEED = 42` in `config.py`); timing numbers depend on the machine.

Compile the paper (IEEEtran is included in TeX Live/MiKTeX and Overleaf):

```bash
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## User study (RQ3)

`user_study/` contains the consent text, five cases, tasks, the SUS and SCS questionnaires and
`score_study.py`, which turns `responses.csv` into scores and a LaTeX table.

## Data

Heart Failure Prediction dataset (fedesoriano, Kaggle, 2021), 918 patients from five centres, public
and de-identified; see `data/README.md`. Zeros in Cholesterol (172 rows) and RestingBP (1 row) are
treated as missing values.

## Limitations

- Small, old (1988) dataset from outside Central Asia; labels mean disease present at examination,
  not future events. No external validation.
- TreeSHAP explains the model, not the patient's biology; explanations can show data shortcuts
  (e.g. missing cholesterol).
- Single-host deployment with Flask's threaded server and SQLite; not a production setup.
- Not certified as a medical device.

## Project structure

```
app/          Streamlit web page
benchmarks/   automated experiments E1–E5 and the live stress dashboard
data/         dataset + description
docs/         database schema, AI and authorship declaration
models/       trained model + model card (created by `train`)
paper/        IEEE LaTeX paper and bibliography
results/      telemetry, figures, tables (created by `bench`)
src/cardioxai/ application code
tests/        pytest tests
user_study/   materials for the usability evaluation
```

## AI use

Generative AI (Claude, Anthropic) was used as a coding and writing assistant. The author reviewed,
ran and tested all code and can explain it; all reported numbers come from the author's own runs.
Details: `docs/AI_declaration.md`.

## License

Code: MIT (see `LICENSE`). The dataset keeps its original license.
