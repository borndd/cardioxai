# AI and Authorship Declaration

**Course:** Scientific Research and Communication (4-SRC-10-804)
**Project:** CardioXAI — Explainable ML web platform for patient-level cardiovascular risk assessment
**Author:** Diyorbek Ismoilov, ID 250487, team www (individual project)
**Supervisor:** Dr. Eugene Castro
**Date:** ____ December 2026

> Fill in every `[ ]` and every ____ honestly before you submit. Delete what is not true.
> This page must match the "Data protection, authorship and AI use" paragraph of the paper.

## 1. Authorship

I am the only author of this project. I chose the research problem, the research questions and the
dataset (proposal, November 2026), ran all experiments on my own computer, and made the final decisions
about the design, the experiments and the text.

## 2. Use of generative AI

| Tool | Version / date | What it was used for |
|---|---|---|
| Claude (Anthropic) | Claude Opus, Dec 2026 | ____ |
| ____ | ____ | ____ |

Tick what applies:

- [ ] **Code.** AI generated a first version of the code (application, tests, benchmark harness).
  I read every file, ran the tests and the experiments, fixed problems and changed: ____
- [ ] **Paper text.** AI helped draft the structure and parts of the text (sections: ____).
  I rewrote and checked: ____
- [ ] **Figures.** Diagrams (architecture, flowchart, algorithm) were drafted with AI and checked by me.
- [ ] **Language editing** of my own text.
- [ ] **Slides** and speaker notes.

## 3. What AI did NOT do

- AI did not produce any of the reported results. All numbers, tables and charts in the paper are
  generated automatically from my own runs (`python manage.py bench`) and the raw CSV files are in
  `results/raw/` in the repository.
- Numbers in the midterm proposal that were not measured with this code are not reused in the paper.
- The user-study data (if any) come from real participants who gave consent.

## 4. Verification

- I can explain every module (`src/cardioxai/*.py`, `benchmarks/*.py`, `app/streamlit_app.py`) and
  every equation and algorithm in the paper.
- All references were checked against the original source (DOI or official page).
- Tests: `python manage.py test` → ____ tests passed on ____ (date).

## 5. Third-party material

Dataset: Heart Failure Prediction (fedesoriano, Kaggle, 2021), public and de-identified.
Libraries: scikit-learn, XGBoost, Optuna, Flask, Streamlit, pandas, NumPy, SciPy, matplotlib (all cited
or listed in `requirements.txt` with their licenses).

I confirm that this declaration is complete and true.

Signature: ______________________ Date: ______________
