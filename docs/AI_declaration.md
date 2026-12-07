# AI and Authorship Declaration

**Course:** Scientific Research and Communication (4-SRC-10-804)
**Project:** CardioXAI — Explainable ML web platform for patient-level cardiovascular risk assessment
**Author:** Diyorbek Ismoilov, ID 250487, team www (individual project)
**Supervisor:** Dr. Eugene Castro
**Date:** 8 December 2026


## 1. Authorship

I am the only author of this project. I chose the research problem, the research questions and the
dataset (proposal, November 2026), ran all experiments on my own computer, and made the final decisions
about the design, the experiments and the text.

## 2. Use of generative AI

| Tool | Version / date | What it was used for |
|---|---|---|
| Claude (Anthropic) | Claude Opus, Nov–Dec 2026 | First version of the code, tests and benchmark harness; drafts of the paper text (including Discussion and Conclusion), figures and slides; explanations of methods |

Tick what applies:

- [x] **Code.** AI generated a first version of the code (application, tests, benchmark harness).
  I read the files, ran the tests and the experiments on my own laptop, and fixed setup problems with AI help.
- [x] **Paper text.** AI helped draft the structure and the text of all sections, including Discussion and Conclusion.
  I checked every reported number against my own result files in `results/raw/`.
- [x] **Figures.** Diagrams (architecture, flowchart, algorithm) were drafted with AI and checked by me.
- [x] **Slides** and speaker notes.

## 3. What AI did NOT do

- AI did not produce any of the reported results. All numbers, tables and charts in the paper are
  generated automatically from my own runs (`python manage.py bench`) and the raw CSV files are in
  `results/raw/` in the repository.
- Numbers in the midterm proposal that were not measured with this code are not reused in the paper.
- No user-study data were collected; the paper states that RQ3 is future work.

## 4. Verification

- I can explain every module (`src/cardioxai/*.py`, `benchmarks/*.py`, `app/streamlit_app.py`) and
  every equation and algorithm in the paper.
- All references were checked against the original source (DOI or official page).
- Tests: `python manage.py test` → 26 tests passed (December 2026).

## 5. Third-party material

Dataset: Heart Failure Prediction (fedesoriano, Kaggle, 2021), public and de-identified.
Libraries: scikit-learn, XGBoost, Optuna, Flask, Streamlit, pandas, NumPy, SciPy, matplotlib (all cited
or listed in `requirements.txt` with their licenses).

I confirm that this declaration is complete and true.

Signature: ______________________ Date: ______________
