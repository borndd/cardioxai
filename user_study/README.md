# User study kit (RQ3)

Goal: 8-10 participants (medical students or junior doctors), about 15 minutes each.
Participation is voluntary and anonymous (no names; participant code P01, P02, ...).

1. Read the consent text (consent.md) to the participant; continue only if they agree.
2. The participant uses the web page to assess the 5 patient cases in `cases.json`
   (type the values into the form). For each case ask the two task questions in `tasks.md`
   and write the answers in `responses.csv` (columns task_c1_q1 ... task_c5_q2 = 1 correct / 0 wrong).
3. The participant fills the SUS (10 items) and SCS (10 items) questionnaires in `questionnaires.md`
   (1 = strongly disagree ... 5 = strongly agree). Copy the numbers into `responses.csv`.
4. Run:  python user_study/score_study.py
   -> results/user_study_scores.csv and paper/generated/tab_user_study.tex

Never invent or edit answers. If you could not run the study, say so in the paper.
