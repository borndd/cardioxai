# Data

`heart.csv` - Heart Failure Prediction Dataset, fedesoriano, Kaggle, Sep. 2021
(https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction).
918 patients, 11 clinical features, target `HeartDisease` (508 positive).
It combines five public heart-disease datasets (Cleveland, Hungarian, Switzerland,
Long Beach VA, Statlog). The data are public and de-identified: there are no names,
dates or other identifiers. Check the licence on the Kaggle page before redistributing.

`cardioxai.db` (created at run time, not committed) - anonymised log of assessments
made with the app; it stores only the 11 clinical values, the prediction and the
explanation (see docs/schema.md).
