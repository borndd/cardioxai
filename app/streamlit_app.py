"""Presentation layer (human interface): Streamlit web page for doctors.

It talks to the CardioXAI REST API (python manage.py serve), so the page itself holds
no model and no business logic.  Start with:  python manage.py ui
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cardioxai import config  # noqa: E402
from cardioxai.labels import LABELS, VALUE_NAMES, pretty_value  # noqa: E402
from cardioxai.report import explanation_figure, pdf_report  # noqa: E402

API = os.environ.get("CARDIOXAI_API", "http://127.0.0.1:8000")
TIMEOUT_S = 5

st.set_page_config(page_title="CardioXAI", page_icon="❤️", layout="wide")


def api_get(path: str):
    try:
        r = requests.get(API + path, timeout=TIMEOUT_S)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, f"Cannot reach the CardioXAI service at {API}. Start it with:  python manage.py serve"
    except requests.exceptions.Timeout:
        return None, "The service did not answer in time. Please try again."
    except requests.exceptions.RequestException as e:
        return None, f"Service error: {e}"


def api_assess(record: dict):
    try:
        r = requests.post(API + "/api/v1/assess", json=record, timeout=TIMEOUT_S)
    except requests.exceptions.ConnectionError:
        return None, f"Cannot reach the CardioXAI service at {API}. Start it with:  python manage.py serve"
    except requests.exceptions.Timeout:
        return None, "The service did not answer in time. Please try again."
    body = r.json() if r.headers.get("Content-Type", "").startswith("application/json") else {}
    if r.status_code == 400:
        fields = body.get("fields", {})
        return None, "Please correct: " + "; ".join(f"{LABELS.get(k, k)} {v}" for k, v in fields.items())
    if r.status_code != 200:
        return None, f"Service error {r.status_code}: {body.get('error', 'unknown')} {body.get('error_id', '')}"
    return body, None


def choice(feature: str, default: str, help_text: str = ""):
    opts = config.CATEGORIES[feature]
    names = VALUE_NAMES[feature]
    return st.selectbox(LABELS[feature], opts, index=opts.index(default),
                        format_func=lambda v: names[v], help=help_text)


page = st.sidebar.radio("CardioXAI", ["Assess a patient", "Model information", "Recent assessments"])
health, err = api_get("/api/v1/health")
if err:
    st.sidebar.error("Service offline")
else:
    st.sidebar.success(f"Service online · model {health['model_version']}")
st.sidebar.caption("Research prototype for decision support only. Not a medical device.")

if page == "Assess a patient":
    st.title("Heart-disease risk assessment")
    with st.form("patient"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age (years)", 18, 100, 58)
            sex = choice("Sex", "M")
            cp = choice("ChestPainType", "ASY", "ASY = asymptomatic")
            fbs = st.radio(LABELS["FastingBS"], [0, 1], format_func=lambda v: VALUE_NAMES["FastingBS"][v], horizontal=True)
        with c2:
            bp = st.number_input("Resting BP (mm Hg)", 80, 220, 140)
            chol_known = st.checkbox("Cholesterol measured", value=True)
            chol = st.number_input("Cholesterol (mg/dl)", 85, 610, 270, disabled=not chol_known)
            ecg = choice("RestingECG", "Normal")
        with c3:
            hr = st.number_input("Max heart rate (bpm)", 60, 220, 115)
            ea = choice("ExerciseAngina", "Y")
            oldpeak = st.number_input("ST depression, Oldpeak (mm)", -3.0, 7.0, 2.0, step=0.1)
            slope = choice("ST_Slope", "Flat")
        submitted = st.form_submit_button("Assess risk", type="primary")

    if submitted:
        record = {"Age": age, "Sex": sex, "ChestPainType": cp, "RestingBP": bp,
                  "Cholesterol": chol if chol_known else "unknown", "FastingBS": fbs, "RestingECG": ecg,
                  "MaxHR": hr, "ExerciseAngina": ea, "Oldpeak": oldpeak, "ST_Slope": slope}
        with st.spinner("Assessing..."):
            result, err = api_assess(record)
        if err:
            st.error(err)
        else:
            colour = {"low": "green", "moderate": "orange", "high": "red"}[result["risk_level"]]
            m1, m2, m3 = st.columns(3)
            m1.metric("Probability of heart disease", f"{result['probability']:.0%}")
            m2.markdown(f"### Risk level: :{colour}[{result['risk_level'].upper()}]")
            m3.metric("Response time", f"{result['timings_ms']['total_ms']:.0f} ms")
            st.info("**Suggested action:** " + result["suggested_action"])

            factors = result["explanation"]["factors"]
            up = [f for f in factors if f["contribution"] > 0][:3]
            down = [f for f in factors if f["contribution"] < 0][:3]
            left, right = st.columns([3, 2])
            with left:
                st.subheader("Why? Contribution of each factor")
                st.pyplot(explanation_figure(factors))
            with right:
                st.subheader("In plain words")
                if up:
                    st.markdown("**Raise the risk most:**\n" + "\n".join(
                        f"- {LABELS[f['feature']]} = {pretty_value(f['feature'], f['value'])}" for f in up))
                if down:
                    st.markdown("**Lower the risk most:**\n" + "\n".join(
                        f"- {LABELS[f['feature']]} = {pretty_value(f['feature'], f['value'])}" for f in down))
                st.caption(result["disclaimer"])
                st.download_button("Download PDF summary", pdf_report(record, result),
                                   file_name="cardioxai_assessment.pdf", mime="application/pdf")
            if not result.get("stored", False):
                st.warning(result.get("storage_error", "This assessment was not saved to the log."))

elif page == "Model information":
    st.title("Model information (model card)")
    card, err = api_get("/api/v1/model")
    if err:
        st.error(err)
    else:
        m = card["test_metrics"]
        c = st.columns(5)
        c[0].metric("ROC-AUC (test)", f"{m['auc']:.3f}")
        c[1].metric("Sensitivity", f"{m['sensitivity']:.3f}")
        c[2].metric("Specificity", f"{m['specificity']:.3f}")
        c[3].metric("Brier score", f"{m['brier']:.3f}")
        c[4].metric("Decision threshold", f"{card['threshold']:.2f}")
        st.write(f"**Algorithm:** {card['algorithm']} · trained on {card['train_size']} patients, "
                 f"tested on {card['test_size']} held-out patients · version {card['version']}")
        st.json(card["params"], expanded=False)
        fig = config.RESULTS_DIR / "figures" / "global_importance.png"
        if fig.exists():
            st.image(str(fig), caption="Global SHAP importance (mean |SHAP|, test set)")
        st.markdown("**Limitations.** Trained on a public dataset of 918 patients from five centres (1988 data); "
                    "classifies presence of heart disease at examination, not 10-year risk; not clinically validated.")

else:
    st.title("Recent assessments (anonymised log)")
    data, err = api_get("/api/v1/assessments?limit=50")
    if err:
        st.error(err)
    elif not data["items"]:
        st.write("No assessments yet.")
    else:
        st.dataframe(data["items"], use_container_width=True)
