"""One-page PDF summary of an assessment (matplotlib, no extra dependency)."""
from __future__ import annotations

import io
import textwrap
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .labels import LABELS, pretty_value  # noqa: E402


def explanation_figure(factors: list[dict], top: int = 11):
    """Horizontal bar chart: red = raises risk, blue = lowers risk (log-odds)."""
    items = factors[:top][::-1]
    names = [f"{LABELS[f['feature']]} = {pretty_value(f['feature'], f['value'])}" for f in items]
    vals = [f["contribution"] for f in items]
    colors = ["#c0392b" if v > 0 else "#2e6fba" for v in vals]
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(items) + 0.9))
    ax.barh(names, vals, color=colors)
    ax.axvline(0, color="#555", lw=0.8)
    ax.set_xlabel("Contribution to risk (log-odds)  —  red raises, blue lowers")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def pdf_report(record: dict, result: dict) -> bytes:
    buf = io.BytesIO()
    fig = plt.figure(figsize=(8.27, 11.69))  # A4
    fig.text(0.07, 0.95, "CardioXAI — patient risk assessment", fontsize=16, weight="bold")
    fig.text(0.07, 0.925, f"{datetime.now():%Y-%m-%d %H:%M}   model {result['model_version']}", fontsize=9, color="#555")
    p = result["probability"]
    fig.text(0.07, 0.88, f"Probability of heart disease: {p:.0%}   Risk level: {result['risk_level'].upper()}", fontsize=13)
    fig.text(0.07, 0.855, "Suggested action: " + result["suggested_action"], fontsize=10)
    y = 0.82
    fig.text(0.07, y, "Patient data", fontsize=11, weight="bold")
    for i, (k, v) in enumerate(record.items()):
        fig.text(0.07 + 0.45 * (i % 2), y - 0.022 * (1 + i // 2), f"{LABELS.get(k, k)}: {pretty_value(k, v)}", fontsize=9)
    ax = fig.add_axes([0.38, 0.18, 0.55, 0.42])
    items = result["explanation"]["factors"][::-1]
    vals = [f["contribution"] for f in items]
    ax.barh([f"{LABELS[f['feature']]} = {pretty_value(f['feature'], f['value'])}" for f in items], vals,
            color=["#c0392b" if v > 0 else "#2e6fba" for v in vals])
    ax.axvline(0, color="#555", lw=0.8)
    ax.set_title("Why: contribution of each factor (log-odds)", fontsize=10)
    ax.tick_params(labelsize=8)
    note = textwrap.fill(result["disclaimer"] + " Research prototype trained on a public dataset; "
                         "not a medical device.", 110)
    fig.text(0.07, 0.07, note, fontsize=8, color="#555")
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    return buf.getvalue()
