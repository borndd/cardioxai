"""Scores the user study: SUS (0-100, Brooke 1996), SCS (mean 1-5 and 0-1 score,
Holzinger et al. 2020) and task accuracy. Reads user_study/responses.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "user_study" / "responses.csv")
if df.empty:
    raise SystemExit("responses.csv has no participants yet.")
sus = df[[f"sus{i}" for i in range(1, 11)]].to_numpy(float)
odd, even = sus[:, 0::2] - 1, 5 - sus[:, 1::2]           # items 1,3,5,7,9 positive; 2,4,6,8,10 negative
df["SUS"] = (odd.sum(1) + even.sum(1)) * 2.5
scs = df[[f"scs{i}" for i in range(1, 11)]].to_numpy(float)
df["SCS_mean"] = scs.mean(1)
df["SCS_score"] = scs.sum(1) / 50                          # SCS = sum / (5 * 10)
tasks = df[[c for c in df.columns if c.startswith("task_")]].to_numpy(float)
df["task_accuracy"] = tasks.mean(1)
out = ROOT / "results"
out.mkdir(exist_ok=True)
df.to_csv(out / "user_study_scores.csv", index=False)


def ms(x):
    return f"{np.mean(x):.1f} $\\pm$ {np.std(x, ddof=1):.1f}" if len(x) > 1 else f"{np.mean(x):.1f}"


rows = [["SUS (0--100)", ms(df.SUS), "$\\geq$ 68"],
        ["SCS (mean item, 1--5)", ms(df.SCS_mean), "$\\geq$ 3.5"],
        ["Task accuracy (\\%)", ms(100 * df.task_accuracy), "$\\geq$ 80"]]
tex = ["\\begin{table}[!t]", "\\centering", f"\\caption{{User evaluation (n = {len(df)}, mean $\\pm$ SD).}}",
       "\\label{tab:user}", "\\footnotesize", "\\begin{tabular}{lcc}", "\\toprule", "Measure & Result & Target \\\\",
       "\\midrule"] + [" & ".join(r) + " \\\\" for r in rows] + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
gen = ROOT / "paper" / "generated"
gen.mkdir(parents=True, exist_ok=True)
(gen / "tab_user_study.tex").write_text("\n".join(tex) + "\n")
print(df[["participant", "SUS", "SCS_mean", "task_accuracy"]].to_string(index=False))
print(f"\nSUS {df.SUS.mean():.1f}, SCS {df.SCS_mean.mean():.2f}, tasks {100 * df.task_accuracy.mean():.0f}%  (n = {len(df)})")
