"""Runs every experiment of the paper with ONE command and saves raw telemetry.

    python manage.py bench            full protocol (for the paper, ~20-40 min)
    python manage.py bench --quick    smoke test, a few minutes (NOT for the paper)
    python manage.py bench --only e3 e4

Outputs:
  results/raw/*.csv           raw measurements (every run, every request)
  results/figures/*.pdf|png   charts (vector PDF for the paper)
  results/tables/*.tex        LaTeX tables + numbers.tex (also copied to paper/generated/)
  results/environment.json    hardware and software of the test bed
  results/protocol.json       the settings used (runs, levels, durations)
"""
from __future__ import annotations

import json
import time

import numpy as np

from cardioxai import config, data
from cardioxai.training import load_artifacts, train

from .common import ensure_dirs, environment, macro, write_numbers, write_table
from .experiments import e1_models, e2_explanations, e3_performance, e4_stress, e5_diagnostics

FULL = dict(e1_runs=30, e2_runs=30, e3_runs=30, e3_requests=50, e4_repeats=3,
            e4_levels=[1, 2, 4, 8, 16, 32, 64, 128, 256], e4_seconds=10.0, e5_runs=30)
QUICK = dict(e1_runs=3, e2_runs=2, e3_runs=3, e3_requests=20, e4_repeats=1,
             e4_levels=[1, 4, 16], e4_seconds=3.0, e5_runs=3)


def run_all(quick: bool = False, only: list[str] | None = None):
    np.random.seed(config.SEED)
    p = QUICK if quick else FULL
    only = [o.lower() for o in (only or ["e1", "e2", "e3", "e4", "e5"])]
    ensure_dirs()
    env = environment()
    (config.RESULTS_DIR / "environment.json").write_text(json.dumps(env, indent=2))
    (config.RESULTS_DIR / "protocol.json").write_text(json.dumps({"quick": quick, **p}, indent=2))
    print("Test environment:", json.dumps(env, indent=2))
    if quick:
        print("\n*** QUICK MODE: numbers are NOT valid for the paper ***\n")

    df = data.load_clean()
    try:
        _, card = load_artifacts()
    except FileNotFoundError:
        print("No trained model yet -> training it first")
        card = train()
    macro("BenchMode", "quick" if quick else "full")
    macro("ModelVersion", card["version"])
    macro("Threshold", f"{card['threshold']:.3f}")
    tm = card["test_metrics"]
    for k in ["auc", "sensitivity", "specificity", "accuracy", "f1", "brier"]:
        macro("Final" + ("Fone" if k == "f1" else k.capitalize()), f"{tm[k]:.3f}")
    macro("FinalTp", tm["tp"]); macro("FinalFn", tm["fn"]); macro("FinalFp", tm["fp"]); macro("FinalTn", tm["tn"])
    macro("CvAuc", f"{card['cv_oof_auc']:.3f}")
    info = data.describe(df)
    macro("Patients", info["patients"]); macro("Positives", info["positives"])
    macro("CholMissing", info["missing_after_cleaning"]["Cholesterol"])

    v = env["versions"]
    write_table("tab_env", ["Item", "Value"], [
        ["OS", env["os"].split(" (")[0].replace("_", "\\_")],
        ["CPU", f"{env['cpu']}".replace("_", "\\_")[:40] + f", {env['physical_cores']} cores / {env['logical_cores']} threads"],
        ["RAM", f"{env['ram_gb']} GB"],
        ["Python", v["python"]],
        ["Libraries", f"scikit-learn {v['scikit-learn']}, XGBoost {v['xgboost']}, Flask {v['flask']}"],
        ["Web UI", f"Streamlit {v['streamlit']}"],
        ["Network", "loopback (client and server on one machine)"],
    ], "Test environment.", "tab:env", align="ll")

    steps = [("e1", lambda: e1_models(df, p["e1_runs"])),
             ("e2", lambda: e2_explanations(df, p["e2_runs"])),
             ("e3", lambda: e3_performance(df, p["e3_runs"], p["e3_requests"])),
             ("e4", lambda: e4_stress(df, p["e4_repeats"], p["e4_levels"], p["e4_seconds"])),
             ("e5", lambda: e5_diagnostics(df, p["e5_runs"], quick))]
    for name, fn in steps:
        if name not in only:
            continue
        t0 = time.time()
        print(f"\n=== {name.upper()} ===", flush=True)
        fn()
        print(f"=== {name.upper()} finished in {time.time() - t0:.0f} s", flush=True)
        write_numbers()          # after each step, so partial runs are still usable
    write_numbers()
    print(f"\nDone. Raw data: {config.RESULTS_DIR / 'raw'}   Tables for the paper: paper/generated/")
