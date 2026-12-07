"""The experiments of the paper. Each writes raw CSV files to results/raw/,
figures to results/figures/ and LaTeX tables to results/tables/ (+ paper/generated/).

E1  RQ1  model comparison: LR vs RF vs XGBoost, repeated stratified hold-out (n runs)
E2  RQ2  explanation: exact TreeSHAP vs Monte Carlo permutation Shapley (baseline)
E3  perf end-to-end API latency, memory, throughput at normal load (+ SHAP on/off ablation)
E4  stress load ramp until the breaking point, then recovery
E5  diag (a) cholesterol-missingness ablation, (b) fault injection, (c) sensitivity sweeps
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402

from cardioxai import config, data  # noqa: E402
from cardioxai.explain import (additivity_error, aggregate, explain_patient,  # noqa: E402
                               global_importance, permutation_shapley, tree_shap)
from cardioxai.metrics import classification_metrics  # noqa: E402
from cardioxai.labels import LABELS  # noqa: E402
from cardioxai.models import MODEL_LABELS, MODEL_NAMES, load_xgb_params, make_model  # noqa: E402
from cardioxai.training import choose_threshold, load_artifacts  # noqa: E402
from cardioxai.validator import ValidationError, validate  # noqa: E402

from .common import RAW, ServerProcess, macro, percentile, pm, save_fig, stamp, summary, write_table  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "figure.dpi": 100, "pdf.fonttype": 42})
COL = (3.4, 2.3)   # one IEEE column (inches)


def _records(X: pd.DataFrame) -> list[dict]:
    """Test patients as API records (NaN cholesterol -> 'unknown'). Records that the
    validator rejects (one patient has RestingBP = 0, i.e. not measured) are skipped."""
    out = []
    for _, r in X.iterrows():
        rec = {}
        for f in config.FEATURES:
            v = r[f]
            if isinstance(v, float) and np.isnan(v):
                rec[f] = "unknown"
            elif isinstance(v, (np.integer,)):
                rec[f] = int(v)
            elif isinstance(v, (np.floating,)):
                rec[f] = float(v)
            else:
                rec[f] = v
        try:
            validate(rec)          # skip the rare record the form would reject (e.g. RestingBP missing)
        except ValidationError:
            continue
        out.append(rec)
    return out


# --------------------------------------------------------------------------------- E1
def e1_models(df: pd.DataFrame, runs: int):
    """Repeated stratified 80/20 hold-out with a different seed per run. Inside each run
    the decision threshold of EVERY model is chosen the same way (5-fold out-of-fold
    predictions on that run's training set, recall >= 0.90), so the comparison is fair."""
    rows = []
    xgb_params = load_xgb_params()
    for r in range(runs):
        X_tr, X_te, y_tr, y_te = data.split(df, seed=1000 + r)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=r)
        for name in MODEL_NAMES:
            oof = cross_val_predict(make_model(name, seed=r, xgb_params=xgb_params), X_tr, y_tr, cv=cv,
                                    method="predict_proba")[:, 1]
            thr = choose_threshold(y_tr.to_numpy(), oof)
            model = make_model(name, seed=r, xgb_params=xgb_params)
            t0 = time.perf_counter()
            model.fit(X_tr, y_tr)
            fit_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            proba = model.predict_proba(X_te)[:, 1]
            infer_ms = (time.perf_counter() - t1) * 1000 / len(X_te)
            m = classification_metrics(y_te.to_numpy(), proba, thr)
            rows.append({"run": r, "model": name, "fit_s": fit_s, "infer_ms_per_patient": infer_ms, **m})
        print(f"  E1 run {r + 1}/{runs} done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(RAW / "e1_models.csv", index=False)

    table = []
    for name in MODEL_NAMES:
        g = res[res.model == name]
        table.append([MODEL_LABELS[name], pm(g.auc), pm(g.sensitivity), pm(g.specificity), pm(g.f1),
                      pm(g.brier), pm(g.fit_s, 2)])
        macro(f"Eone{name.capitalize()}Auc", f"{g.auc.mean():.3f}")
        macro(f"Eone{name.capitalize()}AucSd", f"{g.auc.std(ddof=1):.3f}")
        macro(f"Eone{name.capitalize()}Sens", f"{g.sensitivity.mean():.3f}")
        macro(f"Eone{name.capitalize()}Spec", f"{g.specificity.mean():.3f}")
    x, l_, rf = (res[res.model == k].sort_values("run").auc.to_numpy() for k in ["xgb", "logreg", "rf"])
    p_lr = stats.wilcoxon(x, l_).pvalue if runs >= 5 and np.any(x != l_) else float("nan")
    p_rf = stats.wilcoxon(x, rf).pvalue if runs >= 5 and np.any(x != rf) else float("nan")
    macro("EoneRuns", runs)
    macro("EonePvalLr", f"{p_lr:.3g}")
    macro("EonePvalRf", f"{p_rf:.3g}")
    write_table("tab_e1_models", ["Model", "ROC-AUC", "Sensitivity", "Specificity", "F1", "Brier", "Fit (s)"],
                table, f"Model comparison over {runs} repeated stratified 80/20 splits (mean $\\pm$ SD). "
                       "Threshold chosen per run on training out-of-fold predictions for recall $\\geq 0.90$.",
                "tab:e1", wide=True,
                note=f"Wilcoxon signed-rank test on ROC-AUC, XGBoost vs. LR: p = {p_lr:.3g}; XGBoost vs. RF: p = {p_rf:.3g}.")

    fig, ax = plt.subplots(figsize=COL)
    data_ = [res[res.model == k].auc for k in MODEL_NAMES]
    ax.boxplot(data_, tick_labels=[MODEL_LABELS[k].replace(" ", "\n") for k in MODEL_NAMES], widths=0.5)
    ax.axhline(config.TARGET_AUC, ls="--", lw=0.8, color="tab:red", label=f"target {config.TARGET_AUC}")
    ax.set_ylabel("ROC-AUC (test split)")
    ax.legend(loc="lower right")
    ax.set_title(f"ROC-AUC over {runs} repeated splits")
    save_fig(fig, "fig_e1_auc")
    plt.close(fig)
    return res


# --------------------------------------------------------------------------------- E2
def e2_explanations(df: pd.DataFrame, runs: int, mc_permutations: int = 100):
    model, card = load_artifacts()
    X_tr, X_te, y_tr, y_te = data.split(df, seed=config.SEED)
    background = X_tr.sample(min(50, len(X_tr)), random_state=0)

    # exact TreeSHAP: per-patient latency (as in the service) repeated `runs` times
    lat_rows, add_err = [], []
    for r in range(runs):
        for i in range(len(X_te)):
            x = X_te.iloc[[i]]
            t0 = time.perf_counter()
            exp = explain_patient(model, x)
            lat_rows.append({"run": r, "patient": i, "method": "TreeSHAP (exact)",
                             "latency_ms": (time.perf_counter() - t0) * 1000})
            if r == 0:
                add_err.append(exp["additivity_error"])
    # baseline: Monte Carlo permutation Shapley (fewer repetitions: it is much slower)
    values, base, margin = tree_shap(model, X_te)
    agg = aggregate(values, model)
    p_bg = np.clip(model.predict_proba(background)[:, 1], 1e-12, 1 - 1e-12)
    bg_mean_logit = float(np.mean(np.log(p_bg / (1 - p_bg))))
    mc_runs = max(1, min(3, runs))
    agree_rows = []
    for r in range(mc_runs):
        for i in range(len(X_te)):
            x = X_te.iloc[[i]]
            t0 = time.perf_counter()
            phi = permutation_shapley(model, x, background, n_permutations=mc_permutations, seed=r * 10000 + i)
            lat_rows.append({"run": r, "patient": i, "method": f"Permutation Shapley (M={mc_permutations})",
                             "latency_ms": (time.perf_counter() - t0) * 1000})
            if r == 0:
                rho = stats.spearmanr(np.abs(agg[i]), np.abs(phi)).statistic
                top3_t = set(np.argsort(-np.abs(agg[i]))[:3])
                top3_m = set(np.argsort(-np.abs(phi))[:3])
                agree_rows.append({"patient": i, "spearman_abs": rho, "top3_overlap": len(top3_t & top3_m) / 3,
                                   # efficiency property: sum(phi) should equal f(x) - mean f(background)
                                   "mc_additivity_gap": abs(phi.sum() - (margin[i] - bg_mean_logit))})
    lat = pd.DataFrame(lat_rows)
    lat.to_csv(RAW / "e2_explanation_latency.csv", index=False)
    agree = pd.DataFrame(agree_rows)
    agree.to_csv(RAW / "e2_agreement.csv", index=False)
    pd.DataFrame({"patient": range(len(add_err)), "additivity_error": add_err}).to_csv(RAW / "e2_additivity.csv", index=False)

    gi = global_importance(model, X_te)
    gi.rename("mean_abs_shap").to_csv(RAW / "e2_global_importance.csv")
    chol_idx = config.FEATURES.index("Cholesterol")
    miss = X_te["Cholesterol"].isna().to_numpy()
    chol_rows = pd.DataFrame({"cholesterol_missing": miss, "shap_cholesterol": agg[:, chol_idx]})
    chol_rows.to_csv(RAW / "e2_cholesterol_shap.csv", index=False)

    t = lat[lat.method.str.startswith("Tree")].latency_ms
    m = lat[~lat.method.str.startswith("Tree")].latency_ms
    within = float((t < config.TARGET_EXPLAIN_SECONDS * 1000).mean())
    rows = [["TreeSHAP (exact, ours)", f"{len(t)}", f"{t.mean():.2f} $\\pm$ {t.std(ddof=1):.2f}",
             f"{percentile(t, 50):.2f}", f"{percentile(t, 95):.2f}", f"{max(add_err):.1e}"],
            [f"Permutation Shapley, M={mc_permutations}", f"{len(m)}", f"{m.mean():.1f} $\\pm$ {m.std(ddof=1):.1f}",
             f"{percentile(m, 50):.1f}", f"{percentile(m, 95):.1f}", f"{agree.mc_additivity_gap.max():.1e}"]]
    write_table("tab_e2_explain", ["Method", "n", "Latency (ms)", "p50", "p95", "Max add. err."], rows,
                "Explanation latency per patient (184 test patients) and additivity error (log-odds).", "tab:e2",
                note=f"Agreement with TreeSHAP: Spearman $\\rho$ of $|\\Phi_c|$ = {pm(agree.spearman_abs, 2)}; "
                     f"top-3 factor overlap = {agree.top3_overlap.mean():.2f}.")
    macro("EtwoTreeMs", f"{t.mean():.2f}")
    macro("EtwoTreePninetyfive", f"{percentile(t, 95):.2f}")
    macro("EtwoMcMs", f"{m.mean():.1f}")
    macro("EtwoSpeedup", f"{m.mean() / t.mean():.0f}")
    macro("EtwoAddErr", f"{max(add_err):.1e}")
    macro("EtwoWithinTarget", f"{100 * within:.1f}")
    macro("EtwoSpearman", f"{agree.spearman_abs.mean():.2f}")
    macro("EtwoTopThree", f"{agree.top3_overlap.mean():.2f}")
    macro("EtwoTopFive", ", ".join(LABELS.get(c, c) for c in gi.index[:5]))
    macro("EtwoCholMissing", f"{chol_rows[chol_rows.cholesterol_missing].shap_cholesterol.mean():+.2f}")
    macro("EtwoCholMeasured", f"{chol_rows[~chol_rows.cholesterol_missing].shap_cholesterol.mean():+.2f}")

    fig, ax = plt.subplots(figsize=COL)
    ax.barh(gi.index[::-1].str.replace("_", " "), gi.values[::-1], color="#2e6fba")
    ax.set_xlabel("Mean |SHAP| (log-odds), test set")
    ax.set_title("Global importance of clinical variables")
    save_fig(fig, "global_importance")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=COL)
    ax.hist([t, m], bins=np.logspace(np.log10(max(0.05, min(t.min(), m.min()))), np.log10(m.max() * 1.1), 40),
            label=["TreeSHAP (exact)", f"Permutation, M={mc_permutations}"], color=["#2e6fba", "#c0392b"])
    ax.set_xscale("log")
    ax.set_xlabel("Explanation latency per patient (ms, log scale)")
    ax.set_ylabel("Count")
    ax.legend()
    save_fig(fig, "fig_e2_latency")
    plt.close(fig)
    return lat, agree


# --------------------------------------------------------------------------------- E3
def e3_performance(df: pd.DataFrame, runs: int, requests_per_run: int = 50):
    """Sequential requests to the deployed API (normal load)."""
    import requests
    _, X_te, _, _ = data.split(df, seed=config.SEED)
    recs = _records(X_te)
    rows = []
    with ServerProcess(db_path=RAW / "e3.db") as srv:
        sess = requests.Session()
        for i in range(10):                                        # warm-up, not measured
            sess.post(srv.url + "/api/v1/assess", json=recs[i % len(recs)])
        rss_start = srv.rss_mb()
        for explain in (True, False):
            for r in range(runs):
                t_run = time.perf_counter()
                for k in range(requests_per_run):
                    rec = recs[(r * requests_per_run + k) % len(recs)]
                    t0 = time.perf_counter()
                    resp = sess.post(srv.url + "/api/v1/assess" + ("" if explain else "?explain=false"), json=rec, timeout=10)
                    client_ms = (time.perf_counter() - t0) * 1000
                    body = resp.json()
                    tm = body.get("timings_ms", {})
                    rows.append({"run": r, "explain": explain, "status": resp.status_code, "client_ms": client_ms,
                                 "validate_ms": tm.get("validate_ms"), "predict_ms": tm.get("predict_ms"),
                                 "explain_ms": tm.get("explain_ms"), "service_ms": tm.get("total_ms"),
                                 "rss_mb": srv.rss_mb(), "timestamp": stamp()})
                rows[-1]["run_seconds"] = time.perf_counter() - t_run
        rss_end = srv.rss_mb()
    res = pd.DataFrame(rows)
    res.to_csv(RAW / "e3_performance.csv", index=False)

    on, off = res[res.explain], res[~res.explain]
    thr_on = on.groupby("run").size() / on.groupby("run").run_seconds.max()
    thr_off = off.groupby("run").size() / off.groupby("run").run_seconds.max()
    rows_t = [
        ["Validation", pm(on.validate_ms, 3), "--"],
        ["Prediction (XGBoost)", pm(on.predict_ms, 2), pm(off.predict_ms, 2)],
        ["Explanation (TreeSHAP)", pm(on.explain_ms, 2), "--"],
        ["Service total", pm(on.service_ms, 2), pm(off.service_ms, 2)],
        ["End-to-end (client)", pm(on.client_ms, 2), pm(off.client_ms, 2)],
        ["End-to-end p95", f"{percentile(on.client_ms, 95):.2f}", f"{percentile(off.client_ms, 95):.2f}"],
        ["Throughput, sequential (req/s)", pm(thr_on, 1), pm(thr_off, 1)],
        ["Server memory RSS (MB)", f"{rss_start:.0f} $\\rightarrow$ {rss_end:.0f}", "--"],
    ]
    write_table("tab_e3_perf", ["Stage", "SHAP on (ms)", "SHAP off (ms)"], rows_t,
                f"End-to-end performance at normal load: {runs} runs $\\times$ {requests_per_run} sequential "
                "requests (mean $\\pm$ SD). Right column: ablation without explanation.", "tab:e3", align="lcc")
    macro("EthreeEndToEnd", f"{on.client_ms.mean():.1f}")
    macro("EthreeEndToEndPninetyfive", f"{percentile(on.client_ms, 95):.1f}")
    macro("EthreeExplainShare", f"{100 * on.explain_ms.mean() / on.service_ms.mean():.0f}")
    macro("EthreeRss", f"{rss_end:.0f}")
    macro("EthreeThroughput", f"{thr_on.mean():.1f}")
    macro("EthreeRuns", runs)
    macro("EthreeRequests", requests_per_run)
    return res


# --------------------------------------------------------------------------------- E4
def _load_level(url: str, records: list[dict], workers: int, seconds: float, timeout: float = 5.0):
    """`workers` closed-loop clients send requests for `seconds`. Returns per-request rows."""
    import requests
    stop = time.perf_counter() + seconds
    rows, lock = [], threading.Lock()

    def client(cid: int):
        s = requests.Session()
        k = cid
        local = []
        while time.perf_counter() < stop:
            rec = records[k % len(records)]
            k += workers
            t0 = time.perf_counter()
            try:
                r = s.post(url + "/api/v1/assess", json=rec, timeout=timeout)
                status = r.status_code
            except requests.exceptions.Timeout:
                status = "timeout"
            except requests.exceptions.RequestException:
                status = "conn_error"
            local.append({"workers": workers, "latency_ms": (time.perf_counter() - t0) * 1000,
                          "status": status, "t": time.perf_counter()})
        with lock:
            rows.extend(local)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(client, range(workers)))
    return rows


def e4_stress(df: pd.DataFrame, repeats: int, levels: list[int], seconds: float):
    _, X_te, _, _ = data.split(df, seed=config.SEED)
    recs = _records(X_te)
    all_rows, mon_rows = [], []
    for rep in range(repeats):
        with ServerProcess(db_path=RAW / f"e4_{rep}.db") as srv:
            for i in range(10):
                _load_level(srv.url, recs, 1, 0.2)
            phases = [("ramp", w) for w in levels] + [("recovery", levels[0])]
            for phase, w in phases:
                stop_mon = threading.Event()

                def monitor():
                    srv.cpu_percent()
                    while not stop_mon.is_set():
                        time.sleep(0.5)
                        mon_rows.append({"repeat": rep, "phase": phase, "workers": w, "rss_mb": srv.rss_mb(),
                                         "cpu_percent": srv.cpu_percent(), "timestamp": stamp()})
                th = threading.Thread(target=monitor, daemon=True)
                th.start()
                rows = _load_level(srv.url, recs, w, seconds)
                stop_mon.set()
                th.join()
                for r in rows:
                    r.update(repeat=rep, phase=phase)
                all_rows.extend(rows)
                ok = sum(1 for r in rows if r["status"] == 200)
                print(f"  E4 repeat {rep + 1}/{repeats} {phase:8s} workers={w:4d}  {len(rows) / seconds:7.1f} req/s  "
                      f"errors={len(rows) - ok}", flush=True)
    res = pd.DataFrame(all_rows)
    res.to_csv(RAW / "e4_stress_requests.csv", index=False)
    mon = pd.DataFrame(mon_rows)
    mon.to_csv(RAW / "e4_stress_monitor.csv", index=False)

    agg = []
    for (rep, phase, w), g in res.groupby(["repeat", "phase", "workers"]):
        ok = g[g.status == 200]
        m = mon[(mon.repeat == rep) & (mon.phase == phase) & (mon.workers == w)]
        agg.append({"repeat": rep, "phase": phase, "workers": w, "throughput": len(ok) / seconds,
                    "p50": percentile(ok.latency_ms, 50), "p95": percentile(ok.latency_ms, 95),
                    "p99": percentile(ok.latency_ms, 99), "error_rate": 1 - len(ok) / max(len(g), 1),
                    "rss_max": m.rss_mb.max() if len(m) else np.nan, "cpu_mean": m.cpu_percent.mean() if len(m) else np.nan})
    agg = pd.DataFrame(agg)
    agg.to_csv(RAW / "e4_stress_summary.csv", index=False)

    ramp = agg[agg.phase == "ramp"].groupby("workers")
    table, breaking = [], None
    for w, g in ramp:
        err = g.error_rate.mean()
        p95 = g.p95.mean()
        if breaking is None and (err > 0.01 or p95 > 1000):
            breaking = w
        table.append([str(w), pm(g.throughput, 1), f"{g.p50.mean():.1f}", f"{p95:.1f}", f"{g.p99.mean():.1f}",
                      f"{100 * err:.2f}", f"{g.rss_max.mean():.0f}", f"{g.cpu_mean.mean():.0f}"])
    rec = agg[agg.phase == "recovery"]
    base = agg[(agg.phase == "ramp") & (agg.workers == levels[0])]
    table.append(["rec. 1", pm(rec.throughput, 1), f"{rec.p50.mean():.1f}", f"{rec.p95.mean():.1f}",
                  f"{rec.p99.mean():.1f}", f"{100 * rec.error_rate.mean():.2f}", f"{rec.rss_max.mean():.0f}",
                  f"{rec.cpu_mean.mean():.0f}"])
    write_table("tab_e4_stress", ["Clients", "Throughput (req/s)", "p50 (ms)", "p95 (ms)", "p99 (ms)", "Errors (\\%)",
                                  "RSS (MB)", "CPU (\\%)"], table,
                f"Stress test: closed-loop load ramp, {seconds:.0f} s per level, {repeats} repetitions (mean). "
                "Last row: recovery at 1 client after the peak.", "tab:e4", wide=True,
                note="Breaking point = first level with error rate $>$ 1\\% or p95 latency $>$ 1000 ms (service-level objective).")
    peak = ramp.throughput.mean().max()
    macro("EfourPeakThroughput", f"{peak:.0f}")
    macro("EfourPeakWorkers", int(ramp.throughput.mean().idxmax()))
    macro("EfourBreaking", "not reached" if breaking is None else str(breaking))
    macro("EfourMaxWorkers", max(levels))
    macro("EfourRecoveryPninetyfive", f"{rec.p95.mean():.1f}")
    macro("EfourBaselinePninetyfive", f"{base.p95.mean():.1f}")
    macro("EfourSeconds", f"{seconds:.0f}")
    macro("EfourRepeats", repeats)

    m = ramp.mean(numeric_only=True)
    fig, ax1 = plt.subplots(figsize=COL)
    ax1.plot(m.index, m.throughput, "o-", color="#2e6fba", label="throughput")
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("Concurrent clients (log$_2$)")
    ax1.set_ylabel("Throughput (req/s)", color="#2e6fba")
    ax2 = ax1.twinx()
    ax2.plot(m.index, m.p95, "s--", color="#c0392b", label="p95 latency")
    ax2.axhline(1000, color="#c0392b", lw=0.6, ls=":")
    ax2.set_yscale("log")
    ax2.set_ylabel("p95 latency (ms, log)", color="#c0392b")
    if breaking is not None:
        ax1.axvline(breaking, color="k", lw=0.8, ls=":")
    ax1.set_title("Load ramp: throughput and p95 latency")
    save_fig(fig, "fig_e4_stress")
    plt.close(fig)
    return agg


# --------------------------------------------------------------------------------- E5
def e5_diagnostics(df: pd.DataFrame, runs: int, quick: bool):
    out = {}
    # (a) ablation: cholesterol missingness kept (native NaN) vs removed (median imputation)
    rows = []
    for r in range(runs):
        X_tr, X_te, y_tr, y_te = data.split(df, seed=1000 + r)
        miss = X_te["Cholesterol"].isna().to_numpy()
        for variant, imp in [("native NaN (default)", False), ("median imputation", True)]:
            model = make_model("xgb", seed=r, impute_cholesterol=imp).fit(X_tr, y_tr)
            proba = model.predict_proba(X_te)[:, 1]
            m = classification_metrics(y_te.to_numpy(), proba, 0.5)
            vals, _, _ = tree_shap(model, X_te)
            chol = aggregate(vals, model)[:, config.FEATURES.index("Cholesterol")]
            rows.append({"run": r, "variant": variant, "auc": m["auc"], "sensitivity": m["sensitivity"],
                         "specificity": m["specificity"], "shap_chol_missing": chol[miss].mean() if miss.any() else np.nan,
                         "auc_missing_subgroup": classification_metrics(y_te.to_numpy()[miss], proba[miss], 0.5)["auc"]
                         if miss.any() and len(set(y_te.to_numpy()[miss])) == 2 else np.nan})
    ab = pd.DataFrame(rows)
    ab.to_csv(RAW / "e5a_ablation_cholesterol.csv", index=False)
    t = [[v, pm(g.auc), pm(g.sensitivity), pm(g.specificity), pm(g.shap_chol_missing.dropna(), 2)]
         for v, g in ab.groupby("variant", sort=False)]
    write_table("tab_e5_ablation", ["Cholesterol handling", "ROC-AUC", "Sens.", "Spec.", "SHAP chol. (missing)"], t,
                f"Ablation: effect of keeping or removing cholesterol missingness ({runs} runs, threshold 0.5). "
                "Last column: mean SHAP value of Cholesterol for patients whose value is missing.", "tab:e5a")
    g0 = ab[ab.variant.str.startswith("native")]
    g1 = ab[ab.variant.str.startswith("median")]
    macro("EfiveNativeAuc", f"{g0.auc.mean():.3f}")
    macro("EfiveImputeAuc", f"{g1.auc.mean():.3f}")
    macro("EfiveNativeChol", f"{g0.shap_chol_missing.mean():+.2f}")
    macro("EfiveImputeChol", f"{g1.shap_chol_missing.mean():+.2f}")
    out["ablation"] = ab

    # (b) fault injection through the deployed API
    import requests
    from cardioxai.service import sample_patient
    big = "x" * 20000
    faults = [
        ("missing required field", lambda: {"json": {k: v for k, v in sample_patient().items() if k != "Age"}}, 400),
        ("value out of range", lambda: {"json": sample_patient() | {"RestingBP": 400}}, 400),
        ("wrong type", lambda: {"json": sample_patient() | {"MaxHR": "fast"}}, 400),
        ("unknown category", lambda: {"json": sample_patient() | {"Sex": "X"}}, 400),
        ("extra unknown field", lambda: {"json": sample_patient() | {"Name": "Ali"}}, 400),
        ("malformed JSON", lambda: {"data": "{bad json", "headers": {"Content-Type": "application/json"}}, 400),
        ("wrong content type", lambda: {"data": "Age=50", "headers": {"Content-Type": "text/plain"}}, 415),
        ("oversized body (20 KB)", lambda: {"data": big, "headers": {"Content-Type": "application/json"}}, 413),
        ("NaN / Infinity value", lambda: {"data": json.dumps(sample_patient()).replace("115", "Infinity"),
                                          "headers": {"Content-Type": "application/json"}}, 400),
    ]
    n = 10 if quick else 50
    frows = []
    with ServerProcess(db_path=RAW / "e5b.db") as srv:
        s = requests.Session()
        for name, make, expected in faults:
            for _ in range(n):
                t0 = time.perf_counter()
                try:
                    r = s.post(srv.url + "/api/v1/assess", timeout=5, **make())
                    status = r.status_code
                    has_msg = "error" in r.json()
                except Exception as e:     # noqa: BLE001
                    status, has_msg = f"exception:{type(e).__name__}", False
                frows.append({"fault": name, "expected": expected, "status": status, "has_message": has_msg,
                              "latency_ms": (time.perf_counter() - t0) * 1000})
            alive = s.get(srv.url + "/api/v1/health", timeout=5).status_code == 200
            frows[-1]["server_alive_after"] = alive
        # lost connection: server stopped while the client keeps sending
        srv.stop()
        for _ in range(n):
            t0 = time.perf_counter()
            try:
                s.post(srv.url + "/api/v1/assess", json=sample_patient(), timeout=2)
                status = "unexpected"
            except requests.exceptions.ConnectionError:
                status = "ConnectionError (client shows message)"
            frows.append({"fault": "server down (lost connection)", "expected": "ConnectionError (client shows message)",
                          "status": status, "has_message": True, "latency_ms": (time.perf_counter() - t0) * 1000})
    fr = pd.DataFrame(frows)
    fr.to_csv(RAW / "e5b_fault_injection.csv", index=False)
    t = []
    for name, g in fr.groupby("fault", sort=False):
        handled = ((g.status.astype(str) == g.expected.astype(str)) & g.has_message).mean()
        t.append([name, str(g.expected.iloc[0]).split(" ")[0], str(g.status.mode().iloc[0]).split(" ")[0],
                  f"{100 * handled:.0f}", f"{g.latency_ms.median():.1f}"])
    write_table("tab_e5_faults", ["Injected fault", "Expected", "Observed", "Handled (\\%)", "Median ms"], t,
                f"Fault injection: {n} requests per fault type against the deployed API.", "tab:e5b", align="lcccc")
    handled_all = ((fr.status.astype(str) == fr.expected.astype(str)) & fr.has_message).mean()
    macro("EfiveHandled", f"{100 * handled_all:.1f}")
    macro("EfiveFaultTypes", fr.fault.nunique())
    macro("EfiveServerErrors", int(fr.status.astype(str).str.startswith("5").sum()))
    out["faults"] = fr

    # (c1) sensitivity sweep: decision threshold
    model, card = load_artifacts()
    X_tr, X_te, y_tr, y_te = data.split(df, seed=config.SEED)
    proba = model.predict_proba(X_te)[:, 1]
    sw = pd.DataFrame([classification_metrics(y_te.to_numpy(), proba, t) for t in np.round(np.arange(0.05, 0.96, 0.05), 2)])
    sw.to_csv(RAW / "e5c_threshold_sweep.csv", index=False)
    fig, ax = plt.subplots(figsize=COL)
    ax.plot(sw.threshold, sw.sensitivity, "o-", ms=3, label="sensitivity")
    ax.plot(sw.threshold, sw.specificity, "s-", ms=3, label="specificity")
    ax.axhline(config.TARGET_RECALL, ls="--", lw=0.7, color="gray")
    ax.axvline(card["threshold"], ls=":", lw=0.8, color="k", label=f"chosen t = {card['threshold']:.2f}")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Test-set value")
    ax.legend()
    ax.set_title("Sensitivity sweep of the decision threshold")
    save_fig(fig, "fig_e5_threshold")
    plt.close(fig)

    # (c2) sensitivity sweep: number of permutations M of the baseline explainer
    background = X_tr.sample(min(50, len(X_tr)), random_state=0)
    patients = range(5 if quick else 20)
    Ms = [10, 25, 50, 100, 200, 400]
    ref_M = 400 if quick else 2000
    mrows = []
    for i in patients:
        x = X_te.iloc[[i]]
        ref = permutation_shapley(model, x, background, n_permutations=ref_M, seed=999)
        for M in Ms:
            t0 = time.perf_counter()
            phi = permutation_shapley(model, x, background, n_permutations=M, seed=i)
            mrows.append({"patient": i, "M": M, "latency_ms": (time.perf_counter() - t0) * 1000,
                          "rmse_vs_ref": float(np.sqrt(np.mean((phi - ref) ** 2)))})
    mc = pd.DataFrame(mrows)
    mc.to_csv(RAW / "e5c_permutation_sweep.csv", index=False)
    g = mc.groupby("M").mean(numeric_only=True)
    fig, ax1 = plt.subplots(figsize=COL)
    ax1.plot(g.index, g.rmse_vs_ref, "o-", color="#c0392b")
    ax1.set_xscale("log")
    ax1.set_xlabel("Permutations M (log)")
    ax1.set_ylabel(f"RMSE vs. M={ref_M} (log-odds)", color="#c0392b")
    ax2 = ax1.twinx()
    ax2.plot(g.index, g.latency_ms, "s--", color="#2e6fba")
    ax2.set_ylabel("Latency per patient (ms)", color="#2e6fba")
    ax1.set_title("Baseline explainer: accuracy vs. cost")
    save_fig(fig, "fig_e5_permutations")
    plt.close(fig)
    out["threshold_sweep"] = sw
    out["perm_sweep"] = mc
    return out
