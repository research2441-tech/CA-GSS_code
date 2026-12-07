"""Aggregates run files into tables and statistics (results/analysis.json + CSV tables).

Statistics:
  * corrected resampled t-test (Nadeau & Bengio): var * (1/J + n_test/n_train), df = J - 1
  * Holm adjustment inside each pre-defined family of comparisons
  * one-sided non-inferiority (and TOST equivalence) with the same corrected variance
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy import stats

RUNS = sys.argv[1] if len(sys.argv) > 1 else "runs"
OUT = sys.argv[2] if len(sys.argv) > 2 else "analysis"
os.makedirs(OUT, exist_ok=True)
MAIN = "GSS-cost"


def load():
    rows = []
    for f in glob.glob(os.path.join(RUNS, "*.json")):
        r = json.load(open(f))
        j = r["job"]
        row = dict(proto=j["proto"], split=j["split"], method=j["method"], budget=j["budget"], seed=j["seed"],
                   n_train=r.get("n_train"), n_test=r.get("n_test"), search_time=r.get("search_time", 0.0),
                   fit_time=r.get("fit_time"), predict_time=r.get("predict_time"), nfeat=r.get("nfeat"),
                   cost=r.get("cost"), best_J=r.get("best_J"), n_evals=r.get("n_evals"), sens_only=j.get("sens_only", False))
        acq = r.get("acquisition") or {}
        row.update(serial_ms=acq.get("serial_ms"), parallel_ms=acq.get("parallel_ms"), n_sources=acq.get("n_sources"),
                   n_third=acq.get("n_third_party"), sources=",".join(acq.get("sources", [])))
        for k, v in (r.get("metrics") or {}).items():
            row[k] = v
        for tag in ("miss_nan", "miss_impute", "at_t_fpr1", "at_t_f1"):
            if r.get(tag):
                for k in ("acc", "mcc", "rec", "fpr", "prec", "f1"):
                    row[f"{tag}_{k}"] = r[tag][k]
        if r.get("thresholds"):
            row.update({f"thr_{k}": v for k, v in r["thresholds"].items()})
        row["checkpoints"] = r.get("checkpoints")
        row["trace"] = r.get("trace")
        row["params"] = r.get("params")
        row["mask"] = r.get("mask")
        row["info"] = r.get("info")
        rows.append(row)
    return pd.DataFrame(rows)


def corrected_test(a, b, ratio, margin=None):
    """Paired difference a-b over J resamples; returns dict with naive and corrected inference."""
    d = np.asarray(a) - np.asarray(b)
    J = len(d); m = d.mean(); s2 = d.var(ddof=1)
    se_naive = np.sqrt(s2 / J); se_corr = np.sqrt(s2 * (1.0 / J + ratio))
    df = J - 1
    out = dict(J=J, diff=m, sd=np.sqrt(s2))
    for tag, se in (("naive", se_naive), ("corr", se_corr)):
        if se == 0:
            out[f"t_{tag}"] = np.inf if m != 0 else 0.0; out[f"p_{tag}"] = 0.0 if m != 0 else 1.0
            out[f"lo_{tag}"] = out[f"hi_{tag}"] = m
            continue
        t = m / se
        out[f"t_{tag}"] = t; out[f"p_{tag}"] = 2 * stats.t.sf(abs(t), df)
        q = stats.t.ppf(0.975, df)
        out[f"lo_{tag}"] = m - q * se; out[f"hi_{tag}"] = m + q * se
    if margin is not None:
        q90 = stats.t.ppf(0.95, df)
        lo90, hi90 = m - q90 * se_corr, m + q90 * se_corr
        out["ni_lower90"] = lo90
        out["noninferior"] = bool(lo90 > -margin)
        out["equivalent"] = bool(lo90 > -margin and hi90 < margin)
        out["p_ni"] = stats.t.sf((m + margin) / se_corr, df) if se_corr > 0 else 0.0
    return out


def holm(ps):
    ps = np.asarray(ps, float); n = len(ps); order = np.argsort(ps)
    adj = np.empty(n); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (n - rank) * ps[i]); adj[i] = min(run, 1.0)
    return adj


def summarize(df, metrics):
    g = df.groupby("method")
    out = {}
    for m, sub in g:
        out[m] = {k: (float(sub[k].mean()), float(sub[k].std(ddof=1)) if len(sub) > 1 else 0.0)
                  for k in metrics if k in sub and sub[k].notna().any()}
        out[m]["n"] = int(len(sub))
    return out


def family(df, ref, others, metric, ratio, margin=None):
    piv = df.pivot_table(index="split", columns="method", values=metric)
    res = {}
    for o in others:
        if o not in piv or ref not in piv:
            continue
        ok = piv[[ref, o]].dropna()
        res[o] = corrected_test(ok[ref].values, ok[o].values, ratio, margin)
    if res:
        for tag in ("corr", "naive"):
            adj = holm([res[o][f"p_{tag}"] for o in res])
            for o, a in zip(res, adj):
                res[o][f"p_{tag}_holm"] = float(a)
    return res


def jsonable(o):
    if isinstance(o, dict): return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    return o


def main():
    df = load()
    A = {}
    MET = ["acc", "prec", "rec", "spec", "f1", "fpr", "fnr", "mcc", "kappa", "bacc", "roc_auc", "pr_auc", "brier",
           "ece", "nll", "nfeat", "cost", "serial_ms", "parallel_ms", "n_sources", "n_third", "search_time",
           "fit_time", "predict_time", "best_J", "miss_nan_acc", "miss_nan_mcc", "miss_impute_acc", "miss_impute_mcc",
           "at_t_fpr1_fpr", "at_t_fpr1_rec", "at_t_fpr1_prec", "at_t_fpr1_mcc", "at_t_f1_mcc", "at_t_f1_acc"]
    main_methods = ["LR", "SVM", "RF", "XGB", "CAT", "LGBM", "XGB-T", "CAT-T", "LGBM-T", "IG-CAT", "CAT-local",
                    "LGBM-local", "GSS-count", "GSS-cost", "RS-cost", "GA-cost", "PSO-cost"]
    # ---------------- E1 grouped primary
    g = df[(df.proto == "grouped") & (df.budget == 100) & (df.seed == 1) & df.method.isin(main_methods)]
    ratio = float((g.n_test / g.n_train).mean()) if len(g) else 0.25
    A["grouped"] = summarize(g, MET)
    A["grouped_ratio"] = ratio
    others = [m for m in main_methods if m != MAIN]
    A["grouped_stats_mcc"] = family(g, MAIN, others, "mcc", ratio, margin=0.01)
    A["grouped_stats_acc"] = family(g, MAIN, others, "acc", ratio, margin=0.005)
    # best all-feature tuned baseline vs the cost-aware search
    A["grouped_stats_lat"] = family(g, MAIN, others, "serial_ms", ratio)
    # Friedman over methods (MCC), splits as blocks
    piv = g.pivot_table(index="split", columns="method", values="mcc").dropna(axis=1)
    if piv.shape[1] > 2 and piv.shape[0] > 2:
        fr = stats.friedmanchisquare(*[piv[c].values for c in piv])
        ranks = piv.rank(axis=1, ascending=False).mean().sort_values()
        A["friedman_mcc"] = {"chi2": float(fr.statistic), "p": float(fr.pvalue), "ranks": ranks.to_dict()}
    # optimiser family at matched budget (inner objective and test MCC)
    opt = ["RS-cost", "GA-cost", "PSO-cost"]
    A["opt_stats_J"] = family(g, MAIN, opt, "best_J", ratio)
    A["opt_stats_mcc"] = family(g, MAIN, opt, "mcc", ratio)
    A["opt_stats_cost"] = family(g, MAIN, opt, "cost", ratio)
    # anytime curves: incumbent J by evaluation count and by wall clock
    curves = {}
    for m in ["GSS-cost", "RS-cost", "GA-cost", "PSO-cost", "GSS-count"]:
        sub = g[g.method == m]
        by_eval, by_time = [], []
        for _, r in sub.iterrows():
            tr = pd.DataFrame(r.trace)
            best = tr["J"].cummin().values
            by_eval.append(best[:100] if len(best) >= 100 else np.r_[best, [best[-1]] * (100 - len(best))])
            grid = np.arange(0, 241, 10)
            by_time.append([tr.loc[tr.t <= t, "J"].min() if (tr.t <= t).any() else np.nan for t in grid])
        if by_eval:
            curves[m] = {"eval_mean": np.mean(by_eval, 0).tolist(), "eval_sd": np.std(by_eval, 0, ddof=1).tolist(),
                         "time_grid": list(range(0, 241, 10)), "time_mean": np.nanmean(by_time, 0).tolist(),
                         "eval_runs": np.array(by_eval).tolist()}
    A["curves"] = curves
    # checkpoints in main runs (test MCC at 25, 50, 100 evaluations)
    ck = {}
    for m in ["GSS-cost", "RS-cost", "GA-cost", "PSO-cost", "GSS-count"]:
        sub = g[g.method == m]
        d = {25: [], 50: [], 100: []}
        for _, r in sub.iterrows():
            for c in (25, 50):
                if r.checkpoints and str(c) in r.checkpoints:
                    d[c].append(r.checkpoints[str(c)]["mcc"])
            d[100].append(r.mcc)
        ck[m] = {c: (float(np.mean(v)), float(np.std(v, ddof=1))) for c, v in d.items() if len(v) > 1}
    A["checkpoints_main"] = ck
    # source selection frequency
    selfreq = {}
    for m in ["GSS-cost", "GSS-count", "RS-cost", "GA-cost", "PSO-cost"]:
        sub = g[g.method == m]
        cnt = {}
        for s in sub.sources:
            for x in s.split(","):
                cnt[x] = cnt.get(x, 0) + 1
        selfreq[m] = {"counts": cnt, "n": int(len(sub))}
    A["source_freq"] = selfreq
    feat = {}
    for m in ["GSS-cost", "GSS-count"]:
        sub = g[g.method == m]
        if len(sub):
            feat[m] = np.mean(np.array(list(sub["mask"])), 0).tolist()
    A["feature_freq"] = feat
    # alpha (fusion weight) chosen
    A["alpha"] = {m: [r["alpha"] for r in g[g.method == m].params if r and "alpha" in r]
                  for m in ["GSS-cost", "GSS-count", "RS-cost", "GA-cost", "PSO-cost"]}
    A["restarts"] = [r.get("restarts") for r in g[g.method == "GSS-cost"]["info"] if r]
    # ---------------- duplicate-free and random protocols
    for proto in ("dedup", "random"):
        sub = df[(df.proto == proto)]
        A[proto] = summarize(sub, MET)
        rr = float((sub.n_test / sub.n_train).mean()) if len(sub) else 0.25
        ref = MAIN if proto == "dedup" else "GSS-count"
        oth = [m for m in sub.method.unique() if m != ref]
        A[proto + "_stats_mcc"] = family(sub, ref, oth, "mcc", rr, margin=0.01)
        A[proto + "_stats_acc"] = family(sub, ref, oth, "acc", rr, margin=0.005)
    # ---------------- ablation (splits 0-4)
    ab = df[(df.proto == "grouped") & (df.budget == 100) & (df.seed == 1) & (df.split < 5)]
    var = ["GSS-cost-norot", "GSS-cost-noadapt", "GSS-cost-norestart", "GSS-cost-catonly", "GSS-cost-l0", "GSS-cost-l0.2",
           "GSS-count"]
    abl = ab[ab.method.isin(var + [MAIN])]
    A["ablation"] = summarize(abl, MET)
    A["ablation_stats_mcc"] = family(abl, MAIN, [v for v in var if v.startswith("GSS-cost-") and not v.startswith("GSS-cost-l")], "mcc", ratio)
    A["ablation_stats_J"] = family(abl, MAIN, [v for v in var if v.startswith("GSS-cost-") and not v.startswith("GSS-cost-l")], "best_J", ratio)
    A["tradeoff_stats_mcc"] = family(abl, MAIN, ["GSS-cost-l0", "GSS-cost-l0.2"], "mcc", ratio)
    loc = ab[ab.method.isin(["GSS-cost-l0.2", "CAT-local", "LGBM-local", "GSS-cost"])]
    A["local_vs_l02_mcc"] = family(loc, "GSS-cost-l0.2", ["CAT-local", "LGBM-local", "GSS-cost"], "mcc", ratio)
    A["ablation_local"] = summarize(loc, MET)
    # ---------------- budget scaling (split 0, B=200, seeds 11, 12)
    bs = df[(df.proto == "grouped") & (df.budget == 200)]
    scal = {}
    for m, sub in bs.groupby("method"):
        d = {}
        for _, r in sub.iterrows():
            for c, v in (r.checkpoints or {}).items():
                d.setdefault(int(c), []).append((v["J"], v["mcc"], v["cost"]))
            d.setdefault(200, []).append((r.best_J, r.mcc, r.cost))
        scal[m] = {c: {"J": float(np.mean([x[0] for x in v])), "mcc": float(np.mean([x[1] for x in v])),
                       "cost": float(np.mean([x[2] for x in v])), "n": len(v)} for c, v in sorted(d.items())}
    A["budget_scaling"] = scal
    # ---------------- sensitivity (inner objective only)
    se = df[df.sens_only == True]
    A["sensitivity"] = {r.method: {"J": r.best_J, "cost": r.cost, "nfeat": r.nfeat} for _, r in se.iterrows()}
    # ---------------- independent 2021 corpus
    h = df[df.proto == "hann"]
    A["hann"] = summarize(h, MET)
    rh = float((h.n_test / h.n_train).mean()) if len(h) else 0.25
    A["hann_stats_mcc"] = family(h, MAIN, [m for m in h.method.unique() if m != MAIN], "mcc", rh, margin=0.01)
    A["hann_stats_acc"] = family(h, MAIN, [m for m in h.method.unique() if m != MAIN], "acc", rh, margin=0.005)
    A["hann_source_freq"] = {m: h[h.method == m].sources.str.split(",").explode().value_counts().to_dict()
                             for m in ("GSS-cost", "GSS-count")}
    json.dump(jsonable(A), open(os.path.join(OUT, "analysis.json"), "w"), indent=1)
    df.drop(columns=["trace", "checkpoints", "params", "mask", "info"]).to_csv(os.path.join(OUT, "all_runs.csv"), index=False)
    print("runs:", len(df), "| protocols:", df.groupby("proto").size().to_dict())


if __name__ == "__main__":
    main()
