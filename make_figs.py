"""Result figures (grayscale) from analysis/analysis.json, analysis/all_runs.csv, posthoc.json and transfer.json."""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
INK, G1, G2, G3, G4 = "#000000", "#444444", "#777777", "#a8a8a8", "#d4d4d4"
NAMES = {"LR": "LR", "SVM": "SVM", "RF": "RF", "XGB": "XGB", "CAT": "CAT", "LGBM": "LGBM", "XGB-T": "XGB-T",
         "CAT-T": "CAT-T", "LGBM-T": "LGBM-T", "GSS-count": "GSS-count", "GSS-cost": "GSS-cost", "RS-cost": "RS-cost",
         "GA-cost": "GA-cost", "PSO-cost": "PSO-cost", "IG-CAT": "IG-CAT"}


def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, weight="bold", va="bottom")


def fig_protocols(A, P, out):
    c = P["contamination"]["uci"]
    hist = {int(k): v for k, v in c["copies_hist"].items()}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.6], "wspace": 0.32})
    ks = sorted(hist)
    a.vlines(ks, 0.7, [hist[k] for k in ks], color=G2, lw=1.4)
    a.plot(ks, [hist[k] for k in ks], "o", ms=3.2, color=INK)
    a.set_yscale("log"); a.set_ylim(0.7, 6000); a.set_xlabel("copies of a feature vector"); a.set_ylabel("distinct vectors")
    a.set_yticks([1, 10, 100, 1000]); a.set_yticklabels(["1", "10", "100", "1k"])
    a.set_title("Repeated vectors in the UCI corpus")
    a.text(0.97, 0.95, f"{c['distinct_vectors']:,} vectors\n{c['conflicting_vectors']} with both labels",
           transform=a.transAxes, ha="right", va="top", fontsize=7)
    letter(a, "a")
    meths = [m for m in ["LR", "SVM", "RF", "XGB", "CAT", "LGBM", "GSS-count"] if m in A.get("random", {})]
    protos = [("random", "P3 random"), ("grouped", "P1 grouped"), ("dedup", "P2 duplicate-free")]
    marks = {"random": ("o", "white"), "grouped": ("s", INK), "dedup": ("^", G3)}
    x = np.arange(len(meths))
    for k, (p, lab) in enumerate(protos):
        vals = [A.get(p, {}).get(m, {}).get("mcc", [np.nan])[0] for m in meths]
        sds = [A.get(p, {}).get(m, {}).get("mcc", [np.nan, np.nan])[1] for m in meths]
        mk, fc = marks[p]
        b.errorbar(x + (k - 1) * 0.22, vals, yerr=sds, fmt=mk, mfc=fc, mec=INK, ecolor=G2, ms=4.5, lw=0.8, capsize=0, label=lab)
    b.set_xticks(x); b.set_xticklabels([NAMES[m] for m in meths])
    b.set_ylabel("test MCC (mean ± SD)"); b.set_title("Score under three partitioning protocols")
    b.legend(loc="lower right", ncol=3, handletextpad=0.3, columnspacing=0.9)
    lo = np.nanmin([A.get(p, {}).get(m, {}).get("mcc", [np.nan])[0] for p, _ in protos for m in meths])
    b.set_ylim(lo - 0.06, None)
    letter(b, "b", dx=-0.1)
    fig.savefig(out); return fig


def fig_main(A, runs, out):
    g = runs[(runs.proto == "grouped") & (runs.budget == 100) & (runs.seed == 1)]
    order = ["LR", "SVM", "IG-CAT", "RF", "XGB", "CAT", "LGBM", "XGB-T", "CAT-T", "LGBM-T", "GSS-count", "RS-cost",
             "GA-cost", "PSO-cost", "GSS-cost"]
    order = [m for m in order if m in set(g.method)]
    med = {m: g[g.method == m].mcc.mean() for m in order}
    order = sorted(order, key=lambda m: med[m])
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.42})
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        v = g[g.method == m].mcc.values
        col = INK if m == "GSS-cost" else G2
        a.scatter(v, i + rng.uniform(-0.15, 0.15, len(v)), s=7, color=col if m == "GSS-cost" else G3, lw=0, zorder=2)
        a.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=col, lw=1.6, zorder=3)
    a.set_yticks(range(len(order))); a.set_yticklabels([NAMES[m] for m in order])
    a.get_yticklabels()[order.index("GSS-cost")].set_weight("bold") if "GSS-cost" in order else None
    a.set_xlabel("test MCC per outer resample (bar: mean)"); a.set_title(f"Grouped protocol, $J_r$ = {g[g.method == order[0]].shape[0]}")
    letter(a, "a", dx=-0.3)
    S = A.get("grouped_stats_mcc", {})
    comps = [m for m in order if m in S]
    y = np.arange(len(comps))
    for i, m in enumerate(comps):
        s = S[m]
        b.plot([s["lo_naive"], s["hi_naive"]], [i + 0.14] * 2, color=G3, lw=2.2, solid_capstyle="butt")
        b.plot([s["lo_corr"], s["hi_corr"]], [i - 0.14] * 2, color=INK, lw=1.0)
        b.plot(s["diff"], i - 0.14, "o", ms=3.5, color=INK)
    b.axvline(0, color=G2, lw=0.6); b.axvline(-0.01, color=G2, lw=0.6, ls="--")
    b.set_yticks(y); b.set_yticklabels([NAMES[m] for m in comps])
    b.set_xlabel("MCC difference, GSS-cost minus comparator")
    b.set_title("95% intervals: naive (grey) and corrected (black)")
    b.text(-0.0105, len(comps) - 0.35, "margin", ha="right", fontsize=6.5, color=G1)
    letter(b, "b", dx=-0.3)
    fig.savefig(out); return fig


def fig_tradeoff(A, runs, out):
    g = runs[(runs.proto == "grouped") & (runs.budget == 100) & (runs.seed == 1) & (runs.split < 5)]
    show = [("LGBM-T", "s", "white", "LGBM-T (all)"), ("CAT", "D", "white", "CAT (all)"), ("GSS-count", "^", G3, "GSS-count"),
            ("GSS-cost-l0", "v", G3, r"GSS, $\lambda_c$=0"), ("GSS-cost", "o", INK, r"GSS, $\lambda_c$=0.05"),
            ("GSS-cost-l0.2", "P", G1, r"GSS, $\lambda_c$=0.2"), ("GA-cost", "X", G2, "GA-cost"), ("CAT-local", "<", G4, "CAT-local"),
            ("LGBM-local", ">", G4, "LGBM-local")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.3})
    for m, mk, fc, lab in show:
        sub = g[g.method == m]
        if not len(sub):
            continue
        a.scatter(sub.serial_ms / 1000, sub.mcc, marker=mk, s=16, facecolor=fc, edgecolor=INK, lw=0.5, alpha=0.55)
        a.scatter(sub.serial_ms.mean() / 1000, sub.mcc.mean(), marker=mk, s=60, facecolor=fc, edgecolor=INK, lw=1.1, label=lab, zorder=3)
        b.scatter(sub.n_third.mean() + 0.0, sub.mcc.mean(), marker=mk, s=60, facecolor=fc, edgecolor=INK, lw=1.1, zorder=3)
        b.errorbar(sub.n_third.mean(), sub.mcc.mean(), xerr=sub.n_third.std(ddof=1), yerr=sub.mcc.std(ddof=1), fmt="none",
                   ecolor=G3, lw=0.7, zorder=1)
    a.set_xlabel(r"serial acquisition latency $L_{ser}$ (s, modelled)"); a.set_ylabel("test MCC")
    a.set_title("Accuracy against acquisition time (splits 1–5)")
    a.legend(loc="lower right", fontsize=6.3, ncol=2, handletextpad=0.2, columnspacing=0.6, borderaxespad=0.2, markerscale=0.6)
    b.set_xlabel("third-party services queried $E$"); b.set_ylabel("test MCC (mean ± SD)")
    b.set_title("Accuracy against privacy exposure")
    b.set_xlim(-0.5, 6.5)
    letter(a, "a", dx=-0.17); letter(b, "b", dx=-0.17)
    lo = g[g.method.isin([s[0] for s in show])].mcc.min()
    a.set_ylim(lo - 0.05, None)
    fig.savefig(out); return fig


def fig_convergence(A, out):
    C = A["curves"]; BS = A.get("budget_scaling", {})
    st = {"GSS-cost": ("-", INK, 1.4), "RS-cost": ("--", G1, 1.0), "GA-cost": ("-.", G2, 1.0), "PSO-cost": (":", G1, 1.2),
          "GSS-count": ("-", G3, 1.0)}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.45), gridspec_kw={"wspace": 0.42})
    for m, (ls, col, lw) in st.items():
        if m not in C:
            continue
        y = np.array(C[m]["eval_mean"]); x = np.arange(1, len(y) + 1)
        if m != "GSS-count":
            axs[0].plot(x, y, ls=ls, color=col, lw=lw, label=m)
        t = np.array(C[m]["time_grid"]); ym = np.array(C[m]["time_mean"])
        if m != "GSS-count":
            axs[1].plot(t, ym, ls=ls, color=col, lw=lw)
    axs[0].set_xlabel("unique evaluations"); axs[0].set_ylabel("best inner objective $J$")
    axs[0].set_title("Matched evaluations"); axs[0].legend(loc="upper right", fontsize=6.4, handlelength=2.2)
    axs[1].set_xlabel("wall-clock time (s)"); axs[1].set_title("Matched wall-clock time")
    for m, (ls, col, lw) in st.items():
        if m not in BS or m == "GSS-count":
            continue
        ks = sorted(int(k) for k in BS[m]); ys = [BS[m][str(k)]["mcc"] if str(k) in BS[m] else BS[m][k]["mcc"] for k in ks]
        axs[2].plot(ks, ys, ls=ls, color=col, lw=lw, marker="o", ms=2.8)
    axs[2].set_xlabel("budget $B$ (evaluations)"); axs[2].set_ylabel("test MCC (2 seeds)")
    axs[2].set_title("Budget scaling, split 1")
    for i, ax in enumerate(axs):
        letter(ax, "abc"[i], dx=-0.3)
    fig.savefig(out); return fig


def fig_missing(A, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw={"wspace": 0.25})
    for ax, key, meths, ttl, floor in [(a, "grouped", ["RF", "CAT", "LGBM", "LGBM-T", "GSS-count", "GSS-cost"], "UCI, grouped", 0.0),
                                       (b, "hann", ["RF", "CAT", "LGBM", "LGBM-T", "GSS-count", "GSS-cost"], "2021 corpus, domain-grouped", 0.0)]:
        D = A.get(key, {})
        meths = [m for m in meths if m in D]
        x = np.arange(len(meths)); w = 0.26
        for k, (fld, hatch, fc, lab) in enumerate([("mcc", None, INK, "all indicators"),
                                                   ("miss_impute_mcc", "////", "white", "third-party imputed (training mode)"),
                                                   ("miss_nan_mcc", None, G3, "third-party missing")]):
            v = [D[m].get(fld, [np.nan])[0] for m in meths]
            ax.bar(x + (k - 1) * w, v, w, color=fc, hatch=hatch, edgecolor=INK, lw=0.5, label=lab)
        ax.set_xticks(x); ax.set_xticklabels([NAMES[m] for m in meths], rotation=25, ha="right", fontsize=6.8)
        ax.set_ylim(floor, 1.0); ax.set_title(ttl)
    a.set_ylabel("test MCC (mean)")
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), fontsize=6.8)
    letter(a, "a", dx=-0.13); letter(b, "b", dx=-0.1)
    fig.savefig(out); return fig


def fig_sources_used(A, P, out):
    names = ["url", "dns", "tls", "port", "page", "whois", "traffic", "pagerank", "search", "backlink", "reputation"]
    pretty = ["URL", "DNS", "TLS", "port", "page", "WHOIS", "traffic", "page rank", "search", "backlink", "reputation"]
    meths = [m for m in ["GSS-count", "GSS-cost", "RS-cost", "GA-cost", "PSO-cost"] if m in A["source_freq"]]
    M = np.array([[A["source_freq"][m]["counts"].get(s, 0) / max(A["source_freq"][m]["n"], 1) for s in names] for m in meths])
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.55), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.35})
    im = a.imshow(M, cmap="Greys", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            a.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=6.2, color="white" if M[i, j] > 0.55 else INK)
    a.set_xticks(range(len(names))); a.set_xticklabels(pretty, rotation=45, ha="right", fontsize=6.8)
    a.set_yticks(range(len(meths))); a.set_yticklabels(meths)
    a.set_title("Share of resamples that query each source")
    for sp in a.spines.values(): sp.set_visible(False)
    a.tick_params(length=0)
    letter(a, "a", dx=-0.2)
    PI = P.get("perm_uci", {})
    for k, (m, col) in enumerate([("GSS-cost", INK), ("LGBM-T", G3)]):
        d = PI.get(m, {})
        vals = [d.get(s, {}).get("mean", 0.0) for s in names]
        sds = [d.get(s, {}).get("sd", 0.0) for s in names]
        y = np.arange(len(names)) + (k - 0.5) * 0.38
        b.barh(y, vals, 0.36, xerr=sds, color=col, edgecolor=INK, lw=0.4, error_kw={"lw": 0.6, "ecolor": G2}, label=m)
    b.set_yticks(range(len(names))); b.set_yticklabels(pretty, fontsize=6.8); b.invert_yaxis()
    b.set_xlabel("MCC drop when the source is permuted")
    b.set_title("Held-out permutation by source")
    b.legend(loc="lower right", fontsize=6.4)
    b.axvline(0, color=G2, lw=0.5)
    letter(b, "b", dx=-0.3)
    fig.savefig(out); return fig


def fig_transfer(T, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.3})
    meths = ["LR", "RF", "XGB", "CAT", "LGBM", "LGBM-T", "GSS-count"]
    x = np.arange(len(meths)); w = 0.36
    for k, (view, fc, hatch, lab) in enumerate([("full", INK, None, "full-URL indicators"), ("host", "white", "////", "host-name indicators")]):
        v = [T[view][m]["mcc"] for m in meths]
        a.bar(x + (k - 0.5) * w, v, w, color=fc, hatch=hatch, edgecolor=INK, lw=0.5, label=lab)
        ind = T[view]["in_domain_LGBM"]["mcc"]
        a.axhline(ind, color=G2, lw=0.7, ls="--" if view == "full" else ":")
    a.set_xticks(x); a.set_xticklabels(meths, rotation=25, ha="right"); a.set_ylabel("MCC on 2022–2023 URLs")
    a.set_title("Trained on the 2021 corpus, tested on PhiUSIIL")
    a.legend(loc="upper left", fontsize=6.4, ncol=2)
    a.set_ylim(min(0, min(T[v][m]["mcc"] for v in ("full", "host") for m in meths)) - 0.02, 1.0)
    letter(a, "a", dx=-0.12)
    ps = T["path_share"]
    lab = ["2021\nphishing", "2021\nlegitimate", "2023\nphishing", "2023\nlegitimate"]
    vals = [ps["hann_phish"], ps["hann_legit"], ps["phiu_phish"], ps["phiu_legit"]]
    b.bar(range(4), vals, color=[G2, "white", G2, "white"], edgecolor=INK, lw=0.6)
    for i, v in enumerate(vals):
        b.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.8)
    b.set_xticks(range(4)); b.set_xticklabels(lab, fontsize=6.6); b.set_ylim(0, 1.12)
    b.set_ylabel("share of URLs with a path"); b.set_title("Collection difference")
    letter(b, "b", dx=-0.25)
    fig.savefig(out); return fig


ALL = {"fig3_protocols": fig_protocols, "fig4_main": fig_main, "fig5_tradeoff": fig_tradeoff, "fig6_convergence": fig_convergence,
       "fig7_missing": fig_missing, "fig8_sources_used": fig_sources_used, "fig9_transfer": fig_transfer}

if __name__ == "__main__":
    base, outdir = sys.argv[1], sys.argv[2]
    A = json.load(open(os.path.join(base, "analysis", "analysis.json")))
    runs = pd.read_csv(os.path.join(base, "analysis", "all_runs.csv"))
    P = json.load(open(os.path.join(base, "posthoc.json"))) if os.path.exists(os.path.join(base, "posthoc.json")) else {}
    T = json.load(open(os.path.join(base, "transfer.json"))) if os.path.exists(os.path.join(base, "transfer.json")) else None
    for name, fn in ALL.items():
        try:
            if name == "fig3_protocols": fn(A, P, f"{outdir}/{name}.png")
            elif name in ("fig4_main", "fig5_tradeoff"): fn(A, runs, f"{outdir}/{name}.png")
            elif name == "fig8_sources_used": fn(A, P, f"{outdir}/{name}.png")
            elif name == "fig9_transfer": fn(T, f"{outdir}/{name}.png")
            else: fn(A, f"{outdir}/{name}.png")
            print("ok", name)
        except Exception as e:
            print("skip", name, type(e).__name__, e)
