"""Schematic figures: framework overview (Fig. 1) and indicator-to-source map (Fig. 2). Grayscale only."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import data_sources as dsrc

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "savefig.dpi": 400})

INK, MID, LIGHT, PALE = "#111111", "#555555", "#bdbdbd", "#efefef"


def box(ax, x, y, w, h, title, body=None, fill=PALE, lw=0.9, ls="-", tsize=7.6, bsize=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                fc=fill, ec=INK, lw=lw, ls=ls))
    if body:
        ax.text(x + w / 2, y + h - 0.026, title, ha="center", va="top", fontsize=tsize, weight="bold", color=INK)
        ax.text(x + w / 2, y + h / 2 - 0.022, body, ha="center", va="center", fontsize=bsize, color=INK,
                linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize, weight="bold", color=INK)
    return (x, y, w, h)


def arrow(ax, p, q, ls="-", rad=0.0, lw=0.9, color=INK):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=lw, ls=ls, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


def route(ax, pts, ls="-", lw=0.9, color=INK):
    """Orthogonal connector through the given points; arrow head on the last segment."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], ls=ls, lw=lw, color=color, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=8, lw=lw, ls=ls,
                                 color=color, shrinkA=0, shrinkB=1))


def fig_framework(out):
    fig = plt.figure(figsize=(7.2, 3.55))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    # lane labels
    ax.text(0.012, 0.955, "Partitioning (no test information)", fontsize=7.2, style="italic", color=MID)
    ax.text(0.012, 0.635, "Search inside one training partition", fontsize=7.2, style="italic", color=MID)
    ax.text(0.012, 0.225, "Evaluation and deployment accounting", fontsize=7.2, style="italic", color=MID)
    # row 1
    b1 = box(ax, 0.012, 0.715, 0.17, 0.215, "Corpora",
             "UCI 2012: 30 indicators\n2021 corpus: 87 + URL\n2023 corpus: URL only")
    b2 = box(ax, 0.235, 0.715, 0.19, 0.215, "Grouping key $g_i$",
             "identical vector (UCI)\nregistered domain (URLs)\nconflicting labels logged")
    b3 = box(ax, 0.478, 0.715, 0.19, 0.215, "Outer split",
             "StratifiedGroupKFold\n5 folds $\\times$ 2 repeats\nno group on both sides")
    b4 = box(ax, 0.722, 0.79, 0.12, 0.14, "Training", "partition $\\mathcal{D}_{tr}$", fill="white")
    b5 = box(ax, 0.868, 0.79, 0.12, 0.14, "Test", "partition $\\mathcal{D}_{te}$", fill=LIGHT)
    arrow(ax, (0.182, 0.822), (0.235, 0.822)); arrow(ax, (0.425, 0.822), (0.478, 0.822))
    arrow(ax, (0.668, 0.86), (0.722, 0.86))
    route(ax, [(0.62, 0.93), (0.62, 0.968), (0.928, 0.968), (0.928, 0.93)])
    ax.text(0.928, 0.755, "held out; used once", ha="center", fontsize=6.4, color=MID, style="italic")
    # row 2: search loop
    s1 = box(ax, 0.012, 0.31, 0.205, 0.29, "Grouped swarm search",
             "angles $\\theta_{ij}\\rightarrow p_{ij}=\\sin^2\\theta_{ij}$\nmask $\\mathbf{b}$, genes $\\mathbf{u}\\in[0,1]^{11}$\n"
             "local / global leaders\nrestart after $P$ idle steps")
    s2 = box(ax, 0.275, 0.31, 0.2, 0.29, "Inner grouped CV",
             "$K=3$ folds of $\\mathcal{D}_{tr}$\nfit XGBoost + CatBoost\n$p=\\alpha p_x+(1-\\alpha)p_c$\nmean $F_1$, mean FPR")
    s3 = box(ax, 0.533, 0.31, 0.2, 0.29, "Objective $J(\\mathbf{b},\\mathbf{u})$",
             "$(1-\\bar F_1)+\\lambda_{fp}\\overline{FPR}$\n$+\\,\\lambda_c\\,c(\\mathbf{b})$\nbudget $B$ unique\nevaluations (cache)")
    s4 = box(ax, 0.79, 0.31, 0.198, 0.29, "Acquisition cost $c(\\mathbf{b})$",
             "sources: URL, DNS, TLS,\nport, page, WHOIS, rank,\nindex, backlink, list\nshared query paid once")
    arrow(ax, (0.217, 0.50), (0.275, 0.50)); ax.text(0.246, 0.515, "$(\\mathbf{b},\\mathbf{u})$", ha="center", fontsize=6.6)
    arrow(ax, (0.475, 0.50), (0.533, 0.50))
    arrow(ax, (0.79, 0.455), (0.733, 0.455))
    route(ax, [(0.633, 0.31), (0.633, 0.268), (0.115, 0.268), (0.115, 0.31)], ls="--")
    ax.text(0.374, 0.279, "$J$ returned to the swarm", ha="center", fontsize=6.4, color=MID, style="italic")
    route(ax, [(0.782, 0.79), (0.782, 0.66), (0.375, 0.66), (0.375, 0.60)])
    # row 3
    e1 = box(ax, 0.012, 0.02, 0.22, 0.17, "Refit best $(\\mathbf{b}^{*},\\mathbf{u}^{*})$", "on all of $\\mathcal{D}_{tr}$; threshold\nfrom out-of-fold scores")
    e2 = box(ax, 0.29, 0.02, 0.22, 0.17, "Single test pass", "MCC, accuracy, FPR, PR-AUC\ncorrected $t$, Holm, TOST")
    e3 = box(ax, 0.568, 0.02, 0.2, 0.17, "Missing indicators", "third-party sources\nunavailable at test")
    e4 = box(ax, 0.79, 0.02, 0.198, 0.17, "Deployment", "sources queried, serial /\nparallel latency, privacy")
    arrow(ax, (0.232, 0.105), (0.29, 0.105)); arrow(ax, (0.51, 0.105), (0.568, 0.105)); arrow(ax, (0.768, 0.105), (0.79, 0.105))
    route(ax, [(0.988, 0.86), (0.996, 0.86), (0.996, 0.232), (0.40, 0.232), (0.40, 0.19)], color=MID, lw=0.75)
    fig.savefig(out, dpi=400)
    return fig


def fig_sources(out):
    ds = dsrc.load_uci()
    order = ["url", "dns", "tls", "port", "page", "whois", "traffic", "pagerank", "search", "backlink", "reputation"]
    pretty = {"url": "URL string", "dns": "DNS resolver", "tls": "TLS handshake", "port": "Port probe",
              "page": "Page retrieval", "whois": "WHOIS / RDAP", "traffic": "Traffic rank API",
              "pagerank": "Page-rank API", "search": "Search index", "backlink": "Backlink service",
              "reputation": "Reputation list"}
    col_order = sorted(range(ds.d), key=lambda j: (min(order.index(s) for s in ds.feat_sources[j]), j))
    fig = plt.figure(figsize=(7.2, 3.25))
    axL = fig.add_axes([0.13, 0.34, 0.15, 0.62]); axR = fig.add_axes([0.30, 0.34, 0.69, 0.62])
    lat = [dsrc.SOURCES[s][0] for s in order]
    y = np.arange(len(order))[::-1]
    for yy, s, l in zip(y, order, lat):
        third = dsrc.SOURCES[s][1]
        axL.barh(yy, max(l, 4), color=(MID if third else "white"), ec=INK, lw=0.7, height=0.62,
                 hatch=None if third else "////")
        axL.text(max(l, 4) + 35, yy, f"{l:g}" if l >= 1 else "<1", va="center", ha="right", fontsize=6.6)
    axL.set_yticks(y); axL.set_yticklabels([pretty[s] for s in order], fontsize=7)
    axL.set_xlim(0, 1700); axL.invert_xaxis(); axL.set_xlabel("modelled latency (ms)", fontsize=7)
    axL.tick_params(axis="x", labelsize=6.5)
    for sp in ("top", "left"): axL.spines[sp].set_visible(False)
    axL.yaxis.tick_right(); axL.tick_params(axis="y", length=0, pad=2)
    axL.set_yticklabels([])
    for yy, s in zip(y, order):
        axL.text(1750, yy, pretty[s], ha="right", va="center", fontsize=7)
    for ci, j in enumerate(col_order):
        for yy, s in zip(y, order):
            if s in ds.feat_sources[j]:
                axR.plot(ci, yy, "o", ms=4.6, mfc=INK, mec=INK)
            else:
                axR.plot(ci, yy, ".", ms=1.2, color=LIGHT)
    axR.set_xlim(-0.7, ds.d - 0.3); axR.set_ylim(-0.6, len(order) - 0.4)
    axR.set_yticks([]); axR.set_xticks(range(ds.d))
    axR.set_xticklabels([ds.features[j] for j in col_order], rotation=90, fontsize=5.9)
    for sp in ("top", "right", "left"): axR.spines[sp].set_visible(False)
    axR.text(0.0, 1.02, "UCI indicators (columns) and the sources each one needs (filled dots)",
             transform=axR.transAxes, fontsize=7.2)
    axL.text(0.0, 1.02, "Source", transform=axL.transAxes, fontsize=7.2, ha="right")
    fig.text(0.13, 0.035, "Bars: grey = third-party service (privacy exposure); hatched = target site or local.",
             fontsize=6.6, color=MID)
    fig.savefig(out, dpi=400)
    return fig


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    fig_framework(f"{d}/fig1_framework.png"); fig_sources(f"{d}/fig2_sources.png")
