"""Builds every experiment job and runs them on a process pool (resumable).

Usage:  python run_jobs.py --out runs --workers 2 [--only grouped,hann]
Each job writes one JSON file; finished jobs are skipped on restart.
"""
import argparse, json, os, sys, time, traceback
from multiprocessing import Pool
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

import data_sources as dsrc
from search_core import (Evaluator, OPTIMISERS, SPACE_FUSED, SPACE_XGB, SPACE_CAT, SPACE_LGBM,
                         decode, default_model, Fused, Single, f1_fpr)
from metrics import all_metrics

DEFAULTS = ["LR", "SVM", "RF", "XGB", "CAT", "LGBM"]
TUNED = {"XGB-T": ("xgb", SPACE_XGB), "CAT-T": ("cat", SPACE_CAT), "LGBM-T": ("lgb", SPACE_LGBM)}
_DS = {}


def get_ds(name):
    if name not in _DS:
        _DS[name] = {"UCI": lambda: dsrc.load_uci(False), "UCI-dedup": lambda: dsrc.load_uci(True),
                     "Hannousse": dsrc.load_hannousse}[name]()
    return _DS[name]


PROTOCOLS = {  # protocol: (dataset, scheme, n_splits)
    "grouped": ("UCI", "group5x2", 10),
    "dedup": ("UCI-dedup", "group5x2", 10),
    "random": ("UCI", "random5", 5),
    "hann": ("Hannousse", "group5x1", 5),
}


def make_split(proto, sid):
    dname, scheme, _ = PROTOCOLS[proto]
    ds = get_ds(dname)
    X, y, g = ds.X, ds.y, ds.groups
    if scheme == "random5":
        seed = [11, 23, 37, 53, 71][sid]
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
        inner = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(X[tr], y[tr]))
        return ds, np.sort(tr), np.sort(te), inner
    rep, fold = divmod(sid, 5)
    base = 1000 if scheme == "group5x2" else 2000
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=base + rep).split(X, y, g))
    tr, te = folds[fold]
    inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=base + 50 + sid).split(X[tr], y[tr], g[tr]))
    return ds, tr, te, inner


def parse_method(m):
    """e.g. GSS-cost, GSS-count, RS-cost, GSS-cost-norot, GSS-cost-l0.2, GSS-cost-catonly."""
    parts = m.split("-")
    opt, pen = parts[0], parts[1]
    cfg = {"opt": opt, "penalty": pen, "lam": {"cost": 0.05, "count": 0.02, "none": 0.0}[pen],
           "kind": "fused", "gss": {}}
    if opt == "GSS":
        cfg["gss"] = {"restart": pen == "cost"}       # count = original configuration of the earlier version
    for v in parts[2:]:
        if v == "norot": cfg["gss"]["rotation"] = False
        elif v == "noadapt": cfg["gss"]["adaptive"] = False
        elif v == "norestart": cfg["gss"]["restart"] = False
        elif v == "restart": cfg["gss"]["restart"] = True
        elif v == "catonly": cfg["kind"] = "catonly"
        elif v.startswith("l"): cfg["lam"] = float(v[1:])
        elif v.startswith("q"): cfg["gss"]["q"] = float(v[1:])
        elif v.startswith("eta"): cfg["gss"]["eta"] = float(v[3:])
        elif v.startswith("mu"): cfg["gss"]["mu"] = float(v[2:])
        elif v.startswith("g"): cfg["gss"]["g"] = int(v[1:])
    return cfg


def oof_thresholds(build, X, y, inner):
    """Thresholds chosen on out-of-fold training predictions only."""
    oof = np.zeros(len(y))
    for a, b in inner:
        oof[b] = build().fit(X[a], y[a]).predict_proba1(X[b])
    grid = np.unique(np.round(oof, 4))
    best_f1, t_f1, t_fpr = -1, 0.5, 1.0
    neg = y == 0
    for t in grid:
        f1, fpr = f1_fpr(y, oof, t)
        if f1 > best_f1:
            best_f1, t_f1 = f1, t
    for t in np.sort(grid):
        if (oof[neg] >= t).mean() <= 0.01:
            t_fpr = t
            break
    return {"t_f1": float(t_f1), "t_fpr1": float(t_fpr)}


class Wrap:
    """Gives sklearn estimators the predict_proba1 interface."""
    def __init__(self, m): self.m = m
    def fit(self, X, y): self.m.fit(X, y); return self
    def predict_proba1(self, X): return self.m.predict_proba(X)[:, 1]


def run_job(job):
    out = job["path"]
    if os.path.exists(out):
        return out, "skip", 0
    t0 = time.time()
    try:
        ds, tr, te, inner = make_split(job["proto"], job["split"])
        m, B, seed = job["method"], job["budget"], job["seed"]
        rng = np.random.default_rng(10_000 * job["split"] + seed)
        res = {"job": {k: v for k, v in job.items() if k != "path"}, "dataset": ds.name,
               "n_train": int(len(tr)), "n_test": int(len(te))}
        mask = np.ones(ds.d, bool)
        if m in DEFAULTS:
            build = lambda: Wrap(default_model(m, ds.d))
            res["search_time"] = 0.0
        elif m in ("CAT-local", "LGBM-local"):
            # rule-based subset: drop every indicator that needs a third-party query, default learner on the rest
            mask = ~ds.external_mask()
            base = m.split("-")[0]
            res.update(search_time=0.0, mask=mask.astype(int).tolist(), acquisition=ds.acquisition(mask), cost=ds.cost(mask))
            build = lambda: Wrap(default_model(base, int(mask.sum())))
        elif m == "IG-CAT":
            # mutual-information filter (discrete_features=True) refitted inside every inner training fold;
            # subset size k chosen by the inner objective; default CatBoost on the kept indicators
            from sklearn.feature_selection import mutual_info_classif
            ts = time.time(); scores = {}
            Xtr0, ytr0 = ds.X[tr], ds.y[tr]
            for k in (10, 15, 20, 25):
                f1s, fprs = [], []
                for a, b in inner:
                    mi = mutual_info_classif(Xtr0[a], ytr0[a], discrete_features=True, random_state=0)
                    keep = np.argsort(-mi)[:k]
                    mdl = Wrap(default_model("CAT", k)).fit(Xtr0[a][:, keep], ytr0[a])
                    f1, fpr = f1_fpr(ytr0[b], mdl.predict_proba1(Xtr0[b][:, keep]))
                    f1s.append(f1); fprs.append(fpr)
                scores[k] = (1 - np.mean(f1s)) + 0.10 * np.mean(fprs)
            kbest = min(scores, key=scores.get)
            mi = mutual_info_classif(Xtr0, ytr0, discrete_features=True, random_state=0)
            mask = np.zeros(ds.d, bool); mask[np.argsort(-mi)[:kbest]] = True
            res.update(search_time=time.time() - ts, ig_k=int(kbest), ig_scores={str(k): float(v) for k, v in scores.items()},
                       mi=mi.tolist(), mask=mask.astype(int).tolist(), acquisition=ds.acquisition(mask), cost=ds.cost(mask),
                       best_J=float(scores[kbest]))
            build = lambda: Wrap(default_model("CAT", int(mask.sum())))
        elif m in TUNED:
            kind, space = TUNED[m]
            ev = Evaluator(ds, tr, inner, kind, space, penalty="none", lam=0.0, budget=B, fixed_mask=mask)
            ts = time.time(); OPTIMISERS["RS"](ev, ds.d, len(space), rng, search_mask=False)
            res["search_time"] = time.time() - ts
            params = ev.best[2]
            build = lambda: Single(kind, params)
            res.update(best_J=float(ev.best[0]), params=params, n_evals=ev.n, trace=ev.log)
        else:
            cfg = parse_method(m)
            ev = Evaluator(ds, tr, inner, cfg["kind"], SPACE_FUSED, penalty=cfg["penalty"], lam=cfg["lam"], budget=B)
            ts = time.time()
            info = (OPTIMISERS[cfg["opt"]](ev, ds.d, len(SPACE_FUSED), rng, **cfg["gss"]) if cfg["opt"] == "GSS"
                    else OPTIMISERS[cfg["opt"]](ev, ds.d, len(SPACE_FUSED), rng))
            res["search_time"] = time.time() - ts
            J, mask, params = ev.best
            kindb = cfg["kind"]
            build = lambda: Fused(dict(params, alpha=0.0) if kindb == "catonly" else params)
            res.update(best_J=float(J), params=params, n_evals=ev.n, proposals=ev.proposals, trace=ev.log, info=info,
                       mask=mask.astype(int).tolist(), acquisition=ds.acquisition(mask), cost=ds.cost(mask))
            if job.get("sens_only"):
                with open(out, "w") as f:
                    json.dump(res, f)
                return out, "ok", time.time() - t0
            ck = {}
            for c in job.get("checkpoints", []):
                inc = ev.incumbent_at(c)
                if inc is None or c >= ev.n:
                    continue
                _, mk, pk, jk = inc
                mdl = Fused(dict(pk, alpha=0.0) if kindb == "catonly" else pk).fit(ds.X[tr][:, mk], ds.y[tr])
                pk_te = mdl.predict_proba1(ds.X[te][:, mk])
                ck[c] = dict(all_metrics(ds.y[te], pk_te), J=float(jk), nfeat=int(mk.sum()), cost=ds.cost(mk))
            res["checkpoints"] = ck
        Xtr, Xte = ds.X[tr][:, mask], ds.X[te][:, mask]
        ts = time.time(); model = build().fit(Xtr, ds.y[tr]); res["fit_time"] = time.time() - ts
        ts = time.time(); p = model.predict_proba1(Xte); res["predict_time"] = time.time() - ts
        res["metrics"] = all_metrics(ds.y[te], p)
        if job.get("save_pred"):
            res["test_idx"] = te.tolist(); res["p"] = np.round(p, 5).tolist()
        if "mask" not in res:
            res["acquisition"] = ds.acquisition(mask); res["cost"] = ds.cost(mask)
        res["nfeat"] = int(mask.sum())
        # --- third-party indicators unavailable at test time
        ext = ds.external_mask()[mask]
        if ext.any():
            Xm = Xte.copy(); Xm[:, ext] = np.nan
            try:
                res["miss_nan"] = all_metrics(ds.y[te], model.predict_proba1(Xm))
            except Exception:
                res["miss_nan"] = None
            Xi = Xte.copy()
            for j in np.where(ext)[0]:
                vals, cnt = np.unique(Xtr[:, j], return_counts=True)
                Xi[:, j] = vals[np.argmax(cnt)]
            res["miss_impute"] = all_metrics(ds.y[te], model.predict_proba1(Xi))
        else:
            res["miss_nan"] = res["miss_impute"] = res["metrics"]
        # --- operating thresholds chosen on training out-of-fold predictions
        if job.get("thresholds"):
            th = oof_thresholds(build, Xtr, ds.y[tr], inner)
            res["thresholds"] = th
            res["at_t_f1"] = all_metrics(ds.y[te], p, th["t_f1"])
            res["at_t_fpr1"] = all_metrics(ds.y[te], p, th["t_fpr1"])
        res["wall"] = time.time() - t0
        with open(out, "w") as f:
            json.dump(res, f)
        return out, "ok", time.time() - t0
    except Exception:
        with open(out + ".err", "w") as f:
            f.write(traceback.format_exc())
        return out, "error", time.time() - t0


def build_jobs(outdir):
    J = []
    def add(proto, split, method, budget=100, seed=1, prio=0, **kw):
        name = f"{proto}__s{split}__{method}__r{seed}__B{budget}.json"
        J.append(dict(proto=proto, split=split, method=method, budget=budget, seed=seed, prio=prio,
                      path=os.path.join(outdir, name), **kw))
    search_main = ["GSS-cost", "GSS-count", "RS-cost", "GA-cost", "PSO-cost"]
    for s in range(10):                                         # E1 primary grouped protocol
        for m in DEFAULTS + list(TUNED) + search_main:
            add("grouped", s, m, prio=1, save_pred=True, thresholds=(m != "SVM"), checkpoints=[25, 50])
    for s in range(5):                                          # independent 2021 corpus
        for m in ["LR", "RF", "XGB", "CAT", "LGBM", "LGBM-T", "XGB-T", "GSS-count", "GSS-cost"]:
            add("hann", s, m, budget=60, prio=2, save_pred=True, thresholds=(m not in ("LR",)), checkpoints=[25])
    for s in range(10):                                         # rule-based local-only subsets
        for m in ("CAT-local", "LGBM-local"):
            add("grouped", s, m, prio=9, save_pred=True, thresholds=True)
    for s in range(5):
        for m in ("CAT-local", "LGBM-local"):
            add("hann", s, m, budget=60, prio=9, save_pred=True, thresholds=True)
    for s in range(10):                                         # filter baseline (MI inside inner folds)
        add("grouped", s, "IG-CAT", prio=9, save_pred=True, thresholds=True)
    for s in range(10):                                         # duplicate-free protocol
        for m in DEFAULTS + list(TUNED) + ["GSS-cost", "GSS-count"]:
            add("dedup", s, m, prio=3, save_pred=False)
    for s in range(5):                                          # mechanism ablations
        for m in ["GSS-cost-norot", "GSS-cost-noadapt", "GSS-cost-norestart", "GSS-cost-catonly"]:
            add("grouped", s, m, prio=4)
    for seed in (1, 2):                                      # budget scaling / optimiser seeds
        for m in ["GSS-cost", "RS-cost", "GA-cost", "PSO-cost"]:
            add("grouped", 0, m, budget=200, seed=seed + 10, prio=5, checkpoints=[25, 50, 100, 150])
    for s in range(5):                                          # accuracy-cost trade-off
        for m in ["GSS-cost-l0", "GSS-cost-l0.2"]:
            add("grouped", s, m, prio=6)
    for s in range(5):                                          # earlier random-split protocol (secondary)
        for m in DEFAULTS + ["GSS-count"]:
            add("random", s, m, prio=7)
    for v in ["", "-q0.3", "-q0.9", "-eta0.02", "-eta0.1", "-mu0.04", "-mu0.16", "-g2", "-g10"]:
        add("grouped", 0, "GSS-cost" + v, budget=60, seed=21, prio=8, sens_only=True)
    J.sort(key=lambda j: (j["prio"], j["split"], j["method"]))
    return J


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", default=""); ap.add_argument("--maxprio", type=int, default=99)
    ap.add_argument("--minprio", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [j for j in build_jobs(a.out) if a.minprio <= j["prio"] <= a.maxprio and (not a.only or j["proto"] in a.only.split(","))]
    todo = [j for j in jobs if not os.path.exists(j["path"])]
    print(f"{len(jobs)} jobs, {len(todo)} to run", flush=True)
    t0 = time.time()
    with Pool(a.workers, maxtasksperchild=20) as pool:
        for k, (path, status, dt) in enumerate(pool.imap(run_job, todo), 1):
            print(f"[{k}/{len(todo)}] {status} {os.path.basename(path)} {dt:.0f}s  elapsed {time.time()-t0:.0f}s", flush=True)
