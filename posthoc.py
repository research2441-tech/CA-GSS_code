"""Post-hoc analyses that need refitted models or the raw data.

  1. duplicate / contamination statistics of the corpora under random and grouped splits
  2. held-out permutation importance by acquisition source (indicators of a source permuted jointly)
  3. deployment measurements: single-page latency, batch throughput, serialized size, peak memory
  4. log-normal perturbation of the modelled source latencies (robustness of the latency ranking)
Writes posthoc.json.
"""
import json, os, pickle, sys, time, tracemalloc, glob
import numpy as np
from sklearn.model_selection import train_test_split
import data_sources as dsrc
from run_jobs import make_split, Wrap
from search_core import Fused, Single, default_model
from metrics import all_metrics

RUNS = sys.argv[1] if len(sys.argv) > 1 else "runs"
OUT = sys.argv[2] if len(sys.argv) > 2 else "posthoc.json"


def run_file(proto, split, method):
    f = os.path.join(RUNS, f"{proto}__s{split}__{method}__r1__B{60 if proto == 'hann' else 100}.json")
    return json.load(open(f)) if os.path.exists(f) else None


def contamination():
    out = {}
    u = dsrc.load_uci()
    vec = u.groups
    _, counts = np.unique(vec, return_counts=True)
    lab = {}
    for g, y in zip(vec, u.y):
        lab.setdefault(g, set()).add(int(y))
    conflict = [g for g, s in lab.items() if len(s) > 1]
    rows_conf = int(np.isin(vec, conflict).sum())
    rates = []
    for seed in (11, 23, 37, 53, 71):
        tr, te = train_test_split(np.arange(len(u.y)), test_size=0.2, stratify=u.y, random_state=seed)
        seen = set(vec[tr]); rates.append(float(np.mean([v in seen for v in vec[te]])))
    out["uci"] = {"rows": int(len(u.y)), "distinct_vectors": int(len(counts)), "max_copies": int(counts.max()),
                  "vectors_with_copies": int((counts > 1).sum()), "rows_in_repeated_vectors": int(counts[counts > 1].sum()),
                  "conflicting_vectors": len(conflict), "rows_in_conflicting_vectors": rows_conf,
                  "random_split_test_rows_seen_in_train": [float(np.mean(rates)), float(np.std(rates, ddof=1))],
                  "copies_hist": {int(k): int(v) for k, v in zip(*np.unique(counts, return_counts=True))}}
    dd = dsrc.load_uci(dedup=True)
    out["uci_dedup_rows"] = int(len(dd.y))
    h = dsrc.load_hannousse()
    _, hc = np.unique(h.groups, return_counts=True)
    rates = []
    for seed in (11, 23, 37, 53, 71):
        tr, te = train_test_split(np.arange(len(h.y)), test_size=0.2, stratify=h.y, random_state=seed)
        seen = set(h.groups[tr]); rates.append(float(np.mean([g in seen for g in h.groups[te]])))
    hv = dsrc._vector_groups(h.X)
    out["hann"] = {"urls": int(len(h.y)), "registered_domains": int(len(hc)), "max_urls_per_domain": int(hc.max()),
                   "urls_sharing_domain": int(hc[hc > 1].sum()), "distinct_feature_vectors": int(len(np.unique(hv))),
                   "random_split_test_domain_seen": [float(np.mean(rates)), float(np.std(rates, ddof=1))],
                   "phishing": int(h.y.sum()), "n_features": int(h.d),
                   "external": int(h.external_mask().sum())}
    return out


def refit(proto, split, method):
    r = run_file(proto, split, method)
    if r is None:
        return None
    ds, tr, te, inner = make_split(proto, split)
    if "mask" in r:
        mask = np.array(r["mask"], bool)
    else:
        mask = np.ones(ds.d, bool)
    if method.startswith("GSS") or method.endswith("-cost"):
        model = Fused(r["params"])
    elif method == "LGBM-T":
        model = Single("lgb", r["params"])
    elif method == "IG-CAT":
        model = Wrap(default_model("CAT", int(mask.sum())))
    else:
        model = Wrap(default_model(method, ds.d))
    model.fit(ds.X[tr][:, mask], ds.y[tr])
    return ds, tr, te, mask, model, r


def perm_importance(proto, method, splits, reps=5):
    """Mean over all resamples; a source that a model does not use contributes exactly zero."""
    res = {}; used = 0
    for s in splits:
        got = refit(proto, s, method)
        if got is None:
            continue
        used += 1
        for sname in dsrc.SOURCE_NAMES:
            res.setdefault(sname, [])
        ds, tr, te, mask, model, r = got
        Xte = ds.X[te][:, mask]; y = ds.y[te]
        base = all_metrics(y, model.predict_proba1(Xte))["mcc"]
        cols = np.where(mask)[0]
        rng = np.random.default_rng(100 + s)
        for si, sname in enumerate(dsrc.SOURCE_NAMES):
            idx = [k for k, j in enumerate(cols) if ds.S[j, si]]
            if not idx:
                continue
            drops = []
            for _ in range(reps):
                Xp = Xte.copy(); perm = rng.permutation(len(y))
                Xp[:, idx] = Xp[perm][:, idx]
                drops.append(base - all_metrics(y, model.predict_proba1(Xp))["mcc"])
            res[sname].append(float(np.mean(drops)))
        for sname in dsrc.SOURCE_NAMES:          # pad sources this model does not use with zero
            while len(res[sname]) < used:
                res[sname].append(0.0)
    return {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n": len(v),
                "n_used": int(sum(1 for x in v if x != 0.0))} for k, v in res.items() if v}


def deployment(proto="grouped", split=0, methods=("GSS-cost", "LGBM-T", "CAT", "XGB", "LGBM", "RF", "LR")):
    out = {}
    for m in methods:
        got = refit(proto, split, m)
        if got is None:
            continue
        ds, tr, te, mask, model, r = got
        Xte = ds.X[te][:, mask]
        for _ in range(20):
            model.predict_proba1(Xte[:1])
        ts = []
        for i in range(300):
            x = Xte[i % len(Xte): i % len(Xte) + 1]
            t0 = time.perf_counter(); model.predict_proba1(x); ts.append(time.perf_counter() - t0)
        big = np.tile(Xte, (20, 1))
        t0 = time.perf_counter(); model.predict_proba1(big); tb = time.perf_counter() - t0
        tracemalloc.start(); model.predict_proba1(big); _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        size = len(pickle.dumps(model))
        acq = ds.acquisition(mask)
        out[m] = {"single_ms_median": float(np.median(ts) * 1e3), "single_ms_p95": float(np.percentile(ts, 95) * 1e3),
                  "throughput_pages_s": float(len(big) / tb), "model_kb": size / 1024, "peak_predict_mb": peak / 2 ** 20,
                  "nfeat": int(mask.sum()), "serial_ms": acq["serial_ms"], "parallel_ms": acq["parallel_ms"],
                  "n_third": acq["n_third_party"], "sources": acq["sources"]}
    return out


def latency_perturbation(proto="grouped", methods=("GSS-cost", "GSS-count", "GSS-cost-l0.2", "LGBM-T"), draws=10000, sigma=0.5):
    """Each source latency multiplied by exp(sigma*z), z ~ N(0,1), independently per draw."""
    rng = np.random.default_rng(7)
    ds = dsrc.load_uci()
    Z = np.exp(sigma * rng.standard_normal((draws, len(dsrc.SOURCE_NAMES))))
    lat = ds.lat[None, :] * Z
    out = {}
    allm = np.ones(ds.d, bool)
    full_src = ds.sources_of(allm)
    full_ser = (lat * full_src).sum(1); full_par = (lat * full_src).max(1)
    for m in methods:
        sers, pars = [], []
        for f in glob.glob(os.path.join(RUNS, f"{proto}__s*__{m}__r1__B100.json")):
            r = json.load(open(f))
            mask = np.array(r["mask"], bool) if "mask" in r else allm
            src = ds.sources_of(mask)
            sers.append((lat * src).sum(1)); pars.append((lat * src).max(1))
        if not sers:
            continue
        ser = np.mean(sers, 0); par = np.mean(pars, 0)
        out[m] = {"serial_median": float(np.median(ser)), "serial_q": [float(np.percentile(ser, 2.5)), float(np.percentile(ser, 97.5))],
                  "parallel_median": float(np.median(par)), "parallel_q": [float(np.percentile(par, 2.5)), float(np.percentile(par, 97.5))],
                  "serial_saving_vs_all_median": float(np.median(1 - ser / full_ser)),
                  "serial_saving_vs_all_q": [float(np.percentile(1 - ser / full_ser, 2.5)), float(np.percentile(1 - ser / full_ser, 97.5))],
                  "p_serial_below_all": float(np.mean(ser < full_ser)), "n_splits": len(sers)}
    out["all_features"] = {"serial_median": float(np.median(full_ser)), "parallel_median": float(np.median(full_par))}
    return out


if __name__ == "__main__":
    res = {"contamination": contamination()}
    print("contamination done", flush=True)
    res["perm_uci"] = {m: perm_importance("grouped", m, range(10)) for m in ("GSS-cost", "LGBM-T")}
    print("perm done", flush=True)
    res["perm_hann"] = {m: perm_importance("hann", m, range(5)) for m in ("GSS-cost",)}
    res["deployment"] = deployment()
    print("deploy done", flush=True)
    res["latency_perturbation"] = latency_perturbation()
    json.dump(res, open(OUT, "w"), indent=1)
