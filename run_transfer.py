"""Temporally separated cross-dataset test: train on the 2021 corpus, test on the 2023 corpus.

Both corpora are reduced to the same lexical URL features (url_features.py).
Training-side model selection uses registered-domain grouped inner CV only.
Test hosts that also occur in the training corpus are removed before testing.
"""
import json, sys, time
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
import data_sources as dsrc
import url_features as uf
from search_core import Evaluator, OPTIMISERS, SPACE_FUSED, SPACE_LGBM, Fused, Single, default_model
from metrics import all_metrics


class Plain:
    def __init__(self, name, X, y, feats, groups):
        self.name, self.X, self.y, self.features, self.groups = name, X, y, feats, groups
        self.d = X.shape[1]
    def cost(self, mask):          # lexical features need no network source
        return 0.0
    def acquisition(self, mask):
        return {"serial_ms": 0.05, "parallel_ms": 0.05, "n_sources": 1, "n_third_party": 0, "sources": ["url"]}


def main(out):
    h = dsrc.load_hannousse()
    purls, py, pdom = dsrc.load_phiusiil_urls()
    hreg = set(dsrc.registered_domain(u).lower() for u in h.urls)
    preg = np.array([dsrc.registered_domain(u).lower() for u in purls])
    keep = np.array([r not in hreg for r in preg])
    res = {"phiusiil_total": int(len(purls)), "phiusiil_overlap_removed": int((~keep).sum())}
    # share of URLs with a non-trivial path, per class and corpus (collection artefact check)
    def has_path(u):
        x = u.split("://", 1)[-1]
        return int("/" in x and len(x.split("/", 1)[1].strip("/")) > 0)
    res["path_share"] = {
        "hann_phish": float(np.mean([has_path(u) for u, t in zip(h.urls, h.y) if t == 1])),
        "hann_legit": float(np.mean([has_path(u) for u, t in zip(h.urls, h.y) if t == 0])),
        "phiu_phish": float(np.mean([has_path(u) for u, t in zip(purls[keep], py[keep]) if t == 1])),
        "phiu_legit": float(np.mean([has_path(u) for u, t in zip(purls[keep], py[keep]) if t == 0])),
    }
    for view in ("full", "host"):
        Xh, names = uf.matrix(h.urls, view)
        Xp, _ = uf.matrix(purls[keep], view)
        yp = py[keep]
        ds = Plain("Hann-lex-" + view, Xh, h.y, names, h.groups)
        tr = np.arange(len(h.y))
        inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=77).split(Xh, h.y, h.groups))
        rv = {"n_features": len(names), "features": names}
        for m in ["LR", "RF", "XGB", "CAT", "LGBM"]:
            t0 = time.time(); mdl = default_model(m, ds.d).fit(Xh, h.y)
            rv[m] = all_metrics(yp, mdl.predict_proba(Xp)[:, 1]); rv[m]["time"] = time.time() - t0
        rng = np.random.default_rng(5)
        ev = Evaluator(ds, tr, inner, "lgb", SPACE_LGBM, penalty="none", lam=0, budget=60, fixed_mask=np.ones(ds.d, bool))
        OPTIMISERS["RS"](ev, ds.d, len(SPACE_LGBM), rng, search_mask=False)
        mdl = Single("lgb", ev.best[2]).fit(Xh, h.y)
        rv["LGBM-T"] = all_metrics(yp, mdl.predict_proba1(Xp)); rv["LGBM-T"]["inner_J"] = float(ev.best[0])
        ev = Evaluator(ds, tr, inner, "fused", SPACE_FUSED, penalty="count", lam=0.02, budget=60)
        OPTIMISERS["GSS"](ev, ds.d, len(SPACE_FUSED), np.random.default_rng(6), restart=True)
        J, mk, pk = ev.best
        mdl = Fused(pk).fit(Xh[:, mk], h.y)
        rv["GSS-count"] = all_metrics(yp, mdl.predict_proba1(Xp[:, mk])); rv["GSS-count"]["nfeat"] = int(mk.sum())
        rv["GSS-count"]["inner_J"] = float(J)
        # in-domain reference: grouped 5-fold on the 2021 corpus with the same features
        acc = []
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=3).split(Xh, h.y, h.groups):
            m = default_model("LGBM", ds.d).fit(Xh[a], h.y[a])
            acc.append(all_metrics(h.y[b], m.predict_proba(Xh[b])[:, 1]))
        rv["in_domain_LGBM"] = {k: float(np.mean([x[k] for x in acc])) for k in ("acc", "mcc", "roc_auc", "f1")}
        res[view] = rv
        print(view, {k: round(v["acc"], 4) for k, v in rv.items() if isinstance(v, dict) and "acc" in v}, flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
