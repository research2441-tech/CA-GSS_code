"""Search spaces, learners, the inner-CV evaluator and the four optimisers.

Optimisers (all consume exactly `budget` unique objective evaluations):
  GSS  grouped swarm search with angle-encoded feature masks (the classical
       implementation of the quantum-inspired angle representation; formerly WQSMO)
  GA   generational genetic algorithm with elitism
  PSO  binary PSO (sigmoid) for the mask + continuous PSO for the genes
  RS   random search over the same mixed space
"""
import time
import warnings
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ spaces
# (name, low, high, scale) ; scale in {int, lin, log}
SPACE_FUSED = [
    ("xgb_n", 100, 400, "int"), ("xgb_depth", 3, 8, "int"), ("xgb_lr", 0.01, 0.20, "log"),
    ("xgb_sub", 0.60, 1.00, "lin"), ("xgb_col", 0.60, 1.00, "lin"), ("xgb_l2", 0.0, 10.0, "lin"),
    ("cat_n", 100, 400, "int"), ("cat_depth", 4, 8, "int"), ("cat_lr", 0.01, 0.20, "log"),
    ("cat_l2", 1.0, 10.0, "lin"), ("alpha", 0.0, 1.0, "lin"),
]
SPACE_XGB = SPACE_FUSED[:6]
SPACE_CAT = SPACE_FUSED[6:10]
SPACE_LGBM = [
    ("lgb_n", 100, 600, "int"), ("lgb_leaves", 15, 127, "int"), ("lgb_lr", 0.01, 0.20, "log"),
    ("lgb_sub", 0.60, 1.00, "lin"), ("lgb_col", 0.60, 1.00, "lin"), ("lgb_l2", 0.0, 10.0, "lin"),
    ("lgb_minchild", 5, 50, "int"),
]


def decode(u, space):
    out = {}
    for uk, (n, lo, hi, sc) in zip(u, space):
        uk = float(np.clip(uk, 0, 1))
        if sc == "log":
            v = float(np.exp(np.log(lo) + uk * (np.log(hi) - np.log(lo))))
            v = round(v, 4)
        elif sc == "int":
            v = int(round(lo + uk * (hi - lo)))
        else:
            v = round(lo + uk * (hi - lo), 3)
        out[n] = v
    return out


# ---------------------------------------------------------------- learners
def _xgb(p):
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=p["xgb_n"], max_depth=p["xgb_depth"], learning_rate=p["xgb_lr"],
                             subsample=p["xgb_sub"], colsample_bytree=p["xgb_col"], reg_lambda=p["xgb_l2"],
                             tree_method="hist", n_jobs=1, verbosity=0, random_state=0)


def _cat(p):
    import catboost as cb
    return cb.CatBoostClassifier(iterations=p["cat_n"], depth=p["cat_depth"], learning_rate=p["cat_lr"],
                                 l2_leaf_reg=p["cat_l2"], thread_count=1, verbose=0, random_seed=0,
                                 allow_writing_files=False)


def _lgb(p):
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=p["lgb_n"], num_leaves=p["lgb_leaves"], learning_rate=p["lgb_lr"],
                              subsample=p["lgb_sub"], subsample_freq=1, colsample_bytree=p["lgb_col"],
                              reg_lambda=p["lgb_l2"], min_child_samples=p["lgb_minchild"], n_jobs=1,
                              verbose=-1, random_state=0)


class Fused:
    """p(x) = alpha * p_xgb(x) + (1 - alpha) * p_cat(x).  alpha=0 -> CatBoost only."""

    def __init__(self, p):
        self.p, self.a = p, p.get("alpha", 0.0)
        self.mx = _xgb(p) if self.a > 0 else None
        self.mc = _cat(p) if self.a < 1 else None

    def fit(self, X, y):
        if self.mx is not None:
            self.mx.fit(X, y)
        if self.mc is not None:
            self.mc.fit(X, y)
        return self

    def predict_proba1(self, X):
        p = 0.0
        if self.mx is not None:
            p = p + self.a * self.mx.predict_proba(X)[:, 1]
        if self.mc is not None:
            p = p + (1 - self.a) * self.mc.predict_proba(X)[:, 1]
        return np.asarray(p)


class Single:
    def __init__(self, kind, p):
        self.m = {"xgb": _xgb, "cat": _cat, "lgb": _lgb}[kind](p)

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def predict_proba1(self, X):
        return self.m.predict_proba(X)[:, 1]


def default_model(name, d):
    """Default-level baselines (identical to the settings of the earlier version)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb, catboost as cb, lightgbm as lgb
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
    if name == "SVM":
        return make_pipeline(StandardScaler(), SVC(C=2.0, kernel="rbf", class_weight="balanced",
                                                   probability=True, random_state=0))
    if name == "RF":
        return RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", n_jobs=1, random_state=0)
    if name == "XGB":
        return xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.85,
                                 colsample_bytree=0.85, tree_method="hist", n_jobs=1, verbosity=0, random_state=0)
    if name == "CAT":
        return cb.CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05, l2_leaf_reg=3, thread_count=1,
                                     verbose=0, random_seed=0, allow_writing_files=False)
    if name == "LGBM":
        return lgb.LGBMClassifier(n_estimators=300, num_leaves=31, learning_rate=0.05, subsample=0.85,
                                  subsample_freq=1, colsample_bytree=0.85, n_jobs=1, verbose=-1, random_state=0)
    raise KeyError(name)


# ---------------------------------------------------------------- evaluator
def f1_fpr(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return f1, fp / max(fp + tn, 1)


class Evaluator:
    """J(b,u) = (1 - mean F1) + lam_fp * mean FPR + penalty(b), scored by inner CV.

    penalty: 'count' -> lam * |b|/d ; 'cost' -> lam * c(b) ; 'none' -> 0.
    A candidate whose (mask, decoded hyper-parameters) was already scored is
    answered from the cache and does not consume budget.
    """

    def __init__(self, ds, tr_idx, inner_folds, kind, space, penalty="cost", lam=0.05, lam_fp=0.10,
                 budget=100, fixed_mask=None):
        self.ds, self.tr, self.folds = ds, tr_idx, inner_folds
        self.kind, self.space, self.penalty, self.lam, self.lam_fp = kind, space, penalty, lam, lam_fp
        self.budget, self.fixed_mask = budget, fixed_mask
        self.cache, self.log, self.n, self.proposals = {}, [], 0, 0
        self.t0 = time.time()
        self.best = None
        self._traj = []

    def remaining(self):
        return self.budget - self.n

    def build(self, params):
        if self.kind == "fused":
            return Fused(params)
        if self.kind == "catonly":
            return Fused(dict(params, alpha=0.0))
        return Single(self.kind, params)

    def pen(self, mask):
        if self.penalty == "count":
            return self.lam * mask.sum() / self.ds.d
        if self.penalty == "cost":
            return self.lam * self.ds.cost(mask)
        return 0.0

    def __call__(self, mask, u):
        self.proposals += 1
        mask = np.asarray(mask, bool) if self.fixed_mask is None else self.fixed_mask
        params = decode(u, self.space)
        if self.kind == "catonly":
            params["alpha"] = 0.0
        key = (mask.tobytes(), tuple(sorted(params.items())))
        if key in self.cache:
            return self.cache[key]
        if self.n >= self.budget:
            return np.inf
        X, y = self.ds.X[self.tr][:, mask], self.ds.y[self.tr]
        f1s, fprs = [], []
        for a, b in self.folds:
            m = self.build(params).fit(X[a], y[a])
            f1, fpr = f1_fpr(y[b], m.predict_proba1(X[b]))
            f1s.append(f1); fprs.append(fpr)
        J = (1 - np.mean(f1s)) + self.lam_fp * np.mean(fprs) + self.pen(mask)
        self.n += 1
        self.cache[key] = J
        if self.best is None or J < self.best[0]:
            self.best = (J, mask.copy(), params)
        self.log.append({"eval": self.n, "t": round(time.time() - self.t0, 3), "J": round(float(J), 6),
                         "best": round(float(self.best[0]), 6), "f1": round(float(np.mean(f1s)), 5),
                         "fpr": round(float(np.mean(fprs)), 5), "nfeat": int(mask.sum()),
                         "cost": round(self.ds.cost(mask), 5)})
        self._traj.append((self.n, self.best[1].copy(), dict(self.best[2]), self.best[0]))
        return J

    def incumbent_at(self, n_eval):
        """Best configuration known after n_eval unique evaluations."""
        cand = [t for t in self._traj if t[0] <= n_eval]
        return cand[-1] if cand else None


def ensure_kmin(mask, prob, kmin=3):
    if mask.sum() < kmin:
        mask = mask.copy()
        mask[np.argsort(-prob)[:kmin]] = True
    return mask


# ---------------------------------------------------------------- optimisers
def run_gss(ev, d, h, rng, Np=10, g=5, q=0.6, eta=0.05, w=0.7, e=0.3, mu=0.08, kmin=3,
            rotation=True, adaptive=True, restart=True, patience=6, eps=1e-4):
    """Grouped swarm search with angle-encoded masks (classical, no quantum hardware)."""
    T = max(int(np.ceil(ev.budget / Np)), 2)            # nominal iteration count for the schedule
    lo, hi = 0.18 * np.pi, 0.41 * np.pi
    theta = rng.uniform(lo, hi, (Np, d))
    U = rng.uniform(0, 1, (Np, h)); V = np.zeros((Np, h))
    P = np.sin(theta) ** 2
    B = np.array([ensure_kmin(rng.random(d) < P[i], P[i], kmin) for i in range(Np)])
    J = np.array([ev(B[i], U[i]) for i in range(Np)])
    gi = int(np.argmin(J)); bGL, uGL, JGL = B[gi].copy(), U[gi].copy(), J[gi]
    groups = [list(range(k, min(k + g, Np))) for k in range(0, Np, g)]
    stall, t, n_restart = 0, 0, 0
    while ev.remaining() > 0 and ev.proposals < 20 * ev.budget:
        tau = min(t / (T - 1), 1.0)
        if adaptive:
            we, wg, wl = e * (1 - tau), 0.35 + 0.55 * tau, 1 - 0.5 * tau
        else:
            we, wg, wl = e, 0.65, 0.75
        for grp in groups:
            li = grp[int(np.argmin(J[grp]))]
            bLL, uLL = B[li].copy(), U[li].copy()
            for i in grp:
                if i == 0:
                    continue                                   # elite slot, reset below
                r1, r2 = rng.random(d), rng.random(d)
                drive = wl * r1 * (bLL.astype(float) - B[i]) + wg * r2 * (bGL.astype(float) - B[i])
                if rotation:
                    theta[i] = theta[i] + q * eta * drive + 0.05 * q * we * rng.standard_normal(d)
                else:
                    p = np.clip(np.sin(theta[i]) ** 2 + q * eta * drive + 0.05 * q * we * rng.standard_normal(d),
                                0.01, 0.99)
                    theta[i] = np.arcsin(np.sqrt(p))
                redraw = rng.random(d) < mu * max(0.1, 1 - tau)
                theta[i][redraw] = rng.uniform(eps, np.pi / 2 - eps, redraw.sum())
                theta[i] = np.clip(theta[i], eps, np.pi / 2 - eps)
                r3, r4 = rng.random(h), rng.random(h)
                V[i] = w * V[i] + eta * wl * r3 * (uLL - U[i]) + eta * wg * r4 * (uGL - U[i]) \
                    + rng.normal(0, 0.015 * max(we, 1e-3), h)
                U[i] = np.clip(U[i] + V[i], 0, 1)
                gre = rng.random(h) < 0.5 * mu * max(0.1, 1 - tau)
                U[i][gre] = rng.random(gre.sum())
                Pi = np.sin(theta[i]) ** 2
                B[i] = ensure_kmin(rng.random(d) < Pi, Pi, kmin)
                J[i] = ev(B[i], U[i])
                if ev.remaining() <= 0:
                    break
        k = int(np.argmin(J))
        if J[k] < JGL - 1e-12:
            bGL, uGL, JGL, stall = B[k].copy(), U[k].copy(), J[k], 0
        else:
            stall += 1
        # elitist reset of monkey 0 to the evaluated global-best mask (preserved exactly)
        theta[0] = np.arcsin(np.sqrt(np.clip(bGL.astype(float), 0.01, 0.99)))
        B[0], U[0], J[0] = bGL.copy(), uGL.copy(), JGL
        if restart and stall >= patience:
            theta[1:] = rng.uniform(lo, hi, (Np - 1, d)); U[1:] = rng.random((Np - 1, h)); V[1:] = 0
            stall, n_restart = 0, n_restart + 1
        t += 1
    return {"iterations": t, "restarts": n_restart}


def run_ga(ev, d, h, rng, Np=10, pc=0.9, sigma=0.1, kmin=3):
    pm = 1.0 / d
    B = np.array([ensure_kmin(rng.random(d) < 0.6, np.full(d, .5), kmin) for _ in range(Np)])
    U = rng.random((Np, h))
    J = np.array([ev(B[i], U[i]) for i in range(Np)])
    gen = 0
    while ev.remaining() > 0 and ev.proposals < 20 * ev.budget:
        e = int(np.argmin(J))
        nB, nU = [B[e].copy()], [U[e].copy()]
        while len(nB) < Np:
            def tour():
                a, b = rng.integers(0, Np, 2)
                return a if J[a] <= J[b] else b
            p1, p2 = tour(), tour()
            if rng.random() < pc:
                cm = rng.random(d) < 0.5; cu = rng.random(h) < 0.5
                cb = np.where(cm, B[p1], B[p2]); cuv = np.where(cu, U[p1], U[p2])
            else:
                cb, cuv = B[p1].copy(), U[p1].copy()
            flip = rng.random(d) < pm
            cb = np.where(flip, ~cb, cb)
            cuv = np.clip(cuv + rng.normal(0, sigma, h) * (rng.random(h) < 0.3), 0, 1)
            nB.append(ensure_kmin(cb, np.full(d, .5), kmin)); nU.append(cuv)
        B, U = np.array(nB), np.array(nU)
        J = np.array([J[e]] + [ev(B[i], U[i]) for i in range(1, Np)])
        gen += 1
    return {"iterations": gen}


def run_pso(ev, d, h, rng, Np=10, w=0.7, c1=1.5, c2=1.5, vmax=4.0, kmin=3):
    Vb = rng.uniform(-1, 1, (Np, d)); Vu = np.zeros((Np, h))
    B = np.array([ensure_kmin(rng.random(d) < 0.6, np.full(d, .5), kmin) for _ in range(Np)])
    U = rng.random((Np, h))
    J = np.array([ev(B[i], U[i]) for i in range(Np)])
    PB, PU, PJ = B.copy(), U.copy(), J.copy()
    g = int(np.argmin(PJ)); it = 0
    while ev.remaining() > 0 and ev.proposals < 20 * ev.budget:
        for i in range(Np):
            r1, r2 = rng.random(d), rng.random(d)
            Vb[i] = np.clip(w * Vb[i] + c1 * r1 * (PB[i].astype(float) - B[i]) + c2 * r2 * (PB[g].astype(float) - B[i]),
                            -vmax, vmax)
            prob = 1 / (1 + np.exp(-Vb[i]))
            B[i] = ensure_kmin(rng.random(d) < prob, prob, kmin)
            r3, r4 = rng.random(h), rng.random(h)
            Vu[i] = np.clip(w * Vu[i] + c1 * r3 * (PU[i] - U[i]) + c2 * r4 * (PU[g] - U[i]), -0.3, 0.3)
            U[i] = np.clip(U[i] + Vu[i], 0, 1)
            J[i] = ev(B[i], U[i])
            if J[i] < PJ[i]:
                PB[i], PU[i], PJ[i] = B[i].copy(), U[i].copy(), J[i]
            if ev.remaining() <= 0:
                break
        g = int(np.argmin(PJ)); it += 1
    return {"iterations": it}


def run_rs(ev, d, h, rng, kmin=3, search_mask=True):
    while ev.remaining() > 0 and ev.proposals < 20 * ev.budget:
        if search_mask:
            rate = rng.uniform(0.3, 1.0)
            b = ensure_kmin(rng.random(d) < rate, rng.random(d), kmin)
        else:
            b = np.ones(d, bool)
        ev(b, rng.random(h))
    return {"iterations": ev.n}


OPTIMISERS = {"GSS": run_gss, "GA": run_ga, "PSO": run_pso, "RS": run_rs}
