"""Threshold-based, correlation-based, threshold-free and calibration metrics (phishing = positive)."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix


def all_metrics(y, p, thr=0.5):
    y = np.asarray(y).astype(int); p = np.asarray(p, float)
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    n = tp + tn + fp + fn
    acc = (tp + tn) / n
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n ** 2
    kappa = (acc - pe) / (1 - pe) if pe < 1 else 0.0
    out = dict(acc=acc, prec=prec, rec=rec, spec=spec, f1=f1, fpr=fp / max(fp + tn, 1), fnr=fn / max(fn + tp, 1),
               mcc=mcc, kappa=kappa, bacc=(rec + spec) / 2, tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn))
    try:
        out["roc_auc"] = roc_auc_score(y, p); out["pr_auc"] = average_precision_score(y, p)
    except ValueError:
        out["roc_auc"] = out["pr_auc"] = float("nan")
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    out["brier"] = float(np.mean((p - y) ** 2))
    out["nll"] = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
    bins = np.minimum((p * 10).astype(int), 9)
    out["ece"] = float(sum(abs(p[bins == k].mean() - y[bins == k].mean()) * (bins == k).mean()
                           for k in range(10) if (bins == k).any()))
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in out.items()}
