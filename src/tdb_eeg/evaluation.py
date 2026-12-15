"""Recording-level metrics and participant-cluster bootstrap (protocol v1, Evaluation)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def balanced_accuracy(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> float:
    yhat = p >= thr
    tpr = yhat[y == 1].mean()
    tnr = (~yhat[y == 0]).mean()
    return float(0.5 * (tpr + tnr))


def auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


METRICS = {"balanced_accuracy": balanced_accuracy, "roc_auc": auc, "brier": brier, "ece": ece}


def cluster_bootstrap(groups: np.ndarray, stat, n_boot: int = 10_000, seed: int = 0) -> np.ndarray:
    """Resample participants with replacement, keeping each participant's recordings together.
    stat(index_array) -> float. Returns the bootstrap distribution."""
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    members = {g: np.nonzero(groups == g)[0] for g in ids}
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(ids, size=len(ids), replace=True)])
        out[b] = stat(idx)
    return out


def paired_difference(y, p_a, p_b, groups, metric=balanced_accuracy, n_boot=10_000, seed=0) -> dict:
    """Point estimate, 95% percentile interval and two-sided bootstrap p-value of metric(a) - metric(b),
    using the same participant resamples for both models."""
    diff = lambda idx: metric(y[idx], p_a[idx]) - metric(y[idx], p_b[idx])
    dist = cluster_bootstrap(groups, diff, n_boot, seed)
    dist = dist[np.isfinite(dist)]
    est = diff(np.arange(len(y)))
    p = 2 * min((dist <= 0).mean(), (dist >= 0).mean())
    return {"estimate": float(est), "ci95": [float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))],
            "p_value": float(min(1.0, p)), "n_boot": int(len(dist))}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    keys = sorted(pvals, key=pvals.get)
    out, running = {}, 0.0
    for r, k in enumerate(keys):
        running = max(running, min(1.0, (len(keys) - r) * pvals[k]))
        out[k] = running
    return out
