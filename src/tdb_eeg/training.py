"""Nested leave-one-participant-out training (protocol v1, Training and selection).

Inside an outer fold only the outer-training participants are touched: the scaler, the inner
folds, hyperparameter selection and the number of final epochs all come from them."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config, evaluation, features, models, preprocessing
from .graph import SensorGraph

NEURAL_GRID = [dict(width=w, lr=lr) for w in (16, 32) for lr in (1e-3, 3e-3)]
CORE_FIXED = dict(h=0.25, lam=0.9)
LOGREG_C = [0.01, 0.1, 1.0, 10.0]


def inner_folds(participants: list[int], k: int, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(sorted(participants)))
    return [sorted(int(p) for p in order[i::k]) for i in range(k)]


@dataclass
class FoldData:
    """Filtered recordings scaled with statistics of `fit_on` participants only."""
    x: np.ndarray            # (R, n, L) scaled, float32
    steps: np.ndarray        # (R, W, n, STEP) float32, a zero-copy view of x
    y: np.ndarray
    groups: np.ndarray
    scaler: preprocessing.FoldScaler = field(repr=False)

    @classmethod
    def build(cls, filtered: np.ndarray, y, groups, fit_on: list[int]) -> "FoldData":
        sc = preprocessing.FoldScaler().fit([filtered[r] for r in np.nonzero(np.isin(groups, fit_on))[0]])
        x = np.empty(filtered.shape, dtype=np.float32)
        for i, f in enumerate(filtered):
            x[i] = sc.transform(np.asarray(f, dtype=np.float64))
        R, n, L = x.shape
        steps = x.reshape(R, n, L // config.STEP, config.STEP).transpose(0, 2, 1, 3)
        return cls(x, steps, np.asarray(y), np.asarray(groups), sc)


def _batches(n, size, rng):
    order = rng.permutation(n)
    return [order[i:i + size] for i in range(0, n, size)]


def predict_neural(model, steps: np.ndarray, device, batch: int = 8) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(steps), batch):
            out.append(torch.sigmoid(model(torch.from_numpy(np.ascontiguousarray(steps[i:i + batch])).to(device))).cpu().numpy())
    return np.concatenate(out)


def fit_neural(kind: str, graph: SensorGraph, cfg: dict, tr_steps, tr_y, seed: int, device,
               va_steps=None, va_y=None, epochs: int | None = None, core: dict | None = None):
    """Train one model. With a validation set: early stopping on (balanced accuracy, AUC, -Brier).
    Without one: train for exactly `epochs` epochs."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = models.build_model(kind, graph, cfg["width"], **(core or CORE_FIXED)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=config.WEIGHT_DECAY)
    lossf = torch.nn.BCEWithLogitsLoss()
    W = tr_steps.shape[1]
    crop = max(1, int(round(W * config.TRAIN_CROP_FRACTION)))
    yt = torch.tensor(tr_y, dtype=torch.float32)
    best, best_key, best_epoch, wait = None, None, 0, 0
    n_epochs = epochs if epochs is not None else config.MAX_EPOCHS
    for ep in range(1, n_epochs + 1):
        model.train()
        for idx in _batches(len(tr_steps), config.BATCH_SIZE, rng):
            starts = rng.integers(0, W - crop + 1, size=len(idx))
            xb = np.stack([tr_steps[i, s:s + crop] for i, s in zip(idx, starts)])
            loss = lossf(model(torch.from_numpy(xb).to(device)), yt[idx].to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if va_steps is None:
            continue
        p = predict_neural(model, va_steps, device)
        key = (evaluation.balanced_accuracy(va_y, p), evaluation.auc(va_y, p), -evaluation.brier(va_y, p))
        if best_key is None or key > best_key:
            best, best_key, best_epoch, wait = copy.deepcopy(model.state_dict()), key, ep, 0
        else:
            wait += 1
            if wait >= config.PATIENCE:
                break
    if va_steps is not None:
        model.load_state_dict(best)
    return model, best_epoch, best_key


def select_neural(kind, graph, filtered, y, groups, train_ids, device, k_inner=3, core=None) -> tuple[dict, int, list]:
    """Pick the configuration with the best mean inner-validation balanced accuracy (ties: AUC);
    the final epoch count is the median of that configuration's inner best epochs."""
    folds = inner_folds(train_ids, k_inner, config.SELECTION_SEED)
    table = []
    for cfg in NEURAL_GRID:
        keys, eps = [], []
        for va_ids in folds:
            tr_ids = [p for p in train_ids if p not in va_ids]
            fd = FoldData.build(filtered, y, groups, tr_ids)
            tr, va = np.isin(groups, tr_ids), np.isin(groups, va_ids)
            _, ep, key = fit_neural(kind, graph, cfg, fd.steps[tr], fd.y[tr], config.SELECTION_SEED, device,
                                    fd.steps[va], fd.y[va], core=core)
            keys.append(key[:2])
            eps.append(ep)
        table.append((tuple(np.nanmean(np.array(keys), axis=0)), cfg, int(np.median(eps)), keys))
    best = max(table, key=lambda t: t[0])
    return best[1], max(1, best[2]), [(t[1], t[0], t[3]) for t in table]


def classical_features(kind: str, x: np.ndarray) -> np.ndarray:
    fun = {"bandpower": features.bandpower, "riemann": features.covariance,
           "bandpower_mid": features.bandpower_mid, "qc": features.qc}[kind]
    return np.stack([fun(np.asarray(r, dtype=np.float64)) for r in x])


class ClassicalModel:
    """Logistic regression on band power or on Riemannian tangent vectors; C chosen on inner folds."""

    def __init__(self, kind: str, C: float):
        self.kind, self.C = kind, C

    def fit(self, raw_feats, y):
        f = raw_feats
        if self.kind == "riemann":
            self.ts_ = features.TangentSpace().fit(raw_feats)
            f = self.ts_.transform(raw_feats)
        self.clf_ = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=5000)).fit(f, y)
        return self

    def predict_proba(self, raw_feats):
        f = self.ts_.transform(raw_feats) if self.kind == "riemann" else raw_feats
        return self.clf_.predict_proba(f)[:, 1]


def select_classical(kind, filtered, y, groups, train_ids, k_inner=3) -> tuple[float, list]:
    folds = inner_folds(train_ids, k_inner, config.SELECTION_SEED)
    table = []
    for C in LOGREG_C:
        keys = []
        for va_ids in folds:
            tr_ids = [p for p in train_ids if p not in va_ids]
            fd = FoldData.build(filtered, y, groups, tr_ids)
            tr, va = np.isin(groups, tr_ids), np.isin(groups, va_ids)
            feats = classical_features(kind, fd.x)
            p = ClassicalModel(kind, C).fit(feats[tr], fd.y[tr]).predict_proba(feats[va])
            keys.append((evaluation.balanced_accuracy(fd.y[va], p), evaluation.auc(fd.y[va], p)))
        table.append((tuple(np.nanmean(np.array(keys), axis=0)), C))
    return max(table, key=lambda t: t[0])[1], table
