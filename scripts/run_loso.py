"""Nested leave-one-participant-out run for one dataset (protocol v1).

For each outer participant and model: select hyperparameters on inner folds of the remaining
participants, train the final model with every seed, and predict the held-out recordings on
(1) the original data, (2) direction-flip surrogate pairs x+ / x- (Proposition 3) and
(3) the time-reversed data (supplement). One JSON file per (model, outer participant); finished
files are skipped, so the run can be stopped and resumed.

Example:  python scripts/prepare_cache.py --dataset stew --data "data/raw/STEW Dataset"
          python scripts/run_loso.py --dataset stew --out results/stew
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tdb_eeg import config, datasets, graph, mechanism, models, preprocessing, surrogates, training  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_cache  # noqa: E402

CLASSICAL = ("bandpower", "riemann", "bandpower_mid", "qc")
# amendment C: TDB-EEG with other step sizes h (sensitivity); everything else as in CORE_FIXED
H_VARIANTS = {"tdb_h005": 0.05, "tdb_h100": 1.0}
ALL_MODELS = CLASSICAL + models.NEURAL_MODELS + ("tdb_shuffled",) + tuple(H_VARIANTS)
SHUFFLE_SEED = 20261215


def load(dataset: str, variant: str, participants):
    """Filtered recordings from the shared, memory-mapped cache written by prepare_cache.py."""
    recs, filt = prepare_cache.read_cache(dataset, variant)
    keep = [i for i, r in enumerate(recs) if r.participant in set(participants)]
    if len(keep) < len(recs):
        return [recs[i] for i in keep], filt[keep]
    return recs, filt


class Surrogates:
    """Test-time surrogates (the information ladder, amendment F), made on demand and in float32 so memory
    stays bounded on long recordings. Seeded by participant and draw, so every model sees identical
    surrogates; the flip draws are exactly those of protocol v1.
      plus(d), minus(d): Proposition 3 pair (shared phases; minus reverses every inter-channel lag)
      cph(d): Proposition 4 per-channel phase surrogate
      rev: time reversal (supplement)"""

    def __init__(self, x_test: np.ndarray, groups_test: np.ndarray, n_draws: int):
        self.x, self.g, self.n_draws = x_test, groups_test, n_draws
        self.rev = np.stack([surrogates.time_reverse(x) for x in x_test]).astype(np.float32)

    def pair(self, d: int):
        pp, mm = zip(*[surrogates.flip_pair(x, np.random.default_rng([int(g), d, 7])) for x, g in zip(self.x, self.g)])
        return np.stack(pp).astype(np.float32), np.stack(mm).astype(np.float32)

    def cph(self, d: int):
        return np.stack([surrogates.channel_phase(x, np.random.default_rng([int(g), d, 11]))
                         for x, g in zip(self.x, self.g)]).astype(np.float32)

    def predict_all(self, pred):
        """pred: test array -> list of probabilities. Returns (p_plus, p_minus, p_cph) over draws."""
        pp, pm, pc = [], [], []
        for d in range(self.n_draws):
            a, b = self.pair(d)
            pp.append(pred(a)); pm.append(pred(b))
            pc.append(pred(self.cph(d)))
        return pp, pm, pc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=datasets.DATASETS, required=True)
    ap.add_argument("--variant", choices=prepare_cache.VARIANTS, default="workload",
                    help="direction = positive control: tell x+ from x- (labels 1 / 0)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="", help="unused; kept for older command lines")
    ap.add_argument("--models", default=",".join(ALL_MODELS))
    ap.add_argument("--participants", default="", help="comma list; default all")
    ap.add_argument("--outer", default="", help="only these outer folds (comma list), e.g. for a timing check")
    ap.add_argument("--seeds", default=",".join(map(str, config.SEEDS)))
    ap.add_argument("--flip-draws", type=int, default=20)
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=config.MAX_EPOCHS, help="smoke tests only")
    ap.add_argument("--reuse-selection", default="", help="results dir of the primary run: reuse its selected "
                    "configuration and epochs per (model, fold) instead of selecting again (amendment E)")
    ap.add_argument("--stop-at", type=float, default=0, help="unix time: do not start a (model, outer) unit that "
                    "would not finish by then, judged by the longest unit so far (for time-limited sessions)")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1, help="outer folds are split round-robin over workers")
    args = ap.parse_args()
    config.MAX_EPOCHS = args.max_epochs

    all_recs, _ = prepare_cache.read_cache(args.dataset, args.variant)
    parts = [int(p) for p in args.participants.split(",")] if args.participants else \
        sorted({r.participant for r in all_recs})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    import subprocess
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parents[1]).stdout.strip()
    except OSError:
        commit = "unknown"
    env = dict(commit=commit, torch=torch.__version__, numpy=np.__version__, python=sys.version.split()[0],
               device=str(torch.cuda.get_device_name(0)) if device.type == "cuda" else "cpu")
    recs, filtered = load(args.dataset, args.variant, parts)
    y = np.array([r.label for r in recs])
    groups = np.array([r.participant for r in recs])
    keys = [r.key for r in recs]
    g = graph.build_graph(recs[0].channels)
    perm = np.random.default_rng(SHUFFLE_SEED).permutation(g.n)
    seeds = [int(s) for s in args.seeds.split(",")]
    outer = [int(p) for p in args.outer.split(",")] if args.outer else parts
    outer = outer[args.worker::args.n_workers]
    torch.set_num_threads(max(1, int(__import__("os").environ.get("OMP_NUM_THREADS", "2"))))
    out_root = Path(args.out)
    print(f"{args.dataset}: {len(recs)} recordings, {len(parts)} participants, graph n={g.n} m={g.m}, device={device}", flush=True)

    longest = 0.0
    for model_name in args.models.split(","):
        for test_p in outer:
            path = out_root / model_name / f"outer_{test_p:02d}.json"
            if path.exists():
                continue
            if args.stop_at and time.time() + 1.1 * longest > args.stop_at:
                print(f"stopping before {model_name} outer {test_p:02d}: not enough time left", flush=True)
                return
            t0 = time.time()
            train_ids = [p for p in parts if p != test_p]
            filt = filtered[:, perm] if model_name == "tdb_shuffled" else filtered
            kind = "tdb" if model_name in ("tdb_shuffled",) + tuple(H_VARIANTS) else model_name
            core = dict(training.CORE_FIXED, h=H_VARIANTS[model_name]) if model_name in H_VARIANTS else dict(training.CORE_FIXED)
            fd = training.FoldData.build(filt, y, groups, train_ids)
            tr, te = groups != test_p, groups == test_p
            sur = Surrogates(fd.x[te], groups[te], args.flip_draws)
            rec = dict(model=model_name, dataset=args.dataset, outer=test_p, recordings=[keys[i] for i in np.nonzero(te)[0]],
                       y=y[te].tolist(), protocol="v1+A+B+C+D+F", variant=args.variant, seeds=seeds, environment=env)
            reused = None
            if args.reuse_selection:
                base = "tdb" if model_name in H_VARIANTS else model_name
                prior = json.loads((Path(args.reuse_selection) / base / f"outer_{test_p:02d}.json").read_text())
                reused = prior["selected"]
            if kind in CLASSICAL:
                if reused:
                    C, table = reused["C"], [[["reused"], reused["C"]]]
                else:
                    C, table = training.select_classical(kind, filt, y, groups, train_ids, args.inner_folds)
                feats = training.classical_features(kind, fd.x)
                clf = training.ClassicalModel(kind, C).fit(feats[tr], y[tr])
                pr = lambda xs: clf.predict_proba(training.classical_features(kind, xs)).tolist()
                pp, pm, pc = sur.predict_all(pr)
                rec.update(selected=dict(C=C), selection_table=[[list(k), c] for k, c in table],
                           p_orig=[pr(fd.x[te])], p_plus=[pp], p_minus=[pm], p_cph=[pc], p_rev=[pr(sur.rev)])
            else:
                if reused:
                    cfg, epochs, table = dict(width=reused["width"], lr=reused["lr"]), reused["epochs"], [["reused", [], []]]
                else:
                    cfg, epochs, table = training.select_neural(kind, g, filt, y, groups, train_ids, device, args.inner_folds, core)
                steps = lambda xs: np.stack([preprocessing.to_steps(r) for r in xs]).astype(np.float32)
                po, pp, pm, pc, prv, fx = [], [], [], [], [], []
                for s in seeds:
                    m, _, _ = training.fit_neural(kind, g, cfg, fd.steps[tr], y[tr], s, device, epochs=epochs, core=core)
                    pred = lambda xs: training.predict_neural(m, steps(xs), device).tolist()
                    po.append(pred(fd.x[te]))
                    a, b, c = sur.predict_all(pred)
                    pp.append(a); pm.append(b); pc.append(c)
                    prv.append(pred(sur.rev))
                    if kind in ("tdb", "hybrid") and sur.n_draws:   # H3 flux check on the first surrogate draw
                        a0, b0 = sur.pair(0)
                        o, q = mechanism.flux_and_prediction(m, steps(a0), steps(b0), device)
                        fx.append(dict(observed=o.tolist(), predicted=q.tolist()))
                rec.update(selected=dict(cfg, epochs=epochs, **core),
                           selection_table=[[c, list(k), kk] for c, k, kk in table],
                           n_parameters=models.n_parameters(models.build_model(kind, g, cfg["width"], **core)),
                           p_orig=po, p_plus=pp, p_minus=pm, p_cph=pc, p_rev=prv, flux=fx)
            rec["selection_reused_from"] = args.reuse_selection or None
            rec["seconds"] = round(time.time() - t0, 1)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rec))
            longest = max(longest, rec["seconds"])
            print(f"{model_name} outer {test_p:02d}: {rec['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
