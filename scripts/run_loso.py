"""Nested leave-one-participant-out run for one dataset (protocol v1).

For each outer participant and model: select hyperparameters on inner folds of the remaining
participants, train the final model with every seed, and predict the held-out recordings on
(1) the original data, (2) direction-flip surrogate pairs x+ / x- (Proposition 3) and
(3) the time-reversed data (supplement). One JSON file per (model, outer participant); finished
files are skipped, so the run can be stopped and resumed.

Example:  python scripts/run_loso.py --dataset stew --data "data/raw/STEW Dataset" --out results/stew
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
from tdb_eeg import config, data, graph, mechanism, models, preprocessing, surrogates, training  # noqa: E402

CLASSICAL = ("bandpower", "riemann", "bandpower_mid", "qc")
# amendment C: TDB-EEG with other step sizes h (sensitivity); everything else as in CORE_FIXED
H_VARIANTS = {"tdb_h005": 0.05, "tdb_h100": 1.0}
ALL_MODELS = CLASSICAL + models.NEURAL_MODELS + ("tdb_shuffled",) + tuple(H_VARIANTS)
SHUFFLE_SEED = 20261215


def cache_dir(dataset: str, task: str = "workload") -> Path:
    name = dataset if task == "workload" else f"{dataset}_{task}"
    return Path(__file__).resolve().parents[1] / "data" / "derived" / name


def load(dataset: str, path: str, participants, task: str = "workload"):
    """Filtered recordings. Uses the shared float32 cache written by prepare_cache.py when present,
    memory-mapped, so parallel workers share one copy."""
    cdir = cache_dir(dataset, task)
    if (cdir / "filtered.npy").exists():
        meta = json.loads((cdir / "meta.json").read_text())
        keep = [i for i, p in enumerate(meta["participant"]) if p in set(participants)]
        filt = np.load(cdir / "filtered.npy", mmap_mode="r")
        names = meta.get("name")
        recs = [data.Recording(meta["participant"][i], meta["label"][i], meta["session"][i], None, meta["channels"],
                               names[i] if names else None) for i in keep]
        return recs, filt[keep] if len(keep) < len(meta["participant"]) else filt
    if task != "workload":
        raise FileNotFoundError(f"run prepare_cache.py --task {task} first ({cdir})")
    if dataset == "stew":
        recs = data.load_stew(path, participants)
        filt = [preprocessing.filter_recording(r.x) for r in recs]
    else:
        recs = data.load_cogbci(path, participants)
        filt = [preprocessing.filter_recording(
            preprocessing.crop_center(preprocessing.resample_to_common(r.x, int(r.fs)), config.COGBCI["n_samples"]))
            for r in recs]
    n = {"stew": config.STEW["n_samples"], "cogbci": config.COGBCI["n_samples"]}[dataset]
    assert all(f.shape[1] == n for f in filt)
    return recs, np.stack(filt)


def direction_inputs(x_test: np.ndarray, groups_test: np.ndarray, n_draws: int):
    """Surrogate pairs seeded by participant and draw, so every model sees identical surrogates."""
    plus, minus = [], []
    for d in range(n_draws):
        pp, mm = [], []
        for x, g in zip(x_test, groups_test):
            a, b = surrogates.flip_pair(x, np.random.default_rng([int(g), d, 7]))
            pp.append(a)
            mm.append(b)
        plus.append(np.stack(pp))
        minus.append(np.stack(mm))
    rev = np.stack([surrogates.time_reverse(x) for x in x_test])
    return plus, minus, rev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["stew", "cogbci"], required=True)
    ap.add_argument("--task", choices=["workload", "direction"], default="workload",
                    help="direction = amendment C positive control: tell x+ from x- (labels 1 / 0)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=",".join(ALL_MODELS))
    ap.add_argument("--participants", default="", help="comma list; default all")
    ap.add_argument("--outer", default="", help="only these outer folds (comma list), e.g. for a timing check")
    ap.add_argument("--seeds", default=",".join(map(str, config.SEEDS)))
    ap.add_argument("--flip-draws", type=int, default=20)
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=config.MAX_EPOCHS, help="smoke tests only")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1, help="outer folds are split round-robin over workers")
    args = ap.parse_args()
    config.MAX_EPOCHS = args.max_epochs

    if args.participants:
        parts = [int(p) for p in args.participants.split(",")]
    elif args.dataset == "stew":
        parts = config.STEW["participants"]
    else:
        parts = list(range(1, config.COGBCI["n_participants"] + 1))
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
    recs, filtered = load(args.dataset, args.data, parts, args.task)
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

    for model_name in args.models.split(","):
        for test_p in outer:
            path = out_root / model_name / f"outer_{test_p:02d}.json"
            if path.exists():
                continue
            t0 = time.time()
            train_ids = [p for p in parts if p != test_p]
            filt = filtered[:, perm] if model_name == "tdb_shuffled" else filtered
            kind = "tdb" if model_name in ("tdb_shuffled",) + tuple(H_VARIANTS) else model_name
            core = dict(training.CORE_FIXED, h=H_VARIANTS[model_name]) if model_name in H_VARIANTS else dict(training.CORE_FIXED)
            fd = training.FoldData.build(filt, y, groups, train_ids)
            tr, te = groups != test_p, groups == test_p
            plus, minus, rev = direction_inputs(fd.x[te], groups[te], args.flip_draws)
            rec = dict(model=model_name, dataset=args.dataset, outer=test_p, recordings=[keys[i] for i in np.nonzero(te)[0]],
                       y=y[te].tolist(), protocol="v1+A+B+C", task=args.task, seeds=seeds, environment=env)
            if kind in CLASSICAL:
                C, table = training.select_classical(kind, filt, y, groups, train_ids, args.inner_folds)
                feats = training.classical_features(kind, fd.x)
                clf = training.ClassicalModel(kind, C).fit(feats[tr], y[tr])
                pr = lambda xs: clf.predict_proba(training.classical_features(kind, xs)).tolist()
                rec.update(selected=dict(C=C), selection_table=[[list(k), c] for k, c in table],
                           p_orig=[pr(fd.x[te])], p_plus=[[pr(a) for a in plus]], p_minus=[[pr(b) for b in minus]],
                           p_rev=[pr(rev)])
            else:
                cfg, epochs, table = training.select_neural(kind, g, filt, y, groups, train_ids, device, args.inner_folds, core)
                steps = lambda xs: np.stack([preprocessing.to_steps(r) for r in xs]).astype(np.float32)
                po, pp, pm, prv, fx = [], [], [], [], []
                for s in seeds:
                    m, _, _ = training.fit_neural(kind, g, cfg, fd.steps[tr], y[tr], s, device, epochs=epochs, core=core)
                    pred = lambda xs: training.predict_neural(m, steps(xs), device).tolist()
                    po.append(pred(fd.x[te]))
                    pp.append([pred(a) for a in plus])
                    pm.append([pred(b) for b in minus])
                    prv.append(pred(rev))
                    if kind in ("tdb", "hybrid") and plus:   # H3 flux check on the first surrogate draw
                        o, q = mechanism.flux_and_prediction(m, steps(plus[0]), steps(minus[0]), device)
                        fx.append(dict(observed=o.tolist(), predicted=q.tolist()))
                rec.update(selected=dict(cfg, epochs=epochs, **core),
                           selection_table=[[c, list(k), kk] for c, k, kk in table],
                           n_parameters=models.n_parameters(models.build_model(kind, g, cfg["width"], **core)),
                           p_orig=po, p_plus=pp, p_minus=pm, p_rev=prv, flux=fx)
            rec["seconds"] = round(time.time() - t0, 1)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rec))
            print(f"{model_name} outer {test_p:02d}: {rec['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
