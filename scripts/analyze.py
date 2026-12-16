"""Analysis of finished runs (protocol v1 + amendment A): performance with participant-cluster
bootstrap intervals, H1 paired comparisons (Holm), H2 direction-flip test, time-reversal
supplement and the H3 flux check. Reads results/<dataset>/<model>/outer_*.json only.

Example:  python scripts/analyze.py --results results/stew --out results/stew_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tdb_eeg import evaluation as ev, mechanism  # noqa: E402

BLIND = ["bandpower", "riemann", "graph_free", "temporal_gcn"]
AWARE = ["tdb", "temporal_gcn_anti", "hybrid"]
ABLATIONS = ["tdb_energy_only", "tdb_shuffled"]


def load_model(d: Path):
    files = sorted(d.glob("outer_*.json"))
    if not files:
        return None
    keys, y, p, pp, pm, pr, flux = [], [], [], [], [], [], []
    for f in files:
        r = json.loads(f.read_text())
        keys += r["recordings"]
        y += r["y"]
        p.append(np.mean(r["p_orig"], axis=0))                      # average over seeds
        pp.append(np.mean(r["p_plus"], axis=0))                      # (draws, R)
        pm.append(np.mean(r["p_minus"], axis=0))
        pr.append(np.mean(r["p_rev"], axis=0))
        for fx in r.get("flux", []):
            flux.append((np.array(fx["observed"]), np.array(fx["predicted"])))
    groups = np.array([int(k[1:3]) for k in keys])
    return dict(keys=keys, y=np.array(y), p=np.concatenate(p), pp=np.concatenate(pp, axis=1),
                pm=np.concatenate(pm, axis=1), pr=np.concatenate(pr), groups=groups, flux=flux,
                n_outer=len(files))


def ci(groups, stat, n_boot, seed=0):
    dist = ev.cluster_bootstrap(groups, stat, n_boot, seed)
    dist = dist[np.isfinite(dist)]
    return [float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))]


def summarize(m, n_boot):
    y, p, g = m["y"], m["p"], m["groups"]
    out = {"n_outer": m["n_outer"], "n_recordings": int(len(y))}
    for name, f in (("balanced_accuracy", ev.balanced_accuracy), ("roc_auc", ev.auc)):
        out[name] = {"estimate": f(y, p), "ci95": ci(g, lambda i: f(y[i], p[i]), n_boot)}
    out["brier"], out["ece"] = ev.brier(y, p), ev.ece(y, p)
    flip = lambda i: float(np.mean([ev.balanced_accuracy(y[i], a[i]) - ev.balanced_accuracy(y[i], b[i])
                                    for a, b in zip(m["pp"], m["pm"])]))
    out["flip_bacc_plus_minus_minus"] = {"estimate": flip(np.arange(len(y))), "ci95": ci(g, flip, n_boot, 1)}
    out["flip_mean_abs_prob_change"] = float(np.mean(np.abs(m["pp"] - m["pm"])))
    out["reversal_bacc_orig_minus_rev"] = ev.balanced_accuracy(y, p) - ev.balanced_accuracy(y, m["pr"])
    out["reversal_mean_abs_prob_change"] = float(np.mean(np.abs(p - m["pr"])))
    return out


def flux_agreement(pairs, n_perm=2000, seed=0):
    """Pooled sign agreement over (recording, link, channel); arrays may differ in width between
    folds. Null: link labels permuted within each recording (as mechanism.sign_agreement)."""
    def count(perm_rng=None):
        hit = tot = 0
        for o, q in pairs:
            if perm_rng is not None:
                q = np.take_along_axis(q, np.stack([perm_rng.permutation(q.shape[1]) for _ in range(q.shape[0])])[:, :, None], 1)
            mk = (np.abs(o) > 0) & (np.abs(q) > 0)
            hit += (np.sign(o) == np.sign(q))[mk].sum()
            tot += mk.sum()
        return hit / tot
    agree = count()
    rng = np.random.default_rng(seed)
    null = np.array([count(rng) for _ in range(n_perm)])
    return {"agreement": float(agree), "null_mean": float(null.mean()),
            "p_value": float((1 + (null >= agree).sum()) / (1 + n_perm)), "n_arrays": len(pairs)}


def aligned(a, b):
    common = sorted(set(a["keys"]) & set(b["keys"]))
    ia = [a["keys"].index(k) for k in common]
    ib = [b["keys"].index(k) for k in common]
    return a["y"][ia], a["p"][ia], b["p"][ib], a["groups"][ia]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=10_000)
    a = ap.parse_args()
    root = Path(a.results)
    models = {d.name: load_model(d) for d in sorted(root.iterdir()) if d.is_dir()}
    models = {k: v for k, v in models.items() if v is not None}
    report = {"models": {k: summarize(v, a.n_boot) for k, v in models.items()}, "H1": {}, "H3": {}}
    for aw in AWARE:
        if aw not in models:
            continue
        comps = {}
        for bl in BLIND:
            if bl in models:
                y, pa, pb, g = aligned(models[aw], models[bl])
                comps[bl] = ev.paired_difference(y, pa, pb, g, n_boot=a.n_boot) | {"n_recordings": int(len(y))}
        adj = ev.holm({k: v["p_value"] for k, v in comps.items()})
        for k in comps:
            comps[k]["p_holm"] = adj[k]
        report["H1"][aw] = comps
    if "hybrid" in models and "hybrid_blind" in models:      # amendment B: does direction add to band power?
        comps = {}
        for ref in ("hybrid_blind", "bandpower"):
            y, pa, pb, g = aligned(models["hybrid"], models[ref])
            comps[ref] = ev.paired_difference(y, pa, pb, g, n_boot=a.n_boot) | {"n_recordings": int(len(y))}
        adj = ev.holm({k: v["p_value"] for k, v in comps.items()})
        for k in comps:
            comps[k]["p_holm"] = adj[k]
        report["H1"]["hybrid_vs_controls"] = comps
        report["H1"].pop("hybrid", None)
    for k in ("tdb", "hybrid"):
        if k in models and models[k]["flux"]:
            report["H3"][k] = flux_agreement(models[k]["flux"], n_perm=2000)
    Path(a.out).write_text(json.dumps(report, indent=1))

    print(f"{'model':22s} {'folds':>5s} {'bal.acc [95% CI]':>24s} {'AUC [95% CI]':>24s} {'flip: acc(+)-acc(-) [CI]':>30s} {'|dp| flip':>9s} {'rev dAcc':>8s}")
    for k, s in report["models"].items():
        b, u, f = s["balanced_accuracy"], s["roc_auc"], s["flip_bacc_plus_minus_minus"]
        print(f"{k:22s} {s['n_outer']:5d} {b['estimate']:.3f} [{b['ci95'][0]:.3f},{b['ci95'][1]:.3f}]   "
              f"{u['estimate']:.3f} [{u['ci95'][0]:.3f},{u['ci95'][1]:.3f}]   "
              f"{f['estimate']:+.3f} [{f['ci95'][0]:+.3f},{f['ci95'][1]:+.3f}]   {s['flip_mean_abs_prob_change']:9.4f} {s['reversal_bacc_orig_minus_rev']:+8.3f}")
    for aw, comps in report["H1"].items():
        print(f"\nH1 {aw} minus:")
        for bl, c in comps.items():
            print(f"  {bl:16s} {c['estimate']:+.3f} [{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}]  p={c['p_value']:.3f}  Holm p={c['p_holm']:.3f}  (n={c['n_recordings']})")
    for k, v in report["H3"].items():
        print(f"\nH3 {k}: sign agreement {v['agreement']:.3f} vs null {v['null_mean']:.3f}, p={v['p_value']:.4f}")


if __name__ == "__main__":
    main()
