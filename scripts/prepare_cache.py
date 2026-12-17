"""Build the shared float32 cache of one dataset variant in data/derived/<dataset>[_<variant>]/ (not in
git). Workers memory-map it. Raw data are only read. Variants other than 'workload' and 'car' are
derived from the workload cache, so that one must exist first."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tdb_eeg import data, datasets  # noqa: E402

VARIANTS = ("workload", "car", "direction", "cross", "beyond", "dens32", "dens19", "dens14")


def cache_dir(dataset: str, variant: str = "workload") -> Path:
    name = dataset if variant == "workload" else f"{dataset}_{variant}"
    return Path(__file__).resolve().parents[1] / "data" / "derived" / name


def read_cache(dataset: str, variant: str = "workload"):
    c = cache_dir(dataset, variant)
    meta = json.loads((c / "meta.json").read_text())
    names = meta.get("name") or [None] * len(meta["participant"])    # caches written before amendment D
    recs = [data.Recording(p, y, s, None, meta["channels"], k)
            for p, y, s, k in zip(meta["participant"], meta["label"], meta["session"], names)]
    return recs, np.load(c / "filtered.npy", mmap_mode="r")


def write_cache(dataset, variant, recs, x, source):
    c = cache_dir(dataset, variant)
    c.mkdir(parents=True, exist_ok=True)
    np.save(c / "filtered.tmp.npy", np.asarray(x, dtype=np.float32))
    (c / "filtered.tmp.npy").rename(c / "filtered.npy")
    (c / "meta.json").write_text(json.dumps(dict(
        participant=[r.participant for r in recs], label=[r.label for r in recs], session=[r.session for r in recs],
        name=[r.key for r in recs], channels=recs[0].channels, shape=list(np.shape(x)), source=str(source),
        variant=variant, protocol="v1+A+B+C+D")))
    print(f"{dataset}/{variant}: cached {np.shape(x)} to {c}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=datasets.DATASETS, required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--variant", choices=VARIANTS, default="workload")
    a = ap.parse_args()
    if (cache_dir(a.dataset, a.variant) / "filtered.npy").exists():
        sys.exit(f"cache exists: {cache_dir(a.dataset, a.variant)}")
    if a.variant in ("workload", "car"):
        recs, x = datasets.build(a.dataset, a.data, reference=a.variant == "car")
    else:
        base, xb = read_cache(a.dataset)
        if a.variant in datasets.LADDER_CONTROLS:
            recs, x = datasets.ladder_pairs(base, xb, a.variant)
        else:
            keep = datasets.density_subset(base[0].channels, a.variant)
            idx = [base[0].channels.index(c) for c in keep]
            recs = [data.Recording(r.participant, r.label, r.session, None, keep, r.key) for r in base]
            x = np.asarray(xb[:, idx])
    write_cache(a.dataset, a.variant, recs, x, a.data)


if __name__ == "__main__":
    main()
