"""Filter every recording once and store a float32 cache in data/derived/<dataset>/ (not in git),
so that parallel workers read one shared, memory-mapped copy. Raw data are only read."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_loso  # noqa: E402
from tdb_eeg import config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["stew", "cogbci"], required=True)
ap.add_argument("--data", required=True)
a = ap.parse_args()
parts = config.STEW["participants"] if a.dataset == "stew" else list(range(1, config.COGBCI["n_participants"] + 1))
cdir = run_loso.cache_dir(a.dataset)
if (cdir / "filtered.npy").exists():
    sys.exit(f"cache exists: {cdir}")
recs, filt = run_loso.load(a.dataset, a.data, parts)
cdir.mkdir(parents=True, exist_ok=True)
np.save(cdir / "filtered.npy.tmp.npy", filt.astype(np.float32))
(cdir / "filtered.npy.tmp.npy").rename(cdir / "filtered.npy")
(cdir / "meta.json").write_text(json.dumps(dict(
    participant=[r.participant for r in recs], label=[r.label for r in recs], session=[r.session for r in recs],
    channels=recs[0].channels, shape=list(filt.shape), source=a.data, preprocessing="config.py v1+A")))
print(f"{a.dataset}: cached {filt.shape} to {cdir}")
