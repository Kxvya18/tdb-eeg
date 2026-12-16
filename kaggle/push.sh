#!/bin/bash
# Push one Kaggle session:  kaggle/push.sh SLUG DATASET VARIANT MODELS OUT KAGGLE_DATASET
# Outer folds already present in results/OUT (from NForce or earlier Kaggle sessions) are left out.
set -e
cd "$(dirname "$0")/.."
SLUG=$1 DS=$2 VAR=$3 MODELS=$4 OUT=$5 KDS=$6
PY=${PY:-$HOME/research/venv/bin/python}; K=${K:-$HOME/research/venv/bin/kaggle}
OUTER=$("$PY" - "$DS" "$VAR" "$MODELS" "results/$OUT" <<'PYEOF'
import json, sys
from pathlib import Path
ds, var, models, res = sys.argv[1:]
name = ds if var == "workload" else f"{ds}_{var}"
meta = json.loads((Path("data/derived") / name / "meta.json").read_text())
parts = sorted({int(p) for p in meta["participant"]})
todo = [p for p in parts if any(not (Path(res) / m / f"outer_{p:02d}.json").exists() for m in models.split(","))]
print(",".join(map(str, todo)))
PYEOF
)
[ -z "$OUTER" ] && { echo "nothing left for $SLUG"; exit 0; }
W=$(mktemp -d)
sed -e "s/__COMMIT__/$(git rev-parse HEAD)/" -e "s/__DATASET__/$DS/" -e "s/__VARIANT__/$VAR/" \
    -e "s/__MODELS__/$MODELS/" -e "s/__OUT__/$OUT/" -e "s/__OUTER__/$OUTER/" kaggle/kernel.py > "$W/kernel.py"
cat > "$W/kernel-metadata.json" <<JSON
{"id": "kips45/$SLUG", "title": "$SLUG", "code_file": "kernel.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": true, "enable_internet": true, "dataset_sources": ["kips45/$KDS"]}
JSON
echo "pushing $SLUG with outer folds: $OUTER"
"$K" kernels push -p "$W" ${ACCEL:+--accelerator $ACCEL}
rm -rf "$W"
