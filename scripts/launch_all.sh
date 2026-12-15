#!/bin/bash
# Full protocol runs on NForce: STEW now, COG-BCI as soon as its download has been verified.
# Two worker processes per dataset share the GPU; each writes only its own models' files.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/research/venv/bin/python}
mkdir -p results/logs
echo "$(date '+%F %T') start, commit $(git rev-parse --short HEAD)" >> results/logs/launch.log
A=bandpower,riemann,graph_free,temporal_gcn,temporal_gcn_anti
B=tdb,tdb_energy_only,tdb_shuffled
run() { "$PY" scripts/run_loso.py --dataset "$1" --data "$2" --out "results/$1" --models "$3" >> "results/logs/$1_$4.log" 2>&1; }
run stew "data/raw/STEW Dataset" "$A" A & run stew "data/raw/STEW Dataset" "$B" B & wait
echo "$(date '+%F %T') STEW done" >> results/logs/launch.log
until grep -q "FINISHED: 34 of 34" data/raw/COG-BCI/download.log 2>/dev/null; do
  if grep -q "FINISHED" data/raw/COG-BCI/download.log 2>/dev/null; then
    echo "$(date '+%F %T') COG-BCI download incomplete; not starting COG-BCI runs" >> results/logs/launch.log; exit 1
  fi
  sleep 300
done
run cogbci data/raw/COG-BCI "$A" A & run cogbci data/raw/COG-BCI "$B" B & wait
echo "$(date '+%F %T') COG-BCI done" >> results/logs/launch.log
