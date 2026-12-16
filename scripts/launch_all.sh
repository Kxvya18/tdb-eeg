#!/bin/bash
# Full protocol runs on one machine: STEW now, COG-BCI once its download is verified.
# Each dataset: build the shared filtered cache once, then WORKERS parallel processes on the GPU,
# each taking its own outer folds (round-robin). Finished (model, fold) files are skipped, so
# the script can be restarted, and folds done elsewhere (e.g. Kaggle) can simply be copied in.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/research/venv/bin/python}
W_STEW=${W_STEW:-6}
W_COG=${W_COG:-3}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
mkdir -p results/logs
log() { echo "$(date '+%F %T') $*" >> results/logs/launch.log; }
dataset() {  # name, raw path, workers
  [ -f "data/derived/$1/filtered.npy" ] || "$PY" scripts/prepare_cache.py --dataset "$1" --data "$2" >> "results/logs/$1_cache.log" 2>&1
  for ((w = 0; w < $3; w++)); do
    "$PY" scripts/run_loso.py --dataset "$1" --data "$2" --out "results/$1" --worker $w --n-workers $3 \
      >> "results/logs/$1_w$w.log" 2>&1 &
  done
  wait
}
log "start, commit $(git rev-parse --short HEAD), W_STEW=$W_STEW W_COG=$W_COG"
dataset stew "data/raw/STEW Dataset" "$W_STEW"
log "STEW done"
until grep -q "FINISHED: 34 of 34" data/raw/COG-BCI/download.log 2>/dev/null; do
  if ! pgrep -f "COG-BCI/download.sh|./download.sh" > /dev/null && grep -q "FINISHED" data/raw/COG-BCI/download.log; then
    log "COG-BCI download finished incomplete; COG-BCI runs not started"; exit 1
  fi
  sleep 300
done
dataset cogbci data/raw/COG-BCI "$W_COG"
log "COG-BCI done"
