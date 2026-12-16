#!/bin/bash
# Runs job files from queue/ in name order, one at a time; each finished job moves to queue/done/.
# A job file holds one line:  DATASET VARIANT MODELS WORKERS OUTDIR [extra run_loso arguments]
# Jobs can be added while the worker runs. Caches are built on first use. Stop: touch queue/STOP.
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/research/venv/bin/python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
mkdir -p queue/done results/logs
log() { echo "$(date '+%F %T') $*" >> results/logs/queue.log; }
declare -A RAW=([stew]="data/raw/STEW Dataset" [cogbci]=data/raw/COG-BCI [cogbci_nback]=data/raw/COG-BCI
                [eegmat]=data/raw/EEGMAT [wang_math]=data/raw/WANG2022 [wang_music]=data/raw/WANG2022 [shin_nback]=data/raw/SHIN2018)
log "queue worker start, commit $(git rev-parse --short HEAD)"
while [ ! -f queue/STOP ]; do
  job=$(ls queue/*.job 2>/dev/null | head -1)
  [ -z "$job" ] && { sleep 120; continue; }
  read -r DS VAR MODELS W OUT EXTRA < "$job"
  name=$(basename "$job" .job); log "start $name: $DS $VAR $MODELS W=$W $OUT $EXTRA"
  cdir=data/derived/$DS; [ "$VAR" != workload ] && cdir=${cdir}_$VAR
  if [ ! -f "$cdir/filtered.npy" ]; then
    [ "$VAR" != workload ] && [ "$VAR" != car ] && [ ! -f "data/derived/$DS/filtered.npy" ] && \
      "$PY" scripts/prepare_cache.py --dataset "$DS" --data "${RAW[$DS]}" >> "results/logs/cache_$DS.log" 2>&1
    "$PY" scripts/prepare_cache.py --dataset "$DS" --data "${RAW[$DS]}" --variant "$VAR" >> "results/logs/cache_${DS}_$VAR.log" 2>&1 \
      || { log "cache FAILED for $name"; mv "$job" "queue/done/$name.failed"; continue; }
  fi
  for ((w = 0; w < W; w++)); do
    "$PY" scripts/run_loso.py --dataset "$DS" --variant "$VAR" --out "$OUT" --models "$MODELS" --worker $w --n-workers "$W" $EXTRA \
      >> "results/logs/${name}_w$w.log" 2>&1 &
  done
  wait
  n_err=$(grep -l Traceback results/logs/${name}_w*.log 2>/dev/null | wc -l)
  log "end $name (worker logs with errors: $n_err)"; mv "$job" "queue/done/$name.job"
done
log "queue worker stopped"
