"""Kaggle runner for TDB-EEG: clones the repository at a fixed commit, links the prepared data from the
attached private dataset, and runs run_loso.py with one worker per GPU. Finished (model, outer) files land
in /kaggle/working/results/<out> and are copied back into the NForce results folder afterwards; a fold in
progress at the time limit is simply rerun next session (finished files are skipped)."""
import glob, os, subprocess, sys, time
T_START = time.time()

COMMIT = "__COMMIT__"
DATASET, VARIANT, MODELS, OUT = "__DATASET__", "__VARIANT__", "__MODELS__", "__OUT__"
OUTER = "__OUTER__"            # comma list of outer folds still to do ('' = all)
BUDGET_S = 11.4 * 3600         # stop any unit still running, before Kaggle's 12-hour limit, so outputs are saved
START_S = 11.0 * 3600          # do not start a unit that would not finish by then (run_loso --stop-at)

repo = "/tmp/tdb-eeg"
subprocess.run(["git", "clone", "-q", "https://github.com/Kxvya18/tdb-eeg.git", repo], check=True)
subprocess.run(["git", "checkout", "-q", COMMIT], cwd=repo, check=True)
name = DATASET if VARIANT == "workload" else f"{DATASET}_{VARIANT}"
src = os.path.dirname(glob.glob("/kaggle/input/**/filtered.npy", recursive=True)[0])
dst = f"{repo}/data/derived/{name}"
os.makedirs(dst, exist_ok=True)
for f in ("filtered.npy", "meta.json"):
    os.symlink(f"{src}/{f}", f"{dst}/{f}")

import torch
n_gpu = max(1, torch.cuda.device_count())
print("GPUs:", n_gpu, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
out = f"/kaggle/working/results/{OUT}"
os.makedirs("/kaggle/working/logs", exist_ok=True)
procs = []
stop_at = T_START + START_S
for w in range(n_gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(w), OMP_NUM_THREADS="2")
    cmd = [sys.executable, f"{repo}/scripts/run_loso.py", "--dataset", DATASET, "--variant", VARIANT,
           "--out", out, "--models", MODELS, "--worker", str(w), "--n-workers", str(n_gpu), "--stop-at", str(stop_at)]
    if OUTER:
        cmd += ["--outer", OUTER]
    log = open(f"/kaggle/working/logs/w{w}.log", "w")
    procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
t0 = T_START
while any(p.poll() is None for p in procs) and time.time() - t0 < BUDGET_S:
    time.sleep(60)
for p in procs:
    if p.poll() is None:
        p.terminate()
done = sorted(glob.glob(f"{out}/*/outer_*.json"))
print(f"finished files this session: {len(done)}; elapsed {(time.time() - t0) / 3600:.2f} h", flush=True)
