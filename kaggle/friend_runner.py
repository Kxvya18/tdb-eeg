# ==== TDB-EEG study: self-continuing Kaggle runner ==================================================
# Runs one fixed share of the study on Kaggle's two T4 GPUs. Each session (~11 h) saves finished results
# to a private dataset in YOUR account, then starts the next session of this same notebook by itself.
# It stops by itself when its share is done, or when the weekly GPU quota is used up (press "Save Version"
# once after the quota resets to continue). Finished results are never lost and never recomputed.
import glob, json, os, shutil, subprocess, sys, time

T0 = time.time()
LIMIT_START_UNITS = 11.0 * 3600   # do not start a new (model, fold) unit after this, if it would not finish
HARD_STOP = 11.4 * 3600           # stop any unit still running; then save and continue in a new session
SYNC_EVERY = 3600                 # save progress to the results dataset every hour
RESULTS_DIR = "/kaggle/working/results"
REPO = "/tmp/tdb-eeg"

def sh(cmd, check=True, **kw):
    print("$", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=check, text=True, capture_output=True, **kw)

def say(msg):
    print(f"[{(time.time() - T0) / 3600:5.2f} h] {msg}", flush=True)

# ---- 1. credentials (your own Kaggle API token, stored as a notebook Secret) ----------------------------
try:
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
except Exception as e:
    token = None
if not token:
    raise SystemExit("STOPPED: add your Kaggle API token as a Secret named KAGGLE_API_TOKEN "
                     "(Add-ons -> Secrets) and tick it for this notebook. Nothing was run.")
os.environ["KAGGLE_API_TOKEN"] = token
sh([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"])
K = shutil.which("kaggle") or "kaggle"

# ---- 2. who am I, which notebook am I -------------------------------------------------------------------
mine = sh([K, "kernels", "list", "--mine", "--page-size", "100", "--csv"]).stdout.splitlines()[1:]
refs = [line.split(",")[0] for line in mine]
me = [r for r in refs if r.split("/")[1] == NOTEBOOK_SLUG]
if not me:
    raise SystemExit(f"STOPPED: this notebook must be titled exactly '{NOTEBOOK_SLUG}'. Found: {refs}")
USER = me[0].split("/")[0]
RESULTS_DS = f"{USER}/tdb-eeg-results-{WORK}"
say(f"user {USER}, notebook {me[0]}, results dataset {RESULTS_DS}")

# ---- 3. GPU check: never run the study on CPU --------------------------------------------------------
import torch
n_gpu = torch.cuda.device_count() or (2 if os.environ.get("TDB_RUNNER_TEST") else 0)   # test hook: CPU dry run
if n_gpu == 0:
    raise SystemExit("STOPPED: no GPU in this session (weekly GPU quota used up, or accelerator not set to "
                     "GPU T4 x2). Nothing was run. Press 'Save Version' again after the quota resets.")
say(f"GPUs: {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] or n_gpu}")

# ---- 4. code (fixed commit) and data ----------------------------------------------------------------
sh(["git", "clone", "-q", "https://github.com/Kxvya18/tdb-eeg.git", REPO])
sh(["git", "checkout", "-q", COMMIT], cwd=REPO)
data_dir = f"{REPO}/data/derived/{CACHE}"
sh([K, "datasets", "download", DATA_DS, "-p", data_dir, "--unzip"])
assert os.path.exists(f"{data_dir}/filtered.npy") and os.path.exists(f"{data_dir}/meta.json"), os.listdir(data_dir)
meta = json.load(open(f"{data_dir}/meta.json"))
parts = sorted({int(p) for p in meta["participant"]})
say(f"data {DATA_DS}: {meta['shape']}, {len(parts)} participants")

# ---- 5. restore earlier progress --------------------------------------------------------------------
# Progress is kept as one plain JSON file (results_bundle.json: {relative path: file text}), which Kaggle
# stores as it is (archives would be unpacked by Kaggle and change shape).
def results_ds_exists():
    r = sh([K, "datasets", "status", RESULTS_DS], check=False)
    return r.returncode == 0 and "ready" in r.stdout.lower()

def restore():
    tmp = "/tmp/restore"
    shutil.rmtree(tmp, ignore_errors=True)
    if sh([K, "datasets", "download", RESULTS_DS, "-p", tmp, "--unzip"], check=False).returncode != 0:
        return 0
    n = 0
    for bf in glob.glob(f"{tmp}/**/results_bundle.json", recursive=True):
        for rel, text in json.load(open(bf)).items():
            dst = os.path.join(RESULTS_DIR, rel)
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                open(dst, "w").write(text); n += 1
    return n

os.makedirs(RESULTS_DIR, exist_ok=True)
had_ds = results_ds_exists()
say(f"restored {restore()} finished result files from {RESULTS_DS}" if had_ds else "no earlier progress (first session)")

def todo():
    return [p for p in parts if any(not os.path.exists(f"{RESULTS_DIR}/{OUT}/{m}/outer_{p:02d}.json")
                                    for m in MODELS.split(","))]

def sync(final=False):
    """Merge with the saved copy, then save everything finished so far as a new dataset version."""
    global had_ds
    if had_ds:
        restore()   # pick up anything another session saved, so nothing is overwritten
    files = sorted(glob.glob(f"{RESULTS_DIR}/**/*.json", recursive=True))
    if not files:
        return
    up = "/tmp/upload"
    shutil.rmtree(up, ignore_errors=True); os.makedirs(up)
    json.dump({os.path.relpath(f, RESULTS_DIR): open(f).read() for f in files}, open(f"{up}/results_bundle.json", "w"))
    json.dump({"title": f"tdb-eeg-results-{WORK}", "id": RESULTS_DS, "licenses": [{"name": "CC-BY-4.0"}]},
              open(f"{up}/dataset-metadata.json", "w"))
    r = sh([K, "datasets", "version", "-p", up, "-m", f"{len(files)} files"] if had_ds else
           [K, "datasets", "create", "-p", up], check=False)      # 'create' makes it private by default
    print(r.stdout[-500:], r.stderr[-500:], flush=True)
    if r.returncode == 0:
        had_ds = True
        time.sleep(30)
        for _ in range(60):   # wait until Kaggle has processed the new version
            if results_ds_exists():
                break
            time.sleep(30)
    say(f"saved {len(files)} result files" + (" (final save of this session)" if final else ""))

# ---- 6. run -----------------------------------------------------------------------------------------
remaining = todo()
say(f"outer folds still to do: {len(remaining)} of {len(parts)}: {remaining}")
procs = []
if remaining:
    stop_at = T0 + LIMIT_START_UNITS
    os.makedirs("/kaggle/working/logs", exist_ok=True)
    for w in range(n_gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(w), OMP_NUM_THREADS="2")
        cmd = [sys.executable, f"{REPO}/scripts/run_loso.py", "--dataset", DATASET, "--variant", VARIANT,
               "--out", f"{RESULTS_DIR}/{OUT}", "--models", MODELS, "--outer", ",".join(map(str, remaining)),
               "--worker", str(w), "--n-workers", str(n_gpu), "--stop-at", str(stop_at)] + os.environ.get("TDB_RUNNER_EXTRA", "").split()
        procs.append(subprocess.Popen(cmd, cwd=REPO, env=env, stdout=open(f"/kaggle/working/logs/w{w}.log", "a"),
                                      stderr=subprocess.STDOUT))
    last_sync, last_n = time.time(), 0
    while any(p.poll() is None for p in procs) and time.time() - T0 < HARD_STOP:
        time.sleep(60)
        n = len(glob.glob(f"{RESULTS_DIR}/{OUT}/*/outer_*.json"))
        if n != last_n:
            say(f"finished units so far: {n}"); last_n = n
        if time.time() - last_sync > SYNC_EVERY:
            sync(); last_sync = time.time()
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for w in range(n_gpu):
        tail = open(f"/kaggle/working/logs/w{w}.log").read()[-1500:]
        print(f"--- worker {w} log tail ---\n{tail}", flush=True)
        if "Traceback" in tail:
            sync(final=True)
            raise SystemExit("STOPPED: a worker crashed (see log above). Progress is saved; not continuing.")
sync(final=True)

# ---- 7. continue in a new session, or finish --------------------------------------------------------
left = todo()
if not left:
    say(f"ALL DONE: every unit of '{WORK}' is finished and saved in {RESULTS_DS}.")
else:
    say(f"{len(left)} outer folds left; starting the next session of this notebook")
    d = "/tmp/next"
    shutil.rmtree(d, ignore_errors=True)
    sh([K, "kernels", "pull", me[0], "-p", d, "-m"])
    md = json.load(open(f"{d}/kernel-metadata.json"))
    md.update(enable_gpu=True, enable_internet=True, is_private=True)
    json.dump(md, open(f"{d}/kernel-metadata.json", "w"))
    r = sh([K, "kernels", "push", "-p", d, "--accelerator", "NvidiaTeslaT4"], check=False)
    print(r.stdout, r.stderr, flush=True)
    say("next session started" if r.returncode == 0 else
        "could not start the next session (probably the weekly GPU quota); press 'Save Version' after it resets")
