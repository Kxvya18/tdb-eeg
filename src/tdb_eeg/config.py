"""Frozen constants of protocol v1 (docs/PROTOCOL_V1.md). Change only by creating v2."""

FS = 128                      # common sampling rate (Hz)
STEP_SECONDS = 3
STEP = FS * STEP_SECONDS      # 384 samples per recurrent step
BANDPASS = (1.0, 45.0)
FILTER_ORDER = 4
CLIP_SD = 8.0
KNN = 3

STEW = dict(
    channels=["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"],
    n_samples=19200,          # 150 s; 50 steps exactly
    participants=list(range(1, 49)),
)
COGBCI = dict(
    fs_raw=500,
    n_samples=38016,          # central 297 s at 128 Hz; 99 steps exactly (runs last about 299.4 s)
    n_participants=29,
)

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
WELCH_SECONDS, WELCH_HOP_SECONDS = 2, 1

SEEDS = [1729, 2718, 31415, 57721, 65537]
SELECTION_SEED = SEEDS[0]
TRAIN_CROP_FRACTION = 0.5     # training uses random contiguous crops of half the recording
MAX_EPOCHS, PATIENCE = 100, 15
WEIGHT_DECAY = 1e-3
BATCH_SIZE = 16
