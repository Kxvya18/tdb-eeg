"""Every dataset and variant of the study, built one way (protocol v1 with amendments A-D).

A dataset spec gives recordings already resampled to config.FS, band-pass filtered and cut to the
same length (a whole number of 3-s steps). Variants are derived from the workload recordings:
  car       common-average reference before filtering (amendment C, sensitivity)
  direction positive control (amendment C 2b): each recording becomes a pair x+ (label 1), x- (label 0)
  dens32 / dens19 / dens14  electrode subsets for the density curve (amendment D)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import config, data, preprocessing, surrogates
from .graph import electrode_positions

DATASETS = ("stew", "cogbci", "cogbci_nback", "eegmat", "wang_math", "wang_music", "shin_nback")
CONFIRMATORY = ("cogbci", "cogbci_nback", "eegmat", "wang_math", "wang_music", "shin_nback")
STEW_LAYOUT = list(config.STEW["channels"])


def _steps_crop(xs: list[np.ndarray], fixed: int | None = None) -> list[np.ndarray]:
    """Central K whole steps, K = the largest number every recording contains (length rule, amendment D)."""
    n = fixed or (min(x.shape[1] for x in xs) // config.STEP) * config.STEP
    return [preprocessing.crop_center(x, n) for x in xs]


def _finish(recs, xs, fixed=None, reference=False):
    """Resampled raw recordings -> (optional CAR) -> filter -> common length."""
    if reference:
        xs = [x - x.mean(axis=0, keepdims=True) for x in xs]
    xs = [preprocessing.filter_recording(x) for x in xs]
    return recs, np.stack(_steps_crop(xs, fixed))


def build(name: str, root: str | Path, participants: list[int] | None = None, reference: bool = False):
    root = Path(root)
    if name == "stew":
        recs = data.load_stew(root, participants)
        return _finish(recs, [r.x for r in recs], config.STEW["n_samples"], reference)
    if name in ("cogbci", "cogbci_nback"):
        parts = participants or list(range(1, config.COGBCI["n_participants"] + 1))
        cond = data.COGBCI_CONDITIONS if name == "cogbci" else data.COGBCI_NBACK
        recs = data.load_cogbci(root, parts, conditions=cond)
        xs = [preprocessing.resample_to_common(r.x, int(r.fs)) for r in recs]
        return _finish(recs, xs, config.COGBCI["n_samples"] if name == "cogbci" else None, reference)
    if name == "eegmat":
        recs = data.load_eegmat(root, participants or list(range(1, 37)))
        xs = [preprocessing.resample_to_common(r.x, int(r.fs)) for r in recs]
        return _finish(recs, xs, None, reference)
    if name in ("wang_math", "wang_music"):
        parts = participants or list(range(1, 61))
        chans = data.wang_common_channels(root, list(range(1, 61)))
        recs = data.load_wang(root, parts, name.split("_")[1], chans)
        xs = [preprocessing.resample_to_common(r.x, int(r.fs)) for r in recs]
        return _finish(recs, xs, None, reference)
    if name == "shin_nback":
        return _build_shin(root, participants or list(range(1, 27)), reference)
    raise ValueError(name)


def _build_shin(root: Path, participants, reference):
    """0-back (label 0) and 2-back (label 1) task blocks. The continuous recording is resampled and
    filtered first, then each 40-s block is cut from its onset marker, so filter edges never fall
    inside a block."""
    import io
    import zipfile

    import scipy.io as sio
    recs, xs = [], []
    with zipfile.ZipFile(root / "EEG_01-26_MATLAB.zip") as zf:
        for p in participants:
            load = lambda f: sio.loadmat(io.BytesIO(zf.read(f"VP{p:03d}-EEG/{f}.mat")), squeeze_me=True,
                                         struct_as_record=False)[f]
            cnt, mrk = load("cnt_nback"), load("mrk_nback")
            keep = [i for i, c in enumerate(cnt.clab) if c not in ("HEOG", "VEOG")]
            chans = [str(cnt.clab[i]) for i in keep]
            x = cnt.x[:, keep].T.astype(np.float64)
            if reference:
                x = x - x.mean(axis=0, keepdims=True)
            x = preprocessing.filter_recording(preprocessing.resample_to_common(x, int(cnt.fs)))
            cls = np.argmax(mrk.y, axis=0)
            names = [str(c) for c in mrk.className]
            for cname, label in (("0-back session", 0), ("2-back session", 1)):
                onsets = np.sort(mrk.time[cls == names.index(cname)])
                for b, t_ms in enumerate(onsets):
                    a = int(round(t_ms / 1000 * config.FS))
                    seg = x[:, a:a + 40 * config.FS]
                    if seg.shape[1] < 40 * config.FS:
                        raise ValueError(f"VP{p:03d}: block at {t_ms} ms runs past the end of the recording")
                    recs.append(data.Recording(p, label, b, None, chans, f"p{p:02d}_b{b}_y{label}"))
                    xs.append(seg)
    return recs, np.stack(_steps_crop(xs))   # 40 s -> central 39 s (13 steps)


def farthest_point_subset(names: list[str], k: int) -> list[str]:
    """Deterministic subset of k electrodes spread over the head (uses positions only, no signal):
    start from the electrode closest to the centroid, then repeatedly add the farthest one."""
    pos = electrode_positions(names)
    chosen = [int(np.argmin(np.linalg.norm(pos - pos.mean(0), axis=1)))]
    while len(chosen) < k:
        d = np.min(np.linalg.norm(pos[:, None] - pos[chosen][None], axis=-1), axis=1)
        chosen.append(int(np.argmax(d)))
    return [names[i] for i in sorted(chosen)]


def density_subset(names: list[str], variant: str) -> list[str]:
    if variant == "dens14":
        missing = [c for c in STEW_LAYOUT if c not in names]
        if missing:
            raise KeyError(f"STEW layout electrodes missing: {missing}")
        return [c for c in names if c in STEW_LAYOUT]
    return farthest_point_subset(names, {"dens32": 32, "dens19": 19}[variant])


def direction_pairs(recs, filtered: np.ndarray, seed: int = 99):
    """Positive control (amendment C 2b): each recording -> x+ (label 1) and x- (label 0), one draw
    seeded by the recording's position, so the pair is reproducible."""
    out_recs, out_x = [], []
    for i, (r, x) in enumerate(zip(recs, filtered)):
        xp, xm = surrogates.flip_pair(np.asarray(x, dtype=np.float64), np.random.default_rng([seed, i]))
        for lab, z, tag in ((1, xp, "plus"), (0, xm, "minus")):
            out_recs.append(data.Recording(r.participant, lab, r.session, None, r.channels, f"{r.key}_{tag}"))
            out_x.append(z)
    return out_recs, np.stack(out_x)
