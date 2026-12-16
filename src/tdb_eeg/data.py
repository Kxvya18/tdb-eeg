"""Dataset loading. Raw files are only read, never modified."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config


@dataclass
class Recording:
    participant: int
    label: int              # 0 = low workload, 1 = high workload
    session: int
    x: np.ndarray           # (n_channels, n_samples), float64
    channels: list[str]
    name: str | None = None

    @property
    def key(self) -> str:
        return self.name or f"p{self.participant:02d}_s{self.session}_y{self.label}"


def load_stew(stew_dir: str | Path, participants: list[int] | None = None) -> list[Recording]:
    """STEW: subXX_lo.txt (rest, label 0) and subXX_hi.txt (multitask, label 1), 19200 x 14 each."""
    stew_dir = Path(stew_dir)
    out = []
    for p in participants or config.STEW["participants"]:
        for tag, label in (("lo", 0), ("hi", 1)):
            arr = np.loadtxt(stew_dir / f"sub{p:02d}_{tag}.txt")
            if arr.shape != (config.STEW["n_samples"], len(config.STEW["channels"])):
                raise ValueError(f"unexpected shape {arr.shape} for sub{p:02d}_{tag}")
            if not np.isfinite(arr).all():
                raise ValueError(f"non-finite values in sub{p:02d}_{tag}")
            out.append(Recording(p, label, 0, arr.T.copy(), list(config.STEW["channels"])))
    return out


# ---------------------------------------------------------------- COG-BCI (Hinss et al. 2023)
COGBCI_CONDITIONS = {"MATBeasy": 0, "MATBdiff": 1}
COGBCI_NBACK = {"zeroBACK": 0, "twoBACK": 1}
_COGBCI_DROP = {"ECG1", "Cz"}   # ECG1 occupies the TP9 slot; Cz is absent for participants 1-9


def _read_eeglab_from_zip(zf, set_name: str) -> tuple[np.ndarray, list[str], float]:
    import io
    import scipy.io as sio
    s = sio.loadmat(io.BytesIO(zf.read(set_name)), squeeze_me=True, struct_as_record=False)
    nbchan, pnts, srate = int(s["nbchan"]), int(s["pnts"]), float(s["srate"])
    labels = [c.labels for c in np.atleast_1d(s["chanlocs"])]
    fdt = set_name.rsplit("/", 1)[0] + "/" + str(s["datfile"])
    raw = np.frombuffer(zf.read(fdt), dtype="<f4")
    if raw.size != nbchan * pnts:
        raise ValueError(f"{fdt}: {raw.size} values, expected {nbchan} x {pnts}")
    return raw.reshape(pnts, nbchan).T.astype(np.float64), labels, srate   # EEGLAB stores column-major


def load_cogbci(zip_dir: str | Path, participants: list[int], channels: list[str] | None = None,
                conditions: dict | None = None, transform=None) -> list[Recording]:
    """MATB easy (label 0) and difficult (label 1) runs of every session, read directly from the
    downloaded zips (never extracted or modified). Channels are the 62 common EEG channels, in the
    order of participant 1's recording unless `channels` is given."""
    import zipfile
    out = []
    for p in participants:
        with zipfile.ZipFile(Path(zip_dir) / f"sub-{p:02d}.zip") as zf:
            names = zf.namelist()
            for cond, label in (conditions or COGBCI_CONDITIONS).items():
                for set_name in sorted(n for n in names if n.endswith(f"/eeg/{cond}.set")):
                    session = int(set_name.split("/ses-S")[1].split("/")[0])
                    x, labels, srate = _read_eeglab_from_zip(zf, set_name)
                    if channels is None:
                        channels = [c for c in labels if c not in _COGBCI_DROP]
                    idx = [labels.index(c) for c in channels]
                    if not np.isfinite(x[idx]).all():
                        raise ValueError(f"non-finite values in {set_name}")
                    xx, fs_out = (transform(x[idx], srate), None) if transform else (x[idx], srate)
                    out.append(Recording(p, label, session, xx, list(channels)))
                    out[-1].fs = fs_out or srate
    return out


# ---------------------------------------------------------------- EDF (no extra dependency)
def read_edf(path: str | Path) -> tuple[np.ndarray, list[str], float]:
    """Minimal EDF reader (EDF specification, 16-bit samples). Returns physical values for the signals
    that share the highest sampling rate, their labels and that rate."""
    with open(path, "rb") as f:
        head = f.read(256)
        n_records, duration, ns = int(head[236:244]), float(head[244:252]), int(head[252:256])
        h = f.read(ns * 256)
        field = lambda off, size: [h[off + i * size: off + (i + 1) * size].decode("ascii").strip() for i in range(ns)]
        o = 0
        labels = field(o, 16); o += ns * 16
        o += ns * 80 + ns * 8                         # transducer, physical dimension
        pmin = np.array(field(o, 8), float); o += ns * 8
        pmax = np.array(field(o, 8), float); o += ns * 8
        dmin = np.array(field(o, 8), float); o += ns * 8
        dmax = np.array(field(o, 8), float); o += ns * 8
        o += ns * 80                                  # prefiltering
        nsamp = np.array(field(o, 8), int)
        raw = np.frombuffer(f.read(), dtype="<i2")
    rec = nsamp.sum()
    n_records = raw.size // rec if n_records < 0 else n_records
    raw = raw[: n_records * rec].reshape(n_records, rec)
    keep = np.nonzero(nsamp == nsamp.max())[0]
    starts = np.concatenate([[0], np.cumsum(nsamp)[:-1]])
    x = np.stack([raw[:, starts[k]:starts[k] + nsamp[k]].ravel() for k in keep]).astype(np.float64)
    gain = (pmax[keep] - pmin[keep]) / (dmax[keep] - dmin[keep])
    x = (x - dmin[keep, None]) * gain[:, None] + pmin[keep, None]
    return x, [labels[k] for k in keep], nsamp.max() / duration


# ---------------------------------------------------------------- EEG During Mental Arithmetic (Zyma 2019)
def _eegmat_name(label: str) -> str | None:
    """'EEG Fp1' -> 'Fp1'; non-EEG signals (EKG, references) -> None."""
    parts = label.split()
    if len(parts) != 2 or parts[0].upper() != "EEG" or "-" in parts[1]:   # drops the A2-A1 reference
        return None
    name = parts[1]
    return {"FP1": "Fp1", "FP2": "Fp2", "FZ": "Fz", "CZ": "Cz", "PZ": "Pz"}.get(name.upper(), name)


def load_eegmat(edf_dir: str | Path, participants: list[int], transform=None) -> list[Recording]:
    """SubjectXX_1.edf = rest before the task (label 0), SubjectXX_2.edf = serial subtraction (label 1).
    Participants are numbered 0-35 in the files; here 1-36 (file number + 1)."""
    out = []
    for p in participants:
        for suffix, label in (("1", 0), ("2", 1)):
            x, labels, fs = read_edf(Path(edf_dir) / f"Subject{p - 1:02d}_{suffix}.edf")
            idx = [i for i, l in enumerate(labels) if _eegmat_name(l)]
            if not np.isfinite(x[idx]).all():
                raise ValueError(f"non-finite values in Subject{p - 1:02d}_{suffix}")
            r = Recording(p, label, 0, transform(x[idx], fs) if transform else x[idx], [_eegmat_name(labels[i]) for i in idx])
            r.fs = fs
            if not np.isfinite(r.x).all():
                raise ValueError(f"non-finite values in Subject{p - 1:02d}_{suffix}")
            out.append(r)
    return out


# ---------------------------------------------------------------- BrainVision (no extra dependency)
def read_brainvision_header(vhdr: str | Path) -> dict:
    info, chans, section = {}, [], None
    for line in Path(vhdr).read_text(errors="replace").splitlines():
        line = line.strip()
        if line.startswith("["):
            section = line
        elif "=" in line and not line.startswith(";"):
            k, v = line.split("=", 1)
            if section == "[Channel Infos]" and k.startswith("Ch"):
                name, _ref, res = (v.split(",") + ["", ""])[:3]
                chans.append((name, float(res) if res.strip() else 1.0))
            else:
                info[k] = v
    if info.get("DataOrientation", "MULTIPLEXED") != "MULTIPLEXED":
        raise ValueError(f"{vhdr}: only multiplexed data are supported")
    fmt = {"IEEE_FLOAT_32": "<f4", "INT_16": "<i2"}[info.get("BinaryFormat", "IEEE_FLOAT_32")]
    return dict(datafile=Path(vhdr).with_name(info["DataFile"]), n=int(info["NumberOfChannels"]),
                fs=1e6 / float(info["SamplingInterval"]), dtype=fmt,
                names=[c[0] for c in chans], resolution=np.array([c[1] for c in chans]))


def read_brainvision(vhdr: str | Path) -> tuple[np.ndarray, list[str], float]:
    h = read_brainvision_header(vhdr)
    raw = np.fromfile(h["datafile"], dtype=h["dtype"])
    if raw.size % h["n"]:
        raise ValueError(f"{h['datafile']}: size is not a multiple of {h['n']} channels")
    x = raw.reshape(-1, h["n"]).T.astype(np.float64) * h["resolution"][:, None]
    return x, h["names"], h["fs"]


# ---------------------------------------------------------------- Wang et al. 2022 (OpenNeuro ds004148)
WANG_CONTRASTS = {"math": {"eyesclosed": 0, "mathematic": 1}, "music": {"music": 0, "mathematic": 1}}


def wang_files(root: str | Path, participants: list[int]):
    root = Path(root)
    for p in participants:
        for ses in (1, 2, 3):
            d = root / f"sub-{p:02d}" / f"ses-session{ses}" / "eeg"
            for task in ("eyesclosed", "mathematic", "music"):
                f = d / f"sub-{p:02d}_ses-session{ses}_task-{task}_eeg.vhdr"
                if f.exists():
                    yield p, ses, task, f


def wang_common_channels(root, participants) -> list[str]:
    """Channels present in every recording, in the order of the first header (headers only)."""
    sets, first = [], None
    for *_, f in wang_files(root, participants):
        names = read_brainvision_header(f)["names"]
        first = first or names
        sets.append(set(names))
    common = set.intersection(*sets)
    return [c for c in first if c in common]


def load_wang(root: str | Path, participants: list[int], contrast: str, channels: list[str], transform=None) -> list[Recording]:
    labels = WANG_CONTRASTS[contrast]
    out = []
    for p, ses, task, f in wang_files(root, participants):
        if task not in labels:
            continue
        x, names, fs = read_brainvision(f)
        x = x[[names.index(c) for c in channels]]
        if not np.isfinite(x).all():
            raise ValueError(f"non-finite values in {f}")
        r = Recording(p, labels[task], ses, transform(x, fs) if transform else x, list(channels))
        r.fs = fs
        out.append(r)
    return out
