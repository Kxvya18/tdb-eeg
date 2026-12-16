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


def load_cogbci(zip_dir: str | Path, participants: list[int], channels: list[str] | None = None) -> list[Recording]:
    """MATB easy (label 0) and difficult (label 1) runs of every session, read directly from the
    downloaded zips (never extracted or modified). Channels are the 62 common EEG channels, in the
    order of participant 1's recording unless `channels` is given."""
    import zipfile
    out = []
    for p in participants:
        with zipfile.ZipFile(Path(zip_dir) / f"sub-{p:02d}.zip") as zf:
            names = zf.namelist()
            for cond, label in COGBCI_CONDITIONS.items():
                for set_name in sorted(n for n in names if n.endswith(f"/eeg/{cond}.set")):
                    session = int(set_name.split("/ses-S")[1].split("/")[0])
                    x, labels, srate = _read_eeglab_from_zip(zf, set_name)
                    if channels is None:
                        channels = [c for c in labels if c not in _COGBCI_DROP]
                    idx = [labels.index(c) for c in channels]
                    if not np.isfinite(x[idx]).all():
                        raise ValueError(f"non-finite values in {set_name}")
                    out.append(Recording(p, label, session, x[idx], list(channels)))
                    out[-1].fs = srate
    return out
