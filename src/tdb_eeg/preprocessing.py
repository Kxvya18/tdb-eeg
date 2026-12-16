"""Preprocessing shared by every model (protocol v1, section Preprocessing)."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from . import config

_SOS = butter(config.FILTER_ORDER, config.BANDPASS, btype="band", fs=config.FS, output="sos")


def resample_to_common(x: np.ndarray, fs_in: int) -> np.ndarray:
    """Polyphase resampling to config.FS (500 -> 128 Hz is the ratio 32/125)."""
    if fs_in == config.FS:
        return x
    from math import gcd
    g = gcd(config.FS, fs_in)
    return resample_poly(x, config.FS // g, fs_in // g, axis=1)


def crop_center(x: np.ndarray, n_samples: int) -> np.ndarray:
    extra = x.shape[1] - n_samples
    if extra < 0:
        raise ValueError(f"recording too short: {x.shape[1]} < {n_samples}")
    start = extra // 2
    return x[:, start:start + n_samples]


def filter_recording(x: np.ndarray) -> np.ndarray:
    """Constant detrend, then zero-phase 4th-order Butterworth band-pass 1-45 Hz."""
    x = x - x.mean(axis=1, keepdims=True)
    return sosfiltfilt(_SOS, x, axis=1)


class FoldScaler:
    """Per-channel z-scoring fitted on training recordings only, then clipping."""

    def fit(self, xs: list[np.ndarray]) -> "FoldScaler":
        xs = [np.asarray(x, dtype=np.float64) for x in xs]
        n = sum(x.shape[1] for x in xs)
        s1 = sum(x.sum(axis=1) for x in xs)
        s2 = sum((x ** 2).sum(axis=1) for x in xs)
        self.mean_ = s1 / n
        self.std_ = np.sqrt(np.maximum(s2 / n - self.mean_ ** 2, 1e-12))
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mean_[:, None]) / self.std_[:, None]
        return np.clip(z, -config.CLIP_SD, config.CLIP_SD)


def to_steps(x: np.ndarray, step: int = config.STEP) -> np.ndarray:
    """(n_channels, L) -> (W, n_channels, step). L must be an exact multiple of step (Lemma 1)."""
    n, L = x.shape
    if L % step:
        raise ValueError(f"length {L} is not a multiple of the step {step}")
    return x.reshape(n, L // step, step).transpose(1, 0, 2).copy()
