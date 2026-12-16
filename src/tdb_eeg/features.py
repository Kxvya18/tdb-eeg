"""Direction-blind classical features (protocol v1, models 1 and 2). Both satisfy
Proposition 1: they are exactly invariant under time reversal of the recording."""
from __future__ import annotations

import numpy as np
from scipy.signal import welch, windows

from . import config

_NPER = config.WELCH_SECONDS * config.FS
_HOP = config.WELCH_HOP_SECONDS * config.FS
_WIN = windows.hann(_NPER, sym=True)  # symmetric taper: required for exact invariance


def bandpower(x: np.ndarray) -> np.ndarray:
    """Log mean Welch power per channel and band; (n_channels * n_bands,)."""
    if (x.shape[1] - _NPER) % _HOP:
        raise ValueError("Welch segments must tile the recording exactly (Proposition 1b)")
    f, p = welch(x, fs=config.FS, window=_WIN, nperseg=_NPER, noverlap=_NPER - _HOP, detrend="constant", axis=1)
    feats = [np.log(p[:, (f >= lo) & (f < hi)].mean(axis=1)) for lo, hi in config.BANDS.values()]
    return np.stack(feats, axis=1).ravel()


def covariance(x: np.ndarray) -> np.ndarray:
    xc = x - x.mean(axis=1, keepdims=True)
    return xc @ xc.T / x.shape[1]


def _eig_fun(c: np.ndarray, fun) -> np.ndarray:
    w, v = np.linalg.eigh(c)
    return (v * fun(w)) @ v.T


def riemann_mean(covs: np.ndarray, tol: float = 1e-10, max_iter: int = 100) -> np.ndarray:
    """Affine-invariant (Karcher) mean by the standard fixed-point iteration."""
    m = covs.mean(axis=0)
    for _ in range(max_iter):
        ms, mis = _eig_fun(m, np.sqrt), _eig_fun(m, lambda w: 1 / np.sqrt(w))
        t = np.mean([_eig_fun(mis @ c @ mis, np.log) for c in covs], axis=0)
        m = ms @ _eig_fun(t, np.exp) @ ms
        if np.linalg.norm(t) < tol:
            break
    return m


class TangentSpace:
    """Riemannian tangent-space vectors at the training mean (same convention as pyRiemann:
    upper triangle with off-diagonal entries scaled by sqrt(2))."""

    def fit(self, covs: np.ndarray) -> "TangentSpace":
        self.ref_isqrt_ = _eig_fun(riemann_mean(covs), lambda w: 1 / np.sqrt(w))
        n = covs.shape[1]
        self.iu_ = np.triu_indices(n)
        self.coef_ = np.where(self.iu_[0] == self.iu_[1], 1.0, np.sqrt(2.0))
        return self

    def transform(self, covs: np.ndarray) -> np.ndarray:
        r = self.ref_isqrt_
        return np.stack([_eig_fun(r @ c @ r, np.log)[self.iu_] * self.coef_ for c in covs])


def bandpower_mid(x: np.ndarray) -> np.ndarray:
    """Band power without the delta and gamma bands, the bands most exposed to eye and muscle
    artefacts (amendment C artefact check)."""
    f = bandpower(x).reshape(x.shape[0], len(config.BANDS))
    keep = [i for i, b in enumerate(config.BANDS) if b in ("theta", "alpha", "beta")]
    return f[:, keep].ravel()


def qc(x: np.ndarray) -> np.ndarray:
    """Artefact-only features per channel: log standard deviation, log peak-to-peak amplitude and the
    late-minus-early change in log power (drift). Contain no spectral-band information."""
    half = x.shape[1] // 2
    drift = np.log(x[:, half:].var(axis=1) + 1e-12) - np.log(x[:, :half].var(axis=1) + 1e-12)
    return np.concatenate([np.log(x.std(axis=1) + 1e-12), np.log(np.ptp(x, axis=1) + 1e-12), drift])
