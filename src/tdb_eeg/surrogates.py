"""Surrogate tests applied to preprocessed test recordings (the information ladder, amendment F).

flip_pair implements Proposition 3: x_plus and x_minus share every single-channel property in
law and every cross-spectral modulus and real part; only the sign of the inter-channel lags differs.
"""
from __future__ import annotations

import numpy as np


def flip_pair(x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    n, L = x.shape
    if L % 2:
        raise ValueError("Proposition 3 is stated for even length")
    X = np.fft.rfft(x, axis=1)
    psi = rng.uniform(-np.pi, np.pi, X.shape[1])
    psi[0] = 0.0
    psi[-1] = 0.0  # Nyquist bin (L even)
    ph = np.exp(1j * psi)[None, :]
    x_plus = np.fft.irfft(X * ph, n=L, axis=1)
    x_minus = np.fft.irfft(np.conj(X) * ph, n=L, axis=1)
    return x_plus, x_minus


def channel_phase(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Proposition 4: independent random phases per channel (odd in frequency, zero at DC and Nyquist).
    Keeps every channel's periodogram exactly; its law depends on x only through the per-channel
    periodograms (and the DC and Nyquist coefficients); all cross-channel phase relations are destroyed."""
    n, L = x.shape
    if L % 2:
        raise ValueError("stated for even length")
    X = np.fft.rfft(x, axis=1)
    phi = rng.uniform(-np.pi, np.pi, X.shape)
    phi[:, 0] = 0.0
    phi[:, -1] = 0.0
    return np.fft.irfft(X * np.exp(1j * phi), n=L, axis=1)


def time_reverse(x: np.ndarray) -> np.ndarray:
    return x[:, ::-1].copy()
