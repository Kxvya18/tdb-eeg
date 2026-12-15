"""Flux check for hypothesis H3 (Theorem 2 measured in trained models).

For a test recording and its surrogate pair x+ / x-, Theorem 2 predicts that the change in
time-averaged flux on link l = (i -> j), channel c, has the sign of
    D_lc = sum_{0 < nu_k < pi} w_o(nu_k) Im( U_i^c(nu_k) conj(U_j^c(nu_k)) ),
the w_o-weighted imaginary cross-periodogram of the encoder outputs at the two endpoints
(Theorem 1 sign convention: S_ij = sum_tau R_ij(tau) e^{-i nu tau}, R_ij(tau) = E[u_i(w+tau) u_j(w)]).
The prediction is exact only to first order in h, so agreement is measured, not assumed."""
from __future__ import annotations

import numpy as np
import torch


def w_odd(nu: np.ndarray, lam: float) -> np.ndarray:
    return lam * np.sin(nu) / np.abs(1 - lam * np.exp(-1j * nu)) ** 4


@torch.no_grad()
def flux_and_prediction(model, steps_plus: np.ndarray, steps_minus: np.ndarray, device):
    """Returns (observed, predicted), each (R, m, p): flux(x+) - flux(x-) and 2 * D computed on x+."""
    model.eval()
    core = model.core
    obs, pred = [], []
    for xp, xm in zip(steps_plus, steps_minus):
        xp_t = torch.from_numpy(xp[None]).to(device)
        xm_t = torch.from_numpy(xm[None]).to(device)
        n_lp = 2 * core.width
        fp = model.features(xp_t)[0, n_lp:].reshape(-1, core.width).cpu().numpy()
        fm = model.features(xm_t)[0, n_lp:].reshape(-1, core.width).cpu().numpy()
        obs.append(fp - fm)
        u = model.encoder(xp_t)[0].cpu().numpy()                 # (W, n, p)
        pred.append(predicted_flux_change(u, core.src.cpu().numpy(), core.dst.cpu().numpy(), core.lam))
    return np.stack(obs), np.stack(pred)


def predicted_flux_change(u: np.ndarray, src: np.ndarray, dst: np.ndarray, lam: float) -> np.ndarray:
    """2 * sum_k w_o(nu_k) Im S_ij(nu_k) for every link and channel, from one sequence u (W, n, p)."""
    W = u.shape[0]
    U = np.fft.fft(u - u.mean(0), axis=0)                        # U(nu_k) = sum_w u_w e^{-i nu_k w}
    k = np.arange(1, (W + 1) // 2)
    nu = 2 * np.pi * k / W
    cross = U[k][:, src, :] * np.conj(U[k][:, dst, :])           # periodogram estimate of S_ij(nu), up to scale
    return 2 * np.einsum("k,kmp->mp", w_odd(nu, lam), cross.imag)


def sign_agreement(obs: np.ndarray, pred: np.ndarray, n_perm: int = 2000, seed: int = 0) -> dict:
    """Fraction of (recording, link, channel) entries with matching signs, against a null that
    permutes link labels within each recording."""
    mask = (np.abs(obs) > 0) & (np.abs(pred) > 0)
    agree = float((np.sign(obs) == np.sign(pred))[mask].mean())
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        perm = np.stack([rng.permutation(obs.shape[1]) for _ in range(obs.shape[0])])
        pp = np.take_along_axis(pred, perm[:, :, None], axis=1)
        mk = (np.abs(obs) > 0) & (np.abs(pp) > 0)
        null.append((np.sign(obs) == np.sign(pp))[mk].mean())
    null = np.array(null)
    return {"agreement": agree, "null_mean": float(null.mean()), "p_value": float((1 + (null >= agree).sum()) / (1 + n_perm))}
