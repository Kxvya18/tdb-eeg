"""Numerical checks for the information ladder (amendment F, Proposition 4 and Corollary 3).
(1) channel_phase keeps every channel's periodogram exactly and randomises cross-spectral phase
    (mean cross-periodogram over draws -> 0, at rate 1/sqrt(draws));
(2) the law of the shared-phase surrogate x+ depends on x only through the cross-periodogram matrix:
    two recordings with equal cross-periodograms (Y_k = X_k e^{i theta_k}) give identically distributed x+;
(3) the law of channel_phase depends on x only through the per-channel periodograms;
(4) Riemannian features (full-recording covariance) are exactly invariant under x+ and x-, and under
    channel_phase only their diagonal is kept."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tdb_eeg import surrogates, features

rng = np.random.default_rng(0)
n, L = 6, 512
x = np.cumsum(rng.standard_normal((n, L)), axis=1); x -= x.mean(1, keepdims=True)
x[1] = np.roll(x[0], 3) + 0.3 * rng.standard_normal(L)      # a lagged copy: real direction
X = np.fft.rfft(x, axis=1)

# (1)
c = surrogates.channel_phase(x, np.random.default_rng(1)); C = np.fft.rfft(c, axis=1)
print("(1) periodogram kept, max rel err:", np.max(np.abs(np.abs(C) ** 2 - np.abs(X) ** 2) / (np.abs(X) ** 2 + 1e-12)))
for draws in (100, 1600):
    acc = np.zeros(X.shape[1] - 2, complex)
    for d in range(draws):
        Cd = np.fft.rfft(surrogates.channel_phase(x, np.random.default_rng([d, 5])), axis=1)
        acc += (Cd[0] * np.conj(Cd[1]))[1:-1] / (np.abs(X[0] * X[1])[1:-1] + 1e-12)
    print(f"    mean normalised cross-periodogram 0-1 over {draws} draws: {np.abs(acc / draws).mean():.4f} (1/sqrt = {draws ** -0.5:.4f})")

# (2) same cross-periodogram, different signals -> same law of x+
theta = rng.uniform(-np.pi, np.pi, X.shape[1]); theta[0] = theta[-1] = 0
y = np.fft.irfft(X * np.exp(1j * theta), n=L, axis=1)
print("(2) y differs from x:", np.abs(y - x).max().round(3), "; cross-periodograms equal:",
      np.allclose(np.einsum('ik,jk->ijk', np.fft.rfft(y, axis=1), np.conj(np.fft.rfft(y, axis=1))),
                  np.einsum('ik,jk->ijk', X, np.conj(X))))
stat = lambda z: np.array([np.max(np.abs(z[0])), np.mean(z[0] ** 4) / np.mean(z[0] ** 2) ** 2, np.mean(z[0] * np.roll(z[1], 1))])
sx = np.array([stat(surrogates.flip_pair(x, np.random.default_rng([d, 1]))[0]) for d in range(3000)])
sy = np.array([stat(surrogates.flip_pair(y, np.random.default_rng([d, 2]))[0]) for d in range(3000)])
from scipy.stats import ks_2samp
print("    KS p-values, max |x| and kurtosis of x+ vs y+ (equal laws expected):", [round(ks_2samp(sx[:, i], sy[:, i]).pvalue, 3) for i in range(2)])
print("    circular lag-1 cross-covariance is a constant, kept exactly: spread over draws",
      np.ptp(np.r_[sx[:, 2], sy[:, 2]]), "; value vs original", np.abs(sx[0, 2] - np.mean(x[0] * np.roll(x[1], 1))))

# (3) same per-channel periodograms (independent phase changes per channel) -> same law of channel_phase
th2 = rng.uniform(-np.pi, np.pi, X.shape); th2[:, 0] = th2[:, -1] = 0
z = np.fft.irfft(X * np.exp(1j * th2), n=L, axis=1)
cz = np.array([stat(surrogates.channel_phase(z, np.random.default_rng([d, 3]))) for d in range(3000)])
cx = np.array([stat(surrogates.channel_phase(x, np.random.default_rng([d, 4]))) for d in range(3000)])
print("(3) KS p-values, channel_phase of x vs of z:", [round(ks_2samp(cx[:, i], cz[:, i]).pvalue, 3) for i in range(3)])

# (4)
S = features.covariance(x)
a, b = surrogates.flip_pair(x, np.random.default_rng(9))
print("(4) covariance under x+: max abs diff", np.abs(features.covariance(a) - S).max(), "; under x-:", np.abs(features.covariance(b) - S).max())
Sc = features.covariance(c)
print("    under channel_phase: diagonal diff", np.abs(np.diag(Sc) - np.diag(S)).max(), "; off-diagonal (0,1) orig vs surrogate:",
      round(S[0, 1], 3), round(Sc[0, 1], 3))
