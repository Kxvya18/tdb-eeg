# Theory status (Phase 1, 15 December 2026)

Notation. A recording is x in R^{n x L}: n electrodes, L samples, after the shared
preprocessing that every model receives. Time reversal is (Rx)_i(t) = x_i(L-1-t).

## Theorem 1 (holds): classical spectral and covariance features cannot see direction

Statement. Let F(x) be any of the following, computed from x:
(a) the per-channel periodogram |X_i(f)|^2;
(b) Welch power or cross-spectral magnitudes with a symmetric taper, w(t) = w(s-1-t),
    and a segmentation that is symmetric under reversal, i.e. (L - s) divisible by the hop;
(c) multitaper power with DPSS tapers (each taper is even or odd about its centre);
(d) the zero-lag sample covariance, and therefore every function of it: Riemannian
    tangent-space features, CSP log-variances;
(e) magnitude-squared coherence, |imaginary coherence|, WPLI and debiased WPLI^2.
Then F(Rx) = F(x). The signed imaginary part of the cross-spectrum flips sign.

Plane waves. If x_i(t) = A cos(w t - k.r_i + phi), then
(Rx)_i(t) = A cos(w t + k.r_i + phi_R) with phi_R = -phi - w(L-1): reversal turns a wave
with wave vector k into one with -k, exactly.

Consequence. If the backward-wave class is the time reversal of the forward-wave class in
distribution, any classifier built only on features (a)-(e) has identical score
distributions in both classes: ROC-AUC = 1/2 and balanced accuracy = 1/2 at every threshold.

Verified in `verification/verify_t1_reversal_blindness.py` (errors 1e-16 to 5e-11).
Exactness needs a symmetric taper: SciPy's default Hann window is the periodic version
and breaks exact invariance (relative error about 2e-3).

## Planned Theorem 2 (does not hold as intended)

Intended claim: "the temporal Dirac model can see wave direction and a diffusion GCN
cannot." The linear analysis shows this is false as a model-level dichotomy.

Exact criterion (holds, model-agnostic). For a linear recurrence z_w = lam Q z_{w-1} + P u_w
with real Q, ||lam Q|| < 1, driven by a sinusoidal plane wave, and a time-averaged
quadratic readout z^T Om z, let b = P a with a_i = exp(-i k.r_i), G(nu) = (I - lam e^{-i nu} Q)^{-1},
H = G^H Om G and b = c + i d. The forward minus reversed limit is
D = -4 c^T (Im H) d (up to the factor 1/2 of the time average).
Checked against direct simulation over 200,000 steps (`explore_t2b.py`).

What follows from it (all checked numerically):
- Diffusion (symmetric Q) with readouts that commute with Q (energy, I - S): blind, D = 0.
- Diffusion with the combinatorial Laplacian or node-specific readouts: NOT blind.
- Dirac (Cayley of the skew node-edge operator) with energy readouts: blind, D = 0, because
  of the node/edge bipartite symmetry together with normality.
- Dirac with flux readouts (edge state times endpoint mean) or general block readouts: NOT blind.

So direction sensitivity depends on the pairing of propagator and readout, not on Dirac
versus diffusion. No honest theorem says the Dirac model sees direction where a temporal
GCN cannot. Scripts: `explore_t2.py`, `explore_t2b.py`, `explore_t2c.py`.
