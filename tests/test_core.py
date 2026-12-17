"""Unit tests: each one checks a property the theory or the protocol relies on."""
import numpy as np
import pytest
import torch

from tdb_eeg import config, features, graph, models, preprocessing, surrogates

STEW_G = graph.build_graph(config.STEW["channels"])
RNG = np.random.default_rng(0)


def test_stew_graph():
    g = STEW_G
    assert g.n == 14 and (g.adjacency == g.adjacency.T).all()
    assert (g.adjacency.sum(1) >= config.KNN).all()
    assert g.diameter() > 1 and np.isfinite(g.diameter())        # connected, not complete
    for i, j in g.links:                                         # posterior -> anterior
        assert (g.pos[i, 1], g.pos[i, 0]) < (g.pos[j, 1], g.pos[j, 0])
    assert np.allclose(g.B.sum(0), 0) and np.allclose(np.abs(g.B).sum(0), 2)
    assert np.abs(np.linalg.eigvalsh(g.sym_norm_adjacency())).max() <= 1 + 1e-12


def test_steps_are_exact():
    x = RNG.normal(size=(14, config.STEW["n_samples"]))
    s = preprocessing.to_steps(x)
    assert s.shape == (50, 14, config.STEP)
    assert np.array_equal(s.transpose(1, 0, 2).reshape(14, -1), x)
    with pytest.raises(ValueError):
        preprocessing.to_steps(x[:, :-1])


def test_scaler_uses_training_data_only():
    tr = [RNG.normal(3, 2, size=(4, 1000)) for _ in range(3)]
    te = RNG.normal(100, 50, size=(4, 1000))
    sc = preprocessing.FoldScaler().fit(tr)
    allx = np.concatenate(tr, axis=1)
    assert np.allclose(sc.mean_, allx.mean(1)) and np.allclose(sc.std_, allx.std(1))
    assert np.abs(sc.transform(te)).max() <= config.CLIP_SD


def test_classical_features_reversal_invariant():   # Proposition 1 (a), (b), (d)
    x = preprocessing.filter_recording(RNG.normal(size=(14, config.STEW["n_samples"])).cumsum(1))
    xr = surrogates.time_reverse(x)
    assert np.allclose(features.bandpower(x), features.bandpower(xr), rtol=0, atol=1e-10)
    assert np.allclose(features.covariance(x), features.covariance(xr), rtol=1e-12)


def test_tangent_space_matches_pyriemann():
    pyr = pytest.importorskip("pyriemann.tangentspace")
    covs = np.stack([features.covariance(RNG.normal(size=(5, 5)) @ RNG.normal(size=(5, 400))) for _ in range(12)])
    ours = features.TangentSpace().fit(covs).transform(covs)
    ref = pyr.TangentSpace(metric="riemann").fit(covs).transform(covs)
    assert np.allclose(ours, ref, atol=1e-8)


def test_flip_surrogates():                          # Proposition 3
    x = RNG.normal(size=(6, 2048)).cumsum(1)
    xp, xm = surrogates.flip_pair(x, np.random.default_rng(1))
    Xp, Xm = np.fft.rfft(xp, axis=1), np.fft.rfft(xm, axis=1)
    assert np.allclose(np.abs(Xp), np.abs(Xm))
    Cp, Cm = np.einsum("if,jf->ijf", Xp, Xp.conj()), np.einsum("if,jf->ijf", Xm, Xm.conj())
    tol = 1e-9 * np.abs(Cp).max()
    assert np.abs(Cp.real - Cm.real).max() < tol and np.abs(Cp.imag + Cm.imag).max() < tol


def _dense_cayley(core):
    n, m, p = core.BK.shape[0], core.BK.shape[1], core.width
    BK, M = core.BK.double(), core.M.detach().double()
    A = torch.zeros((n + m) * p, (n + m) * p, dtype=torch.float64)
    A[: n * p, n * p:] = torch.kron(BK, M)
    A[n * p:, : n * p] = -torch.kron(BK.T, M.T)
    I = torch.eye(A.shape[0], dtype=torch.float64)
    return A, torch.linalg.solve(I - core.h / 2 * A, I + core.h / 2 * A)


def test_dirac_step_is_exact_cayley_rotation():
    torch.manual_seed(0)
    core = models.DiracCore(STEW_G, width=4, h=0.5, lam=0.9).double()
    with torch.no_grad():
        core.M.copy_(torch.randn(4, 4, dtype=torch.float64))
    A, Q = _dense_cayley(core)
    assert torch.allclose(A, -A.T)
    assert torch.allclose(Q.T @ Q, torch.eye(Q.shape[0], dtype=torch.float64), atol=1e-10)
    X, E = torch.randn(3, 14, 4, dtype=torch.float64), torch.randn(3, STEW_G.m, 4, dtype=torch.float64)
    Xn, En = core.cayley_step(X, E, core._factor())
    z = torch.cat([X.flatten(1), E.flatten(1)], 1)
    zn = torch.cat([Xn.flatten(1), En.flatten(1)], 1)
    assert torch.allclose(zn, z @ Q.T, atol=1e-10)                       # matches dense Cayley
    assert torch.allclose(zn.norm(dim=1), z.norm(dim=1), atol=1e-10)      # exact rotation


def test_orientation_flip_equivariance():
    """Reversing one link's orientation flips the sign of that link's edge state and flux and leaves
    every energy unchanged, so the model class does not depend on the orientation convention."""
    torch.manual_seed(1)
    g2 = graph.build_graph(config.STEW["channels"])
    l = 5
    i, j = g2.links[l]
    g2.links[l] = (j, i)
    g2.B[:, l] *= -1
    c1 = models.DiracCore(STEW_G, 4, 0.5, 0.9).double()
    c2 = models.DiracCore(g2, 4, 0.5, 0.9).double()
    with torch.no_grad():
        M = torch.randn(4, 4, dtype=torch.float64)
        c1.M.copy_(M)
        c2.M.copy_(M)
    u = torch.randn(2, 7, 14, 4, dtype=torch.float64)
    f1, f2 = c1(u), c2(u)
    p, m = 4, STEW_G.m
    assert torch.allclose(f1[:, : 2 * p], f2[:, : 2 * p], atol=1e-10)
    fl1, fl2 = f1[:, 2 * p:].reshape(2, m, p), f2[:, 2 * p:].reshape(2, m, p)
    assert torch.allclose(fl1[:, l], -fl2[:, l], atol=1e-10)
    others = [k for k in range(m) if k != l]
    assert torch.allclose(fl1[:, others], fl2[:, others], atol=1e-10)


def test_node_core_is_stable_and_readouts_differ_only_in_sign():
    torch.manual_seed(2)
    sym = models.NodeCore(STEW_G, 4, 0.9, "sym").double()
    anti = models.NodeCore(STEW_G, 4, 0.9, "anti").double()
    with torch.no_grad():
        Z = torch.randn(4, 4, dtype=torch.float64)
        sym.Z.copy_(Z)
        anti.Z.copy_(Z)
    W = torch.matrix_exp(Z - Z.T)
    assert torch.allclose(W.T @ W, torch.eye(4, dtype=torch.float64), atol=1e-10)
    u = torch.randn(2, 6, 14, 4, dtype=torch.float64)
    fs, fa = sym(u), anti(u)
    assert torch.allclose(fs[:, :8], fa[:, :8])                          # energies identical


@pytest.mark.parametrize("width", [16, 32])
def test_parameter_counts_within_ten_percent(width):
    counts = {k: models.n_parameters(models.build_model(k, STEW_G, width))
              for k in ("graph_free", "temporal_gcn", "temporal_gcn_anti", "tdb")}
    lo, hi = min(counts.values()), max(counts.values())
    assert hi <= 1.1 * lo, counts


def test_models_run_end_to_end():
    x = torch.randn(2, 5, 14, config.STEP)
    for k in models.NEURAL_MODELS:
        out = models.build_model(k, STEW_G, 16)(x)
        assert out.shape == (2,) and torch.isfinite(out).all()


def test_dense_dirac_step_equals_schur_solve():
    torch.manual_seed(3)
    core = models.DiracCore(STEW_G, 4, 0.25, 0.9).double()
    with torch.no_grad():
        core.M.copy_(torch.randn(4, 4, dtype=torch.float64))
    u = torch.randn(3, 9, 14, 4, dtype=torch.float64)
    assert torch.allclose(core(u, dense=True), core(u, dense=False), atol=1e-10)


def test_node_core_dense_matches_einsum():
    torch.manual_seed(4)
    core = models.NodeCore(STEW_G, 4, 0.9, "anti").double()
    with torch.no_grad():
        core.Z.copy_(torch.randn(4, 4, dtype=torch.float64))
    W = torch.matrix_exp(core.Z - core.Z.T)
    u = torch.randn(2, 6, 14, 4, dtype=torch.float64)
    X = torch.zeros(2, 14, 4, dtype=torch.float64)
    for t in range(6):
        X = 0.9 * torch.einsum("nk,bkp,qp->bnq", core.S, X, W) + u[:, t]
    zd = torch.zeros(2, 56, dtype=torch.float64)
    QT = 0.9 * torch.kron(core.S, W).T
    for t in range(6):
        zd = zd @ QT + u[:, t].reshape(2, 56)
    assert torch.allclose(zd.reshape(2, 14, 4), X, atol=1e-12)


def test_in_model_bandpower_is_reversal_invariant():   # Proposition 1(b) inside the hybrid
    torch.manual_seed(5)
    bp = models.BandPower(config.STEP, config.FS, config.BANDS).double()
    x = torch.randn(2, 10, 14, config.STEP, dtype=torch.float64).cumsum(-1)
    xr = torch.flip(x, dims=(1, 3))                    # reverse the whole recording: step order and samples
    assert torch.allclose(bp(x), bp(xr), atol=1e-10)


def test_hybrid_models_run_and_blind_control_differs_only_in_flux():
    x = torch.randn(2, 5, 14, config.STEP)
    h, hb = models.build_model("hybrid", STEW_G, 16), models.build_model("hybrid_blind", STEW_G, 16)
    assert h(x).shape == (2,) and hb(x).shape == (2,)
    assert models.n_parameters(h) - models.n_parameters(hb) == STEW_G.m * 16 * 34   # per flux feature: 2 LayerNorm + 32 Linear weights



def test_channel_phase_keeps_periodograms_and_breaks_cross_phase():
    from tdb_eeg import surrogates
    rng = np.random.default_rng(3)
    x = rng.standard_normal((4, 512)); x[1] = np.roll(x[0], 2)
    X = np.fft.rfft(x, axis=1)
    c = surrogates.channel_phase(x, np.random.default_rng(1))
    assert np.allclose(np.abs(np.fft.rfft(c, axis=1)), np.abs(X))
    assert abs(np.corrcoef(c[0], np.roll(c[1], -2))[0, 1]) < 0.3     # the lagged copy is no longer a copy
    a, _ = surrogates.flip_pair(x, np.random.default_rng(1))
    assert np.allclose(features.covariance(a), features.covariance(x))  # Corollary 3: x+ keeps covariance


def test_standard_baselines_build_and_train_shapes():
    import torch
    from tdb_eeg import models
    for kind in ("eegnet", "shallow"):
        m = models.build_model(kind, STEW_G, 16)
        out = m(torch.randn(3, 4, STEW_G.n, 384))
        assert out.shape == (3,)
