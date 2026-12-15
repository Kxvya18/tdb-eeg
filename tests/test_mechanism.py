"""Theorem 2 sign convention, checked on the actual model code with a known propagation direction."""
import numpy as np
import torch

from tdb_eeg import config, graph, mechanism, models, surrogates

G = graph.build_graph(config.STEW["channels"])


def _travelling_input(W, direction, rng):
    """u_i(w) = s(w - direction * y_i / v) with s a band-limited random signal: activity travels
    along +y (posterior -> anterior, the link orientation) when direction = +1."""
    y = (G.pos[:, 1] - G.pos[:, 1].min()) / np.ptp(G.pos[:, 1])
    t = np.arange(W)[:, None] - direction * 1.5 * y[None, :]
    freqs = rng.uniform(0.15, 0.6, 12)
    phases = rng.uniform(0, 2 * np.pi, 12)
    return np.sum([np.cos(f * t + ph) for f, ph in zip(freqs, phases)], axis=0)  # (W, n)


def test_flux_change_has_predicted_sign_at_small_h():
    torch.manual_seed(0)
    core = models.DiracCore(G, width=1, h=1e-3, lam=0.9).double()
    rng = np.random.default_rng(0)
    agree = []
    for _ in range(20):
        u = _travelling_input(400, +1, rng)                              # (W, n)
        up, um = surrogates.flip_pair(u.T, np.random.default_rng(int(rng.integers(1e9))))
        f = lambda v: core(torch.from_numpy(v.T[None, :, :, None]).double())[0, 2:].detach().numpy()
        obs = f(up) - f(um)
        pred = mechanism.predicted_flux_change(up.T[:, :, None], core.src.numpy(), core.dst.numpy(), core.lam)[:, 0]
        mask = np.abs(pred) > 1e-6 * np.abs(pred).max()
        agree.append((np.sign(obs[mask]) == np.sign(pred[mask])).mean())
    assert np.mean(agree) > 0.95, np.mean(agree)


def test_direction_of_travel_gives_positive_prediction():
    """Activity travelling along every link's orientation gives a positive predicted change on most links."""
    rng = np.random.default_rng(1)
    u = _travelling_input(4000, +1, rng)
    pred = mechanism.predicted_flux_change(u[:, :, None], np.array([i for i, _ in G.links]),
                                           np.array([j for _, j in G.links]), 0.9)[:, 0]
    dy = np.array([G.pos[j, 1] - G.pos[i, 1] for i, j in G.links])
    strong = dy > 0.2 * dy.max()
    assert (pred[strong] > 0).mean() > 0.9
    u_back = _travelling_input(4000, -1, rng)
    pred_b = mechanism.predicted_flux_change(u_back[:, :, None], np.array([i for i, _ in G.links]),
                                             np.array([j for _, j in G.links]), 0.9)[:, 0]
    assert (pred_b[strong] < 0).mean() > 0.9
