"""Neural models of protocol v1. Every model shares the channel encoder and the readout head;
they differ only in the recurrent core and in which quadratic readouts are time-averaged.

Shapes: recordings enter as (batch, W steps, n channels, step samples).
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from .graph import SensorGraph


class ChannelEncoder(nn.Module):
    """One small temporal CNN applied identically to every channel at every step."""

    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=16, stride=4), nn.ELU(),
            nn.Conv1d(8, width, kernel_size=8, stride=4), nn.ELU(),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x: Tensor) -> Tensor:
        b, w, n, s = x.shape
        return self.net(x.reshape(b * w * n, 1, s)).reshape(b, w, n, -1)


class Head(nn.Module):
    def __init__(self, n_features: int, hidden: int = 32, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(n_features), nn.Linear(n_features, hidden), nn.ELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, f: Tensor) -> Tensor:
        return self.net(f).squeeze(-1)


def _links(graph: SensorGraph) -> tuple[Tensor, Tensor]:
    src = torch.tensor([i for i, _ in graph.links])
    dst = torch.tensor([j for _, j in graph.links])
    return src, dst


class DiracCore(nn.Module):
    """z_w = lam * Cay(hA) z_{w-1} + P u_w with A(X, E) = (BK E M^T, -K B^T X M).

    A is skew-adjoint, so the Cayley step is an exact rotation (orthogonal); the input enters
    the nodes only. Solved by the Schur complement on the node block:
    (I + a^2 (BK^2B^T) (x) (MM^T)) X' = r1 + a BK r2 M^T, a = h/2.
    """

    def __init__(self, graph: SensorGraph, width: int, h: float, lam: float):
        super().__init__()
        bk = torch.tensor(graph.B * graph.weights[None, :], dtype=torch.float32)
        self.register_buffer("BK", bk)                    # (n, m)
        self.register_buffer("Lw", bk @ bk.T)             # B K^2 B^T, (n, n)
        src, dst = _links(graph)
        self.register_buffer("src", src)
        self.register_buffer("dst", dst)
        self.M = nn.Parameter(torch.eye(width))
        self.h, self.lam, self.width = h, lam, width

    def _factor(self) -> Tensor:
        a = self.h / 2
        n, p = self.Lw.shape[0], self.width
        nmat = torch.eye(n * p, device=self.M.device) + a * a * torch.kron(self.Lw, self.M @ self.M.T)
        return torch.linalg.cholesky(nmat)

    def cayley_step(self, X: Tensor, E: Tensor, chol: Tensor) -> tuple[Tensor, Tensor]:
        a, M = self.h / 2, self.M
        r1 = X + a * torch.einsum("nm,bmp,qp->bnq", self.BK, E, M)
        r2 = E - a * torch.einsum("nm,bnp,pq->bmq", self.BK, X, M)
        rhs = r1 + a * torch.einsum("nm,bmp,qp->bnq", self.BK, r2, M)
        b, n, p = rhs.shape
        Xn = torch.cholesky_solve(rhs.reshape(b, n * p, 1), chol).reshape(b, n, p)
        En = r2 - a * torch.einsum("nm,bnp,pq->bmq", self.BK, Xn, M)
        return Xn, En

    def dense_Q(self) -> Tensor:
        """The Cayley rotation as one matrix on the state [vec_r(X), vec_r(E)]. Computed once per
        forward pass; each step is then a single matrix multiply (same map as cayley_step)."""
        a, n, m, p = self.h / 2, self.BK.shape[0], self.BK.shape[1], self.width
        N = (n + m) * p
        A = self.BK.new_zeros(N, N)
        A[: n * p, n * p:] = torch.kron(self.BK, self.M)
        A[n * p:, : n * p] = -torch.kron(self.BK.T, self.M.T)
        I = torch.eye(N, device=A.device, dtype=A.dtype)
        return torch.linalg.solve(I - a * A, I + a * A)

    def forward(self, u: Tensor, flux: bool = True, dense: bool = True) -> Tensor:
        b, w, n, p = u.shape
        m = self.BK.shape[1]
        if dense:
            QT = self.lam * self.dense_Q().T
            z = u.new_zeros(b, (n + m) * p)
        else:
            chol = self._factor()
            X = u.new_zeros(b, n, p)
            E = u.new_zeros(b, m, p)
        node_e = edge_e = fl = 0.0
        for t in range(w):
            if dense:
                z = z @ QT
                z = torch.cat([z[:, : n * p] + u[:, t].reshape(b, n * p), z[:, n * p:]], dim=1)
                X, E = z[:, : n * p].reshape(b, n, p), z[:, n * p:].reshape(b, m, p)
            else:
                X, E = self.cayley_step(X, E, chol)
                X, E = self.lam * X + u[:, t], self.lam * E
            node_e = node_e + (X ** 2).sum(1)
            edge_e = edge_e + (E ** 2).sum(1)
            if flux:
                fl = fl + E * 0.5 * (X[:, self.src] + X[:, self.dst])
        feats = [node_e / w, edge_e / w]
        if flux:
            feats.append((fl / w).flatten(1))
        return torch.cat(feats, dim=1)


class NodeCore(nn.Module):
    """Node-only recurrence X_w = lam * S X_{w-1} W^T + u_w with S the symmetric normalised
    adjacency (|eig| <= 1) and W = exp(Z - Z^T) orthogonal, so rho(lam S (x) W) <= lam < 1.

    link='sym' gives orientation-free link products x_i^c x_j^{c'} + x_j^c x_i^{c'} (standard
    temporal GCN, model 4); link='anti' gives the orientation-odd version with a minus sign
    (engineered comparator, model 6). c' = (c + 1) mod width."""

    def __init__(self, graph: SensorGraph, width: int, lam: float, link: str):
        super().__init__()
        self.register_buffer("S", torch.tensor(graph.sym_norm_adjacency(), dtype=torch.float32))
        src, dst = _links(graph)
        self.register_buffer("src", src)
        self.register_buffer("dst", dst)
        self.Z = nn.Parameter(torch.zeros(width, width))
        self.lam, self.sign = lam, {"sym": 1.0, "anti": -1.0}[link]

    def forward(self, u: Tensor) -> Tensor:
        b, w, n, p = u.shape
        W = torch.matrix_exp(self.Z - self.Z.T)
        QT = self.lam * torch.kron(self.S, W).T          # vec_r(S X W^T) = (S kron W) vec_r(X)
        z = u.new_zeros(b, n * p)
        node_e = dir_e = lk = 0.0
        for t in range(w):
            z = z @ QT + u[:, t].reshape(b, n * p)
            X = z.reshape(b, n, p)
            xi, xj = X[:, self.src], X[:, self.dst]
            node_e = node_e + (X ** 2).sum(1)
            dir_e = dir_e + ((xi - xj) ** 2).sum(1)
            lk = lk + xi * xj.roll(-1, dims=-1) + self.sign * xj * xi.roll(-1, dims=-1)
        return torch.cat([node_e / w, dir_e / w, (lk / w).flatten(1)], dim=1)


class BandPower(nn.Module):
    """Log band power per channel inside the model, from the same input the core sees: periodogram of
    each 3-s step with a symmetric Hann window, averaged over steps (Welch with segments that tile the
    input exactly, so Proposition 1(b) holds: invariant under time reversal). No parameters."""

    def __init__(self, step: int, fs: float, bands: dict):
        super().__init__()
        win = torch.hann_window(step, periodic=False)
        self.register_buffer("win", win / win.norm())
        f = torch.fft.rfftfreq(step, d=1.0 / fs)
        masks = torch.stack([((f >= lo) & (f < hi)).float() for lo, hi in bands.values()])
        self.register_buffer("masks", masks / masks.sum(1, keepdim=True))   # (bands, freqs)

    def forward(self, x: Tensor) -> Tensor:
        b, w, n, s = x.shape
        xc = x - x.mean(-1, keepdim=True)
        psd = torch.fft.rfft(xc * self.win, dim=-1).abs().pow(2).mean(1)      # (b, n, freqs)
        return torch.log(psd @ self.masks.T + 1e-8).flatten(1)               # (b, n * bands)


class HybridHead(nn.Module):
    """Separate normalisation of the core's features and of the band powers, then one MLP."""

    def __init__(self, n_core: int, n_band: int, hidden: int = 32, dropout: float = 0.25):
        super().__init__()
        self.ln_core, self.ln_band = nn.LayerNorm(n_core), nn.LayerNorm(n_band)
        self.net = nn.Sequential(nn.Linear(n_core + n_band, hidden), nn.ELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, core_f: Tensor, band_f: Tensor) -> Tensor:
        return self.net(torch.cat([self.ln_core(core_f), self.ln_band(band_f)], dim=1)).squeeze(-1)


class HybridModel(nn.Module):
    """Band power + TDB-EEG core (amendment B). flux=False gives the direction-blind control."""

    def __init__(self, graph: SensorGraph, width: int, h: float, lam: float, flux: bool):
        super().__init__()
        from . import config
        self.encoder, self.core, self.flux = ChannelEncoder(width), DiracCore(graph, width, h, lam), flux
        self.bandpower = BandPower(config.STEP, config.FS, config.BANDS)
        n_core = 2 * width + (graph.m * width if flux else 0)
        self.head = HybridHead(n_core, graph.n * len(config.BANDS))
        self.kind = "hybrid" if flux else "hybrid_blind"

    def features(self, x: Tensor) -> Tensor:
        return self.core(self.encoder(x), flux=self.flux)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.features(x), self.bandpower(x))


class SequenceModel(nn.Module):
    def __init__(self, encoder: ChannelEncoder, core: nn.Module | None, n_features: int, kind: str):
        super().__init__()
        self.encoder, self.core, self.kind = encoder, core, kind
        self.head = Head(n_features)

    def features(self, x: Tensor) -> Tensor:
        u = self.encoder(x)
        if self.kind == "graph_free":
            return torch.cat([u.mean(1), (u ** 2).mean(1)], dim=-1).flatten(1)
        if self.kind == "tdb_energy_only":
            return self.core(u, flux=False)
        return self.core(u)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.features(x))


class EEGNetStep(nn.Module):
    """EEGNet (Lawhern et al. 2018) on one 3-s step at 128 Hz: temporal conv (64 taps = 0.5 s), depthwise
    spatial conv (D = 2), separable conv, average pooling 4 and 8, dropout 0.25. F1 = width // 2, F2 = D F1."""

    def __init__(self, n: int, width: int, dropout: float = 0.25):
        super().__init__()
        f1, d = max(4, width // 2), 2
        f2 = f1 * d
        self.net = nn.Sequential(
            nn.Conv2d(1, f1, (1, 64), padding=(0, 32), bias=False), nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f1 * d, (n, 1), groups=f1, bias=False), nn.BatchNorm2d(f1 * d), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
            nn.Conv2d(f1 * d, f1 * d, (1, 16), padding=(0, 8), groups=f1 * d, bias=False),
            nn.Conv2d(f1 * d, f2, 1, bias=False), nn.BatchNorm2d(f2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(dropout), nn.Flatten())
        self.n_out = f2 * 12   # 384 samples -> 385 after conv1 -> 96 -> 97 -> 12

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class ShallowStep(nn.Module):
    """ShallowConvNet (Schirrmeister et al. 2017) on one 3-s step at 128 Hz: temporal conv 13 taps (25 at
    250 Hz), spatial conv, batch norm, square, average pooling 38 / stride 8 (75 / 15 at 250 Hz), log,
    dropout 0.5. Filters = width + width // 4 (20 or 40, the published value)."""

    def __init__(self, n: int, width: int, dropout: float = 0.5):
        super().__init__()
        f = width + width // 4
        self.conv = nn.Sequential(nn.Conv2d(1, f, (1, 13)), nn.Conv2d(f, f, (n, 1), bias=False), nn.BatchNorm2d(f))
        self.pool = nn.AvgPool2d((1, 38), stride=(1, 8))
        self.drop = nn.Dropout(dropout)
        self.n_out = f * 42    # 384 -> 372 after conv -> 42 pooled

    def forward(self, x: Tensor) -> Tensor:
        z = self.pool(self.conv(x) ** 2)
        return self.drop(torch.log(torch.clamp(z, min=1e-6))).flatten(1)


class StepCNN(nn.Module):
    """A standard EEG network applied to every 3-s step; step features are averaged over the recording,
    then the shared head gives one logit (as for the other neural models)."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net, self.head = net, Head(net.n_out)

    def features(self, x: Tensor) -> Tensor:
        b, w, n, s = x.shape
        return self.net(x.reshape(b * w, 1, n, s)).reshape(b, w, -1).mean(1)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.features(x))


NEURAL_MODELS = ("graph_free", "temporal_gcn", "temporal_gcn_anti", "tdb", "tdb_energy_only", "hybrid", "hybrid_blind",
                 "eegnet", "shallow")
DIRECTION_AWARE = {"tdb", "temporal_gcn_anti", "hybrid"}


def build_model(kind: str, graph: SensorGraph, width: int, h: float = 0.1, lam: float = 0.9) -> SequenceModel:
    enc = ChannelEncoder(width)
    n, m, p = graph.n, graph.m, width
    if kind == "graph_free":
        return SequenceModel(enc, None, 2 * n * p, kind)
    if kind in ("temporal_gcn", "temporal_gcn_anti"):
        core = NodeCore(graph, p, lam, "sym" if kind == "temporal_gcn" else "anti")
        return SequenceModel(enc, core, 2 * p + m * p, kind)
    if kind == "tdb":
        return SequenceModel(enc, DiracCore(graph, p, h, lam), 2 * p + m * p, kind)
    if kind == "tdb_energy_only":
        return SequenceModel(enc, DiracCore(graph, p, h, lam), 2 * p, kind)
    if kind in ("hybrid", "hybrid_blind"):
        return HybridModel(graph, p, h, lam, flux=kind == "hybrid")
    if kind == "eegnet":
        return StepCNN(EEGNetStep(n, p))
    if kind == "shallow":
        return StepCNN(ShallowStep(n, p))
    raise ValueError(kind)


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
