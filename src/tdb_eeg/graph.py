"""Sensor graph: symmetric k-nearest-neighbour graph on standard 10-05 positions, links oriented
posterior to anterior (protocol v1, section Graph)."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config

_POS_FILE = Path(__file__).parent / "resources" / "standard_1005.csv"  # exported from MNE 1.13.2


def electrode_positions(names: list[str]) -> np.ndarray:
    table = {}
    with open(_POS_FILE) as f:
        for row in csv.DictReader(f):
            table[row["name"].lower()] = (float(row["x"]), float(row["y"]), float(row["z"]))
    missing = [c for c in names if c.lower() not in table]
    if missing:
        raise KeyError(f"no standard position for {missing}")
    return np.array([table[c.lower()] for c in names])


@dataclass
class SensorGraph:
    names: list[str]
    pos: np.ndarray             # (n, 3) metres
    links: list[tuple[int, int]]  # oriented (i -> j)
    B: np.ndarray               # (n, m) oriented incidence: B[i,l] = -1, B[j,l] = +1
    weights: np.ndarray         # (m,) k_l = exp(-d_l / mean d)
    adjacency: np.ndarray       # (n, n) symmetric 0/1

    @property
    def n(self) -> int:
        return len(self.names)

    @property
    def m(self) -> int:
        return len(self.links)

    def sym_norm_adjacency(self) -> np.ndarray:
        """D^{-1/2} (A + I) D^{-1/2}; eigenvalues lie in (-1, 1]."""
        a = self.adjacency + np.eye(self.n)
        d = 1.0 / np.sqrt(a.sum(axis=1))
        return d[:, None] * a * d[None, :]

    def diameter(self) -> int:
        n = self.n
        dist = np.full((n, n), np.inf)
        for s in range(n):
            dist[s, s] = 0
            frontier = [s]
            while frontier:
                nxt = []
                for u in frontier:
                    for v in np.nonzero(self.adjacency[u])[0]:
                        if dist[s, v] == np.inf:
                            dist[s, v] = dist[s, u] + 1
                            nxt.append(v)
                frontier = nxt
        return int(dist.max())


def build_graph(names: list[str], k: int = config.KNN) -> SensorGraph:
    pos = electrode_positions(names)
    n = len(names)
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    adj = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in np.argsort(d[i])[1:k + 1]:
            adj[i, j] = adj[j, i] = 1
    links = []
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i, j]:
                a, b = (i, j) if (pos[i, 1], pos[i, 0]) < (pos[j, 1], pos[j, 0]) else (j, i)
                links.append((a, b))  # a is posterior (smaller y; ties: smaller x)
    links.sort()
    B = np.zeros((n, len(links)))
    for l, (i, j) in enumerate(links):
        B[i, l], B[j, l] = -1.0, 1.0
    dl = np.array([d[i, j] for i, j in links])
    return SensorGraph(list(names), pos, links, B, np.exp(-dl / dl.mean()), adj)
