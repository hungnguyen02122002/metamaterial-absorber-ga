"""Chromosome definition (Table 3), decoding, repair, sampling and literature seeds."""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import GeometryConfig

# name, lower, upper, kind ('r' real, 'i' integer index)
GENES: list[tuple[str, float, float, str]] = [
    ("P", 1000.0, 2200.0, "r"),  # period [nm]
    ("t_d", 20.0, 300.0, "r"),  # spacer thickness [nm]
    ("t_m", 50.0, 120.0, "r"),  # top-metal thickness [nm]
    ("R_o", 300.0, 1050.0, "r"),  # corolla max radius [nm]
    ("m_o", 0.0, 3.0, "i"),  # index -> (0, 4, 8, 12)
    ("n1_o", 0.5, 6.0, "r"),
    ("n2_o", 0.5, 12.0, "r"),  # n3 = n2 (mirror symmetry)
    ("w_r", 100.0, 1050.0, "r"),  # corolla ring width [nm]
    ("R_i", 0.0, 600.0, "r"),  # pistil max radius [nm]; < R_i_min -> none
    ("m_i", 0.0, 2.0, "i"),  # index -> (0, 4, 8)
    ("n1_i", 0.5, 6.0, "r"),
    ("n2_i", 0.5, 12.0, "r"),
    ("mat", 0.0, 2.0, "i"),  # 0 Al2O3, 1 SiO2, 2 Si
]
NAMES: list[str] = [g[0] for g in GENES]
LO = np.array([g[1] for g in GENES])
HI = np.array([g[2] for g in GENES])
INT = np.array([g[3] == "i" for g in GENES])
N_GENES = len(GENES)
M_O: tuple[int, ...] = (0, 4, 8, 12)
M_I: tuple[int, ...] = (0, 4, 8)
MATERIALS: tuple[str, ...] = ("Al2O3", "SiO2", "Si")

Design = dict[str, Any]


def idx(name: str) -> int:
    return NAMES.index(name)


def decode(x: np.ndarray) -> Design:
    """Chromosome -> design dict (integer genes mapped to physical values)."""
    d: Design = {k: float(v) for k, v in zip(NAMES, x, strict=True)}
    for k in ("m_o", "m_i", "mat"):
        d[k] = int(round(d[k]))
    d["m_o"], d["m_i"] = M_O[d["m_o"]], M_I[d["m_i"]]
    return d


def encode(d: Design) -> np.ndarray:
    """Inverse of :func:`decode` (used when reloading a saved design)."""
    x = np.array([float(d[k]) for k in NAMES])
    x[idx("m_o")] = M_O.index(int(d["m_o"]))
    x[idx("m_i")] = M_I.index(int(d["m_i"]))
    return x


def repair(x: np.ndarray, geo: GeometryConfig) -> np.ndarray:
    """Lamarckian repair: clip to bounds, round integer genes, enforce simple geometric limits."""
    x = np.clip(np.asarray(x, float), LO, HI)
    x[INT] = np.round(x[INT])
    P, R_o, R_i = x[idx("P")], x[idx("R_o")], x[idx("R_i")]
    x[idx("R_o")] = min(R_o, (P - geo.g_min) / 2)
    if R_i < geo.R_i_min:
        x[idx("R_i")] = 0.0
    return x


def latin_hypercube(rng: np.random.Generator, n: int) -> np.ndarray:
    """Latin hypercube sample of ``n`` chromosomes inside the gene bounds."""
    if n <= 0:
        return np.empty((0, N_GENES))
    strata = rng.permuted(np.tile(np.arange(n), (N_GENES, 1)), axis=1).T
    u = (strata + rng.random((n, N_GENES))) / n
    return LO + u * (HI - LO)


def literature_seeds() -> list[np.ndarray]:
    """Seeds re-scaled from recent dual-band IR absorbers (Table 1, Fig. 3).

    Note: S1 uses n1 = n2 = 10 (square-like patch) as in the paper; n1 is clipped to
    its upper bound 6 by :func:`repair`, which still yields a rounded square.
    """
    seeds = [  # P, t_d, t_m, R_o, m_o, n1_o, n2_o, w_r, R_i, m_i, n1_i, n2_i, mat
        [2150, 60, 80, 660, 1, 10, 10, 1050, 0, 0, 2, 2, 0],  # S1 square patch + lattice SPP
        [1600, 80, 80, 520, 0, 2, 2, 1050, 0, 0, 2, 2, 0],  # S2 disk MIM
        [1800, 70, 80, 800, 1, 0.6, 0.8, 1050, 0, 0, 2, 2, 0],  # S3 four-arm star (cross-like)
        [2000, 60, 80, 900, 2, 2, 4, 250, 270, 0, 2, 2, 0],  # S4 corolla + pistil
    ]
    return [np.array(s, float) for s in seeds]
