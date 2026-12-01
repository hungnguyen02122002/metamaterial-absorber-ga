"""Genetic operators for the real-coded GA (Section 7.1)."""

from __future__ import annotations

import numpy as np

from .genes import HI, LO


def tournament(rng: np.random.Generator, fit: np.ndarray, k: int) -> int:
    """Tournament selection: best of ``k`` random individuals."""
    cand = rng.choice(len(fit), k, replace=False)
    return int(cand[np.argmax(fit[cand])])


def sbx(
    rng: np.random.Generator, p1: np.ndarray, p2: np.ndarray, eta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Simulated binary crossover, Eq. (20), followed by uniform gene exchange."""
    u = rng.random(len(p1))
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)), (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    swap = rng.random(len(p1)) < 0.5
    c1[swap], c2[swap] = c2[swap].copy(), c1[swap].copy()
    return c1, c2


def poly_mutation(rng: np.random.Generator, x: np.ndarray, eta: float, pm: float) -> np.ndarray:
    """Polynomial mutation, Eq. (21), applied gene-wise with probability ``pm``."""
    y = x.copy()
    for j in np.where(rng.random(len(x)) < pm)[0]:
        u = rng.random()
        if u < 0.5:
            delta = (2 * u) ** (1 / (eta + 1)) - 1
        else:
            delta = 1 - (2 * (1 - u)) ** (1 / (eta + 1))
        y[j] += delta * (HI[j] - LO[j])
    return y
