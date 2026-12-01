"""Memetic local refinement: Nelder-Mead on real genes, integer genes fixed (Section 7.2)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .config import Config
from .evaluation import evaluate_design
from .evaluators import make_evaluator
from .genes import HI, INT, LO, decode, repair
from .spectrum import meets_thresholds, wavelength_grid

log = logging.getLogger(__name__)


def refine(x0: np.ndarray, cfg: Config) -> dict[str, Any]:
    """Refine ``x0`` with at most ``cfg.refine.max_eval`` evaluations.

    Real genes are optimised in normalised coordinates u = (x - LO) / (HI - LO) so that the
    simplex step is comparable across genes; every trial point goes through ``repair``.
    """
    evaluator = make_evaluator(cfg)
    lam = wavelength_grid(cfg.target)
    real = ~INT
    span = HI[real] - LO[real]
    x0 = repair(np.asarray(x0, float), cfg.geometry)
    cache: dict[tuple[float, ...], dict[str, Any]] = {}
    trace: list[float] = []

    def to_x(u: np.ndarray) -> np.ndarray:
        x = x0.copy()
        x[real] = LO[real] + np.clip(u, 0.0, 1.0) * span
        return repair(x, cfg.geometry)

    def objective(u: np.ndarray) -> float:
        x = to_x(u)
        key = tuple(np.round(x, cfg.ga.cache_round).tolist())
        if key not in cache:
            cache[key] = evaluate_design(np.array(key), evaluator, cfg, lam)
            trace.append(cache[key]["F"])
            log.info("refine eval %2d  F = %.4f", len(trace), cache[key]["F"])
        return -cache[key]["F"]

    u0 = (x0[real] - LO[real]) / span
    # initial simplex: one step per real gene, pointing inward when it would leave [0, 1]
    step = np.where(u0 + cfg.refine.init_step <= 1.0, cfg.refine.init_step, -cfg.refine.init_step)
    simplex = np.vstack([u0, u0 + np.diag(step)])
    minimize(
        objective,
        u0,
        method="Nelder-Mead",
        options=dict(maxfev=cfg.refine.max_eval, initial_simplex=simplex, xatol=1e-3, fatol=1e-4),
    )
    # best of every evaluated point (includes x0, so refinement never makes things worse)
    best_key = max(cache, key=lambda k: cache[k]["F"])
    x_best, r_best = np.array(best_key), cache[best_key]
    passed, failed = meets_thresholds(r_best, cfg.target, cfg.threshold)
    log.info("refine done: F = %.4f (%d evals), passed = %s", r_best["F"], len(trace), passed)
    return dict(
        genes=decode(x_best),
        x=x_best.tolist(),
        result=r_best,
        thresholds=dict(passed=passed, failed=failed),
        history=dict(refine=trace),
        n_simulations=len(trace),
    )
